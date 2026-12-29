import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from loom_data.catalog import build_catalog
from loom_policy import train
from loom_policy.config import Config
from loom_policy.eval import evaluate, load_model
from loom_policy.data import CURRENT, Samples, collate, statistics
from loom_policy.policy import Policy
from loom_policy.data import Source
from loom_policy.geometry import relative
from loom_policy.model import LoomPolicy


def test_pretrained_packing_initialization(config):
    source = LoomPolicy(config)
    source.action_center.fill_(3)
    checkpoint = {'model': source.state_dict(), 'config': config.to_dict()}
    target = LoomPolicy(replace(config, absolute_state=True, max_text_tokens=64))
    new_state = target.state[0].weight.detach().clone()
    train.initialize_from_pretrained(target, checkpoint)
    torch.testing.assert_close(target.state[0].weight, new_state)
    torch.testing.assert_close(target.action_center, torch.zeros_like(target.action_center))
    for name, weight in target.named_parameters():
        if name != 'state.0.weight':
            expected = source.get_parameter(name)
            if name == 'text_position.weight':
                expected = expected[:64]
            torch.testing.assert_close(weight, expected)


def test_sdpa_override_scoped_to_invocation(tmp_path, monkeypatch):
    previous = torch.backends.cuda.cudnn_sdp_enabled()
    observed = []

    def probe(*args):
        observed.append(torch.backends.cuda.cudnn_sdp_enabled())
        if len(observed) == 2:
            raise RuntimeError('aborted training')

    monkeypatch.setattr(train, 'train', probe)
    args = ['--data', 'unused', '--output', str(tmp_path)]
    train.main([*args, '--no-cudnn-sdpa'])
    assert torch.backends.cuda.cudnn_sdp_enabled() == previous
    with pytest.raises(RuntimeError, match='aborted training'):
        train.main([*args, '--no-cudnn-sdpa', '--cudnn-sdpa'])
    assert torch.backends.cuda.cudnn_sdp_enabled() == previous
    train.main(args)
    assert observed == [False, True, previous]


@pytest.mark.parametrize('flags', [
    ['--compile-warmup-steps', '2'],
    ['--compile-gemma', '--compile-warmup-steps', '0'],
])
def test_invalid_compile_warmup(tmp_path, flags, capsys):
    with pytest.raises(SystemExit):
        train.main(['--data', 'unused', '--output', str(tmp_path), *flags])
    assert 'requires --compile-gemma and a positive step count' in capsys.readouterr().err


def test_gbs128_partitions():
    for cap in (1, 8, 16):
        for world in range(2, 65):
            groups = [train.micro_batches(128, world, rank, cap) for rank in range(world)]
            assert len({len(rank_groups) for rank_groups in groups}) == 1
            assert max(len(batch) for rank_groups in groups for batch in rank_groups) <= cap
            assert sorted(i for rank_groups in groups for batch in rank_groups for i in batch) == list(range(128))


def test_epoch_anchor_coverage_and_resume(config, catalog, pairs):
    samples = Samples(catalog, config, pairs=pairs, images=False)
    n = int(samples.cumulative[-1])
    layout = train.BatchLayout(8, n)
    def sequence(world, cap, start, stop):
        items = [item for rank in range(world)
                 for group in layout.index_batches(start, stop, world, rank, cap, config.seed) for item in group]
        return sorted(set(items))  # empty shards reuse a zero-weight placeholder

    steps = layout.steps_per_epoch
    ordered = sequence(1, 8, 0, 2 * steps)
    anchors = [a for _, a in ordered]
    assert sorted(anchors[:n]) == sorted(anchors[n:]) == list(range(n))
    assert anchors[:n] != anchors[n:]
    split = steps - 1
    assert sequence(3, 1, 0, split) + sequence(2, 2, split, 2 * steps) == ordered
    # Check both ends of every episode, including the last eligible anchor.
    start = 0
    for number, ep, length in samples.episodes:
        states = samples.sources[number].frames(ep)
        for t in (0, length - config.horizon - 1):
            drawn = samples.sample(np.random.default_rng(0), anchor=start + t)
            np.testing.assert_array_equal(drawn['target'], relative(states[t], states[t+1:t+1+config.horizon]))
        start += length - config.horizon


def test_checkpoint_retention(tmp_path):
    last = tmp_path / 'last.pt'
    def save(step):
        train.save_checkpoint(last, {'step': step}, pre_decay_step=5)
    def saved():
        return {p.name: torch.load(p, weights_only=True)['step'] for p in tmp_path.glob('*.pt')}

    for step in (1, 2, 4):
        save(step)
    assert saved() == {'previous.pt': 2, 'last.pt': 4}
    save(5)
    assert saved() == {'pre_decay.pt': 5, 'last.pt': 5}
    assert last.samefile(tmp_path / 'pre_decay.pt')
    for step in (6, 8):
        save(step)
    assert saved() == {'pre_decay.pt': 5, 'last.pt': 8}


def test_wsd_changed_world_resume(dataset, tmp_path, config, catalog, pairs):
    # Ten eligible anchors, hence global update sizes 3, 3, 3, 1 per epoch.
    config.global_batch_size = 3
    config.horizon, config.epochs = 51, 3
    config.warmup_epochs, config.decay_epochs = 0.6, 0.5
    config.log_every = 1
    config.val_every, config.val_samples = 4, 7
    config.vision_lr, config.backbone_lr = 1e-5, 3e-5
    val = tmp_path / 'validation' / 'rebot' / dataset.name
    shutil.copytree(dataset, val)
    val = build_catalog(tmp_path / 'validation.parquet', [dict(path=val, source='rebot')]).path
    config_path = tmp_path / 'wsd.json'
    config_path.write_text(json.dumps(config.to_dict()))
    common = ['--data', str(catalog.path), '--pairs', str(pairs), '--val-data', str(val), '--config', str(config_path)]
    python = [sys.executable]
    # torchrun subprocesses need the same reader checkout as the parent test.
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path),
           'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    def job(run_dir, ranks, *extra):
        launch = python if ranks == 1 else [*python, '-m', 'torch.distributed.run', '--standalone',
                                            '--nproc-per-node', str(ranks)]
        subprocess.run([*launch, str(Path(__file__).with_name('tiny_gemma.py')), 'train', *common, '--output', str(run_dir), *extra],
                       env=env, check=True, timeout=120)

    control, resumed = tmp_path / 'control', tmp_path / 'resumed'
    job(control, 1, '--wsd-end-epoch', '2')
    job(resumed, 2, '--bucket-resolution', '--micro-batch-size', '1', '--stop-at-epoch', '1')
    job(resumed, 1, '--wsd-end-epoch', '2')
    a, b = [torch.load(d / 'last.pt', weights_only=True) for d in (control, resumed)]
    assert a['consumed_samples'] == b['consumed_samples'] == 20
    assert a['step'] == b['step'] == 8
    for name, weight in a['model'].items():
        torch.testing.assert_close(b['model'][name], weight, atol=2e-5, rtol=1e-4)
    records = [json.loads(line) for line in (resumed / 'metrics.jsonl').read_text().splitlines()]
    for record in records:
        assert record['samples_per_s_per_gpu'] == record['samples_per_s'] / record['world_size']
        assert record['step_end_utc'] > 0
    reference = [json.loads(line) for line in (control / 'metrics.jsonl').read_text().splitlines()]
    for i in (3, 7):
        assert records[i]['val/samples'] == 7
        assert records[i]['val/rebot_action_l1'] == pytest.approx(reference[i]['val/rebot_action_l1'], abs=1e-5)
    assert b['epoch_size'] == 10 and b['config']['epochs'] == 2
    assert [r['global_batch_size'] for r in records] == [3, 3, 3, 1] * 2
    np.testing.assert_allclose([r['epoch'] for r in records], [.3, .6, .9, 1, 1.3, 1.6, 1.9, 2])
    np.testing.assert_allclose([r['lr'] for r in records[-3:]],
                               config.lr * (1 - np.cos(np.pi * np.array([.8, .2, 0]))) / 2)

    # Epoch 1.5 is between two updates. Step 5 (epoch 1.3) is the last extendible cursor.
    branch = tmp_path / 'branch'
    branch.mkdir()
    os.link(resumed / 'pre_decay.pt', branch / 'last.pt')
    assert torch.load(branch / 'last.pt', weights_only=True)['step'] == 5
    job(branch, 1, '--wsd-end-epoch', '3')
    job(tmp_path / 'long-control', 1)
    extended, expected = [torch.load(d / 'last.pt', weights_only=True) for d in (branch, tmp_path / 'long-control')]
    assert extended['step'] == expected['step'] == 12
    assert torch.load(branch / 'pre_decay.pt', weights_only=True)['step'] == 9
    for name, weight in expected['model'].items():
        torch.testing.assert_close(extended['model'][name], weight, atol=2e-5, rtol=1e-4)


def test_rebot_single_absolute_state(tmp_path, config, catalog):
    preset = Path(__file__).resolve().parents[1] / 'configs/rebot_observation.json'
    config = Config.load(preset, ['dim=32', f'gemma_weights={json.dumps(config.gemma_weights)}',
                                 'num_latents=4', 'stats_samples=8'])
    samples = Samples(catalog, config)
    sample = samples.sample(np.random.default_rng(0))
    segment, = sample['segments']
    assert segment['kind'] == CURRENT and segment['state'].shape == (1, 26)
    assert len(segment['images']) == 1 and len(segment['images'][0]) == 3
    # Identify the anchor by its recorded absolute state and check all future actions against it.
    for _, episode, _ in samples.episodes:
        states = samples.sources[0].frames(episode)
        matches = np.flatnonzero((states == segment['state'].numpy()).all(axis=1))
        if matches.size:
            t = matches.item()
            break
    else:
        raise AssertionError('absolute state does not match a recorded frame')
    np.testing.assert_allclose(sample['target'], relative(states[t], states[t+1:t+51]))

    model = LoomPolicy(config, statistics(config, samples))
    assert model.input_scale.shape == (26,) and model.action_scale.shape == (20,)
    loss, actions = model(collate([sample]))
    loss.backward()
    assert torch.isfinite(loss) and actions.shape == (1, 50, 20)
    checkpoint = tmp_path / 'absolute.pt'
    torch.save({'model': model.state_dict(), 'config': config.to_dict(),
                'tokenizer': samples.tokenizer.to_str()}, checkpoint)
    policy = Policy(checkpoint, 'cpu')
    images = samples.sources[0].images(episode, [t], config.image_size, config.patch)
    args = (states[t:t+1], images, ['top', 'left_wrist', 'right_wrist'], 'pick the cup')
    torch.testing.assert_close(policy.segment(CURRENT, *args)['state'], segment['state'])
    prefix = states[t+1:t+4]
    chunk = policy.act(*args, prefix_states=prefix)
    assert chunk.shape == (50, 26) and np.isfinite(chunk).all()
    np.testing.assert_array_equal(chunk[:3], prefix)


def test_train_resume_evaluate_and_act(dataset, tmp_path, config, monkeypatch, catalog, pairs):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)  # a tiny model; CPU keeps it compiler-free
    config.epochs = 1
    config.log_every = config.save_every = 2
    config.global_batch_size = 8
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(config.to_dict()))
    args = ['--data', str(catalog.path), '--pairs', str(pairs), '--output', str(tmp_path), '--config', str(path)]
    replace = os.replace

    def interrupt_after_checkpoint(src, dest):
        replace(src, dest)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(train.os, 'replace', interrupt_after_checkpoint)
        with pytest.raises(InterruptedError):
            train.main(args)
    first = torch.load(tmp_path / 'last.pt', weights_only=True)
    assert first['step'] == 2 and first['consumed_samples'] == 16 < first['epoch_size']
    train.main(args)
    records = [json.loads(line) for line in (tmp_path / 'metrics.jsonl').read_text().splitlines()]
    assert records[-1]['epoch'] == 1
    assert [r['step'] for r in records] == sorted({r['step'] for r in records})

    model = load_model(tmp_path / 'last.pt', torch.device('cpu'))
    assert 0 < model.action_scale.min() < 1  # statistics travel with the checkpoint
    metrics = evaluate(model, Samples(catalog, model.config, pairs=pairs, num_refs=1), 1, 2, torch.device('cpu'))
    assert set(metrics) == {'loss', 'translation_m', 'rotation_deg', 'gripper'}

    policy = Policy(tmp_path / 'last.pt', 'cpu')
    source = Source(dataset)
    states = source.frames(1)
    images = source.images(1, [20, 23], (64, 64), patch=1)
    cameras = ['top', 'left_wrist', 'right_wrist']
    live = policy.segment(0, states[[20, 23]], images, cameras, '把杯子放下', previous=states[17])
    offline = Samples(catalog, model.config, pairs=pairs).segment(0, 0, 1, 23, 2)
    torch.testing.assert_close(live['texts'], offline['texts'])
    assert [[v.shape for v in frame] for frame in live['images']] == [
        [v.shape for v in frame] for frame in offline['images']]
    without = policy.act(states[[20, 23]], images, cameras, 'pick the cup', previous=states[17])
    assert without.shape == (8, 26)
    def act(prefix):
        return policy.act(states[[20, 23]], images, cameras, 'pick the cup', previous=states[17],
                          prefix_states=prefix)

    np.testing.assert_array_equal(act(states[:0]), without)
    prefix = states[24:28].copy()
    projected = []
    hook = policy.model.prefix_proj.register_forward_pre_hook(lambda module, args: projected.append(args[0]))
    chunk = act(prefix)
    hook.remove()
    expected = (torch.from_numpy(relative(states[23], prefix)) - model.action_center) / model.action_scale
    torch.testing.assert_close(projected[0][0, :4], expected)
    np.testing.assert_array_equal(chunk[:4], prefix)
    prefix[:, 0] += 0.01
    changed = act(prefix)
    np.testing.assert_array_equal(changed[:4], prefix)
    assert np.max(np.abs(changed[4:] - chunk[4:])) > 1e-6
    np.testing.assert_array_equal(act(states[24:32]), states[24:32])
    rotation = without[:, 3:12].reshape(8, 3, 3)
    np.testing.assert_allclose(rotation @ rotation.transpose(0, 2, 1), np.tile(np.eye(3), (8, 1, 1)), atol=1e-5)
    reference_states = source.frames(2)
    frames = list(range(0, 15, 3))
    policy.set_references([{'states': reference_states[frames], 'images': source.images(2, frames, (64, 64), patch=1),
                            'cameras': cameras, 'instruction': 'pick the cup'}])
    assert np.abs(policy.act(states[[20, 23]], images, cameras, 'pick the cup', previous=states[17]) - without).max() > 0

    reference = {'states': reference_states[frames], 'images': source.images(2, frames, (64, 64), patch=1),
                 'cameras': cameras, 'instruction': 'pick the cup'}
    policy.set_references([reference, reference])
    assert [len(x) for x in policy.references] == [2, 2]
    assert policy.act(states[[20, 23]], images, cameras, 'pick the cup').shape == (8, 26)


def test_robot_training(dataset, config, tmp_path, monkeypatch, catalog):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    preset = Path(__file__).parents[1] / 'configs/robot_pretrain_gbs4096.json'
    plan = Config.load(preset)
    assert plan.max_refs == 0 and plan.global_batch_size == 4096
    config = replace(config, max_refs=0, global_batch_size=3, horizon=51,
                     keep_previous_after_decay=True,
                     val_every=2, val_samples=7, save_every=2, milestone_every=2,
                     vision_lr=plan.vision_lr, backbone_lr=plan.backbone_lr)
    val = tmp_path / 'validation' / 'rebot' / dataset.name
    shutil.copytree(dataset, val)
    val = build_catalog(tmp_path / 'validation.parquet', [dict(path=val, source='rebot')]).path
    root = tmp_path / 'output'
    root.mkdir()
    cfg = tmp_path / 'cfg.json'
    cfg.write_text(json.dumps(config.to_dict()))
    args = ['--data', str(catalog.path), '--val-data', str(val), '--config', str(cfg), '--output', str(root)]
    with pytest.raises(SystemExit):
        train.main([*args, '--val-data', str(catalog.path)])
    (root / 'STOP').touch()
    train.main(args)
    assert not (root / 'STOP').exists()
    assert torch.load(root / 'last.pt', weights_only=True)['step'] == 1
    train.main([*args, '--stop-at-step', '2'])
    train.main(args)
    ckpt = torch.load(root / 'last.pt', weights_only=True)
    assert ckpt['step'] == 4
    groups = ckpt['optimizer']['param_groups']
    assert [g['initial_lr'] for g in groups] == [config.lr, config.vision_lr, config.backbone_lr]
    best = torch.load(root / 'best_rebot.pt', weights_only=True)
    assert 'optimizer' not in best and best['step'] == ckpt['best_rebot']['step']
    model = load_model(root / 'milestones/step_000002.pt', 'cpu')
    assert model.config.max_refs == 0
    records = [json.loads(line) for line in (root / 'metrics.jsonl').read_text().splitlines()]
    scores = [r['val/rebot_action_l1'] for r in records if r.get('val/samples') == 7]
    assert len(scores) == 2 and min(scores) == ckpt['best_rebot']['loss']
    assert (root / 'pre_decay.pt').exists() and (root / 'previous.pt').exists()


def test_resolution_buckets_keep_draws_and_prefixes(config, catalog):
    samples = Samples(catalog, config, num_refs=0)
    n = int(samples.cumulative[-1])
    layout = train.BatchLayout(23, n)
    keys = samples.resolution_keys()
    np.testing.assert_array_equal(keys([0, n - 1]), [0, 0])
    def bucket(anchors):
        return anchors % 3
    for rank in range(3):
        for step in range(layout.steps_per_epoch):
            args = (step, step + 1, 3, rank, 3, config.seed)
            original = list(layout.index_batches(*args))
            grouped = list(layout.index_batches(*args, bucket_key=bucket))
            assert list(map(len, grouped)) == list(map(len, original))
            expected = sorted(sum(original, []), key=lambda x: bucket(x[1]))
            assert sum(grouped, []) == expected
            rng = np.random.default_rng([config.seed, step, 1])
            prefix = rng.integers(5, size=23)
            for group in grouped:
                batch = collate(samples.__getitems__(group))
                lengths = prefix[batch['position'].numpy() - layout.cursor(step)]
                assert lengths.tolist() == [prefix[pos % 23] for pos, _ in group]


def test_bucketed_update_preserves_masked_loss_and_gradients(config, catalog):
    config.max_refs = 0
    samples = Samples(catalog, config)
    layout = train.BatchLayout(13, int(samples.cumulative[-1]))
    model = LoomPolicy(config).train()
    position = layout.cursor(1)
    prefix = np.random.default_rng([config.seed, 1, 1]).integers(config.max_prefix_len + 1, size=13)
    total = 13 * config.horizon - int(prefix.sum())

    def update(bucket_key):
        model.zero_grad(set_to_none=True)
        value, order = 0., []
        for group in layout.index_batches(1, 2, 1, 0, 4, config.seed, bucket_key):
            batch = collate(samples.__getitems__(group), reader_patch=config.patch)
            indices = batch.pop('position').numpy() - position
            order.extend(indices)
            lengths = prefix[indices]
            batch['prefix_lengths'] = torch.from_numpy(lengths)
            loss, _ = model(batch)
            loss = loss * ((len(group) * config.horizon - int(lengths.sum())) / total)
            loss.backward()
            value += loss.detach().item()
        return order, value, [p.grad for p in model.parameters()]

    before, loss, grads = update(None)
    after, bucket_loss, bucket_grads = update(lambda anchors: anchors % 3)
    assert after != before and sorted(after) == before
    assert bucket_loss == pytest.approx(loss, abs=1e-6)
    torch.testing.assert_close(bucket_grads, grads, atol=1e-5, rtol=1e-4)


def test_global_resolution_buckets_keep_epoch_order_and_placeholders():
    layout = train.BatchLayout(64, 129)
    bucket = lambda ids: ids % 4
    for world, cap in [(1, 16), (2, 8), (4, 4), (8, 4)]:
        def batches(start, stop, key):
            return [list(layout.index_batches(start, stop, world, r, cap, 42, key)) for r in range(world)]

        baseline = batches(0, 3, None)
        optimized = batches(0, 3, bucket)
        resumed = batches(1, 3, bucket)
        rounds = 64 // (world * cap)
        for rank, groups in enumerate(optimized):
            assert groups[rounds:] == resumed[rank]
            assert groups[-1] == baseline[rank][-1]  # same tail draw and zero-weight placeholders
        for step in range(2):
            def collect(shards):
                return [entry for i in range(step * rounds, (step + 1) * rounds)
                        for rank in range(world) for entry in shards[rank][i]]
            before, after = collect(baseline), collect(optimized)
            assert after == sorted(before, key=lambda item: (bucket(item[1]), item[0]))
            assert len({anchor for _, anchor in after}) == 64
