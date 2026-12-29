
import numpy as np
import torch

from loom_policy.config import Config
from loom_policy.data import Samples, collate
from loom_policy.model import LoomPolicy, pad_groups


def test_pad_groups():
    values = torch.arange(5.)[:, None]
    padded, mask = pad_groups(values, torch.tensor([2, 0, 2, 2, 0]), 3)
    assert padded[..., 0].tolist() == [[1, 4, 0], [0, 0, 0], [0, 2, 3]]
    assert mask.tolist() == [[True, True, False], [False] * 3, [True] * 3]


def make(catalog, pairs, config, refs):
    torch.manual_seed(0)
    samples = Samples(catalog, config, pairs=pairs)
    rng = np.random.default_rng(0)
    drawn = []
    for count in refs:
        samples.num_refs = count
        drawn.append(samples.sample(rng))
    return LoomPolicy(config).eval(), drawn


def test_forward_and_backward(catalog, pairs, config):
    model, drawn = make(catalog, pairs, config, [0, 2, 1])
    model.train()
    loss, actions = model(collate(drawn))
    assert actions.shape == (3, 8, 20) and loss.item() > 0
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_prefix_replaces_slot_content_and_only_suffix_is_supervised(catalog, pairs, config, monkeypatch):
    model, drawn = make(catalog, pairs, config, [0, 1])
    model.train()
    batch = collate(drawn)
    model.action_center.fill_(0.5)
    model.action_scale.fill_(2)
    lengths = torch.tensor([0, 4])
    monkeypatch.setattr(torch, 'randint', lambda high, size, device: lengths.to(device))
    inputs = []
    hook = model.trunk_in.register_forward_pre_hook(lambda module, args: inputs.append(args[0].detach()))
    loss, actions = model(batch)
    hook.remove()
    offsets = model.offset(torch.arange(1, config.horizon + 1))
    target = (batch['target'] - model.action_center) / model.action_scale
    slots = inputs[0][:, -config.horizon:]
    torch.testing.assert_close(slots[0], model.slot + offsets)
    torch.testing.assert_close(slots[1, :4], model.prefix_proj(target[1, :4]) + offsets[:4])
    torch.testing.assert_close(slots[1, 4:], model.slot + offsets[4:])

    suffix = torch.arange(config.horizon) >= lengths[:, None]
    error = (actions - batch['target']).abs() / model.action_scale
    torch.testing.assert_close(loss, error[suffix].mean())
    # With the same observations and known prefix, changing suffix labels cannot change predictions.
    batch['target'][suffix] += 10
    torch.testing.assert_close(model(batch)[1], actions)


def test_a_sample_does_not_depend_on_its_batch(catalog, pairs, config):
    model, drawn = make(catalog, pairs, config, [0, 2, 1])
    with torch.no_grad():
        together = model(collate(drawn))[1]
        for i, sample in enumerate(drawn):
            torch.testing.assert_close(model(collate([sample]))[1][0], together[i], atol=1e-5, rtol=1e-4)


def test_reference_changes_the_prediction_and_can_be_encoded_once(catalog, pairs, config):
    model, (sample,) = make(catalog, pairs, config, [2])
    current, references = sample['segments'][:1], sample['segments'][1:]
    with torch.no_grad():
        full = model(collate([sample]))[1]
        alone = model(collate([{'segments': current}]))[1]
        assert (full - alone).abs().max() > 1e-4
        # Latents of the references are computed without the current segment and reused.
        cached = model.encode(collate([{'segments': references}]))
        latents = (*model.encode(collate([{'segments': current}])), *cached)
        kinds = torch.tensor([0, 1, 1])
        split = model.decode(latents, torch.zeros(3, dtype=torch.long), kinds, 1)
        torch.testing.assert_close(split * model.action_scale + model.action_center, full, atol=1e-5, rtol=1e-4)


def test_current_and_all_references_each_get_one_budget(catalog, pairs, config):
    config.num_latents = Config().num_latents
    model, drawn = make(catalog, pairs, config, [0, 1, 2, 3])
    batch = collate(drawn)
    with torch.no_grad():
        latents = model.encode(batch)
        assert [len(x) for x in latents] == [256, 256, 256, 256, 128, 128, 256, 86, 85, 85]
        trunk_masks = []
        hook = model.trunk.register_forward_pre_hook(
            lambda module, args, kwargs: trunk_masks.append(kwargs['mask']), with_kwargs=True)
        model.decode(latents, batch['seg_sample'], batch['seg_kind'], len(drawn))
        hook.remove()
    mask, = trunk_masks
    assert mask.shape == (4, 512 + config.horizon)
    assert mask.sum(dim=1).tolist() == [n + config.horizon for n in (256, 512, 512, 512)]


def test_missing_text_keeps_embedding_in_training_graph(catalog, pairs, config):
    model, drawn = make(catalog, pairs, config, [0])
    drawn[0]['segments'][0]['texts'] = []
    loss, actions = model.train()(collate(drawn))
    assert actions.isfinite().all()
    loss.backward()
    assert model.trunk.embed_tokens.weight.grad.count_nonzero() == 0


def test_current_reader_gather_matches_dynamic_padding(catalog, pairs, config):
    model, drawn = make(catalog, pairs, config, [0, 0, 0])
    drawn[0]['segments'][0]['texts'] = []
    drawn[1]['segments'][0]['images'][0].pop()
    drawn[1]['segments'][0]['cameras'].pop()
    for views in drawn[1]['segments'][0]['images'][1:]:
        views.pop()
    model.train()
    def run(patch):
        batch = collate(drawn, reader_patch=patch)
        batch['prefix_lengths'] = torch.tensor([4, 0, 2])
        model.zero_grad(set_to_none=True)
        loss, actions = model(batch)
        loss.backward()
        return loss.detach(), actions.detach(), [p.grad for p in model.parameters()]
    torch.testing.assert_close(run(config.patch), run(None), atol=1e-5, rtol=1e-4)
