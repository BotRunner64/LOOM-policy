import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from conftest import identify
from loom_data.catalog import Catalog, build_catalog
from loom_policy.data import (CURRENT, REFERENCE, Samples, Source, collate, first_keyframes,
                              rgb_size, statistics)
from loom_policy.geometry import relative


def test_catalog_rejects_directory_and_json(dataset, tmp_path):
    inventory = tmp_path / 'layouts.json'
    inventory.write_text(json.dumps([{'path': str(dataset)}]))
    for path in (dataset, inventory):
        with pytest.raises(ValueError, match='catalog.parquet'):
            Catalog(path)


def test_video_frames_match_rows(dataset):
    # A 64 x 64 budget with one-pixel patches keeps every camera at its native size.
    images = Source(dataset).images(3, [0, 7, 30, 59], (64, 64), 1)
    assert [view.shape for view in images[0]] == [(48, 64, 3), (64, 48, 3), (32, 32, 3)]
    for i, frame in enumerate([0, 7, 30, 59]):
        for camera, view in enumerate(images[i]):
            assert identify(view) == (frame, camera)


@pytest.mark.parametrize('native,expected', [
    ((480, 640), (192, 256)), ((640, 480), (256, 192)), ((720, 1280), (160, 288)),
    ((1024, 1024), (208, 208)), ((96, 160), (96, 160)), ((3, 2), (16, 16)),
    ((1, 49152), (16, 3072)), ((49152, 1), (3072, 16)),
])
def test_adaptive_grid(native, expected):
    assert rgb_size(*native, (192, 256), 16) == expected


def test_segment_facts(config, catalog, pairs):
    samples = Samples(catalog, config, pairs=pairs)
    source = samples.sources[0]
    states = source.frames(0)
    segment = samples.segment(REFERENCE, 0, 0, 30, 5)
    assert segment['offsets'].tolist() == [-12, -9, -6, -3, 0]
    assert len(segment['images']) == 5
    assert [view.shape for view in segment['images'][1]] == [(3, 32, 48), (3, 48, 32), (3, 32, 32)]
    assert identify(segment['images'][1][2]) == (21, 2)
    np.testing.assert_allclose(segment['state'][2], relative(states[21], states[24]))
    # The subtask begins at frame 20. Frame 21 is its first observation.
    assert [(offset, ids.tolist()) for offset, ids in segment['texts']] == [
        (-12, [7, 9, 3, 4, 5]), (-9, [8, 9, 6])]
    batch = collate([{'segments': [segment]}])
    assert batch['txt_pos'].tolist() == [0, 1, 2, 3, 4, 0, 1, 2]
    assert batch['txt_off'].tolist() == [-12] * 5 + [-9] * 3
    # Frames before the episode start are dropped; the previous frame is clamped to frame 0.
    early = samples.segment(CURRENT, 0, 0, 4, 5)
    assert early['offsets'].tolist() == [-3, 0]
    np.testing.assert_allclose(early['state'][0], relative(states[0], states[1]))


def test_same_frame_text_uses_one_sequence(config, catalog, pairs):
    samples = Samples(catalog, config, pairs=pairs, images=False)
    segment = samples.segment(CURRENT, 0, 0, 21, 1)
    batch = collate([{'segments': [segment]}])
    prompt = 'Task: pick the cup\nSubtask: 把杯子放下'
    ids = samples.tokenizer.encode(prompt, add_special_tokens=False).ids
    assert batch['text'].tolist() == ids
    assert batch['txt_pos'].tolist() == list(range(len(ids)))
    assert batch['txt_off'].tolist() == [0] * len(ids)
    assert 'txt_type' not in batch


def test_sparse_text(dataset, config, catalog, pairs):
    source = Source(dataset)
    assert source.texts(0, np.array([19, 25])) == [(-6, 'task', 'pick the cup')]
    assert source.texts(0, np.array([20, 24])) == [(-4, 'task', 'pick the cup'), (-4, 'subtask', '把杯子放下')]
    segment = Samples(catalog, config, pairs=pairs, images=False).segment(CURRENT, 0, 4, 10, 2)
    assert segment['texts'] == []
    assert collate([{'segments': [segment]}])['text'].numel() == 0


def test_stale_text_is_rejected(dataset, tmp_path):
    root = tmp_path / 'stale'
    shutil.copytree(dataset, root)
    path = root / 'annotations.parquet'
    pq.write_table(pq.read_table(path).replace_schema_metadata({}), path)
    with pytest.raises(ValueError, match='inventory'):
        Source(root)


def test_sample_and_collate(config, catalog, pairs):
    samples = Samples(catalog, config, pairs=pairs, num_refs=2)
    rng = np.random.default_rng(0)
    batch = collate([samples.sample(rng) for _ in range(3)])
    assert batch['target'].shape == (3, 8, 20)
    assert batch['seg_sample'].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert batch['seg_kind'].tolist() == [CURRENT, REFERENCE, REFERENCE] * 3
    assert len(batch['image_groups']) == 3
    for group in batch['image_groups']:
        assert len(group['pixels']) == len(batch['state'])
        assert group['seg'].tolist() == batch['st_seg'].tolist()
        assert group['off'].tolist() == batch['st_off'].tolist()
        assert all(identify(image)[1] == camera for image, camera in zip(group['pixels'], group['cam'].tolist()))


def test_long_instruction_is_an_error(config, catalog, pairs):
    config.max_text_tokens = 4
    with pytest.raises(ValueError, match='Instruction'):
        Samples(catalog, config, pairs=pairs).segment(CURRENT, 0, 0, 10, 2)


def test_references_and_statistics(config, catalog, pairs):
    samples = Samples(catalog, config, pairs=pairs)
    assert sorted(e for _, e, _ in samples.episodes) == [0, 1, 2, 3, 4]
    assert samples.pairs.get(0, 2).tolist() == [[0, e] for e in (0, 1, 3, 4)]
    samples.num_refs = len(samples.episodes) - 1
    assert len(samples.sample(np.random.default_rng(0))['segments']) == len(samples.episodes)
    samples.num_refs = len(samples.episodes)
    with pytest.raises(ValueError, match='references asked'):
        samples.sample(np.random.default_rng(0))
    samples = Samples(catalog, config, pairs=pairs, images=False)
    stats = statistics(config, samples)
    assert all(len(stats[key]) == 20 for key in ('input_center', 'input_scale', 'action_center', 'action_scale'))
    rng = np.random.default_rng(config.seed)
    targets = np.concatenate([samples.sample(rng)['target'].numpy() for _ in range(config.stats_samples)])
    q01, q99 = np.quantile(targets[:, 0], [0.01, 0.99])
    np.testing.assert_allclose((stats['action_center'][0], stats['action_scale'][0]),
                               ((q01 + q99) / 2, (q99 - q01) / 2))
    assert stats['action_center'][3:9] == [0.] * 6 and stats['action_scale'][3:9] == [1.] * 6


def test_rebot_quantile_statistics(config, tmp_path):
    config.absolute_state = True
    config.rebot_quantile_stats = str(tmp_path / 'norm_stats.json')
    source = {}
    for key, dim in [('state', 26), ('actions', 20)]:
        lo, hi = np.full(dim, 2.), np.full(dim, 10.)
        for arm in (0, dim // 2):
            rotation = slice(arm + 3, arm + dim // 2 - 1)
            lo[rotation], hi[rotation] = -1, 1
        source[key] = {'q01': lo.tolist(), 'q99': hi.tolist()}
    (tmp_path / 'norm_stats.json').write_text(json.dumps({'norm_stats': source}))
    stats = statistics(config)
    for group, dim in [('input', 26), ('action', 20)]:
        center, scale = (np.asarray(stats[f'{group}_{suffix}']) for suffix in ('center', 'scale'))
        assert center.shape == scale.shape == (dim,)
        np.testing.assert_allclose((np.array([2, 6, 10, 14]) - center[0]) / scale[0], [-1, 0, 1, 2])
        assert center[3] == 0 and scale[3] == 1


def test_threaded_batch_matches_single_samples(config, catalog, pairs):
    samples = Samples(catalog, config, pairs=pairs)
    indices = [(position, position % int(samples.cumulative[-1])) for position in range(7)]
    for together, alone in zip(samples.__getitems__(indices), [samples[i] for i in indices], strict=True):
        torch.testing.assert_close(together['target'], alone['target'])
        for a, b in zip(together['segments'], alone['segments'], strict=True):
            torch.testing.assert_close(a['state'], b['state'])
            assert all(torch.equal(x, y) for fa, fb in zip(a['images'], b['images']) for x, y in zip(fa, fb))


def test_packed_videos_match_the_mp4s(packed, config, catalog, pairs):
    mp4, fast = Samples(catalog, config, pairs=pairs), Samples(catalog, config, pairs=pairs, packed=packed)
    assert fast.sources[0].packed is not None
    for episode, row in enumerate(mp4.sources[0].episodes):
        frames = list(range(row['length']))
        for a, b in zip(mp4.sources[0].images(episode, frames, config.image_size, config.patch),
                        fast.sources[0].images(episode, frames, config.image_size, config.patch), strict=True):
            assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    indices = [(i, i * 7 % int(mp4.cumulative[-1])) for i in range(6)]
    for x, y in zip(mp4.__getitems__(indices), fast.__getitems__(indices), strict=True):
        assert all(torch.equal(p, q) for a, b in zip(x['segments'], y['segments']) for fa, fb in
                   zip(a['images'], b['images']) for p, q in zip(fa, fb))


def test_packed_videos_must_match_the_export(dataset, packed, config, tmp_path, catalog, pairs):
    with pytest.raises(ValueError, match='no packed videos'):
        Samples(catalog, config, pairs=pairs, packed=tmp_path)
    copy = tmp_path / dataset.parent.name / dataset.name
    shutil.copytree(packed / dataset.parent.name / dataset.name, copy)
    table = pq.read_table(copy / 'episodes.parquet').to_pylist()
    table[1]['length'] += 1
    pq.write_table(pa.Table.from_pylist(table), copy / 'episodes.parquet')
    with pytest.raises(ValueError, match='different version'):
        Samples(catalog, config, pairs=pairs, packed=tmp_path)


def test_each_camera_decodes_from_its_own_keyframe():
    # Camera 0 keys on even rows, camera 1 on odd rows, of an episode starting at row 10.
    keyframe = np.zeros((20, 2), dtype=bool)
    keyframe[10::2, 0] = keyframe[11::2, 1] = keyframe[10, 1] = True
    assert first_keyframes(keyframe, 10, 15).tolist() == [14, 15]
    assert first_keyframes(keyframe, 10, 10).tolist() == [10, 10]
    with pytest.raises(ValueError, match='keyframe'):
        first_keyframes(keyframe, 11, 11)


def test_sharded_catalog(dataset, tmp_path):
    root = tmp_path / 'export'
    layout = root / 'source' / 'piece' / dataset.name
    shutil.copytree(dataset, layout)
    index = build_catalog(tmp_path / 'catalog.parquet', [dict(source='source', path=layout)])
    assert index.trajectories[0].path == layout
    assert index.trajectories[0].storage_id == f'source/piece/{dataset.name}'


def test_node_cache(config, tmp_path, catalog):
    expected = Samples(catalog, config, num_refs=0)
    for _ in range(2):
        cached = Samples(catalog, config, num_refs=0, node_cache=tmp_path / 'node')
        assert not cached.sources[0].states.flags.writeable
        for i in (0, 5, 49):
            a, b = expected[(i, i)], cached[(i, i)]
            torch.testing.assert_close(a, b)
