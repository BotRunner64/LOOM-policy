"""Exercise catalog identity, pairing and resume across sources."""
import json
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from loom_data import pairing
from loom_data.catalog import build_catalog
from loom_policy.data import Samples
from loom_policy.train import epoch_data_id


def test_catalog_move_and_resume(dataset, config, tmp_path):
    path = tmp_path / 'catalog.parquet'
    entry = dict(path=dataset, source='robot', storage_id='robot/first')
    first = build_catalog(path, [entry])
    indexed = Samples(first, config, num_refs=0, node_cache=tmp_path / 'node')
    moved = tmp_path / 'moved'
    shutil.copytree(dataset, moved)
    updated = build_catalog(path, [dict(entry, path=moved)])
    reloaded = Samples(updated, config, num_refs=0)
    for i in [0, 35, 96]:
        torch.testing.assert_close(indexed[i, i], reloaded[i, i])
    assert epoch_data_id(reloaded) == epoch_data_id(indexed)
    assert first.overlaps(updated)
    independent = build_catalog(tmp_path / 'second.parquet', [dict(entry, path=moved)])
    assert first.overlaps(independent)
    unrelated = build_catalog(tmp_path / 'third.parquet', [dict(entry, path=moved, storage_id='robot/new')])
    assert not first.overlaps(unrelated)  # Same integers and local names in different storages.
    assert independent.overlaps(unrelated)  # Same physical layout despite different storage IDs.
    with pytest.raises(ValueError, match='requires --pairs'):
        Samples(updated, config)


def test_cross_layout_pairs(dataset, config, tmp_path):
    other = tmp_path / 'umi'
    shutil.copytree(dataset, other)
    catalog = build_catalog(tmp_path / 'catalog.parquet',
                            [dict(path=dataset, source='robot'), dict(path=other, source='umi')])
    path = tmp_path / 'pairs.parquet'
    pairing.write_pairs(path, catalog, [dict(target=0, type='custom_relation', reference=7)])
    samples = Samples(catalog, config, num_refs=1, pairs=path)
    assert samples.pairs.get(0, 0).tolist() == [[1, 2]]
    assert not len(samples.pairs.get(0, 1))
    assert not len(samples.pairs.get(1, 2))
    # The chosen window must use the second source even though local IDs coincide.
    samples.sources[0].states[:] = float('nan')
    sample = samples[0, 0]
    assert len(sample['segments']) == 2
    assert torch.isfinite(sample['segments'][1]['state']).all()
    with pytest.raises(ValueError, match='0 episodes'):
        samples[0, 50]
    samples.num_refs = None
    assert len(samples[1, 50]['segments']) == 1
    pairing.write_pairs(path, catalog, [dict(target=0, type='custom_relation', reference=8)])
    changed = Samples(catalog, config, num_refs=1, pairs=path)
    assert epoch_data_id(changed) != epoch_data_id(samples)
    pairing.write_pairs(path, catalog, [dict(target=0, type='另一种关系', reference=7)])
    renamed = Samples(catalog, config, num_refs=1, pairs=path)
    assert renamed.pairs.get(0, 0).tolist() == [[1, 2]]
    assert epoch_data_id(renamed) != epoch_data_id(samples)
    pairing.write_pairs(path, catalog, [dict(target=0, type='custom_relation', reference=0)])
    with pytest.raises(ValueError, match='different reference trajectory'):
        Samples(catalog, config, pairs=path)


def test_sampler_checks_trajectory_inputs_independently_of_relation_name(dataset, config, tmp_path):
    pq.write_table(pa.table({'image_id': ['item'], 'path': ['item.png']}), tmp_path / 'images.parquet')
    catalog = build_catalog(tmp_path / 'catalog.parquet', [
        dict(path=dataset, source='robot'), dict(path=tmp_path, source='photos', type='image')])
    image = int(catalog.ids[-1])
    path = tmp_path / 'pairs.parquet'
    for target, reference, column in [(0, image, 'reference'), (image, 0, 'target')]:
        pairing.write_pairs(path, catalog, [dict(target=target, type='custom', reference=reference)])
        with pytest.raises(ValueError, match=f'{column} IDs must identify trajectories'):
            Samples(catalog, config, pairs=path)
    pairing.write_pairs(path, catalog, [dict(target=0, type=k, reference=1) for k in ('a', 'b')])
    with pytest.raises(ValueError, match='one relation'):
        Samples(catalog, config, pairs=path)


def test_catalog_checkpoint_resume(dataset, config, tmp_path, monkeypatch):
    from loom_policy import train

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    config.max_refs = 0
    config.global_batch_size = 3
    config.horizon = 51
    cfg = tmp_path / 'config.json'
    cfg.write_text(json.dumps(config.to_dict()))
    path = tmp_path / 'catalog.parquet'
    output = tmp_path / 'run'
    build_catalog(path, [dict(path=dataset, source='robot')])
    args = ['--data', str(path), '--output', str(output), '--config', str(cfg)]
    train.main([*args, '--stop-at-step', '1'])
    train.main([*args, '--stop-at-step', '2'])
    assert torch.load(output / 'last.pt', weights_only=True)['step'] == 2
    other = build_catalog(tmp_path / 'other.parquet', [dict(path=dataset, source='robot')])
    with pytest.raises(SystemExit):
        train.main([*args, '--data', str(other.path)])
