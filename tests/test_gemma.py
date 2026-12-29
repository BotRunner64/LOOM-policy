"""Offline transfer tests with real Gemma layers and small synthetic weights."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from loom_policy import gemma, train
from loom_policy.config import Config
from loom_policy.data import Samples, collate
from loom_policy.eval import load_model
from loom_policy.model import LoomPolicy
from tiny_gemma import save_gemma


def test_e2b_presets():
    presets = Path(__file__).resolve().parents[1] / 'configs'
    for preset in presets.glob('*.json'):
        assert Config.load(preset).gemma_weights == 'google/gemma-4-E2B'
    with torch.device('meta'):
        model = LoomPolicy(Config())
    assert model.vision.tower.config.patch_size == model.config.patch == 16
    assert len(model.vision.tower.encoder.layers) == 16
    assert len(model.trunk.layers) == 35
    assert model.modality.num_embeddings == 3
    assert model.trunk_in.weight.shape == (1536, 512)
    assert model.trunk.embed_tokens.weight.shape == (262144, 1536)
    assert not hasattr(model.trunk, 'embed_tokens_per_layer')
    assert sum(p.numel() for p in model.parameters()) == 2_471_122_196


def test_incompatible_checkpoint_is_rejected_before_model_allocation(tmp_path):
    path = tmp_path / 'old.pt'
    torch.save({'config': {}}, path)
    with pytest.raises(ValueError, match='Gemma token embeddings'):
        load_model(path, 'cpu')


def test_gemma_transfer_and_reload(config, tmp_path, catalog, pairs):
    torch.manual_seed(123)
    source = LoomPolicy(config, load_gemma=False)
    source.vision.tower.encoder.layers[0].mlp.up_proj.input_min.fill_(-5.)
    weights = tmp_path / 'model.safetensors'
    save_gemma(source, weights)
    config = replace(config, gemma_weights=str(tmp_path))
    model = LoomPolicy(config)
    weights.unlink()
    tokenizer = gemma.load_tokenizer(config.gemma_weights)
    torch.testing.assert_close(model.vision.tower.state_dict(), source.vision.tower.state_dict())
    torch.testing.assert_close(model.trunk.state_dict(), source.trunk.state_dict())

    rng = np.random.default_rng(0)
    samples = [Samples(catalog, config, pairs=pairs, num_refs=n).sample(rng) for n in (0, 2)]
    batch = collate(samples)
    batch['prefix_lengths'] = torch.tensor([1, 3])
    seen = []
    model.text_project.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    loss, actions = model(batch)
    torch.testing.assert_close(seen[0], source.trunk.embed_tokens(batch['text']))
    assert actions.shape == (2, config.horizon, 20) and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.trunk.embed_tokens.weight.grad.abs().sum() > 0
    assert model.vision.tower.patch_embedder.input_proj.weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        expected = model(batch)[1]
        single = model(collate(samples[:1]))[1]
        torch.testing.assert_close(single[0], expected[0], atol=1e-5, rtol=1e-4)

    path = tmp_path / 'policy.pt'
    checkpoint = {'config': config.to_dict(), 'model': model.state_dict(), 'tokenizer': tokenizer.to_str()}
    torch.save(checkpoint, path)
    (tmp_path / 'tokenizer.json').unlink()
    restored = load_model(path, 'cpu')
    torch.testing.assert_close(restored(batch)[1], expected)
    fresh = LoomPolicy(config, load_gemma=False)
    train.initialize_from_pretrained(fresh, checkpoint)
    torch.testing.assert_close(fresh.eval()(batch)[1], expected)
    assert fresh.vision.tower.encoder.layers[0].mlp.up_proj.input_min.item() == -5.


def test_backbone_sees_future_slots_and_ignores_padding(small_gemma):
    trunk = gemma.GemmaBackbone()
    x = torch.randn(2, 9, trunk.config.hidden_size, requires_grad=True)
    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    mask[0, 4] = False
    for padding in (None, mask):
        grad, = torch.autograd.grad(trunk(x, padding)[0, 0, 0], x)
        assert grad[0, -1].abs().sum() > 0
        if padding is not None:
            assert grad[0, 4].abs().sum() == 0


def test_gemma_patch_order(small_gemma):
    vision = gemma.GemmaVision(32)
    pixels = torch.randint(256, (2, 3, 32, 48), dtype=torch.uint8)
    inputs = []
    vision.tower.patch_embedder.register_forward_pre_hook(lambda module, args: inputs.append(args))
    assert vision(pixels).shape == (2, 6, 32)
    patches, positions, padding = inputs[0]
    assert not padding.any()
    assert positions[0].tolist() == [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]]
    expected = pixels[:, :, 16:, 16:32].permute(0, 2, 3, 1).flatten(1).float() / 255
    torch.testing.assert_close(patches[:, 4], expected)


def test_gemma_resume_offline(config, tmp_path, monkeypatch, catalog):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    config = replace(config, horizon=51, epochs=2, max_refs=0,
                     global_batch_size=10, gemma_weights=str(tmp_path / 'model.safetensors'))
    plan = tmp_path / 'config.json'
    plan.write_text(json.dumps(config.to_dict()))
    source = LoomPolicy(config, load_gemma=False)
    save_gemma(source, config.gemma_weights)
    args = ['--data', str(catalog.path), '--output', str(tmp_path / 'run')]
    train.main([*args, '--config', str(plan), '--stop-at-epoch', '1'])
    Path(config.gemma_weights).unlink()
    (tmp_path / 'tokenizer.json').unlink()
    train.main(args)
    state = torch.load(tmp_path / 'run/last.pt', weights_only=True)
    assert state['step'] == 2
    tokenizer = load_model(tmp_path / 'run/last.pt', 'cpu').tokenizer
    assert tokenizer.encode('pick the cup', add_special_tokens=False).ids == [3, 4, 5]
    train.main(['--data', str(catalog.path), '--output', str(tmp_path / 'fresh'), '--config', str(plan),
                '--init-from', str(tmp_path / 'run/last.pt')])
    assert not torch.equal(state['model']['trunk.norm.weight'], source.trunk.norm.weight)
