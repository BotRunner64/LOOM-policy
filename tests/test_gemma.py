"""Offline transfer tests with real Gemma layers and small synthetic weights."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from loom_policy import train
from loom_policy.config import Config
from loom_policy.data import Samples, collate
from loom_policy.eval import load_model
from loom_policy.model import LoomPolicy

pytest.importorskip('transformers', minversion='5.27.1')
from safetensors.torch import save_file
from loom_policy import gemma


@pytest.fixture
def small_gemma(monkeypatch):
    def vision():
        return gemma.Gemma4VisionConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=2, head_dim=16, position_embedding_size=16, use_clipped_linears=True)

    def backbone():
        return gemma.Gemma4TextConfig(
            hidden_size=48, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
            num_key_value_heads=1, num_kv_shared_layers=2, hidden_size_per_layer_input=8,
            layer_types=['sliding_attention', 'full_attention'] * 2, head_dim=16, global_head_dim=32,
            use_bidirectional_attention='all', use_double_wide_mlp=True, use_cache=False,
            vocab_size=8, vocab_size_per_layer_input=8)

    monkeypatch.setattr(gemma, 'vision_config', vision)
    monkeypatch.setattr(gemma, 'backbone_config', backbone)


def save_gemma(model, path):
    tensors = {'model.vision_tower.' + k: v for k, v in model.vision.tower.state_dict().items()}
    if model.config.variant == 'gemma_vision_backbone':
        tensors.update({'model.language_model.' + k: v for k, v in model.trunk.state_dict().items()})
    save_file(tensors, path)


@pytest.mark.parametrize('variant', ['gemma_vision', 'gemma_vision_backbone'])
def test_e2b_presets(variant):
    presets = Path(__file__).resolve().parents[1] / 'configs'
    config = Config.load(presets / f'{variant}.json')
    assert config == replace(Config.load(presets / 'rebot_observation.json'), variant=variant)
    assert config.gemma_weights == 'google/gemma-4-E2B'
    with torch.device('meta'):
        model = LoomPolicy(config)
    assert model.vision.tower.config.patch_size == config.patch == 16
    assert len(model.vision.tower.encoder.layers) == 16
    if variant == 'gemma_vision':
        assert len(model.trunk) == 25
    else:
        assert len(model.trunk.layers) == 35
        assert model.trunk_in.out_features == 1536
        assert not any('embed_tokens' in k for k in model.state_dict())


@pytest.mark.parametrize('variant', ['gemma_vision', 'gemma_vision_backbone'])
def test_gemma_transfer_and_reload(small_gemma, config, dataset, tmp_path, variant):
    torch.manual_seed(123)
    config = replace(config, variant=variant, gemma_weights=None)
    source = LoomPolicy(config)
    source.vision.tower.encoder.layers[0].mlp.up_proj.input_min.fill_(-5.)
    weights = tmp_path / 'model.safetensors'
    save_gemma(source, weights)
    config = replace(config, gemma_weights=str(tmp_path))
    model = LoomPolicy(config)
    weights.unlink()
    torch.testing.assert_close(model.vision.tower.state_dict(), source.vision.tower.state_dict())
    if variant == 'gemma_vision_backbone':
        torch.testing.assert_close(model.trunk.state_dict(), source.trunk.state_dict())

    rng = np.random.default_rng(0)
    samples = [Samples([dataset], config, num_refs=n).sample(rng) for n in (0, 2)]
    batch = collate(samples)
    batch['prefix_lengths'] = torch.tensor([1, 3])
    loss, actions = model(batch)
    assert actions.shape == (2, config.horizon, 20) and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.vision.tower.patch_embedder.input_proj.weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        expected = model(batch)[1]
        single = model(collate(samples[:1]))[1]
        torch.testing.assert_close(single[0], expected[0], atol=1e-5, rtol=1e-4)

    path = tmp_path / 'policy.pt'
    torch.save({'config': config.to_dict(), 'model': model.state_dict()}, path)
    restored = load_model(path, 'cpu')
    torch.testing.assert_close(restored(batch)[1], expected)
    fresh = LoomPolicy(config, load_gemma=False)
    train.initialize_from_pretrained(fresh, path)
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


def test_gemma_resume_offline(small_gemma, config, dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    config = replace(config, variant='gemma_vision_backbone', horizon=51, epochs=2, max_refs=0,
                     global_batch_size=10, gemma_weights=str(tmp_path / 'model.safetensors'))
    plan = tmp_path / 'config.json'
    plan.write_text(json.dumps(config.to_dict()))
    source = LoomPolicy(config, load_gemma=False)
    save_gemma(source, config.gemma_weights)
    args = ['--data', str(dataset), '--output', str(tmp_path / 'run')]
    train.main([*args, '--config', str(plan), '--stop-at-epoch', '1'])
    Path(config.gemma_weights).unlink()
    train.main(args)
    state = torch.load(tmp_path / 'run/last.pt', weights_only=True)
    assert state['step'] == 2 and state['config']['variant'] == config.variant
    assert not torch.equal(state['model']['trunk.norm.weight'], source.trunk.norm.weight)
