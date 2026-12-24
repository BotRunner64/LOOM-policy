"""Small Gemma layers for CPU tests, including torchrun subprocesses."""
from safetensors.torch import save_file

from loom_policy import gemma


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
        vocab_size=10, vocab_size_per_layer_input=8)


def save_gemma(model, path):
    tensors = {'model.vision_tower.' + k: v for k, v in model.vision.tower.state_dict().items()}
    tensors.update({'model.language_model.' + k: v for k, v in model.trunk.state_dict().items()})
    save_file(tensors, path)


if __name__ == '__main__':
    from loom_policy.cli import main

    gemma.vision_config = vision
    gemma.backbone_config = backbone
    raise SystemExit(main())
