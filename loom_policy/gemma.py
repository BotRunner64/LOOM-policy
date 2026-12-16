"""Gemma 4 E2B components for LOOM's continuous inputs and parallel action slots."""
from pathlib import Path

import torch
from torch import nn

try:
    from transformers import Gemma4TextConfig, Gemma4TextModel, Gemma4VisionConfig, Gemma4VisionModel
except ImportError as exc:
    raise ImportError('Install the Gemma extra with pip install -e ".[gemma]"') from exc


def vision_config():
    return Gemma4VisionConfig(use_clipped_linears=True)


def backbone_config():
    # E2B alternates four local layers and one global layer. Keep their RoPE
    # and KV sharing, but supply full, bidirectional masks for LOOM below.
    return Gemma4TextConfig(
        hidden_size=1536, intermediate_size=6144, num_hidden_layers=35, num_key_value_heads=1,
        layer_types=(['sliding_attention'] * 4 + ['full_attention']) * 7,
        num_kv_shared_layers=20, use_double_wide_mlp=True, use_bidirectional_attention='all',
        use_cache=False, vocab_size=1, vocab_size_per_layer_input=1, bos_token_id=None, eos_token_id=None,
    )


class GemmaVision(nn.Module):
    def __init__(self, dim):
        super().__init__()
        config = vision_config()
        self.tower = Gemma4VisionModel(config)
        self.project = nn.Sequential(nn.LayerNorm(config.hidden_size), nn.Linear(config.hidden_size, dim))

    def forward(self, pixels):
        """Equal-size RGB views -> one reader token per patch, before Gemma's 3x3 pooling."""
        patch = self.tower.config.patch_size
        batch, _, height, width = pixels.shape
        rows, cols = height // patch, width // patch
        patches = pixels.reshape(batch, 3, rows, patch, cols, patch).permute(0, 2, 4, 3, 5, 1)
        patches = patches.reshape(batch, rows * cols, -1).float() / 255
        xy = torch.meshgrid(torch.arange(cols, device=pixels.device),
                            torch.arange(rows, device=pixels.device), indexing='xy')
        positions = torch.stack(xy, -1).reshape(1, rows * cols, 2).expand(batch, -1, -1)
        padding = torch.zeros_like(positions[..., 0], dtype=torch.bool)
        inputs = self.tower.patch_embedder(patches, positions, padding)
        features = self.tower.encoder(inputs, attention_mask=None, pixel_position_ids=positions)
        return self.project(features.last_hidden_state)


class GemmaBackbone(Gemma4TextModel):
    def __init__(self):
        # Only allocate a placeholder row for each unused vocabulary table.
        super().__init__(backbone_config())
        del self.embed_tokens, self.embed_tokens_per_layer

    def get_per_layer_inputs(self, input_ids, inputs_embeds):
        # No token identities for latents or slots. Gemma's project_per_layer_inputs
        # still supplies the learned context projection to each decoder layer.
        return None

    def forward(self, x, mask=None):
        # Override both causal and windowed masks. Padding between latents and
        # slots must neither contribute keys nor change the RoPE distance.
        positions = padding = None
        if mask is not None:
            positions = (mask.long().cumsum(1) - 1).clamp_min(0)
            padding = x.new_zeros(mask.shape).masked_fill(~mask, -torch.inf)[:, None, None, :]
        masks = {'full_attention': padding, 'sliding_attention': padding}
        return super().forward(inputs_embeds=x, position_ids=positions, attention_mask=masks).last_hidden_state


def load_weights(source, vision, backbone=None):
    """Read just the transferred tensors from the official E2B safetensors file."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = Path(source).expanduser()
    if path.is_dir():
        path = path / 'model.safetensors'
    elif not path.is_file():
        path = hf_hub_download(source, 'model.safetensors')
    with safe_open(path, framework='pt', device='cpu') as weights:
        for prefix, module in [('model.vision_tower.', vision.tower), ('model.language_model.', backbone)]:
            if module is not None:
                # Includes the vision clipping bounds and decoder layer scalars.
                module.load_state_dict({k: weights.get_tensor(prefix + k) for k in module.state_dict()})
