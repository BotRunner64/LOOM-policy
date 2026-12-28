"""One flat config for data, model and training; stored in every checkpoint."""
from dataclasses import asdict, dataclass, fields
import json


@dataclass
class Config:
    # Segments. All counts are in 30 fps frames.
    image_size: tuple = (192, 256)   # pixel area budget per view
    obs_stride: int = 10             # observation subsampling step (open question in the design)
    current_frames: int = 2          # observed frames of the current segment, ending at t
    absolute_state: bool = False     # encode the observed 26D contract state at each frame
    rebot_quantile_stats: str | None = None  # openpi ReBot norm_stats.json for the training dataset
    ref_frames: int = 32             # observed frames of one reference segment, at most
    max_refs: int = 0                # training draws 0..max_refs reference segments per sample
    horizon: int = 50                # action slots: frames t+1 .. t+horizon
    max_text_tokens: int = 256        # per frame, including text prefixes

    # Model.
    gemma_weights: str = 'google/gemma-4-E2B'  # Hub ID, local directory or safetensors path
    patch: int = 16
    dim: int = 512
    heads: int = 8
    num_latents: int = 256           # one budget for current, another for all references together
    reader_blocks: int = 2           # each: one cross-attention + reader_self_layers self-attention
    reader_self_layers: int = 2

    # Training.
    max_prefix_len: int = 4          # upper bound on known actions, always leaving one frame to predict
    batch_size: int = 32
    global_batch_size: int = 128  # fixed samples per update; batch_size caps each rank's micro-batch
    epochs: int = 1            # full shuffled passes through all eligible training anchors
    warmup_epochs: float = 0.005
    decay_epochs: float = 0.1
    lr: float = 3e-4
    vision_lr: float | None = None
    backbone_lr: float | None = None
    weight_decay: float = 0.05
    adam_beta2: float = 0.999
    grad_clip: float = 1.0
    workers: int = 8
    seed: int = 0
    stats_samples: int = 2000        # samples used to estimate the normalization statistics
    log_every: int = 50
    save_every: int = 1000
    milestone_every: int = 0
    keep_previous_after_decay: bool = False
    val_every: int = 0
    val_samples: int = 8192

    def __post_init__(self):
        self.image_size = tuple(self.image_size)
        if min(self.log_every, self.save_every, self.val_samples) < 1 or min(self.val_every, self.milestone_every) < 0:
            raise ValueError('Invalid log, checkpoint or validation interval/count')
        if any(rate is not None and not 0 < rate < 1 for rate in (self.lr, self.vision_lr, self.backbone_lr)):
            raise ValueError('Learning rates must be in (0, 1)')
        if self.patch != 16:
            raise ValueError('Gemma 4 E2B requires patch=16')
        if not isinstance(self.gemma_weights, str) or not self.gemma_weights:
            raise ValueError('gemma_weights must be a Hub ID or local path')
        if type(self.max_text_tokens) is not int or self.max_text_tokens < 1:
            raise ValueError('max_text_tokens must be a positive integer')
        if any(type(n) is not int or n < 1 for n in (self.batch_size, self.global_batch_size, self.epochs)):
            raise ValueError('batch sizes and epochs must be positive integers')
        if not (self.warmup_epochs >= 0 and self.decay_epochs > 0
                and self.warmup_epochs + self.decay_epochs <= self.epochs):
            raise ValueError('WSD warmup and decay must fit within the epoch plan')
        if self.rebot_quantile_stats and not self.absolute_state:
            raise ValueError('ReBot quantiles require absolute 26D observations')
        if type(self.max_prefix_len) is not int or self.max_prefix_len < 0 or self.horizon < 1:
            raise ValueError('max_prefix_len must be a nonnegative integer and horizon must be positive')
        if self.num_latents < 1 or self.max_refs > self.num_latents:
            raise ValueError('num_latents must be positive and cover at least one latent per sampled reference')
        if (len(self.image_size) != 2 or any(size < 1 or size % self.patch for size in self.image_size)
                or self.heads < 1 or self.dim < 1 or self.dim % self.heads):
            raise ValueError('image_size must be a multiple of patch, dim a multiple of heads')

    @classmethod
    def from_checkpoint(cls, values):
        """The config stored in a checkpoint; keys of options that no longer exist are ignored."""
        if 'max_text_tokens' not in values:
            raise ValueError('Incompatible checkpoint. This policy requires Gemma token embeddings.')
        return cls(**{f.name: values[f.name] for f in fields(cls) if f.name in values})

    @classmethod
    def load(cls, path=None, overrides=()):
        """Defaults, then a JSON file, then `key=value` overrides (values parsed as JSON)."""
        values = json.loads(open(path, encoding='utf-8').read()) if path else {}
        for item in overrides:
            key, _, value = item.partition('=')
            values[key] = json.loads(value)
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown config keys: {sorted(unknown)}')
        return cls(**values)

    def to_dict(self):
        return asdict(self)
