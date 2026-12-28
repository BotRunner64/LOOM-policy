# Pretrain LOOM with Gemma 4 E2B on LOOM v2

The [pretraining preset](../configs/loom_v2_pretrain_2b.json) makes one
shuffled pass over the eligible observations in all supplied datasets.
**Datasets contribute in proportion to their usable frames.** A 60-frame
episode supplies 10 training examples and a 150-frame episode supplies 100:
each observation needs 50 more frames in the same episode. The trainer does
not give the two episodes or their sources equal weight.

At frame 120 the model sees views from frames 110 and 120, motion relative
to the preceding observation at each time, and the instruction. It predicts
frames 121–170 [relative to frame 120](policy.md#one-base-for-all-50-targets).
Early in an episode, the loader drops unavailable views and uses frame zero
as the earliest base pose. The preset samples no reference demonstrations
and reveals 0–4 leading targets during training.

## Match videos to the export

`--data` always points to a [LOOM-data export](https://github.com/BotRunner64/LOOM-data/blob/main/docs/contract/export-contract.md).
By default the loader reads MP4s from that export. On a network filesystem,
use `--packed` to read indexed H.264 shards instead of opening MP4s for
random frames. Packing changes where frames come from, not which frames
the model sees.

| Argument | Example for one layout | Supplies |
| --- | --- | --- |
| `--data data/export` | `data/export/<source>/<layout>/meta/info.json` | States, task text, episode metadata and, by default, video |
| `--packed data/packed` | `data/packed/<source>/<layout>/info.json` | Video index and shards only |

If you do not already have a [packed copy](https://github.com/BotRunner64/LOOM-data/blob/main/docs/contract/packed-contract.md),
run this once in the **LOOM-data** environment, substituting your own paths:

```bash
loom-data pack data/export --output data/packed --workers 8
```

Pass the packed **root**, not the layout folder, even for a single dataset.
Each selected layout must have a matching copy. The [loader](../loom_policy/data.py)
checks the format, camera set, ordered episode indices, IDs and lengths,
and total frame count. Repack after changes to videos or episode boundaries.
For text edits, replace only the layout’s `annotations.parquet` and restart the loader.

## Launch on eight GPUs

[Activate the LOOM-policy environment](../README.md#try-it-without-a-robot)
in the repository root. Set the first three paths for your machine. Omit
`--packed "$packed"` to use the original videos.

```bash
data=data/export
packed=data/packed
output=runs/loom-v2-pretrain-2b

torchrun --standalone --nproc-per-node=8 -m loom_policy train \
  --config configs/loom_v2_pretrain_2b.json \
  --data "$data" --packed "$packed" --output "$output"
```

Check the startup plan before waiting for the first metrics. With eight
GPUs and a per-GPU cap of 32, a full update takes four accumulation rounds
to reach the global batch of 1,024.

To [resume](training.md#resume-a-run), rerun against the same output and
data, even if the GPU count changes. For an independent [ReBot run](training.md#start-a-new-run),
choose a different output directory.

## Verify epoch coverage

The trainer estimates normalization statistics from samples. It warms up to
`3e-4` over the first 0.5% of the epoch, holds that rate until 90%, then
applies cosine decay over the final 10%. It logs every 50 updates and saves
every 1,000 updates and at the end.

Compare the final `metrics.jsonl` record with the anchor count in the startup
plan. After one epoch, `epoch` should be 1 and `consumed_samples` should equal
that count. The last update keeps any remaining samples. For example, with
118,639,793 anchors the trainer runs 115,859 full batches of 1,024 and one
batch of 177. The final record should show `step` 115,860 and
`global_batch_size` 177.

## Train one robot-only epoch with ReBot validation

The [GBS 4096 preset](../configs/robot_pretrain_gbs4096.json) starts from the
Gemma snapshot. It uses two observations and no reference demonstrations.
Train the vision tower at a peak of `1e-5`, the Gemma backbone including word
embeddings at `3e-5`, and the new LOOM layers at `3e-4`. All three groups
follow the same warmup, stable phase and decay fractions as the original
preset. These are starting values for a throughput and stability check.

Use a separate output directory for every independent experiment. Set
`GEMMA` to a local snapshot, `DATA` to the ordered export inventory,
`VAL_DATA` to a separate ReBot export and `OUTPUT` to shared storage.
Each row in the JSON inventory contains an absolute `path` to a layout and
its `frames` count. The export can have a piece directory between the source
and layout. Use the same immutable inventory, annotations and videos on resume.

Run [the launcher](../scripts/train_robot.sh) once per node. It defaults to
eight GPUs and uses the platform's PET variables across nodes. On each host
it creates a temporary cache of states and metadata shared by all ranks.
Allow 104 bytes per frame plus headroom for metadata and loading batches.
For 1.04 billion frames reserve at least 128 GiB of shared memory per node
or set `CACHE_ROOT` to a sufficiently large local scratch disk. Each launch
rebuilds its cache. This mode loads MP4s directly.

```bash
export GEMMA=/models/gemma-4-E2B DATA=/data/robot/layouts.json
export VAL_DATA=/data/rebot-validation OUTPUT=/runs/robot-4096
bash scripts/train_robot.sh --stop-at-step 10
bash scripts/train_robot.sh
```

The first invocation saves after ten optimizer steps. Check peak memory,
throughput and the loss before continuing. Adjust `--micro-batch-size` to
fit the hardware. With eight GPUs and a cap of eight, the trainer accumulates
64 rounds per full update. Changing the GPU count or cap preserves the global
batch, data cursor and schedule.

### Tune throughput

The robot launcher enables `--bucket-resolution`. After shuffling the epoch,
each rank reconstructs the same ordering by resized camera dimensions
within one global update. It takes whole microbatches in round-robin order.
Uneven updates fall back to sorting within each rank.
With 512 local samples and a cap of eight, this can replace several small
vision calls per microbatch with one larger call. Every anchor keeps its
original draw position, action prefix and contribution to the global loss.
The order of floating-point accumulation can change. The loader also prepares
the reader padding indices on CPU for batches of current observations.

Pass `--compile-gemma` for blockwise CUDA compilation on a supported PyTorch
installation. The vision blocks accept variable view counts and patch grids.
The trunk specializes to the fixed latent and action sequence. Validation
uses eager execution. Compilation and bucketing are launch options, so repeat
them on resume. Both paths use the same checkpoint keys.

The robot launcher passes `--no-cudnn-sdpa` so a new image batch shape
does not require a cuDNN attention plan. PyTorch can still select Flash,
efficient or math attention. Pass `--cudnn-sdpa` to allow cuDNN again.
The general trainer leaves this setting unchanged by default.

With `--compile-gemma --compile-warmup-steps 2`, the first two updates
of each launch populate compiled graphs. Subsequent cache hits reuse them.
A guard miss runs eagerly instead of pausing the entire job to recompile.
Warmup restarts on resume. If common shapes appear late, they can keep
running eagerly. Increase the warmup period or omit the limit in that case.
Execution order and backend choices can change BF16 rounding. Check both
throughput and validation loss after changing them.

Compare warmed `samples_per_s / world_size` at the same per-rank workload.
Allow at least two updates for AdamW state allocation and DDP bucket setup.
On PyTorch versions that support it, DDP allocates gradient buckets
during backward to reduce overlap with activation memory. The log includes
`samples_per_s_per_gpu` and the UTC Unix timestamp `step_end_utc` before
validation. Check `peak_allocated_gib` and `peak_reserved_gib` across ranks. The
`loader_gap_ms` field reports the largest rank mean per microbatch between
CUDA events bracketing the fetch, excluding the subsequent transfer.
It measures stalls exposed to the GPU. It cannot tell how much time
workers spent decoding ahead of the training loop.

### Validation and recovery

- Every 250 updates and at the end, each rank evaluates part of the same
  8,192 ReBot windows, drawn uniformly without replacement across all eligible
  anchors. Small exports use all available windows. No action prefix is shown.
  The loss averages normalized absolute action errors over all 50 future frames.
  The training statistics also apply to validation. Inspect `val/rebot_action_l1`,
  `val/rebot_translation_mm`, `val/rebot_rotation_deg` and `val/rebot_gripper`.
- `last.pt` and `previous.pt` hold complete resume state. `pre_decay.pt`
  preserves the last point before cooldown. Use the same output path to resume.
  The checkpoint's config overrides a new preset or `--set`.
- `best_rebot.pt` and `milestones/step_*.pt` (every 5,000 steps) omit optimizer
  state. Use them for evaluation or initialization. For final reporting, reserve
  independent episodes from any benchmark used to select the best checkpoint.
- To pause a running job, use `touch "$OUTPUT/STOP"` on the shared filesystem.
  Wait for the trainer to finish the update, save and exit before reallocating
  GPUs. SIGTERM is best effort. A scheduler can kill a job before the save finishes.
