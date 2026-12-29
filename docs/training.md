# Train and evaluate on ReBot Packing

A **plan** defines the learning-rate schedule and global batch size. A **job**
runs part or all of that plan. To run the first 25 epochs of a 100-epoch
experiment, use `--stop-at-epoch 25`. Setting `epochs=25` instead would move the
start of the final ten epochs of decay from epoch 90 to epoch 15.

## Choose a preset

[Install the environment](../README.md#try-it-without-a-robot) and run the
commands from the repository root. Both ReBot presets use one frame of
absolute arm states, three views and an instruction. Both predict 50
[relative actions](policy.md#one-base-for-all-50-targets) and train with
0–6 known actions.

| Preset | Epochs | Peak learning rate | Global batch | Normalization |
| --- | ---: | ---: | ---: | --- |
| [ReBot observation](../configs/rebot_observation.json) | 1 | `3e-4` | 128 | Estimate from training samples |
| [Packing WSD](../configs/rebot_packing_2b_gbs128_wsd.json) | 100 | `1e-4` | 128 | Read the configured `norm_stats.json` |

For a one-epoch run, use the [README commands](../README.md#train-and-evaluate).
For training across sources with two observations, use the
[pretraining preset](pretraining.md).

**Data.** Pass one [LOOM-data catalog](https://github.com/BotRunner64/LOOM-data/blob/main/docs/contract/catalog.md)
to `--data`. Validation uses a separate catalog via `--val-data`. Use stable
storage IDs across both catalogs so the loader can detect shared episodes.
Each catalog selects all its trajectory layouts in order. The loader checks
episode membership and lengths and converts IDs to array positions once at
startup. Use all three [ReBot views](inference.md#prepare-an-observation)
for the controller. At least one episode must have 51 or more frames.

LOOM-data reads the layout metadata and `annotations.parquet`. Each window
receives the goal once, then each subtask at its first observed frame.
Missing labels add no tokens. Restart the loader after relabeling.

Resume with the same catalog, ordered pool and pair table. For a run started
from a directory or a JSON list, resume with that run's original code snapshot
and inputs. To reuse weights in a new catalog run, use `--init-from` and a
fresh output directory.

With `max_refs=0` no pair file is needed. For catalog reference sampling,
pass `--pairs /data/pairing/pairs.parquet --set max_refs=2`. Use one
[relation](https://github.com/BotRunner64/LOOM-data/blob/main/docs/contract/pairing.md)
per file. The sampler accepts any relation name and requires two distinct
trajectories with measured state. It draws a window anywhere in the reference,
so a self-pair could expose the target's future actions. A target with no
candidates receives no references during training. Evaluation with a fixed
`--refs` count requires enough candidates for each sampled target.

**Normalization.** The Packing preset points to a file in a sibling
`openpi_rebot` checkout. Check that `rebot_quantile_stats` points to statistics
for your data. The commands below use `--set rebot_quantile_stats=null` so
they work without that checkout. **Omit this override to reproduce the
file-based preset.** The estimator uses 2,000 samples by default. Both paths
use the 1st and 99th percentiles for positions and grippers and leave rotations
unscaled. The checkpoint stores the resulting statistics.

## Start a new run

Choose a **fresh output directory**. The trainer
loads [defaults](../loom_policy/config.py), then `--config`, then the
JSON values in one `--set key=value key=value` list.

```bash
torchrun --standalone --nproc-per-node=8 -m loom_policy train \
  --config configs/rebot_packing_2b_gbs128_wsd.json \
  --data data/packing.parquet --output runs/packing-wsd --stop-at-epoch 25 \
  --set rebot_quantile_stats=null
```

For a single GPU, replace `torchrun --standalone --nproc-per-node=8 -m loom_policy`
with `loom-policy`. Check that PyTorch can see the GPUs before launching;
the trainer falls back to CPU if CUDA is unavailable.

## Resume a run

Reuse the output directory of the run you want to continue. After the
first job above, this command trains **25 more epochs**, ending at epoch 50:

```bash
torchrun --standalone --nproc-per-node=8 -m loom_policy train \
  --data data/packing.parquet --output runs/packing-wsd --stop-at-epoch 50
```

Remove `--stop-at-epoch` to finish the plan. Do not run two trainers
against the same output directory.

- **What resumes:** if `last.pt` exists, its model, statistics, optimizer,
  config and sample cursor take precedence. The trainer ignores `--config` and
  `--set`, even after the run has finished.
- **What to keep fixed:** supply the same data version and directory order.
  The trainer checks the anchor count and ordered episode identities and
  lengths. It does not hash every frame. Supply `--packed` again if needed.
- **What can change:** GPU count and `--micro-batch-size` affect this job's
  partition, not the global batch. The shuffle and prefix lengths follow
  global progress, so changing the partition does not redraw them.

### Check progress and batch size

An anchor is an observation with a complete future window in the same
episode. A 60-frame episode provides 10 anchors for a horizon of 50.
The trainer shuffles all anchors once per epoch and keeps the short final
batch. The original Packing export had 115,888 anchors: 905 full updates
of 128 plus one update of 48, or 90,600 updates over 100 epochs.

For a full update, accumulation rounds equal
`ceil(global_batch_size / (ranks × micro_batch_cap))`. At the ReBot cap of
16, two GPUs need four rounds, four need two and eight need one. With 16 GPUs
each rank takes eight samples in one round. If memory is tight, lower
`--micro-batch-size`; do not change the global batch to fit a different job.

Check the startup `Plan:` and `Job:` line against your expected step range.
The output directory contains the effective `config.json` and an append-only
`metrics.jsonl` with `step`, `epoch`, `loss`, `lr`, `samples_per_s` and batch
details. A log entry is not a checkpoint: after interruption the trainer
replays work since the most recent save.

## Extend the schedule

Packing uses warmup, stable learning rate and decay (WSD). The rate climbs
to `1e-4` over half an epoch, stays there through epoch 90, then decays by
cosine over the last ten epochs. The trainer saves `last.pt` every 500
updates and at the job stop.

To extend the plan to 150 epochs, add `--wsd-end-epoch 150` when resuming
at or before epoch 90. Decay now starts at epoch 140. The current cursor
must be at or before the decay boundary of **both** the old and new plans.

To keep both options open, stop at epoch 90 with `--stop-at-epoch 90`.
Once the job exits, copy its checkpoint to a new directory **before**
continuing the original run:

```bash
mkdir runs/packing-150 &&
  cp runs/packing-wsd/last.pt runs/packing-150/last.pt &&
  torchrun --standalone --nproc-per-node=8 -m loom_policy train \
    --data data/packing.parquet --output runs/packing-150 --wsd-end-epoch 150
```

If the only checkpoint you have is already past epoch 90, you cannot use
it to extend the original 100-epoch schedule.

## Evaluate a checkpoint

```bash
loom-policy eval --checkpoint runs/packing-wsd/last.pt --data data/packing.parquet
```

By default, [evaluation](../loom_policy/eval.py) samples 32 batches of 16
windows with no prefix or references. It prints one JSON record per reference
count. `loss` is L1 error in normalized feature space. The other metrics
average errors across both arms and the entire horizon:

| Metric | Meaning |
| --- | --- |
| `translation_m` | Euclidean distance in meters |
| `rotation_deg` | Angle between predicted and recorded orientations in degrees |
| `gripper` | Absolute difference in openness |

Use separate held-out data to measure generalization. Training-set scores
only measure fit, and neither measures closed-loop task success. To compare
[reference counts](inference.md#cache-reference-demonstrations), add
`--pairs data/pairs.parquet --refs 0 1 2`. Each sampled target needs at least
two candidate references. Drawing
references consumes random numbers, so the runs need not use identical
windows even with the same seed. To test adaptation instead of open-loop
fit, see the [matched trial design](policy.md#does-the-reference-help).
