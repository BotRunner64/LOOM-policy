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
