# Where does vision–language pretraining help LOOM?

Two policies can reach the same success rate on a packing task, yet one
may need far fewer demonstrations to get there. Would starting with a
pretrained vision encoder be enough to save those demonstrations? Would
using the pretrained backbone save more?

![LOOM uses image patches and its own transformer. The first variant takes the vision encoder from Gemma 4. The second keeps that encoder and also takes the backbone from Gemma 4.](pretraining-study.svg)

All three policies use one current frame, the absolute robot state, no
references and a 50-frame action horizon in these ReBot presets. The two
transfer runs start from the [Gemma 4 E2B base checkpoint](https://huggingface.co/google/gemma-4-E2B).
Closed-loop success rates have yet to be measured.

| Preset | Image tokens | Backbone |
| --- | --- | --- |
| [LOOM](../configs/rebot_observation.json) | Linear patch embeddings | LOOM |
| [Vision only](../configs/gemma_vision.json) | Gemma 4 E2B encoder | LOOM |
| [Vision + backbone](../configs/gemma_vision_backbone.json) | Gemma 4 E2B encoder | Gemma 4 E2B transformer |

## Run the variants

From the repository root, install the optional dependency and use a separate
output directory for each run. Replace `data/packing` with your LOOM-data export.

```bash
python -m pip install -e ".[gemma]"
for variant in rebot_observation gemma_vision gemma_vision_backbone; do
  loom-policy train --config "configs/$variant.json" \
    --data data/packing --output "runs/$variant"
done
```

Both Gemma presets fine-tune all transferred layers. A fresh run downloads
the single `model.safetensors` file into the Hugging Face cache. For offline
training, append `--set 'gemma_weights="/path/to/model.safetensors"'`.
Use `--set gemma_weights=null` for the random initialization control. Resume
and evaluation read the saved policy directly.

To include robot-data pretraining, run the [pretraining preset](pretraining.md)
with `--set 'variant="gemma_vision"'` or `--set 'variant="gemma_vision_backbone"'`.
Start the matching ReBot run with `--init-from /path/to/pretrain/last.pt`.
Each run needs its own output directory. Use `--micro-batch-size 1` if memory
is tight. Gradient accumulation preserves the global batch size.

## What gets transferred?

![Both variants encode three views, one absolute state and an instruction with a shared Perceiver reader.](gemma-encode.svg)

For a 192 × 256 view, the [vision adapter](../loom_policy/gemma.py) passes
all 192 contextualized 16 × 16 patches to the reader. It takes the features
before Gemma's spatial pooling, normalizes them and projects them to the
reader width. Camera and time embeddings still come from LOOM. If you enable
references outside this comparison, they share the same image encoder.

![The same 306 tokens pass through either the 2560-wide LOOM transformer or the 1536-wide Gemma backbone. Only the last 50 tokens enter the action head.](gemma-decode.svg)

The second variant feeds the reader latents and action slots into the 35
Gemma transformer layers. All slots attend in both directions across the
whole sequence. The layers keep their rotary positions, shared keys and
values, and per-layer projections of the continuous inputs. LOOM still
encodes the instruction bytes in the reader, so the policy omits Gemma's
vocabulary tables and language head. Both variants use the same action
targets, prefix masking and L1 loss as [LOOM](policy.md).

The first difference in [`decode`](../loom_policy/model.py) is the width
of `trunk_in`. The two paths return the same shape. For example, with three
committed steps, `prefix_proj` replaces the content of slots 1–3. Training
scores slots 4–50. At deployment, [`Policy.act`](../loom_policy/policy.py)
keeps those first three absolute targets and converts the other 47 relative
actions into absolute targets using the current state.

## Why make two comparisons?

Going straight from LOOM to the full Gemma 4 variant would change how the
policy sees the scene and how it uses that information to predict actions.
The **vision-only** variant separates those changes.

- **LOOM → Vision only.** LOOM embeds image patches directly before the
  [Perceiver reader](policy.md#where-the-two-episodes-meet). Replace that
  step for the current observation with the pretrained Gemma 4 vision
  encoder. Keep the LOOM backbone. Can the policy now learn the task
  from fewer demonstrations?
- **Vision only → Vision + backbone.** Keep the same Gemma 4 vision encoder
  and replace the LOOM transformer with the Gemma 4 backbone. Does this
  reduce the amount of task data needed beyond the gain, if any, from
  the encoder?

These comparisons test which **components** are worth transferring.
They change architecture as well as initialization. To isolate the effect
of pretrained **weights**, compare each transferred component with a
randomly initialized copy of the same architecture.

## What would count as a gain?

Choose a task success threshold before training. At each demonstration
count, give all three policies the same subset of task episodes. Keep
[robot-data pretraining](pretraining.md), the post-training update budget
and the action targets matched. Use no reference episodes, so the policies
cannot draw on extra demonstrations at inference.

Plot **closed-loop task success** against **the number of distinct
post-training demonstrations**. Test the same held-out starting conditions
and repeat across training seeds. Read across the plot at the chosen
success threshold: the policy that reaches it with fewer demonstrations
is more data-efficient at that threshold.

If two policies converge to the same success rate as data grows, an
early advantage can still matter when demonstrations are scarce. If one
never reaches the threshold, report that it did not reach it within the
tested range. A lower [offline action loss](training.md#evaluate-a-checkpoint)
alone cannot tell us how many demonstrations the robot needs.
