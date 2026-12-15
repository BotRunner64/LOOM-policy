# Where does vision–language pretraining help LOOM?

Two policies can reach the same success rate on a packing task, yet one
may need far fewer demonstrations to get there. Would starting with a
pretrained vision encoder be enough to save those demonstrations? Would
using the pretrained backbone save more?

![LOOM uses image patches and its own transformer. The first variant takes the vision encoder from Gemma 4. The second keeps that encoder and also takes the backbone from Gemma 4.](pretraining-study.svg)

This is a **proposed experiment**. The repository implements the
[LOOM baseline](../loom_policy/model.py). The two Gemma 4 variants are
study designs, not training presets or reported results.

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
