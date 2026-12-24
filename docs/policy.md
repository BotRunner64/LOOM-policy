# How LOOM uses a reference trajectory

A robot slides a box across a table. Later, it needs to pick up a cup.
The box trajectory gives the wrong answer to “where should the hand go
next?” It may still answer a useful question: **when the hand moves
forward, what does that look like in this camera?**

LOOM gives one policy access to both episodes. The current episode defines
the task and the starting pose. The other episode is an optional reference.
The policy learns from recorded motion across datasets. At deployment the
weights stay fixed; changing the reference changes the information available
to the policy.

## Which differences can geometry remove?

Consider the same 5 cm approach recorded in three ways. The gripper's
local +x axis points from the wrist toward the working end of the tool.
Assume the motion is parallel to the image plane.

| What changes? | Motion in the image | Motion in the hand's coordinates |
| --- | --- | --- |
| Original recording | Right | +5 cm along x |
| Express every pose in a different fixed world frame | Right | +5 cm along x |
| Rotate the camera 180° about its optical axis | Left | +5 cm along x |

The second row is a bookkeeping problem. For each arm, LOOM expresses a
target pose relative to a base pose. If a dataset applies the same rigid
transform `G` to both poses, it cancels:

```text
inverse(G · base) · (G · target) = inverse(base) · target
```

This lets datasets keep their own world origins and axes. They still need
a [common definition of the hand frame](https://github.com/BotRunner64/LOOM-data/blob/main/docs/contract/export-contract.md).
The [geometry test](../tests/test_geometry.py) rotates and translates an
entire trajectory and checks that every relative target stays unchanged.

The third row is a perception problem. Changing pose coordinates cannot
undo a camera rotation. A reference pairs images with measured hand states,
so the network can see which image displacement accompanied a known motion.
A single motion gives evidence about that direction, not a complete camera
calibration.

## Where the two episodes meet

![A shared reader encodes the current episode and an optional reference independently. Only the transformer mixes their latents with the future action slots.](policy.svg)

### Read each episode separately

A **segment** is a window of synchronized images, arm states and instruction
text. The [data loader](../loom_policy/data.py) gives each segment its own
time origin. For example, the last frame of the box recording is offset
zero in that recording. It does not come ten frames before the cup task.

| Segment | Example offsets at 30 Hz | What a token can describe |
| --- | --- | --- |
| Current, two-frame preset | −10, 0 | The cup and the hand's recent motion |
| Reference, 32 observations | −310, −300, …, 0 | How the hand moved while sliding the box |
| Future action slots | +1, +2, …, +50 | When each target should be reached in the current episode |

Within a segment, patches and states at the same instant share a frame
offset. The [Gemma 4 E2B vision tower](../loom_policy/gemma.py) encodes
each view separately. LOOM takes one feature per 16 × 16 patch before
spatial pooling and adds the camera identity.

All instructions share the text modality. The loader groups annotations
at the same frame into one string, with one line per annotation.

```text
Task: Clean the table
Subtask: Pick up the cup
```

The Gemma tokenizer reads the whole string, including the labels, without
a chat template or added special tokens. Token positions run continuously
across lines and restart at each frame. Missing annotations add no lines.
LOOM projects Gemma’s scaled word embeddings from 1,536 to 512 features
and adds the shared text embedding, token position and frame offset.

The [Perceiver reader](../loom_policy/model.py) uses learned queries to
attend to these tokens. Each query produces a summary, or **latent**.
The same weights process both episodes, but no reader query can attend
to the other episode. That is why [`set_references`](inference.md#cache-reference-demonstrations)
can run before the current scene is available.

### Reserve a separate budget for the current scene

Suppose the three views each use a 192 × 256 grid of pixels. With 16 × 16
patches, one reference contributes `32 × 3 × 12 × 16 = 18,432` image tokens
before states and text. Passing all of them to every transformer layer
would make the cost of each prediction depend on the recording length.

Instead, `num_latents` sets two equal budgets. The current segment gets one
to itself. All references divide the other.

| Reference count | Current | Per reference | Action slots | Tokens entering the transformer |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 256 | — | 50 | 306 |
| 1 | 256 | 256 | 50 | 562 |
| 2 | 256 | 128 + 128 | 50 | 562 |
| 3 | 256 | 86 + 85 + 85 | 50 | 562 |

The first reference lengthens the sequence. Adding a second cuts the first
from 256 latents to 128, while the current view keeps all 256. Longer
recordings still cost more to **encode**, and a fixed summary can lose
detail. Changing the number of references also changes the allocation, so
replace the whole reference set when it changes.

### Predict all future poses together

In [`LoomPolicy.decode`](../loom_policy/model.py), the summaries and 50
time-stamped action slots enter one full-attention transformer. This is
the first point where the box trajectory can influence the cup prediction.
Each slot can attend to every segment and every other slot. The same output
head reads each slot, producing a `[50, 20]` chunk in one pass.

The [default model](../loom_policy/config.py) projects the reader’s 512
features to the Gemma backbone’s width of 1,536. All 35 layers use
bidirectional attention over the unpadded sequence. The latent vectors
and action slots have no vocabulary IDs, so the backbone uses its learned
per-layer context projection without the per-layer token lookup. The
policy has no language generation head. The [default model test](../tests/test_gemma.py)
checks the total of 2,471,122,196 parameters.

## One base for all 50 targets

The input describes what **just happened**. The output describes where
each hand should be **relative to now**. At frame 120 the distinction is:

| Quantity | Base pose | Target pose |
| --- | --- | --- |
| Relative observation at 110 | Frame 100 | Frame 110 |
| Relative observation at 120 | Frame 110 | Frame 120 |
| First action | Frame 120 | Frame 121 |
| Last action | Frame 120 | Frame 170 |

If a hand moves 1 cm forward per frame without rotating, the first three
action targets are **1, 2 and 3 cm**. Frame 123 can be reconstructed from
frame 120 without accumulating errors from the first two predictions.

Each arm contributes three translation values, the first two rotation
columns and the target gripper openness. Openness is never differenced.
[`compose`](../loom_policy/geometry.py) reconstructs each rotation and
applies the predicted transform to the current pose. The [Python API](inference.md)
therefore returns 26 absolute values per frame.

The multi-dataset preset uses relative observations as in the table.
The ReBot presets take a single **absolute** observation instead. Their
action targets still use the same relative representation.

## How can a reference become useful?

Training supervises the **current episode's future measured states**.
It never asks the model to reproduce the reference. The loss is the mean
absolute error on normalized actions at unknown future slots. A reference
is useful to that objective only insofar as it helps predict those targets.

All shipped presets use `max_refs=0`. To exercise the reference path in a
new [multi-dataset run](pretraining.md#launch-on-eight-gpus), add
`--set max_refs=2`. The sampler draws a count from 0 through 2 and uses
distinct other episodes from the same dataset, limited by availability.
With zero references the policy must act on the current episode alone.

**Same dataset is a proxy for same setup.** The sampler does not verify
camera placement, robot configuration or task identity. If one dataset
mixes camera mounts, an episode from the same dataset may give the wrong
visual cue. If the current scene already reveals the setup, the policy
may learn to ignore the reference.

## Does the reference help?

Freeze one checkpoint. For each task and initial scene, repeat the trial
under three conditions. Keep reference length, task and motion comparable
between the two reference conditions. For the camera example, record the
same movement from both camera orientations.

| Test setup | No reference | Matching reference | Mismatched reference |
| --- | --- | --- | --- |
| Seen during training | Baseline on new episodes | Another episode in this setup | Same motion in a different setup |
| Held out from training | Direct transfer | Another episode in the held-out setup | Same motion in a different setup |

Measure **closed-loop task success** separately for each row. Keep test
episodes and reference episodes distinct, and exclude both from training.

- **Matching vs. none:** does a relevant recording improve success over the
  same policy acting alone?
- **Matching vs. mismatched:** does the setup matter, or does any extra
  trajectory help? A gap here alone could mean that a mismatch hurts.

The [model tests](../tests/test_model.py) verify that reference inputs can
change outputs and that caching preserves the computation. [Offline evaluation](training.md#evaluate-a-checkpoint)
measures prediction errors on sampled windows. Neither establishes a gain
in closed-loop success or implements the matched trial above.
