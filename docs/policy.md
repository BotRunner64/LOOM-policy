# From an observation to a queue of targets

[Policy.act](../loom_policy/policy.py) returns one absolute target per future
frame, starting at the **next** frame. At 30 Hz, all three presets return a
`[50, 26]` NumPy array. The last observed state is never part of that array.

## Prepare an observation

For a [single-frame ReBot checkpoint](training.md#choose-a-preset), supply the
latest 26 values as `state` and the three synchronized RGB arrays as shown.
Keep the outer frame dimension even when there is only one observation.

```python
from loom_policy.policy import Policy

policy = Policy("runs/rebot/last.pt")
states = [state]
images = [[top_rgb, left_wrist_rgb, right_wrist_rgb]]
cameras = ["top", "left_wrist", "right_wrist"]
instruction = "Pick up the cup"
chunk = policy.act(states, images, cameras, instruction)
assert chunk.shape == (50, 26)
```

`Policy` defaults to CUDA. Pass `device="cpu"` to load on CPU. The checkpoint
provides the model dimensions, input convention and normalization statistics.

| Argument | What to supply |
| --- | --- |
| `states` | `[frames, 26]` absolute states, oldest first, ending at the current frame. |
| `images` | `images[frame][camera]` as RGB `uint8` arrays of shape `[height, width, 3]`. Views can differ in size. |
| `cameras` | Names in the same order as the views in every frame. Match the checkpoint's training views. |
| `instruction` | A nonempty string. The limit is 256 UTF-8 bytes for ReBot and 640 for pretraining. Longer strings raise an error. |

Use the same layout for observations, queued targets and returned targets.
Each rotation maps end-effector coordinates into the observation's reference
frame. Flatten the matrix **by column** with `rotation.reshape(-1, order="F")`.

| Arm | Position in meters | Rotation matrix | Gripper openness |
| --- | --- | --- | --- |
| Left | `0:3` | `3:12` | `12` |
| Right | `13:16` | `16:25` | `25` |

The [data contract](https://github.com/BotRunner64/LOOM-data/blob/main/docs/contract/export-contract.md)
uses 0 for closed and 1 for open. The Python wrapper does not clip predictions.

For the **two-frame pretraining preset**, supply frames 110 and 120 for an
observation at 120, not frames 119 and 120. The wrapper assumes observations
are already spaced by `obs_stride` (10). Pass the absolute state at frame 100
as `previous` to encode motion from 100 to 110. If omitted, the first pose is
compared with itself. Only supply available frames at the start of an episode.

## Continue a queue

At frame 120, a queue containing targets for 121–123 covers the first 100 ms.
Pass those targets in order, in the same coordinate frame as `states[-1]`.
The policy uses them to predict the continuation.

```python
import numpy as np

assert queued.shape == (3, 26)
chunk = policy.act(states, images, cameras, instruction, prefix_states=queued)
np.testing.assert_array_equal(chunk[:3], queued)
new_targets = chunk[3:]
assert new_targets.shape == (47, 26)
```

Append only `new_targets`: its first row is for frame 124. Predicting without
the prefix and discarding three rows would give the right timestamps, but
the model would not know which three movements the controller will execute.

The Python API accepts a prefix of shape `[d, 26]` up to the full horizon.
With 50 queued targets it returns a copy without running the model. For
prediction, stay within the trained range: 0–6 frames for ReBot and 0–4 for
pretraining. The server enforces a narrower contract.

## Serve a ReBot controller

Use a single-frame checkpoint and a CUDA device. From the repository root,
replace the path below with the controller's local communication package:

```bash
python -m pip install /path/to/rebot_control/policy_link -e '.[rebot]'
loom-policy serve --checkpoint runs/rebot/last.pt --rtc-prefix-steps 3
```

Wait for `LOOM ready on ws://127.0.0.1:8010` after warmup, then connect
`rebot policy` on port 8010. Use `--port` to change the listening port.
The [server](../loom_policy/serve_rebot.py) reads the latest JPEG for each
of the three cameras, both poses and gripper openings, and the instruction.

The real-time chunking (RTC) prefix defaults to three frames. Choose 1–6
for the ReBot presets. If the controller sends `action_prefix`, all four
state streams must have exactly that many targets on the 30 Hz grid starting
one frame after the observation. The reply includes the entire timestamped
chunk, including any prefix.

## One base for all 50 targets

The model predicts motion in each hand's coordinate frame at the observation.
For example, suppose one hand moves 1 cm along its initial x-axis each frame
without rotating. The first three translation targets are **1, 2 and 3 cm**,
not 1, 1 and 1 cm. You can reconstruct frame 123 from frame 120 alone.

| Quantity at frame 120 | Base pose | Values per arm |
| --- | --- | --- |
| ReBot observation | Dataset reference frame | xyz + 9 rotation entries + openness |
| Pretraining observation | Pose at frame 110 | xyz + 6 rotation entries + openness |
| Each action for frames 121–170 | Pose at frame 120 | xyz + 6 rotation entries + openness |

For each arm, [`relative`](../loom_policy/geometry.py) computes
`inverse(base_pose) @ target_pose` and keeps the first two rotation columns.
A common change of world frame cancels from the transform. Gripper openness
is always the target value, never a difference. The model predicts 20 values
for both arms; `compose` reconstructs the rotations and returns 26 absolute
values. Do not integrate the returned rows again.

## Cache reference demonstrations

A prefix commits the controller to specific future targets. A reference is a
separate demonstration: it supplies context without occupying any action slots.

```python
demo = dict(states=demo_states, images=demo_images, cameras=cameras,
            instruction=demo_instruction)
policy.set_references([demo])
chunk = policy.act(states, images, cameras, instruction)
policy.set_references([])
```

Call `set_references` when demonstrations change. It encodes them once;
subsequent calls to `act` reuse the encodings until you replace or clear them.
Weights stay fixed. Each dictionary follows the observation format, including
optional `previous`.

All shipped presets train **without references**. To train with them, add
`--set max_refs=2` to a fresh run. Training draws up to two distinct other
episodes from the same dataset, taking up to 32 observations per reference
at the configured stride. [Evaluate with and without them](training.md#evaluate-a-checkpoint)
rather than assuming they improve a checkpoint.

## How the model uses context

The [LOOM 2B model](../loom_policy/model.py) runs the same Perceiver reader
separately on each segment's images, states and instruction bytes. A latent
is one summary token the reader passes to the transformer. The current
observation keeps its full allocation. References split a second allocation,
so adding a third demonstration reduces the detail available per demonstration
without lengthening the transformer sequence.

| Demonstrations | Current latents | Reference latents | Action slots | Transformer tokens |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 256 | — | 50 | 306 |
| 1 | 256 | 256 | 50 | 562 |
| 2 | 256 | 128 + 128 | 50 | 562 |
| 3 | 256 | 86 + 85 + 85 | 50 | 562 |

`num_latents` sets each allocation. Before compression, the [image loader](../loom_policy/data.py)
fits each view to a patch grid near its original aspect ratio. With the
default 192 × 256 pixel budget and 16 × 16 patches, a 480 × 640 view becomes
192 × 256 and a portrait 640 × 480 view becomes 256 × 192. Each uses 192 patches.

For the three-frame queue, the first three slots hold projected, normalized
actions. The other 47 start with a learned vector. Each slot gets its own
time offset. The transformer projects the 512-wide sequence to width 2,560
and processes it in 25 layers with 40 heads each. It predicts all slots in
parallel. During training, a uniformly sampled prefix leaves at least one
unknown slot; only unknown slots contribute to the normalized L1 loss.

The [default configuration](../loom_policy/config.py) has
[1,995,094,548 trainable parameters](../tests/test_model.py). Checkpoints
must include the action prefix projection (`prefix_proj`) even for inference
without a prefix.
