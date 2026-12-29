# Run a LOOM checkpoint

[Policy.act](../loom_policy/policy.py) takes absolute arm states and returns
one absolute target per future frame, starting at the **next** frame. At
30 Hz, all three presets return a `[50, 26]` NumPy array covering 1.67 seconds.
The [policy design](policy.md) explains the relative motion inside that interface.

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
| `instruction` | Pass the raw task instruction. The policy adds `Task: ` before tokenization. The prefix counts toward `max_text_tokens` (256 by default). |

Use the same layout for observations, queued targets and returned targets.
Each rotation maps end-effector coordinates into the observation's reference
frame. Flatten the matrix **by column** with `rotation.reshape(-1, order="F")`.

| Arm | Position in meters | Rotation matrix | Gripper openness |
| --- | --- | --- | --- |
| Left | `0:3` | `3:12` | `12` |
| Right | `13:16` | `16:25` | `25` |

The [data contract](https://github.com/BotRunner64/LOOM-data/blob/main/docs/contract/data/trajectory.md)
uses 0 for closed and 1 for open. The Python wrapper does not clip predictions.

For the **two-frame pretraining preset**, supply frames 110 and 120 for an
observation at 120, not frames 119 and 120. The wrapper assumes observations
are already spaced by `obs_stride` (10). Pass the absolute state at frame 100
as `previous` to encode motion from 100 to 110. If omitted, the first pose is
compared with itself. Only supply available frames at the start of an episode.

## Cache reference demonstrations

To compare two predictions for the same observation, use the checkpoint
and inputs above. Supply a separate episode as a dictionary in the same
format, including its own instruction and optional `previous` state.

```python
demo = dict(states=demo_states, images=demo_images, cameras=cameras,
            instruction=demo_instruction)
policy.set_references([])
without_reference = policy.act(states, images, cameras, instruction)
policy.set_references([demo])
with_reference = policy.act(states, images, cameras, instruction)
```

Call `set_references` only when the reference set changes. It replaces the
cache; subsequent calls to `act` reuse it. Pass an empty list to clear it.
A difference in predictions shows sensitivity to the input. To test whether
the change helps, [compare task success](policy.md#does-the-reference-help).

A reference supplies evidence from **another episode**. A prefix supplies
targets already committed in **this episode**. Only the latter occupies
future action slots.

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

During training, the model projects known, normalized actions into the
leading slots. A uniformly sampled prefix leaves at least one unknown slot.
Only the unknown slots contribute to the normalized L1 loss. Checkpoints
must include the prefix projection (`prefix_proj`) even without a prefix.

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
