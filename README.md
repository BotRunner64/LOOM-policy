# LOOM-policy

LOOM predicts where both robot hands should move and how far each gripper
should open. Given synchronized camera views, arm states and a task instruction,
it predicts the next **50 frames in one pass** (1.67 seconds at 30 Hz).

Suppose the latest observation is frame 120 and the controller has already
committed to frames 121–123. Pass those three targets to the policy. They
condition the rest of the prediction, so the controller can keep its queue and
append just 47 new targets.

| Frame | 120 | 121–123 | 124–170 |
| --- | --- | --- | --- |
| Controller | Observe | Keep queued targets | Append new targets |
| `Policy.act` | Input | `chunk[:3]` unchanged | `chunk[3:]` predicted |

```python
from loom_policy.policy import Policy

policy = Policy("runs/rebot/last.pt")
cameras = ["top", "left_wrist", "right_wrist"]
chunk = policy.act(states, images, cameras, instruction, prefix_states=queued)
new_targets = chunk[len(queued):]
```

The [Python API](docs/policy.md#prepare-an-observation) takes and returns
**absolute** poses. Internally, LOOM learns [motion relative to frame 120](docs/policy.md#one-base-for-all-50-targets),
so the same action representation works across datasets with different world frames.

## Try it without a robot

From the repository root, create the Python 3.11 environment and run the
[ReBot integration test](tests/test_train.py). It builds a small model and
synthetic three-camera dataset on CPU, loads a checkpoint and checks that the
first three targets survive inference unchanged. No download of training data
or pretrained weights is needed.

```bash
conda env create -f environment.yml
conda activate loom-policy
python -m pytest -q tests/test_train.py::test_rebot_single_absolute_state
```

## Train and evaluate

For a full LOOM 2B run, replace `data/packing` with a
[LOOM-data export](https://github.com/BotRunner64/LOOM-data/blob/main/docs/contract/export-contract.md).
This example trains a single-frame policy for one epoch on a CUDA device,
then measures open-loop error on the same data. It checks fit, not task success.

```bash
loom-policy train --config configs/rebot_observation.json \
  --data data/packing --output runs/rebot
loom-policy eval --checkpoint runs/rebot/last.pt --data data/packing
```

**Choose a new output directory for a new experiment.** If `last.pt` exists,
training resumes its saved plan, even if you supply a different config.

| Goal | Guide |
| --- | --- |
| Run a checkpoint | [Observation format](docs/policy.md#prepare-an-observation) · [Queue handling](docs/policy.md#continue-a-queue) · [ReBot server](docs/policy.md#serve-a-rebot-controller) |
| Train on Packing | [Choose a preset](docs/training.md#choose-a-preset) · [Resume](docs/training.md#resume-a-run) · [Extend](docs/training.md#extend-the-schedule) · [Evaluate](docs/training.md#evaluate-a-checkpoint) |
| Pretrain across datasets | [Packed video](docs/pretraining.md#match-videos-to-the-export) · [Single node](docs/pretraining.md#launch-on-eight-gpus) · [Check progress](docs/pretraining.md#verify-epoch-coverage) |
| Understand the model | [Reference demonstrations](docs/policy.md#cache-reference-demonstrations) · [Reader and transformer](docs/policy.md#how-the-model-uses-context) |
