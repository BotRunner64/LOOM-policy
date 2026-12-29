# LOOM-policy

**Can a robot adapt to a new setup by watching one trajectory?** LOOM
trains one bimanual policy across datasets. At deployment, the weights
stay fixed. What changes is the reference trajectory.

Imagine rotating the overhead camera by 180°. The gripper makes the same
5 cm approach, but now it moves **left** in the image instead of right.
The instruction “pick up the cup” tells the robot what to do. A recording
from the new setup can tell it something else: **how motion in this image
corresponds to motion of this hand**. The recording need not involve a cup.

![The current cup scene and a separate recording of hand motion pass independently through the same reader. Their summaries meet 50 future action slots in one transformer.](docs/policy.svg)

## Where the reference enters

LOOM reads the current episode and each reference with the **same Perceiver
reader**, separately. It can encode a reference once and reuse it as the
scene changes. The transformer then sees both sets of summaries together
with one slot for each future frame. All 50 slots can attend to the reference,
the current scene and one another before predicting both arms in parallel.

The split matters for long recordings. A 32-frame reference with three
192 × 256 views per frame contains **18,432 image patches**. Just **256 summary tokens**
reach the transformer. A second reference splits those 256 tokens with the
first. The current observation keeps its own 256 throughout.

[Follow one prediction through the model](docs/policy.md) ·
[Use a reference with a frozen checkpoint](docs/inference.md#cache-reference-demonstrations)

## What would count as adaptation?

Keep the policy, task and starting scene fixed. Compare success with no
reference, a recording from the new camera setup, and a recording of the
same motion from the old setup. If either recording helps equally, the
result gives little evidence that the policy used the camera orientation.

**Current status:** the model supports reference conditioning. The
[shipped training presets](configs/) all use `max_refs=0`. They train the
observation-only baseline. Whether matching references improve task success
on familiar or unseen setups is an [open experiment](docs/policy.md#does-the-reference-help).

## What comes from Gemma?

LOOM fine-tunes the [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B)
vision encoder, word embeddings and 35-layer transformer.
The LOOM reader combines patch features, instruction embeddings and arm
states into summaries. The transformer sees those summaries and action
slots together. A regression head predicts the next 50 actions.

## Try it without a robot

Keep [LOOM-data](https://github.com/BotRunner64/LOOM-data) beside this checkout.
Training, evaluation and tests import its reader directly. From the LOOM-policy
root, set the path in each new shell and run the CPU tests on synthetic episodes.

```bash
conda env create -f environment.yml
conda activate loom-policy
export PYTHONPATH="$PWD/../LOOM-data/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q tests/test_geometry.py tests/test_model.py -k 'relative or reference'
```

The [geometry tests](tests/test_geometry.py) change the world coordinate
system and check that relative targets stay the same. The [model tests](tests/test_model.py)
check that references can change a prediction and that cached and freshly
encoded references give the same result.

## Train and evaluate

For a one-epoch ReBot baseline, [build a catalog](https://github.com/BotRunner64/LOOM-data/blob/main/docs/contract/catalog.md)
for the Packing export. Pass its path as `--data` and use a new output directory. A fresh run downloads the Gemma weights
and tokenizer from Hugging Face. For offline training, append
`--set 'gemma_weights="/path/to/gemma-4-E2B"'` with `model.safetensors`
and `tokenizer.json` from the same snapshot in that directory.

Each checkpoint includes the tokenizer and model weights. An existing
`last.pt` resumes its saved plan. Older byte-based checkpoints are incompatible.

```bash
loom-policy train --config configs/rebot_observation.json \
  --data data/packing.parquet --output runs/rebot
loom-policy eval --checkpoint runs/rebot/last.pt --data data/packing.parquet
```

This measures open-loop fit on the training data. For other workflows, see
[multi-dataset pretraining](docs/pretraining.md), [Packing and resume](docs/training.md),
[reference sampling](docs/policy.md#how-can-a-reference-become-useful)
and [ReBot deployment](docs/inference.md#serve-a-rebot-controller).
