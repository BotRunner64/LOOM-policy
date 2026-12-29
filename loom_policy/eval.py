"""Offline open-loop evaluation on the training data: the same frozen model with different amounts of context."""
import argparse
import json

import numpy as np
import torch
from tokenizers import Tokenizer

from loom_policy.config import Config
from loom_policy.data import Samples, batch_to, collate
from loom_policy.geometry import errors
from loom_policy.model import LoomPolicy


def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    model = LoomPolicy(Config.from_checkpoint(state['config']), load_gemma=False)
    model.tokenizer = Tokenizer.from_str(state['tokenizer'])
    model.load_state_dict(state['model'])
    return model.to(device).eval()


@torch.no_grad()
def evaluate(model, samples, batches, batch_size, device):
    """Mean loss and physical errors over `batches` batches; the sample sequence is fixed by the seed."""
    model.eval()
    rng = np.random.default_rng(samples.seed)
    totals = {}
    for _ in range(batches):
        batch = collate([samples.sample(rng) for _ in range(batch_size)])
        target = batch['target'].numpy()
        batch = batch_to(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            loss, actions = model(batch)
        metrics = {'loss': loss.item(), **errors(actions.cpu().numpy(), target)}
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.) + value / batches
    model.train()
    return totals


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data', required=True, help='evaluation catalog.parquet')
    parser.add_argument('--pairs', help='external trajectory demo or calibration pairs for catalog input')
    parser.add_argument('--packed', help='packed export folder (loom-data pack) to read videos from')
    parser.add_argument('--refs', type=int, nargs='+', default=[0], help='numbers of reference segments to evaluate (default: 0)')
    parser.add_argument('--batches', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args(argv)
    from loom_data.catalog import Catalog

    catalog = Catalog(args.data)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.checkpoint, device)
    for refs in args.refs:
        samples = Samples(catalog, model.config, seed=model.config.seed, num_refs=refs, packed=args.packed,
                          tokenizer=model.tokenizer, pairs=args.pairs)
        print(json.dumps({'refs': refs, **evaluate(model, samples, args.batches, args.batch_size, device)}))


def validation_loader(samples, count, batch_size, rank, world):
    """Shard a repeatable sample without replacement. No padding or duplicate windows."""
    n = int(samples.cumulative[-1])
    anchors = np.random.default_rng(samples.seed).choice(n, min(n, count), replace=False)
    indices = [(i, int(anchors[i])) for i in range(rank, len(anchors), world)]
    workers = min(2, samples.config.workers)
    return torch.utils.data.DataLoader(samples, sampler=indices, batch_size=batch_size,
                                       collate_fn=collate, num_workers=workers, persistent_workers=workers > 0)


@torch.no_grad()
def validation_metrics(model, loader, device):
    """Evaluate the underlying model so ranks can have uneven numbers of batches."""
    previous = model.training
    model.eval()
    totals = np.zeros(5, dtype=np.float64)
    try:
        for batch in loader:
            target = batch['target'].numpy()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                loss, actions = model(batch_to(batch, device))
            err = errors(actions.cpu().numpy(), target)
            totals += len(target) * np.array([loss.item(), err['translation_m'] * 1000,
                                             err['rotation_deg'], err['gripper'], 1.])
    finally:
        model.train(previous)
    if torch.distributed.is_initialized():
        values = torch.as_tensor(totals, device=device)
        torch.distributed.all_reduce(values)
        totals = values.cpu().numpy()
    if not np.isfinite(totals).all() or totals[-1] == 0:
        raise ValueError(f'Invalid validation totals: {totals}')
    keys = ('action_l1', 'translation_mm', 'rotation_deg', 'gripper')
    return {**{f'val/rebot_{k}': float(v / totals[-1]) for k, v in zip(keys, totals[:-1], strict=True)},
            'val/samples': int(totals[-1])}


if __name__ == '__main__':
    main()
