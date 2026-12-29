"""Train the LOOM policy. Single process, or DDP under torchrun. `--output` resumes if it has a checkpoint."""
import argparse
from bisect import bisect_right
from contextlib import nullcontext
from dataclasses import dataclass, replace
import fcntl
from functools import partial
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel

from loom_policy.config import Config
from loom_policy.data import Samples, batch_to, collate, statistics
from loom_policy.eval import validation_loader, validation_metrics
from loom_policy.model import LoomPolicy


def micro_batches(global_batch, world, rank, cap):
    """Positions in one global update. All ranks participate in the same DDP rounds."""
    if min(global_batch, world, cap) < 1:
        raise ValueError('batch, world size and micro-batch cap must be positive')
    positions = range(rank, global_batch, world)
    rounds = math.ceil(global_batch / (world * cap))
    # Balance the local samples across rounds, including for uneven world sizes.
    return [positions[i * len(positions) // rounds:(i + 1) * len(positions) // rounds]
            for i in range(rounds)]


@dataclass(frozen=True)
class BatchLayout:
    batch: int
    epoch_size: int

    @property
    def steps_per_epoch(self):
        return (self.epoch_size + self.batch - 1) // self.batch

    def cursor(self, step):
        epoch, update = divmod(step, self.steps_per_epoch)
        return epoch * self.epoch_size + update * self.batch

    def index_batches(self, start_step, stop_step, world, rank, cap, seed, bucket_key=None):
        shuffled_epoch, order = None, None
        for step in range(start_step, stop_step):
            base = self.cursor(step)
            size = self.cursor(step + 1) - base
            epoch, offset = divmod(base, self.epoch_size)
            if epoch != shuffled_epoch:
                dtype = np.int32 if self.epoch_size <= 2**31 - 1 else np.int64
                order = np.arange(self.epoch_size, dtype=dtype)
                np.random.default_rng([seed, epoch]).shuffle(order)
                shuffled_epoch = epoch
            groups = micro_batches(size, world, rank, cap)
            if bucket_key is not None and size % (world * cap) == 0:
                # Each rank can reconstruct the same permutation without communication.
                # Deal whole microbatches to ranks so a resolution boundary only
                # splits one microbatch across the entire update.
                keys = bucket_key(order[offset:offset + size])
                sorted_positions = np.argsort(keys, kind='stable').reshape(-1, world, cap)
                positions = sorted_positions[:, rank, :].reshape(-1).tolist()
            elif bucket_key is not None:
                # Preserve balanced rounds and placeholder ranks on uneven tails.
                positions = range(rank, size, world)
                keys = bucket_key(order[offset + rank:offset + size:world])
                positions = [positions[i] for i in np.argsort(keys, kind='stable')]
            else:
                positions = range(rank, size, world)
            start = 0
            for group in groups:
                # Ranks with an empty shard participate with one zero-weight example.
                indices = positions[start:start + len(group)] or [0]
                yield [(base + i, int(order[offset + i])) for i in indices]
                start += len(group)


def epoch_data_id(samples):
    """Identify the ordered pools used to resolve current anchors and references on resume."""
    digest = hashlib.sha256()
    digest.update(samples.namespace)
    for source in samples.sources:
        digest.update(np.asarray([len(source.episodes)], dtype='<i8').tobytes())
        digest.update(source.catalog_ids.astype('<i8', copy=False).tobytes())
        digest.update(np.diff(source.offsets).astype('<i8', copy=False).tobytes())
    if samples.pairs is not None:
        digest.update(samples.pairs.kind.encode())
        digest.update(samples.pairs.offsets.tobytes())
        digest.update(samples.pairs.candidates.tobytes())
    return digest.hexdigest()


def lr_multiplier(config, step, layout):
    epoch = layout.cursor(step) / layout.epoch_size
    if epoch < config.warmup_epochs:
        return min(1., layout.cursor(step + 1) / layout.epoch_size / config.warmup_epochs)
    remaining = min(1., max(0., (config.epochs - epoch) / config.decay_epochs))
    return 0.5 * (1 - math.cos(math.pi * remaining))


def link_checkpoint(source, target):
    """Publish another name for a complete file without copying its tensors."""
    if target.exists() and target.samefile(source):
        return
    temporary = target.with_suffix('.link.tmp')
    temporary.unlink(missing_ok=True)
    os.link(source, temporary)
    os.replace(temporary, target)


def pin_pre_decay(checkpoint, keep_previous=False):
    link_checkpoint(checkpoint, checkpoint.with_name('pre_decay.pt'))
    if not keep_previous:
        checkpoint.with_name('previous.pt').unlink(missing_ok=True)


def save_checkpoint(checkpoint, payload, pre_decay_step, *, keep_previous=False):
    step = payload['step']
    temporary = checkpoint.with_suffix('.tmp')
    torch.save(payload, temporary)
    if (step < pre_decay_step or keep_previous) and checkpoint.exists():
        link_checkpoint(checkpoint, checkpoint.with_name('previous.pt'))
    os.replace(temporary, checkpoint)
    if step == pre_decay_step:
        pin_pre_decay(checkpoint, keep_previous)
    elif step < pre_decay_step:
        # Extending a plan at the old boundary returns the second slot to rolling use.
        checkpoint.with_name('pre_decay.pt').unlink(missing_ok=True)


def parameter_groups(model, config):
    if config.vision_lr is None and config.backbone_lr is None:
        return [{'params': list(model.parameters()), 'lr': config.lr}]
    groups = {'loom': [], 'vision': [], 'backbone': []}
    for name, parameter in model.named_parameters():
        key = ('vision' if name.startswith('vision.tower.') else
               'backbone' if name.startswith('trunk.') else 'loom')
        groups[key].append(parameter)
    return [{'params': params, 'name': key, 'lr': getattr(config, key + '_lr', None) or config.lr}
            for key, params in groups.items()]


def save_weights(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    torch.save({k: v for k, v in payload.items() if k != 'optimizer'}, temp)
    os.replace(temp, path)


@torch.no_grad()
def initialize_from_pretrained(model, checkpoint):
    source = checkpoint['model']
    source_config = Config.from_checkpoint(checkpoint['config'])
    # The new run owns its normalization buffers and optimizer.
    fresh = []
    for name, parameter in model.state_dict().items():
        if name in ('input_center', 'input_scale', 'action_center', 'action_scale'):
            continue
        weight = source[name]
        if name == 'state.0.weight' and source_config.absolute_state != model.config.absolute_state:
            fresh.append(name)
            continue
        if name == 'text_position.weight':
            weight = weight[:parameter.shape[0]]
        if weight.shape != parameter.shape:
            raise ValueError(f'{name}: pretrained {tuple(weight.shape)}, expected {tuple(parameter.shape)}')
        parameter.copy_(weight)
    print(f'Initialized from source step {checkpoint.get("step")}; '
          f'fresh parameters: {fresh}', flush=True)


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='training catalog.parquet')
    parser.add_argument('--pairs', help='external trajectory demo or calibration pairs for catalog input')
    parser.add_argument('--node-cache', type=Path, help='fresh job-private directory shared by ranks on this node')
    parser.add_argument('--val-data', type=Path, help='held-out catalog.parquet for validation')
    parser.add_argument('--stop-at-step', type=int, help='absolute optimizer step at which to save and exit')
    parser.add_argument('--output', required=True, type=Path, help='run directory; resumed if it has last.pt')
    parser.add_argument('--packed', type=Path, help='packed export folder (loom-data pack) to read videos from; '
                        'it must hold <source>/<layout> for every dataset')
    parser.add_argument('--config', help='JSON config file')
    parser.add_argument('--init-from', type=Path, help='initialize a fresh run from pretrained weights')
    parser.add_argument('--micro-batch-size', type=int, help='per-rank cap for this fixed-global-batch job')
    parser.add_argument('--bucket-resolution', action='store_true',
                        help='group similar image sizes within one optimizer update')
    parser.add_argument('--compile-gemma', action='store_true',
                        help='compile individual Gemma blocks for CUDA training')
    parser.add_argument('--compile-warmup-steps', type=int,
                        help='after this many updates per launch, execute compiler cache misses eagerly')
    parser.add_argument('--cudnn-sdpa', action=argparse.BooleanOptionalAction, default=None,
                        help='allow cuDNN attention dispatch (default: inherit the PyTorch setting)')
    parser.add_argument('--wsd-end-epoch', type=int, help='change total epochs before WSD decay begins')
    parser.add_argument('--stop-at-epoch', type=int, help='checkpoint and exit after this many complete epochs')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='config overrides')
    parser.add_argument('--require-cuda', action='store_true', help='require a working CUDA device on every local rank')
    args = parser.parse_args(argv)
    if args.compile_warmup_steps is not None and (not args.compile_gemma or args.compile_warmup_steps < 1):
        parser.error('--compile-warmup-steps requires --compile-gemma and a positive step count')
    if args.stop_at_epoch is not None and args.stop_at_epoch < 1:
        parser.error('--stop-at-epoch must be positive')

    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    if args.require_cuda:
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        local_world = int(os.environ.get('LOCAL_WORLD_SIZE', 1))
        visible = torch.cuda.device_count()
        if not torch.cuda.is_available() or visible < local_world:
            parser.error(f'CUDA preflight failed: rank={rank}, visible={visible}, required={local_world}, '
                         f'torch={torch.__version__}, CUDA build={torch.version.cuda}')
        device = torch.device('cuda', local_rank)
        torch.cuda.set_device(device)
        probe = torch.ones((16, 16), device=device, dtype=torch.bfloat16)
        if (probe @ probe).sum().item() != 4096:
            parser.error(f'CUDA preflight failed on rank {rank}: incorrect BF16 matrix product')
        print(f'CUDA preflight passed: rank={rank}, device={device}, name={torch.cuda.get_device_name(device)}, '
              f'visible={visible}, torch={torch.__version__}, CUDA build={torch.version.cuda}', flush=True)
    if args.stop_at_step is not None and args.stop_at_step < 1:
        parser.error('--stop-at-step must be positive')
    args.stopping = False

    def request_stop(signum, frame):
        args.stopping = True

    previous_sdpa = torch.backends.cuda.cudnn_sdp_enabled() if args.cudnn_sdpa is not None else None
    old = signal.signal(signal.SIGTERM, request_stop)
    try:
        if previous_sdpa is not None:
            # New view counts can trigger expensive first-use cuDNN plans.
            # Leave Flash, efficient and math SDPA dispatch unchanged.
            torch.backends.cuda.enable_cudnn_sdp(args.cudnn_sdpa)
            if rank == 0:
                print(f'cuDNN SDPA enabled: {torch.backends.cuda.cudnn_sdp_enabled()}', flush=True)
        if rank:
            return train(args, parser, rank, world)
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / '.train.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error('another trainer is writing to this output directory')
            return train(args, parser, rank, world)
    finally:
        signal.signal(signal.SIGTERM, old)
        if previous_sdpa is not None:
            torch.backends.cuda.enable_cudnn_sdp(previous_sdpa)


def train(args, parser, rank, world):
    checkpoint = args.output / 'last.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True) if checkpoint.exists() else None
    # The plan travels with the checkpoint. Job limits apply only to this invocation.
    config = Config.from_checkpoint(state['config']) if state else Config.load(args.config, args.set)
    if bool(config.val_every) != bool(args.val_data):
        parser.error('supply both --val-data and a positive val_every to enable validation')
    step = state['step'] if state else 0
    cap = config.batch_size if args.micro_batch_size is None else args.micro_batch_size
    global_batch = config.global_batch_size
    if world > global_batch:
        parser.error('world size exceeds the planned global batch size')
    groups = micro_batches(global_batch, world, rank, cap)
    from loom_data.catalog import Catalog

    catalog = Catalog(args.data)
    val_catalog = Catalog(args.val_data) if args.val_data else None
    if val_catalog and catalog.overlaps(val_catalog):
        parser.error('training and validation episodes overlap')
    initial = None
    if state is None and args.init_from:
        initial = torch.load(args.init_from, map_location='cpu', weights_only=True, mmap=True)
        Config.from_checkpoint(initial['config'])
    tokenizer = None
    if state or initial:
        tokenizer = Tokenizer.from_str((state or initial)['tokenizer'])
    train_samples = Samples(catalog, config, seed=config.seed, packed=args.packed, tokenizer=tokenizer,
                            node_cache=args.node_cache, pairs=args.pairs)
    del catalog  # Workers only need the aligned integer arrays.
    validation, val_id = None, None
    best = state.get('best_rebot') if state else None
    if val_catalog:
        held_out = Samples(val_catalog, config, seed=config.seed, num_refs=0, tokenizer=train_samples.tokenizer)
        del val_catalog
        digest = hashlib.sha256(epoch_data_id(held_out).encode())
        for source in held_out.sources:
            digest.update(json.dumps(source.annotations).encode())
        val_id = digest.hexdigest()
        if state and state.get('val_data_id') != val_id:
            parser.error('validation data changed since the checkpoint')
        validation = validation_loader(held_out, config.val_samples, cap, rank, world)
    epoch_size = int(train_samples.cumulative[-1])
    data_id = epoch_data_id(train_samples)
    if state and (state['epoch_size'] != epoch_size or state['epoch_data_id'] != data_id):
        parser.error('the training anchor or reference pool has changed since the checkpoint')
    layout = BatchLayout(global_batch, epoch_size)
    consumed = layout.cursor(step)
    if args.wsd_end_epoch is not None and args.wsd_end_epoch != config.epochs:
        if consumed / epoch_size > min(args.wsd_end_epoch, config.epochs) - config.decay_epochs:
            parser.error('can only move a WSD endpoint before entering either cooldown')
        config = replace(config, epochs=args.wsd_end_epoch)
    if state and state['consumed_samples'] != consumed:
        raise ValueError('checkpoint sample cursor disagrees with the fixed global batch plan')
    total_steps = config.epochs * layout.steps_per_epoch
    # Last resume cursor accepted by the WSD extension guard, including a short final batch.
    pre_decay_step = bisect_right(range(total_steps + 1), config.epochs - config.decay_epochs,
                                  key=lambda s: layout.cursor(s) / epoch_size) - 1
    if rank == 0 and state is not None and step == pre_decay_step:
        # Also recovers a crash between publishing last.pt and pinning it.
        pin_pre_decay(checkpoint, config.keep_previous_after_decay)
    stop = min(args.stop_at_epoch or config.epochs, config.epochs) * layout.steps_per_epoch
    if args.stop_at_step:
        stop = min(stop, args.stop_at_step)
    if rank == 0:
        print(f'Plan: {config.epochs} epochs of {epoch_size} anchors, {total_steps} steps, WSD, global batch {global_batch}. '
              f'Job: step {step} to {max(step, stop)}, {world} ranks, '
              f'micro-batch cap {cap}, {len(groups)} accumulation rounds.', flush=True)
    if step >= stop:
        return

    cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{os.environ.get('LOCAL_RANK', 0)}" if cuda else 'cpu')
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        torch.distributed.init_process_group('nccl' if cuda else 'gloo')

    torch.manual_seed(config.seed)
    # DDP broadcasts rank zero's normalization buffers when wrapping the model.
    stats = statistics(config, train_samples) if state is None and rank == 0 else None
    load_gemma = state is None and not args.init_from and rank == 0
    model = LoomPolicy(config, stats, load_gemma=load_gemma).to(device)
    if initial and rank == 0:
        initialize_from_pretrained(model, initial)
    del initial
    optimizer = torch.optim.AdamW(parameter_groups(model, config), lr=config.lr, betas=(0.9, config.adam_beta2),
                                  weight_decay=config.weight_decay, fused=cuda)
    if state:
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        del state
    # On resume the loaded optimizer state carries initial_lr, which LambdaLR needs to continue.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_multiplier(config, s, layout), last_epoch=step - 1)
    if args.compile_gemma and cuda:
        # Keep checkpoint keys unchanged. View counts and aspect ratios vary even within a bucket.
        if hasattr(torch.compiler, 'config'):
            # E2B has separate local/global, KV producer and KV consumer block variants.
            torch.compiler.config.recompile_limit = max(32, torch.compiler.config.recompile_limit)
        for layer in model.vision.tower.encoder.layers:
            layer.compile(dynamic=True)
        for layer in model.trunk.layers:
            layer.compile(dynamic=False)
    parallel = model
    if world > 1:
        options = {}
        parameters = inspect.signature(DistributedDataParallel).parameters
        # These buffers are constant. Initial sync must still broadcast the normalization
        # and pretrained clipping thresholds initialized on rank zero.
        if 'forward_sync_buffers' in parameters:
            options['forward_sync_buffers'] = False
        if 'batched_grad_copy' in parameters:
            options['batched_grad_copy'] = True
        if 'lazy_bucket_allocation' in parameters:
            options['lazy_bucket_allocation'] = True
        parallel = DistributedDataParallel(model, device_ids=[device.index] if cuda else None,
                                           gradient_as_bucket_view=True, **options)

    if rank == 0:
        tokenizer_json = train_samples.tokenizer.to_str()
        (args.output / 'config.json').write_text(json.dumps(config.to_dict(), indent=2) + '\n')
        print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, '
              f'{len(train_samples.sources)} datasets, step {step}/{total_steps}', flush=True)

    def save(step, *, improved=False, full=True):
        payload = {'tokenizer': tokenizer_json, 'model': model.state_dict(),
                   'optimizer': optimizer.state_dict(), 'step': step,
                   'consumed_samples': layout.cursor(step), 'epoch_size': epoch_size, 'epoch_data_id': data_id,
                   'val_data_id': val_id, 'best_rebot': best, 'config': config.to_dict()}
        if improved:
            save_weights(args.output / 'best_rebot.pt', payload)
        if step and config.milestone_every and step % config.milestone_every == 0:
            save_weights(args.output / 'milestones' / f'step_{step:06d}.pt', payload)
        if full:
            save_checkpoint(checkpoint, payload, pre_decay_step, keep_previous=config.keep_previous_after_decay)

    if rank == 0 and step == pre_decay_step == 0 and not checkpoint.exists():
        save(0)
    bucket_key = train_samples.resolution_keys() if args.bucket_resolution else None
    batches = layout.index_batches(step, stop, world, rank, cap, config.seed, bucket_key)
    loader = iter(torch.utils.data.DataLoader(
        train_samples, batch_sampler=batches, collate_fn=partial(collate, reader_patch=config.patch),
        num_workers=config.workers,
        pin_memory=cuda, persistent_workers=config.workers > 0, prefetch_factor=2 if config.workers else None))

    model.train()
    # The compiler cache belongs to this process. Warm up again on resume.
    compile_until = step + args.compile_warmup_steps if cuda and args.compile_warmup_steps else None
    started, window_start = time.time(), step
    fetch_events = []
    window = torch.zeros((), device=device)
    stop_file = args.output / 'STOP'
    while step < stop:
        size = layout.cursor(step + 1) - layout.cursor(step)
        groups = micro_batches(size, world, rank, cap)
        # The RTC masks of this global update must also be independent of its partition.
        rng = np.random.default_rng([config.seed, step, 1])
        prefix = rng.integers(min(config.max_prefix_len, config.horizon - 1) + 1, size=size)
        valid = size * config.horizon - int(prefix.sum())
        optimizer.zero_grad(set_to_none=True)
        for i, group in enumerate(groups):
            if cuda:
                before_fetch, after_fetch = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                before_fetch.record()
            batch = next(loader)
            if cuda:
                after_fetch.record()
                fetch_events.append((before_fetch, after_fetch))
            # Bucketing changes execution order only. RTC draws stay tied to draw positions.
            lengths = prefix[batch.pop('position').numpy() - layout.cursor(step)]
            batch['prefix_lengths'] = torch.from_numpy(lengths)
            batch = batch_to(batch, device)
            local_valid = len(group) * config.horizon - int(lengths.sum()) if group else 0
            weight = world * local_valid / valid  # DDP averages gradients across ranks
            sync = parallel.no_sync() if world > 1 and i + 1 < len(groups) else nullcontext()
            fallback = compile_until is not None and step >= compile_until
            with sync, torch.compiler.set_stance('eager_on_recompile') if fallback else nullcontext():
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                    loss, _ = parallel(batch)
                    loss = loss * weight
                loss.backward()
            window += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        stopping = args.stopping or (rank == 0 and stop_file.exists())
        if world > 1:
            flag = torch.tensor(int(stopping), device=device)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            stopping = bool(flag.item())
        if stopping:
            stop = step
        record, improved = {}, False
        validate = validation is not None and not stopping and (step % config.val_every == 0 or step == total_steps)
        if step % config.log_every == 0 or step == stop or validate:
            count = step - window_start
            if world > 1:
                torch.distributed.all_reduce(window)
            loss_value = window.item() / (count * world)
            end = time.time()
            throughput = (layout.cursor(step) - layout.cursor(window_start)) / (end - started)
            record = {'loss': loss_value, 'lr': scheduler.get_last_lr()[0], 'step_end_utc': end,
                      'samples_per_s': throughput, 'samples_per_s_per_gpu': throughput / world,
                      'global_batch_size': size, 'world_size': world, 'accum_steps': len(groups),
                      'consumed_samples': layout.cursor(step), 'epoch': layout.cursor(step) / epoch_size}
            if cuda:
                # window.item() above has synchronized the stream. Subtracting the two
                # event times measures exposed loader stalls, excluding transfers.
                wait_ms = sum(a.elapsed_time(b) for a, b in fetch_events)
                perf = torch.tensor([torch.cuda.max_memory_allocated(device) / 2**30,
                                     torch.cuda.max_memory_reserved(device) / 2**30,
                                     wait_ms / len(fetch_events)], device=device)
                if world > 1:
                    torch.distributed.all_reduce(perf, op=torch.distributed.ReduceOp.MAX)
                record['peak_allocated_gib'], record['peak_reserved_gib'], record['loader_gap_ms'] = perf.tolist()
                fetch_events.clear()
            for group in optimizer.param_groups:
                if 'name' in group:
                    record['lr/' + group['name']] = group['lr']
            if validate:
                before = time.monotonic()
                with torch.compiler.set_stance('force_eager') if args.compile_gemma and cuda else nullcontext():
                    record.update(validation_metrics(model, validation, device))
                record['val/seconds'] = time.monotonic() - before
                score = record['val/rebot_action_l1']
                improved = best is None or score < best['loss']
                if improved:
                    best = {'step': step, 'loss': score}
            started, window_start = time.time(), step
            window.zero_()
        if rank:
            continue
        if record:
            record = {'step': step, **record}
            print(json.dumps(record), flush=True)
            with open(args.output / 'metrics.jsonl', 'a') as file:
                file.write(json.dumps(record) + '\n')
        full = step % config.save_every == 0 or step in (pre_decay_step, stop)
        if full or improved or (config.milestone_every and step % config.milestone_every == 0):
            save(step, improved=improved, full=full)
        if stopping:
            stop_file.unlink(missing_ok=True)
            print(f'Stopped after saving step {step}', flush=True)
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
