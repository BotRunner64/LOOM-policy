"""Build one read-only state array per node for a single training invocation."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path

import numpy as np

from loom_policy.data import Source
from loom_policy.geometry import STATE_DIM


def _build(roots, index, states):
    # Bound the number of live Sources. A whole export can contain billions of rows.
    with index.with_suffix('.tmp').open('w') as meta, states.open('wb') as data, ThreadPoolExecutor(6) as pool:
        for start in range(0, len(roots), 24):
            for source in pool.map(Source, roots[start:start + 24]):
                if source.states.dtype != np.float32:
                    raise ValueError(f'{source.root}: expected float32 states for the node cache')
                source.states.tofile(data)
                row = [str(source.root), source.info, source.cameras, source.episodes, source.annotations]
                meta.write(json.dumps(row, separators=(',', ':')) + '\n')
            if start % 1200 == 0:
                print(f'Node cache: {min(start + 24, len(roots))}/{len(roots)} layouts', flush=True)
    os.replace(index.with_suffix('.tmp'), index)


def node_sources(roots, directory):
    """All local ranks use the same fresh job-private directory on local disk or tmpfs."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    index, states = directory / 'layouts.jsonl', directory / 'states.bin'
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not index.exists():
            _build(roots, index, states)
    mapping = np.memmap(states, mode='r', dtype=np.float32).reshape(-1, STATE_DIM)
    sources, cursor = [], 0
    with index.open() as meta:
        for root, line in zip(roots, meta, strict=True):
            path, info, cameras, episodes, annotations = json.loads(line)
            if Path(path) != root:
                raise ValueError('Different training inventory in node cache')
            source = Source.__new__(Source)
            source.root, source.info, source.cameras = root, info, cameras
            source.episodes, source.annotations, source.packed = episodes, annotations, None
            source.offsets = np.cumsum([0] + [r['length'] for r in episodes])
            end = cursor + int(source.offsets[-1])
            source.states = mapping[cursor:end]
            cursor = end
            sources.append(source)
    if cursor != len(mapping):
        raise ValueError('Incomplete node state cache')
    return sources
