"""Reproducible bounded worker and band sweeps using synthetic detector data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from coronahdr.defects import candidates
from coronahdr.performance import ordered_map, workers_for
from coronahdr.streaming import sample_band
from coronahdr.work_paths import default_work_directory


def sweep(directory):
    rng = np.random.default_rng(411)
    source = rng.normal(100., 2., (1024, 1024))
    source[16::44, 18::64] += 500
    valid = np.ones_like(source, dtype=bool)
    payload = source.tobytes()
    results = []

    def detector(_):
        return hashlib.sha256(np.stack(candidates(source, valid))).hexdigest()

    def storage(i):
        path = directory/f'probe-{i}.bin'
        with path.open('xb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        finally:
            path.unlink()

    def band(i):
        digest = hashlib.sha256()
        for start in range(0, len(source), rows):
            digest.update(sample_band(source, (.25, -.5), start, min(start+rows, len(source)), 1024))
        return digest.hexdigest()

    for name, run, sizes, budget in [('detector', detector, [None], 128 << 20),
                                      ('storage', storage, [None], 24 << 20),
                                      ('interpolation', band, [64, 96, 192], 32 << 20)]:
        limit = workers_for(name, 8, budget, cap=8)
        baseline = None
        for rows in sizes:
            for n in (1, 2, 3, 4, 6, 8):
                if n > limit:
                    continue
                start = time.monotonic()
                cpu = time.process_time()
                values = list(ordered_map(run, range(8), n))
                elapsed = time.monotonic()-start
                if baseline is None:
                    baseline = values
                if values != baseline:
                    raise ValueError(f'{name} results changed with {n} workers and {rows} rows')
                results.append(dict(operation=name, rows=rows, workers=n, wall_s=elapsed,
                                    cpu_s=time.process_time()-cpu))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    base = default_work_directory()/'scratch'
    base.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=base, prefix='worker-sweep-') as folder:
        report = json.dumps(sweep(Path(folder)), indent=2)
    if args.output:
        with args.output.open('x') as stream:
            stream.write(report+'\n')
    else:
        print(report)


if __name__ == '__main__':
    main()
