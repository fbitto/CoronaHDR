"""Conservative resource limits and lightweight stage timing."""
from contextlib import contextmanager
import os
if os.name == 'nt':
    import psutil
    process = psutil.Process()

    def peak_memory():
        return process.memory_info().peak_wset
else:
    import resource

    def peak_memory():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

import subprocess
import sys
import time
from . import profiling


PRESETS = {
    'automatic': 'Adapt worker counts to available memory, image size and processing stage.',
    'balanced': 'Use at most half the logical cores and a smaller memory budget to leave room for other apps.',
    'maximum': 'Allow extra workers for defect preparation and integration when memory permits. Large images can still run serially.',
}


def preset():
    choice = os.environ.get('CORONAHDR_PERFORMANCE')
    return choice if choice in PRESETS else 'automatic'


def _cpu_limit():
    cores = os.cpu_count() or 1
    return max(1, cores//2 if preset() == 'balanced' else cores-1)


def format_size(size):
    """Display byte counts in binary units without changing stored measurements."""
    if size is None:
        return 'unknown'
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'):
        if size < 1024 or unit == 'PiB':
            return f'{size:.0f} {unit}' if unit == 'B' else f'{size:.2f} {unit}'
        size /= 1024


def available_memory():
    try:
        if os.name == "nt": return psutil.virtual_memory().available
        page = os.sysconf('SC_PAGE_SIZE')
        if sys.platform == 'darwin':
            output = subprocess.run(['vm_stat'], capture_output=True, text=True, timeout=2, check=True).stdout
            pages = {line.split(':', 1)[0].strip(): int(line.split(':', 1)[1].strip().rstrip('.'))
                     for line in output.splitlines() if ':' in line and line.split(':', 1)[0].strip()
                     in ('Pages free', 'Pages inactive', 'Pages speculative')}
            if 'Pages free' not in pages or 'Pages inactive' not in pages:
                return None
            return sum(pages.values())*page
        return os.sysconf('SC_AVPHYS_PAGES')*page
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def integration_rows(width, requested):
    # Budget one eighth of free memory for RGB bands, coordinates, masks and accumulators.
    available = available_memory()
    if available is None:
        return min(requested, 64)
    return min(requested, max(32, available // (8 * width * 384)))


def detector_workers(shape, count, cfa=False):
    """Bound full-frame candidate scans; unknown memory falls back to serial."""
    try:
        memory = psutil.virtual_memory().total if os.name == 'nt' else os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
        available = available_memory()
        if available is None:
            return 1
        pixels = int(shape[0])*int(shape[1])*(int(shape[2]) if len(shape) == 3 else 1)
        # The CFA scan retains the native frame, calibrated values and masks,
        # but computes the median/residual scratch one quarter-resolution phase
        # at a time. Leave the larger allowance for mono and RGB scans.
        per_frame = max(pixels*(64 if cfa else 96), 1)
        budget = min(int(memory*.25), int(available*(.4 if preset() == 'balanced' else .5)))
        return max(1, min(count, _cpu_limit(), budget//per_frame))
    except (OSError, ValueError, KeyError, TypeError):
        return 1


@contextmanager
def stage(name):
    with profiling.phase(name), _timing(name):
        yield


@contextmanager
def _timing(name):
    start = time.perf_counter()
    cpu = time.process_time()
    if os.name == 'nt':
        try:
            yield
        finally:
            print(f'PERFORMANCE {name}: wall={time.perf_counter()-start:.3f}s, '
                  f'cpu={time.process_time()-cpu:.3f}s, process_peak_rss={format_size(peak_memory())}', flush=True)
        return
    before = resource.getrusage(resource.RUSAGE_SELF)
    try:
        yield
    finally:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        rss = usage.ru_maxrss if sys.platform == 'darwin' else usage.ru_maxrss*1024
        print(f'PERFORMANCE {name}: wall={time.perf_counter()-start:.3f}s, '
              f'cpu={time.process_time()-cpu:.3f}s, process_peak_rss={format_size(rss)}, '
              f'input_blocks={usage.ru_inblock-before.ru_inblock}, output_blocks={usage.ru_oublock-before.ru_oublock}', flush=True)


def workers_for(name, count, task_bytes, cap=None, shared=0):
    """Leave a core and at least 40% of currently available RAM for other work."""
    available = available_memory()
    mode = preset()
    cpu_limit = _cpu_limit()
    if cap is None or (mode == 'maximum' and name in ('defect preparation', 'integration')):
        cap = cpu_limit
    budget = (available or 0)*(2 if mode == 'balanced' else 3)//5 - shared
    workers = max(1, min(count, cap, cpu_limit, budget//max(1, task_bytes)))
    profiling.workers(name, workers)
    print(f'PERFORMANCE {name}: workers={workers}, available_memory={format_size(available)}, '
          f'task_memory={format_size(task_bytes)}, shared_memory={format_size(shared)}, '
          f'worker_budget={format_size(max(0, budget))}', flush=True)
    return workers


def _pressure():
    """System swap already in use at launch is not evidence of thrashing."""
    try:
        info = profiling.counters()
        return info.get('pressure', 1) > 1, info.get('swap', 0)
    except (OSError, KeyError, AttributeError):
        return False, 0


@profiling.operation('Wait for ordered worker')
def _result(future):
    return future.result()


def ordered_map(function, items, workers):
    """Bound outstanding work and drain in input order under memory pressure."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    if workers == 1:
        yield from map(function, items)
        return
    high, swap = _pressure()
    limit = 1 if high else workers
    if high:
        profiling.backoff(function, limit)
    check_at = time.monotonic()+2
    stable_checks = 0
    pending = deque()
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            if time.monotonic() >= check_at:
                high, current = _pressure()
                if high or current-swap >= 64 << 20:
                    stable_checks = 0
                    if limit > 1:
                        limit = max(1, limit//2)
                        profiling.backoff(function, limit)
                elif limit < workers:
                    stable_checks += 1
                    if stable_checks >= 3:
                        limit += 1
                        stable_checks = 0
                        profiling.backoff(function, limit, recovering=True)
                swap = current
                check_at = time.monotonic()+2
            while len(pending) < limit:
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                pending.append(pool.submit(function, item))
            if not pending:
                return
            yield _result(pending.popleft())
