"""Small, display-only records for conservative desktop registration."""
import base64
import json
import os
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import numpy as np

from .registration import valid_mask


def thumbnail(frame, stride):
    """Sample the masked registration grid with a separate log stretch per frame."""
    z = frame.mono[::stride, ::stride]
    good = valid_mask(frame)[::stride, ::stride] & (z > 0) & np.isfinite(z)
    result = np.zeros(z.shape, np.uint8)
    if good.any():
        values = np.log(z[good])
        lo, hi = np.percentile(values, [1, 99.9])
        result[good] = np.clip(24 + (values-lo)*224/max(hi-lo, 1e-12), 12, 255)
    return result


def make_publisher(auxiliaries, requested, factor):
    folder = os.environ.get('CORONAHDR_ALIGNMENT_DIR')
    if not folder:
        return None
    directory = Path(folder)
    failed = False

    @lru_cache(maxsize=32)
    def small(index, stride):
        return thumbnail(auxiliaries[index], stride)

    def publish(metric, shift, scores):
        nonlocal failed
        if failed:
            return
        try:
            path = [requested[i] for i in metric['path']]
            moving = auxiliaries[path[0]]
            stride = max(1, (max(moving.data.shape[:2])+319)//320)
            images = np.stack([small(i, stride) for i in path[:2]])
            record = dict(path=path, factor=factor, step=stride*factor, shape=images.shape[1:],
                          images=base64.b64encode(images.tobytes()).decode('ascii'),
                          scores=scores.round(7).tolist(), coarse=(np.array(metric['coarse_dy_dx'])*factor).tolist(),
                          refined=shift.tolist(), total=metric['shift_dy_dx'])
            directory.mkdir(exist_ok=True)
            name = f"pair-{path[0]:06d}-{path[1]:06d}-{uuid4().hex}.json"
            with (directory/name).open('x', encoding='utf-8') as stream:
                json.dump(record, stream, allow_nan=False, separators=(',', ':'))
            print('CORONAHDR_ALIGNMENT '+name, flush=True)
        except (OSError, ValueError, TypeError, MemoryError) as error:
            failed = True
            print(f'WARNING: Alignment replay unavailable: {error}', flush=True)

    return publish


def read_pair(file):
    if file.is_symlink() or not file.is_file() or file.stat().st_size > 512*1024:
        raise ValueError('Oversized alignment record')
    data = json.loads(file.read_text(encoding='utf-8'))
    h, w = data['shape']
    if type(h) is not int or type(w) is not int or not 0 < h <= 320 or not 0 < w <= 320:
        raise ValueError('Invalid registration dimensions')
    if (not isinstance(data['path'], list) or not 2 <= len(data['path']) <= 4096
            or any(type(i) is not int or not 0 <= i < 10**9 for i in data['path'])
            or any(type(data[k]) is not int or not 1 <= data[k] <= 10**6 for k in ('factor', 'step'))):
        raise ValueError('Invalid alignment path or scale')
    for key in ('coarse', 'refined', 'total'):
        values = data[key]
        if not isinstance(values, list) or len(values) != 2 or not all(
                type(v) in (float, int) and abs(v) < 10**8 for v in values):
            raise ValueError('Invalid alignment shift')
    raw = base64.b64decode(data['images'], validate=True)
    data['images'] = np.frombuffer(raw, np.uint8).reshape(2, h, w)
    grid = data['scores'] = np.asarray(data['scores'], float)
    if (grid.ndim != 2 or not 5 <= len(grid) <= 65 or grid.shape[1] != len(grid)
            or not np.isfinite(grid).all() or np.abs(grid).max() > 1.00001):
        raise ValueError('Invalid registration scores')
    return data
