"""Small, display-only records for conservative desktop registration."""
import base64
import json
import os
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from scipy.fft import fft2, fftshift

from .registration import registration_signal, valid_mask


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


FREQUENCY_LIMIT = 160
PAIR_SIZE_LIMIT = 768 * 1024


def frequency_samples(frame):
    """Compute display samples from the real FFT input, without retaining its full transform."""
    signal = registration_signal(frame, valid_mask(frame))
    transform = fftshift(fft2(signal))
    h, w = transform.shape
    scale = min(1., FREQUENCY_LIMIT/max(h, w))
    oh, ow = max(1, round(h*scale)), max(1, round(w*scale))
    magnitude = cv2.resize(np.log1p(np.abs(transform)), (ow, oh), interpolation=cv2.INTER_AREA)
    # Keep consecutive central frequency bins for phase, so a wrapped phase
    # ramp does not alias into artificial structure during downsampling.
    y, x = h//2-oh//2, w//2-ow//2
    return magnitude, transform[y:y+oh, x:x+ow].copy()


def frequency_record(moving, parent, lag):
    """Shared log magnitude and sampled cross-spectrum phase, separate from the solver."""
    magnitudes = np.stack([moving[0], parent[0]])
    lo, hi = np.percentile(magnitudes, [1, 99.9])
    strength = np.clip((magnitudes-lo)/max(float(hi-lo), 1e-12), 0, 1)
    phase = np.angle(parent[1]*np.conj(moving[1]))
    hue = np.uint8(np.clip((phase+np.pi)/(2*np.pi)*179, 0, 179))
    shared = np.log1p(np.minimum(np.abs(moving[1]), np.abs(parent[1])))
    value = np.uint8(35+220*np.clip((shared-lo)/max(float(hi-lo), 1e-12), 0, 1))
    return dict(shape=list(hue.shape), spectra=base64.b64encode(np.uint8(strength*255).tobytes()).decode('ascii'),
                phase=base64.b64encode(np.stack([hue, value]).tobytes()).decode('ascii'),
                log_range=[float(lo), float(hi)], lag_shape=list(lag['values'].shape),
                lag=base64.b64encode(lag['values'].tobytes()).decode('ascii'), bounds_yx=lag['bounds_yx'])


def frequency_images(diagnostics):
    """Color-render decoded diagnostics with identical palettes on desktop and in HTML."""
    def heatmap(values, palette):
        return cv2.cvtColor(cv2.applyColorMap(values, palette), cv2.COLOR_BGR2RGB)
    moving, parent = [heatmap(values, cv2.COLORMAP_INFERNO) for values in diagnostics['spectra']]
    hue, value = diagnostics['phase']
    phase = cv2.cvtColor(np.stack([hue, np.full_like(hue, 210), value], axis=-1), cv2.COLOR_HSV2RGB)
    lag = heatmap(diagnostics['lag'], cv2.COLORMAP_VIRIDIS)
    return moving, parent, phase, lag


def make_publisher(auxiliaries, requested, factor):
    folder = os.environ.get('CORONAHDR_ALIGNMENT_DIR')
    if not folder:
        return None
    directory = Path(folder)
    failed = False

    @lru_cache(maxsize=32)
    def small(index, stride):
        return thumbnail(auxiliaries[index], stride)

    @lru_cache(maxsize=32)
    def frequency(index):
        return frequency_samples(auxiliaries[index])

    def publish(metric, shift, scores, *, lag=None):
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
            if lag is not None:
                try:
                    record['frequency'] = frequency_record(frequency(path[0]), frequency(path[1]), lag)
                except (ValueError, MemoryError, cv2.error) as error:
                    print(f'WARNING: FFT diagnostics unavailable for this pair: {error}', flush=True)
            directory.mkdir(exist_ok=True)
            name = f"pair-{path[0]:06d}-{path[1]:06d}-{uuid4().hex}.json"
            with (directory/name).open('x', encoding='utf-8') as stream:
                json.dump(record, stream, allow_nan=False, separators=(',', ':'))
            print('CORONAHDR_ALIGNMENT '+name, flush=True)
        except (OSError, ValueError, TypeError, MemoryError) as error:
            failed = True
            print(f'WARNING: Alignment replay unavailable: {error}', flush=True)

    publish.accepts_lag = True
    return publish


def read_pair(file):
    if file.is_symlink() or not file.is_file() or file.stat().st_size > PAIR_SIZE_LIMIT:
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
    if 'frequency' in data:
        read_frequency(data['frequency'], data['coarse'], data['factor'])
    return data


def read_frequency(diagnostic, coarse, factor):
    """Validate array sizes and measured lag coordinates before decoding the optional panels."""
    def shape(key):
        dims = diagnostic[key]
        if (not isinstance(dims, list) or len(dims) != 2 or
                any(type(n) is not int or not 1 <= n <= FREQUENCY_LIMIT for n in dims)):
            raise ValueError('Invalid FFT diagnostic shape')
        return tuple(dims)

    def decode(key, dims):
        return np.frombuffer(base64.b64decode(diagnostic[key], validate=True), np.uint8).reshape(dims)

    dims = shape('shape')
    lag_dims = shape('lag_shape')
    bounds = diagnostic['bounds_yx']
    if (not isinstance(bounds, list) or len(bounds) != 4 or any(type(v) is not int or abs(v) > 10**8 for v in bounds) or
            not bounds[0] <= min(0, coarse[0]/factor) <= max(0, coarse[0]/factor) <= bounds[1] or
            not bounds[2] <= min(0, coarse[1]/factor) <= max(0, coarse[1]/factor) <= bounds[3] or
            bounds[0] == bounds[1] or bounds[2] == bounds[3] or min(lag_dims) < 2):
        raise ValueError('Invalid FFT lag bounds')
    limits = diagnostic['log_range']
    if (not isinstance(limits, list) or len(limits) != 2 or not all(type(v) in (float, int) and np.isfinite(v) for v in limits)
            or not 0 <= limits[0] <= limits[1]):
        raise ValueError('Invalid FFT display scale')
    diagnostic['spectra'] = decode('spectra', (2, *dims))
    diagnostic['phase'] = decode('phase', (2, *dims))
    if np.any(diagnostic['phase'][0] > 179):
        raise ValueError('Invalid FFT phase hue')
    diagnostic['lag'] = decode('lag', lag_dims)
