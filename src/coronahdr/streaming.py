"""Disk-backed detector preparation and tiled HDR; full-frame samples stay linear."""
from dataclasses import dataclass, field
import json
from pathlib import Path
from .profiling import operation
from .performance import integration_rows, peak_memory
import platform
import importlib.metadata
import numpy as np
from scipy.ndimage import map_coordinates
from .model import Frame
from .sensor import SensorFrame, phase_tile, PHASES
from .calibration import Master, build_master, subtract_detector, select_dark, dark_group_key
from .prepare import prepare_light
from .io import write_image


@dataclass
class CachedFrame:
    data: np.ndarray
    metadata: dict
    path: Path
    auxiliary: dict = field(default_factory=dict)
    detector: bool = False
    prepared_directory: Path | None = None

    @property
    def scale(self):
        return self.metadata.get('relative_scale', self.metadata['exposure_s'])


class PatchedData:
    """Immutable prepared pixels with sparse, exact native-grid replacements."""

    def __init__(self, base, indices=None, values=None):
        self.base = base
        self.shape, self.dtype, self.ndim = base.shape, base.dtype, base.ndim
        self.size, self.nbytes = base.size, base.nbytes
        self.indices = np.empty(0, np.int64) if indices is None else indices
        self.values = np.empty((0, *base.shape[2:]), base.dtype) if values is None else values
        if (self.indices.ndim != 1 or self.indices.dtype != np.int64
                or self.values.shape != (len(self.indices), *base.shape[2:])
                or self.values.dtype != base.dtype
                or (len(self.indices) and (self.indices[0] < 0 or self.indices[-1] >= np.prod(base.shape[:2])
                    or np.any(np.diff(self.indices) <= 0)))):
            raise ValueError('Invalid prepared pixel patches')

    def add_band(self, start, values, points, radius):
        # Native repair changes only the selected samples. Bilinear Bayer
        # interpolation expands their influence by one pixel in each direction.
        width = self.shape[1]
        end = start+len(values)
        indices = np.unique(np.array([y*width+x for px, py in points
            for y in range(max(start, py-radius), min(end, py+radius+1))
            for x in range(max(0, px-radius), min(width, px+radius+1))], dtype=np.int64))
        y, x = np.divmod(indices-start*width, width)
        self.indices = np.concatenate((self.indices, indices))
        self.values = np.concatenate((self.values, values[y, x]), axis=0)

    def __getitem__(self, key):
        keys = key if isinstance(key, tuple) else (key,)
        first = keys[0]
        if isinstance(first, (int, np.integer)):
            row = int(first) % self.shape[0] if first < 0 else int(first)
            if not -self.shape[0] <= first < self.shape[0]:
                raise IndexError('Prepared pixel row is out of bounds')
            return self[(slice(row, row+1), *keys[1:])][0]
        if first is Ellipsis and len(keys) == 2 and self.ndim == 3 and isinstance(keys[1], (int, np.integer)):
            plane = self.base[..., keys[1]].copy()
            y, x = np.divmod(self.indices, self.shape[1])
            plane[y, x] = self.values[:, keys[1]]
            return plane
        if not isinstance(first, slice) or first.step not in (None, 1):
            return self[:][key]
        start, stop, _ = first.indices(self.shape[0])
        width = self.shape[1]
        lo, hi = np.searchsorted(self.indices, [start*width, stop*width])
        if lo == hi:
            return self.base[key]
        column = keys[1] if len(keys) > 1 else slice(None)
        if isinstance(column, slice) and column.step in (None, 1):
            left, right, _ = column.indices(width)
            y, x = np.divmod(self.indices[lo:hi]-start*width, width)
            inside = (x >= left) & (x < right)
            if not inside.any():
                return self.base[key]
            block = self.base[start:stop, left:right].copy()
            block[y[inside], x[inside]-left] = self.values[lo:hi][inside]
            return block[(slice(None), slice(None), *keys[2:])]
        block = self.base[start:stop].copy()
        y, x = np.divmod(self.indices[lo:hi]-start*width, width)
        block[y, x] = self.values[lo:hi]
        return block[(slice(None), *keys[1:])]

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self[:], dtype=dtype, copy=copy)


def bands(height, rows):
    start = 0
    while start < height:
        end = min(height, start+rows)
        if height-end < 32:
            end = height
        yield start, end
        start = end


def sliced_metadata(frame, start, end, x=0, width=None):
    m = dict(frame.metadata)
    width = frame.data.shape[1] if width is None else width
    ax, ay, *_ = m.get('active_area_xywh', [0, 0, frame.data.shape[1], frame.data.shape[0]])
    m['active_area_xywh'] = [ax+x, ay+start, width, end-start]
    if m.get('lunar_disk') is not None:
        cx, cy, radius = m['lunar_disk']
        m['lunar_disk'] = [cx-x, cy-start, radius]
    m['defective_pixels_xy'] = [[px-x, py-start] for px, py in m.get('defective_pixels_xy', [])
                               if x <= px < x+width and start <= py < end]
    for name in ('auto_defect_pixels_xy', 'repair_defects_xy'):
        if name in m:
            m[name] = [[px-x, py-start] for px, py in m[name] if x <= px < x+width and start <= py < end]
    if 'repair_defects_xyc' in m:
        m['repair_defects_xyc'] = [[px-x, py-start, c] for px, py, c in m['repair_defects_xyc']
                                   if x <= px < x+width and start <= py < end]
    return m


def slice_input(frame, start, end, x=0, width=None):
    width = frame.data.shape[1] if width is None else width
    data = frame.data[start:end, x:x+width]
    metadata = sliced_metadata(frame, start, end, x, width)
    if isinstance(frame, Master):
        return Master(data, metadata, frame.provenance)
    if frame.detector:
        return SensorFrame(data, metadata, frame.path)
    auxiliary = {key: value[start:end, x:x+width] for key, value in frame.auxiliary.items()}
    return Frame(data, metadata, frame.path, auxiliary)


def mapped(path, shape, dtype=np.float64):
    return np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)


def cache_input(frame, directory):
    directory.mkdir()
    # Preserve the decoded source dtype exactly; calibration still computes float64.
    dtype = np.dtype(frame.metadata.get('source_dtype', frame.data.dtype))
    data = mapped(directory/'source.npy', frame.data.shape, dtype)
    data[:] = frame.data
    data.flush()
    return CachedFrame(data, frame.metadata, frame.path, detector=isinstance(frame, SensorFrame))


def tiled_master(inputs, role, directory, rows, *, group_index=1, group_count=1):
    if not inputs:
        raise ValueError(f'No {role} calibration inputs')
    activity = f'Building {role.replace("_", "-")} master {group_index}/{group_count}'
    print(f'{activity} from {len(inputs)} frames', flush=True)
    print(f'{activity}: 0/{inputs[0].data.shape[0]} rows', flush=True)
    data = mapped(directory/f'{role}.npy', inputs[0].data.shape)
    from .performance import workers_for, ordered_map
    row_bands = list(bands(data.shape[0], rows))
    band_samples = max(end-start for start, end in row_bands)*int(np.prod(data.shape[1:]))
    # Each worker owns copies of its source band, median scratch and output band.
    workers = workers_for('calibration master bands', len(row_bands),
                          band_samples*(40*len(inputs)+32) + (64 << 20), shared=data.nbytes)

    def read_bands():
        for start, end in row_bands:
            slices = [slice_input(frame, start, end) for frame in inputs]
            # SensorFrame owns float64 copies, so only this thread touches the source maps.
            for source in inputs:
                release_pages(source)
            yield start, end, slices

    def integrate_band(item):
        start, end, slices = item
        tile = build_master(slices, role, log_black_level_variation=start == 0)
        return start, end, tile

    first = None
    missing = 0
    for start, end, tile in ordered_map(integrate_band, read_bands(), workers):
        if first is None:
            first = tile
        data[start:end] = tile.data
        missing += int((~np.isfinite(tile.data)).sum())
        print(f'{activity}: {end}/{data.shape[0]} rows', flush=True)
    metadata = dict(first.metadata, active_area_xywh=inputs[0].metadata['active_area_xywh'],
                    master_missing_samples=missing)
    data.flush()
    return Master(data, metadata, [dict(path=str(f.path), metadata=f.metadata) for f in inputs])


def tiled_flat(flat, bias, dark, directory, rows):
    corrected = mapped(directory/'corrected_flat.npy', flat.data.shape)
    steps = None
    print(f'Correcting flat master: 0/{flat.data.shape[0]} rows', flush=True)
    for start, end in bands(flat.data.shape[0], rows):
        corrected[start:end], steps = subtract_detector(slice_input(flat, start, end),
            slice_input(bias, start, end) if bias else None,
            slice_input(dark, start, end) if dark else None)
        print(f'Correcting flat master: {end}/{flat.data.shape[0]} rows', flush=True)
    factors = {}
    state = flat.metadata['state']
    if state == 'linear_cfa':
        tile = phase_tile(flat.metadata['cfa_pattern'], flat.metadata['active_area_xywh'][:2])
        groups = [(phase, (slice(int(np.argwhere(tile == phase)[0, 0]), None, 2),
                          slice(int(np.argwhere(tile == phase)[0, 1]), None, 2))) for phase in PHASES]
    elif state == 'linear_rgb':
        groups = [(name, (slice(None), slice(None), i)) for i, name in enumerate(('R', 'G', 'B'))]
    else:
        groups = [('mono', (slice(None), slice(None)))]
    normalized = mapped(directory/'normalized_flat.npy', flat.data.shape)
    print(f'Normalizing flat master: 0/{len(groups)} components', flush=True)
    for completed, (name, selection) in enumerate(groups, 1):
        values = corrected[selection]
        valid = np.isfinite(values) & (values > 0)
        if valid.sum() < 16:
            raise ValueError(f'Insufficient positive corrected flat samples for {name}')
        factors[name] = float(np.median(values[valid]))
        normalized[selection] = np.where(valid, values/factors[name], np.nan)
        print(f'Normalizing flat master: {completed}/{len(groups)} components — {name}', flush=True)
    normalized.flush()
    return Master(normalized, dict(flat.metadata, flat_normalization=factors,
        flat_normalization_method='one median per detector phase/channel after pedestal/dark-flat correction; no light normalization',
        flat_corrections=steps), flat.provenance)


@operation('Prepare frame')
def cache_prepared(frame, bias, dark, flat, directory, rows, *, unchanged=None, registration=None):
    directory.mkdir()
    shape = (*frame.data.shape[:2], 3) if frame.metadata['state'] == 'linear_cfa' else frame.data.shape
    copied = set()
    shared = set()
    detected_points = frame.metadata.get('auto_defect_pixels_xy', [])
    changed_points = (frame.metadata.get('repair_defects_xy', [])
                      if frame.metadata.get('defect_policy') == 'aesthetic' and frame.metadata.get('repair_defects_prequalified')
                      else detected_points)
    defect_rows = [y for _, y in changed_points]

    def output_map(key, shape, dtype):
        path = directory/f'{key}.npy'
        original = None if unchanged is None else (
            unchanged.data if key == 'data' else unchanged.auxiliary.get(key))
        if isinstance(original, np.memmap):
            if key == 'data':
                copied.add(key)
                return PatchedData(np.load(original.filename, mmap_mode='r'))
            if key in ('coverage', 'lunar', 'saturation') or not changed_points:
                shared.add(key)
                copied.add(key)
                return np.load(original.filename, mmap_mode='r')
            import shutil
            import sys
            # APFS copy-on-write clones keep untouched rows shared with the
            # immutable preparation. Other filesystems can bulk-copy instead.
            if sys.platform == 'darwin':
                import subprocess
                cloned = subprocess.run(['/bin/cp', '-c', str(original.filename), str(path)],
                                        capture_output=True, check=False).returncode == 0
            else:
                cloned = False
            if not cloned:
                shutil.copyfile(original.filename, path)
            copied.add(key)
            return np.load(path, mmap_mode='r+')
        return mapped(path, shape, dtype)

    data = output_map('data', shape, np.float64)
    auxiliaries = {key: output_map(key, shape[:2], np.float64 if key == 'soft_weight' else bool)
                   for key in ('coverage', 'lunar', 'saturation', 'low_signal', 'defective', 'soft_weight')}
    if frame.metadata.get('auto_defect_pixels_xy'):
        auxiliaries.update({key: mapped(directory/f'{key}.npy', shape[:2], bool)
            for key in ('detected_defects', 'repaired', 'repair_footprint')})
    first_metadata = None
    reused_bands = 0
    analysis = None
    reduced = 0
    previous_analysis = None
    if len(shape) == 3 and frame.metadata.get('lunar_disk') is not None:
        from .recovery import analysis_block, cached_analysis_image
        analysis = np.empty((shape[0]//8, shape[1]//8, 3))
        usable = np.empty(analysis.shape[:2], bool)
        if unchanged is not None and unchanged.scale == frame.scale:
            previous_analysis = cached_analysis_image(unchanged)

    registration_images = {}
    if registration is not None:
        factor, roi = registration
        x, y, width, height = roi or (0, 0, shape[1], shape[0])
        if min(x, y) >= 0 and x+width <= shape[1] and y+height <= shape[0]:
            choices = [(factor, 'mean')]
            if len(shape) == 3:
                choices.extend((f, 'green') for f in sorted({2, factor}))
            for f, channel in choices:
                if f >= 2 and min(width, height) >= 32*f:
                    dimensions = (height//f, width//f)
                    registration_images[f, channel] = (np.empty(dimensions), np.empty(dimensions, bool), 0)

    def reduce_registration(end):
        for (f, channel), (image, valid, completed) in registration_images.items():
            stop = min(image.shape[0], max(0, (end-y)//f))
            if stop <= completed:
                continue
            region = np.s_[y+completed*f:y+stop*f, x:x+image.shape[1]*f]
            source = data[region]
            if channel == 'green':
                source = source[..., 1]
            finite = np.isfinite(source)
            if source.ndim == 3:
                finite = finite.all(axis=-1)
                source = source.mean(axis=-1)
            good = finite & auxiliaries['coverage'][region]
            for key in ('lunar', 'saturation', 'low_signal', 'defective'):
                good &= ~auxiliaries[key][region]
            dimensions = (stop-completed, f, image.shape[1], f)
            image[completed:stop] = np.nan_to_num(source).reshape(dimensions).mean(axis=(1, 3))
            valid[completed:stop] = good.reshape(dimensions).all(axis=(1, 3))
            registration_images[f, channel] = (image, valid, stop)

    def reduce_analysis(end, unchanged_start=None, prepared_start=None, prepared_values=None):
        nonlocal reduced
        if analysis is None or end//8 == reduced:
            return
        stop = end//8
        if previous_analysis is not None and unchanged_start is not None and reduced*8 >= unchanged_start:
            analysis[reduced:stop], usable[reduced:stop] = (array[reduced:stop] for array in previous_analysis)
        else:
            region = np.s_[reduced*8:stop*8, :analysis.shape[1]*8]
            samples = (prepared_values[reduced*8-prepared_start:stop*8-prepared_start, :analysis.shape[1]*8]
                       if prepared_values is not None and reduced*8 >= prepared_start else data[region])
            analysis[reduced:stop], usable[reduced:stop] = analysis_block(
                samples, *(auxiliaries[key][region] for key in ('coverage', 'saturation', 'defective')),
                8, frame.scale)
        reduced = stop

    for start, end in bands(shape[0], rows):
        halo = 6 if frame.metadata.get('repair_defects_xy') else 2
        lo, hi = max(0, start-halo), min(shape[0], end+halo)
        # A confirmed defect only changes its native sample and local demosaic
        # footprint. An already prepared, verified clean band needs no recalibration.
        if unchanged is not None and first_metadata is not None and not any(lo <= y < hi for y in defect_rows):
            if 'data' not in copied:
                data[start:end] = unchanged.data[start:end]
            for key, target in auxiliaries.items():
                original = unchanged.auxiliary.get(key)
                if key not in copied:
                    target[start:end] = original[start:end] if original is not None else False
                if key == 'detected_defects':
                    for px, py in detected_points:
                        if start <= py < end:
                            target[py, px] = True
            reused_bands += 1
            reduce_analysis(end, start)
            reduce_registration(end)
            continue
        tile = slice_input(frame, lo, hi)
        if frame.detector:
            prepared = prepare_light(tile, *[slice_input(master, lo, hi) if master else None for master in (bias, dark, flat)])
        else:
            prepared = tile
        if first_metadata is None:
            first_metadata = prepared.metadata
        section = slice(start-lo, end-lo)
        if isinstance(data, PatchedData):
            data.add_band(start, prepared.data[section], changed_points, int(frame.metadata['state'] == 'linear_cfa'))
        else:
            data[start:end] = prepared.data[section]
        masks = prepared.masks()
        maximum = prepared.data.max(axis=-1) if prepared.data.ndim == 3 else prepared.data
        high = np.clip((prepared.metadata['white_level']-maximum)/(.2*prepared.metadata['white_level']), 0, 1)
        for key, target in auxiliaries.items():
            if key in shared:
                continue
            if key == 'soft_weight':
                low = np.clip((prepared.mono-prepared.metadata['low_signal'])/(.05*(prepared.metadata['white_level']-prepared.metadata['low_signal'])), 0, 1)
                source = prepared.auxiliary.get('high_weight', high*high*(3-2*high))*(low*low*(3-2*low))
                source = np.nan_to_num(source)
            else:
                source = masks[key] if key in masks else prepared.auxiliary.get(key)
                if source is None:
                    source = np.zeros(prepared.data.shape[:2], bool)
            target[start:end] = source[section]
        reduce_analysis(end, prepared_start=start, prepared_values=prepared.data[section])
        reduce_registration(end)
    metadata = dict(first_metadata, active_area_xywh=frame.metadata.get('active_area_xywh', [0, 0, shape[1], shape[0]]),
                    lunar_disk=frame.metadata['lunar_disk'], defective_pixels_xy=[])
    if frame.detector:
        metadata['source_detector_metadata'] = frame.metadata
        metadata['calibration_masters'] = {name: m.metadata for name, m in [('bias', bias), ('dark', dark), ('flat', flat)] if m}
    for name in ('auto_defect_pixels_xy', 'repair_defects_xy', 'repair_defects_xyc',
                 'repair_defects_prequalified', 'defect_policy'):
        if name in frame.metadata:
            metadata[name] = frame.metadata[name]
    if 'repaired' in auxiliaries:
        metadata['repaired_defects_xy'] = np.argwhere(auxiliaries['repaired'])[:, ::-1].tolist()
        metadata['repaired_native_count'] = int(auxiliaries['repaired'].sum())
    if isinstance(data, PatchedData):
        np.savez(directory/'data-patches-v1.npz', indices=data.indices, values=data.values)
    else:
        data.flush()
    for key, array in auxiliaries.items():
        if key not in shared:
            array.flush()
    if shared:
        (directory/'shared-maps.json').write_text(json.dumps(sorted(shared)))
    if analysis is not None:
        np.savez(directory/'analysis-bin8-v1.npz', image=analysis, usable=usable, scale=frame.scale)
    for (f, channel), (image, valid, _) in registration_images.items():
        np.savez(directory/f'registration-{channel}-{f}-v1.npz', image=image, valid=valid, roi=[x, y, width, height])
    (directory/'metadata.json').write_text(json.dumps(metadata, indent=2))
    if unchanged is not None:
        print(f'PERFORMANCE defect preparation {directory.name}: reused {reused_bands} unaffected row bands', flush=True)
        if isinstance(data, PatchedData):
            print(f'PERFORMANCE defect preparation {directory.name}: {len(data.indices)} patched pixels; '
                  f'{len(shared)} shared masks/weights', flush=True)
    return CachedFrame(data, metadata, frame.path, auxiliaries, prepared_directory=directory)


@operation('Build registration image')
def registration_auxiliary(frame, factor, roi=None):
    height, width = frame.data.shape[:2]
    x, y, width, height = roi or [0, 0, width, height]
    if min(x, y) < 0 or min(width, height) < 32*factor or x+width > frame.data.shape[1] or y+height > frame.data.shape[0]:
        raise ValueError('Registration ROI must fit every frame and contain at least 32x32 auxiliary pixels')
    oh, ow = height//factor, width//factor
    keys = ('coverage', 'lunar', 'saturation', 'low_signal', 'defective')
    metadata = dict(frame.metadata, state='linear_mono', lunar_disk=None, low_signal=-1e300,
                    white_level=1e300, active_area_xywh=[0, 0, ow, oh], defective_pixels_xy=[])

    def result(image, valid):
        return Frame(image, metadata, frame.path, dict(coverage=valid, defective=~valid,
                     lunar=np.zeros(valid.shape, bool), saturation=np.zeros(valid.shape, bool), low_signal=np.zeros(valid.shape, bool)))

    if isinstance(frame.data, np.memmap) and not frame.metadata.get('defective_pixels_xy'):
        from zipfile import BadZipFile
        directory = Path(frame.data.filename).parent
        channel = frame.metadata.get('registration_channel', 'mean')
        path = directory/f'registration-{channel}-{factor}-v1.npz'
        try:
            stamp = path.stat().st_mtime_ns
            arrays = (frame.data, *(frame.auxiliary.get(key) for key in keys))
            native = frame.data.base
            layout = ((channel == 'mean' and not isinstance(native, np.memmap) and frame.data.flags.c_contiguous)
                      or (channel == 'green' and isinstance(native, np.memmap) and native.ndim == 3
                          and native.shape == (*frame.data.shape, 3) and frame.data.ctypes.data == native.ctypes.data + native.itemsize))
            if layout and all(isinstance(a, np.memmap) and Path(a.filename) == directory/f'{key}.npy'
                   and Path(a.filename).stat().st_mtime_ns <= stamp for a, key in zip(arrays, ('data', *keys))):
                with np.load(path, allow_pickle=False) as saved:
                    image, valid = saved['image'], saved['valid']
                    if (np.array_equal(saved['roi'], [x, y, width, height]) and image.shape == (oh, ow)
                            and image.dtype == np.float64 and valid.shape == (oh, ow) and valid.dtype == np.bool_):
                        return result(image, valid)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass
    image = np.zeros((oh, ow))
    valid = np.zeros((oh, ow), bool)
    for row in range(0, oh, 32):
        count = min(32, oh-row)
        source_row = y+row*factor
        size = max(count*factor, 32)
        lo = min(source_row, frame.data.shape[0]-size)
        tile = slice_input(frame, lo, lo+size, x, width)
        section = slice(source_row-lo, source_row-lo+count*factor)
        masks = tile.masks()
        good = masks['coverage'] & ~(masks['lunar'] | masks['saturation'] | masks['low_signal'] | masks['defective'])
        mono = tile.mono[section, :ow*factor]
        image[row:row+count] = np.nan_to_num(mono).reshape(count, factor, ow, factor).mean(axis=(1, 3))
        valid[row:row+count] = good[section, :ow*factor].reshape(count, factor, ow, factor).all(axis=(1, 3))
    return result(image, valid)


def output_canvas(frames, shifts, policy):
    if policy not in ('reference', 'union', 'intersection'):
        raise ValueError('canvas must be explicitly reference, union or intersection')
    if policy == 'reference':
        return (0, 0), frames[0].data.shape[:2]
    if policy == 'intersection':
        if any(np.asarray(s).shape != (2,) for s in shifts):
            raise ValueError('Intersection canvas requires translation-only geometry')
        low = np.ceil(np.max(shifts, axis=0)).astype(int)
        high = np.floor(np.min([np.array(f.data.shape[:2])-1+s for f, s in zip(frames, shifts)], axis=0)).astype(int)+1
        if np.any(high <= low):
            raise ValueError('No shared rectangular field between the accepted frames')
        return tuple(int(v) for v in low), tuple(int(v) for v in high-low)
    if any(np.asarray(s).shape == (3,3) for s in shifts):
        from .rigid import apply_points
        bounds=[]
        for f,a in zip(frames,shifts):
            h,w=f.data.shape[:2]
            corners=np.array([[-.5,-.5],[-.5,w-.5],[h-.5,-.5],[h-.5,w-.5]])
            bounds.extend(apply_points(np.asarray(a),corners))
        low=np.floor(np.min(bounds,axis=0)+.5).astype(int)
        high=np.ceil(np.max(bounds,axis=0)+.5).astype(int)
        return tuple(int(v) for v in low),tuple(int(v) for v in high-low)
    low = np.floor(np.min(shifts, axis=0)).astype(int)
    high = np.ceil(np.max([np.array(f.data.shape[:2])+s for f, s in zip(frames, shifts)], axis=0)).astype(int)
    return tuple(int(v) for v in low), tuple(int(v) for v in high-low)


def sample_band(array, delta, start, end, width, order=1):
    return _band_sampler(array.shape[:2], delta, start, end, width, order)(array)


def _band_sampler(source_shape, delta, start, end, width, order=1):
    """Share one inverse coordinate grid across the frame, masks and weights."""
    if np.asarray(delta).shape == (3,3):
        inverse=np.linalg.inv(delta)
        y,x=np.ogrid[start:end, :width]
        yy=inverse[0,0]*y+inverse[0,1]*x+inverse[0,2]
        xx=inverse[1,0]*y+inverse[1,1]*x+inverse[1,2]
    else:
        yy = np.arange(start, end)[:, None]-delta[0]
        xx = np.arange(width)[None, :]-delta[1]
    y0, x0 = max(0, int(np.floor(yy.min()))-1), max(0, int(np.floor(xx.min()))-1)
    y1, x1 = min(source_shape[0], int(np.ceil(yy.max()))+2), min(source_shape[1], int(np.ceil(xx.max()))+2)
    coordinates = np.empty((2, end-start, width))
    np.subtract(yy, y0, out=coordinates[0])
    np.subtract(xx, x0, out=coordinates[1])

    @operation('Interpolate band')
    def sample(array):
        if array.shape[:2] != source_shape:
            raise ValueError('HDR source and auxiliary dimensions differ')
        shape = (end-start, width, *array.shape[2:])
        if y0 >= y1 or x0 >= x1:
            return np.zeros(shape)
        block = array[y0:y1, x0:x1]
        if block.dtype == np.bool_:
            if not block.any():
                return np.zeros(shape)
        else:
            block = np.asarray(block, dtype=np.float64)
            if not np.isfinite(block).all():
                block = np.nan_to_num(block)
        if array.ndim == 2:
            return map_coordinates(block, coordinates, output=np.float64, order=order, prefilter=False)
        result = np.empty(shape)
        for channel in range(array.shape[2]):
            map_coordinates(block[..., channel], coordinates, output=result[..., channel],
                            order=order, prefilter=False)
        return result

    return sample


@operation('Export map')
def export_map(path, array, metadata, dtype='float32'):
    """Use FITS uint8 for masks and float32 for scientific samples/weights."""
    if dtype == 'float32':
        write_image(path, array, metadata)
    else:
        from astropy.io import fits
        header = fits.Header()
        header['CHDRMETA'] = json.dumps(metadata)
        header['BUNIT'] = metadata.get('unit', '1')
        fits.PrimaryHDU(np.asarray(array, dtype=dtype), header).writeto(path)


def coverage_summary(folder):
    """Unresolved clipping is a subset of gaps. Lunar means any input lunar mask."""
    from astropy.io import fits
    support = fits.getdata(folder/'support.fits', memmap=True)
    saturation = fits.getdata(folder/'unresolved_saturation.fits', memmap=True)
    moon = fits.getdata(folder/'lunar.fits', memmap=True) if (folder/'lunar.fits').is_file() else None
    if saturation.shape != support.shape:
        raise ValueError('Saturation and support masks disagree')
    if moon is not None and moon.shape != support.shape:
        raise ValueError('Lunar and support mask dimensions disagree')
    gaps = saturated = lunar = 0
    overlap = None if moon is None else 0
    for start in range(0, len(support), 128):
        band = slice(start, start+128)
        missing = support[band] == 0
        clipped = saturation[band] > 0
        if np.any(clipped & ~missing):
            raise ValueError('Saturation and support masks disagree')
        gaps += int(missing.sum())
        saturated += int(clipped.sum())
        if moon is not None:
            occulted = moon[band] > 0
            lunar += int(np.count_nonzero(missing & occulted))
            overlap += int(np.count_nonzero(clipped & occulted))
    return dict(total_pixels=support.size, valid_fraction=1-gaps/support.size,
                unsupported_lunar=lunar, unsupported_outside_lunar=gaps-lunar,
                unresolved_saturation=saturated, unresolved_saturation_lunar=overlap,
                unresolved_saturation_outside_lunar=None if overlap is None else saturated-overlap)


def _aligned_inputs(frames, shifts, origin, start, end, width, share_entry, limb_disk):
    """Stream default inputs. Buffer only masks and weights for joint share entry."""
    buffered = []
    distance = None
    if limb_disk is not None:
        cx, cy, radius = limb_disk
        yy, xx = np.ogrid[start:end, :width]
        distance = np.hypot(yy+origin[0]-cy, xx+origin[1]-cx)-radius
        share_entry = np.any(np.abs(distance) < 12)
    for frame, displacement in zip(frames, shifts):
        delta = np.asarray(displacement, dtype=float).copy()
        if delta.shape == (3, 3):
            delta[:2, 2] -= origin
        else:
            delta -= origin
        sample = _band_sampler(frame.data.shape[:2], delta, start, end, width)
        masks = {}
        for key in ('coverage', 'lunar', 'saturation', 'low_signal', 'defective'):
            sampled = sample(frame.auxiliary[key])
            masks[key] = sampled >= 1-1e-9 if key == 'coverage' else sampled > 1e-9
        valid = masks['coverage'] & ~(masks['lunar'] | masks['saturation'] | masks['low_signal'] | masks['defective'])
        w = sample(frame.auxiliary['soft_weight'])
        w[~valid] = 0
        if not share_entry:
            yield frame, masks, w, sample
        else:
            entry = np.clip(sample(frame.auxiliary['entry']), 0, 1)
            buffered.append((frame, masks, w, entry, delta))
        del sample
    if share_entry:
        from .aesthetic import adaptive_limb_weights, exposure_shares
        weights = np.stack([v[2] for v in buffered])
        entry = np.stack([v[3] for v in buffered])
        shares = (exposure_shares(weights, entry) if distance is None else
                  adaptive_limb_weights(weights, entry, distance))
        for (frame, masks, _, _, delta), w in zip(buffered, shares):
            yield frame, masks, w, _band_sampler(frame.data.shape[:2], delta, start, end, width)


@operation('Write FITS bands')
def _write_map_band(path, key, array, shape, start, wide=False):
    """Append contiguous FITS rows, keeping file handle count independent of frame count."""
    dtype = np.dtype('>f4' if key == 'weight' else '>i4' if wide else 'u1')
    with path.open('ab' if start else 'xb') as stream:
        if not start:
            from astropy.io import fits
            header = fits.Header()
            header['CHDRMETA'] = json.dumps(dict(meaning=key, unit='1'))
            header['BUNIT'] = '1'
            header = fits.PrimaryHDU(np.empty((1, 1), dtype=dtype), header).header
            header['NAXIS1'], header['NAXIS2'] = shape[1], shape[0]
            stream.write(header.tostring().encode('ascii'))
        # A hole reads back as zeros on sparse-capable filesystems. Restrict
        # this to integer masks so floating-point signed zeros stay exact.
        if key != 'weight' and not array.any():
            stream.truncate(stream.tell() + array.size*dtype.itemsize)
            stream.seek(0, 2)
        else:
            stream.write(np.ascontiguousarray(array, dtype=dtype))
        if start + len(array) == shape[0]:
            stream.write(bytes(-(shape[0]*shape[1]*dtype.itemsize) % 2880))


def accumulate_tiled(frames, shifts, origin, shape, output, work, rows, radiance_correction=None, *, share_entry=False, limb_disk=None):
    channels = frames[0].data.shape[2:] if frames[0].data.ndim == 3 else ()
    master = mapped(work/'master.npy', (*shape, *channels), np.float32)
    names = ('coverage', 'lunar', 'saturation', 'low_signal', 'defective', 'contributions', 'support', 'unresolved_saturation', 'weight')
    from .performance import workers_for, ordered_map
    pixels = (rows+31)*shape[1]
    workers = 1 if share_entry or limb_disk is not None else workers_for(
        'integration', len(frames), pixels*256, cap=8, shared=pixels*160)
    print(f'PERFORMANCE integration band height: {rows} rows', flush=True)
    # A caller may reuse the same underlying mapping for more than one frame.
    mappings = [id(a._mmap) for frame in frames for a in (frame.data.base if isinstance(frame.data, PatchedData) else frame.data, *frame.auxiliary.values())
                if isinstance(a, np.memmap) and a._mmap is not None]
    shared_mappings = len(set(mappings)) != len(mappings)
    counter = np.uint8 if len(frames) <= 255 else np.uint32
    directories = [output/f'frame_{index:03d}' for index in range(len(frames))]
    for directory in directories:
        directory.mkdir()
    if share_entry:
        tiles = ((y, min(y+rows, shape[0])) for y in range(0, shape[0], rows))
    else:
        tiles = bands(shape[0], rows)
    for start, end in tiles:
        numerator = np.zeros((end-start, shape[1], *channels))
        counts = {key: np.zeros((end-start, shape[1]), counter) for key in names if key != 'weight'}
        weight = np.zeros((end-start, shape[1]))
        eligible = np.zeros_like(weight, counter)
        unsaturated = np.zeros_like(eligible)

        def prepare(index, aligned):
            frame, masks, w, sample = aligned
            values = sample(frame.data)
            values /= frame.scale
            del sample
            if radiance_correction is not None:
                values = radiance_correction(index, values, start, end)
                if values.shape != (end-start, shape[1], *channels) or not np.isfinite(values).all():
                    raise ValueError('Radiance correction returned invalid samples or shape')
            else:
                np.nan_to_num(values, copy=False)
            return frame, masks, w, values

        def independent(index):
            aligned = _aligned_inputs([frames[index]], [shifts[index]], origin, start, end, shape[1], False, None)
            return prepare(index, next(aligned))

        if workers == 1:
            inputs = _aligned_inputs(frames, shifts, origin, start, end, shape[1], share_entry, limb_disk)
            samples = (prepare(i, item) for i, item in enumerate(inputs))
        else:
            samples = ordered_map(independent, range(len(frames)), workers)
        # Keep floating point reductions in input order, regardless of completion order.
        for index, (frame, masks, w, values) in enumerate(samples):
            for key, mask in masks.items():
                counts[key] += mask
            numerator += values*w[..., None] if channels else values*w
            weight += w
            counts['contributions'] += w > 0
            observed = masks['coverage'] & ~masks['lunar'] & ~masks['defective']
            eligible += observed
            unsaturated += observed & ~masks['saturation']
            for key, array in {**masks, 'weight': w}.items():
                _write_map_band(directories[index]/f'{key}.fits', key, array, shape, start)
            if not shared_mappings:
                release_pages(frame)
        result = np.full(numerator.shape, np.nan)
        np.divide(numerator, weight[..., None] if channels else weight, out=result,
                  where=(weight > 0)[..., None] if channels else weight > 0)
        master[start:end] = result
        if not np.isfinite(master[start:end][weight > 0]).all():
            raise ValueError(f'Non-finite supported HDR samples in rows {start}:{end}')
        counts['support'] = weight > 0
        counts['unresolved_saturation'] = (eligible > 0) & (unsaturated == 0)
        for key in names:
            array = weight if key == 'weight' else counts[key]
            _write_map_band(output/f'{key}.fits', key, array, shape, start, len(frames) > 255)
        method = 'Aesthetic' if radiance_correction else 'Weighted'
        print(f'{method} HDR rows {start}:{end} of {shape[0]}', flush=True)
    return master


def release_pages(frame):
    """Release visited image pages, retaining read-only mappings when supported."""
    import mmap

    def reopen(array):
        if not isinstance(array, np.memmap) or array._mmap is None:
            return array
        if array.mode == 'r' and hasattr(array._mmap, 'madvise') and hasattr(mmap, 'MADV_DONTNEED'):
            try:
                # Drop the mapping's resident pages without thousands of file
                # closes, header reads and remaps during band integration.
                array._mmap.madvise(mmap.MADV_DONTNEED)
                return array
            except (OSError, ValueError):
                pass
        path = array.filename
        if array.mode != 'r':
            array.flush()
        array._mmap.close()
        return np.load(path, mmap_mode='r')
    if isinstance(frame.data, PatchedData):
        frame.data.base = reopen(frame.data.base)
    else:
        frame.data = reopen(frame.data)
    if isinstance(frame, CachedFrame):
        frame.auxiliary = {key: reopen(value) for key, value in frame.auxiliary.items()}


def light_preparation_memory(frame, rows):
    """Budget the disk-backed output maps, native input, band scratch and serial decoder."""
    height, width = frame.data.shape[:2]
    pixels = height*width
    channels = 3 if frame.metadata['state'] in ('linear_cfa', 'linear_rgb') else 1
    extra_masks = 3 if frame.metadata.get('auto_defect_pixels_xy') else 0
    output_bytes = pixels*(8*channels + 8 + 5 + extra_masks)
    # Halo, final-band merging, and temporary arrays from calibration and demosaic.
    band_pixels = min(height, rows+31+12)*width
    task_bytes = frame.data.nbytes + output_bytes + band_pixels*192 + (64 << 20)
    # Only the owning thread decodes and caches another original at any one time.
    shared = frame.data.size*8 + (256 << 20)
    return task_bytes, shared


def prepare_disk_inputs(recipe, base, work, rows):
    from .pipeline import load_item
    from .performance import workers_for, ordered_map
    calibration = recipe.get('calibration', {})
    if set(calibration)-{'bias', 'dark', 'flat', 'dark_flat'}:
        raise ValueError('Unknown calibration role')
    masters = {}
    if not calibration:
        print('No calibration frames supplied; preparing lights without calibration masters', flush=True)
    for role, entries in calibration.items():
        inputs = []
        activity = f'Loading {role.replace("_", "-")} calibration frames'
        print(f'{activity}: 0/{len(entries)} frames', flush=True)
        def read_calibration(pair):
            index, item = pair
            source = load_item(item, base)
            if not isinstance(source, SensorFrame):
                raise ValueError(f'Calibration input needs explicit role={role} detector metadata')
            cached = cache_input(source, work/f'input_{role}_{index:03d}')
            release_pages(cached)
            return cached

        if not entries:
            raise ValueError(f'Empty {role} calibration list')
        first = read_calibration((0, entries[0]))
        inputs.append(first)
        print(f'{activity}: 1/{len(entries)} frames — {first.path.name}', flush=True)
        # Native decoder buffers, float64 conversion and disk-backed source
        # storage must all fit, with a limited number of external disk writers.
        workers = workers_for('calibration inputs', len(entries)-1, first.data.size*32 + (128 << 20), cap=4)
        for index, cached in enumerate(ordered_map(read_calibration, enumerate(entries[1:], 1), workers), 2):
            inputs.append(cached)
            print(f'{activity}: {index}/{len(entries)} frames — {cached.path.name}', flush=True)
        groups = {}
        for frame in inputs:
            key = dark_group_key(frame) if role in ('dark', 'dark_flat') else None
            groups.setdefault(key, []).append(frame)
        if not groups:
            raise ValueError(f'Empty {role} calibration list')
        masters[role] = []
        for index, group in enumerate(groups.values()):
            folder = work/f'master_{role}_{index:03d}'
            folder.mkdir()
            masters[role].append(tiled_master(group, role, folder, rows,
                                             group_index=index+1, group_count=len(groups)))
            release_pages(masters[role][-1])
        print(f'Built {len(masters[role])} {role} master(s)', flush=True)
    bias = masters.get('bias', [None])[0]
    flat = masters.get('flat', [None])[0]
    if masters.get('dark_flat') and flat is None:
        raise ValueError('dark_flat supplied without flat')
    if flat:
        flat_darks = masters.get('dark_flat', [])
        if not flat_darks and recipe.get('processing', {}).get('shared_dark_folder'):
            flat_darks = masters.get('dark', [])
        flat = tiled_flat(flat, bias, select_dark(flat, flat_darks), work, rows)
        masters['flat'] = [flat]
        release_pages(flat)
    frames = []
    original_inputs = []
    def read_light(index, item):
        source = load_item(item, base)
        if calibration and not isinstance(source, SensorFrame):
            source = SensorFrame(source.data, dict(source.metadata, role='light'), source.path)
        original_inputs.append(dict(path=str(source.path), metadata=source.metadata))
        # The bounded worker queue owns decoded lights until preparation finishes.
        # Unlike calibration exposures, these native samples are consumed once.
        dtype = np.dtype(source.metadata.get('source_dtype', source.data.dtype))
        cached = CachedFrame(source.data.astype(dtype, copy=False), source.metadata,
                             source.path, detector=isinstance(source, SensorFrame))
        return index, cached

    def prepare_light_frame(pair):
        index, cached = pair
        if cached.detector:
            dark = select_dark(cached, masters.get('dark', []))
        else:
            dark = None
        options = recipe.get('processing', {})
        registration = (options.get('registration_bin', 4), options.get('registration_roi_xywh'))
        prepared = cache_prepared(cached, bias, dark, flat, work/f'prepared_{index:03d}', rows, registration=registration)
        release_pages(prepared)
        return prepared

    # Keep decoder cache access on its owning thread. The calibration maps are
    # read-only and must stay open until every band worker has finished.
    print(f'Preparing light frames: 0/{len(recipe["frames"])} frames', flush=True)
    lights = (read_light(i, item) for i, item in enumerate(recipe['frames']))
    first = next(lights)
    task_bytes, decoder_bytes = light_preparation_memory(first[1], rows)
    # Up to two reduced factor-2 planes and their validity maps, plus the
    # registration/verification planes at the configured coarser scale.
    task_bytes += int(np.prod(first[1].data.shape[:2]))*5
    workers = workers_for('light preparation', len(recipe['frames']), task_bytes, shared=decoder_bytes)
    from itertools import chain
    inputs = chain([first], lights)
    del first
    for index, prepared in enumerate(ordered_map(prepare_light_frame, inputs, workers)):
        frames.append(prepared)
        print(f'Prepared full field {index+1}/{len(recipe["frames"])}: {prepared.path.name}', flush=True)
    for group in masters.values():
        for master in group:
            release_pages(master)
    return frames, original_inputs, masters


def run_disk_manifest(recipe, base, output, *, prepare_only=False):
    from .registration_graph import solve_translations, qualify_radiometry
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    options = recipe['processing']
    from .lunar import apply_margin, validate_margin
    validate_margin(options.get('lunar_margin_px'))
    rows = options.get('tile_rows', 128)
    factor = options.get('registration_bin', 4)
    if not isinstance(rows, int) or rows < 32 or not isinstance(factor, int) or factor < 1:
        raise ValueError('tile_rows must be >=32 and registration_bin a positive integer')
    policy = options.get('canvas')
    if policy not in ('reference', 'union', 'intersection'):
        raise ValueError('Disk processing requires an explicit canvas=reference, union or intersection')
    rejection = options.get('rejection_policy', 'error')
    if rejection not in ('error', 'exclude'):
        raise ValueError('rejection_policy must be error or exclude')
    if not recipe.get('frames'):
        raise ValueError('No light frames')
    if 'reference' in recipe and (not isinstance(recipe['reference'], int)
            or isinstance(recipe['reference'], bool) or not 0 <= recipe['reference'] < len(recipe['frames'])):
        raise ValueError('reference must be a valid zero-based frame index')
    output.mkdir(parents=True)
    work = Path(options.get('work_directory', output/'work')).resolve()
    work.mkdir(parents=True)
    preparation_directory = work.resolve()
    if options.get('cache_from'):
        print('Verifying and reusing saved calibration masters and prepared light frames', flush=True)
        previous_report = json.loads((Path(options['cache_from'])/'report.json').read_text())
        if options.get('lunar_margin_px') is None and 'lunar_margin_px' in previous_report.get('output', {}):
            options['lunar_margin_px'] = previous_report['output']['lunar_margin_px']
            validate_margin(options['lunar_margin_px'])
        preparation_directory = Path(previous_report.get('preparation_directory', Path(options['cache_from'])/'work')).resolve()
        frames, original_inputs, masters = load_cached_run(Path(options['cache_from']), recipe)
    else:
        frames, original_inputs, masters = prepare_disk_inputs(recipe, base, work, rows)
    checkpoint = output/'preparation'
    checkpoint.mkdir()
    checkpoint_report = dict(recipe=recipe, inputs=original_inputs,
        preparation_directory=str(preparation_directory),
        calibration={role: [dict(metadata=m.metadata, sources=m.provenance) for m in group]
                     for role, group in masters.items()})
    if options.get('cache_from'):
        for key in ('prepared_overlays', 'lunar_margin_masks'):
            if key in previous_report:
                checkpoint_report[key] = previous_report[key]
    checkpoint_file = checkpoint/'report.new'
    checkpoint_file.write_text(json.dumps(checkpoint_report, indent=2, allow_nan=False))
    checkpoint_file.replace(checkpoint/'report.json')
    (output/'recipe.json').write_text(json.dumps(recipe, indent=2))
    frames, lunar_masks = apply_margin(frames, options.get('lunar_margin_px'), work)
    if not frames:
        raise ValueError('No light frames')
    reference = recipe.get('reference', max(range(len(frames)), key=lambda i: frames[i].scale))
    ref = frames[reference]
    for frame in frames:
        if frame.data.shape != ref.data.shape or frame.metadata['state'] != ref.metadata['state']:
            raise ValueError('Disk processing currently requires matching source shapes/channel states')
        for key in ('response_group', 'iso', 'gain', 'aperture'):
            if frame.metadata.get(key) != ref.metadata.get(key):
                raise ValueError(f'Incompatible acquisition response: {key}')
    requested = options.get('include_indices', list(range(len(frames))))
    if (not requested or any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(frames) for i in requested)
            or len(set(requested)) != len(requested) or reference not in requested):
        raise ValueError('include_indices must be unique valid input indices and contain the reference')
    auxiliaries = [None]*len(frames)
    from .performance import workers_for, ordered_map

    def register_input(index):
        result = registration_auxiliary(frames[index], factor, options.get('registration_roi_xywh'))
        release_pages(frames[index])
        return result

    workers = workers_for('registration inputs', len(requested), 512 << 20)
    print(f'Prepared registration input 0/{len(requested)}', flush=True)
    for completed, (index, auxiliary) in enumerate(zip(requested, ordered_map(register_input, requested, workers)), 1):
        auxiliaries[index] = auxiliary
        print(f'Prepared registration input {completed}/{len(requested)}', flush=True)
    ranking = []
    if prepare_only and options.get('reference_mode') and not options.get('rigid_review'):
        from .reference_choice import rank_frames, choose
        try:
            ranking = rank_frames(auxiliaries, original_inputs, recipe, factor)
        except Exception as error:
            if options['reference_mode'] == 'pick':
                raise ValueError(f'Cannot rank references: {error}') from error
            print(f'WARNING: Reference ranking unavailable: {error}', flush=True)
        if options['reference_mode'] == 'pick':
            saved = previous_report.get('picked_reference') if options.get('cache_from') else None
            if options.pop('choose_again', False):
                saved = None
            if saved is not None or ranking:
                reference = saved if saved is not None else choose(ranking)
                if reference not in requested:
                    raise ValueError('Saved reference is missing')
                ref = frames[reference]
                recipe['reference'] = checkpoint_report['picked_reference'] = reference
                checkpoint_file.write_text(json.dumps(checkpoint_report, allow_nan=False))
                checkpoint_file.replace(checkpoint/'report.json')
                (output/'recipe.json').write_text(json.dumps(recipe, indent=2))
        print('CORONAHDR_PHASE Register', flush=True)
    rigid_mode=bool(options.get('rigid_review'))
    if rigid_mode:
        from .rigid import reviewed_rigid
        solved,metrics,rejected,attempts,rigid_audit=reviewed_rigid(options['rigid_review'],original_inputs,reference,requested)
        if rigid_audit['factor']!=factor or rigid_audit['roi_xywh']!=options.get('registration_roi_xywh'):
            raise ValueError('Rigid review auxiliary coordinate system mismatch')
    elif options.get('registration_review'):
        from .recovery import reviewed_translations
        solved, metrics, rejected, attempts = reviewed_translations(options['registration_review'], original_inputs, reference, requested)
    else:
        local_reference = requested.index(reference)
        from .alignment_preview import make_publisher
        preview = make_publisher(auxiliaries, requested, factor)
        pair_workers = workers_for('translation pairs', 2 if options.get('bridges', True) else 1,
                                   auxiliaries[reference].data.size*512 + (64 << 20))
        local_solved, local_metrics, local_rejected, attempts = solve_translations([auxiliaries[i] for i in requested], local_reference, factor,
            recipe.get('max_shift', 24), options.get('bridges', True), options.get('cycle_tolerance_px', .5), options.get('geometry_photometry', True),
            preview=preview, workers=pair_workers)
        from .decisions import ask
        if any('exceeds max_shift' in item['reason'] for item in local_rejected):
            wider = max(recipe.get('max_shift', 24), max(auxiliaries[reference].data.shape[:2])*factor)
            choice = ask('Some frames exceed the shift limit. Search across the registration field? '
                'Alignment quality checks remain enforced; the shared field may be smaller.',
                ['Search larger shifts', 'Keep current registrations'], 'Keep current registrations')
            if choice == 'Search larger shifts':
                local_solved, local_metrics, local_rejected, attempts = solve_translations(
                    [auxiliaries[i] for i in requested], local_reference, factor, wider,
                    options.get('bridges', True), options.get('cycle_tolerance_px', .5), options.get('geometry_photometry', True),
                    preview=preview, workers=pair_workers)
                recipe['max_shift'] = wider
                (output/'recipe.json').write_text(json.dumps(recipe, indent=2))
        solved = {requested[i]:shift for i,shift in local_solved.items()}
        metrics = {}
        for index, value in local_metrics.items():
            value = dict(value, path=[requested[i] for i in value['path']])
            if 'parent' in value:
                value['parent'] = requested[value['parent']]
            metrics[requested[index]] = value
        rejected = [dict(item, index=requested[item['index']]) for item in local_rejected]
        for edge in attempts:
            edge['parent'], edge['child'] = requested[edge['parent']], requested[edge['child']]
    geometrically_solved = dict(solved)
    manual_overrides = {}
    if rigid_mode:
        from .rigid import rigid_radiometry,lower_matrix
        reference_checks={};photometric_rejections=[];qualified={reference:solved[reference]}
        manual_overrides = {key: value for key, value in rigid_audit.get('manual_frame_overrides', {}).items()
                            if int(key) in solved and int(key) != reference}
        for i,a in solved.items():
            if i==reference:continue
            check=rigid_radiometry(auxiliaries[reference],auxiliaries[i],lower_matrix(a,factor,options['registration_roi_xywh']))
            reference_checks[i]=check
            passed = (check.get('samples',0)>=64 and check.get('raw_relative_error',1)<=.15
                      and max(check.get('raw_regional_relative_errors',[1]),default=1)<=.2)
            if str(i) in manual_overrides:
                check.update(user_override=True, radiometric_gate_passed=passed)
                qualified[i]=a
                print(f'WARNING: Frame {i} included by explicit experimental override; radiometric gate passed={passed}', flush=True)
            elif passed:
                qualified[i]=a
            else:photometric_rejections.append(dict(index=i,reason='Rigid reference-level radiometric disagreement',diagnostic=check))
        solved=qualified
    else:
        radiometry_workers = workers_for('reference radiometry', max(1, len(solved)-1),
                                         auxiliaries[reference].data.size*80 + (64 << 20))
        solved, photometric_rejections, reference_checks = qualify_radiometry(
            auxiliaries, solved, metrics, reference, factor, attempts, workers=radiometry_workers)
    rejected.extend(photometric_rejections)
    for item in rejected:
        if prepare_only and item['reason'] == 'Reference-level radiometric disagreement':
            print(f'Frame {item["index"]} failed strict radiometry; geometry retained for aesthetic review', flush=True)
        else:
            print(f'WARNING: Frame {item["index"]} rejected: {item["reason"]}', flush=True)
    registration = dict(reference=reference, transformations={str(i): value for i, value in metrics.items() if i in solved},
        rejected_frames=rejected, edges=attempts, auxiliary_bin=factor,
        roi_xywh=options.get('registration_roi_xywh'), master_normalization_applied=False,
        geometry_photometry=options.get('geometry_photometry', True), reference_radiometry=reference_checks,
        geometrically_registered_indices=sorted(geometrically_solved), accepted_indices=sorted(solved))
    if manual_overrides:
        registration['manual_frame_overrides'] = manual_overrides
    if prepare_only:
        registration['photometric_candidates'] = {str(item['index']): metrics[item['index']] for item in photometric_rejections}
    (output/'registration.json').write_text(json.dumps(registration, indent=2, allow_nan=False))
    if rejected and rejection == 'error':
        raise ValueError(f'{len(rejected)} frames lack reliable registration; inspect {output}/registration.json')
    accepted = sorted(solved)
    if len(geometrically_solved if prepare_only else accepted) < 2 and len(requested) > 1:
        raise ValueError('Fewer than two reliably registered frames; no HDR master exported')
    from .decisions import ask
    if not prepare_only and rejected and rejection == 'exclude':
        ask(f'{len(rejected)} frames failed registration or radiometric checks. '
            f'Continue with {len(accepted)} accepted frames? Details are in registration.json. '
            'Cancel to stop and retain preparation files.', ['Continue with accepted frames'], 'Continue with accepted frames')
    selected = [frames[i] for i in accepted]
    shifts = [solved[i] for i in accepted]
    canvas_shifts = shifts
    if rigid_mode and all(np.allclose(s[:2, :2], np.eye(2), atol=1e-10) for s in shifts):
        canvas_shifts = [s[:2, 2] for s in shifts]
    if (not prepare_only and policy != 'intersection' and all(np.asarray(s).shape == (2,) for s in canvas_shifts)
            and any(np.any(s) for s in canvas_shifts)):
        try:
            _, crop_shape = output_canvas(selected, canvas_shifts, 'intersection')
        except ValueError:
            pass
        else:
            stage = options.get('decision_stage', 'Weighted HDR')
            choice = ask(f'{stage}: shared detector footprint is {crop_shape[1]} × {crop_shape[0]} pixels. '
                'Crop to this smaller field or keep the current canvas? Lunar and saturation gaps can remain.',
                ['Crop to shared field', 'Keep current canvas'], 'Keep current canvas')
            if choice == 'Crop to shared field':
                policy = options['canvas'] = 'intersection'
                (output/'recipe.json').write_text(json.dumps(recipe, indent=2))
    origin, shape = output_canvas(selected, canvas_shifts if policy == 'intersection' else shifts, policy)
    print(f'Accepted {len(accepted)}/{len(frames)} frames; {policy} canvas {shape}, origin {origin}', flush=True)
    from .performance import stage
    if prepare_only:
        print('Registration complete; integration deferred until frame selection', flush=True)
    else:
        rows = integration_rows(shape[1], rows)
        with stage('weighted integration and mask export'):
            master = accumulate_tiled(selected, shifts, origin, shape, output, work, rows)
    metadata = dict(reference=reference, state=ref.metadata['state'], scale='relative camera response per second; no normalization',
        missing='NaN; support=0', channel_order='RGB' if ref.data.ndim == 3 else 'mono',
        canvas=policy, origin_reference_yx=list(origin), shape_yx=list(shape))
    if manual_overrides:
        metadata['qualification'] = 'Experimental weighted HDR; user included frames that failed preparation checks'
    if not prepare_only:
        with stage('weighted master export'):
            for extension in ('fits', 'tiff'):
                write_image(output/f'master.{extension}', master, metadata)
    cal_folder = output/'calibration'
    cal_folder.mkdir()
    for role, group in masters.items():
        for index, calibration_master in enumerate(group):
            write_image(cal_folder/f'{role}_{index:03d}.fits', calibration_master.data,
                        dict(calibration_master.metadata, unit='1' if role == 'flat' else 'detector response'))
    report = dict(preparation_directory=str(preparation_directory), recipe=recipe, inputs=original_inputs, reference=reference, requested_indices=requested, not_requested_indices=sorted(set(range(len(frames)))-set(requested)), accepted_indices=accepted,
        rejected_frames=rejected, transformations=[dict(metrics[i], index=i) for i in accepted],
        registration=registration, output=metadata, python=platform.python_version(),
        versions={name: importlib.metadata.version(name) for name in
                  ('coronahdr', 'numpy', 'scipy', 'scikit-image', 'astropy', 'tifffile', 'rawpy')},
        calibration={role: [dict(metadata=m.metadata, sources=m.provenance) for m in group] for role, group in masters.items()},
        corrections=[dict(index=i, steps=f.metadata.get('calibration_steps', ['input already prepared']),
                          demosaic=f.metadata.get('demosaic')) for i, f in enumerate(frames)],
        memory=dict(tile_rows=rows, cache_dtype='float64 prepared data and weights; original dtype detector cache',
            process_peak_rss_native_units=peak_memory(),
            rss_units='bytes on Windows and macOS; KiB on Linux', work_directory=str(work), full_rgb_ndarray_allocations=0),
        conventions=('source-to-reference homogeneous [y,x,1] matrices; ' if rigid_mode else 'source-to-reference [dy,dx]; ')+
            'output coordinate = reference coordinate - canvas origin; integer pixel centers; one geometric interpolation; no wrap',
        warnings=['Relative radiance only; no fitted diagnostic slope or offset was applied',
                  'RAW validation remains camera/dataset specific',
                  'Registration measurements use auxiliary debayerized images; auxiliary binning limits measured precision',
                  'Frames without reliable paths are explicitly excluded only under rejection_policy=exclude',
                  'Single-path transformations lack an independent cycle check; see per-frame consistency status',
                  'No thermal dark correction unless explicitly supplied; bias is pedestal correction only'])
    if manual_overrides:
        report['manual_frame_overrides'] = manual_overrides
        report['warnings'].append('Experimental weighted HDR includes user-overridden frames that failed preparation checks; strict scientific qualification does not apply.')
    if options.get('lunar_margin_px') is not None:
        report['output']['lunar_margin_px'] = options['lunar_margin_px']
        report['lunar_margin_masks'] = lunar_masks
    if options.get('cache_from') and 'prepared_overlays' in previous_report:
        report['prepared_overlays'] = previous_report['prepared_overlays']
    report['source_shape_yx'] = list(frames[0].data.shape[:2])
    if ranking:
        report['reference_ranking'] = ranking
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    if not prepare_only:
        master.flush()
        master._mmap.close()
    cleanup_scratch(work)
    return report


@operation('Verify and open prepared cache')
def load_cached_run(previous, recipe):
    """Reuse only a completed matching preparation; recheck every original hash."""
    import hashlib
    report = json.loads((previous/'report.json').read_text())
    for key in ('frames', 'calibration'):
        if recipe.get(key) != report['recipe'].get(key):
            raise ValueError(f'Cached preparation {key} recipe mismatch')
    sources = {item['path']: item['metadata'] for item in report['inputs']}
    for group in report['calibration'].values():
        for master in group:
            sources.update({item['path']: item['metadata'] for item in master['sources']})
    for name, metadata in sources.items():
        with Path(name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != metadata['source_sha256']:
                raise ValueError(f'Original hash changed; cached preparation is invalid: {name}')
        if 'source_sidecar_sha256' in metadata:
            path = Path(name)
            sidecar = path.with_suffix(path.suffix + '.json')
            digest = hashlib.sha256(sidecar.read_bytes()).hexdigest() if sidecar.exists() else None
            if digest != metadata['source_sidecar_sha256']:
                raise ValueError(f'Original metadata sidecar changed; cached preparation is invalid: {name}')
    preparation = Path(report.get('preparation_directory', previous/'work'))
    frames = []
    for index, item in enumerate(report['inputs']):
        original_directory = preparation/f'prepared_{index:03d}'
        directory = Path(report.get('prepared_overlays', {}).get(str(index), original_directory))
        metadata = json.loads((directory/'metadata.json').read_text())
        keys = ('coverage', 'lunar', 'saturation', 'low_signal', 'defective', 'soft_weight')
        shared = json.loads((directory/'shared-maps.json').read_text()) if (directory/'shared-maps.json').is_file() else []
        if not isinstance(shared, list) or not set(shared).issubset(keys):
            raise ValueError('Invalid shared prepared maps')
        if (directory/'data-patches-v1.npz').is_file():
            if directory == original_directory:
                raise ValueError('Pixel patches require an original preparation')
            with np.load(directory/'data-patches-v1.npz', allow_pickle=False) as patch:
                data = PatchedData(np.load(original_directory/'data.npy', mmap_mode='r'), patch['indices'], patch['values'])
        else:
            data = np.load(directory/'data.npy', mmap_mode='r')
        aux = {key: np.load((original_directory if key in shared else directory)/f'{key}.npy', mmap_mode='r') for key in keys}
        if str(index) in report.get('lunar_margin_masks', {}):
            aux['lunar'] = np.load(report['lunar_margin_masks'][str(index)], mmap_mode='r')
        aux.update({key: np.load(directory/f'{key}.npy', mmap_mode='r') for key in
                    ('detected_defects', 'repaired', 'repair_footprint') if (directory/f'{key}.npy').exists()})
        if any(array.shape != data.shape[:2] for array in aux.values()) or data.dtype != np.float64:
            raise ValueError('Cached prepared shape/dtype mismatch')
        frames.append(CachedFrame(data, metadata, Path(item['path']), aux, prepared_directory=directory))
    masters = {}
    for role, group in report['calibration'].items():
        masters[role] = []
        for index, item in enumerate(group):
            path = preparation/('normalized_flat.npy' if role == 'flat' else f'master_{role}_{index:03d}/{role}.npy')
            masters[role].append(Master(np.load(path, mmap_mode='r'), item['metadata'], item['sources']))
    print(f'Reused matching preparation; verified {len(sources)} original hashes', flush=True)
    return frames, report['inputs'], masters


def cleanup_scratch(work):
    """Remove duplicate generated accumulation arrays; preserve reusable preparation."""
    import re
    for directory in work.iterdir():
        if directory.is_symlink() or not directory.is_dir():
            continue
        if re.fullmatch(r'aligned_[0-9]+', directory.name):
            names = ('coverage', 'lunar', 'saturation', 'low_signal', 'defective', 'weight')
        elif re.fullmatch(r'input_(?:light|bias|flat|dark|dark_flat)_[0-9]+', directory.name):
            names = ('source',)
        else:
            continue
        for name in names:
            (directory/f'{name}.npy').unlink(missing_ok=True)
        try:
            directory.rmdir()
        except OSError:
            pass
    for name in ('coverage', 'lunar', 'saturation', 'low_signal', 'defective', 'contributions', 'support', 'unresolved_saturation', 'weight'):
        (work/f'aggregate_{name}.npy').unlink(missing_ok=True)
    (work/'master.npy').unlink(missing_ok=True)
