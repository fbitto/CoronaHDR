"""Portable EIP metadata. All coordinates refer to native output pixel centres."""
import base64
from datetime import datetime
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
from astropy.io import fits

MAX_SETTINGS = 64 << 20


def pack(mask):
    return base64.b64encode(zlib.compress(np.packbits(mask).tobytes())).decode('ascii')


def unpack(bits, shape):
    h, w = shape
    if type(h) is not int or type(w) is not int or min(h, w) <= 0 or h*w > 250_000_000:
        raise ValueError('Invalid mask dimensions')
    expected = (h*w+7)//8
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(bits, validate=True), expected+1)
    if len(raw) != expected or not decoder.eof or decoder.unused_data:
        raise ValueError('Saved coverage data does not match the image canvas')
    return np.unpackbits(np.frombuffer(raw, 'u1'), count=h*w).reshape(h, w).view(bool)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def gap_fit(image, moon, *, with_contour=False):
    """Fit the missing stack region, never the dark finite pixels of a prominence."""
    missing = ~np.isfinite(image if image.ndim == 2 else image[..., 0])
    if image.ndim == 3:
        for channel in (1, 2):
            missing |= ~np.isfinite(image[..., channel])
    if not missing.any():
        return {}
    fit, contour = fit_gap(missing.view(np.uint8))
    if fit:
        x, y, radius = fit['circle']
        if np.hypot(x-moon[0], y-moon[1]) > .5*moon[2] or not .5*moon[2] < radius < 1.5*moon[2]:
            return {}
    if fit and with_contour:
        fit["contour"] = contour
    return fit


# Adapted from Eclipse Image Processor core/eclipse_geometry.py, MIT,
# copyright 2026 Francisco Bitto. See docs/third-party/eclipse-image-processor-MIT.txt.
def _residual(q, points):
    dx, dy = (points - q[:2]).T
    radius = q[2]
    if len(q) == 5:
        theta = np.arctan2(dy, dx) - q[4]
        radius = 1 / np.hypot(np.cos(theta)/radius, np.sin(theta)/q[3])
    return np.hypot(dx, dy) - radius


def fit_gap(missing):
    """Return a closed disk-like missing component and robust fits, or no fit."""
    import cv2
    from scipy.optimize import least_squares
    h, w = missing.shape
    if not missing.any():
        return {}, None
    contours, _ = cv2.findContours(missing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    minimum = np.pi * max(4., min(h, w)*.02)**2
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)
        if area < minimum:
            break
        x, y, width, height = cv2.boundingRect(contour)
        if not x or not y or x+width >= w or y+height >= h or len(contour) < 12:
            continue
        if min(width, height) < .7*max(width, height):
            continue
        (cx, cy), (minor, major), angle = cv2.fitEllipse(contour)
        if not (0 < .7*major <= minor and 0 <= cx < w-.5 and 0 <= cy < h-.5):
            continue
        if not missing[round(cy), round(cx)]:
            continue
        points = contour[:, 0].astype(float)
        # Each sector must be represented. Avoid accepting a narrow arc
        # closed along a missing sensor edge as a complete lunar boundary.
        theta = np.arctan2(points[:, 1]-cy, points[:, 0]-cx)
        if not np.histogram(theta, bins=24, range=(-np.pi, np.pi))[0].all():
            continue
        initial = [cx, cy, major/2, minor/2, np.deg2rad(angle+90)]
        def fit(start):
            return least_squares(_residual, start, args=(points,), loss='soft_l1', max_nfev=40).x
        circle = fit([cx, cy, np.sqrt(area/np.pi)])
        ellipse = fit(initial)
        if ellipse[3] > ellipse[2]:
            ellipse[2], ellipse[3] = ellipse[3], ellipse[2]
            ellipse[4] += np.pi/2
        rms = float(np.sqrt(np.mean(_residual(ellipse, points)**2)))
        if not np.isfinite(ellipse).all() or ellipse[3] <= 0 or rms > max(1., .035*ellipse[3]):
            continue
        ellipse[4] = np.rad2deg(ellipse[4]) % 180
        return dict(circle=circle.tolist(), ellipse=ellipse.tolist(), ellipse_rms=rms,
                    circle_rms=float(np.sqrt(np.mean(_residual(circle, points)**2)))), contour[:, 0]
    return {}, None


def relative_times(report, frames):
    """Keep EXIF clock differences without exporting dates or assuming file order."""
    times = []
    for frame in frames:
        meta = report['inputs'][frame['index']]['metadata']
        exif = meta.get('source_exif')
        if not isinstance(exif, dict):
            continue
        stamp = exif.get('DateTimeOriginal')
        zone = exif.get('OffsetTimeOriginal') or ''
        try:
            time = datetime.strptime(stamp + zone, '%Y:%m:%d %H:%M:%S' + ('%z' if zone else ''))
        except (ValueError, TypeError):
            continue
        times.append((frame, time))
    if len(times) < 2 or len({time.tzinfo is None for _, time in times}) != 1:
        return
    first = min(time for _, time in times)
    for frame, time in times:
        frame['exif_elapsed_s'] = int((time-first).total_seconds())


def limb_history(root, shape):
    """Store sparse samples in row-major order over the swept, supported limb."""
    report = json.loads((root/'report.json').read_text())
    indices = report['accepted_indices']
    frames = []
    for index in indices:
        meta = report['inputs'][index]['metadata']
        frame = dict(index=index, exposure_s=meta.get('exposure_s'))
        for key in ('relative_scale', 'lunar_mask_fit_median_residual_px', 'capture_time_s'):
            if key in meta:
                frame[key] = meta[key]
        frames.append(frame)
    relative_times(report, frames)
    history = dict(version=1, frames=frames, reference=report['reference'],
                   output={key: report['output'][key] for key in
                           ('origin_reference_yx', 'scale', 'channel_order', 'method', 'qualification',
                            'lunar_margin_px', 'weight_mode') if key in report['output']},
                   producer_version=report.get('versions', {}).get('coronahdr'),
                   rejected_count=len(report.get('rejected_frames', [])),
                   calibration_roles=sorted(k for k, v in report.get('calibration', {}).items() if v),
                   solar_source='shared lunar estimate')
    if not all((root/name).is_file() for name in ('lunar.fits', 'contributions.fits')):
        return history
    with fits.open(root/'lunar.fits') as lunar, fits.open(root/'contributions.fits') as counts:
        if lunar[0].shape != shape or counts[0].shape != shape:
            raise ValueError('Limb masks do not match the master')
        swept = (lunar[0].data > 0) & (counts[0].data > 0)
        contributors = counts[0].data[swept]
    history.update(swept_bits=pack(swept), swept_pixels=int(contributors.size),
                   single_pixels=int((contributors == 1).sum()))
    saturation = root/'unresolved_saturation.fits'
    if saturation.is_file():
        with fits.open(saturation) as hdus:
            if hdus[0].shape != shape:
                raise ValueError('Saturation mask does not match the master')
            history['unresolved_saturation_bits'] = pack(hdus[0].data > 0)
    # Positive weights identify actual contributors, including single-frame features.
    # Frame order is the integration order, not an inferred chronological order.
    total = np.zeros(contributors.shape, np.int32)
    positions = np.nonzero(swept)
    for position, frame in enumerate(frames):
        if not contributors.size:
            break
        path = root/f'frame_{position:03d}'/'weight.fits'
        if not path.is_file():
            break
        with fits.open(path) as hdus:
            if hdus[0].shape != shape:
                raise ValueError('Frame weights do not match the master')
            used = hdus[0].data[positions] > 0
        frame['used_bits'] = pack(used)
        total += used
    if contributors.size and (not all('used_bits' in f for f in frames) or not np.array_equal(total, contributors)):
        for frame in frames:
            frame.pop('used_bits', None)
        history['warning'] = 'Per-frame contribution masks unavailable or inconsistent'
    return history


def make_context(path):
    from .corona_filters import job_filter_context
    from .display_export import source_image
    context = job_filter_context(path)
    with fits.open(context['coverage']) as hdus:
        coverage = hdus[0].data >= .5*context['count']
    with source_image(path) as image:
        if image.shape[:2] != coverage.shape or not coverage.any():
            raise ValueError('Missing or mismatched geometric coverage')
        fit = gap_fit(image, context['moon'])
    history = limb_history(path.parent, coverage.shape)
    history.update(fit=fit, track=context.get('track', []))
    return dict(coverage_shape=list(coverage.shape), coverage_bits=pack(coverage),
                moon=context['moon'], sun=context['sun'], margin=context['margin'], limb=history)


def crop_context(saved, crop, image, parent_digest):
    x, y, width, height = crop
    region = np.s_[y:y+height, x:x+width]
    shape = saved['coverage_shape']
    coverage = unpack(saved['coverage_bits'], shape)[region]
    if coverage.shape != (height, width) or not coverage.any():
        raise ValueError('Crop has no matching geometric coverage')
    new = dict(saved, coverage_shape=[height, width], coverage_bits=pack(coverage))
    for key in ('moon', 'sun'):
        cx, cy, r = saved[key]
        new[key] = [cx-x, cy-y, r]
    if 'limb' in saved:
        old = saved['limb']
        limb = new['limb'] = dict(old, parent_sha256=parent_digest, crop_xywh=list(crop),
                                  fit=gap_fit(image, new['moon']))
        limb['track'] = [[i, cx-x, cy-y, r] for i, cx, cy, r in old['track']]
        if 'review' in old:
            review = limb['review'] = dict(old['review'])
            for key in ('moon', 'ellipse'):
                if key in review:
                    cx, cy, *rest = review[key]
                    review[key] = [cx-x, cy-y, *rest]
        oy, ox = old['output']['origin_reference_yx']
        limb['output'] = dict(old['output'], origin_reference_yx=[oy+y, ox+x])
        if 'unresolved_saturation_bits' in old:
            limb['unresolved_saturation_bits'] = pack(unpack(old['unresolved_saturation_bits'], shape)[region])
        if 'swept_bits' in old:
            swept = unpack(old['swept_bits'], shape)
            keep = np.zeros_like(swept)
            keep[region] = True
            keep = keep[swept]
            limb.update(swept_bits=pack(swept[region]), swept_pixels=int(keep.sum()))
            limb.pop('single_pixels', None)
            limb['frames'] = [dict(f) for f in old['frames']]
            if keep.size and all('used_bits' in f for f in limb['frames']):
                counts = np.zeros(limb['swept_pixels'], np.int32)
                for frame in limb['frames']:
                    used = unpack(frame['used_bits'], (1, keep.size))[0, keep]
                    counts += used
                    frame['used_bits'] = pack(used)
                limb['single_pixels'] = int((counts == 1).sum())
    return new


def settings_text(data):
    payload = json.dumps(data, allow_nan=False, indent=2)+'\n'
    if len(payload.encode()) > MAX_SETTINGS:
        raise ValueError('EIP metadata exceeds 64 MiB. Export one master at a time.')
    return payload


def companion(path):
    if path.stem.endswith('_aesthetic_highlights'):
        return path.with_name(path.stem.removesuffix('_aesthetic_highlights')+'_settings.json')
    base, _, mode = path.stem.rpartition('_')
    if mode in ('scientific', 'aesthetic'):
        return path.with_name(base+'_settings.json')
    return None


def portable_context(path, sha):
    sidecar = companion(path)
    if sidecar is None:
        sidecar = path.with_name(path.stem+'_settings.json')
    if not sidecar.is_file():
        return None
    if sidecar.stat().st_size > MAX_SETTINGS:
        raise ValueError('Oversized EIP metadata')
    data = json.loads(sidecar.read_text(encoding='utf-8'))
    record = data.get('filter_data', {}).get(path.name)
    if record is None:
        return None
    if record['sha256'] != sha:
        raise ValueError('EIP companion does not match the master')
    return record['context'], data.get('settings', {}).get('lunar_margin')


def portable_text(records, margin):
    return settings_text(dict(format='coronahdr-eip', version=1,
                              settings=dict(lunar_margin=margin), filter_data=records))


def product_mode(path, metadata):
    if path.stem.endswith('_aesthetic_highlights'):
        return 'aesthetic'
    mode = path.stem.rpartition('_')[2]
    if mode in ('scientific', 'aesthetic'):
        return mode
    return 'aesthetic' if metadata.get('method') == 'aesthetic_weighted_empirical' else 'scientific'


def export_eip(source, dest, reviewed=None, identity=None):
    """Retry a handoff from a retained result, or copy a verified published pair."""
    import shutil
    if identity is not None:
        stat = source.stat()
        if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != tuple(identity):
            raise ValueError('Source changed since preview')
    sidecar = companion(dest)
    if sidecar is None or not dest.stem.endswith(('_aesthetic', '_scientific')) or source.suffix.lower() != dest.suffix.lower():
        raise ValueError('Use the original extension and an _aesthetic or _scientific suffix')
    sha = digest(source)
    pair = portable_context(source, sha)
    if pair:
        context, margin = pair
        mode = product_mode(source, context.get('limb', {}).get('output', {}))
    else:
        if source.name not in ('master.fits', 'master.tiff'):
            raise ValueError('Select master.fits or master.tiff in a retained result directory')
        context = make_context(source)
        output = context['limb']['output']
        margin = output.get('lunar_margin_px')
        mode = product_mode(source, output)
    if not dest.stem.endswith('_'+mode):
        raise ValueError(f'Use the _{mode} suffix for this product')
    if reviewed:
        if list(reviewed['sun']) != list(context['sun']):
            context['sun'] = list(reviewed['sun'])
            if 'limb' in context:
                context['limb']['solar_source'] = 'manual'
        if 'limb' in context:
            context['limb']['review'] = {key: reviewed[key] for key in
                                        ('moon', 'margin', 'boundary', 'ellipse') if key in reviewed}
    payload = portable_text({dest.name: dict(sha256=sha, context=context)}, margin)
    created = []
    try:
        with source.open('rb') as src, dest.open('xb') as dst:
            created.append(dest)
            shutil.copyfileobj(src, dst, 1024*1024)
        if digest(dest) != sha:
            raise ValueError('Master changed during export')
        with sidecar.open('x', encoding='utf-8', newline='\n') as stream:
            created.append(sidecar)
            stream.write(payload)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return dict(image=str(dest), companion=str(sidecar))
