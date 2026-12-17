"""AEL's display layers, computed from observed linear corona samples."""
import zlib

import numpy as np

from .profiling import operation
from ._ael_filters.filterbank import make_filter
from ._ael_filters.geometry import EclipseGeometry
from .work_paths import job_records


def filter_layers(image, coverage, moon, sun, margin, *, protected_achf=None, exclusion=None):
    """Calculate AEL layers without treating missing or lunar pixels as observations."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError('A mono or RGB linear image is required')
    coverage = np.asarray(coverage)
    if coverage.shape != image.shape[:2] or not np.isfinite(coverage).all():
        raise ValueError('A matching finite geometric coverage map is required')
    if len(moon) != 3 or len(sun) != 3 or not np.isfinite([*moon, *sun, margin]).all():
        raise ValueError('Valid lunar and solar geometry is required')
    if moon[2] <= 0 or sun[2] <= 0 or margin < 0:
        raise ValueError('Radii must be positive and the lunar margin cannot be negative')
    geometry = EclipseGeometry(shape=image.shape[:2], sun_xy=tuple(sun[:2]), sun_radius_px=sun[2],
                               moon_xy=tuple(moon[:2]), moon_radius_px=moon[2])
    lum = (image[..., 0] + 2*image[..., 1] + image[..., 2])/4
    valid = np.isfinite(image).all(axis=-1) & (lum > 0) & (coverage >= .5)
    valid &= ~(geometry.moon_mask(margin) if exclusion is None else exclusion)
    if not valid.any():
        raise ValueError('No observed corona remains outside the lunar exclusion')
    layers = []
    for name, opacity in (('nrgf', .39), ('wow_edge_aware', .20), ('achf_iso_04', .08)):
        if name == 'achf_iso_04' and protected_achf is not None:
            clean, support = protected_achf
            layer, mode, _ = make_filter(name, clean, valid & support, geometry, edges='unbiased')
        else:
            layer, mode, _ = make_filter(name, lum, valid, geometry)
        layers.append((layer, mode, opacity))
    return valid, layers


def blend_layers(display, valid, layers, strength, transition=None):
    """Composite the AEL layers over a display image, leaving excluded pixels intact."""
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('Filter strength must be between zero and one')
    original = np.asarray(display)
    result = np.array(display, dtype=np.float32, copy=True)
    if transition is not None:
        transition = np.asarray(transition, dtype=np.float32)
        if transition.shape != valid.shape or not np.isfinite(transition).all() or np.any((transition < 0) | (transition > 1)):
            raise ValueError('Filter transition must match the image and be between zero and one')
    for layer, mode, opacity in layers:
        active = valid & np.isfinite(layer)
        value = np.where(active, layer, 0)[..., None]
        if mode == 'multiply':
            blended = result * value
        elif mode == 'overlay':
            blended = np.where(result <= .5, 2*result*value, 1-2*(1-result)*(1-value))
        else:
            raise ValueError(f'Unsupported AEL layer blend: {mode}')
        weight = strength*opacity if transition is None else (strength*opacity*transition)[..., None]
        result = np.where(active[..., None], result + weight*(blended-result), result)
    unchanged = ~valid if transition is None else (~valid | (transition == 0))
    if strength == 0:
        unchanged = np.ones_like(valid, dtype=bool)
    return np.where(unchanged[..., None], np.clip(original, 0, 1), np.clip(result, 0, 1))


def lunar_blend_transition(context, shape, origin_yx=(0, 0)):
    """Fade in filtering outside the protected lunar zone in native image pixels."""
    height, width = shape
    y0, x0 = origin_yx
    mx, my, radius = context['moon']
    yy, xx = np.ogrid[y0:y0+height, x0:x0+width]
    if context.get('boundary') == 'contour':
        distance = context['distance'][y0:y0+height, x0:x0+width]
        edge = 0.
    elif context.get('boundary') == 'ellipse':
        cx, cy, a, b, angle = context['ellipse']
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        u = (xx-cx)*c + (yy-cy)*s
        v = (yy-cy)*c - (xx-cx)*s
        distance = (np.hypot(u/a, v/b)-1)*min(a, b)
        edge = 0.
    else:
        distance = np.hypot(yy-my, xx-mx)
        edge = radius + context['margin']
    fade_width = max(8., .15*radius)
    t = np.clip((distance-edge)/fade_width, 0., 1.)
    return (t*t*(3.-2.*t)).astype(np.float32)


def job_filter_context(path, temporary=None, _seen=None):
    """Find a hash-bound job and its geometric coverage and measured lunar limb."""
    import hashlib
    import json
    from pathlib import Path
    from .lunar import fitted_disk
    from .rigid import apply_points

    path = Path(path)
    _seen = set() if _seen is None else _seen
    resolved = path.resolve()
    if resolved in _seen:
        raise ValueError('Cropped master provenance contains a cycle')
    _seen.add(resolved)
    from .crop_export import source_metadata, validate_crop
    from .display_export import source_image
    # The settings file retains hash-bound filter data after job cleanup.
    from .exchange import companion, MAX_SETTINGS
    for settings in (companion(path), path.with_name(path.stem + '_settings.json')):
        if settings is None:
            continue
        try:
            if settings.stat().st_size > MAX_SETTINGS:
                continue
            record = json.loads(settings.read_text()).get('filter_data', {}).get(path.name)
            if record:
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                if digest == record['sha256']:
                    stat = path.stat()
                    saved = record['context']
                    return dict(coverage=None, count=1, limb=saved.get('limb'), coverage_bits=saved['coverage_bits'],
                                coverage_shape=saved['coverage_shape'], moon=saved['moon'], sun=saved['sun'],
                                margin=saved['margin'], source_identity=(stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    try:
        metadata, _ = source_metadata(path)
        provenance = metadata.get('crop_source')
    except (OSError, ValueError, KeyError, TypeError):
        provenance = None
    if provenance:
        source = Path(provenance['path'])
        with source.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != provenance['sha256']:
                raise ValueError('The source master of this crop has changed')
        with source_image(source) as full, source_image(path) as cropped:
            x, y, width, height = validate_crop(tuple(provenance['xywh']), full.shape[:2])
            if cropped.shape[:2] != (height, width):
                raise ValueError('Cropped master dimensions do not match its provenance')
            for start in range(0, height, 128):
                if not np.array_equal(cropped[start:start+128], full[y+start:y+min(height, start+128), x:x+width], equal_nan=True):
                    raise ValueError('Cropped master samples do not match its source')
        context = job_filter_context(source, temporary, _seen)
        prior_x, prior_y = context.get('coverage_origin_xy', (0, 0))
        context['coverage_origin_xy'] = (prior_x+x, prior_y+y)
        for key in ('moon', 'sun'):
            cx, cy, radius = context[key]
            context[key] = (cx-x, cy-y, radius)
        stat = path.stat()
        context['source_identity'] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        return context
    candidates = []
    if path.name in ('master.tiff', 'master.fits') and (path.parent/'report.json').is_file():
        candidates.append(path.parent)
    if temporary:
        for job_file in job_records(temporary):
            try:
                job = json.loads(job_file.read_text())
                expected = job.get('published_files', {}).get(path.name)
                if not expected or not Path(job['destination']).samefile(path.parent):
                    continue
                with path.open('rb') as stream:
                    actual = hashlib.file_digest(stream, 'sha256').hexdigest()
                if actual == expected:
                    root = Path(job['result'])
                    candidates.append(root / 'aesthetic' if (root/'aesthetic'/'report.json').is_file() else root)
            except (OSError, ValueError, KeyError):
                continue
    for root in candidates:
        try:
            report = json.loads((root/'report.json').read_text())
            coverage = root/'coverage.fits'
            if not coverage.is_file():
                continue
            origin_y, origin_x = report['output']['origin_reference_yx']
            ref = report['reference']
            ref_disk = fitted_disk(report['inputs'][ref]['metadata'])
            if ref_disk is None:
                from .display_export import source_image
                from ._ael_filters.geometry import find_disc
                with source_image(path) as source:
                    step = max(1, int(np.ceil(max(source.shape[:2])/1200)))
                    disc = find_disc(np.asarray(source[::step, ::step]))
                mx, my = (disc['xy'][0]*step+origin_x, disc['xy'][1]*step+origin_y)
                mr = disc['r']*step
            else:
                mx, my, mr = ref_disk
            margin = 0.
            matrices = {}
            for row in report['transformations']:
                if 'matrix_yx' in row:
                    matrices[row['index']] = np.asarray(row['matrix_yx'])
                elif 'shift_dy_dx' in row:
                    matrix = np.eye(3)
                    matrix[:2, 2] = row['shift_dy_dx']
                    matrices[row['index']] = matrix
            track = []
            for index in report['accepted_indices']:
                disk = fitted_disk(report['inputs'][index]['metadata'])
                if disk is None or index not in matrices or ref_disk is None:
                    margin = None
                    continue
                x, y, radius = disk
                transformed = apply_points(matrices[index], [[y, x]])[0]
                track.append([index, transformed[1]-origin_x, transformed[0]-origin_y, radius])
                if margin is not None:
                    margin = max(margin, np.hypot(transformed[0]-my, transformed[1]-mx) + radius-mr)
            moon = (mx-origin_x, my-origin_y, mr)
            stat = path.stat()
            return dict(source_identity=(stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns), coverage=str(coverage), count=len(report['accepted_indices']), moon=moon,
                        track=track, sun=moon, margin=float(max(0., margin)) if margin is not None else None)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
    raise ValueError('Matching job coverage and lunar measurements are unavailable. Keep the temporary job files to use corona filters.')


def preview_filter_context(path, temporary=None):
    """Use measured job geometry when available, otherwise estimate it for review."""
    try:
        context = job_filter_context(path, temporary)
    except (OSError, ValueError):
        from pathlib import Path
        from .display_export import source_image
        from ._ael_filters.geometry import find_disc
        path = Path(path)
        with source_image(path) as image:
            step = max(1, int(np.ceil(max(image.shape[:2])/1200)))
            disc = find_disc(np.asarray(image[::step, ::step]))
        moon = (disc['xy'][0]*step, disc['xy'][1]*step, disc['r']*step)
        stat = path.stat()
        context = dict(source_identity=(stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns),
                    coverage=None, count=1, moon=moon, sun=moon, margin=None, approximate=True)


    import cv2
    from .exchange import gap_fit
    from .display_export import source_image
    with source_image(path) as image:
        context['fit'] = gap_fit(image, context['moon'], with_contour=True)
        if context['fit']:
            outside = np.ones(image.shape[:2], np.uint8)
            cv2.fillPoly(outside, [context['fit'].pop('contour')], 0)
            context['distance'] = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
    return context


def outer_contrast(image, coverage, context, exclusion=None):
    """Broad angular contrast at constant radius, with paired support on both sides."""
    import cv2
    from scipy.ndimage import map_coordinates
    h, w = image.shape[:2]
    cx, cy, radius = context['sun']
    if not np.isfinite([cx, cy, radius]).all() or radius <= 0:
        raise ValueError('Outer corona requires a positive radius and finite center')
    # Area averaging before the blur prevents native pixel noise aliasing into
    # broad features. Use the same sampling grid for preview and export.
    scale = min(1., 1400/max(h, w))
    size = max(1, round(w*scale)), max(1, round(h*scale))
    sx, sy = size[0]/w, size[1]/h
    mx, my, mr = context['moon']
    field = np.zeros((h, w), np.float32)
    observed = np.empty((h, w), np.uint8)
    for start in range(0, h, 128):
        end = min(start+128, h)
        patch = np.asarray(image[start:end], dtype=np.float32)
        lum = patch if patch.ndim == 2 else (patch[..., 0]+2*patch[..., 1]+patch[..., 2])/4
        yy, xx = np.ogrid[start:end, :w]
        good = np.isfinite(lum) & (lum > 0) & (coverage[start:end] >= .5*context['count'])
        if exclusion is None:
            good &= (xx-mx)**2+(yy-my)**2 > (mr+context['margin'])**2
        else:
            good &= ~exclusion[start:end]
        observed[start:end] = good
        np.log(lum, out=field[start:end], where=good)

    def smooth(data):
        small = cv2.resize(data, size, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (0, 0), max(1., .18*radius*sx),
                                sigmaY=max(1., .18*radius*sy), borderType=cv2.BORDER_CONSTANT)

    support = smooth(observed.astype(np.float32))
    values = smooth(field)/np.maximum(support, 1e-6)
    del field
    yy, xx = np.ogrid[:size[1], :size[0]]
    x = ((xx+.5)/sx-.5-cx).astype(np.float32)
    y = ((yy+.5)/sy-.5-cy).astype(np.float32)
    residual = np.zeros_like(values)
    confidence = support.copy()
    for angle in np.deg2rad([-20., -10., 10., 20.]):
        c, s = np.float32(np.cos(angle)), np.float32(np.sin(angle))
        u = ((cx+.5+x*c-y*s)*sx-.5).astype(np.float32)
        v = ((cy+.5+x*s+y*c)*sy-.5).astype(np.float32)
        residual += (values-map_coordinates(values, [v, u], order=1))*.25
        confidence = np.minimum(confidence, map_coordinates(support, [v, u], order=1))
    # Truncated blur kernels on a steep radial falloff can create false arcs.
    t = np.clip((confidence-.999)/.001, 0, 1)
    contrast = np.tanh(residual/.012)*t*t*(3-2*t)
    layer = cv2.resize(contrast, (w, h), interpolation=cv2.INTER_LINEAR)
    for start in range(0, h, 128):
        end = min(start+128, h)
        yy, xx = np.ogrid[start:end, :w]
        fade = np.clip(np.hypot(xx-cx, yy-cy)/radius-2, 0, 1)
        part = layer[start:end]
        part[:] = .5 + .5*part*fade*fade*(3-2*fade)
        part[(observed[start:end] == 0) | (fade == 0)] = np.nan
    return layer


@operation('Preview filter layers')
def image_filter_layers(image, context, max_side=None, *, diagnostics=None, mask_only=False):
    """Calculate layers at native size, or a reduced size for responsive inspection."""
    import cv2
    from astropy.io import fits
    image = np.asarray(image)
    if context['count'] <= 0:
        raise ValueError('Coverage frame count must be positive')
    height, width = image.shape[:2]
    from contextlib import nullcontext
    source = fits.open(context['coverage'], memmap=True) if context.get('coverage') else nullcontext(None)
    with source as hdus:
        if 'coverage_bits' in context:
            from .exchange import unpack
            coverage = unpack(context['coverage_bits'], context['coverage_shape']).view('u1')
        else:
            coverage = np.asarray(hdus[0].data) if hdus is not None else np.ones((height, width), dtype='u1')
        if 'coverage_origin_xy' in context:
            ox, oy = context['coverage_origin_xy']
            coverage = coverage[oy:oy+height, ox:ox+width]
        if coverage.shape != (height, width):
            raise ValueError('Coverage map does not match the image canvas')
        swept = None
        limb = context.get('limb') or {}
        if context.get('coverage'):
            from pathlib import Path
            root = Path(context['coverage']).parent
            if (root/'lunar.fits').is_file() and (root/'contributions.fits').is_file():
                with fits.open(root/'lunar.fits') as lunar, fits.open(root/'contributions.fits') as counts:
                    swept = (lunar[0].data > 0) & (counts[0].data > 0)
        elif isinstance(limb, dict) and limb.get('version') == 1 and limb.get('swept_bits'):
            from .exchange import unpack
            try:
                swept = unpack(limb['swept_bits'], context['coverage_shape'])
                if int(swept.sum()) != limb.get('swept_pixels'):
                    raise ValueError('Inconsistent moving-limb mask')
            except (TypeError, ValueError, zlib.error):
                raise ValueError('Invalid moving-limb mask. Re-export from the retained job.') from None
        if swept is not None:
            ox, oy = context.get('coverage_origin_xy', (0, 0))
            swept = swept[oy:oy+height, ox:ox+width]
            if diagnostics is not None:
                diagnostics['mask'] = swept
                diagnostics['warnings'] = (f'{int(swept.sum())} pixels visible during only part of the stack. Original stretch preserved.',)
        if mask_only and not context.get('protect_achf'):
            return
        exclusion = np.empty((height, width), bool)
        for start in range(0, height, 128):
            band = exclusion[start:start+128]
            band[:] = lunar_blend_transition(context, band.shape, (start, 0)) == 0
        if swept is not None:
            exclusion |= swept
        protected = None
        if context.get('protect_achf'):
            from ._ael_filters.zones import inner_zones
            if hdus is None and 'coverage_bits' not in context:
                raise ValueError('Prominence protection requires saved geometric coverage')
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError('Prominence protection requires a linear RGB master')
            moon, sun = context['moon'], context['sun']
            native_geometry = EclipseGeometry((height, width), sun_xy=tuple(sun[:2]), sun_radius_px=sun[2],
                                              moon_xy=tuple(moon[:2]), moon_radius_px=moon[2])
            rgb = np.asarray(image, dtype=np.float32)
            luminance = (rgb[..., 0] + 2*rgb[..., 1] + rgb[..., 2])/4
            observed = (np.isfinite(rgb).all(axis=-1) & (luminance > 0) & (coverage >= .5*context['count'])
                        & ~exclusion)
            zones = inner_zones(rgb, observed, native_geometry, return_clean=not mask_only)
            native_support = zones.support(observed)
            if diagnostics is not None:
                diagnostics.update(mask=(observed & ~native_support) | diagnostics.get('mask', False),
                                   warnings=diagnostics.get('warnings', ()) + tuple(zones.info['warnings']))
            if mask_only:
                return
            clean = zones.clean
            clean_luminance = (clean[..., 0] + 2*clean[..., 1] + clean[..., 2])/4
            protected = (clean_luminance, native_support)
            del zones, clean, luminance
        factor = min(1., max_side/max(height, width)) if max_side else 1.
        if factor < 1:
            size = (max(1, round(width*factor)), max(1, round(height*factor)))
            # Nearest samples keep missing observations from being averaged into valid data.
            # OpenCV interprets FITS big-endian arrays as native bytes unless converted first.
            work = cv2.resize(np.asarray(image, dtype=np.float32), size, interpolation=cv2.INTER_NEAREST)
            native_coverage = coverage.astype(coverage.dtype.newbyteorder('='), copy=False)
            cov = cv2.resize(native_coverage, size, interpolation=cv2.INTER_NEAREST)
            if protected is not None:
                protected = (cv2.resize(clean_luminance, size, interpolation=cv2.INTER_NEAREST),
                             cv2.resize(native_support.astype('u1'), size, interpolation=cv2.INTER_NEAREST).astype(bool))
        else:
            work, cov = image, coverage
        geometry = []
        for disk in (context['moon'], context['sun']):
            geometry.append(((disk[0]+.5)*factor-.5, (disk[1]+.5)*factor-.5, disk[2]*factor))
        valid, layers = filter_layers(work, cov/context['count'], *geometry, context['margin']*factor,
                                      protected_achf=protected, exclusion=exclusion if factor == 1 else
                                      cv2.resize(exclusion.view('u1'), size, interpolation=cv2.INTER_NEAREST).view(bool))
        if factor < 1:
            valid = cv2.resize(valid.astype('u1'), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
            valid &= (coverage >= .5*context['count']) & ~exclusion
            layers = [(cv2.resize(np.nan_to_num(layer, nan=.5), (width, height), interpolation=cv2.INTER_LINEAR), mode, opacity)
                      for layer, mode, opacity in layers]
            if protected is not None:
                layer, mode, opacity = layers[-1]
                layer[~native_support] = np.nan
        if context.get('outer_corona'):
            layers.append((outer_contrast(image, coverage, context, exclusion), 'overlay', .45))
        return valid, layers


def check_filter_source(path, context):
    """Reject a filter setup if its source master was replaced after review."""
    if context and context.get('source_identity'):
        stat = path.stat()
        if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != tuple(context['source_identity']):
            raise ValueError('HDR master changed after filter geometry was reviewed; enable filters again')
