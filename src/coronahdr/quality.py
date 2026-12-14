"""Read-only checks on the actual exported weights of an aesthetic stack."""
from collections import defaultdict
import json

import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_erosion, gaussian_filter, gaussian_filter1d, map_coordinates

from .aesthetic import apply_match
from .streaming import coverage_summary, sample_band


def split_exposures(report):
    """Pair consecutive frames of identical exposure, dropping unmatched tails."""
    groups = defaultdict(list)
    for i in report['accepted_indices']:
        groups[report['inputs'][i]['metadata']['exposure_s']].append(i)
    pairs = [pair for ids in groups.values() for pair in zip(ids[::2], ids[1::2])]
    if not pairs:
        raise ValueError('Detail checks require repeated exposures')
    return [list(side) for side in zip(*pairs)]


def seam_metrics(weights, rows=32, *, green=None, disk=None, turnover=None):
    """Total variation between adjacent share vectors. Ignore unsupported pairs."""
    h, w = weights[0].shape
    if any(a.shape != (h, w) for a in weights):
        raise ValueError('Frame weight dimensions disagree')
    if disk is not None:
        if green is None or green.shape != (h, w):
            raise ValueError('Green master and frame weight dimensions disagree')
        cx, cy, radius = disk
        if not np.isfinite(disk).all() or radius <= 0:
            raise ValueError('Invalid reference lunar disk')
        limb_shares, limb_differences = [], []
        brightest_change = None
    pairs = 0
    peak = -1.
    location = None
    total = 0.
    for y in range(0, h, rows):
        start = max(0, y-1)
        band = np.stack([a[start:y+rows] for a in weights]).astype(float)
        if not np.isfinite(band).all() or (band < 0).any():
            raise ValueError('Invalid frame weights')
        sums = band.sum(axis=0)
        valid = sums > 0
        np.divide(band, sums, out=band, where=valid)
        if disk is not None:
            yy, xx = np.ogrid[start:min(h, y+rows), :w]
            distance = np.hypot(yy-cy, xx-cx)-radius
            limb = valid & (distance >= 0) & (distance < 12)
        for axis in (0, 1):
            offset = y-start if axis else 0
            v = valid[offset:]
            keep = v[1:] & v[:-1] if axis == 0 else v[:, 1:] & v[:, :-1]
            if not keep.any():
                continue
            jump = .5*np.abs(np.diff(band[:, offset:], axis=axis+1)).sum(axis=0)
            jump[~keep] = 0
            if turnover is not None:
                # Attribute each right/down pair to its first pixel, including tile joins.
                top = start+offset
                tile = turnover[top:top+jump.shape[0], :jump.shape[1]]
                np.maximum(tile, np.rint(255*np.clip(jump, 0, 1)).astype(np.uint8), out=tile)
            if disk is not None and limb.any():
                region = limb[offset:]
                inside = region[1:] & region[:-1] if axis == 0 else region[:, 1:] & region[:, :-1]
                if inside.any():
                    pixels = green[start+offset:y+rows].astype(float)
                    differences = np.abs(np.diff(pixels, axis=axis))[inside]
                    if not np.isfinite(differences).all():
                        raise ValueError('Non-finite green values on supported limb')
                    limb_differences.append(differences)
                    limb_shares.append(jump[inside])
                    if brightest_change is None or differences.max() > brightest_change['difference']:
                        j, i = np.argwhere(inside)[differences.argmax()]
                        brightest_change = dict(y=int(start+offset+j), x=int(i),
                                                neighbor='down' if axis == 0 else 'right',
                                                difference=float(differences.max()), share_change=float(jump[j, i]))
            pairs += int(keep.sum())
            total += float(jump.sum())
            if jump.max() > peak:
                peak = float(jump.max())
                j, i = np.unravel_index(jump.argmax(), jump.shape)
                location = dict(y=int(start+offset+j), x=int(i), neighbor='down' if axis == 0 else 'right')
    result = dict(pairs=pairs, mean=total/pairs if pairs else None, maximum=peak if pairs else None,
                  peak_from=location, interpretation='Share turnover measures changes in frame contributions.')
    if disk is not None:
        result['limb'] = dict(width_px=12, pairs=sum(a.size for a in limb_shares), peak_green=brightest_change,
            share_turnover_p99=float(np.percentile(np.concatenate(limb_shares), 99)) if limb_shares else None,
            green_abs_difference_p99=float(np.percentile(np.concatenate(limb_differences), 99)) if limb_differences else None,
            interpretation='Adjacent green differences include real gradients, noise and possible seams.')
    return result


def radial_agreement(images, valid, center, radius, angle):
    """Compare disjoint groups along rays, with equal-length off-axis controls."""
    if radius <= 36:
        return None
    r = radius + np.arange(-36, 37)[:, None]
    theta = angle + np.arange(-64, 65)[None, :]/radius
    coords = [center[0]+r*np.sin(theta), center[1]+r*np.cos(theta)]
    if not np.all(map_coordinates(valid.astype(float), coords, order=1) >= 1-1e-9):
        return None
    # Median along each ray limits bright isolated samples. Subtract the broad
    # tangential trend so common radial falloff cannot dominate the comparison.
    rays = np.stack([map_coordinates(image, coords, order=1) for image in images])
    profiles = np.median(rays - rays.mean(axis=2, keepdims=True), axis=1)
    filtered = gaussian_filter1d(profiles, 2) - gaussian_filter1d(profiles, 8)
    a = filtered[0, 32:97]
    comparisons = [filtered[1, 32+j:97+j] for j in (0, -24, 24)]
    if min(v.std() for v in [a, *comparisons]) <= np.finfo(float).eps * max(1, np.max(abs(rays))) * 32:
        return None
    aligned, left, right = [float(np.corrcoef(a, b)[0, 1]) for b in comparisons]
    return aligned, (left+right)/2


def detail_checks(folder, cache, report, weights):
    sides = split_exposures(report)
    oy, ox = report['output']['origin_reference_yx']
    cx, cy, radius = report['inputs'][report['reference']]['metadata']['lunar_disk']
    domain = json.loads((folder/'matching.json').read_text())['domain_yx']
    poses = {t['index']: np.array(t['matrix_yx'], float) for t in report['transformations']}
    params = {t['input_index']: t['parameters'] for t in report['aesthetic_matching']}
    frames = []
    for i, weight in zip(report['accepted_indices'], weights):
        if i not in sides[0] and i not in sides[1]:
            continue
        directory = cache/f'prepared_{i:03d}'
        meta = json.loads((directory/'metadata.json').read_text())
        if meta['source_sha256'] != report['inputs'][i]['metadata']['source_sha256']:
            raise ValueError(f'Prepared frame {i} does not match stack')
        frames.append((i, int(i in sides[1]), np.load(directory/'data.npy', mmap_mode='r'),
                       meta.get('relative_scale', meta['exposure_s']), weight))
    h, w = weights[0].shape
    measurements = []
    radial = []
    for ring in (1.65, 2.85, 4.65):
        scores = {1: [], 3: []}
        rays = []
        for angle in np.arange(12)*np.pi/6:
            y = round(cy-oy+radius*ring*np.sin(angle))-96
            x = round(cx-ox+radius*ring*np.cos(angle))-96
            if y < 0 or x < 0 or y+192 > h or x+192 > w:
                continue
            yy, xx = np.ogrid[y+oy:y+oy+192, x+ox:x+ox+192]
            num = np.zeros((2, 192, 192))
            den = np.zeros_like(num)
            for i, side, image, scale, weight in frames:
                pose = poses[i].copy()
                pose[:2, 2] -= [y+oy, x+ox]
                patch = sample_band(image, pose, 0, 192, 192)/scale
                green = apply_match(patch, params[i], yy, xx, domain)[..., 1]
                wt = weight[y:y+192, x:x+192]
                num[side] += green*wt
                den[side] += wt
            keep = binary_erosion((den > 0).all(axis=0), iterations=24, structure=np.ones((3, 3)))
            if keep.sum() < 4096:
                continue
            np.divide(num, den, out=num, where=den > 0)
            if ring > 2:
                score = radial_agreement(num, (den > 0).all(axis=0), (cy-oy-y, cx-ox-x), radius*ring, angle)
                if score is not None:
                    rays.append(dict(angle_deg=round(np.degrees(angle)), aligned=score[0], control=score[1]))
            for s in scores:
                band = (gaussian_filter(num, (0,s,s))-gaussian_filter(num, (0,2*s,2*s)))[:, keep]
                band = np.clip(band, *np.percentile(band, [.5,99.5], axis=1, keepdims=True))
                if (band.std(axis=1) > 0).all():
                    scores[s].append(float(np.corrcoef(band)[0, 1]))
        for s, values in scores.items():
            measurements.append(dict(radius=ring, sigma=s, sectors=len(values),
                                     median_correlation=float(np.median(values)) if values else None))
        if ring > 2:
            radial.append(dict(radius=ring, sectors=rays,
                               median_aligned=float(np.median([v['aligned'] for v in rays])) if rays else None,
                               median_control=float(np.median([v['control'] for v in rays])) if rays else None,
                               above_control=sum(v['aligned'] > v['control'] for v in rays)))
    return dict(groups=sides, rings=measurements, outer_radial=radial,
                limitation='Disjoint frame samples share registration, matching and calibration.')


def stack_inputs(folder):
    report = json.loads((folder/'report.json').read_text())
    ids = report['accepted_indices']
    if (not ids or len(ids) != len(set(ids)) or
            any(type(i) is not int or not 0 <= i < len(report['inputs']) for i in ids) or
            report['output']['method'] != 'aesthetic_weighted_empirical'):
        raise ValueError('Expected an aesthetic stack with unique input frames')
    weights = [fits.getdata(folder/f'frame_{i:03d}/weight.fits', memmap=True) for i in range(len(ids))]
    if weights[0].shape != tuple(report['output']['shape_yx']):
        raise ValueError('Frame weight dimensions disagree with the reported canvas')
    disk = report['inputs'][report['reference']]['metadata'].get('lunar_disk')
    green = None
    if disk is not None:
        cx, cy, radius = disk
        oy, ox = report['output']['origin_reference_yx']
        disk = (cx-ox, cy-oy, radius)
        master = fits.getdata(folder/'master.fits', memmap=True)
        if master.shape != (3, *weights[0].shape):
            raise ValueError('Expected an RGB FITS master matching the weight canvas')
        green = master[1]
    return report, weights, green, disk


def audit_stack(folder, cache=None):
    report, weights, green, disk = stack_inputs(folder)
    result = dict(coverage=coverage_summary(folder), seams=seam_metrics(weights, green=green, disk=disk))
    if cache is not None:
        result['detail'] = detail_checks(folder, cache, report, weights)
    return result
