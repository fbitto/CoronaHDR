"""Bounded visual registration on the moon-centred, half-resolution feature crop."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.fft import rfft2, irfft2
from .profiling import operation


@dataclass(frozen=True)
class RotationSettings:
    passes: int = 2
    max_angle: float = 1.5

    def __post_init__(self):
        if type(self.passes) is not int or self.passes not in (1, 2, 3) or not 0 < self.max_angle <= 1.5:
            raise ValueError('Choose one, two or three passes and a rotation limit in (0, 1.5] degrees')


def angle(matrix):
    return float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))


def sample(image, matrix):
    return cv2.warpAffine(image, matrix, image.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


@operation('Rotation search')
def coarse(a, b, train):
    """FFT normalized correlation within 64 native pixels of the lunar seed.

    Reserve a border for rotation and translation to avoid circular wrap.
    """
    def small(image):
        return cv2.resize(image, (200, 200), interpolation=cv2.INTER_AREA)

    train = train.copy()
    train[:48] = train[-48:] = False
    train[:, :48] = train[:, -48:] = False
    if train.sum() < 256:
        raise ValueError('Insufficient interior FFT support')
    weights = small(train.astype(np.float32))
    target = small(a*train)
    target -= weights*(target.sum()/weights.sum())
    template = rfft2(target).conj()
    mask = rfft2(weights).conj()
    moving = small(b)
    center = (99.5, 99.5)
    offsets = np.arange(-8, 9)
    window = np.ix_(offsets, offsets)

    def trial(degrees):
        matrix = cv2.getRotationMatrix2D(center, -degrees, 1.)
        rotated = sample(moving, matrix)
        spectrum = rfft2(rotated)
        total = irfft2(mask*spectrum)[window]
        variance = irfft2(mask*rfft2(rotated**2))[window] - total**2/weights.sum()
        scores = irfft2(template*spectrum)[window]/np.sqrt(np.maximum(variance, 1e-12))
        row, col = np.unravel_index(scores.argmax(), scores.shape)
        shift = np.array([offsets[col], offsets[row]], float)
        for i, (line, k) in enumerate(((scores[row], col), (scores[:, col], row))):
            if 0 < k < len(line)-1:
                l, mid, r = map(float, line[k-1:k+2])
                if l+r < 2*mid:
                    shift[i] += .5*(l-r)/(l+r-2*mid)
        return float(scores[row, col]), degrees, shift

    best = max((trial(i/10) for i in range(-20, 21)), key=lambda t: t[0])
    peak = round(best[1]*100)
    fine = range(max(-200, peak-9), min(200, peak+9)+1)
    _, degrees, shift = max(map(trial, (i/100 for i in fine)), key=lambda t: t[0])
    matrix = cv2.getRotationMatrix2D((399.5, 399.5), -degrees, 1.)
    matrix[:, 2] += matrix[:, :2] @ (4*shift)
    return matrix.astype(np.float32)


def displacement(before, after):
    """Maximum change at crop centre and four control points, in native pixels."""
    points = np.array([[0,0],[300,0],[-300,0],[0,300],[0,-300]]) + 399.5
    delta = after.astype(float)-before
    distances = 2*np.linalg.norm(points@delta[:, :2].T+delta[:, 2], axis=1)
    return dict(translation_px=float(distances[0]), rotation_deg=abs(angle(after)-angle(before)),
                control_px=float(distances.max()))


@operation('ECC refinement')
def refine(a, b, train, support, seed):
    """Run ECC at quarter and half native resolution, preserving area-mean centres."""
    w = seed.copy()
    for scale in (2, 1):
        size = (800//scale,)*2
        # OpenCV takes its mask in moving coordinates.
        valid = cv2.warpAffine(train.astype(np.uint8), w, (800, 800),
                               flags=cv2.INTER_NEAREST) & support.astype(np.uint8)
        mask = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_AREA) > .999
        if mask.sum() < 256:
            if scale == 2:
                continue
            raise ValueError('Insufficient ECC training support')
        offset = (scale-1)/2
        w[:, 2] = (w[:, 2] + offset*(w[:, :2].sum(axis=1)-1))/scale
        args = (cv2.resize(a, size, interpolation=cv2.INTER_AREA),
                cv2.resize(b, size, interpolation=cv2.INTER_AREA))
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-7)
        score, w = cv2.findTransformECC(*args, w, cv2.MOTION_EUCLIDEAN, criteria, mask.astype(np.uint8), 3)
        w[:, 2] = scale*w[:, 2] - offset*(w[:, :2].sum(axis=1)-1)
    _, probe = cv2.findTransformECC(a, b, w.copy(), cv2.MOTION_EUCLIDEAN, criteria, mask.astype(np.uint8), 3)
    if not np.isfinite(score) or not np.isfinite([w, probe]).all():
        raise ValueError('Nonfinite ECC solution')
    return score, w, displacement(w, probe)


def solve(a, b, train, held, support, settings):
    def score(w):
        aligned = sample(b, w)
        valid = sample(support, w) > .999
        if valid[train].mean() < .995 or (valid & held).sum() < 256:
            raise ValueError('Insufficient aligned coronal support')
        return aligned, valid & held

    def correlation(image, mask):
        value = float(np.corrcoef(a[mask], image[mask])[0, 1])
        if not np.isfinite(value):
            raise ValueError('AEL ECC held-out correlation is undefined')
        return value

    w = coarse(a, b, train)
    records = []
    quality = None
    for stage in range(1, min(2, settings.passes)+1):
        try:
            if stage == 1:
                candidate = w
            else:
                quality_ecc, candidate, residual = refine(a, b, train, support, w)
            image, mask = score(candidate)
            corr = correlation(image, mask)
            entry = dict(translation_correlation=correlation(b, mask), validation_pixels=int(mask.sum()),
                         stage=stage, angle_deg=angle(candidate), heldout_correlation=corr,
                         crop_matrix_xy=candidate.tolist(), selected=True)
            if stage == 2:
                common = mask & previous_mask
                if common.sum() < 256:
                    raise ValueError('Insufficient common held-out support')
                entry.update(change=displacement(w, candidate), residual=residual, ecc=float(quality_ecc))
                entry['converged'] = (residual['translation_px'] <= .05 and residual['rotation_deg'] <= .001
                                      and residual['control_px'] <= .1)
                reason = None
                if not entry['converged']:
                    reason = 'ECC did not stabilize'
                elif abs(angle(candidate)) > 2. or abs(angle(w)) <= settings.max_angle < abs(angle(candidate)):
                    reason = 'Refinement exceeded rotation limit'
                elif correlation(image, common) < correlation(previous_image, common):
                    reason = 'Refinement reduced held-out agreement'
                if reason:
                    entry.update(selected=False, reason=reason)
                    records.append(entry)
                    break
                records[0]['selected'] = False
                quality = float(quality_ecc)
            records.append(entry)
            w, previous_image, previous_mask = candidate, image, mask
        except (ValueError, cv2.error) as error:
            if stage == 1:
                raise
            records.append(dict(stage=stage, selected=False, reason=str(error).splitlines()[0]))
    selected = next(row for row in records if row['selected'])
    return w, quality, selected['heldout_correlation'], records
