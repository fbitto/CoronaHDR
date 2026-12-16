"""Protect measured prominence support during aesthetic rotation refinement."""
import numpy as np
from scipy.ndimage import label

from .lunar import fitted_disk
from .streaming import _aligned_inputs


def _support(frame, pose, origin, side):
    # Use exactly the integration footprint, including fractional-pixel masks.
    result = np.empty((side, side), bool)
    for start in range(0, side, 96):
        end = min(start+96, side)
        _, _, weights, _ = next(_aligned_inputs([frame], [pose], origin, start, end, side, False, None))
        result[start:end] = weights > 0
    return result


def _holes(counts, band):
    # Ignore the occulted disk and open canvas boundaries. Test enclosed losses,
    # including single pixels that would otherwise display as black.
    components, n = label(counts == 0)
    enclosed = np.ones(n+1, bool)
    enclosed[0] = False
    enclosed[components[len(counts)//2, len(counts)//2]] = False
    enclosed[components[[0,-1], :]] = False
    enclosed[components[:, [0,-1]]] = False
    return band & enclosed[components]


def protect_limb(frames, poses, decisions, reference):
    """Choose whole-frame rollbacks only. Never change a mask or blend poses."""
    cx, cy, radius = fitted_disk(frames[reference].metadata)
    half = int(np.ceil(1.3*radius))+4
    origin = np.rint([cy,cx]).astype(int)-half
    side = 2*half+1
    y, x = np.ogrid[:side, :side]
    distance = np.hypot(y+origin[0]-cy, x+origin[1]-cx)
    band = (distance >= .8*radius) & (distance <= 1.2*radius)
    counts = np.zeros((side, side), np.int32)
    baseline = np.zeros_like(counts)
    alternatives = {}
    for i, frame in frames.items():
        current = _support(frame, poses[i], origin, side)
        counts += current
        decision = decisions[str(i)]
        if decision['status'] != 'rotated':
            baseline += current
            continue
        translation = np.asarray(decision['translation_yx'], float)
        initial = _support(frame, translation, origin, side)
        baseline += initial
        stage = decision.get('stack_pass', {})
        if stage.get('selected'):
            previous = np.asarray(stage['previous_matrix_yx'], float)
            gain = stage['reference']['after']-stage['reference']['before']
            status = stage['previous_status']
        else:
            previous, gain, status = translation, decision['correlation_gain'], 'translation_fallback'
        old = initial if np.array_equal(previous, translation) else _support(frame, previous, origin, side)
        alternatives[i,0] = (old.astype(np.int8)-current, previous, gain, status)
        if not np.array_equal(previous,translation):
            # A stack refinement can follow an already rotated pose. Going back
            # just one pass may still leave a hole absent from the original shift.
            alternatives[i,1] = (initial.astype(np.int8)-current, translation,
                                 gain+decision.get('correlation_gain',0.), 'translation_fallback')

    original = _holes(counts, band)
    missing = original & (baseline > 0)
    audit = dict(radius_fraction=[.8,1.2], new_enclosed_pixels=int(missing.sum()), rollbacks=[])
    while missing.any():
        best = None
        for (i,depth), (delta, previous, gain, status) in alternatives.items():
            restored = missing & (delta > 0)
            if not restored.any():
                continue
            trial = counts + delta
            if np.any(_holes(trial, band) & (counts > 0)):
                continue
            rank = (-int(restored.sum()), depth, gain, i)
            if best is None or rank < best[0]:
                best = rank, previous, status, restored
        if best is None:
            break
        (_, depth, gain, i), previous, status, restored = best
        counts += alternatives[i,depth][0]
        alternatives.pop((i,0))
        alternatives.pop((i,1),None)
        poses[i] = previous
        decision = decisions[str(i)]
        reason = 'Retained previous geometry to prevent an enclosed limb coverage gap'
        stage = decision.get('stack_pass', {})
        if stage.get('selected'):
            stage.update(selected=False, reason=reason)
        decision.update(status=status, coverage_rollback=reason)
        if status == 'translation_fallback':
            decision['reason'] = reason
        audit['rollbacks'].append(dict(index=i, correlation_gain_forgone=gain,
            restored_pixels=int(restored.sum()), example_reference_yx=(np.argwhere(restored)[0]+origin).tolist()))
        missing = _holes(counts,band) & (baseline > 0)
    audit['remaining_new_enclosed_pixels'] = int(missing.sum())
    if missing.any():
        audit['remaining_reference_yx'] = (np.argwhere(missing)[:64]+origin).tolist()
    return audit
