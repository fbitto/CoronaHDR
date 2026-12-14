"""Explicit empirical matching and weight feathering; no science-image smoothing."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from .empirical import fit_empirical_match


def fit_green_gain(reference, moving, mask):
    """Estimate shared gain from green without fitting unused noisy red/blue gains."""
    green_reference = np.repeat(reference[..., 1, None], 3, axis=-1)
    green_moving = np.repeat(moving[..., 1, None], 3, axis=-1)
    _, diagnostic = fit_empirical_match(green_reference, green_moving, mask, 'gain_plane')
    return float(diagnostic['parameters'][1][0]), diagnostic


def feather_reliability(reliability, eligible, width=64, weight_sigma=0, *, entry=None, out=None):
    """Taper source reliability toward geometry, lunar and saturation boundaries."""
    if not np.isfinite(width) or width <= 0 or reliability.shape != eligible.shape:
        raise ValueError('Feathering requires matching masks and a positive width')
    if not np.isfinite(reliability).all() or (reliability < 0).any():
        raise ValueError('Invalid source reliability')
    if not np.isfinite(weight_sigma) or weight_sigma < 0:
        raise ValueError('Weight smoothing must be nonnegative')
    if weight_sigma:
        support = gaussian_filter(eligible.astype(float), weight_sigma, mode='constant', cval=0)
        smoothed = gaussian_filter(reliability*eligible, weight_sigma, mode='constant', cval=0)
        support[support <= 1e-12] = 0
        reliability = np.divide(smoothed, support, out=support, where=support > 0)
        del smoothed, support
    # Find nearest boundaries globally, then compute distances in bands to avoid
    # SciPy's full-frame float64 coordinate differences and squared distances.
    nearest = distance_transform_edt(np.pad(eligible, 1), return_distances=False, return_indices=True)
    result = np.empty(eligible.shape, dtype=np.float64) if out is None else out
    x = np.arange(1, eligible.shape[1]+1, dtype=float)
    for start in range(0, len(eligible), 128):
        end = min(start+128, len(eligible))
        ny, nx = nearest[:, start+1:end+1, 1:-1]
        dy = ny - np.arange(start+1, end+1, dtype=float)[:, None]
        dx = nx - x
        u = np.clip(np.sqrt(dy*dy + dx*dx)/width, 0, 1)
        taper = u*u*(3-2*u)
        if entry is not None:
            entry[start:end] = taper
        result[start:end] = reliability[start:end]*taper
    return result


def exposure_shares(weights, entry):
    """Split each interval of the taper among frames reaching that level."""
    if (weights.shape != entry.shape or not np.isfinite(weights).all() or
            not np.isfinite(entry).all() or np.any(weights < 0) or
            np.any((entry < 0) | (entry > 1))):
        raise ValueError('Invalid exposure weights or entry levels')
    levels = np.where(weights > 0, entry, 0.)
    order = np.argsort(levels, axis=0)
    levels = np.take_along_axis(levels, order, axis=0)
    base = np.take_along_axis(weights, order, axis=0).astype(float)
    np.divide(base, levels, out=base, where=levels > 0)
    # Suffix sums avoid cancellation when the dominant exposure leaves first.
    remaining = np.cumsum(base[::-1], axis=0)[::-1]
    intervals = np.diff(levels, axis=0, prepend=0.)
    np.divide(intervals, remaining, out=intervals, where=remaining > 0)
    shares = base * np.cumsum(intervals, axis=0)
    np.divide(shares, levels[-1], out=shares, where=levels[-1] > 0)
    result = np.empty_like(shares)
    np.put_along_axis(result, order, shares, axis=0)
    return result


def adaptive_limb_weights(weights, entry, distance):
    """Temper dominant shares near the limb, retaining total reliability and gaps."""
    taper = np.clip(1 - np.abs(distance)/12, 0, 1)
    taper = taper*taper*(3-2*taper)
    active = taper > 0
    result = weights.copy()
    if active.any():
        base = weights[:, active]
        # Experimental exponent selected on the Nikon stack. No image smoothing.
        shares = exposure_shares(base, entry[:, active])**0.6
        total = shares.sum(axis=0)
        shares *= base.sum(axis=0)/np.where(total > 0, total, 1)
        result[:, active] = base*(1-taper[active]) + shares*taper[active]
    return result


def apply_match(values, parameters, reference_y, reference_x, domain_yx):
    """Apply gain plus plane in declared reference coordinates, preserving negatives."""
    p = np.asarray(parameters, dtype=float)
    if p.shape != (3, 4) or not np.isfinite(p).all() or np.any(p[:, 0] <= 0):
        raise ValueError('RGB matching requires finite positive gains and three plane coefficients')
    height, width = domain_yx
    plane_x = (reference_x-(width-1)/2)/width
    plane_y = (reference_y-(height-1)/2)/height
    return values*p[:, 0]+p[:, 1]+plane_x[..., None]*p[:, 2]+plane_y[..., None]*p[:, 3]
