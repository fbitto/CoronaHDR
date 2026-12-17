"""Optional third visual pass on a frozen set of registered coronal features."""
import cv2
import numpy as np

from .profiling import operation
from .ael_ecc import feature
from .iterative_registration import refine, sample
from .registration import valid_mask
from .rigid import lift_matrix, lower_matrix


def aligned_feature(frame, pose, roi, origin):
    """Sample a native moving-to-reference pose onto a half-resolution crop."""
    image, valid = feature(frame.data, valid_mask(frame))
    transform = lower_matrix(np.asarray(pose), 2, roi)
    transform[:2, 2] -= origin
    affine = transform[[1, 0]][:, [1, 0, 2]]
    def project(array):
        return cv2.warpAffine(array, affine, (800, 800), flags=cv2.INTER_LINEAR)
    support = project(valid.astype(np.float32)) > .999
    result = project(image)
    result[~support] = 0
    return result, support


def template(anchors, index):
    """Median of other aligned log-band images. Require three witnesses per pixel."""
    others = [np.where(valid, image, np.nan) for i, (image, valid) in anchors.items() if i != index]
    if len(others) < 3:
        raise ValueError('Insufficient independent stack contributors')
    values = np.stack(others)
    valid = np.isfinite(values).sum(axis=0) >= 3
    target = np.zeros(valid.shape, np.float32)
    target[valid] = np.nanmedian(values[:, valid], axis=0)
    return target, valid


def compose(pose, correction, origin, roi):
    # ECC returns a reference-to-moving map in crop XY. The saved pose is
    # moving-to-reference in native YX, so apply the inverse on the left.
    local = np.vstack([correction, [0., 0., 1.]])
    u, _, vt = np.linalg.svd(local[:2, :2])
    local[:2, :2] = u @ vt
    if np.linalg.det(local[:2, :2]) <= 0:
        raise ValueError('Invalid rotation correction')
    swap = np.eye(3)[[1, 0, 2]]
    native_origin = np.asarray(roi[:2]) + 2*np.asarray(origin)[::-1]
    return lift_matrix(swap @ np.linalg.inv(local) @ swap, 2, native_origin) @ pose


@operation('Stack refinement')
def propose(current, target, reference, moon, origin, pose, roi, limit, record):
    image, support = current
    stack, valid = target
    fixed, fixed_valid = reference
    y, x = np.indices(image.shape, dtype=np.float32)
    y += origin[0] - moon['xy'][1]
    x += origin[1] - moon['xy'][0]
    radius = np.hypot(y, x)
    common = valid & fixed_valid & (radius > moon['r']+18) & (radius < moon['r']*2.2)
    common &= cv2.erode(support.astype(np.uint8), np.ones((7,7), np.uint8)).astype(bool)
    sectors = np.floor((np.arctan2(y, x)+np.pi)/(np.pi/4)).astype(int)
    train, held = common & (sectors%2 == 0), common & (sectors%2 == 1)
    if min(train.sum(), held.sum()) < 256:
        raise ValueError('Insufficient common stack support')
    ecc, correction, residual = refine(stack, image, train, support, np.eye(2,3,dtype=np.float32))
    record.update(ecc=float(ecc), residual=residual)
    if residual['translation_px'] > .05 or residual['rotation_deg'] > .001 or residual['control_px'] > .1:
        raise ValueError('Stack refinement did not stabilize')
    candidate = compose(pose, correction, origin, roi)
    angle = float(np.degrees(np.arctan2(-candidate[0,1], candidate[0,0])))
    record['candidate_angle_deg'] = angle
    if not .001 <= abs(angle) <= limit:
        raise ValueError('Combined rotation outside acceptance range')
    good = sample(support.astype(np.float32), correction) > .999
    held &= good
    if good[train].mean() < .995 or held.sum() < 256:
        raise ValueError('Insufficient transformed stack support')
    aligned = sample(image, correction)
    for name, witness in [('stack', stack), ('reference', fixed)]:
        before, after = np.corrcoef([witness[held], image[held], aligned[held]])[0,1:]
        if not np.isfinite([before, after]).all():
            raise ValueError('Undefined stack correlation')
        record[name] = dict(before=float(before), after=float(after), samples=int(held.sum()))
        if after < .65 or after-before < .0001:
            raise ValueError(f'No clear improvement against {name}')
    return candidate
