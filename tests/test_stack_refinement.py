import numpy as np
import pytest

from coronahdr.stack_refinement import compose, template, propose
from coronahdr.rigid import apply_points, matrix_yx


def test_template_excludes_self_and_requires_three_other_observations():
    anchors = {i: (np.full((2,2), i, np.float32), np.ones((2,2), bool)) for i in [1,2,3,100]}
    anchors[1][1][0,0] = False
    result, valid = template(anchors, 100)
    assert not valid[0,0] and np.all(result[valid] == 2.)
    with pytest.raises(ValueError, match='contributors'):
        template({i: anchors[i] for i in (1,2,3)}, 2)


def test_crop_correction_composes_after_original_pose_at_native_centres():
    pose = matrix_yx((2000,3000), (12.,-21.), .73)
    correction = matrix_yx((800,800), (-.8,1.3), -.15)
    swap = np.eye(3)[[1,0,2]]
    origin = np.array([53, 180])
    roi = [18,37,2400,1900]
    matrix = compose(pose, (swap@correction@swap)[:2], origin, roi)
    points = np.array([[0,0],[800,900],[1220,1360]])
    offset = np.array(roi[1::-1])+2*origin+.5
    corrected = apply_points(matrix, points)
    recovered = 2*apply_points(correction,(corrected-offset)/2)+offset
    np.testing.assert_allclose(recovered, apply_points(pose,points), atol=1e-8)


def test_stack_alone_cannot_overrule_reference(monkeypatch):
    from coronahdr import stack_refinement as sr
    image = np.random.default_rng(42).standard_normal((800,800)).astype(np.float32)
    valid = np.ones_like(image, bool)
    seed = matrix_yx(image.shape, [1.,0.], .2)
    swap = np.eye(3)[[1,0,2]]
    corr = (swap@seed@swap)[:2].astype(np.float32)
    stack = sr.sample(image, corr)
    monkeypatch.setattr(sr, 'refine', lambda *args: (.99,corr,dict(translation_px=0,rotation_deg=0,control_px=0)))
    record = {}
    with pytest.raises(ValueError, match='against reference'):
        propose((image,valid), (stack,valid), (image,valid), dict(xy=[400,400],r=120),
                np.zeros(2),np.eye(3),[0,0,1600,1600],1.5,record)
    assert record['stack']['after'] > .99
    assert record['reference']['before'] > .99
