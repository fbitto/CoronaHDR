"""Detector saturation must follow the actual two-stage interpolation footprint."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest


clipping = runpy.run_path(str(Path(__file__).parents[1]/'scripts/audit_limb_patch.py'))['clipping']


def test_fractional_bayer_footprint_and_zero_weight_neighbors():
    a = np.zeros((10,10),np.uint16)
    raw = SimpleNamespace(raw_image_visible=a, color_desc=b'RGBG',
                          raw_colors_visible=np.tile([[0,1],[3,2]],(5,5)))
    a[6,6] = 100
    a[5,5] = 101
    a[4,5] = 99
    y = np.array([[4.,4.25,4.]])
    x = np.array([[4.,4.5,4.5]])
    np.testing.assert_array_equal(clipping(raw,100,y,x),[[[False,False,True],[True,False,True],[False,False,True]]])
    a[4,5] = 100
    assert clipping(raw,100,y,x)[...,1].all()
    with pytest.raises(ValueError,match='boundary'):
        clipping(raw,100,y*0,x)
