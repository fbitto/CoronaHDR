from pathlib import Path
import runpy

import numpy as np
import pytest


preview = runpy.run_path(str(Path(__file__).parents[1]/'scripts/preview_limb_clipping.py'))


def test_preview_preserves_missing_and_unmarked_samples():
    base = np.ones((2,3,3))
    base[0,0] = np.nan
    total = np.ones((2,3))
    total[1,0] = 0
    weight = np.ones_like(total)
    weight[0,1] = 0
    eligible = np.zeros_like(total, bool)
    eligible[:,:2] = True
    result, share = preview['mix'](base,total,base*3,weight,eligible)
    np.testing.assert_equal(share,[[0,0,0],[0,.5,0]])
    np.testing.assert_equal(result[share==0],base[share==0])
    np.testing.assert_equal(result[1,1],[2,2,2])
    assert np.isnan(base[0,0]).all() and np.all(base[1,1]==1)


def test_validation_never_trains_on_masked_or_bright_red_values():
    raw = np.repeat([5000,10000,16000],16).reshape((6,8))
    rgb = np.ones((*raw.shape,3))
    rgb[...,0] = np.where(raw<9000,2.,5.)
    valid = np.ones_like(raw,bool)
    valid[0,:2] = False
    rgb[0,:2,0] = 100
    result = preview['validate'](rgb,raw,valid,9000,15311)
    assert result['training']==14 and result['held_out']==16
    assert result['median_absolute_relative_error']==pytest.approx(.6)
    with pytest.raises(ValueError,match='Insufficient'):
        preview['validate'](rgb,raw,valid,12000,15311)
