from pathlib import Path

import numpy as np
import pytest

from coronahdr.limb_coverage import protect_limb
from coronahdr.streaming import CachedFrame


def frame(*valid, reference=False):
    data = np.ones((100, 100, 3))
    mask = np.zeros((100, 100), bool)
    coverage = np.ones_like(mask) if reference else np.zeros_like(mask)
    if reference:
        y,x = np.indices(mask.shape)
        coverage[(y-50)**2+(x-50)**2 < 18**2] = False
        coverage[50,70] = False
    for x in valid:
        coverage[50,x] = True
    aux = dict(coverage=coverage, lunar=mask, saturation=mask, low_signal=mask,
               defective=mask, soft_weight=np.ones(mask.shape))
    return CachedFrame(data,dict(lunar_disk=[50,50,20]),Path('test'),aux)


def trial(gain):
    return dict(status='rotated', translation_yx=np.eye(3).tolist(),
                stack_pass=dict(selected=True, previous_matrix_yx=np.eye(3).tolist(),
                                previous_status='translation_fallback', reference=dict(before=.8,after=.8+gain)))


def test_restores_only_smaller_gain_when_final_pair_loses_single_pixel():
    frames = {0:frame(reference=True), 1:frame(70), 2:frame(70)}
    poses = {i:np.eye(3) for i in frames}
    poses[1][1,2] = poses[2][1,2] = 1
    decisions = {'0':dict(status='reference'), '1':trial(.03), '2':trial(.01)}
    audit = protect_limb(frames, poses, decisions, 0)
    assert audit['new_enclosed_pixels'] == 1 and audit['remaining_new_enclosed_pixels'] == 0
    assert audit['rollbacks'][0]['example_reference_yx'] == [50,70]
    assert decisions['2']['status'] == 'translation_fallback'
    assert not decisions['2']['stack_pass']['selected']
    assert poses[1][1,2] == 1 and poses[2][1,2] == 0


def test_stack_rollback_can_reach_original_translation():
    pose = np.eye(3)
    pose[1,2] = 2
    decision = trial(.02)
    decision['stack_pass'].update(previous_status='rotated',
        previous_matrix_yx=[[1,0,0],[0,1,1],[0,0,1]])
    decision['correlation_gain'] = .01
    poses = {0:np.eye(3),1:pose}
    result = protect_limb({0:frame(reference=True),1:frame(70)},poses,
                          {'0':dict(status='reference'),'1':decision},0)
    assert result['remaining_new_enclosed_pixels']==0
    assert decision['status']=='translation_fallback'
    assert not decision['stack_pass']['selected']
    np.testing.assert_array_equal(poses[1],np.eye(3))


@pytest.mark.parametrize('mask', ['saturation','low_signal','lunar','defective','soft_weight'])
def test_unobserved_pixel_cannot_trigger_rollback(mask):
    moving = frame(70)
    moving.auxiliary[mask] = moving.auxiliary[mask].copy()
    moving.auxiliary[mask][50,70] = 0 if mask == 'soft_weight' else 1
    poses = {0:np.eye(3),1:np.eye(3)}
    poses[1][1,2] = 1
    audit = protect_limb({0:frame(reference=True),1:moving},poses,
                         {'0':dict(status='reference'),'1':trial(.01)},0)
    assert not audit['rollbacks'] and not audit['new_enclosed_pixels']


def test_does_not_exchange_one_hole_for_another():
    ref = frame(reference=True)
    ref.auxiliary['coverage'][50,71] = False
    poses = {0:np.eye(3),1:np.eye(3)}
    poses[1][1,2] = 1
    audit = protect_limb({0:ref,1:frame(70)},poses,{'0':dict(status='reference'),'1':trial(.01)},0)
    assert not audit['rollbacks'] and audit['remaining_new_enclosed_pixels'] == 1
