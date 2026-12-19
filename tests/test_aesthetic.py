"""Known-truth checks for empirical matching and seamless masked integration."""
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import distance_transform_edt, gaussian_filter

from coronahdr.aesthetic import apply_match, feather_reliability, fit_green_gain
from coronahdr.streaming import CachedFrame, accumulate_tiled


@pytest.mark.parametrize('sigma', [0, 2.5])
def test_feather_matches_full_image_at_band_and_lunar_edges(sigma):
    y, x = np.ogrid[:271, :193]
    eligible = (y-129)**2 + (x-90)**2 > 42**2
    reliability = np.random.default_rng(42).random(eligible.shape)
    weights = reliability.copy()
    if sigma:
        support = gaussian_filter(eligible.astype(float), sigma, mode='constant')
        signal = gaussian_filter(weights*eligible, sigma, mode='constant')
        weights = np.divide(signal, support, out=np.zeros_like(support), where=support > 1e-12)
    distance = distance_transform_edt(np.pad(eligible, 1))[1:-1, 1:-1]
    u = np.clip(distance/64, 0, 1)
    expected = weights*(u*u*(3-2*u))
    actual = feather_reliability(reliability, eligible, 64, sigma)
    np.testing.assert_array_equal(actual, expected)


def test_recovery_uses_independent_blocks_and_checks_local_residuals():
    from coronahdr.aesthetic_pipeline import recovery_errors
    y, x = np.indices((96, 96))
    held = (y//16+x//16) % 2 == 1
    reference = np.full((96, 96, 3), 100.)
    corrected = reference.copy()
    corrected[~held] = 900
    good = np.ones(held.shape, bool)
    assert recovery_errors(reference, corrected, good)['matched_error'] == 0
    corrected[:48, :48, 0] = 135
    result = recovery_errors(reference, corrected, good)
    assert result['matched_error'] == 0 and result['matched_regional_error'] == pytest.approx(.35)
    with pytest.raises(ValueError, match='support'):
        recovery_errors(reference, corrected, ~held)


def test_recovery_checks_all_sides_of_an_off_center_corona():
    from coronahdr.aesthetic_pipeline import recovery_errors, passes_recovery
    y, x = np.indices((144, 216))
    radius = np.hypot(y-52, x-60)
    ring = (radius > 17) & (radius < 44)
    reference = np.full((*ring.shape, 3), 100.)
    with pytest.raises(ValueError, match='regional support'):
        recovery_errors(reference, reference, ring)
    center = (52, 60)
    assert passes_recovery(recovery_errors(reference, reference, ring, center_yx=center))
    quadrant = (x >= 60) & (y < 52)
    corrected = reference.copy()
    corrected[quadrant, 1] = 125
    fit = recovery_errors(reference, corrected, ring, center_yx=center)
    assert fit['matched_error'] == 0 and fit['matched_regional_error'] == pytest.approx(.25)
    assert not passes_recovery(fit)
    with pytest.raises(ValueError, match='regional support'):
        recovery_errors(reference, reference, ring & ~quadrant, center_yx=center)


def test_independent_assessment_rejects_bad_geometry_and_local_clouds(monkeypatch):
    import coronahdr.aesthetic_pipeline as pipeline
    report = dict(reference=0, recipe=dict(processing={}), registration=dict(
        geometrically_registered_indices=[0, 1, 2, 3],
        photometric_candidates={str(i): dict(shift_dy_dx=[0, i], cycle_disagreement_px=cycle)
                                for i, cycle in [(1, None), (2, .1), (3, .2)]}))
    monkeypatch.setattr(pipeline, 'load_cached_run', lambda *args: ([None]*4, [], {}))
    monkeypatch.setattr(pipeline, 'matching_image', lambda *args: (None, None))
    def match(frames, index, *args, **kwargs):
        assert kwargs['validate'] and index != 1
        return np.ones((3, 4)), dict(matched_error=.05, matched_regional_error=.24 if index == 2 else .10)
    monkeypatch.setattr(pipeline, 'match_frame', match)
    result = pipeline.assess_candidates(None, report, [0, 1, 2, 3])
    assert [key for key, value in result.items() if value['qualified']] == ['3']
    assert result['3']['matrix_yx'][1][2] == 3
    report['registration']['geometrically_registered_indices'].remove(3)
    with pytest.raises(ValueError, match='registration'):
        pipeline.assess_candidates(None, report, [3])


def test_diagnostic_recovery_requires_user_selection(monkeypatch):
    from coronahdr.decisions import select_qualified_frames
    rows = [dict(index=0, status='accepted', reference=True), dict(index=1, status='recoverable'),
            dict(index=2, status='rejected')]
    monkeypatch.delenv('CORONAHDR_INTERACTIVE', raising=False)
    assert select_qualified_frames(rows) == [0]
    monkeypatch.setenv('CORONAHDR_INTERACTIVE', '1')
    monkeypatch.setattr('builtins.input', lambda: '[0, 1]')
    assert select_qualified_frames(rows) == [0, 1]
    monkeypatch.setattr('builtins.input', lambda: '[0, 2]')
    with pytest.raises(ValueError, match='invalid frame selection'):
        select_qualified_frames(rows)


def test_feather_never_invents_support_and_has_a_smooth_boundary():
    eligible = np.ones((160, 160), bool)
    eligible[:, :40] = False
    weight = feather_reliability(np.ones(eligible.shape), eligible, 32)
    assert not weight[:, :40].any()
    assert np.all(np.diff(weight[80, 40:100]) >= 0)
    assert np.max(np.diff(weight[80, 40:100])) < .05
    assert weight[80, 80] == 1


def test_match_changes_only_declared_gain_and_plane_and_preserves_negative_detail():
    y, x = np.indices((64, 64))
    values = np.repeat((-20+10*np.sin(x))[..., None], 3, axis=-1)
    before = values.copy()
    parameters = [[1.1, 4, 3, -2]]*3
    result = apply_match(values, parameters, y, x, y.shape)
    expected = 1.1*values+4+((x-31.5)/64*3-(y-31.5)/64*2)[..., None]
    np.testing.assert_allclose(result, expected)
    np.testing.assert_array_equal(values, before)
    assert (result < 0).any()


def test_smoothing_changes_weights_only_and_excludes_invalid_samples():
    eligible = np.ones((64, 64), bool)
    eligible[:, :16] = False
    reliability = np.ones(eligible.shape)
    reliability[:, :16] = 1e6
    original = reliability.copy()
    result = feather_reliability(reliability, eligible, 8, weight_sigma=4)
    np.testing.assert_array_equal(reliability, original)
    assert not result[:, :16].any()
    np.testing.assert_allclose(result[32, 32:48], 1, atol=1e-8)


def test_nonfinite_weight_parameters_cannot_silently_remove_support():
    a = np.ones((16, 16))
    with pytest.raises(ValueError):
        feather_reliability(a, a > 0, np.nan)
    with pytest.raises(ValueError):
        feather_reliability(a, a > 0, 8, np.inf)


def test_shared_gain_is_unaffected_by_unusable_blue_data():
    y, x = np.indices((96, 96))
    reference = np.repeat((1000+100*np.sin(x/3)+50*np.cos(y/7)+4*y)[..., None], 3, axis=-1).astype(float)
    moving = (reference-20)/1.08
    moving[..., 2] = 0
    gain, _ = fit_green_gain(reference, moving, np.ones(y.shape, bool))
    np.testing.assert_allclose(gain, 1.08, atol=1e-8)


def test_empirical_tiled_blend_keeps_injected_filaments_and_missing_pixels(tmp_path):
    y, x = np.indices((64, 64))
    truth = np.repeat((-4+20*np.sin(x/3)+y)[..., None], 3, axis=-1)
    sources = [truth, (truth-10)/1.2]
    frames = []
    for i, data in enumerate(sources):
        coverage = np.ones(y.shape, bool)
        coverage[:4] = False
        auxiliary = {name: np.zeros(y.shape, bool) for name in ('lunar', 'saturation', 'low_signal', 'defective')}
        auxiliary['coverage'] = coverage
        auxiliary['soft_weight'] = feather_reliability(np.ones(y.shape), coverage, 8)
        frames.append(CachedFrame(data.copy(), dict(exposure_s=1), Path(str(i)), auxiliary))
    output, work = tmp_path/'output', tmp_path/'work'
    output.mkdir(); work.mkdir()
    def correct(i, values, start, end):
        return values*1.2+10 if i else values
    result = accumulate_tiled(frames, [np.eye(3)]*2, np.zeros(2), y.shape, output, work, 32, radiance_correction=correct)
    np.testing.assert_allclose(result[4:], truth[4:], atol=1e-5)
    assert np.isnan(result[:4]).all()
    assert not fits.getdata(output/'support.fits')[:4].any()


def test_completed_graph_checks_later_triangles_in_native_pixels(monkeypatch):
    import coronahdr.aesthetic_pipeline as pipeline
    metric = dict(path=[1, 0], shift_dy_dx=[4, 8], cycle_disagreement_px=None)
    edges = [dict(parent=p, child=c, accepted=True, shift_dy_dx=shift)
             for p,c,shift in [(0,1,[1,2]), (0,2,[3,5]), (1,2,[2,3.125]),
                               (0,3,[4,6]), (1,3,[3,4])]]
    graph = dict(geometrically_registered_indices=[0,1,2,3], edges=edges, auxiliary_bin=4,
                 photometric_candidates={'1':metric})
    report = dict(reference=0, recipe=dict(processing={}), registration=graph)
    monkeypatch.setattr(pipeline, 'load_cached_run', lambda *args: ([None]*4, [], {}))
    monkeypatch.setattr(pipeline, 'matching_image', lambda *args: (None, None))
    monkeypatch.setattr(pipeline, 'match_frame', lambda *args, **kwargs:
                        (np.ones((3,4)),dict(matched_error=.05, matched_regional_error=.10)))
    def assess():
        return pipeline.assess_candidates(None, report, [1])['1']
    record = assess()
    assert record['qualified'] and record['cycle_disagreement_px'] == .5
    assert len(record['completed_cycles']) == 2
    assert np.array_equal(np.array(record['matrix_yx'])[:2,2], [4,8])
    assert metric['cycle_disagreement_px'] is None
    report['recipe']['processing']['cycle_tolerance_px'] = .49
    assert not assess()['qualified']
    edges[2]['accepted'] = False
    assert assess()['qualified']
    metric['cycle_disagreement_px'] = .6
    assert not assess()['qualified']
    metric['cycle_disagreement_px'] = None
    graph['geometrically_registered_indices'].remove(3)
    assert not assess()['qualified']


def test_rejected_frame_requires_explicit_interactive_selection(monkeypatch):
    from coronahdr.decisions import select_qualified_frames
    rows = [dict(index=0, status='accepted', reference=True),
            dict(index=1, status='rejected', allow_override=True),
            dict(index=2, status='rejected', allow_override=False)]
    monkeypatch.delenv('CORONAHDR_INTERACTIVE', raising=False)
    assert select_qualified_frames(rows) == [0]
    monkeypatch.setenv('CORONAHDR_INTERACTIVE', '1')
    monkeypatch.setattr('builtins.input', lambda: '[0, 1]')
    assert select_qualified_frames(rows) == [0, 1]
    monkeypatch.setattr('builtins.input', lambda: '[0, 2]')
    with pytest.raises(ValueError, match='invalid frame selection'):
        select_qualified_frames(rows)
