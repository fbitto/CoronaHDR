import numpy as np
import pytest
from astropy.io import fits

from coronahdr.aesthetic import exposure_shares
from coronahdr.quality import seam_metrics, split_exposures
from coronahdr.streaming import coverage_summary


def test_share_entry_limits_dominant_exposure_and_preserves_support():
    # A frame 1000 times as reliable enters at 10% of its taper.
    weights = np.array([[1., 1., 0., 0.], [100., 1000., 0., 3.]])
    entry = np.array([[1., 1., 1., 0.], [.1, 1., 1., .3]])
    actual = exposure_shares(weights, entry)
    np.testing.assert_allclose(actual[1], [100/1001, 1000/1001, 0, 1])
    np.testing.assert_allclose(actual.sum(axis=0), [1, 1, 0, 1])
    np.testing.assert_array_equal(actual > 0, weights > 0)
    np.testing.assert_allclose(exposure_shares(weights[::-1], entry[::-1]), actual[::-1])
    with pytest.raises(ValueError):
        exposure_shares(weights, entry*2)


def test_seam_metrics_cross_tiles_and_ignore_unsupported_pairs():
    a = np.array([[1, 1], [1, 0], [0, 0]], dtype=float)
    b = np.array([[0, 0], [0, 0], [1, 1]], dtype=float)
    result = seam_metrics([a, b], rows=2)
    assert result == seam_metrics([a, b], rows=12)
    assert result['pairs'] == 4
    assert result['mean'] == .25 and result['maximum'] == 1
    assert result['peak_from'] == dict(y=1, x=0, neighbor='down')
    assert seam_metrics([a*0])['maximum'] is None


def test_split_exposures_excludes_unpaired_frames():
    report = dict(accepted_indices=[0, 2, 3, 4, 5, 6],
                  inputs=[dict(metadata=dict(exposure_s=t)) for t in (1, 1, 2, 1, 3, 2, 1)])
    assert split_exposures(report) == [[0, 2], [3, 5]]
    report['accepted_indices'] = [0, 2]
    with pytest.raises(ValueError):
        split_exposures(report)


def test_limb_audit_separates_brightness_from_share_changes():
    # One supported column across a tile boundary. Exclude the disk centre,
    # the outer endpoint of the annulus and the gap beside the column.
    weight = np.zeros((14, 2))
    weight[:, 0] = 1
    green = np.full_like(weight, np.nan)
    green[:, 0] = np.arange(14)*7
    green[[0, 13], 0] = 1e6
    stats = seam_metrics([weight], rows=4, green=green, disk=(0, 0, 1))['limb']
    assert stats['pairs'] == 11
    assert stats['share_turnover_p99'] == 0
    assert stats['green_abs_difference_p99'] == 7
    empty = seam_metrics([weight], green=green, disk=(100, 100, 1))['limb']
    assert empty['pairs'] == 0 and empty['green_abs_difference_p99'] is None
    green[5, 0] = np.nan
    with pytest.raises(ValueError, match='Non-finite'):
        seam_metrics([weight], green=green, disk=(0, 0, 1))


def test_clipping_is_partitioned_without_double_counting(tmp_path):
    for name, row in [('support', [1, 0, 0, 0]), ('unresolved_saturation', [0, 1, 0, 1])]:
        fits.writeto(tmp_path/f'{name}.fits', np.array([row], np.uint8))
    assert coverage_summary(tmp_path)['unresolved_saturation_lunar'] is None
    fits.writeto(tmp_path/'lunar.fits', np.array([[0, 2, 1, 0]], np.uint8))
    result = coverage_summary(tmp_path)
    assert result['valid_fraction'] == .25
    assert result['unresolved_saturation_lunar'] == result['unresolved_saturation_outside_lunar'] == 1
    assert result['unsupported_lunar'] == 2 and result['unsupported_outside_lunar'] == 1
