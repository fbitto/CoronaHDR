import numpy as np
import pytest

from coronahdr.corona_filters import blend_layers, filter_layers


def test_nrgf_cut_annuli_do_not_bias_whole_outer_annuli():
    from coronahdr._ael_filters.geometry import EclipseGeometry
    from coronahdr._ael_filters.radial import continuous_nrgf

    y, x = np.indices((384, 384)) - 192
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x)
    image = ((1 + .25*np.cos(angle) + .1*np.cos(5*angle))/(1 + radius/30)**2).astype('f4')
    geometry = EclipseGeometry(image.shape, sun_xy=(192, 192), sun_radius_px=80,
                               moon_xy=(224, 192), moon_radius_px=80)
    valid = ~geometry.moon_mask()
    observed = continuous_nrgf(image, valid, geometry, bin_px=4)
    chained = continuous_nrgf(image, valid, geometry, bin_px=4, partial_annuli='chain')
    outer = (radius >= 132) & (radius < 176)
    assert np.isfinite(observed[outer]).all()
    # Spline interpolation can carry a small residual difference between annular nodes.
    np.testing.assert_allclose(chained[outer], observed[outer], rtol=0, atol=3e-5)
    assert np.isnan(chained[~valid]).all()
    complete = (radius >= 116) & (radius < 176)
    np.testing.assert_array_equal(
        continuous_nrgf(image, complete, geometry, bin_px=4, partial_annuli='chain'),
        continuous_nrgf(image, complete, geometry, bin_px=4),
    )


def test_layers_preserve_missing_lunar_and_uncovered_pixels():
    y, x = np.indices((192, 192))
    radius = np.hypot(x-96, y-96)
    image = np.repeat(((1+.1*np.sin(x/7)*np.cos(y/11))/(1+radius))[..., None], 3, axis=-1).astype('f4')
    image[0, 0] = np.nan
    coverage = np.ones((192, 192), dtype='f4')
    coverage[:4] = 0
    valid, layers = filter_layers(image, coverage, (96, 96, 25), (96, 96, 25), 4)
    assert [opacity for _, _, opacity in layers] == [.39, .20, .08]
    assert not valid[96, 96] and not valid[0, 0] and not valid[3, 80]
    base = np.full((192, 192, 3), .5, dtype='f4')
    filtered = blend_layers(base, valid, layers, 1)
    assert np.array_equal(filtered[~valid], base[~valid])
    assert np.array_equal(blend_layers(base, valid, layers, 0), base)
    assert np.isfinite(filtered).all()


def test_rejects_invalid_coverage_and_geometry():
    image = np.ones((8, 8, 3), dtype='f4')
    with pytest.raises(ValueError, match='coverage'):
        filter_layers(image, np.ones((4, 4)), (4, 4, 2), (4, 4, 2), 1)
    with pytest.raises(ValueError, match='margin'):
        filter_layers(image, np.ones((8, 8)), (4, 4, 2), (4, 4, 2), -1)


def test_experimental_achf_keeps_native_protection_in_reduced_preview(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from astropy.io import fits
    from coronahdr._ael_filters import zones
    from coronahdr.corona_filters import image_filter_layers

    y, x = np.indices((192, 192))
    radius = np.hypot(x-96, y-96)
    rgb = np.repeat(((1+.1*np.sin(x/7)*np.cos(y/11))/(1+radius))[..., None], 3, axis=-1).astype('f4')
    coverage = tmp_path/'coverage.fits'
    fits.PrimaryHDU(np.ones(radius.shape, dtype='u1')).writeto(coverage)
    context = dict(coverage=str(coverage), count=1, moon=(96, 96, 25), sun=(96, 96, 25),
                   margin=4, protect_achf=True)
    protected = (97, 129)

    def make_zones(image, observed, geometry, *, return_clean):
        assert image.shape == rgb.shape and observed[protected]
        assert geometry.shape == radius.shape
        support = observed.copy()
        support[protected] = False
        return SimpleNamespace(clean=image if return_clean else None, support=lambda valid: support,
                               info={'warnings': ['Review the limb']})

    monkeypatch.setattr(zones, 'inner_zones', make_zones)
    native = {}
    assert image_filter_layers(rgb, context, diagnostics=native, mask_only=True) is None
    for limit in (None, 96):
        diagnostics = {}
        valid, layers = image_filter_layers(rgb, context, max_side=limit, diagnostics=diagnostics)
        assert diagnostics['mask'].sum() == 1 and diagnostics['mask'][protected]
        np.testing.assert_array_equal(diagnostics['mask'], native['mask'])
        assert diagnostics['warnings'] == ('Review the limb',)
        assert valid[protected]
        assert np.isnan(layers[-1][0][protected])
        assert np.isfinite(layers[-1][0][97, 131])
        _, classic = image_filter_layers(rgb, dict(context, protect_achf=False), max_side=limit)
        for (layer, _, _), (baseline, _, _) in zip(layers[:2], classic[:2]):
            np.testing.assert_array_equal(layer, baseline)

    with pytest.raises(ValueError, match='saved geometric coverage'):
        image_filter_layers(rgb, dict(context, coverage=None))
    with pytest.raises(ValueError, match='linear RGB'):
        image_filter_layers(rgb[..., 0], context)


@pytest.mark.parametrize('outer', [False, True])
def test_filter_preview_and_full_export_match_and_keep_source(tmp_path, outer):
    import hashlib
    import tifffile
    from astropy.io import fits
    from coronahdr.desktop_previews import render_preview
    from coronahdr.display_export import analyze, export
    y, x = np.indices((192, 192))
    radius = np.hypot(x-96, y-96)
    data = np.repeat(((1+.1*np.sin(x/7)*np.cos(y/11))/(1+radius))[..., None], 3, axis=-1).astype('f4')
    data[radius < 25] = np.nan
    source = tmp_path/'master.tiff'
    tifffile.imwrite(source, data, photometric='rgb')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    coverage = tmp_path/'coverage.fits'
    fits.PrimaryHDU(np.ones((192, 192), dtype='u1')).writeto(coverage)
    options = dict(coverage=str(coverage), count=1, moon=(96, 96, 25), sun=(96, 96, 25), margin=4, strength=.8)
    if outer:
        options['outer_corona'] = True
    levels = dict(exposure=0., black=0., white=1., midtones=.5, saturation=1.)
    preview, _, _, _ = render_preview(source, levels=levels, filter_config=options)
    receipt = analyze(source)
    target = tmp_path/'display.tiff'
    export(source, target, levels, None, False, receipt['identity'], options)
    exported = tifffile.imread(target)
    for y0, x0 in ((5, 5), (30, 95), (150, 120)):
        shown = preview.pixelColor(x0, y0)
        assert np.max(np.abs(np.array([shown.red(), shown.green(), shown.blue()])-np.rint(exported[y0, x0].astype(float)*255/65535))) <= 1
    assert np.all(exported[96, 96] == 0)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


def test_outer_contrast_preserves_inner_disk_and_rejects_missing_neighbors():
    from coronahdr.corona_filters import outer_contrast
    y, x = np.ogrid[-200:201, -200:201]
    r = np.hypot(y, x)
    context = dict(count=2, moon=(200, 200, 40), sun=(200, 200, 40), margin=4)
    coverage = np.full(r.shape, 2)
    uniform = 1/(1+r)
    layer = outer_contrast(uniform, coverage, context)
    assert np.isnan(layer[r <= 80]).all()
    assert np.nanmax(abs(layer-.5)) < .005
    streamer = uniform*(1+.2*np.exp(-.5*(y/6)**2))
    enhanced = outer_contrast(streamer, coverage, context)
    assert enhanced[200, 350] > .8
    coverage[214:229, 342:358] = 0
    protected = outer_contrast(streamer, coverage, context)
    assert np.isnan(protected[220, 350])
    assert protected[200, 350] == .5
    streamer[coverage == 0] = 1e6
    np.testing.assert_array_equal(protected, outer_contrast(streamer, coverage, context))


@pytest.mark.parametrize('transform', [
    dict(matrix_yx=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    dict(shift_dy_dx=[0, 0]),
])
def test_context_requires_verified_master_and_lunar_coverage(tmp_path, transform):
    import hashlib
    import json
    import tifffile
    from astropy.io import fits
    from coronahdr.corona_filters import job_filter_context, check_filter_source
    destination = tmp_path/'outputs'
    destination.mkdir()
    master = destination/'test_aesthetic.tiff'
    tifffile.imwrite(master, np.ones((40, 40), dtype='f4'))
    root = tmp_path/'work'/'.coronahdr-jobs'/'test'
    result = root/'result'
    result.mkdir(parents=True)
    fits.PrimaryHDU(np.ones((40, 40), dtype='u1')).writeto(result/'coverage.fits')
    report = dict(reference=0, inputs=[dict(metadata=dict(lunar_disk=[20, 20, 5]))],
                  output=dict(origin_reference_yx=[0, 0]), accepted_indices=[0],
                  transformations=[dict(index=0, **transform)])
    (result/'report.json').write_text(json.dumps(report))
    job = dict(destination=str(destination), result=str(result),
               published_files={master.name: hashlib.sha256(master.read_bytes()).hexdigest()})
    (root/'job.json').write_text(json.dumps(job))
    context = job_filter_context(master, tmp_path/'work')
    assert context['moon'] == (20, 20, 5) and context['margin'] == 0
    check_filter_source(master, context)
    master.write_bytes(b'replaced')
    with pytest.raises(ValueError, match='changed'):
        check_filter_source(master, context)
    with pytest.raises(ValueError, match='unavailable'):
        job_filter_context(master, tmp_path/'work')


def test_published_filter_data_survives_job_cleanup(tmp_path):
    import json
    import shutil
    from astropy.io import fits
    from coronahdr.corona_filters import job_filter_context, image_filter_layers
    from coronahdr.desktop_jobs import publish_final_files
    result, destination = tmp_path/'result', tmp_path/'output'
    result.mkdir()
    destination.mkdir()
    y, x = np.indices((192, 192))
    image = ((1 + .1*np.sin(x/7))/(1 + np.hypot(x-96, y-96))).astype('f4')
    fits.PrimaryHDU(image).writeto(result/'master.fits')
    coverage = np.ones((192, 192), dtype='u1')
    coverage[:5] = 0
    fits.PrimaryHDU(coverage).writeto(result/'coverage.fits')
    report = dict(reference=0, inputs=[dict(metadata=dict(lunar_disk=[96, 96, 25]))],
                  output=dict(origin_reference_yx=[0, 0]), accepted_indices=[0],
                  transformations=[dict(index=0, matrix_yx=np.eye(3).tolist())])
    (result/'report.json').write_text(json.dumps(report))
    settings = destination/'test_settings.json'
    settings.write_text('{}')
    jobpath = tmp_path/'job.json'
    job = dict(result=str(result), destination=str(destination), hdr_mode='aesthetic',
               output_base_name='test', output_format='fits', settings_path=str(settings))
    publish_final_files(jobpath, job)
    shutil.rmtree(result)
    master = destination/'test_aesthetic.fits'
    context = job_filter_context(master)
    valid, _ = image_filter_layers(image, context, max_side=96)
    assert not valid[2, 80] and valid[20, 80] and not valid[96, 96]
    master.write_bytes(b'changed')
    with pytest.raises(ValueError):
        job_filter_context(master)


def test_approximate_context_requires_margin(tmp_path, monkeypatch):
    from astropy.io import fits
    from coronahdr.corona_filters import preview_filter_context
    from coronahdr._ael_filters import geometry
    image = tmp_path/'old.fits'
    fits.PrimaryHDU(np.ones((64, 64), dtype='f4')).writeto(image)
    monkeypatch.setattr(geometry, 'find_disc', lambda image: dict(xy=(32, 32), r=10))
    context = preview_filter_context(image)
    assert context['approximate'] and context['coverage'] is None and context['margin'] is None


def test_reduced_filter_converts_fits_byte_order_before_resizing(tmp_path):
    from astropy.io import fits
    from coronahdr.corona_filters import image_filter_layers
    y, x = np.indices((384, 384))
    radius = np.hypot(x-192, y-192)
    values = ((1+.1*np.sin(x/7)*np.cos(y/11))/(1+radius)*100000).astype('f4')
    image = np.repeat(values[..., None], 3, axis=-1)
    image[0, 0] = np.nan
    coverage = tmp_path/'coverage.fits'
    fits.PrimaryHDU(np.ones((384, 384), dtype='i2')).writeto(coverage)
    context = dict(coverage=str(coverage), count=1, moon=(192, 192, 50), sun=(192, 192, 50), margin=4)
    with np.errstate(over='raise', invalid='raise'):
        native_valid, native_layers = image_filter_layers(image, context, max_side=192)
        fits_valid, fits_layers = image_filter_layers(image.astype('>f4'), context, max_side=192)
    assert np.array_equal(native_valid, fits_valid)
    for (native, mode, _), (converted, fits_mode, _) in zip(native_layers, fits_layers):
        assert mode == fits_mode
        np.testing.assert_allclose(native, converted, equal_nan=True)


def test_lunar_transition_protects_edge_and_is_crop_consistent():
    from coronahdr.corona_filters import lunar_blend_transition
    context = dict(moon=(50., 50., 20.), margin=5.)
    whole = lunar_blend_transition(context, (110, 110))
    assert whole[50, 75] == 0
    assert 0 < whole[50, 79] < 1
    assert whole[50, 83] == 1
    np.testing.assert_array_equal(whole[30:60, 60:95], lunar_blend_transition(context, (30, 35), (30, 60)))
    base = np.ones((110, 110, 3), dtype='f8')*.800000031
    valid = np.ones((110, 110), dtype=bool)
    layers = [(np.full((110, 110), .25, dtype='f4'), 'multiply', .5)]
    filtered = blend_layers(base, valid, layers, 1., whole)
    assert np.array_equal(filtered[50, 75], base[50, 75])
    assert filtered[50, 75, 0] > filtered[50, 79, 0] > filtered[50, 83, 0]
    assert filtered[50, 83, 0] == pytest.approx(.5)


def test_filtered_cropped_export_matches_full_export_region(tmp_path):
    import tifffile
    from astropy.io import fits
    from coronahdr.display_export import analyze, export
    y, x = np.indices((192, 192))
    radius = np.hypot(x-96, y-96)
    image = np.repeat(((1+.1*np.sin(x/7)*np.cos(y/11))/(1+radius))[..., None], 3, axis=-1).astype('f4')
    image[radius < 25] = np.nan
    source = tmp_path/'source.tiff'
    tifffile.imwrite(source, image, photometric='rgb')
    coverage = tmp_path/'coverage.fits'
    fits.PrimaryHDU(np.ones((192, 192), dtype='u1')).writeto(coverage)
    options = dict(coverage=str(coverage), count=1, moon=(96, 96, 25), sun=(96, 96, 25), margin=4, strength=1.)
    levels = dict(exposure=0., black=0., white=1., midtones=.5, saturation=1.)
    full, cropped = tmp_path/'full.tiff', tmp_path/'cropped.tiff'
    crop = (50, 55, 90, 80)
    export(source, full, levels, None, False, analyze(source)['identity'], options)
    export(source, cropped, levels, None, False, analyze(source, crop)['identity'], options, crop)
    np.testing.assert_array_equal(tifffile.imread(cropped), tifffile.imread(full)[55:135, 50:140])
