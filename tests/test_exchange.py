"""A prominence visible in just one frame must survive the entire handoff."""
import json

import numpy as np
import pytest

from coronahdr.corona_filters import preview_filter_context, image_filter_layers, lunar_blend_transition
from coronahdr.crop_export import save_crop
from coronahdr.desktop_jobs import publish_final_files
from coronahdr.display_export import source_image
from coronahdr.exchange import digest, export_eip, gap_fit, portable_context, relative_times, unpack
from coronahdr.io import write_image
from coronahdr.streaming import CachedFrame, accumulate_tiled


def test_elapsed_times_use_camera_clock_and_preserve_frame_order():
    def frame(stamp, zone):
        return dict(metadata=dict(source_exif=dict(DateTimeOriginal=stamp, OffsetTimeOriginal=zone)))
    report = dict(inputs=[frame('2026:08:12 20:30:10', '+02:00'),
                          frame('2026:08:12 19:29:50', '+01:00'), frame('unknown', '')])
    frames = [dict(index=i) for i in range(3)]
    relative_times(report, frames)
    assert [f.get('exif_elapsed_s') for f in frames] == [20, 0, None]
    report['inputs'][1]['metadata']['source_exif'].pop('OffsetTimeOriginal')
    frames = [dict(index=i) for i in range(3)]
    relative_times(report, frames)
    assert all('exif_elapsed_s' not in f for f in frames)


def moving_moon(root):
    root.mkdir()
    work = root/'work'
    work.mkdir()
    y, x = np.indices((193, 201))
    frames = []
    for i, cx in enumerate((96, 104)):
        moon = (x-cx)**2+(y-96)**2 <= 36**2
        data = np.repeat((1+.1*np.sin(x/6))[..., None], 3, axis=2)
        data[96, 136 if i == 0 else 64] = [9, 2, 1]
        data[moon] = 0
        masks = {key: np.zeros(x.shape, bool) for key in ('low_signal', 'saturation', 'defective')}
        masks.update(coverage=np.ones(x.shape, bool), lunar=moon, soft_weight=np.ones(x.shape))
        masks['saturation'][97, 136] = True
        frames.append(CachedFrame(data, dict(exposure_s=1, lunar_disk=[cx, 96, 36]), root, masks))
    master = accumulate_tiled(frames, [np.eye(3)]*2, (0, 0), x.shape, root, work, 48)
    metadata = dict(reference=0, origin_reference_yx=[0, 0], shape_yx=list(x.shape), lunar_margin_px=0, channel_order='RGB')
    for ext in ('fits', 'tiff'):
        write_image(root/f'master.{ext}', master, metadata)
    report = dict(inputs=[dict(metadata=f.metadata) for f in frames], reference=0, accepted_indices=[0, 1],
                  output=metadata, transformations=[dict(index=i, shift_dy_dx=[0, 0]) for i in range(2)])
    (root/'report.json').write_text(json.dumps(report))


def test_prominences_from_opposite_ends_of_totality(tmp_path):
    result, output = tmp_path/'result', tmp_path/'output'
    moving_moon(result)
    output.mkdir()
    settings = output/'test_settings.json'
    settings.write_text('{"settings":{"lunar_margin":0}}')
    job = dict(result=str(result), destination=str(output), hdr_mode='scientific',
               output_base_name='test', output_format='both', settings_path=str(settings))
    publish_final_files(tmp_path/'job.json', job)
    result.rename(tmp_path/'offline')
    for ext in ('fits', 'tiff'):
        path = output/f'test_scientific.{ext}'
        saved, margin = portable_context(path, digest(path))
        assert margin == 0 and saved['margin'] == 8
        limb = saved['limb']
        assert limb['track'] == [[0, 96, 96, 36], [1, 104, 96, 36]]
        assert limb['single_pixels'] == limb['swept_pixels'] > 0
        swept = unpack(limb['swept_bits'], saved['coverage_shape'])
        saturated = unpack(limb['unresolved_saturation_bits'], saved['coverage_shape'])
        assert saturated[97, 136] and not saturated[96, 136]
        assert not swept[96, 100] and not swept[97, 136]
        for frame, col in zip(limb['frames'], [136, 64]):
            used = np.zeros_like(swept)
            used[swept] = unpack(frame['used_bits'], (1, limb['swept_pixels']))[0]
            assert used[96, col] and not used[96, 200-col]
        context = preview_filter_context(path)
        context['boundary'] = 'contour'
        assert context['fit']['ellipse'] == limb['fit']['ellipse']
        with source_image(path) as image:
            assert np.isnan(image[96, 100]).all() and np.isnan(image[97, 136]).all()
            np.testing.assert_array_equal(image[96, [64, 136]], [[9, 2, 1]]*2)
            diagnostics = {}
            valid, _ = image_filter_layers(image, context, max_side=128, diagnostics=diagnostics)
            assert not valid[swept].any()
            np.testing.assert_array_equal(diagnostics['mask'], swept)
    crop = output/'small_scientific.fits'
    save_crop(path, [crop], (10, 10, 170, 170))
    saved, _ = portable_context(crop, digest(crop))
    assert saved['limb']['track'][1] == [1, 94, 86, 36]
    np.testing.assert_array_equal(unpack(saved['limb']['swept_bits'], [170, 170]), swept[10:180, 10:180])
    copy = output/'portable_scientific.fits'
    export_eip(crop, copy)
    assert digest(copy) == digest(crop)
    assert portable_context(copy, digest(copy))[0] == saved
    with pytest.raises(FileExistsError):
        export_eip(crop, copy)
    review = dict(sun=[91, 87, 30], moon=saved['moon'], boundary='ellipse',
                  ellipse=[90, 86, 34, 30, 45], margin=8)
    revised = output/'review_scientific.fits'
    export_eip(copy, revised, review)
    child = output/'child_scientific.tiff'
    save_crop(revised, [child], (5, 6, 148, 143))
    child_context, _ = portable_context(child, digest(child))
    assert child_context['sun'] == [86, 81, 30]
    assert child_context['limb']['review']['ellipse'] == [85, 80, 34, 30, 45]
    assert child_context['limb']['solar_source'] == 'manual'
    assert unpack(child_context['limb']['unresolved_saturation_bits'], [143, 148])[81, 121]


def test_retained_job_and_sidecar_collision(tmp_path):
    moving_moon(tmp_path/'stack')
    source = tmp_path/'stack'/'master.fits'
    dest = tmp_path/'safe_scientific.fits'
    sidecar = tmp_path/'safe_settings.json'
    sidecar.write_text('existing')
    with pytest.raises(FileExistsError):
        export_eip(source, dest)
    assert sidecar.read_text() == 'existing' and not dest.exists()
    with pytest.raises(ValueError, match='suffix'):
        export_eip(source, tmp_path/'wrong_aesthetic.fits')


def test_rotated_gap_and_clipped_limb():
    y, x = np.indices((201, 201))
    data = np.zeros(x.shape)
    data[((x+y-200)/70)**2+((x-y)/54)**2 < .5] = np.nan
    fit = gap_fit(data, [100, 100, 32])
    np.testing.assert_allclose(fit['ellipse'], [100, 100, 35, 27, 45], atol=1)
    assert not gap_fit(data[:, 90:], [10, 100, 32])
    context = dict(moon=[100, 100, 32], boundary='ellipse', ellipse=fit['ellipse'], margin=20)
    transition = lunar_blend_transition(context, x.shape)
    assert transition[122, 122] == 0 < transition[122, 78]
    np.testing.assert_array_equal(transition[20:40, 30:70], lunar_blend_transition(context, (20, 40), (20, 30)))


def test_highlight_export_uses_stack_settings_and_aesthetic_suffix(tmp_path):
    from coronahdr.corona_filters import job_filter_context
    from coronahdr.desktop_previews import HDRPreview
    from coronahdr.exchange import portable_text
    source = tmp_path/'stack_aesthetic_highlights.fits'
    source.write_bytes(b'corrected')
    assert HDRPreview.product_mode(None, source) == 'aesthetic'
    record = dict(sha256=digest(source), context=dict(coverage_bits='data', coverage_shape=[16,16],
                  moon=[8,8,3], sun=[8,8,3], margin=1.5))
    (tmp_path/'stack_settings.json').write_text(portable_text({source.name: record}, 0))
    assert job_filter_context(source)['margin'] == 1.5
    dest = tmp_path/'stack_highlights_EIP_aesthetic.fits'
    export_eip(source, dest)
    assert digest(dest) == digest(source)
    assert portable_context(dest, digest(dest)) == (record['context'], 0)
