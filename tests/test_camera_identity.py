"""Automatic folder identity checks with synthetic EXIF only."""
import json

import numpy as np
import pytest

from coronahdr import canon, desktop_jobs


@pytest.mark.parametrize('serial', [None, '', ' \t\0', ' 00123 '])
def test_exif_body_serial_must_have_content(monkeypatch, serial):
    from coronahdr import raw
    exif = dict(Make='Canon', Model='Canon fixture', BodySerialNumber=serial)
    monkeypatch.setattr(raw, 'cr3_exif', lambda path: exif)
    metadata = raw.camera_exif('fixture.CR3')
    assert metadata['source_exif']['BodySerialNumber'] == serial
    if serial == ' 00123 ':
        assert metadata['sensor_id'] == 'Canon fixture serial 00123'
    else:
        assert 'sensor_id' not in metadata


@pytest.fixture(params=[
    ('Canon', 'Canon', 'Canon EOS fixture', 'CR2'),
    ('Canon', 'Canon', 'Canon EOS fixture', 'CR3'),
    ('Nikon', 'NIKON CORPORATION', 'NIKON fixture', 'NEF'),
    ('Nikon', 'NIKON', 'NIKON fixture', 'NRW'),
    ('Sony', 'SONY', 'ILCE-7CM2', 'ARW'),
], ids=lambda row: row[-1])
def camera(request, tmp_path, monkeypatch):
    family, make, model, suffix = request.param
    lights, work = tmp_path/'Lights', tmp_path/'work'
    lights.mkdir()
    work.mkdir()
    metadata = {}
    for name in (f'a.{suffix}', f'b.{suffix.lower()}'):
        path = lights/name
        path.write_bytes(b'fixture')
        metadata[path] = dict(source_exif=dict(Make=make, Model=model),
                              iso=100., aperture=8., focal_length_mm=500., exposure_s=.1)
    monkeypatch.setattr(canon, 'camera_exif', lambda path: metadata[path].copy())
    monkeypatch.setattr(canon, 'decode_raw', lambda path: (np.zeros((64, 64)), {}))
    monkeypatch.setattr(canon, 'lunar_disk', lambda data: ([32., 32., 10.], .1))
    return family, {'light': lights}, work, metadata


def test_folder_identity_is_local_to_recipe(camera, tmp_path, monkeypatch):
    family, folders, work, _ = camera
    monkeypatch.setattr('coronahdr.work_paths.work_exclusion_root', lambda artifacts=None: work)
    path, job = desktop_jobs.create_folder_job(folders, temporary=work, destination=tmp_path/'out')
    assert json.loads(path.read_text())['camera_family'] == family
    recipe = canon.canon_recipe(folders, work, job['camera_family'])
    assert 'unverified' in recipe['camera_identity_warning']
    a, b = [item['overrides'] for item in recipe['frames']]
    assert a['sensor_id'] == b['sensor_id'] == json.loads(a['response_group'])['sensor_id']
    assert a['sensor_id'] != canon.canon_recipe(folders, work, family)['frames'][0]['overrides']['sensor_id']
    (folders['light']/('other.ARW' if family == 'Canon' else 'other.CR3')).touch()
    with pytest.raises(ValueError, match='single'):
        desktop_jobs.create_folder_job(folders, temporary=work, destination=tmp_path/'mixed')


def test_serial_and_conflicts(camera):
    family, folders, work, metadata = camera
    first, second = metadata.values()
    model = first['source_exif']['Model']
    first['sensor_id'] = f'{model} serial 1'
    with pytest.raises(ValueError, match='serials'):
        canon.canon_recipe(folders, work, family)
    second['sensor_id'] = f'{model} serial 2'
    with pytest.raises(ValueError, match='serials'):
        canon.canon_recipe(folders, work, family)
    second['sensor_id'] = first['sensor_id']
    recipe = canon.canon_recipe(folders, work, family)
    assert 'camera_identity_warning' not in recipe
    overrides = recipe['frames'][0]['overrides']
    assert 'sensor_id' not in overrides
    assert json.loads(overrides['response_group'])['sensor_id'] == first['sensor_id']


def test_model_and_settings_required(camera):
    family, folders, work, metadata = camera
    first, second = metadata.values()
    second['source_exif']['Model'] = 'Other'
    with pytest.raises(ValueError, match='models'):
        canon.canon_recipe(folders, work, family)
    second['source_exif']['Model'] = ''
    with pytest.raises(ValueError, match='make and model'):
        canon.canon_recipe(folders, work, family)
    second['source_exif'] = dict(first['source_exif'], Make='Other')
    with pytest.raises(ValueError, match='camera make'):
        canon.canon_recipe(folders, work, family)
    second['source_exif'] = first['source_exif'].copy()
    second['iso'] = 200
    with pytest.raises(ValueError, match=f'Incompatible {family} light'):
        canon.canon_recipe(folders, work, family)


def test_unverified_calibration_requires_confirmation(camera, tmp_path, monkeypatch):
    family, folders, work, metadata = camera
    folders['bias'] = tmp_path/'bias'
    folders['bias'].mkdir()
    first = next(iter(metadata))
    bias = folders['bias']/f'bias{first.suffix}'
    bias.touch()
    metadata[bias] = metadata[first].copy()
    monkeypatch.delenv('CORONAHDR_INTERACTIVE', raising=False)
    with pytest.raises(ValueError, match='same-camera confirmation'):
        canon.canon_recipe(folders, work, family)
    monkeypatch.setattr('coronahdr.decisions.ask', lambda message, choices, default: 'Confirm same camera')
    recipe = canon.canon_recipe(folders, work, family)
    assert 'User confirmed' in recipe['camera_identity_warning']
    assert recipe['calibration']['bias'][0]['overrides']['sensor_id'] == recipe['frames'][0]['overrides']['sensor_id']
    metadata[bias]['sensor_id'] = 'different body'
    with pytest.raises(ValueError, match='serials'):
        canon.canon_recipe(folders, work, family)
