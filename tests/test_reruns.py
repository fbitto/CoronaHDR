"""Reproducibility and resource limits for prepared reruns."""
from types import SimpleNamespace

import numpy as np
import pytest

from coronahdr import feather_cache, performance, raw, streaming
from coronahdr.io import read_frame
from coronahdr.aesthetic import feather_reliability


def test_resource_limits(monkeypatch):
    monkeypatch.setattr(performance.os, 'cpu_count', lambda: 10)
    for available, expected in [(None, 1), (100, 1), (500, 2), (2000, 4)]:
        monkeypatch.setattr(performance, 'available_memory', lambda: available)
        assert performance.workers_for('test', 20, 100, shared=100) == expected
    monkeypatch.setattr(performance.os, 'cpu_count', lambda: 2)
    assert performance.workers_for('test', 20, 100) == 1


def test_raw_reuse_is_scoped_and_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(performance, 'available_memory', lambda: 8192)
    path = tmp_path/'light.NEF'
    path.write_bytes(b'original')
    data = np.ones((8, 8))
    with raw.reuse_lights():
        raw.remember_light(path, data, {})
        assert raw.take_light(path)[0] is data
        assert raw.take_light(path) is None
        raw.remember_light(path, data, {})
        path.write_bytes(b'changed')
        with pytest.raises(ValueError, match='changed after lunar'):
            read_frame(path)
    assert raw.take_light(path) is None


def test_feather_cache_integrity(tmp_path, monkeypatch):
    weight = np.ones((45, 50))
    eligible = np.ones(weight.shape, bool)
    frame = SimpleNamespace(auxiliary=dict(soft_weight=weight), metadata={})

    def key(width=4, sigma=2, margin=0):
        return feather_cache.cache_path(tmp_path, frame, eligible, width, sigma, margin)

    path = key()
    assert path not in (key(width=8), key(sigma=0), key(margin=-2))
    weight[0, 0] = 0
    assert path != key()
    weight[0, 0] = 1
    eligible[1, 1] = False
    assert path != key()
    eligible[1, 1] = True
    assert key() == path
    expected = feather_reliability(weight, eligible, 4, 2).astype('f4')
    source = tmp_path/'new.npy'
    result = np.empty_like(expected)
    feather_reliability(weight, eligible, 4, 2, out=result)
    np.save(source, result)
    monkeypatch.setattr(feather_cache.shutil, 'disk_usage', lambda _: SimpleNamespace(free=0))
    assert not feather_cache.publish(source, path)
    monkeypatch.setattr(feather_cache.shutil, 'disk_usage', lambda _: SimpleNamespace(free=10 << 30))
    assert feather_cache.publish(source, path)
    saved = feather_cache.lookup(path, weight.shape)
    np.testing.assert_array_equal(saved, expected)
    saved._mmap.close()
    path.write_bytes(b'truncated')
    assert feather_cache.lookup(path, weight.shape) is None


@pytest.mark.parametrize('key,dtype', [('coverage', 'uint8'), ('weight', 'float32'), ('lunar', 'int32')])
def test_map_bytes(tmp_path, key, dtype):
    values = np.arange(53*71).reshape(53, 71).astype(float)
    if dtype == 'uint8':
        values %= 2
    streaming.export_map(tmp_path/'old.fits', values, dict(meaning=key, unit='1'), dtype)
    for start in range(0, 53, 16):
        streaming._write_map_band(tmp_path/'new.fits', key, values[start:start+16],
                                  values.shape, start, dtype == 'int32')
    assert (tmp_path/'new.fits').read_bytes() == (tmp_path/'old.fits').read_bytes()


def test_parallel_order_matches_serial(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    shape = (117, 55)
    frames = []
    for index in range(8):
        masks = {k: rng.random(shape) < .02 for k in ('low_signal', 'lunar', 'defective', 'saturation')}
        masks.update(coverage=np.ones(shape, bool), soft_weight=rng.random(shape))
        frames.append(streaming.CachedFrame(rng.normal(size=(*shape, 3)), dict(exposure_s=index+1), tmp_path, masks))
    shifts = rng.random((len(frames), 2))
    def run(count):
        monkeypatch.setattr(performance, 'workers_for', lambda *args, **kwargs: count)
        folder = tmp_path/str(count)
        work = folder/'work'
        work.mkdir(parents=True)
        master = streaming.accumulate_tiled(frames, shifts, (0, 0), shape, folder, work, 40)
        master._mmap.close()
        return {p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()}
    assert run(1) == run(4)


@pytest.mark.parametrize('wide', [False, True])
def test_sparse_mask_preserves_fits_bytes_and_padding(tmp_path, wide):
    values = np.zeros((127, 313), dtype=np.int32 if wide else np.uint8)
    values[44, 27] = 3
    expected = tmp_path/'expected.fits'
    actual = tmp_path/'actual.fits'
    streaming.export_map(expected, values, dict(meaning='coverage', unit='1'),
                         'int32' if wide else 'uint8')
    for start in range(0, len(values), 32):
        streaming._write_map_band(actual, 'coverage', values[start:start+32], values.shape, start, wide)
    assert actual.read_bytes() == expected.read_bytes()
