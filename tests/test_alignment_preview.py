"""Parity of the measured FFT peak and the main-viewport registration replay."""
import os
import json
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PySide6.QtWidgets import QApplication
from scipy.ndimage import gaussian_filter

from coronahdr.alignment_preview import make_publisher, read_pair
from coronahdr.desktop import CoronaWindow
from coronahdr.model import Frame
from coronahdr.registration import _coarse_shift
from coronahdr.registration_graph import solve_translations


def test_replay_preserves_registration_and_restores_hdr(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(42)
    texture = gaussian_filter(rng.uniform(100, 800, (128, 160)), 1.5)
    meta = dict(state='linear_mono', exposure_s=1., white_level=1000., low_signal=0.,
                black_level=64., black_subtracted=True, response_group='fixed', lunar_disk=None)
    frames = [Frame(a, meta.copy(), Path('memory')) for a in (texture, np.roll(texture, (3, -5), (0, 1)))]
    plain = solve_translations(frames, 0, 4, 100, geometry_photometry=True)
    monkeypatch.setenv('CORONAHDR_ALIGNMENT_DIR', str(tmp_path/'alignment'))
    publish = make_publisher({9: frames[0], 3: frames[1]}, [9, 3], 4)
    live = solve_translations(frames, 0, 4, 100, geometry_photometry=True, preview=publish)
    assert live[1:] == plain[1:]
    np.testing.assert_array_equal(live[0][1], plain[0][1])
    record = read_pair(next((tmp_path/'alignment').glob('*.json')))
    assert record['path'] == [3, 9]
    assert record['coarse'] == [-12, 20]
    assert record['scores'][32, 32] == record['scores'].max()
    frequency = record['frequency']
    assert frequency['spectra'].shape == frequency['phase'].shape == (2, 128, 160)
    dy, dx = np.asarray(record['coarse'], dtype=int)//record['factor']
    low_y, _, low_x, _ = frequency['bounds_yx']
    assert frequency['lag'][dy-low_y, dx-low_x] == frequency['lag'].max()
    from coronahdr.alignment_report import load_pairs
    offline = load_pairs(tmp_path/'alignment', 9)[0]
    assert len(offline['frequency']['images']) == 4
    json.dumps(offline, allow_nan=False)
    np.testing.assert_allclose(record['refined'], live[0][1])
    event = capsys.readouterr().out
    alignment_events = [line for line in event.splitlines() if line.startswith('CORONAHDR_ALIGNMENT ')]
    assert len(alignment_events) == 1
    assert alignment_events[0].startswith('CORONAHDR_ALIGNMENT pair-')
    app = QApplication.instance() or QApplication([])
    window = CoronaWindow()
    window.job_path = tmp_path/'job.json'
    window.show()
    window.process = SimpleNamespace(readAllStandardOutput=lambda: event.encode())
    window.read_process()
    window.process = None
    app.processEvents()
    view = window.alignment_view
    assert view.isVisible() and not window.hdr_preview.isVisible() and view.timer.isActive()
    assert view.frequency.isVisible()
    assert 'ΔX +20 px · ΔY -12 px' in view.frequency.calculation.text()
    view.pause()
    view.slider.setValue(0)
    before = view.overlay.image.copy()
    view.slider.setValue(view.slider.maximum())
    assert view.overlay.image != before
    window.show_preview(None)
    assert not view.isVisible() and window.hdr_preview.isVisible()
    monkeypatch.setattr('coronahdr.desktop.choose_directory', lambda *args: tmp_path/'alignment')
    window.open_alignment()
    assert view.isVisible() and view.frames.count() == 1
    assert view.pair['path'] == [3, 9]
    window.alignment_toggle.click()
    assert not view.timer.isActive()
    window.close()


def test_masked_fft_ties_preserve_solver_convention():
    image = np.zeros((32, 48))
    mask = np.ones_like(image, bool)
    preview = {}
    np.testing.assert_array_equal(_coarse_shift(image, image, mask, mask, preview),
                                  _coarse_shift(image, image, mask, mask, None))
    assert not preview


def test_older_alignment_record_keeps_two_panel_replay(tmp_path, monkeypatch):
    from coronahdr.desktop_alignment import AlignmentView
    import base64
    path = tmp_path/'pair-000001-000000-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.json'
    values = np.full((2,32,32),100,np.uint8)
    record = dict(path=[1,0],factor=4,step=4,shape=[32,32],images=base64.b64encode(values.tobytes()).decode(),
                  scores=np.eye(5).tolist(),coarse=[0.,0.],refined=[0.,0.],total=[0.,0.])
    path.write_text(json.dumps(record))
    app = QApplication.instance() or QApplication([])
    view = AlignmentView()
    view.show(); view.add_pair(path); app.processEvents()
    assert view.pair['path'] == [1,0]
    assert view.frequency.isHidden()
    assert not view.overlay.image.isNull()
    view.close()
