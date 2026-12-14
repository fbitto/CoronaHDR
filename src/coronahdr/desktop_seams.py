"""Read-only, native-resolution inspection of frame transitions."""
import numpy as np
from astropy.io import fits
from PySide6.QtCore import QObject, QRunnable, Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout

from .quality import seam_metrics, stack_inputs
from .desktop_style import scroll_tooltips


def seam_images(folder):
    _, weights, green, disk = stack_inputs(folder)
    if green is None:
        green = fits.getdata(folder/'master.fits', memmap=True)[1]
    h, w = weights[0].shape
    if green.shape != (h, w):
        raise ValueError('Master and weight dimensions disagree')
    turnover = np.zeros((h, w), np.uint8)
    stats = seam_metrics(weights, green=green, disk=disk, turnover=turnover)
    if not stats['pairs']:
        raise ValueError('No adjacent supported samples')
    sample = green[::max(1,h//800), ::max(1,w//800)]
    valid = sample[np.isfinite(sample)]
    high = max(1e-6, float(np.percentile(valid, 99.8))) if valid.size else 1
    base = np.empty((h, w), np.uint8)
    for y in range(0, h, 128):
        v = green[y:y+128].astype(float)
        display = np.arcsinh(np.clip(v/high, 0, 1)*100)/np.arcsinh(100)
        base[y:y+128] = np.where(np.isfinite(v), display*255, 0)
    original = QImage(base.data, w, h, base.strides[0], QImage.Format.Format_Grayscale8).copy()
    rgb = np.repeat(base[..., None], 3, axis=2)
    for y in range(0, h, 128):
        # A square-root scale keeps partial transitions visible.
        strength = np.sqrt(turnover[y:y+128].astype(float)/255)[..., None]
        tile = rgb[y:y+128]
        tile[:] = tile*(1-strength) + strength*[255, 80, 0]
    overlay = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
    return original, overlay, stats


class SeamSignals(QObject):
    finished = Signal(object, object)


class SeamTask(QRunnable):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.signals = SeamSignals()

    def run(self):
        try:
            self.signals.finished.emit(seam_images(self.folder), None)
        except Exception as error:
            self.signals.finished.emit(None, str(error))


class SeamDialog(QDialog):
    def __init__(self, parent, images):
        super().__init__(parent)
        self.setProperty('coronahdr_tooltips', True)
        self.original, self.overlay, stats = images
        self.point = stats['peak_from']
        self.setWindowTitle('Inspect exposure seams')
        self.resize(self.screen().availableGeometry().size() * .82)
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.show_overlay = QPushButton('Orange overlay')
        self.show_overlay.setToolTip('Stronger orange marks larger changes in the blend of frames between adjacent pixels. Switch it off to check whether a brightness edge is visible underneath.')
        self.show_overlay.setCheckable(True)
        self.show_overlay.setChecked(True)
        self.native = QPushButton('Actual pixels')
        self.native.setToolTip('Switch between the fitted view and native resolution. Use the scrollbars to inspect neighboring pixels at full size.')
        self.native.setCheckable(True)
        peak = QPushButton('Peak share change')
        peak.setToolTip('Jump to the largest change in frame contributions at native resolution. A large change alone does not establish a visible seam.')
        for button in (self.show_overlay, self.native, peak):
            controls.addWidget(button)
        self.area = QScrollArea()
        self.area.setToolTip('Inspect the stretched green channel. The overlay and zoom affect this inspection only.')
        scroll_tooltips(self.area, 'the native-resolution green channel')
        self.area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label = QLabel()
        self.label.setToolTip(self.area.toolTip())
        self.area.setWidget(self.label)
        layout.addWidget(self.area, 1)
        p = self.point
        text = (f"Peak share change {stats['maximum']:.1%} at x {p['x']}, y {p['y']} toward {p['neighbor']}. "
                "Orange marks changing frame contributions. Toggle it off to inspect the green channel.")
        limb = stats.get('limb')
        if limb and limb['pairs']:
            change = limb['peak_green']
            brightness = QPushButton('Peak limb brightness change')
            brightness.setToolTip('Jump to the largest absolute green-channel difference between neighboring supported pixels near the lunar limb. Compare it with the orange overlay.')
            controls.addWidget(brightness)
            brightness.clicked.connect(lambda: self.focus_point(change))
            text += (f"  Limb 99th percentiles over {limb['pairs']:,} pairs: "
                     f"share change {limb['share_turnover_p99']:.1%}, "
                     f"absolute green difference {limb['green_abs_difference_p99']:,.1f}. "
                     f"Largest green difference {change['difference']:,.1f} at x {change['x']}, "
                     f"y {change['y']} ({change['share_change']:.1%} share change).")
        legend = QLabel(text)
        legend.setToolTip('The peak is the largest measured change. The 99th percentile is the value at or below which about 99% of measured pairs fall.')
        legend.setWordWrap(True)
        layout.addWidget(legend)
        self.show_overlay.toggled.connect(self.render_view)
        self.native.toggled.connect(self.render_view)
        peak.clicked.connect(self.go_to_peak)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.render_view()

    def render_view(self):
        image = self.overlay if self.show_overlay.isChecked() else self.original
        if not self.native.isChecked():
            image = image.scaled(self.area.viewport().size(), Qt.AspectRatioMode.KeepAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
        self.label.setPixmap(QPixmap.fromImage(image))
        self.label.resize(image.size())

    def go_to_peak(self):
        self.focus_point(self.point)

    def focus_point(self, point):
        self.native.setChecked(True)
        for bar, axis in ((self.area.horizontalScrollBar(), 'x'), (self.area.verticalScrollBar(), 'y')):
            bar.setValue(point[axis] - bar.pageStep()//2)
