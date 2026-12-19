"""Inspection-only display and nonlinear export of an HDR master."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from astropy.io import fits
from PySide6.QtCore import QObject, QPoint, QRect, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QFileDialog, QProgressBar, QSlider, QVBoxLayout, QWidget, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QSpinBox, QToolButton, QSizePolicy)
from .profiling import operation
from .desktop_style import label_tooltips, scroll_tooltips
from .desktop_paths import ask_choice


@operation('Display stretch')
def hdr_display(data, high, gains, levels):
    """Apply the same inspection-only tone curve to preview and export samples."""
    valid = np.isfinite(data).all(axis=-1)
    values = np.maximum(data, 0., dtype=np.float64)
    values[~valid] = 0.
    exposure = 2.**levels['exposure']
    values *= np.asarray(gains)
    values *= exposure
    values /= high/100
    np.arcsinh(values, out=values)
    values /= np.arcsinh(100.)
    values -= levels['black']
    values /= levels['white']-levels['black']
    np.clip(values, 0., 1., out=values)
    values **= np.log(.5)/np.log(levels['midtones'])
    luminance = values @ np.array([.299, .587, .114])
    values -= luminance[..., None]
    values *= levels['saturation']
    values += luminance[..., None]
    return np.clip(values, 0., 1., out=values), valid


def _write_rgb(target, display, valid):
    target[:] = np.rint(np.clip(display, 0, 1)*255).astype(np.uint8)
    target[~valid] = 48


def _rgb_buffer(width, height):
    """Write directly into Qt-owned storage, including padding on odd widths."""
    image = QImage(width, height, QImage.Format.Format_RGB888)
    if image.isNull():
        raise MemoryError('Insufficient memory for the native preview')
    return image, np.ndarray((height, width, 3), dtype=np.uint8, buffer=image.bits(),
                             strides=(image.bytesPerLine(), 3, 1))


@operation('Preview render')
def render_preview(path, stretch=0, gains=None, levels=None, filter_config=None, *, diagnostics=None, mask_only=False):
    """Render native samples without modifying the FITS/TIFF source."""
    path = Path(path)
    if filter_config:
        from .corona_filters import check_filter_source
        check_filter_source(path, filter_config)
    hdus = None
    try:
        if path.suffix.lower() in ('.fits', '.fit', '.fts'):
            hdus = fits.open(path, memmap=True)
            try:
                hdu = next(h for h in hdus if h.data is not None and h.data.ndim >= 2)
            except ValueError as error:
                if 'memory-mapped' not in str(error):
                    raise
                hdus.close()
                hdus = fits.open(path, memmap=False)
                hdu = next(h for h in hdus if h.data is not None and h.data.ndim >= 2)
            array = hdu.data
            try:
                metadata = json.loads(hdu.header.get('CHDRMETA', '{}'))
            except (TypeError, ValueError):
                metadata = {}
            if not isinstance(metadata, dict):
                metadata = {}
            if array.ndim == 3 and array.shape[0] == 3:
                array = np.moveaxis(array, 0, -1)
        else:
            with tifffile.TiffFile(path) as tif:
                try:
                    description = json.loads(tif.pages[0].description or '{}')
                    metadata = description.get('coronahdr', {}) if isinstance(description, dict) else {}
                    if not isinstance(metadata, dict):
                        metadata = {}
                except (TypeError, ValueError):
                    metadata = {}
            try:
                array = tifffile.memmap(path, mode='r')
            except ValueError:
                array = tifffile.imread(path)
        if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[-1] != 3):
            raise ValueError('Preview requires mono or RGB image data')
        height, width = array.shape[:2]
        sample = np.asarray(array[::10, ::10], dtype=np.float64)
        if sample.ndim == 2:
            sample = np.repeat(sample[..., None], 3, axis=-1)
        good = np.isfinite(sample).all(axis=-1)
        if not good.any():
            raise ValueError('Image has no finite sampled observations')
        derived = None
        if array.ndim == 3:
            maximum = -np.inf
            for start in range(0, height, 128):
                block = np.asarray(array[start:start+128], dtype=np.float64)
                finite = np.isfinite(block).all(axis=-1)
                maximum = max(maximum, float(np.max(block, where=finite[..., None], initial=-np.inf)))
            white = maximum * (1 + 1e-6)
            selected = sample[good & (sample > 0).all(axis=-1) & (sample < white).all(axis=-1)] if white > 0 else np.empty((0, 3))
            if len(selected) >= 2:
                span = np.diff(np.percentile(selected, [1, 99], axis=0), axis=0)[0]
                if np.all(span > np.finfo(float).eps):
                    derived = (span.max()/span).tolist()
        effective = np.asarray(gains if gains is not None else (1., 1., 1.))
        sampled = sample[good]*effective
        high = max(float(np.percentile(sampled, 99.8)), 1e-6)
        soft = high/100 * 2**(-stretch/10)
        filter_data = None
        if filter_config:
            from .corona_filters import image_filter_layers
            filter_data = image_filter_layers(array, filter_config, max_side=1000,
                                              diagnostics=diagnostics, mask_only=mask_only)
        image, rgb = _rgb_buffer(width, height)
        if filter_data and diagnostics is not None and not mask_only:
            diagnostics['unfiltered'], plain_rgb = _rgb_buffer(width, height)
        for start in range(0, height, 128):
            data = np.asarray(array[start:start+128], dtype=np.float64)
            if data.ndim == 2:
                data = np.repeat(data[..., None], 3, axis=-1)
            valid = np.isfinite(data).all(axis=-1)
            if levels is not None:
                display, valid = hdr_display(data, high, effective, levels)
            else:
                display = np.arcsinh(np.maximum(np.nan_to_num(data), 0)*effective/soft)/np.arcsinh(high/soft)
            if filter_data:
                from .corona_filters import blend_layers, lunar_blend_transition
                mask, layers = filter_data
                rows = slice(start, start+len(data))
                if diagnostics is not None and not mask_only:
                    _write_rgb(plain_rgb[rows], display, valid)
                transition = lunar_blend_transition(filter_config, valid.shape, (start, 0))
                display = blend_layers(display, mask[rows] & valid, [(a[rows], mode, opacity) for a, mode, opacity in layers], filter_config['strength'], transition)
            _write_rgb(rgb[start:start+len(data)], display, valid)
        geometry = (tuple(metadata['origin_reference_yx']), metadata['reference']) if 'origin_reference_yx' in metadata and 'reference' in metadata else None
        return image, (height, width), geometry, derived
    finally:
        if hdus is not None:
            hdus.close()


def _file_identity(path):
    try:
        stat = Path(path).stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
    except OSError:
        return None


@dataclass(eq=False)
class _Comparison:
    context: dict
    levels: dict
    gains: list | None
    strength: int
    outer: bool
    filtered: QImage
    plain: QImage


class PreviewSignals(QObject):
    done = Signal(object, object, object)


class PreviewTask(QRunnable):
    def __init__(self, role, path, stretch, gains, generation, levels=None, filter_config=None, mask_only=False):
        super().__init__()
        self.setAutoDelete(False)
        self.role, self.path, self.stretch, self.gains, self.generation = role, path, stretch, gains, generation
        self.levels = levels
        self.filter_config = filter_config
        self.mask_only = mask_only
        self.filter_diagnostics = {}
        self.file_identity = _file_identity(path)
        self.signals = PreviewSignals()

    def run(self):
        try:
            result = render_preview(self.path, self.stretch, self.gains, self.levels, self.filter_config,
                                    diagnostics=self.filter_diagnostics, mask_only=self.mask_only) if self.filter_config else render_preview(self.path, self.stretch, self.gains, self.levels)
            mask = self.filter_diagnostics.pop('mask', None)
            if mask is not None:
                pixels = mask.astype(np.uint8)
                height, width = pixels.shape
                overlay = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_Indexed8).copy()
                overlay.setColorTable([0, QColor(255, 116, 72, 185).rgba()])
                self.filter_diagnostics['overlay'] = overlay
            error = None
        except Exception as exception:
            result, error = None, str(exception)
        try:
            self.signals.done.emit(self, result, error)
        except RuntimeError:
            # The preview may finish after its window has closed.
            pass


class ExportTask(QRunnable):
    def __init__(self, function, *args):
        super().__init__()
        self.setAutoDelete(False)
        self.function, self.args = function, args
        self.signals = PreviewSignals()

    def run(self):
        try:
            result, error = self.function(*self.args), None
        except Exception as exception:
            result, error = None, str(exception)
        try:
            self.signals.done.emit(self, result, error)
        except RuntimeError:
            # Filter setup can outlive a closed window.
            pass


class ImageCanvas(QLabel):
    cropSelected = Signal(object)

    def __init__(self, scroll_area=None):
        super().__init__('Waiting for image')
        self.scroll_area = scroll_area
        self.pan_enabled = False
        self.pan_start = None
        self.image = None
        self.overlay = None
        self.selecting_crop = False
        self.drag_start = None
        self.drag_end = None
        self.selection_rect = None

    def set_image(self, image, zoom, overlay=None):
        self.image = image
        self.overlay = overlay
        self.resize(max(1, round(image.width()*zoom)), max(1, round(image.height()*zoom)))
        self.update()

    def clear_image(self, text):
        self.image = None
        self.setText(text)
        self.update()

    def paintEvent(self, event):
        if self.image is None:
            return super().paintEvent(event)
        painter = QPainter(self)
        painter.drawImage(self.rect(), self.image)
        if self.overlay is not None:
            painter.drawImage(self.rect(), self.overlay)
        if self.selecting_crop:
            painter.setPen(QPen(QColor('#ffb000'), 2, Qt.PenStyle.DashLine))
            if self.drag_start is not None and self.drag_end is not None:
                painter.drawRect(QRect(self.drag_start, self.drag_end).normalized())
            elif self.selection_rect:
                x, y, width, height = self.selection_rect
                painter.drawRect(QRect(round(x*self.width()/self.image.width()), round(y*self.height()/self.image.height()),
                                       round(width*self.width()/self.image.width()), round(height*self.height()/self.image.height())))

    def mousePressEvent(self, event):
        if self.selecting_crop and self.image is not None and event.button() == Qt.MouseButton.LeftButton:
            point = event.position().toPoint()
            self.drag_start = point
            if self.selection_rect:
                x, y, width, height = self.selection_rect
                left, top = round(x*self.width()/self.image.width()), round(y*self.height()/self.image.height())
                right, bottom = round((x+width)*self.width()/self.image.width()), round((y+height)*self.height()/self.image.height())
                for corner, opposite in ((QPoint(left, top), QPoint(right, bottom)), (QPoint(right, top), QPoint(left, bottom)),
                                         (QPoint(left, bottom), QPoint(right, top)), (QPoint(right, bottom), QPoint(left, top))):
                    if (point-corner).manhattanLength() <= 14:
                        self.drag_start = opposite
                        break
            self.drag_end = point
            self.update()
        elif (self.pan_enabled and self.image is not None and self.scroll_area is not None
              and event.button() == Qt.MouseButton.LeftButton):
            self.pan_start = (event.globalPosition().toPoint(),
                              self.scroll_area.horizontalScrollBar().value(),
                              self.scroll_area.verticalScrollBar().value())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.selecting_crop and self.drag_start is not None:
            self.drag_end = event.position().toPoint()
            self.update()
        elif self.pan_start is not None and self.scroll_area is not None:
            origin, horizontal, vertical = self.pan_start
            delta = event.globalPosition().toPoint() - origin
            self.scroll_area.horizontalScrollBar().setValue(horizontal-delta.x())
            self.scroll_area.verticalScrollBar().setValue(vertical-delta.y())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.selecting_crop and self.drag_start is not None and event.button() == Qt.MouseButton.LeftButton:
            rect = QRect(self.drag_start, event.position().toPoint()).normalized()
            x0 = max(0, min(self.image.width()-1, int(rect.left()*self.image.width()/self.width())))
            y0 = max(0, min(self.image.height()-1, int(rect.top()*self.image.height()/self.height())))
            x1 = max(x0+1, min(self.image.width(), round((rect.right()+1)*self.image.width()/self.width())))
            y1 = max(y0+1, min(self.image.height(), round((rect.bottom()+1)*self.image.height()/self.height())))
            self.cropSelected.emit((x0, y0, x1-x0, y1-y0))
            self.drag_end = event.position().toPoint()
            self.drag_start = None
            self.update()
        elif self.pan_start is not None and event.button() == Qt.MouseButton.LeftButton:
            self.pan_start = None
            self.unsetCursor()
            event.accept()
        else:
            super().mouseReleaseEvent(event)


class HDRPreview(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.paths = {'corona': None}
        self.images, self.geometry, self.tasks = {}, {}, set()
        self.comparison = None
        self.generations = {'corona': 0}
        self.gains = None
        self.neutral_error = None
        self.zoom = 'fit'
        self.rendered_zoom = None
        self.syncing = False
        self.export_tasks = set()
        self.export_directory = None
        self.export_base = 'CoronaHDR'
        self.filter_context = None
        self.filter_diagnostics = {}
        self.filter_temporary = None
        self.filter_setup_tasks = set()
        self.filter_setup_generation = 0
        self.crop = None
        self.preview_identity = None
        layout = QVBoxLayout(self)
        self.activity = QWidget()
        activity_layout = QHBoxLayout(self.activity)
        activity_layout.setContentsMargins(0, 0, 0, 0)
        self.activity_label = QLabel()
        self.activity_label.setToolTip('Lists the HDR preview and export operations in progress.')
        activity_layout.addWidget(self.activity_label)
        progress = QProgressBar()
        progress.setRange(0, 0)
        progress.setAccessibleName('HDR preview and export activity')
        progress.setToolTip('Animates while an HDR preview or export operation is running.')
        activity_layout.addWidget(progress, 1)
        activity_policy = self.activity.sizePolicy()
        activity_policy.setRetainSizeWhenHidden(True)
        self.activity.setSizePolicy(activity_policy)
        self.activity.hide()
        def section(title):
            toggle = QToolButton()
            toggle.setText(title.upper())
            toggle.setProperty('sectionHeader', True)
            toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            toggle.setToolTip(f'Show or hide {title.lower()} controls.')
            toggle.setCheckable(True)
            toggle.setArrowType(Qt.ArrowType.RightArrow)
            toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            body = QWidget()
            body_layout = QVBoxLayout(body)
            body_layout.setContentsMargins(4, 0, 4, 4)
            body_layout.setSpacing(4)
            body.hide()
            toggle.toggled.connect(body.setVisible)
            toggle.toggled.connect(lambda checked: toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow))
            return toggle, body, body_layout
        stretch_toggle, stretch_body, stretch_layout = section('Stretch')
        color_toggle, color_body, color_layout = section('Color')
        filter_toggle, filter_body, filter_layout = section('AEL corona filters')
        crop_toggle, crop_body, crop_layout = section('Crop')
        self.preview_sections = dict(stretch=stretch_toggle, color=color_toggle, filters=filter_toggle, crop=crop_toggle)
        controls = QHBoxLayout()
        view_label = QLabel('View:')
        view_label.setToolTip('Preview magnification: Fit, 50%, 100% or 200% of native pixels.')
        controls.addWidget(view_label)
        self.zoom_group = QButtonGroup(self)
        self.zoom_group.setExclusive(True)
        self.zoom_buttons = {}
        for label, mode in [('Fit', 'fit'), ('50%', .5), ('100%', 1.), ('200%', 2.)]:
            button = QPushButton(label)
            button.setCheckable(True)
            button.setProperty('zoomOption', True)
            self.zoom_group.addButton(button)
            self.zoom_buttons[mode] = button
            button.setChecked(mode == 'fit')
            button.setToolTip({
                'fit': 'Fit the whole image or applied crop in the preview. Enabled corona filters are visible.',
                .5: 'Show the image at half size with enabled corona filters. Drag to pan if it extends beyond the window.',
                1.: 'Inspect native pixels with enabled corona filters.',
                2.: 'Double the native view to inspect edges and gaps. Enabled corona filters remain visible.'}[mode])
            button.clicked.connect(lambda checked=False, value=mode: self.set_zoom(value))
            button.setMaximumWidth(75)
            controls.addWidget(button)
        self.neutral = QCheckBox('Color neutralization')
        self.neutral.setToolTip('Balance RGB using the corona as a neutral reference. Turn off to compare prominence colors. Affects the preview and stretched image only.')
        self.neutral.toggled.connect(self.refresh)
        controls.addStretch()
        layout.addLayout(controls)
        color_layout.addWidget(self.neutral)
        label_width = max(QLabel(text).fontMetrics().horizontalAdvance(text) for text in ('Exposure (EV)', 'Black point', 'White point', 'Midtones', 'Saturation', 'AEL corona filters')) + 24
        value_width = QLabel('-10.00').fontMetrics().horizontalAdvance('-10.00') + 8
        self.adjustment_labels = {}
        filter_row = QHBoxLayout()
        self.filter_checkbox = QCheckBox('AEL corona filters')
        self.filter_checkbox.setToolTip('Review the Moon and Sun positions, then enhance coronal contrast. Every zoom uses the same quick preview. Save stretched image computes the filters at full resolution.')
        self.filter_checkbox.toggled.connect(self.filter_toggled)
        self.filter_checkbox.setFixedWidth(label_width)
        filter_row.addWidget(self.filter_checkbox)
        self.filter_strength = QSlider(Qt.Orientation.Horizontal)
        self.filter_strength.setTracking(False)
        self.filter_strength.setRange(0, 100)
        self.filter_strength.setValue(100)
        self.filter_strength.setToolTip('Release to apply the combined filter strength to preview and nonlinear export. 0% hides the effect and 100% applies it in full.')
        self.filter_strength.valueChanged.connect(lambda _: self.refresh())
        filter_row.addWidget(self.filter_strength, 1)
        self.filter_value = QLabel('100%')
        self.filter_value.setFixedWidth(value_width)
        self.filter_value.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.filter_value.setToolTip('Current corona filter strength.')
        self.filter_strength.valueChanged.connect(lambda value: self.filter_value.setText(f'{value}%'))
        filter_row.addWidget(self.filter_value)
        filter_layout.addLayout(filter_row)
        self.unfiltered = QCheckBox('Show unfiltered preview')
        self.unfiltered.setToolTip('Compare at the same stretch and zoom. Matching previews are reused. Export still applies enabled filters. Turn off AEL corona filters to save without them.')
        self.unfiltered.setEnabled(False)
        self.unfiltered.toggled.connect(self.compare_preview)
        filter_layout.addWidget(self.unfiltered)
        self.outer_corona = QCheckBox('Outer corona')
        self.outer_corona.setToolTip('Enable AEL corona filters first. This optional layer increases broad contrast beyond two solar radii. Toggle it at any zoom to check for stronger sky gradients or dark edges around streamers.')
        self.outer_corona.setEnabled(False)
        self.filter_checkbox.toggled.connect(self.outer_corona.setEnabled)
        self.outer_corona.toggled.connect(lambda _: self.refresh() if self.filter_context else None)
        filter_layout.addWidget(self.outer_corona)
        self.show_prominence_mask = QCheckBox('Show protected limb and prominences')
        self.show_prominence_mask.setToolTip('Orange marks protected pixels near the moving Moon and any extra ACHF protection. Check the edge at 100% or 200%. This overlay is never exported.')
        self.show_prominence_mask.setEnabled(False)
        self.show_prominence_mask.toggled.connect(self.update_views)
        filter_layout.addWidget(self.show_prominence_mask)
        self.mask_warnings = QLabel()
        self.mask_warnings.setToolTip('Warnings from the prominence-mask measurement for this preview.')
        self.mask_warnings.setTextFormat(Qt.TextFormat.PlainText)
        self.mask_warnings.setWordWrap(True)
        self.mask_warnings.hide()
        filter_layout.addWidget(self.mask_warnings)
        self.views, self.labels, self.sliders, self.titles = {}, {}, {}, {}
        for role, title in [('corona', 'HDR')]:
            row = QHBoxLayout()
            heading = QLabel(f'{title} — not available')
            controls.addWidget(heading)
            stretch_label = QLabel('Exposure (EV)')
            stretch_label.setFixedWidth(label_width)
            stretch_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            self.adjustment_labels['exposure'] = stretch_label
            row.addWidget(stretch_label)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setTracking(False)
            slider.setRange(-50, 50)
            slider.setValue(0)
            slider.setToolTip('Release to adjust exposure before the display stretch. Each +1 EV doubles the input brightness. This affects the preview and nonlinear export only.')
            stretch_label.setToolTip(slider.toolTip())
            slider.valueChanged.connect(lambda value, name=role: self.render(name))
            row.addWidget(slider, 1)
            exposure_value = QLabel('0.0')
            exposure_value.setFixedWidth(value_width)
            exposure_value.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            exposure_value.setToolTip('Current HDR preview exposure in stops.')
            slider.valueChanged.connect(lambda value: exposure_value.setText(f'{value/10:.1f}'))
            row.addWidget(exposure_value)
            stretch_layout.addLayout(row)
            self.level_controls = {}
            for key, title_text, minimum, maximum, value in (
                ('black', 'Black point', 0, 99, 0), ('white', 'White point', 1, 200, 100),
                ('midtones', 'Midtones', 10, 90, 50), ('saturation', 'Saturation', 0, 200, 100)):
                level_row = QHBoxLayout()
                level_label = QLabel(title_text)
                level_label.setFixedWidth(label_width)
                level_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                self.adjustment_labels[key] = level_label
                level_row.addWidget(level_label)
                level = QSlider(Qt.Orientation.Horizontal)
                level.setTracking(False)
                level.setRange(minimum, maximum)
                level.setValue(value)
                detail = {'black': 'Raise the black point to darken the background. Values below it clip to black, which can hide faint corona.',
                          'white': 'Lower the white point to brighten highlights. Values above it clip and can lose detail near the limb.',
                          'midtones': 'Choose the input level mapped to middle gray. Lower values brighten midtones and higher values darken them.',
                          'saturation': 'Set 0 for grayscale or 1.0 for unchanged color strength. Higher values can exaggerate color noise.'}[key]
                level.setToolTip(f'{detail} Release to apply to the preview and nonlinear export only.')
                level_label.setToolTip(level.toolTip())
                number = QLabel(f'{value/100:.2f}')
                number.setFixedWidth(value_width)
                number.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                number.setToolTip(level.toolTip())
                level.valueChanged.connect(lambda v, label=number: label.setText(f'{v/100:.2f}'))
                level.valueChanged.connect(lambda _: self.level_changed())
                level_row.addWidget(level, 1)
                level_row.addWidget(number)
                (color_layout if key == 'saturation' else stretch_layout).addLayout(level_row)
                self.level_controls[key] = level
            view = QScrollArea()
            view.setObjectName('hdrImageView')
            view.viewport().setStyleSheet('background: #111111;')
            view.setToolTip('Scroll or drag the zoomed HDR preview to inspect different image areas. In crop mode, dragging selects the crop.')
            scroll_tooltips(view, f'the {title.lower()} preview')
            view.setAlignment(Qt.AlignmentFlag.AlignCenter)
            view.setWidgetResizable(False)
            view.setMinimumSize(150, 100)
            label = ImageCanvas(view)
            label.setToolTip(view.toolTip())
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setObjectName('inspectionCanvas')
            view.setWidget(label)
            label.cropSelected.connect(self.crop_drawn)
            layout.addWidget(view, 1)
            self.views[role], self.labels[role], self.sliders[role], self.titles[role] = view, label, slider, heading
        crop_row = QHBoxLayout()
        crop_fields_row = QGridLayout()
        self.select_crop_button = QPushButton('Select crop')
        self.select_crop_button.setToolTip('Draw a crop rectangle on the full image and adjust its pixel coordinates.')
        self.select_crop_button.setEnabled(False)
        self.select_crop_button.clicked.connect(self.begin_crop)
        crop_row.addWidget(self.select_crop_button)
        self.crop_fields = {}
        for index, (key, title) in enumerate((('x', 'X'), ('y', 'Y'), ('width', 'Width'), ('height', 'Height'))):
            row, column = divmod(index, 2)
            caption = QLabel(title)
            crop_fields_row.addWidget(caption, row, column*2)
            field = QSpinBox()
            field.setRange(0 if key in ('x', 'y') else 1, 1000000)
            field.setEnabled(False)
            field.setToolTip({'x': 'Left edge in native pixels, counting from 0 at the left of the full image.',
                              'y': 'Top edge in native pixels, counting from 0 at the top of the full image.',
                              'width': 'Number of native pixels to keep horizontally, starting at X.',
                              'height': 'Number of native pixels to keep vertically, starting at Y.'}[key])
            caption.setBuddy(field)
            field.lineEdit().setToolTip(field.toolTip())
            crop_fields_row.addWidget(field, row, column*2+1)
            self.crop_fields[key] = field
            field.valueChanged.connect(self.crop_fields_changed)
        self.apply_crop_button = QPushButton('Apply crop')
        self.apply_crop_button.setToolTip('Limit the preview and nonlinear export to the selected rectangle. The full linear master remains intact.')
        self.apply_crop_button.setEnabled(False)
        self.apply_crop_button.clicked.connect(self.apply_crop)
        crop_row.addWidget(self.apply_crop_button)
        self.reset_crop_button = QPushButton('Reset crop')
        self.reset_crop_button.setToolTip('Return the preview and stretched export to the full image.')
        self.reset_crop_button.setEnabled(False)
        self.reset_crop_button.clicked.connect(self.reset_crop)
        crop_row.addWidget(self.reset_crop_button)
        crop_layout.addLayout(crop_row)
        crop_layout.addLayout(crop_fields_row)
        self.save_crop_button = QPushButton('Save cropped HDR…')
        self.save_crop_button.setToolTip('Save the crop as a new linear FITS or TIFF master, or both. Preview stretch, color adjustments and corona filters are excluded.')
        self.save_crop_button.clicked.connect(self.choose_crop_export)
        self.save_crop_button.setEnabled(False)
        crop_layout.addWidget(self.save_crop_button)
        self.eip_button = QPushButton('Export full master for EIP…')
        self.eip_button.setToolTip('Copy the open linear image and its settings for Eclipse Image Processor. Open _aesthetic_highlights first to include prominence recovery. Preview filters, stretch and crop are excluded.')
        self.eip_button.clicked.connect(self.choose_eip_export)
        filter_layout.addWidget(self.eip_button)
        self.export_button = QPushButton('Save stretched image…')
        self.export_button.setToolTip('Save a 16-bit stretched image and a validity mask. Includes the applied crop, color adjustments and enabled filters even during unfiltered comparison. Zoom has no effect.')
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.choose_export)
        section_view = QScrollArea()
        section_view.setWidgetResizable(True)
        section_view.setMinimumHeight(150)
        section_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        section_view.setToolTip('Scroll through preview adjustment and crop controls.')
        scroll_tooltips(section_view, 'the preview adjustment controls')
        section_content = QWidget()
        section_layout = QVBoxLayout(section_content)
        section_layout.setContentsMargins(0, 0, 0, 0)
        section_layout.setSpacing(3)
        for toggle, body in ((stretch_toggle, stretch_body), (color_toggle, color_body),
                             (filter_toggle, filter_body), (crop_toggle, crop_body)):
            section_layout.addWidget(toggle)
            section_layout.addWidget(body)
        section_layout.addStretch()
        section_view.setWidget(section_content)
        self.adjustment_panel = QWidget()
        self.adjustment_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        panel_layout = QVBoxLayout(self.adjustment_panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(6)
        panel_layout.addWidget(section_view, 1)
        panel_layout.addWidget(self.export_button)
        self.notice = QLabel('Preview and nonlinear export only; missing pixels are gray in the preview.')
        self.notice.setToolTip('Check here for preview and export warnings. Gray marks missing observations. Zoom changes the view without changing export resolution.')
        self.notice.setWordWrap(True)
        panel_layout.addWidget(self.notice)
        layout.addWidget(self.adjustment_panel)
        layout.addWidget(self.activity)
        label_tooltips(self)

    def update_activity(self):
        messages = []
        if self.tasks:
            messages.append('Rendering HDR preview…')
        if self.filter_setup_tasks:
            messages.append('Checking AEL filter geometry…')
        if self.export_tasks:
            messages.append('Processing image export…')
        self.activity_label.setText('  '.join(messages))
        self.activity.setVisible(bool(messages))

    def set_path(self, role, path):
        if role != 'corona':
            return
        self.filter_checkbox.setChecked(False)
        self.filter_context = None
        self.outer_corona.setChecked(False)
        self.crop = None
        self.preview_identity = None
        self.labels[role].selecting_crop = False
        self.save_crop_button.setEnabled(False)
        self.select_crop_button.setEnabled(False)
        self.apply_crop_button.setEnabled(False)
        self.reset_crop_button.setEnabled(False)
        for field in self.crop_fields.values():
            field.setEnabled(False)
        self.paths[role] = Path(path) if path else None
        self.comparison = None
        self.generations[role] += 1
        self.images.pop(role, None)
        self.export_button.setEnabled(False)
        self.geometry.pop(role, None)
        if role == 'corona':
            self.gains = None
            self.neutral_error = None
        if not path:
            self.labels[role].clear_image('No image available')
            self.titles[role].setText(role.title()+' — not available')
            self.titles[role].setToolTip('Open a FITS or TIFF master or finish a stack to inspect the image.')
            return
        self.labels[role].clear_image('Loading preview…')
        self.titles[role].setText(role.title()+' — loading…')
        self.titles[role].setToolTip(str(path))
        self.render(role)

    def compare_preview(self):
        if not self.filter_checkbox.isChecked():
            return
        # A current filtered worker will deliver both views. Keep its generation.
        if any(task.filter_config and not task.mask_only and
               task.generation == self.generations[task.role] for task in self.tasks):
            return
        self.refresh()

    def render(self, role):
        path = self.paths.get(role)
        if not path:
            return
        gains = self.gains if self.neutral.isChecked() else None
        pair = self.comparison
        if pair and self.filter_checkbox.isChecked() and self.preview_identity:
            filters_match = (pair.strength == self.filter_strength.value()
                             and pair.outer == self.outer_corona.isChecked())
            if ((self.unfiltered.isChecked() or filters_match) and pair.context is self.filter_context
                    and pair.levels == self.levels() and pair.gains == gains
                    and _file_identity(path) == self.preview_identity):
                self.images[role] = pair.plain if self.unfiltered.isChecked() else pair.filtered
                self.update_views()
                return
        self.comparison = None
        self.export_button.setEnabled(False)
        self.generations[role] += 1
        if any(task.role == role for task in self.tasks):
            return
        mask_only = self.unfiltered.isChecked()
        options = self.filter_options()
        if mask_only and not (options and (options.get('protect_achf') or options.get('limb') or options.get('track'))):
            options = None
        task = PreviewTask(role, path, self.sliders[role].value(), gains, self.generations[role],
                           levels=self.levels(), filter_config=options, mask_only=mask_only)
        self.tasks.add(task)
        self.update_activity()
        task.signals.done.connect(self.finished)
        QThreadPool.globalInstance().start(task)

    def filter_options(self):
        if not self.filter_checkbox.isChecked() or self.filter_context is None:
            return None
        return dict(self.filter_context, strength=self.filter_strength.value()/100,
                    outer_corona=self.outer_corona.isChecked())

    def filter_toggled(self, enabled):
        self.filter_setup_generation += 1
        if not enabled:
            self.unfiltered.setEnabled(False)
            self.unfiltered.setChecked(False)
            self.filter_diagnostics = {}
            self.show_prominence_mask.setEnabled(False)
            self.show_prominence_mask.setChecked(False)
            self.mask_warnings.hide()
            self.export_button.setEnabled(bool(self.images.get('corona')) and not self.export_tasks)
            self.refresh()
            return
        if not self.paths.get('corona'):
            self.filter_checkbox.setChecked(False)
            self.notice.setText('Load an HDR image before enabling AEL corona filters.')
            return
        from .corona_filters import preview_filter_context
        self.export_button.setEnabled(False)
        self.notice.setText('Finding the matching coverage and lunar measurements…')
        task = ExportTask(preview_filter_context, self.paths['corona'], self.filter_temporary)
        task.source_path = self.paths['corona']
        task.setup_generation = self.filter_setup_generation
        self.filter_setup_tasks.add(task)
        self.update_activity()
        task.signals.done.connect(self.filter_context_ready)
        QThreadPool.globalInstance().start(task)

    def filter_context_ready(self, task, context, error):
        self.filter_setup_tasks.discard(task)
        self.update_activity()
        if (task.source_path != self.paths.get('corona') or task.setup_generation != self.filter_setup_generation
                or not self.filter_checkbox.isChecked()):
            return
        if error:
            self.filter_checkbox.setChecked(False)
            self.notice.setText(f'AEL corona filters unavailable: {error}')
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('Review approximate filter geometry')
        form = QFormLayout(dialog)
        warning = ('The original coverage and lunar motion are unavailable. This approximation treats finite pixels as usable; geometric coverage is unverified. Review the estimated lunar edge and motion margin. ' if context.get('approximate') else '')
        description = QLabel(warning + 'The solar position is approximated from the Moon. These filters are for visual inspection; use Eclipse Image Processor or AEL for refined processing.')
        description.setWordWrap(True)
        form.addRow(description)
        boxes = {}
        values = [('moon_x', 'Moon center X', context['moon'][0]), ('moon_y', 'Moon center Y', context['moon'][1]),
                  ('moon_r', 'Moon radius', context['moon'][2]), ('sun_x', 'Sun center X (approximate)', context['sun'][0]),
                  ('sun_y', 'Sun center Y (approximate)', context['sun'][1]), ('sun_r', 'Sun radius (approximate)', context['sun'][2]),
                  ('margin', 'Lunar motion margin (pixels)', context['margin'] if context['margin'] is not None else 0.)]
        tips = {
            'moon_x': 'Horizontal position of the lunar center in native image pixels. X increases to the right; the first pixel center is 0.',
            'moon_y': 'Vertical position of the lunar center in native image pixels. Y increases downward; the first pixel center is 0.',
            'moon_r': 'Radius of the measured or estimated lunar edge in native image pixels. Review it against the image before applying the filters.',
            'sun_x': 'Approximate horizontal solar center in native image pixels, initially taken from the Moon. X increases to the right; this is not a measured solar center.',
            'sun_y': 'Approximate vertical solar center in native image pixels, initially taken from the Moon. Y increases downward; this is not a measured solar center.',
            'sun_r': 'Approximate solar radius in native image pixels, initially taken from the lunar radius. This is not a measured solar radius.',
            'margin': 'Extra protection outside the lunar edge, in native pixels, for possible lunar motion between frames. Zero adds no extra margin; increase it if the Moon moved during the sequence. Review the edge and result carefully when motion is unknown.',
        }
        for key, title, value in values:
            box = QDoubleSpinBox()
            box.setDecimals(2)
            box.setRange(.01 if key.endswith('_r') else (0. if key == 'margin' else -100000.), 100000.)
            box.setToolTip(tips[key])
            box.setValue(value)
            form.addRow(title, box)
            form.labelForField(box).setToolTip(tips[key])
            boxes[key] = box
        boundary = QComboBox()
        fit = context.get('fit')
        if fit:
            boundary.addItem('Observed gap', 'contour')
            boundary.addItem('Fitted ellipse', 'ellipse')
        boundary.addItem('Moon circle + motion margin', 'circle')
        boundary.addItem('Manual ellipse', 'manual')
        explanations = {
            'contour': 'Follow the measured outline of missing pixels, including irregular edges.',
            'ellipse': 'Use a smooth ellipse fitted to the missing region. Check for exposed edges.',
            'circle': 'Protect a circle around the Moon. Increase the motion margin if the edge shows a bright ring.',
            'manual': 'Set the center, two semiaxes and angle below to position the protected region.',
        }
        for index in range(boundary.count()):
            boundary.setItemData(index, explanations[boundary.itemData(index)], Qt.ItemDataRole.ToolTipRole)
        boundary.setToolTip('The observed gap follows the missing pixels. The motion margin applies only to the circle. Measured moving-limb pixels retain the original stretch in every mode.')
        form.addRow('Filter boundary', boundary)
        form.labelForField(boundary).setToolTip(boundary.toolTip())
        ellipse = fit['ellipse'] if fit else [*context['moon'], context['moon'][2], 0.]
        axes = []
        for i, (name, value) in enumerate(zip(('Ellipse X', 'Ellipse Y', 'Semiaxis A', 'Semiaxis B', 'Clockwise degrees'), ellipse)):
            field = QDoubleSpinBox()
            field.setDecimals(3)
            field.setRange(.001 if i in (2, 3) else -100000., 100000.)
            field.setValue(value)
            detail = ('Horizontal center in pixels from the left edge.',
                      'Vertical center in pixels from the top edge.',
                      'Distance in pixels from the center to the edge along the rotated first axis.',
                      'Distance in pixels from the center to the edge perpendicular to the first axis.',
                      'Clockwise rotation of the first axis from horizontal, in degrees.')[i]
            field.setToolTip(f'{detail} Choose Manual ellipse to edit.')
            form.addRow(name, field)
            form.labelForField(field).setToolTip(field.toolTip())
            axes.append(field)

        def update_boundary():
            manual = boundary.currentData() == 'manual'
            boxes['margin'].setEnabled(boundary.currentData() == 'circle')
            for field in axes:
                form.setRowVisible(field, manual)
            dialog.adjustSize()

        boundary.currentIndexChanged.connect(update_boundary)
        update_boundary()
        protect_achf = QCheckBox('Protect prominences in ACHF (experimental)')
        protect_achf.setEnabled(bool(context.get('coverage') or 'coverage_bits' in context))
        protect_achf.setToolTip('Experimental. Exclude detected prominences and limb pixels from the ACHF detail filter. Requires native RGB and saved geometric coverage. Check the preview mask before exporting.')
        form.addRow(protect_achf)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setToolTip('Use these values for the filter preview and nonlinear export. The linear master is unchanged.')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip('Close without enabling the AEL corona filters.')
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if not dialog.exec():
            self.filter_checkbox.setChecked(False)
            return
        # Preserve subpixel precision when the user has left a displayed value alone.
        for key, _, value in values:
            box = boxes[key]
            if value is not None and box.value() == round(value, box.decimals()):
                continue
            if key == 'margin':
                context[key] = box.value()
            else:
                body, axis = key.split('_')
                coords = list(context[body])
                coords['xyr'.index(axis)] = box.value()
                context[body] = tuple(coords)
        if context['margin'] is None:
            context['margin'] = 0.
        context['boundary'] = boundary.currentData()
        if context['boundary'] == 'manual':
            context['boundary'] = 'ellipse'
            context['ellipse'] = [field.value() for field in axes]
        elif context['boundary'] == 'ellipse':
            context['ellipse'] = ellipse
        context['protect_achf'] = protect_achf.isChecked()
        self.filter_context = context
        self.unfiltered.setEnabled(True)
        self.refresh()

    def refresh(self):
        self.render('corona')

    def levels(self):
        return dict(exposure=self.sliders['corona'].value()/10,
                    **{name: slider.value()/100 for name, slider in self.level_controls.items()})

    def level_changed(self):
        black, white = self.level_controls['black'], self.level_controls['white']
        if black.value() >= white.value():
            if self.sender() is black:
                white.setValue(black.value()+1)
            else:
                black.setValue(white.value()-1)
        self.render('corona')

    def begin_crop(self):
        if 'corona' not in self.images:
            return
        self.crop = None
        self.save_crop_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.labels['corona'].selecting_crop = True
        self.apply_crop_button.setEnabled(True)
        self.reset_crop_button.setEnabled(True)
        for field in self.crop_fields.values():
            field.setEnabled(True)
        self.labels['corona'].selection_rect = None
        self.update_views()
        self.notice.setText('Drag a rectangle on the image, adjust its pixel coordinates if needed, then select Apply crop.')

    def crop_drawn(self, crop):
        for name, value in zip(('x', 'y', 'width', 'height'), crop):
            self.crop_fields[name].setValue(value)
        self.notice.setText('Adjust the crop coordinates if needed, then select Apply crop.')

    def crop_fields_changed(self):
        if len(self.crop_fields) == 4 and self.labels['corona'].selecting_crop:
            self.labels['corona'].selection_rect = tuple(self.crop_fields[name].value() for name in ('x', 'y', 'width', 'height'))
            self.labels['corona'].update()

    def apply_crop(self):
        if 'corona' not in self.images:
            return
        from .crop_export import validate_crop
        crop = tuple(self.crop_fields[name].value() for name in ('x', 'y', 'width', 'height'))
        image = self.images['corona']
        try:
            validate_crop(crop, (image.height(), image.width()))
        except ValueError as error:
            self.notice.setText(str(error))
            return
        self.crop = crop
        self.labels['corona'].selecting_crop = False
        self.apply_crop_button.setEnabled(False)
        self.reset_crop_button.setEnabled(True)
        for field in self.crop_fields.values():
            field.setEnabled(False)
        self.save_crop_button.setEnabled(not self.export_tasks)
        self.export_button.setEnabled(not self.export_tasks and not (self.filter_checkbox.isChecked() and self.filter_context is None))
        self.update_views()

    def reset_crop(self):
        self.crop = None
        self.labels['corona'].selecting_crop = False
        self.apply_crop_button.setEnabled(False)
        self.reset_crop_button.setEnabled(False)
        for field in self.crop_fields.values():
            field.setEnabled(False)
        self.save_crop_button.setEnabled(False)
        self.export_button.setEnabled(bool(self.images.get('corona')) and not self.export_tasks and not (self.filter_checkbox.isChecked() and self.filter_context is None))
        self.update_views()

    def product_mode(self, path):
        from .exchange import product_mode
        if path.stem.endswith('_aesthetic_highlights'):
            return product_mode(path, {})
        if path.name in ('master.fits', 'master.tiff'):
            from .crop_export import source_metadata
            try:
                meta, _ = source_metadata(path)
                return product_mode(path, meta)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return path.stem.rpartition('_')[2]

    def choose_eip_export(self):
        from .exchange import export_eip
        path = self.paths.get('corona')
        if not path or not self.images.get('corona') or self.export_tasks:
            self.notice.setText('Load a linear CoronaHDR master and wait for exports to finish.')
            return
        mode = self.product_mode(path)
        if mode not in ('aesthetic', 'scientific'):
            self.notice.setText('Select a published CoronaHDR master or master.fits or master.tiff inside a retained job.')
            return
        folder = self.export_directory or path.parent
        tag = 'highlights_EIP' if path.stem.endswith('_aesthetic_highlights') else 'EIP'
        name, _ = QFileDialog.getSaveFileName(self, 'Export full linear master for EIP',
            str(Path(folder)/f'{self.export_base}_{tag}_{mode}{path.suffix}'),
            f'Linear master (*{path.suffix})', options=QFileDialog.Option.DontConfirmOverwrite)
        if not name:
            return
        dest = Path(name)
        stem = dest.stem if dest.suffix.lower() == path.suffix.lower() else dest.name
        dest = dest.with_name(stem.removesuffix('_'+mode)+'_'+mode+path.suffix)
        task = ExportTask(export_eip, path, dest, self.filter_options(), self.preview_identity)
        self.export_tasks.add(task)
        self.update_activity()
        task.signals.done.connect(self.eip_export_finished)
        QThreadPool.globalInstance().start(task)

    def eip_export_finished(self, task, result, error):
        self.export_tasks.discard(task)
        self.update_activity()
        self.notice.setText(f'EIP export failed: {error}' if error else
                            f"Keep these files together: {result['image']} and {result['companion']}")

    def choose_crop_export(self):
        path = self.paths.get('corona')
        if not path or self.crop is None or self.export_tasks:
            return
        directory = self.export_directory or path.parent
        name, selected = QFileDialog.getSaveFileName(self, 'Save cropped linear HDR',
            str(Path(directory)/f'{self.export_base}_cropped'),
            'FITS and TIFF (*.fits *.tiff);;FITS image (*.fits);;TIFF image (*.tiff)',
            options=QFileDialog.Option.DontConfirmOverwrite)
        if not name:
            return
        base = Path(name)
        if base.suffix.lower() in ('.fits', '.fit', '.fts', '.tif', '.tiff'):
            base = base.with_suffix('')
        extensions = ('.fits', '.tiff') if selected.startswith('FITS and TIFF') else ('.tiff',) if selected.startswith('TIFF') else ('.fits',)
        mode = self.product_mode(path)
        if mode in ('scientific', 'aesthetic') and not base.name.endswith('_'+mode):
            base = base.with_name(base.name+'_'+mode)
        destinations = [Path(str(base)+extension) for extension in extensions]
        if any(dest.exists() or dest.is_symlink() for dest in destinations):
            self.notice.setText('A cropped output already exists; choose a different name.')
            return
        from .crop_export import save_crop
        self.save_crop_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.notice.setText('Saving cropped linear HDR…')
        task = ExportTask(save_crop, path, destinations, self.crop, self.preview_identity)
        self.export_tasks.add(task)
        self.update_activity()
        task.signals.done.connect(self.crop_export_finished)
        QThreadPool.globalInstance().start(task)

    def crop_export_finished(self, task, result, error):
        self.export_tasks.discard(task)
        self.update_activity()
        self.save_crop_button.setEnabled(self.crop is not None and bool(self.images.get('corona')))
        self.export_button.setEnabled(bool(self.images.get('corona')))
        self.notice.setText(f'Crop save failed: {error}' if error else 'Saved cropped HDR: '+', '.join(result))

    def choose_export(self):
        path = self.paths.get('corona')
        if path is None or self.export_tasks or (self.filter_checkbox.isChecked() and self.filter_context is None):
            return
        directory = self.export_directory or path.parent
        initial = str(Path(directory)/f'{self.export_base}_prominence_stretched')
        name, selected = QFileDialog.getSaveFileName(self, 'Save nonlinear 16-bit image', initial,
            'TIFF image (*.tiff *.tif);;PNG image (*.png);;FITS image (*.fits *.fit *.fts)',
            options=QFileDialog.Option.DontConfirmOverwrite)
        if not name:
            return
        destination = Path(name)
        if not destination.suffix:
            extension = '.png' if selected.startswith('PNG') else '.fits' if selected.startswith('FITS') else '.tiff'
            destination = destination.with_suffix(extension)
        mask = destination.with_name(destination.stem+'_validity.png')
        if destination.exists() or destination.is_symlink() or mask.exists() or mask.is_symlink():
            self.notice.setText('Output image or validity mask already exists; choose a different name.')
            return
        from .display_export import analyze
        self.export_button.setEnabled(False)
        self.notice.setText('Checking missing pixels before export…')
        task = ExportTask(analyze, path, self.crop)
        task.destination, task.source, task.levels = destination, path, self.levels()
        task.crop = self.crop
        task.filter_config = self.filter_options()
        task.gains = list(self.gains) if self.neutral.isChecked() and self.gains is not None else None
        self.export_tasks.add(task)
        self.update_activity()
        task.signals.done.connect(self.export_checked)
        QThreadPool.globalInstance().start(task)

    def export_checked(self, task, result, error):
        self.export_tasks.discard(task)
        self.update_activity()
        if error:
            self.notice.setText(f'Export check failed: {error}')
            self.export_button.setEnabled(bool(self.images.get('corona')))
            return
        repair = False
        if result['eligible']:
            answer, accepted = ask_choice(self, 'Interpolate missing pixels?',
                f"The image has {result['missing']} missing pixels. {result['eligible']} are in small enclosed gaps and can be estimated from nearby samples. Larger gaps, including the lunar disk, remain missing. Interpolated pixels are identified in the validity mask.",
                ['Leave gaps black', 'Interpolate small gaps'])
            if not accepted:
                self.notice.setText('Export cancelled.')
                self.export_button.setEnabled(bool(self.images.get('corona')))
                return
            repair = answer == 'Interpolate small gaps'
        elif result['missing']:
            answer, accepted = ask_choice(self, 'Missing pixels in export',
                f"The image has {result['missing']} missing pixels, but none are small enclosed gaps. They will remain black and be marked missing in the validity mask; the lunar disk is not interpolated.",
                ['Export with missing pixels black', 'Cancel'])
            if not accepted or answer == 'Cancel':
                self.notice.setText('Export cancelled.')
                self.export_button.setEnabled(bool(self.images.get('corona')))
                return
        from .display_export import export
        self.notice.setText('Saving nonlinear image and validity mask…')
        worker = ExportTask(export, task.source, task.destination, task.levels, task.gains, repair, result['identity'], task.filter_config, task.crop)
        self.export_tasks.add(worker)
        self.update_activity()
        worker.signals.done.connect(self.export_finished)
        QThreadPool.globalInstance().start(worker)

    def export_finished(self, task, result, error):
        self.export_tasks.discard(task)
        self.update_activity()
        self.export_button.setEnabled(bool(self.images.get('corona')))
        if error:
            self.notice.setText(f'Export failed: {error}')
        else:
            self.notice.setText(f"Saved {result['image']} and validity mask; {result['interpolated']} interpolated, {result['missing']} missing pixels.")

    def finished(self, task, result, error):
        self.tasks.discard(task)
        self.update_activity()
        role = task.role
        if task.generation != self.generations[role]:
            if self.paths[role]:
                self.render(role)
            return
        if error:
            self.labels[role].clear_image(f'Preview unavailable: {error}')
            self.images.pop(role, None)
            self.filter_diagnostics = {}
            self.show_prominence_mask.setEnabled(False)
            self.mask_warnings.hide()
            return
        image, shape, geometry, gains = result
        self.filter_diagnostics = task.filter_diagnostics
        plain = self.filter_diagnostics.pop('unfiltered', None)
        if plain is not None:
            self.comparison = _Comparison(self.filter_context, task.levels, task.gains,
                                          self.filter_strength.value(), self.outer_corona.isChecked(), image, plain)
            if self.unfiltered.isChecked():
                image = plain
        self.show_prominence_mask.setEnabled('overlay' in self.filter_diagnostics)
        warnings = self.filter_diagnostics.get('warnings', ())
        self.mask_warnings.setText('\n'.join(warnings))
        self.mask_warnings.setVisible(bool(warnings))
        self.preview_identity = task.file_identity
        self.images[role] = image
        self.select_crop_button.setEnabled(True)
        self.export_button.setEnabled(not self.export_tasks and not self.labels[role].selecting_crop and not (self.filter_checkbox.isChecked() and self.filter_context is None))
        self.geometry[role] = (shape, geometry)
        self.titles[role].setText('HDR')
        self.titles[role].setToolTip(str(task.path))
        if role == 'corona':
            previous = self.gains
            self.gains = gains
            if self.neutral.isChecked() and gains is None:
                self.neutral.setChecked(False)
                self.neutral_error = 'Color neutralization unavailable: insufficient valid RGB variation.'
            elif self.neutral.isChecked() and gains != previous:
                if task.gains is None:
                    self.render('corona')
        self.update_views()

    @operation('Zoom')
    def set_zoom(self, value):
        self.zoom = value
        self.zoom_buttons[value].setChecked(True)
        self.labels['corona'].pan_enabled = value != 'fit'
        self.update_views()

    def update_views(self):
        if self.neutral_error:
            self.notice.setText(self.neutral_error)
        elif self.unfiltered.isChecked():
            self.notice.setText('Unfiltered preview. Nonlinear export includes enabled filters.')
        else:
            self.notice.setText('Quick inspection only; for refined results use Eclipse Image Processor or Agentic Eclipse Library. Missing pixels are gray.')
        if not self.images:
            return
        image = next(iter(self.images.values()))
        if self.crop is not None:
            image = image.copy(*self.crop)
        center = None
        if self.rendered_zoom and 'corona' in self.images and self.labels['corona'].image is not None:
            view, label = self.views['corona'], self.labels['corona']
            center = tuple((bar.value() + span/2 - max(0, (span-size)/2))/self.rendered_zoom
                           for bar, span, size in ((view.horizontalScrollBar(), view.viewport().width(), label.width()),
                                                   (view.verticalScrollBar(), view.viewport().height(), label.height())))
        zoom = self.zoom
        if zoom == 'fit':
            zoom = min(min(self.views[role].viewport().width()/image.width(), self.views[role].viewport().height()/image.height()) for role in self.images)
        else:
            zoom /= self.devicePixelRatioF()
        self.syncing = True
        overlay = self.filter_diagnostics.get('overlay') if self.show_prominence_mask.isChecked() else None
        if overlay is not None and self.crop is not None:
            overlay = overlay.copy(*self.crop)
        for role, original in self.images.items():
            image = original.copy(*self.crop) if self.crop is not None else original
            self.labels[role].set_image(image, zoom, overlay)
        self.rendered_zoom = zoom
        if center is not None:
            for role in self.images:
                view, label = self.views[role], self.labels[role]
                for bar, span, size, coordinate in ((view.horizontalScrollBar(), view.viewport().width(), label.width(), center[0]),
                                                     (view.verticalScrollBar(), view.viewport().height(), label.height(), center[1])):
                    bar.setValue(round(coordinate*zoom + max(0, (span-size)/2) - span/2))
        self.syncing = False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.zoom == 'fit':
            self.update_views()
