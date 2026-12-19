"""Linked registration surface and two-colour replay in the HDR viewport."""
import math
import re

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QSlider, QVBoxLayout, QWidget)

from .alignment_preview import frequency_images, read_pair
from .desktop_style import scroll_tooltips


def xy(dy_dx):
    y, x = dy_dx
    return f'{x:+.2f}, {y:+.2f}'


class Peak(QWidget):
    def __init__(self):
        super().__init__()
        self.grid = None
        self.zoom = 1.
        self.angle = math.pi/4
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip('Drag sideways to rotate the plot. Scroll to zoom. A taller peak means a closer match. The white point marks the best tested shift before fine adjustment.')
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_grid(self, grid):
        # Keep the peak sample and both boundaries while limiting draw calls.
        mid = len(grid)//2
        indices = np.unique(np.rint(np.linspace(0, 2*mid, min(33, len(grid)))).astype(int))
        self.grid = grid[np.ix_(indices, indices)]
        self.axis = (indices-mid)/mid
        self.update()

    def wheelEvent(self, event):
        self.zoom = min(2., max(.6, self.zoom*1.12**(event.angleDelta().y()/120)))
        self.update()
        event.accept()

    def mousePressEvent(self, event):
        self.last = event.position().x()

    def mouseMoveEvent(self, event):
        self.angle += (event.position().x()-self.last)*.012
        self.last = event.position().x()
        self.update()

    def paintEvent(self, event):
        if self.grid is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(self.width()/2, self.height()/2)
        scale = min(self.width(), self.height())/400*self.zoom
        painter.scale(scale, scale)
        a, b = math.cos(self.angle), math.sin(self.angle)
        # Orthographic projection with a fixed [-1, 1] correlation scale.
        def project(x, y, z):
            return QPointF(130*(a*x-b*y), 75*(b*x+a*y)-100*z+8)

        painter.setPen(QPen(QColor('#375067'), 1))
        for t in np.linspace(-1, 1, 9):
            painter.drawLine(project(-1, t, -.65), project(1, t, -.65))
            painter.drawLine(project(t, -1, -.65), project(t, 1, -.65))
        points = [[project(x, y, z) for x, z in zip(self.axis, row)]
                  for y, row in zip(self.axis, self.grid)]
        painter.setPen(QPen(QColor(8, 24, 43, 125), .65))
        cells = range(len(self.axis)-1)
        for y in (cells if a >= 0 else reversed(cells)):
            for x in (cells if b >= 0 else reversed(cells)):
                level = float(self.grid[y:y+2, x:x+2].mean())
                strength = max(0., min(1., (level+.3)/1.3))
                painter.setBrush(QColor.fromHsvF(.66-.55*strength, .76, .36+.64*strength))
                painter.drawPolygon(QPolygonF([points[y][x], points[y][x+1],
                                               points[y+1][x+1], points[y+1][x]]))
        top = points[len(points)//2][len(points)//2]
        painter.setPen(QColor('#ebf7ff'))
        painter.setBrush(QColor('#ebf7ff'))
        painter.drawEllipse(top, 3.5, 3.5)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor('#ffbf61'), 2))
        painter.drawEllipse(top, 8, 8)
        painter.drawLine(top, QPointF(0, -141))
        painter.drawText(QRectF(-85, -170, 170, 24), Qt.AlignmentFlag.AlignCenter,
                         f'Peak {self.grid.max():.5f}')
        for name, x, y in (('X', 1, 0), ('Y', 0, 1)):
            pos = project(x, y, -.65)
            painter.drawText(pos+QPointF(-8, 14), '+'+name)


class Overlay(QWidget):
    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setToolTip('Orange is the moving frame and cyan is its alignment target. Look for doubled edges as you drag the slider. Separate brightness stretches can leave color even after alignment.')

    def render_pair(self, pair, fraction):
        moving, parent = pair['images']
        dy, dx = np.asarray(pair['refined'])*fraction/pair['step']
        shifted = cv2.warpAffine(moving, np.array([[1., 0., dx], [0., 1., dy]]), moving.shape[::-1])
        rgb = np.stack((shifted, cv2.addWeighted(parent, .84, shifted, .16, 0), parent), axis=2)
        self.image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.update()

    def paintEvent(self, event):
        if self.image.isNull():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        painter.drawImage(QRectF((self.width()-size.width())/2, (self.height()-size.height())/2,
                                 size.width(), size.height()), self.image)


def rgb_image(rgb):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()


class FrequencyImage(QWidget):
    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_image(self, image):
        self.image = rgb_image(image)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#14191e'))
        if self.image.isNull():
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        painter.drawImage(QRectF((self.width()-size.width())/2, (self.height()-size.height())/2,
                                 size.width(), size.height()), self.image)
        painter.setPen(QPen(QColor('#3c4650'), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))


class LagMap(FrequencyImage):
    def set_pair(self, image, pair):
        self.bounds = np.asarray(pair['frequency']['bounds_yx'])*pair['factor']
        self.coarse = pair['coarse']
        self.set_image(image)

    def paintEvent(self, event):
        if self.image.isNull():
            return super().paintEvent(event)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#14191e'))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale = min(self.width()/270, self.height()/258)
        painter.translate((self.width()-270*scale)/2, (self.height()-258*scale)/2)
        painter.scale(scale, scale)
        plot = QRectF(46, 10, 205, 205)
        ymin, ymax, xmin, xmax = self.bounds
        painter.drawImage(plot, self.image)
        painter.setPen(QPen(QColor('#b7c1cc'), 1))
        painter.drawRect(plot)
        def point(y, x):
            return QPointF(plot.left()+(x-xmin)/(xmax-xmin)*plot.width(),
                           plot.top()+(y-ymin)/(ymax-ymin)*plot.height())
        painter.drawText(QRectF(0, plot.top()-5, 42, 18), Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter, f'{ymin:+g}')
        painter.drawText(QRectF(0, plot.bottom()-12, 42, 18), Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter, f'{ymax:+g}')
        painter.drawText(QRectF(plot.left()-21, plot.bottom()+2, 55, 18), Qt.AlignmentFlag.AlignLeft, f'{xmin:+g}')
        painter.drawText(QRectF(plot.right()-48, plot.bottom()+2, 55, 18), Qt.AlignmentFlag.AlignRight, f'{xmax:+g}')
        painter.drawText(QRectF(70, 238, 160, 20), Qt.AlignmentFlag.AlignCenter, 'ΔX (native px)')
        painter.save()
        painter.translate(14, 115)
        painter.rotate(-90)
        painter.drawText(QRectF(-60, -8, 120, 18), Qt.AlignmentFlag.AlignCenter, 'ΔY (native px)')
        painter.restore()
        start, end = point(0, 0), point(*self.coarse)
        painter.setPen(QPen(QColor('#ffbc5d'), 2))
        painter.drawLine(start, end)
        if start != end:
            angle = math.atan2(end.y()-start.y(), end.x()-start.x())
            painter.setBrush(QColor('#ffbc5d'))
            painter.drawPolygon(QPolygonF([end, QPointF(end.x()-9*math.cos(angle-.48), end.y()-9*math.sin(angle-.48)),
                                               QPointF(end.x()-9*math.cos(angle+.48), end.y()-9*math.sin(angle+.48))]))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor('#ffffff'), 2))
        painter.drawEllipse(end, 5, 5)
        painter.setPen(QPen(QColor('#6be0e6'), 2))
        painter.drawEllipse(start, 4, 4)
        painter.setPen(QColor('#ecfaff'))
        if start == end:
            painter.drawText(start+QPointF(8, -5), '0,0 · Peak')
        else:
            painter.drawText(start+QPointF(8, -5), '0,0')
            painter.drawText(end+QPointF(8, -8), 'Peak')


class FrequencyView(QWidget):
    def __init__(self):
        super().__init__()
        self.moving, self.parent_spectrum, self.phase, self.lag = FrequencyImage(), FrequencyImage(), FrequencyImage(), LagMap()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        heading = QLabel('FFT inputs and measured displacement')
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        heading.setToolTip('Compare the two FFT input spectra and the measured correlation peak that determines the coarse shift.')
        layout.addWidget(heading)
        grid = QGridLayout()
        grid.setSpacing(6)
        self.captions = []
        for i, (caption, widget, tip) in enumerate((
                ('Moving spectrum', self.moving, 'Centered FFT magnitude of the masked, smoothed moving frame. Both spectra share a logarithmic display scale.'),
                ('Parent spectrum', self.parent_spectrum, 'Centered FFT magnitude of the registration parent on the same display scale. Shared features indicate common spatial frequencies.'),
                ('Cross-spectrum phase · center', self.phase, 'Central consecutive frequency bins of parent FFT times conjugate moving FFT, wrapped from −π to π. Hue denotes phase and brightness denotes shared magnitude. This is diagnostic; masked correlation measures the shift.'),
                ('Masked correlation · lag', self.lag, 'Measured normalized masked correlation from the registration FFT. The zero-lag point and peak show the translation in native pixels; positive X is right and positive Y is down.'))):
            column = QVBoxLayout()
            column.setSpacing(3)
            title = QLabel(caption)
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title.setToolTip(tip)
            widget.setToolTip(tip)
            self.captions.append(title)
            column.addWidget(title)
            column.addWidget(widget, 1)
            grid.addLayout(column, i//2, i%2)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid, 1)
        legend = QHBoxLayout()
        legend.addStretch()
        low = QLabel('Low')
        low.setToolTip('Lower logarithmic FFT magnitude on the common display scale.')
        legend.addWidget(low)
        bar = QLabel()
        gradient = np.tile(np.arange(256, dtype=np.uint8), (10, 1))
        colors = cv2.cvtColor(cv2.applyColorMap(gradient, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        from PySide6.QtGui import QPixmap
        bar.setPixmap(QPixmap.fromImage(rgb_image(colors)).scaled(130, 9))
        bar.setToolTip('Shared logarithmic magnitude display scale for both spectra.')
        legend.addWidget(bar)
        high = QLabel('High')
        high.setToolTip('Higher logarithmic FFT magnitude on the common display scale.')
        legend.addWidget(high)
        legend.addStretch()
        layout.addLayout(legend)
        self.calculation = QLabel()
        self.calculation.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.calculation.setWordWrap(True)
        self.calculation.setToolTip('Multiply the measured peak coordinates in FFT grid bins by the registration bin size to obtain native-pixel ΔX and ΔY.')
        self.calculation.setStyleSheet('color:#ffbc5d; font-weight:600;')
        layout.addWidget(self.calculation)
        note = QLabel('Shared log magnitude · phase wrapped −π to +π')
        note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        note.setWordWrap(True)
        note.setToolTip('Both magnitude heatmaps use one log scale. Phase hue wraps from −π to +π; the displayed central bins are for inspection.')
        note.setStyleSheet('color:#a7b3bd;')
        layout.addWidget(note)
        self.hide()

    def set_pair(self, pair):
        if 'frequency' not in pair:
            self.hide()
            return
        moving, parent, phase, lag = frequency_images(pair['frequency'])
        self.moving.set_image(moving)
        self.parent_spectrum.set_image(parent)
        self.phase.set_image(phase)
        self.lag.set_pair(lag, pair)
        self.captions[0].setText(f'<span style="color:#ff997a">Moving spectrum · {pair["path"][0]}</span>')
        self.captions[1].setText(f'<span style="color:#6be0e6">Parent spectrum · {pair["path"][1]}</span>')
        dy, dx = pair['coarse']
        factor = pair['factor']
        self.calculation.setText(f'Peak ({dx/factor:+g}, {dy/factor:+g}) bins × {factor} px → ΔX {dx:+g} px · ΔY {dy:+g} px')
        self.show()


class AlignmentView(QWidget):
    def __init__(self):
        super().__init__()
        self.pair = None
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self.advance)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        self.frames = QComboBox()
        self.frames.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.frames.setMinimumContentsLength(14)
        self.frames.setToolTip('Moving frame → registration parent. These geometry matches precede final frame selection.')
        scroll_tooltips(self.frames.view(), 'the alignment pairs')
        self.frames.currentIndexChanged.connect(self.select)
        self.frames.activated.connect(lambda _: self.follow.setChecked(False))
        self.follow = QCheckBox('Follow latest')
        self.follow.setChecked(True)
        self.follow.setToolTip('Show each new match as it arrives. Choose an earlier pair to stop following.')
        self.follow.toggled.connect(lambda checked: self.frames.setCurrentIndex(self.frames.count()-1) if checked else None)
        header.addWidget(self.frames, 1)
        header.addWidget(self.follow)
        layout.addLayout(header)
        views = QHBoxLayout()
        self.peak, self.overlay = Peak(), Overlay()
        for title, widget in (('FFT peak · drag to rotate', self.peak),
                              ('<span style="color:#ff997a">Moving</span> / <span style="color:#6be0e6">Parent</span>', self.overlay)):
            col = QVBoxLayout()
            caption = QLabel(title)
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            caption.setToolTip(widget.toolTip())
            col.addWidget(caption)
            col.addWidget(widget, 1)
            views.addLayout(col, 1)
        self.frequency = FrequencyView()
        views.insertWidget(1, self.frequency, 6)
        views.setStretch(0, 5)
        views.setStretch(2, 5)
        layout.addLayout(views, 1)
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setToolTip('FFT is the initial shift. Refined is the final shift for this pair. Total includes the path to the reference. Positive X moves right and positive Y moves down, in original pixels.')
        layout.addWidget(self.details)
        self.play = QPushButton('Replay')
        self.play.setToolTip('Play or pause the measured shift. Playback illustrates the result of registration.')
        self.play.clicked.connect(self.toggle)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setToolTip('Drag left for the original positions or right for the measured alignment. Moving this slider pauses playback and leaves the stack unchanged.')
        self.slider.sliderPressed.connect(self.pause)
        self.slider.valueChanged.connect(self.draw)
        controls = QHBoxLayout()
        controls.addWidget(self.play)
        controls.addWidget(self.slider, 1)
        layout.addLayout(controls)

    def clear(self):
        self.pause()
        self.frames.clear()
        self.pair = None
        self.frequency.hide()
        self.follow.setChecked(True)

    def add_pair(self, file):
        match = re.fullmatch(r'pair-(\d{6,9})-(\d{6,9})-[0-9a-f]{32}\.json', file.name)
        if not match:
            return
        i, j = map(int, match.groups())
        self.frames.addItem(f'Frame {i} → {j}', file)
        self.frames.setItemData(self.frames.count()-1, f'Frame {i} moves into alignment with frame {j}. Select to replay this pair.', Qt.ItemDataRole.ToolTipRole)
        if self.follow.isChecked():
            self.frames.setCurrentIndex(self.frames.count()-1)

    def select(self, index):
        self.pause()
        if index < 0:
            return
        try:
            self.pair = read_pair(self.frames.itemData(index))
            if self.pair['path'][:2] != list(map(int, self.frames.itemData(index).name.split('-')[1:3])):
                raise ValueError('Mismatched pair')
        except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
            self.pair = None
            self.details.setText('This alignment record is unavailable.')
            self.peak.grid = None
            self.frequency.hide()
            self.overlay.image = QImage()
            self.update()
            return
        p = self.pair
        self.peak.set_grid(p['scores'])
        self.frequency.set_pair(p)
        route = ' → '.join(map(str, p['path']))
        self.details.setText(f"FFT {xy(p['coarse'])} px   ·   Refined {xy(p['refined'])} px   ·   Grid {p['factor']} px\n"
                             f"Path {route}   ·   Total {xy(p['total'])} px")
        self.slider.setValue(0)
        self.draw()
        if self.isVisible():
            self.toggle()

    def draw(self):
        if self.pair:
            self.overlay.render_pair(self.pair, self.slider.value()/self.slider.maximum())

    def pause(self):
        self.timer.stop()
        self.play.setText('Replay' if self.slider.value() == self.slider.maximum() else 'Play')

    def toggle(self):
        if self.timer.isActive():
            self.pause()
        elif self.pair:
            if self.slider.value() == self.slider.maximum():
                self.slider.setValue(0)
            self.play.setText('Pause')
            self.timer.start()

    def advance(self):
        self.slider.setValue(self.slider.value()+1)
        if self.slider.value() == self.slider.maximum():
            self.pause()

    def hideEvent(self, event):
        self.pause()
        super().hideEvent(event)
