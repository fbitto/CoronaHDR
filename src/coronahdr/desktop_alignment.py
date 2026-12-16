"""Linked registration surface and two-colour replay in the HDR viewport."""
import math
import re

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QSlider, QVBoxLayout, QWidget)

from .alignment_preview import read_pair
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
            self.overlay.image = QImage()
            self.update()
            return
        p = self.pair
        self.peak.set_grid(p['scores'])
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
