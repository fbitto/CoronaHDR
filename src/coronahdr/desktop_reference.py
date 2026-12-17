"""Compare registered-field previews before choosing the coordinate reference."""
import base64

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QHBoxLayout, QLabel, QScrollArea, QSlider, QVBoxLayout)


def pick_reference(parent, rows):
    rows = [r for r in rows if r['eligible']]
    if not rows:
        return None
    dialog = QDialog(parent)
    dialog.setWindowTitle('Choose a reference frame')
    dialog.resize(1010, 620)
    layout = QVBoxLayout(dialog)
    intro = QLabel('Use the left frame as reference. Scores estimate image quality. A higher score can still lose exposures during alignment.')
    intro.setToolTip('The reference stays fixed. All other frames are aligned to its coordinates.')
    layout.addWidget(intro)
    controls = QHBoxLayout()
    all_frames = QCheckBox(f'Show all {len(rows)} candidates')
    all_frames.setToolTip('Expand both lists beyond the top five. The right list always includes the automatic frame.')
    controls.addWidget(all_frames)
    zoom = QSlider(Qt.Orientation.Horizontal)
    zoom.setRange(1, 5)
    zoom.setToolTip('Magnify both masked registration thumbnails together. Drag either scrollbar to pan both views.')
    zoom_label = QLabel('Shared zoom')
    zoom_label.setToolTip(zoom.toolTip())
    controls.addWidget(zoom_label)
    controls.addWidget(zoom)
    layout.addLayout(controls)
    panels = QHBoxLayout()
    layout.addLayout(panels, 1)
    menus, views = [], []
    for side in range(2):
        box = QVBoxLayout()
        panels.addLayout(box, 1)
        menu = QComboBox()
        menus.append(menu)
        menu.setMinimumWidth(180)
        menu.setToolTip('Pick the frame to use as reference.' if side == 0 else
                        'Changing this comparison frame does not change your selection.')
        menu.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        box.addWidget(menu)
        area = QScrollArea()
        views.append(area)
        area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image = QLabel()
        area.setWidget(image)
        for widget in (area, image, area.horizontalScrollBar(), area.verticalScrollBar()):
            widget.setToolTip(menu.toolTip() + ' Use shared zoom and the scrollbars to compare the same region in both frames.')
        area.setStyleSheet('QScrollArea { background: #10161b; border: 1px solid #405461; border-radius: 6px; }')
        box.addWidget(area, 1)
        info = QLabel()
        info.setWordWrap(True)
        info.setToolTip('75% image quality and 25% cross-exposure agreement when available. The weakest bracket gets extra weight. This estimate cannot guarantee inclusion.')
        info.setMinimumHeight(82)
        box.addWidget(info)

        def refresh(*_, menu=menu, image=image, info=info):
            rank = menu.currentData()
            if rank is None:
                return
            row = rows[rank]
            pix = QPixmap()
            pix.loadFromData(base64.b64decode(row['thumbnail']))
            pix = pix.scaled(440*zoom.value(), 345*zoom.value(), Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
            image.setPixmap(pix)
            image.resize(pix.size())
            q = row['quality']
            info.setText(f"<b style='color:#ffc168'>{row['score']:.1f} / 100</b>   ·   {row['exposure']:.5g} s   ·   "
                f"<span style='color:#86ddea'>Inner corona usable {row['inner_fraction']:.0%}</span><br>"+
                '   '.join(f'{k.title()} {v:.0f}' for k,v in q.items())+
                (f"<br>Bracket agreement {row['bracket_support']:.1f} / 100" if row.get('bracket_support') is not None else '')+
                f"<br>Strongest: {max(q,key=q.get)}   ·   Weakest: {min(q,key=q.get)}")
        menu.currentIndexChanged.connect(refresh)
        zoom.valueChanged.connect(refresh)

    for axis in ('horizontalScrollBar', 'verticalScrollBar'):
        a, b = [getattr(view, axis)() for view in views]
        a.valueChanged.connect(b.setValue)
        b.valueChanged.connect(a.setValue)

    def populate():
        for side, menu in enumerate(menus):
            previous = menu.currentData()
            menu.clear()
            for rank,row in enumerate(rows):
                if rank >= 5 and not all_frames.isChecked() and not (side and row['automatic']):
                    continue
                tag = (' ★ Highest score' if rank == 0 else '')+(' · Auto (recommended baseline)' if row['automatic'] else '')
                menu.addItem(f"#{rank+1}   {row['name']}{tag}", rank)
                menu.setItemData(menu.count()-1,
                    f"{row['name']} · {row['exposure']:.5g} s · Score {row['score']:.1f}/100\n{menu.toolTip()}",
                    Qt.ItemDataRole.ToolTipRole)
                if previous == rank or (previous is None and side and (row['automatic'] or (rank==1 and rows[0]['automatic']))):
                    menu.setCurrentIndex(menu.count()-1)
    all_frames.toggled.connect(populate)
    populate()
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText('Use left frame')
    buttons.button(QDialogButtonBox.StandardButton.Ok).setProperty('primary',True)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setToolTip('Continue alignment with the frame selected on the left as the fixed reference.')
    buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip('Stop this attempt and keep the prepared images for reuse.')
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    return rows[menus[0].currentData()]['index'] if dialog.exec() else None
