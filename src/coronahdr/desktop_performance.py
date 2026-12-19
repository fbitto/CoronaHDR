"""Desktop controls and low-cost, process-specific stack telemetry."""
import os
import time

from PySide6.QtCore import QSettings, QTimer, QUrl
from PySide6.QtGui import QActionGroup, QDesktopServices
from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox

from .performance import PRESETS, format_size
from .profiling import process_sample


class PerformanceBar(QLabel):
    def __init__(self, menu):
        super().__init__()
        self.setWordWrap(True)
        self.setStyleSheet('background:#161c22; color:#87dbed; padding:7px; border-radius:6px;')
        self.setToolTip('Stack process only. CPU is the percentage of total logical CPU capacity, '
                        'with the equivalent number of fully occupied logical cores in parentheses. RAM is current resident memory. '
                        'Speed follows the current operation. A dash means there is no recent reading.')
        self.hide()
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.refresh)
        self.process = None
        self.worker_pid = None
        self.last = self.progress = self.rate = None
        self.report = None
        settings = QSettings('CoronaHDR', 'CoronaHDR')
        saved = settings.value('performance_preset', 'automatic')
        self.menu = menu.addMenu('Performance')
        self.menu.menuAction().setToolTip('Choose a resource budget, record a detailed profile or open a saved report.')
        self.menu.setToolTipsVisible(True)
        self.choices = QActionGroup(self.menu)
        for key, tip in PRESETS.items():
            action = self.menu.addAction(key.title())
            action.setData(key)
            action.setToolTip(tip + ' Saved on this computer for new and resumed stacks.')
            action.setCheckable(True)
            self.choices.addAction(action)
            action.setChecked(key == (saved if saved in PRESETS else 'automatic'))
        self.choices.triggered.connect(lambda action: settings.setValue('performance_preset', action.data()))
        self.menu.addSeparator()
        self.record = self.menu.addAction('Record performance report')
        self.record.setCheckable(True)
        self.record.setChecked(os.environ.get('CORONAHDR_PROFILE', '1') == '1')
        self.record.setToolTip('Save HTML, CSV and JSON in each temporary job folder this session. Copy them before cleanup.')
        self.open_action = self.menu.addAction('Open performance report…')
        self.open_action.setToolTip('Select a performance.html report. Starts in the last recorded job folder.')
        self.open_action.triggered.connect(self.open_report)

    def open_report(self):
        filename, _ = QFileDialog.getOpenFileName(self, 'Open performance report',
            str(self.report) if self.report else '', 'Performance report (performance.html)')
        if filename and not QDesktopServices.openUrl(QUrl.fromLocalFile(filename)):
            QMessageBox.warning(self, 'Performance report', 'Could not open the report in your browser.')

    def start(self, process, environment, job_path):
        self.process = process
        self.worker_pid = None
        self.logical_cpus = os.cpu_count() or 1
        self.mode = self.choices.checkedAction().data()
        environment.insert('CORONAHDR_PERFORMANCE', self.mode)
        environment.insert('CORONAHDR_PROFILE', '1' if self.record.isChecked() else '0')
        if self.record.isChecked():
            self.report = job_path.parent/'performance.html'
        self.choices.setEnabled(False)
        self.record.setEnabled(False)
        self.last = self.progress = self.rate = None
        self.setText(f'{self.mode.title()}    ·    CPU —    ·    RAM —    ·    Speed —')
        self.show()
        self.timer.start()

    def stop(self):
        self.timer.stop()
        self.process = None
        self.worker_pid = None
        self.choices.setEnabled(True)
        self.record.setEnabled(True)
        self.hide()

    def frame(self, operation):
        if self.progress is None or self.progress[0] != operation:
            self.frame_count = 0
        self.frame_count += 1
        self.advance(operation, self.frame_count, 'frames')

    def set_worker_pid(self, pid):
        if self.worker_pid != pid:
            self.worker_pid = pid
            self.last = None

    def advance(self, operation, completed=None, unit=None):
        """Compare counters only within one stage, never across files or phases."""
        if completed is None:
            self.progress = self.rate = None
            return
        now = time.monotonic()
        if self.progress:
            name, count, start = self.progress
            if name == operation and completed > count:
                if now-start < .25:
                    return
                self.rate = (completed-count)/(now-start), unit
            else:
                self.rate = None
        self.progress = operation, completed, now

    def refresh(self):
        if self.process is None or not (pid := self.worker_pid or self.process.processId()):
            return
        now = time.monotonic()
        cpu = ram = speed = '—'
        try:
            seconds, memory = process_sample(pid)
            ram = format_size(memory)
            if self.last and now > self.last[0] and seconds >= self.last[1]:
                cores = (seconds-self.last[1])/(now-self.last[0])
                cpu = f'{100*cores/self.logical_cpus:.1f}% ({cores:.1f}/{self.logical_cpus} cores)'
            self.last = now, seconds
        except (OSError, AttributeError, ValueError, IndexError):
            self.last = None
        if self.rate and self.progress and now-self.progress[2] < 15:
            value, unit = self.rate
            if unit == 'bytes':
                speed = format_size(value)+'/s'
            elif unit == 'frames':
                speed = f'{value*60:.1f} frames/min'
            else:
                speed = f'{value:,.0f} {unit}/s'
        self.setText(f'{self.mode.title()}    ·    CPU {cpu}    ·    RAM {ram}    ·    Speed {speed}')
