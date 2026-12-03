"""Native PySide6 desktop application for New Detector."""
from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import cv2
from PySide6.QtCore import QObject, Property, QTimer, Signal, Slot, QUrl
from PySide6.QtGui import QImage
from PySide6.QtQuick import QQuickImageProvider
from PySide6.QtQuickControls2 import QQuickStyle
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).parent
DB = ROOT / "attendance.db"


class CameraProvider(QQuickImageProvider):
    def __init__(self):
        super().__init__(QQuickImageProvider.Image)
        self.image = QImage()

    def requestImage(self, _id, size, requested_size):
        if self.image.isNull():
            return QImage(1280, 720, QImage.Format_RGB888)
        if requested_size.isValid():
            return self.image.scaled(requested_size)
        return self.image


class Backend(QObject):
    changed = Signal()
    imageChanged = Signal()

    def __init__(self, provider):
        super().__init__()
        self.provider = provider
        self.cap = None
        self.detector = None
        self._running = False
        self._body = True
        self._camera_index = 0
        self._employees = []
        self._events = []
        self.refresh()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(50)

    @Property(bool, notify=changed)
    def running(self):
        return self._running

    @Property(bool, notify=changed)
    def bodyOverlay(self):
        return self._body

    @Property(int, notify=changed)
    def cameraIndex(self):
        return self._camera_index

    @Property("QVariantList", constant=True)
    def cameraOptions(self):
        return [0, 1, 2, 3]

    @Property(int, notify=changed)
    def employeeCount(self):
        return len(self._employees)

    @Property(int, notify=changed)
    def activeCount(self):
        return sum(1 for e in self._events if not e["exit_ts"])

    @Property("QVariantList", notify=changed)
    def employees(self):
        return self._employees

    @Property("QVariantList", notify=changed)
    def events(self):
        return self._events

    @Slot()
    def refresh(self):
        if not DB.exists():
            self._employees, self._events = [], []
            self.changed.emit()
            return
        conn = sqlite3.connect(DB)
        conn.row_factory = sqlite3.Row
        self._employees = [dict(x) for x in conn.execute(
            "SELECT id,name,role,department,created_at FROM employees ORDER BY name"
        )]
        self._events = [dict(x) for x in conn.execute(
            """SELECT ev.id,e.name,e.role,e.department,ev.zone,ev.enter_ts,
                      ev.exit_ts,ev.duration_s,ev.confidence
               FROM events ev JOIN employees e ON e.id=ev.employee_id
               ORDER BY ev.id DESC LIMIT 100"""
        )]
        conn.close()
        self.changed.emit()

    @Slot()
    def toggleBody(self):
        self._body = not self._body
        self.changed.emit()

    @Slot()
    def startCamera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(self._camera_index, cv2.CAP_DSHOW)
        self._running = bool(self.cap.isOpened())
        self.changed.emit()

    @Slot(int)
    def setCamera(self, index):
        self.stopCamera()
        self._camera_index = int(index)
        self.startCamera()

    @Slot()
    def stopCamera(self):
        if self.cap:
            self.cap.release()
            self.cap = None
        self._running = False
        self.changed.emit()

    @Slot()
    def startRecognition(self):
        if self.detector and self.detector.poll() is None:
            return
        self.detector = subprocess.Popen(
            [sys.executable, str(ROOT / "run.py")], cwd=ROOT
        )

    @Slot()
    def stopRecognition(self):
        if self.detector and self.detector.poll() is None:
            self.detector.terminate()

    def tick(self):
        if self.cap and self._running:
            ok, frame = self.cap.read()
            if ok:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, channels = frame.shape
                self.provider.image = QImage(
                    frame.data, w, h, channels * w, QImage.Format_RGB888
                ).copy()
                self.imageChanged.emit()
        self.refresh()


def main():
    QQuickStyle.setStyle("Basic")
    app = QApplication(sys.argv)
    provider = CameraProvider()
    backend = Backend(provider)
    engine = QQmlApplicationEngine()
    engine.addImageProvider("camera", provider)
    engine.rootContext().setContextProperty("controller", backend)
    engine.warnings.connect(
        lambda warnings: [print(w.toString().encode("ascii", "replace").decode()) for w in warnings]
    )
    engine.load(QUrl.fromLocalFile(str(ROOT / "qml" / "Main.qml")))
    if not engine.rootObjects():
        return 1
    engine.rootObjects()[0].setProperty("backendRef", backend)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
