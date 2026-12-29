import json
import math
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QAction, QColor, QBrush, QPen, QPainter
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPushButton, QToolButton, QVBoxLayout,
    QWidget, QGraphicsView, QGraphicsScene
)


# Flat-top hexagons, using axial coordinates (q, r).
# The board is stored in logical coordinates; screen pixels are only for rendering.
HEX_SIZE = 28.0
SQRT3 = math.sqrt(3.0)

PALETTE = [
    ("Red", "#d43d55"),
    ("Yellow", "#c5a52a"),
    ("Green", "#168d76"),
    ("Cyan", "#168ca9"),
    ("Purple", "#9144a8"),
    ("Grey", "#778696"),
]


def axial_to_pixel(q: int, r: int, size: float) -> QPointF:
    """Return the centre of a flat-top hex in scene coordinates."""
    x = size * 1.5 * q
    y = size * SQRT3 * (r + q / 2.0)
    return QPointF(x, y)


def pixel_to_axial(x: float, y: float, size: float) -> tuple[int, int]:
    """Convert scene coordinates to the nearest axial hex coordinate."""
    qf = (2.0 / 3.0 * x) / size
    rf = (-1.0 / 3.0 * x + SQRT3 / 3.0 * y) / size

    # Cube-coordinate rounding.
    xf, zf = qf, rf
    yf = -xf - zf
    rx, ry, rz = round(xf), round(yf), round(zf)
    dx, dy, dz = abs(rx - xf), abs(ry - yf), abs(rz - zf)
    if dx > dy and dx > dz:
        rx = -ry - rz
    elif dy > dz:
        ry = -rx - rz
    else:
        rz = -rx - ry
    return int(rx), int(rz)


class HexCanvas(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setSceneRect(-100000, -100000, 200000, 200000)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(QBrush(QColor("#101923")))

        self.cells: dict[tuple[int, int], str] = {}
        self.active_colour = PALETTE[0][1]
        self.paint_mode = "paint"
        self.hex_size = HEX_SIZE
        self._panning = False
        self._pan_start = None
        self._history = []
        self._redo = []

        self.setMinimumSize(600, 450)
        self.resetTransform()
        self.centerOn(0, 0)

    def _snapshot(self):
        self._history.append(dict(self.cells))
        if len(self._history) > 100:
            self._history.pop(0)
        self._redo.clear()

    def undo(self):
        if not self._history:
            return
        self._redo.append(dict(self.cells))
        self.cells = self._history.pop()
        self.viewport().update()

    def redo(self):
        if not self._redo:
            return
        self._history.append(dict(self.cells))
        self.cells = self._redo.pop()
        self.viewport().update()

    def set_colour(self, colour: str):
        self.active_colour = colour
        self.paint_mode = "paint"

    def set_erase(self):
        self.paint_mode = "erase"

    def save_file(self, path: str):
        data = {
            "format": "in-falsus-hex-board",
            "version": 1,
            "hex_orientation": "flat-top",
            "cells": [
                {"q": q, "r": r, "colour": colour}
                for (q, r), colour in sorted(self.cells.items())
            ],
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_file(self, path: str):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != "in-falsus-hex-board":
            raise ValueError("This file is not an In Falsus hex board.")
        loaded = {}
        for cell in data.get("cells", []):
            colour = cell["colour"]
            if not isinstance(cell["q"], int) or not isinstance(cell["r"], int):
                raise ValueError("Invalid cell coordinates.")
            loaded[(cell["q"], cell["r"])] = colour
        self._snapshot()
        self.cells = loaded
        self.viewport().update()

    def _hex_polygon(self, centre: QPointF, size: float):
        points = []
        for i in range(6):
            angle = math.radians(60 * i)
            points.append(QPointF(
                centre.x() + size * math.cos(angle),
                centre.y() + size * math.sin(angle)
            ))
        return points

    def drawBackground(self, painter: QPainter, rect: QRectF):
        painter.fillRect(rect, QColor("#101923"))

        # Draw only the hexes visible in the viewport.
        tl = self.mapToScene(0, 0)
        br = self.mapToScene(self.viewport().width(), self.viewport().height())
        size = self.hex_size
        q_min, r_min = pixel_to_axial(tl.x(), tl.y(), size)
        q_max, r_max = pixel_to_axial(br.x(), br.y(), size)
        margin = 5
        q0, q1 = min(q_min, q_max) - margin, max(q_min, q_max) + margin
        r0, r1 = min(r_min, r_max) - margin, max(r_min, r_max) + margin

        painter.save()
        painter.setPen(QPen(QColor("#263746"), 1.0))
        painter.setBrush(QBrush(QColor("#14212d")))
        for q in range(q0, q1 + 1):
            for r in range(r0, r1 + 1):
                centre = axial_to_pixel(q, r, size)
                polygon = self._hex_polygon(centre, size * 0.96)
                from PySide6.QtGui import QPolygonF
                painter.drawPolygon(QPolygonF(polygon))

        # Coloured cells.
        for (q, r), colour in self.cells.items():
            centre = axial_to_pixel(q, r, size)
            from PySide6.QtGui import QPolygonF
            painter.setPen(QPen(QColor("#d8e1ea"), 1.2))
            painter.setBrush(QBrush(QColor(colour)))
            painter.drawPolygon(QPolygonF(self._hex_polygon(centre, size * 0.91)))

        painter.restore()

    def _apply_at(self, viewport_pos):
        scene_pos = self.mapToScene(viewport_pos)
        q, r = pixel_to_axial(scene_pos.x(), scene_pos.y(), self.hex_size)
        key = (q, r)

        if self.paint_mode == "erase":
            if key in self.cells:
                self._snapshot()
                del self.cells[key]
                self.viewport().update()
        else:
            if self.cells.get(key) != self.active_colour:
                self._snapshot()
                self.cells[key] = self.active_colour
                self.viewport().update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_start = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            if event.button() == Qt.MouseButton.RightButton:
                self.paint_mode = "erase"
            self._apply_at(event.position().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._panning and self._pan_start is not None:
            current = event.position().toPoint()
            delta = current - self._pan_start
            self._pan_start = current
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
            event.accept()
            return
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._apply_at(event.position().toPoint())
        elif event.buttons() & Qt.MouseButton.RightButton:
            self.paint_mode = "erase"
            self._apply_at(event.position().toPoint())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = False
            self._pan_start = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.paint_mode = "paint"
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        current = self.transform().m11()
        if 0.25 <= current * factor <= 4.0:
            self.scale(factor, factor)

    def clear_board(self):
        if self.cells:
            self._snapshot()
            self.cells.clear()
            self.viewport().update()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("In Falsus — Hexagonal Puzzle Editor")
        self.resize(1280, 820)

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        title = QLabel("IN FALSUS  /  HEXAGONAL PUZZLE EDITOR")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #e7edf4; padding: 5px;")
        root_layout.addWidget(title)

        palette_frame = QFrame()
        palette_frame.setObjectName("panel")
        palette_layout = QHBoxLayout(palette_frame)
        palette_layout.setContentsMargins(10, 8, 10, 8)
        palette_layout.addWidget(QLabel("PALETTE"))
        self.palette_group = QButtonGroup(self)
        self.palette_group.setExclusive(True)
        for name, colour in PALETTE:
            button = QToolButton()
            button.setCheckable(True)
            button.setToolTip(name)
            button.setText(name)
            button.setStyleSheet(
                f"QToolButton {{ background: {colour}; color: white; border: 2px solid #263746; "
                "border-radius: 7px; padding: 8px 12px; font-weight: 600; }"
                "QToolButton:checked { border: 3px solid white; }"
            )
            button.clicked.connect(lambda checked=False, c=colour: self.canvas.set_colour(c))
            self.palette_group.addButton(button)
            palette_layout.addWidget(button)
        self.palette_group.buttons()[0].setChecked(True)

        erase = QPushButton("Eraser")
        erase.clicked.connect(self.canvas_erase)
        palette_layout.addWidget(erase)
        palette_layout.addStretch()
        root_layout.addWidget(palette_frame)

        body = QHBoxLayout()
        body.setSpacing(8)

        info = QFrame()
        info.setObjectName("panel")
        info.setFixedWidth(230)
        info_layout = QVBoxLayout(info)
        info_layout.addWidget(QLabel("PUZZLE INFO"))
        info_layout.addWidget(QLabel("Card metadata and region rewards will live here in the next milestone."))
        info_layout.addSpacing(12)
        info_layout.addWidget(QLabel("CONTROLS"))
        controls = QLabel(
            "Left click / drag  Paint\n"
            "Right click / drag  Erase\n"
            "Middle drag  Pan\n"
            "Mouse wheel  Zoom\n"
            "Ctrl+Z / Ctrl+Y  Undo / redo"
        )
        controls.setStyleSheet("color: #aab9c7; line-height: 1.5;")
        info_layout.addWidget(controls)
        info_layout.addStretch()
        body.addWidget(info)

        self.canvas = HexCanvas()
        body.addWidget(self.canvas, 1)
        root_layout.addLayout(body, 1)

        footer = QHBoxLayout()
        self.status = QLabel("Ready — paint cells to define the board.")
        footer.addWidget(self.status, 1)
        undo = QPushButton("Undo")
        undo.clicked.connect(self.canvas.undo)
        redo = QPushButton("Redo")
        redo.clicked.connect(self.canvas.redo)
        clear = QPushButton("Clear grid")
        clear.clicked.connect(self.confirm_clear)
        footer.addWidget(undo)
        footer.addWidget(redo)
        footer.addWidget(clear)
        root_layout.addLayout(footer)

        self.setCentralWidget(root)
        self._make_actions()
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #0c141d; color: #e7edf4; }
            QFrame#panel { background: #172431; border: 1px solid #304354; border-radius: 8px; }
            QLabel { color: #e7edf4; }
            QPushButton { background: #263b4c; border: 1px solid #496174; border-radius: 5px;
                          padding: 7px 12px; color: #f0f5f9; }
            QPushButton:hover { background: #345168; }
        """)

    def canvas_erase(self):
        self.canvas.set_erase()
        self.status.setText("Eraser selected — right-click also erases.")

    def confirm_clear(self):
        if not self.canvas.cells:
            return
        answer = QMessageBox.question(
            self, "Clear grid", "Remove every painted cell?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.canvas.clear_board()

    def _make_actions(self):
        actions = [
            ("Save", "Ctrl+S", self.save_board),
            ("Open", "Ctrl+O", self.open_board),
            ("Undo", "Ctrl+Z", self.canvas.undo),
            ("Redo", "Ctrl+Y", self.canvas.redo),
        ]
        for name, shortcut, callback in actions:
            action = QAction(name, self)
            action.setShortcut(shortcut)
            action.triggered.connect(callback)
            self.addAction(action)

    def save_board(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save hex board", "board.json", "JSON files (*.json)"
        )
        if not path:
            return
        try:
            self.canvas.save_file(path)
            self.status.setText(f"Saved: {Path(path).name}")
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def open_board(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open hex board", "", "JSON files (*.json)"
        )
        if not path:
            return
        try:
            self.canvas.load_file(path)
            self.status.setText(f"Loaded: {Path(path).name}")
        except Exception as exc:
            QMessageBox.critical(self, "Open failed", str(exc))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
