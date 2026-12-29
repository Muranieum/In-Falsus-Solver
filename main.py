import json
import math
import sys
from collections import deque
from pathlib import Path

from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QAction, QColor, QBrush, QPen, QPainter, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPushButton, QToolButton, QVBoxLayout,
    QWidget, QGraphicsView, QGraphicsScene, QSizePolicy,
)


# Flat-top hexagons, using axial coordinates (q, r).
HEX_SIZE = 28.0
SQRT3 = math.sqrt(3.0)
GRID_MIN = -50
GRID_MAX = 49  # 100 x 100 logical cells

PALETTE = [
    ("Red", "#d43d55"),
    ("Yellow", "#c5a52a"),
    ("Green", "#168d76"),
    ("Cyan", "#168ca9"),
    ("Purple", "#9144a8"),
]

DIRECTIONS = ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1))


def axial_to_pixel(q: int, r: int, size: float) -> QPointF:
    return QPointF(size * 1.5 * q, size * SQRT3 * (r + q / 2.0))


def pixel_to_axial(x: float, y: float, size: float) -> tuple[int, int]:
    qf = (2.0 / 3.0 * x) / size
    rf = (-1.0 / 3.0 * x + SQRT3 / 3.0 * y) / size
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
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(QBrush(QColor("#101923")))
        # Keep the canvas clean; panning still works, but scrollbars are hidden.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.cells: dict[tuple[int, int], str] = {}
        self.playable_cells: set[tuple[int, int]] = set()
        self.active_colour = PALETTE[0][1]
        self.erase_mode = False
        self.mode = "bounds"
        self.hex_size = HEX_SIZE
        self._panning = False
        self._pan_start = None
        self._drawing = False
        self._stroke_cells = set()
        self._playable_before_stroke = set()
        self._history = []
        self._redo = []

        # Tight scene bounds for the finite 100 x 100 axial grid.
        corners = [
            axial_to_pixel(q, r, self.hex_size)
            for q, r in (
                (GRID_MIN, GRID_MIN), (GRID_MIN, GRID_MAX),
                (GRID_MAX, GRID_MIN), (GRID_MAX, GRID_MAX),
            )
        ]
        xs = [p.x() for p in corners]
        ys = [p.y() for p in corners]
        pad = self.hex_size * 2
        self.setSceneRect(QRectF(
            min(xs) - pad, min(ys) - pad,
            max(xs) - min(xs) + 2 * pad,
            max(ys) - min(ys) + 2 * pad,
        ))

        self.setMinimumSize(600, 450)
        self.resetTransform()
        self.centerOn(0, 0)

    def _snapshot(self):
        self._history.append((dict(self.cells), set(self.playable_cells)))
        if len(self._history) > 100:
            self._history.pop(0)
        self._redo.clear()

    def undo(self):
        if not self._history:
            return
        self._redo.append((dict(self.cells), set(self.playable_cells)))
        self.cells, self.playable_cells = self._history.pop()
        self.viewport().update()

    def redo(self):
        if not self._redo:
            return
        self._history.append((dict(self.cells), set(self.playable_cells)))
        self.cells, self.playable_cells = self._redo.pop()
        self.viewport().update()

    def set_colour(self, colour: str):
        self.active_colour = colour
        self.erase_mode = False
        self.set_mode("paint")

    def set_mode(self, mode: str):
        self.mode = mode
        self.setCursor(
            Qt.CursorShape.OpenHandCursor if mode == "pan" else Qt.CursorShape.ArrowCursor
        )

    def _inside_grid(self, q: int, r: int) -> bool:
        return GRID_MIN <= q <= GRID_MAX and GRID_MIN <= r <= GRID_MAX

    def _fill_enclosed_regions(self, changed_cells):
        """Fill enclosed regions belonging to the boundary just modified."""
        if not changed_cells:
            return

        # Find all existing playable cells connected to the modified stroke.
        component = set(changed_cells) & self.playable_cells
        queue = deque(component)

        while queue:
            q, r = queue.popleft()

            for dq, dr in DIRECTIONS:
                neighbour = (q + dq, r + dr)

                if neighbour in self.playable_cells and neighbour not in component:
                    component.add(neighbour)
                    queue.append(neighbour)

        if not component:
            return

        # Establish a local bounding box around this component.
        q_values = [q for q, _ in component]
        r_values = [r for _, r in component]

        q_min = max(GRID_MIN, min(q_values) - 1)
        q_max = min(GRID_MAX, max(q_values) + 1)
        r_min = max(GRID_MIN, min(r_values) - 1)
        r_max = min(GRID_MAX, max(r_values) + 1)

        # Flood-fill from the edges, treating only this component as walls.
        outside = set()
        flood = deque()

        for q in range(q_min, q_max + 1):
            for key in ((q, r_min), (q, r_max)):
                if key not in component and key not in outside:
                    outside.add(key)
                    flood.append(key)

        for r in range(r_min, r_max + 1):
            for key in ((q_min, r), (q_max, r)):
                if key not in component and key not in outside:
                    outside.add(key)
                    flood.append(key)

        while flood:
            q, r = flood.popleft()

            for dq, dr in DIRECTIONS:
                neighbour = (q + dq, r + dr)
                nq, nr = neighbour

                if (
                    q_min <= nq <= q_max
                    and r_min <= nr <= r_max
                    and neighbour not in component
                    and neighbour not in outside
                ):
                    outside.add(neighbour)
                    flood.append(neighbour)

        # Fill enclosed cells, but only within this component's bounding box.
        for q in range(q_min, q_max + 1):
            for r in range(r_min, r_max + 1):
                key = (q, r)

                if key not in outside and key not in self.playable_cells:
                    self.playable_cells.add(key)
    def save_file(self, path: str):
        data = {
            "format": "in-falsus-hex-board",
            "version": 2,
            "hex_orientation": "flat-top",
            "playable_cells": [{"q": q, "r": r} for q, r in sorted(self.playable_cells)],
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
            q, r = cell["q"], cell["r"]
            if not isinstance(q, int) or not isinstance(r, int) or not self._inside_grid(q, r):
                raise ValueError("Invalid or out-of-range cell coordinates in file.")
            loaded[(q, r)] = cell["colour"]
        playable = set()
        for cell in data.get("playable_cells", []):
            q, r = cell.get("q"), cell.get("r")
            if not isinstance(q, int) or not isinstance(r, int) or not self._inside_grid(q, r):
                raise ValueError("Invalid or out-of-range playable-cell coordinates in file.")
            playable.add((q, r))
        if "playable_cells" not in data:
            playable = set(loaded)
        self._snapshot()
        self.cells = loaded
        self.playable_cells = playable
        self.viewport().update()

    def _hex_polygon(self, centre: QPointF, size: float):
        return [
            QPointF(
                centre.x() + size * math.cos(math.radians(60 * i)),
                centre.y() + size * math.sin(math.radians(60 * i)),
            )
            for i in range(6)
        ]

    def drawBackground(self, painter: QPainter, rect: QRectF):
        painter.fillRect(rect, QColor("#101923"))
        corners = [
            self.mapToScene(0, 0),
            self.mapToScene(self.viewport().width(), 0),
            self.mapToScene(0, self.viewport().height()),
            self.mapToScene(self.viewport().width(), self.viewport().height()),
        ]
        axial = [pixel_to_axial(p.x(), p.y(), self.hex_size) for p in corners]
        q0 = max(GRID_MIN, min(q for q, _ in axial) - 3)
        q1 = min(GRID_MAX, max(q for q, _ in axial) + 3)
        r0 = max(GRID_MIN, min(r for _, r in axial) - 3)
        r1 = min(GRID_MAX, max(r for _, r in axial) + 3)

        painter.save()
        for q in range(q0, q1 + 1):
            for r in range(r0, r1 + 1):
                centre = axial_to_pixel(q, r, self.hex_size)
                if (q, r) in self.playable_cells:
                    fill, edge = QColor("#263d4b"), QColor("#6d8799")
                else:
                    fill, edge = QColor("#111b25"), QColor("#263746")
                painter.setPen(QPen(edge, 1.0))
                painter.setBrush(QBrush(fill))
                painter.drawPolygon(QPolygonF(self._hex_polygon(centre, self.hex_size * 0.96)))

        for (q, r), colour in self.cells.items():
            centre = axial_to_pixel(q, r, self.hex_size)
            painter.setPen(QPen(QColor("#d8e1ea"), 1.2))
            painter.setBrush(QBrush(QColor(colour)))
            painter.drawPolygon(QPolygonF(self._hex_polygon(centre, self.hex_size * 0.91)))
        painter.restore()

    def _apply_at(self, viewport_pos):
        scene_pos = self.mapToScene(viewport_pos)
        q, r = pixel_to_axial(scene_pos.x(), scene_pos.y(), self.hex_size)
        key = (q, r)

        if not self._inside_grid(q, r):
            return

        changed = False

        if self.mode == "bounds":
            if self.erase_mode:
                if key in self.playable_cells:
                    self.playable_cells.discard(key)
                    self.cells.pop(key, None)
                    changed = True
            else:
                if key not in self.playable_cells:
                    self.playable_cells.add(key)
                    self._stroke_cells.add(key)
                    changed = True

        elif self.mode == "paint" and key in self.playable_cells:
            if self.erase_mode:
                if key in self.cells:
                    self.cells.pop(key, None)
                    changed = True
            elif self.cells.get(key) != self.active_colour:
                self.cells[key] = self.active_colour
                changed = True

        if changed:
            self.viewport().update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self._panning = True
            self._pan_start = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            if self.mode == "pan":
                self._panning = True
                self._pan_start = event.position().toPoint()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
            self._snapshot()
            self._drawing = True
            self._stroke_cells = set()
            self._playable_before_stroke = set(self.playable_cells)
            self._apply_at(event.position().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._panning and self._pan_start is not None:
            current = event.position().toPoint()
            delta = current - self._pan_start
            self._pan_start = current
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        if self._drawing and (event.buttons() & Qt.MouseButton.LeftButton):
            self._apply_at(event.position().toPoint())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._drawing:
            self._drawing = False
            if self.mode == "bounds" and not self.erase_mode:
                self._fill_enclosed_regions(self._stroke_cells)
                self.viewport().update()
            self._stroke_cells.clear()
            self._playable_before_stroke.clear()
            event.accept()
            return
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton) and self._panning:
            self._panning = False
            self._pan_start = None
            self.setCursor(
                Qt.CursorShape.OpenHandCursor if self.mode == "pan" else Qt.CursorShape.ArrowCursor
            )
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        current = self.transform().m11()
        if 0.25 <= current * factor <= 4.0:
            self.scale(factor, factor)

    def clear_board(self):
        if self.cells or self.playable_cells:
            self._snapshot()
            self.cells.clear()
            self.playable_cells.clear()
            self.viewport().update()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("In Falsus Editor")
        self.resize(1280, 820)

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        title = QLabel("IN FALSUS  /  HEXAGONAL PUZZLE EDITOR")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #e7edf4; padding: 5px;")
        root_layout.addWidget(title)

        toolbar = QFrame()
        toolbar.setObjectName("panel")
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(10, 8, 10, 8)
        toolbar_layout.setSpacing(8)

        toolbar_layout.addWidget(QLabel("TOOLS"))
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_buttons = {}
        for label, mode, shortcut in (
            ("Bounds (A)", "bounds", "A"),
            ("Paint (S)", "paint", "S"),
            ("Pan (D)", "pan", "D"),
        ):
            button = QToolButton()
            button.setText(label)
            button.setCheckable(True)
            button.setToolTip(f"{label} — press {shortcut}")
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            button.setStyleSheet("""
                QToolButton { background: #263b4c; color: #f0f5f9; border: 2px solid #496174;
                              border-radius: 7px; padding: 8px 12px; font-weight: 600; }
                QToolButton:checked { background: #345b73; border: 2px solid #ffffff; }
                QToolButton:hover { background: #3a5367; }
            """)
            button.clicked.connect(lambda checked=False, m=mode: self.select_mode(m))
            self.mode_group.addButton(button)
            toolbar_layout.addWidget(button, 1)
            self.mode_buttons[mode] = button
        self.mode_buttons["bounds"].setChecked(True)

        toolbar_layout.addSpacing(12)
        toolbar_layout.addWidget(QLabel("PALETTE"))
        self.palette_group = QButtonGroup(self)
        self.palette_group.setExclusive(True)
        self.colour_buttons = {}
        for name, colour in PALETTE:
            button = QToolButton()
            button.setText(name)
            button.setCheckable(True)
            button.setToolTip(name)
            button.setStyleSheet(
                f"QToolButton {{ background: {colour}; color: #ffffff; border: 2px solid #263746; "
                "border-radius: 7px; padding: 8px 12px; font-weight: 600; }"
                "QToolButton:checked { border: 3px solid white; }"
            )
            button.clicked.connect(lambda checked=False, c=colour: self.select_colour(c))
            self.palette_group.addButton(button)
            toolbar_layout.addWidget(button)
            self.colour_buttons[colour] = button
        self.colour_buttons[PALETTE[0][1]].setChecked(True)

        self.eraser_button = QToolButton()
        self.eraser_button.setText("Eraser")
        self.eraser_button.setCheckable(True)
        self.eraser_button.setToolTip("Erase colours in Paint mode or playable cells in Bounds mode")
        self.eraser_button.setStyleSheet("""
            QToolButton { background: #344454; color: #ffffff; border: 2px solid #71869a;
                          border-radius: 7px; padding: 8px 12px; font-weight: 700; }
            QToolButton:checked { background: #8a3946; color: #ffffff; border: 3px solid #ffffff; }
            QToolButton:hover { background: #4a6074; color: #ffffff; }
        """)
        self.eraser_button.clicked.connect(self.select_eraser)
        toolbar_layout.addWidget(self.eraser_button)
        toolbar_layout.addStretch(1)
        root_layout.addWidget(toolbar)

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
            "A  Bounds mode\n"
            "S  Paint mode\n"
            "D  Pan mode\n"
            "Left-drag  Use selected tool\n"
            "Right-drag  Pan\n"
            "Eraser  Remove bounds or colour\n"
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
        self.status = QLabel("Bounds mode — draw a closed outline to fill its interior. Eraser removes bounds or colour.")
        footer.addWidget(self.status, 1)
        undo = QPushButton("Undo")
        undo.clicked.connect(self.canvas.undo)
        redo = QPushButton("Redo")
        redo.clicked.connect(self.canvas.redo)
        clear = QPushButton("Clear board")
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

    def select_colour(self, colour):
        self.canvas.set_colour(colour)
        self.eraser_button.setChecked(False)
        self.select_mode("paint")

    def select_eraser(self):
        active = not self.canvas.erase_mode
        self.canvas.erase_mode = active
        self.eraser_button.setChecked(active)

        if active:
            self.status.setText(
                "Eraser selected — removes playable cells in Bounds mode or colours in Paint mode."
            )
        else:
            self.status.setText(
                f"{self.canvas.mode.capitalize()} mode — eraser disabled."
            )

    def select_mode(self, mode):
        # Bounds mode always starts with the normal drawing tool, not the eraser.
        if mode == "bounds":
            self.canvas.erase_mode = False
            self.eraser_button.setChecked(False)
        self.canvas.set_mode(mode)
        self.canvas.erase_mode = False
        self.eraser_button.setChecked(False)
        self.mode_buttons[mode].setChecked(True)
        descriptions = {
            "bounds": "Bounds mode — draw closed outlines to fill islands; eraser removes playable cells.",
            "paint": "Paint mode — colour playable cells; select Eraser to remove colour.",
            "pan": "Pan mode — left-drag to move; right-drag pans in any mode.",
        }
        self.status.setText(descriptions[mode])

    def confirm_clear(self):
        if not self.canvas.cells and not self.canvas.playable_cells:
            return
        answer = QMessageBox.question(
            self, "Clear board", "Remove every painted cell and playable bound?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.canvas.clear_board()

    def _make_actions(self):
        actions = [
            ("Save", "Ctrl+S", self.save_board),
            ("Open", "Ctrl+O", self.open_board),
            ("Undo", "Ctrl+Z", self.canvas.undo),
            ("Redo", "Ctrl+Y", self.canvas.redo),
            ("Paint mode", "S", lambda: self.select_mode("paint")),
            ("Pan mode", "D", lambda: self.select_mode("pan")),
            ("Bounds mode", "A", lambda: self.select_mode("bounds")),
        ]
        for name, shortcut, callback in actions:
            action = QAction(name, self)
            action.setShortcut(shortcut)
            action.triggered.connect(callback)
            self.addAction(action)

    def save_board(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save hex board", "board.json", "JSON files (*.json)")
        if not path:
            return
        try:
            self.canvas.save_file(path)
            self.status.setText(f"Saved: {Path(path).name}")
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def open_board(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open hex board", "", "JSON files (*.json)")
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
