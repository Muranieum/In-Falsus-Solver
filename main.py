import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QAction, QColor, QBrush, QPen, QPainter, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPushButton, QToolButton, QVBoxLayout,
    QWidget, QGraphicsView, QGraphicsScene, QSizePolicy, QSpinBox, QCheckBox, QComboBox, QLineEdit,
    QDialog, QListWidget, QListWidgetItem, QTextEdit,
)


from solver import Board, Region, RegionStats, PenaltyTolerances, DesiredOutcome, available_piece_types
from search import solve as solve_primary, SearchConfig as PrimarySearchConfig
try:
    from search2 import solve as solve_debug, SearchConfig as DebugSearchConfig
    SEARCH2_AVAILABLE = True
    SEARCH2_IMPORT_ERROR = None
except ModuleNotFoundError as exc:
    if exc.name != "search2":
        raise
    solve_debug = None
    DebugSearchConfig = None
    SEARCH2_AVAILABLE = False
    SEARCH2_IMPORT_ERROR = exc
from solution_preview import SolutionPreviewDialog


# Flat-top hexagons, using axial coordinates (q, r).
HEX_SIZE = 28.0
SQRT3 = math.sqrt(3.0)
GRID_MIN = -50
GRID_MAX = 49  # 100 x 100 logical cells

PALETTE = [
    ("Red", "#d43d55"),
    ("Yellow", "#c5a52a"),
    ("Green", "#168d76"),
    ("Blue", "#168ca9"),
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
    region_selected = Signal(object, object)  # region cells, stable anchor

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
        self.selected_region = set()
        self.region_stats = {}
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
        self.setCursor(Qt.CursorShape.OpenHandCursor if mode == "select" else Qt.CursorShape.ArrowCursor)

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
    def save_file(self, path: str, conditions=None):
        data = {
            "format": "in-falsus-hex-board",
            "version": 6,
            "hex_orientation": "flat-top",
            "conditions": conditions or {"iota_available": 16, "penalties": {"out_of_bounds": 0, "overlap": 0, "disconnect": 0}},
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
        self.selected_region = set()
        self.region_stats = {}
        self.viewport().update()
        return data.get("conditions", {"iota_available": 0, "penalties": {"out_of_bounds": 0, "overlap": 0, "disconnect": 0}})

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

        if self.selected_region:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#ffffff"), 3.0))
            for q, r in self.selected_region:
                centre = axial_to_pixel(q, r, self.hex_size)
                painter.drawPolygon(QPolygonF(self._hex_polygon(centre, self.hex_size * 0.96)))
        painter.restore()

    def _region_at(self, key):
        """Return the same-colour connected component containing key."""
        colour = self.cells.get(key)
        if colour is None:
            return set()

        region = {key}
        queue = deque([key])
        while queue:
            q, r = queue.popleft()
            for dq, dr in DIRECTIONS:
                neighbour = (q + dq, r + dr)
                if neighbour not in region and self.cells.get(neighbour) == colour:
                    region.add(neighbour)
                    queue.append(neighbour)
        return region

    def _select_region_at(self, viewport_pos):
        scene_pos = self.mapToScene(viewport_pos)
        key = pixel_to_axial(scene_pos.x(), scene_pos.y(), self.hex_size)
        region = self._region_at(key)
        self.selected_region = region
        anchor = min(region) if region else None
        self.region_selected.emit(region, anchor)
        self.viewport().update()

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
            if self.mode == "select":
                self._select_region_at(event.position().toPoint())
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
                Qt.CursorShape.OpenHandCursor if self.mode == "select" else Qt.CursorShape.ArrowCursor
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
            self.selected_region.clear()
            self.region_stats.clear()
            self.viewport().update()


class MainWindow(QMainWindow):
    def __init__(self, debug_enabled=False):
        super().__init__()
        self.setWindowTitle("In Falsus Editor")
        self.resize(1500, 900)

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        title = QLabel("IN FALSUS EDITOR")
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
            ("Select (D)", "select", "D"),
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
        info.setFixedWidth(250)
        info_layout = QVBoxLayout(info)
        info_layout.setContentsMargins(12, 12, 12, 12)
        info_layout.setSpacing(8)

        heading = QLabel("PUZZLE CONDITIONS")
        heading.setStyleSheet("font-size: 13px; font-weight: 700; color: #e7edf4;")
        info_layout.addWidget(heading)

        presets_heading = QLabel("CARD PRESETS")
        presets_heading.setStyleSheet("font-weight: 600; color: #8fa8b9; margin-top: 5px;")
        info_layout.addWidget(presets_heading)

        self.preset_name_edit = QLineEdit()
        self.preset_name_edit.setPlaceholderText("Card name")
        self.preset_name_edit.setStyleSheet(
            "QLineEdit { background: #0f1b26; color: #f0f5f9; "
            "border: 1px solid #496174; border-radius: 4px; padding: 5px; }"
        )
        info_layout.addWidget(self.preset_name_edit)

        self.preset_combo = QComboBox()
        self.preset_combo.setPlaceholderText("Select saved card")
        self.preset_combo.setStyleSheet(
            "QComboBox { background: #0f1b26; color: #f0f5f9; "
            "border: 1px solid #496174; border-radius: 4px; padding: 5px; }"
        )
        self.preset_combo.currentTextChanged.connect(self.load_card_preset)
        info_layout.addWidget(self.preset_combo)

        self.save_preset_button = QPushButton("Save card preset")
        self.save_preset_button.clicked.connect(self.save_card_preset)
        info_layout.addWidget(self.save_preset_button)

        self.delete_preset_button = QPushButton("Delete selected preset")
        self.delete_preset_button.setStyleSheet(
            "QPushButton { background: #63313b; border: 1px solid #96505b; "
            "border-radius: 5px; padding: 7px 12px; color: #ffffff; }"
            "QPushButton:hover { background: #7a3b48; }"
        )
        self.delete_preset_button.clicked.connect(self.delete_card_preset)
        info_layout.addWidget(self.delete_preset_button)

        def add_condition_row(label_text, minimum=0, maximum=999, value=0):
            row = QHBoxLayout()
            label = QLabel(label_text)
            label.setStyleSheet("color: #c5d2dd;")
            spin = QSpinBox()
            spin.setRange(minimum, maximum)
            spin.setValue(value)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            spin.setMinimumWidth(76)
            spin.setStyleSheet(
                "QSpinBox { background: #0f1b26; color: #f0f5f9; "
                "border: 1px solid #496174; border-radius: 4px; padding: 4px; }"
            )
            row.addWidget(label, 1)
            row.addWidget(spin)
            info_layout.addLayout(row)
            return spin

        iota_heading = QLabel("IOTA AVAILABLE")
        iota_heading.setStyleSheet("font-weight: 600; color: #8fa8b9; margin-top: 5px;")
        info_layout.addWidget(iota_heading)
        self.iota_spin = add_condition_row("Number of Iota", 0, 999, 0)

        penalties_heading = QLabel("PENALTY TOLERANCES")
        penalties_heading.setStyleSheet("font-weight: 600; color: #8fa8b9; margin-top: 8px;")
        info_layout.addWidget(penalties_heading)
        self.out_of_bounds_spin = add_condition_row("Out of Bounds", 0, 999, 0)
        self.overlap_spin = add_condition_row("Overlap", 0, 999, 0)
        self.disconnect_spin = add_condition_row("Disconnect", 0, 999, 0)

        region_heading = QLabel("SELECTED REGION STATS")
        region_heading.setStyleSheet("font-weight: 600; color: #8fa8b9; margin-top: 10px;")
        info_layout.addWidget(region_heading)

        self.selected_region_label = QLabel("No region selected")
        self.selected_region_label.setWordWrap(True)
        self.selected_region_label.setStyleSheet("color: #aab9c7;")
        info_layout.addWidget(self.selected_region_label)

        def add_region_stat_row(label_text, minimum, maximum):
            row = QHBoxLayout()
            label = QLabel(label_text)
            label.setStyleSheet("color: #c5d2dd;")
            spin = QSpinBox()
            spin.setRange(minimum, maximum)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            spin.setMinimumWidth(76)
            spin.setStyleSheet(
                "QSpinBox { background: #0f1b26; color: #f0f5f9; "
                "border: 1px solid #496174; border-radius: 4px; padding: 4px; }"
            )
            row.addWidget(label, 1)
            row.addWidget(spin)
            info_layout.addLayout(row)
            return spin

        self.region_power_spin = add_region_stat_row("Power", 0, 10000)
        self.region_defence_spin = add_region_stat_row("Defence", 0, 10000)
        self.region_trait_spin = add_region_stat_row("Trait slots", 0, 3)

        def add_region_range_row(label_text):
            row = QHBoxLayout()
            label = QLabel(label_text)
            label.setStyleSheet("color: #c5d2dd;")
            spin = QSpinBox()
            spin.setRange(0, 5)
            spin.setValue(0)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            spin.setMinimumWidth(76)
            spin.setStyleSheet(
                "QSpinBox { background: #0f1b26; color: #f0f5f9; "
                "border: 1px solid #496174; border-radius: 4px; padding: 4px; }"
            )
            row.addWidget(label, 1)
            row.addWidget(spin)
            info_layout.addLayout(row)
            return spin

        self.region_left_range_spin = add_region_range_row("Left range")
        self.region_right_range_spin = add_region_range_row("Right range")

        colour_row = QHBoxLayout()
        colour_label = QLabel("Colour change")
        colour_label.setStyleSheet("color: #c5d2dd;")
        self.region_colour_change = QComboBox()
        self.region_colour_change.addItems(["None"] + [name for name, _ in PALETTE])
        self.region_colour_change.setStyleSheet(
            "QComboBox { background: #0f1b26; color: #f0f5f9; "
            "border: 1px solid #496174; border-radius: 4px; padding: 4px; }"
        )
        colour_row.addWidget(colour_label, 1)
        colour_row.addWidget(self.region_colour_change)
        info_layout.addLayout(colour_row)

        for control in (
            self.region_power_spin, self.region_defence_spin, self.region_trait_spin,
            self.region_left_range_spin, self.region_right_range_spin, self.region_colour_change
        ):
            if isinstance(control, QSpinBox):
                control.valueChanged.connect(self.save_selected_region_stats)
            else:
                control.currentTextChanged.connect(self.save_selected_region_stats)

        info_layout.addSpacing(10)
        controls_heading = QLabel("CONTROLS")
        controls_heading.setStyleSheet("font-weight: 600; color: #8fa8b9;")
        info_layout.addWidget(controls_heading)
        controls = QLabel(
            "A  Bounds mode\n"
            "S  Paint mode\n"
            "D  Select mode\n"
            "Left-click  Select a coloured region\n"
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
        self.canvas.region_selected.connect(self.load_selected_region_stats)
        body.addWidget(self.canvas, 1)

        # Desired outcome panel: each checked requirement is enforced together.
        desired = QFrame()
        desired.setObjectName("panel")
        desired.setFixedWidth(250)
        desired_layout = QVBoxLayout(desired)
        desired_layout.setContentsMargins(12, 12, 12, 12)
        desired_layout.setSpacing(9)

        desired_heading = QLabel("DESIRED OUTCOME")
        desired_heading.setStyleSheet("font-size: 13px; font-weight: 700; color: #e7edf4;")
        desired_layout.addWidget(desired_heading)

        desired_note = QLabel("Enable each requirement the solver must satisfy.")
        desired_note.setWordWrap(True)
        desired_note.setStyleSheet("color: #8fa8b9;")
        desired_layout.addWidget(desired_note)

        def add_target_row(label_text, minimum, maximum, default=0):
            row = QHBoxLayout()
            label = QLabel(label_text)
            label.setStyleSheet("color: #c5d2dd;")
            spin = QSpinBox()
            spin.setRange(minimum, maximum)
            spin.setValue(default)
            spin.setMinimumWidth(64)
            spin.setStyleSheet(
                "QSpinBox { background: #0f1b26; color: #f0f5f9; "
                "border: 1px solid #496174; border-radius: 4px; padding: 4px; }"
            )
            row.addWidget(label, 1)
            row.addWidget(spin)
            desired_layout.addLayout(row)
            return spin

        # Zero means the requirement is not requested.
        self.trait_target_spin = add_target_row("Trait slots", 0, 3, 0)
        self.left_range_spin = add_target_row("Left range", 0, 5, 0)
        self.right_range_spin = add_target_row("Right range", 0, 5, 0)

        colour_row = QHBoxLayout()
        colour_label = QLabel("Colour change")
        colour_label.setStyleSheet("color: #c5d2dd;")
        self.colour_change_combo = QComboBox()
        self.colour_change_combo.addItems(["None"] + [name for name, _ in PALETTE])
        self.colour_change_combo.setCurrentText("None")
        self.colour_change_combo.setStyleSheet(
            "QComboBox { background: #0f1b26; color: #f0f5f9; "
            "border: 1px solid #496174; border-radius: 4px; padding: 4px; }"
        )
        colour_row.addWidget(colour_label, 1)
        colour_row.addWidget(self.colour_change_combo)
        desired_layout.addLayout(colour_row)

        desired_layout.addStretch()
        self.calculate_button = QPushButton("Calculate")
        self.calculate_button.setMinimumHeight(38)
        self.calculate_button.setStyleSheet(
            "QPushButton { background: #287b68; border: 1px solid #55ad96; "
            "border-radius: 5px; padding: 8px 12px; color: white; font-weight: 700; }"
            "QPushButton:hover { background: #32947c; }"
        )
        self.calculate_button.clicked.connect(
            lambda: self.calculate_solution(use_debug_search=False)
        )
        desired_layout.addWidget(self.calculate_button)

        self.debug_calculate_button = None
        if debug_enabled and SEARCH2_AVAILABLE:
            self.debug_calculate_button = QPushButton("Debug Calculate (search2.py)")
            self.debug_calculate_button.setMinimumHeight(34)
            self.debug_calculate_button.setStyleSheet(
                "QPushButton { background: #344b65; border: 1px solid #6685a3; "
                "border-radius: 5px; padding: 7px 12px; color: white; font-weight: 600; }"
                "QPushButton:hover { background: #405e7d; }"
            )
            self.debug_calculate_button.clicked.connect(
                lambda: self.calculate_solution(use_debug_search=True)
            )
            desired_layout.addWidget(self.debug_calculate_button)
        body.addWidget(desired)
        root_layout.addLayout(body, 1)

        # Piece availability sits below the board and spans the main workspace.
        pieces_panel = QFrame()
        pieces_panel.setObjectName("panel")
        pieces_layout = QVBoxLayout(pieces_panel)
        pieces_layout.setContentsMargins(12, 8, 12, 8)
        pieces_layout.setSpacing(6)

        pieces_heading = QLabel("PIECES AVAILABLE")
        pieces_heading.setStyleSheet("font-size: 13px; font-weight: 700; color: #e7edf4;")
        pieces_layout.addWidget(pieces_heading)

        pieces_grid = QHBoxLayout()
        pieces_grid.setSpacing(18)
        self.piece_availability = {}
        for colour_name, _ in PALETTE:
            colour_column = QVBoxLayout()
            colour_label = QLabel(colour_name)
            colour_label.setStyleSheet("font-weight: 600; color: #c5d2dd;")
            colour_column.addWidget(colour_label)

            base_check = QCheckBox("Base")
            extended_check = QCheckBox("Extended")
            base_check.setChecked(True)
            extended_check.setChecked(True)
            colour_column.addWidget(base_check)
            colour_column.addWidget(extended_check)
            pieces_grid.addLayout(colour_column)
            self.piece_availability[colour_name] = {
                "base": base_check,
                "extended": extended_check,
            }

        pieces_grid.addStretch(1)
        pieces_layout.addLayout(pieces_grid)
        root_layout.addWidget(pieces_panel)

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
        self._loading_presets = False
        self.preset_file = Path(__file__).with_name("card_presets.json")
        self.refresh_card_presets()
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
            "select": "Select mode — click a coloured region to edit its stats; right-drag pans.",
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
            ("Select mode", "D", lambda: self.select_mode("select")),
            ("Bounds mode", "A", lambda: self.select_mode("bounds")),
        ]
        for name, shortcut, callback in actions:
            action = QAction(name, self)
            action.setShortcut(shortcut)
            action.triggered.connect(callback)
            self.addAction(action)

    def get_conditions(self):
        return {
            "iota_available": self.iota_spin.value(),
            "penalties": {
                "out_of_bounds": self.out_of_bounds_spin.value(),
                "overlap": self.overlap_spin.value(),
                "disconnect": self.disconnect_spin.value(),
            },
            "piece_availability": {
                colour: {
                    "base": controls["base"].isChecked(),
                    "extended": controls["extended"].isChecked(),
                }
                for colour, controls in self.piece_availability.items()
            },
            "region_stats": {
                f"{q},{r}": stats for (q, r), stats in self.canvas.region_stats.items()
            },
            "desired_outcome": {
                "trait_slots": self.trait_target_spin.value(),
                "left_range": self.left_range_spin.value(),
                "right_range": self.right_range_spin.value(),
                "colour_change": self.colour_change_combo.currentText(),
            },
        }

    def set_conditions(self, conditions):
        penalties = conditions.get("penalties", {})
        self.iota_spin.setValue(int(conditions.get("iota_available", 0)))
        self.out_of_bounds_spin.setValue(int(penalties.get("out_of_bounds", 0)))
        self.overlap_spin.setValue(int(penalties.get("overlap", 0)))
        self.disconnect_spin.setValue(int(penalties.get("disconnect", 0)))

        availability = conditions.get("piece_availability", {})
        for colour, controls in self.piece_availability.items():
            saved = availability.get(colour, {})
            controls["base"].setChecked(bool(saved.get("base", True)))
            controls["extended"].setChecked(bool(saved.get("extended", True)))

        self.canvas.region_stats = {}
        for key, stats in conditions.get("region_stats", {}).items():
            try:
                q_text, r_text = key.split(",", 1)
                self.canvas.region_stats[(int(q_text), int(r_text))] = dict(stats)
            except (ValueError, TypeError):
                continue

        desired = conditions.get("desired_outcome", {})
        self.trait_target_spin.setValue(int(desired.get("trait_slots", 0)))
        self.left_range_spin.setValue(int(desired.get("left_range", 0)))
        self.right_range_spin.setValue(int(desired.get("right_range", 0)))
        colour_name = desired.get("colour_change", "None")
        index = self.colour_change_combo.findText(colour_name)
        self.colour_change_combo.setCurrentIndex(index if index >= 0 else 0)

    def load_selected_region_stats(self, region, anchor):
        self._loading_region_stats = True
        self._selected_region_anchor = anchor
        if not region:
            self.selected_region_label.setText("No coloured region selected")
            values = {}
        else:
            colour_value = self.canvas.cells.get(anchor)
            colour_name = next(
                (name for name, value in PALETTE if value.lower() == str(colour_value).lower()),
                "Unknown"
            )
            self.selected_region_label.setText(
                f"{colour_name} region — {len(region)} cell(s)"
            )
            values = self.canvas.region_stats.get(anchor, {})

        self.region_power_spin.setValue(int(values.get("power", 0)))
        self.region_defence_spin.setValue(int(values.get("defence", 0)))
        self.region_trait_spin.setValue(int(values.get("trait", 0)))
        self.region_left_range_spin.setValue(
            int(values.get("left_range", values.get("range_value", 0)
                           if values.get("range_side") == "Left" else 0))
        )
        self.region_right_range_spin.setValue(
            int(values.get("right_range", values.get("range_value", 0)
                           if values.get("range_side") == "Right" else 0))
        )
        self.region_colour_change.setCurrentText(values.get("colour_change", "None"))
        enabled = bool(region)
        for control in (
            self.region_power_spin, self.region_defence_spin, self.region_trait_spin,
            self.region_left_range_spin, self.region_right_range_spin, self.region_colour_change
        ):
            control.setEnabled(enabled)
        self._loading_region_stats = False

    def save_selected_region_stats(self, *_):
        if getattr(self, "_loading_region_stats", False):
            return
        anchor = getattr(self, "_selected_region_anchor", None)
        if anchor is None or not self.canvas.selected_region:
            return
        self.canvas.region_stats[anchor] = {
            "power": self.region_power_spin.value(),
            "defence": self.region_defence_spin.value(),
            "trait": self.region_trait_spin.value(),
            "left_range": self.region_left_range_spin.value(),
            "right_range": self.region_right_range_spin.value(),
            "colour_change": self.region_colour_change.currentText(),
        }

    def _read_card_presets(self):
        if not self.preset_file.exists():
            return {}
        try:
            data = json.loads(self.preset_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read card presets: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("Card preset file has an invalid format.")
        return data

    def _write_card_presets(self, presets):
        self.preset_file.write_text(
            json.dumps(presets, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def refresh_card_presets(self, selected_name=None):
        presets = self._read_card_presets()
        self._loading_presets = True
        self.preset_combo.clear()
        self.preset_combo.addItem("Select saved card…")
        for name in sorted(presets, key=str.casefold):
            self.preset_combo.addItem(name)
        index = self.preset_combo.findText(selected_name) if selected_name else 0
        self.preset_combo.setCurrentIndex(max(0, index))
        self._loading_presets = False

    def save_card_preset(self):
        name = self.preset_name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "Card name required", "Enter a name for this card preset.")
            self.preset_name_edit.setFocus()
            return

        try:
            presets = self._read_card_presets()
            if name in presets:
                answer = QMessageBox.question(
                    self,
                    "Overwrite card preset?",
                    f'A card preset named "{name}" already exists. Overwrite it?',
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return

            presets[name] = {
                "playable_cells": [
                    {"q": q, "r": r} for q, r in sorted(self.canvas.playable_cells)
                ],
                "cells": [
                    {"q": q, "r": r, "colour": colour}
                    for (q, r), colour in sorted(self.canvas.cells.items())
                ],
                "region_stats": {
                    f"{q},{r}": stats
                    for (q, r), stats in self.canvas.region_stats.items()
                },
            }
            self._write_card_presets(presets)
            self.refresh_card_presets(name)
            self.status.setText(f'Saved card preset: {name}')
        except Exception as exc:
            QMessageBox.critical(self, "Preset save failed", str(exc))

    def delete_card_preset(self):
        name = self.preset_combo.currentText()
        if not name or name == "Select saved card…":
            QMessageBox.information(
                self, "No preset selected", "Select a saved card preset to delete."
            )
            return

        answer = QMessageBox.question(
            self,
            "Delete card preset?",
            f'Are you sure you want to permanently delete "{name}"?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        try:
            presets = self._read_card_presets()
            if name not in presets:
                self.refresh_card_presets()
                return
            del presets[name]
            self._write_card_presets(presets)
            self.refresh_card_presets()
            self.preset_name_edit.clear()
            self.status.setText(f'Deleted card preset: {name}')
        except Exception as exc:
            QMessageBox.critical(self, "Preset deletion failed", str(exc))

    def load_card_preset(self, name):
        if self._loading_presets or not name or name == "Select saved card…":
            return
        try:
            presets = self._read_card_presets()
            preset = presets.get(name)
            if preset is None:
                return

            cells = {}
            for cell in preset.get("cells", []):
                q, r = cell["q"], cell["r"]
                if not isinstance(q, int) or not isinstance(r, int) or not self.canvas._inside_grid(q, r):
                    raise ValueError("Preset contains invalid cell coordinates.")
                colour = cell["colour"]
                if colour not in {value for _, value in PALETTE}:
                    raise ValueError("Preset contains an unknown cell colour.")
                cells[(q, r)] = colour

            playable = set()
            for cell in preset.get("playable_cells", []):
                q, r = cell["q"], cell["r"]
                if not isinstance(q, int) or not isinstance(r, int) or not self.canvas._inside_grid(q, r):
                    raise ValueError("Preset contains invalid playable-cell coordinates.")
                playable.add((q, r))

            region_stats = {}
            for key, stats in preset.get("region_stats", {}).items():
                q_text, r_text = key.split(",", 1)
                anchor = (int(q_text), int(r_text))
                if anchor not in cells:
                    continue
                region_stats[anchor] = dict(stats)

            self.canvas._snapshot()
            self.canvas.cells = cells
            self.canvas.playable_cells = playable
            self.canvas.region_stats = region_stats
            self.canvas.selected_region = set()
            self.canvas._history.clear()
            self.canvas._redo.clear()
            self.canvas.viewport().update()
            self.load_selected_region_stats(set(), None)
            self.preset_name_edit.setText(name)
            self.status.setText(f'Loaded card preset: {name}')
        except Exception as exc:
            QMessageBox.critical(self, "Preset load failed", str(exc))

    def calculate_solution(self, use_debug_search=False):
        """Run either search implementation and open an inspectable placement preview."""
        try:
            regions = []
            visited = set()

            for cell, colour_hex in sorted(self.canvas.cells.items()):
                if cell in visited:
                    continue

                region_cells = self.canvas._region_at(cell)
                if not region_cells:
                    continue
                visited.update(region_cells)
                anchor = min(region_cells)

                colour_name = next(
                    (name for name, value in PALETTE
                     if value.lower() == str(colour_hex).lower()),
                    None,
                )
                if colour_name is None:
                    raise ValueError(f"Unknown region colour: {colour_hex}")

                values = self.canvas.region_stats.get(anchor, {})
                stats = RegionStats(
                    power=int(values.get("power", 0)),
                    defence=int(values.get("defence", 0)),
                    trait_slots=int(values.get("trait", 0)),
                    left_range=int(values.get("left_range", 0)),
                    right_range=int(values.get("right_range", 0)),
                    colour_change=str(values.get("colour_change", "None")),
                )
                regions.append(Region(
                    id=f"{colour_name}@{anchor[0]},{anchor[1]}",
                    colour=colour_name,
                    cells=frozenset(region_cells),
                    stats=stats,
                ))

            board = Board(
                playable_cells=frozenset(self.canvas.playable_cells),
                regions=tuple(regions),
            )

            availability = {
                colour: {
                    "base": controls["base"].isChecked(),
                    "extended": controls["extended"].isChecked(),
                }
                for colour, controls in self.piece_availability.items()
            }
            piece_types = available_piece_types(availability)

            tolerances = PenaltyTolerances(
                iota=self.iota_spin.value(),
                out_of_bounds=self.out_of_bounds_spin.value(),
                overlap=self.overlap_spin.value(),
                disconnect=self.disconnect_spin.value(),
            )
            desired = DesiredOutcome(
                trait_slots=self.trait_target_spin.value(),
                left_range=self.left_range_spin.value(),
                right_range=self.right_range_spin.value(),
                colour_change=self.colour_change_combo.currentText(),
            )

            if not board.playable_cells:
                raise ValueError("The board has no playable cells.")
            if not board.regions:
                raise ValueError("Paint at least one coloured region before calculating.")
            if not piece_types:
                raise ValueError("Enable at least one piece tier.")

            self.calculate_button.setEnabled(False)
            if self.debug_calculate_button is not None:
                self.debug_calculate_button.setEnabled(False)
            search_name = "search2.py" if use_debug_search else "search.py"
            self.status.setText(f"Searching with {search_name}…")
            QApplication.processEvents()

            search_fn = solve_debug if use_debug_search else solve_primary
            search_config = DebugSearchConfig if use_debug_search else PrimarySearchConfig
            result = search_fn(
                board,
                piece_types,
                tolerances,
                desired,
                search_config(beam_width=100),
            )

            self.calculate_button.setEnabled(True)
            if self.debug_calculate_button is not None:
                self.debug_calculate_button.setEnabled(True)
            if result is None:
                QMessageBox.information(
                    self, "No solution",
                    "The search could not generate any candidate placements.",
                )
                self.status.setText("No candidate placements found.")
                return

            if not result.placements:
                QMessageBox.information(
                    self, "No valid solution found",
                    f"{result.message}\n\n"
                    f"Candidates: {result.candidate_count}\n"
                    f"States explored: {result.explored_states}",
                )
                self.status.setText("No valid configuration found.")
                return

            dialog = SolutionPreviewDialog(
                board=board,
                original_cells=dict(self.canvas.cells),
                placements=result.placements,
                evaluation=result.evaluation,
                tolerances=tolerances,
                explored_states=result.explored_states,
                candidate_count=result.candidate_count,
                message=result.message,
                parent=self,
            )
            dialog.exec()
            self.status.setText(
                f"Preview closed — {len(result.placements)} pieces, "
                f"{len(result.evaluation.activated_region_ids)} regions activated."
            )

        except Exception as exc:
            self.calculate_button.setEnabled(True)
            if self.debug_calculate_button is not None:
                self.debug_calculate_button.setEnabled(True)
            QMessageBox.critical(self, "Calculation failed", str(exc))
            self.status.setText("Calculation failed.")

    def save_board(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save hex board", "board.json", "JSON files (*.json)")
        if not path:
            return
        try:
            self.canvas.save_file(path, self.get_conditions())
            self.status.setText(f"Saved: {Path(path).name}")
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def open_board(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open hex board", "", "JSON files (*.json)")
        if not path:
            return
        try:
            conditions = self.canvas.load_file(path)
            self.set_conditions(conditions)
            self.status.setText(f"Loaded: {Path(path).name}")
        except Exception as exc:
            QMessageBox.critical(self, "Open failed", str(exc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="In Falsus Editor")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Expose the experimental search2 calculator.",
    )
    args, qt_args = parser.parse_known_args()

    app = QApplication([sys.argv[0], *qt_args])
    window = MainWindow(debug_enabled=args.debug)
    window.show()

    if args.debug and not SEARCH2_AVAILABLE:
        QMessageBox.warning(
            window,
            "Experimental solver unavailable",
            "The --debug flag was supplied, but search2.py could not be imported.\n\n"
            f"Import error: {SEARCH2_IMPORT_ERROR}\n\n"
            "The standard Calculate button is still available.",
        )

    sys.exit(app.exec())
