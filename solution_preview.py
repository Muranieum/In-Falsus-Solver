"""Interactive visual preview for In Falsus solver placements."""

from __future__ import annotations

from collections import Counter
import math

from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QBrush, QPen, QPainter, QPolygonF, QFont
from PySide6.QtWidgets import (
    QDialog, QGraphicsView, QGraphicsScene, QHBoxLayout, QVBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QPushButton, QTextEdit,
    QWidget, QSplitter,
)

HEX_SIZE = 28.0
SQRT3 = math.sqrt(3.0)
DIRECTIONS = ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1))

# Deliberately distinct from the in-game colour palette: these identify
# individual placements, not the colour of the piece.
PLACEMENT_COLOURS = (
    "#f6bd60", "#84a59d", "#f28482", "#9b8ac4",
    "#66c7f4", "#e5989b", "#a8c686", "#e9c46a",
    "#b8a1d9", "#74c0a8", "#f0a35e", "#8faadc",
)


def axial_to_pixel(q: int, r: int, size: float = HEX_SIZE) -> QPointF:
    return QPointF(size * 1.5 * q, size * SQRT3 * (r + q / 2.0))


def hex_polygon(centre: QPointF, size: float):
    return [
        QPointF(
            centre.x() + size * math.cos(math.radians(60 * i)),
            centre.y() + size * math.sin(math.radians(60 * i)),
        )
        for i in range(6)
    ]


class PlacementCanvas(QGraphicsView):
    def __init__(self, board, original_cells, placements, parent=None):
        super().__init__(parent)
        self.board = board
        self.original_cells = original_cells
        self.placements = placements
        self.visible_placements = [True] * len(placements)
        self.hex_size = HEX_SIZE
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setBackgroundBrush(QBrush(QColor("#101923")))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setMinimumSize(650, 520)
        self._fit_scene()

    def _fit_scene(self):
        all_cells = set(self.board.playable_cells)
        all_cells.update(self.original_cells)
        for placement in self.placements:
            all_cells.update(placement.cells)
        if not all_cells:
            return
        q_values = [q for q, _ in all_cells]
        r_values = [r for _, r in all_cells]
        q0, q1 = min(q_values) - 2, max(q_values) + 2
        r0, r1 = min(r_values) - 2, max(r_values) + 2
        corners = [
            axial_to_pixel(q, r, self.hex_size)
            for q, r in ((q0, r0), (q0, r1), (q1, r0), (q1, r1))
        ]
        xs, ys = [p.x() for p in corners], [p.y() for p in corners]
        rect = QRectF(
            min(xs) - 40, min(ys) - 40,
            max(xs) - min(xs) + 80, max(ys) - min(ys) + 80,
        )
        self.setSceneRect(rect)
        self.scene().setSceneRect(rect)
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def set_placement_visible(self, index, visible):
        self.visible_placements[index] = visible
        self.viewport().update()

    def drawBackground(self, painter, rect):
        painter.fillRect(rect, QColor("#101923"))
        painter.save()

        # Original board and coloured regions.
        for q, r in self.board.playable_cells:
            centre = axial_to_pixel(q, r, self.hex_size)
            painter.setPen(QPen(QColor("#6d8799"), 1.0))
            painter.setBrush(QBrush(QColor("#263d4b")))
            painter.drawPolygon(QPolygonF(hex_polygon(centre, self.hex_size * 0.96)))

        for (q, r), colour in self.original_cells.items():
            centre = axial_to_pixel(q, r, self.hex_size)
            painter.setPen(QPen(QColor("#d8e1ea"), 1.0))
            painter.setBrush(QBrush(QColor(colour)))
            painter.drawPolygon(QPolygonF(hex_polygon(centre, self.hex_size * 0.86)))

        # Draw each piece as a separate translucent overlay. OOB cells are
        # included automatically, so placements outside the playable area show.
        for index, placement in enumerate(self.placements):
            if not self.visible_placements[index]:
                continue
            colour = QColor(PLACEMENT_COLOURS[index % len(PLACEMENT_COLOURS)])
            colour.setAlpha(155)
            edge = QColor(PLACEMENT_COLOURS[index % len(PLACEMENT_COLOURS)])
            for q, r in placement.cells:
                centre = axial_to_pixel(q, r, self.hex_size)
                painter.setPen(QPen(edge, 2.0))
                painter.setBrush(QBrush(colour))
                painter.drawPolygon(QPolygonF(hex_polygon(centre, self.hex_size * 0.78)))

            # Label at the placement anchor.
            centre = axial_to_pixel(*placement.anchor, self.hex_size)
            painter.setPen(QPen(QColor("#101923"), 3.5))
            painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
            painter.drawText(centre + QPointF(-5, 4), str(index + 1))

        painter.restore()

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        current = self.transform().m11()
        if 0.2 <= current * factor <= 6.0:
            self.scale(factor, factor)


class SolutionPreviewDialog(QDialog):
    def __init__(
        self, board, original_cells, placements, evaluation, tolerances,
        explored_states, candidate_count, message, parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Solver solution preview")
        self.resize(1250, 760)

        root = QVBoxLayout(self)
        heading = QLabel("SOLUTION PREVIEW — toggle pieces to inspect the layout")
        heading.setStyleSheet("font-size: 15px; font-weight: 700; padding: 4px;")
        root.addWidget(heading)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.canvas = PlacementCanvas(board, original_cells, placements)
        splitter.addWidget(self.canvas)

        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(QLabel("PIECES — untick to hide a placement"))
        self.piece_list = QListWidget()
        for index, placement in enumerate(placements):
            item = QListWidgetItem(
                f"{index + 1}. {placement.piece_name} at {placement.anchor}"
            )
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.piece_list.addItem(item)
        self.piece_list.itemChanged.connect(self._piece_changed)
        panel_layout.addWidget(self.piece_list, 1)

        occupancy = Counter(cell for p in placements for cell in p.cells)
        oob_count = sum(
            1 for p in placements if not p.cells <= board.playable_cells
        )
        overlap_count = sum(1 for count in occupancy.values() if count >= 2)

        # Connected components, independently calculated for the diagnostics.
        adjacency = [[] for _ in placements]
        for i, a in enumerate(placements):
            for j in range(i + 1, len(placements)):
                b = placements[j]
                if a.cells & b.cells or any(
                    (q + dq, r + dr) in b.cells
                    for q, r in a.cells for dq, dr in DIRECTIONS
                ):
                    adjacency[i].append(j)
                    adjacency[j].append(i)
        seen = set()
        components = 0
        island_touch = []
        for start in range(len(placements)):
            if start in seen:
                continue
            components += 1
            stack = [start]
            seen.add(start)
            touches = False
            while stack:
                idx = stack.pop()
                touches |= bool(placements[idx].cells & board.playable_cells)
                for nxt in adjacency[idx]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            island_touch.append(touches)

        diagnostics = (
            f"Objective: {evaluation.objective:.2f}\n"
            f"Attack: {evaluation.final_attack:.2f} "
            f"(raw {evaluation.attack})\n"
            f"Defence: {evaluation.final_defence:.2f} "
            f"(raw {evaluation.defence})\n"
            f"Multiplier: {evaluation.multiplier:.2f}\n\n"
            f"Pieces: {len(placements)} / Iota tolerance {tolerances.iota}\n"
            f"Activated regions: {len(evaluation.activated_region_ids)} / {len(board.regions)}\n"
            f"Activated IDs: {', '.join(evaluation.activated_region_ids) or 'None'}\n\n"
            f"Out-of-bounds pieces: {oob_count} "
            f"(tolerance {tolerances.out_of_bounds}; excess {evaluation.out_of_bounds_penalty})\n"
            f"Overlapping cells: {overlap_count} "
            f"(tolerance {tolerances.overlap}; excess {evaluation.overlap_penalty})\n"
            f"Connected islands: {components} "
            f"(disconnect count {max(0, components - 1)}; "
            f"tolerance {tolerances.disconnect}; excess {evaluation.disconnect_penalty})\n"
            f"Islands touching board: {sum(island_touch)} / {components}\n"
            f"Iota excess: {evaluation.iota_penalty}\n"
            f"Total penalty excess: {evaluation.total_excess}\n\n"
            f"Candidates: {candidate_count}\n"
            f"States explored: {explored_states}\n\n"
            f"{message}"
        )
        details = QTextEdit()
        details.setReadOnly(True)
        details.setPlainText(diagnostics)
        details.setMaximumHeight(280)
        panel_layout.addWidget(details)

        splitter.addWidget(panel)
        splitter.setSizes([850, 370])
        root.addWidget(splitter, 1)

        close_button = QPushButton("Close preview")
        close_button.clicked.connect(self.accept)
        root.addWidget(close_button)

        self.setStyleSheet("""
            QDialog, QWidget { background: #0c141d; color: #e7edf4; }
            QListWidget, QTextEdit {
                background: #101923; color: #e7edf4;
                border: 1px solid #496174; border-radius: 4px;
            }
            QPushButton {
                background: #263b4c; border: 1px solid #496174;
                border-radius: 5px; padding: 7px 12px; color: #f0f5f9;
            }
            QPushButton:hover { background: #345168; }
        """)

    def _piece_changed(self, item):
        self.canvas.set_placement_visible(
            self.piece_list.row(item),
            item.checkState() == Qt.CheckState.Checked,
        )
