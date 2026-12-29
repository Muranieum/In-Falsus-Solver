"""
In Falsus solver core.

This module contains the rule evaluation and candidate-placement primitives.
It deliberately has no PySide6 dependency, so the solver can be tested
independently of the GUI.

Coordinates use flat-top axial (q, r) coordinates.
Pieces are translation-only: no rotations or reflections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from in_falsus_pieces import PIECES, BASE_PIECES, EXTENDED_PIECES

Axial = tuple[int, int]
DIRECTIONS: tuple[Axial, ...] = (
    (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)
)

PENALTY_MULTIPLIERS = {0: 1.00, 1: 0.89, 2: 0.56}


@dataclass(frozen=True)
class RegionStats:
    power: int = 0
    defence: int = 0
    trait_slots: int = 0
    left_range: int = 0
    right_range: int = 0
    colour_change: str = "None"


@dataclass(frozen=True)
class Region:
    id: str
    colour: str
    cells: frozenset[Axial]
    stats: RegionStats = field(default_factory=RegionStats)


@dataclass(frozen=True)
class Board:
    playable_cells: frozenset[Axial]
    regions: tuple[Region, ...]

    def __post_init__(self):
        seen: set[Axial] = set()
        for region in self.regions:
            if not region.cells:
                raise ValueError(f"Region {region.id!r} is empty.")
            if not region.cells <= self.playable_cells:
                raise ValueError(f"Region {region.id!r} contains cells outside the playable board.")
            if seen & region.cells:
                raise ValueError("Region cells must not overlap.")
            seen.update(region.cells)


@dataclass(frozen=True)
class PieceType:
    name: str
    colour: str
    cells: tuple[Axial, ...]
    tier: str


@dataclass(frozen=True)
class Placement:
    piece_name: str
    piece_colour: str
    anchor: Axial
    cells: frozenset[Axial]

    @property
    def touches_board(self) -> bool:
        # Evaluated against a Board by configuration functions; this property
        # intentionally does not assume a global board.
        raise AttributeError("Use placement_touches_board(placement, board).")


@dataclass(frozen=True)
class PenaltyTolerances:
    iota: int = 0
    out_of_bounds: int = 0
    overlap: int = 0
    disconnect: int = 0

    def __post_init__(self):
        for name, value in (
            ("iota", self.iota),
            ("out_of_bounds", self.out_of_bounds),
            ("overlap", self.overlap),
            ("disconnect", self.disconnect),
        ):
            if value < 0:
                raise ValueError(f"{name} tolerance cannot be negative.")


@dataclass(frozen=True)
class DesiredOutcome:
    trait_slots: int = 0
    left_range: int = 0
    right_range: int = 0
    colour_change: str = "None"


@dataclass(frozen=True)
class Evaluation:
    activated_region_ids: tuple[str, ...]
    attack: int
    defence: int
    trait_slots: int
    left_range: int
    right_range: int
    unlocked_colours: frozenset[str]
    iota_penalty: int
    out_of_bounds_penalty: int
    overlap_penalty: int
    disconnect_penalty: int
    total_excess: int
    multiplier: float
    final_attack: float
    final_defence: float
    objective: float
    valid: bool


def available_piece_types(
    availability: Mapping[str, Mapping[str, bool]],
) -> tuple[PieceType, ...]:
    """
    Build the enabled piece-type list from GUI settings.

    Expected shape:
        {"Red": {"base": True, "extended": False}, ...}

    Each enabled type may be used repeatedly. Copies are not generated here;
    the search engine chooses how many placements to make.
    """
    result: list[PieceType] = []
    for name, cells in PIECES.items():
        colour = name.rstrip("0123456789")
        tier_number = int(name[len(colour):])
        tier = "base" if tier_number <= 6 else "extended"
        settings = availability.get(colour, {})
        if bool(settings.get(tier, False)):
            result.append(PieceType(name, colour, tuple(cells), tier))
    return tuple(result)


def translated_cells(piece: PieceType, anchor: Axial) -> frozenset[Axial]:
    aq, ar = anchor
    return frozenset((aq + q, ar + r) for q, r in piece.cells)


def generate_candidate_placements(
    piece_types: Sequence[PieceType],
    playable_cells: Iterable[Axial],
    max_piece_count: int,
) -> tuple[Placement, ...]:
    """
    Generate all translations in a conservative finite search envelope.

    A valid island can contain pieces wholly outside the board, so candidates
    are not restricted to intersect the board. With at most N pieces in an
    island, no useful placement needs to be farther than N times the largest
    piece span from the board: each additional connected piece can extend the
    island by at most one piece diameter.

    The search envelope is deliberately generous. It is a candidate generator,
    not a claim that every candidate is reachable in a valid configuration.
    """
    board_cells = frozenset(playable_cells)
    if not board_cells or not piece_types or max_piece_count <= 0:
        return ()

    max_dq = max(q for p in piece_types for q, _ in p.cells) - min(
        q for p in piece_types for q, _ in p.cells
    )
    max_dr = max(r for p in piece_types for _, r in p.cells) - min(
        r for p in piece_types for _, r in p.cells
    )
    # Include generous axial margin for connected chains of out-of-bounds pieces.
    margin_q = (max_dq + max_dr + 2) * max_piece_count
    margin_r = (max_dq + max_dr + 2) * max_piece_count
    q_values = [q for q, _ in board_cells]
    r_values = [r for _, r in board_cells]
    q_min, q_max = min(q_values) - margin_q, max(q_values) + margin_q
    r_min, r_max = min(r_values) - margin_r, max(r_values) + margin_r

    placements: list[Placement] = []
    for piece in piece_types:
        for aq in range(q_min, q_max + 1):
            for ar in range(r_min, r_max + 1):
                cells = translated_cells(piece, (aq, ar))
                placements.append(Placement(piece.name, piece.colour, (aq, ar), cells))
    return tuple(placements)


def placement_touches_board(placement: Placement, board: Board) -> bool:
    return bool(placement.cells & board.playable_cells)


def _placements_connected(a: Placement, b: Placement) -> bool:
    # Overlap counts as connected. Otherwise sharing any hex edge is enough.
    if a.cells & b.cells:
        return True
    b_cells = b.cells
    for q, r in a.cells:
        if any((q + dq, r + dr) in b_cells for dq, dr in DIRECTIONS):
            return True
    return False


def connected_island_count(placements: Sequence[Placement]) -> tuple[int, bool]:
    """
    Return (number of connected islands, whether every island touches board).

    The second result is intentionally evaluated separately against the board
    in evaluate_configuration; this helper only computes the graph components.
    """
    n = len(placements)
    if n == 0:
        return 0, True
    adjacency = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if _placements_connected(placements[i], placements[j]):
                adjacency[i].append(j)
                adjacency[j].append(i)

    seen: set[int] = set()
    components = 0
    for start in range(n):
        if start in seen:
            continue
        components += 1
        stack = [start]
        seen.add(start)
        while stack:
            current = stack.pop()
            for nxt in adjacency[current]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
    return components, True


def evaluate_configuration(
    board: Board,
    placements: Sequence[Placement],
    tolerances: PenaltyTolerances,
    desired: DesiredOutcome = DesiredOutcome(),
) -> Evaluation:
    """
    Evaluate a complete placement configuration using the confirmed rules.

    OOB counts each piece that has >=1 cell outside the playable board.
    Overlap counts each distinct coordinate occupied by 2+ pieces.
    Disconnect is connected-island count minus one.
    Every connected island must contain at least one placement touching board.
    """
    if not placements:
        components = 0
        islands_touch_board = False
        oob = overlap = disconnect = 0
        coverage: dict[Axial, list[str]] = {}
    else:
        components, _ = connected_island_count(placements)
        islands_touch_board = True
        for component_index in range(len(placements)):
            # Determine graph components and validate each one against board.
            pass
        # Rebuild graph components with board-touch tracking.
        n = len(placements)
        adjacency = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if _placements_connected(placements[i], placements[j]):
                    adjacency[i].append(j)
                    adjacency[j].append(i)
        seen: set[int] = set()
        for start in range(n):
            if start in seen:
                continue
            stack = [start]
            seen.add(start)
            component_touches = False
            while stack:
                idx = stack.pop()
                component_touches |= bool(placements[idx].cells & board.playable_cells)
                for nxt in adjacency[idx]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            if not component_touches:
                islands_touch_board = False

        oob = sum(1 for p in placements if not p.cells <= board.playable_cells)
        occupancy: dict[Axial, int] = {}
        coverage = {}
        for p in placements:
            for cell in p.cells:
                occupancy[cell] = occupancy.get(cell, 0) + 1
                coverage.setdefault(cell, []).append(p.piece_colour)
        overlap = sum(1 for count in occupancy.values() if count >= 2)
        disconnect = max(0, components - 1)

    iota_excess = max(0, len(placements) - tolerances.iota)
    oob_excess = max(0, oob - tolerances.out_of_bounds)
    overlap_excess = max(0, overlap - tolerances.overlap)
    disconnect_excess = max(0, disconnect - tolerances.disconnect)
    total_excess = iota_excess + oob_excess + overlap_excess + disconnect_excess
    multiplier = PENALTY_MULTIPLIERS.get(total_excess, 0.0)

    activated = []
    attack = defence = traits = left = right = 0
    unlocked: set[str] = set()
    for region in board.regions:
        if all(
            any(colour == region.colour for colour in coverage.get(cell, ()))
            for cell in region.cells
        ):
            activated.append(region.id)
            attack += region.stats.power
            defence += region.stats.defence
            traits += region.stats.trait_slots
            left += region.stats.left_range
            right += region.stats.right_range
            if region.stats.colour_change != "None":
                unlocked.add(region.stats.colour_change)

    final_attack = attack * multiplier
    final_defence = defence * multiplier
    desired_met = (
        traits >= desired.trait_slots
        and left >= desired.left_range
        and right >= desired.right_range
        and (desired.colour_change == "None" or desired.colour_change in unlocked)
    )
    valid = (
        islands_touch_board
        and final_attack >= 1
        and final_defence >= 1
        and desired_met
    )
    return Evaluation(
        activated_region_ids=tuple(activated),
        attack=attack,
        defence=defence,
        trait_slots=traits,
        left_range=left,
        right_range=right,
        unlocked_colours=frozenset(unlocked),
        iota_penalty=iota_excess,
        out_of_bounds_penalty=oob_excess,
        overlap_penalty=overlap_excess,
        disconnect_penalty=disconnect_excess,
        total_excess=total_excess,
        multiplier=multiplier,
        final_attack=final_attack,
        final_defence=final_defence,
        objective=final_attack + final_defence,
        valid=valid,
    )
