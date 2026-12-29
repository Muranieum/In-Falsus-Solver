"""Search algorithms for the In Falsus solver.

The first implementation uses bounded beam search over placements that can
contribute to same-colour region coverage. It is deliberately heuristic:
it returns the best configuration found, not a proof of global optimality.

Only placements intersecting at least one region cell of their own colour are
considered. Wholly out-of-bounds connector pieces are not yet generated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from solver import (
    Board,
    DesiredOutcome,
    Evaluation,
    PenaltyTolerances,
    PieceType,
    Placement,
    evaluate_configuration,
    translated_cells,
)


@dataclass(frozen=True)
class SearchConfig:
    beam_width: int = 250
    max_piece_count: int | None = None
    max_candidates: int = 20_000

    def __post_init__(self) -> None:
        if self.beam_width < 1:
            raise ValueError("beam_width must be at least 1.")
        if self.max_piece_count is not None and self.max_piece_count < 1:
            raise ValueError("max_piece_count must be at least 1.")
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be at least 1.")


@dataclass(frozen=True)
class SearchResult:
    placements: tuple[Placement, ...]
    evaluation: Evaluation
    explored_states: int
    candidate_count: int
    complete: bool
    message: str


@dataclass(frozen=True)
class _State:
    placements: tuple[Placement, ...]
    used_indices: frozenset[int]
    evaluation: Evaluation
    covered_target_cells: frozenset[tuple[int, int]]


def generate_relevant_candidates(
    board: Board,
    piece_types: Sequence[PieceType],
    max_candidates: int = 20_000,
) -> tuple[Placement, ...]:
    """Generate translations that cover at least one same-colour region cell."""
    candidates: dict[tuple[str, int, int], Placement] = {}
    regions_by_colour: dict[str, set[tuple[int, int]]] = {}
    for region in board.regions:
        regions_by_colour.setdefault(region.colour, set()).update(region.cells)

    for piece in piece_types:
        targets = regions_by_colour.get(piece.colour, set())
        if not targets:
            continue
        offsets = set(piece.cells)
        anchors: set[tuple[int, int]] = set()
        for tq, tr in targets:
            for pq, pr in offsets:
                anchors.add((tq - pq, tr - pr))
        for anchor in sorted(anchors):
            key = (piece.name, anchor[0], anchor[1])
            candidates[key] = Placement(
                piece_name=piece.name,
                piece_colour=piece.colour,
                anchor=anchor,
                cells=translated_cells(piece, anchor),
            )
            if len(candidates) > max_candidates:
                raise ValueError(
                    f"Candidate limit exceeded ({max_candidates}). "
                    "Reduce the board, enabled piece types, or increase max_candidates."
                )
    return tuple(candidates.values())


def _target_cells(board: Board) -> frozenset[tuple[int, int]]:
    return frozenset(cell for region in board.regions for cell in region.cells)


def _same_colour_coverage(
    board: Board, placements: Sequence[Placement]
) -> frozenset[tuple[int, int]]:
    coverage: dict[tuple[int, int], set[str]] = {}
    for placement in placements:
        for cell in placement.cells:
            coverage.setdefault(cell, set()).add(placement.piece_colour)
    return frozenset(
        cell
        for region in board.regions
        for cell in region.cells
        if region.colour in coverage.get(cell, set())
    )


def _state_rank(state: _State, target_count: int) -> tuple[float, int, float, int]:
    """Rank promising partial states; final returned state must still be valid."""
    ev = state.evaluation
    # Activated stats dominate. Partial coverage breaks ties before completion.
    return (
        ev.objective,
        len(state.covered_target_cells),
        ev.final_attack + ev.final_defence,
        -len(state.placements),
    )


def solve(
    board: Board,
    piece_types: Sequence[PieceType],
    tolerances: PenaltyTolerances,
    desired: DesiredOutcome = DesiredOutcome(),
    config: SearchConfig = SearchConfig(),
) -> SearchResult | None:
    """
    Search for a high-scoring valid configuration using beam search.

    The piece-count ceiling is the smallest count at which the penalty
    multiplier can still be non-zero: iota tolerance + 2. A caller may set a
    lower explicit ceiling to trade solution quality for speed.
    """
    if not board.playable_cells or not board.regions or not piece_types:
        return None

    natural_limit = tolerances.iota + 2
    piece_limit = min(natural_limit, config.max_piece_count or natural_limit)
    candidates = generate_relevant_candidates(board, piece_types, config.max_candidates)
    if not candidates:
        return None

    empty_eval = evaluate_configuration(board, (), tolerances, desired)
    initial = _State((), frozenset(), empty_eval, frozenset())
    beam = [initial]
    best_valid: _State | None = None
    explored = 0
    target_count = len(_target_cells(board))

    for _depth in range(1, piece_limit + 1):
        next_states: dict[tuple[int, ...], _State] = {}
        for state in beam:
            start_index = max(state.used_indices) + 1 if state.used_indices else 0
            for index in range(start_index, len(candidates)):
                candidate = candidates[index]
                # Avoid adding a placement that contributes no new same-colour
                # coverage; it cannot activate a new region cell.
                new_placements = state.placements + (candidate,)
                covered = _same_colour_coverage(board, new_placements)
                if covered == state.covered_target_cells:
                    continue
                indices = tuple(sorted((*state.used_indices, index)))
                evaluation = evaluate_configuration(
                    board, new_placements, tolerances, desired
                )
                new_state = _State(
                    new_placements, frozenset(indices), evaluation, covered
                )
                explored += 1
                next_states[indices] = new_state
                if evaluation.valid and (
                    best_valid is None
                    or evaluation.objective > best_valid.evaluation.objective
                    or (
                        evaluation.objective == best_valid.evaluation.objective
                        and len(new_placements) < len(best_valid.placements)
                    )
                ):
                    best_valid = new_state

        if not next_states:
            break
        beam = sorted(
            next_states.values(),
            key=lambda state: _state_rank(state, target_count),
            reverse=True,
        )[: config.beam_width]

    if best_valid is None:
        return SearchResult(
            placements=(),
            evaluation=empty_eval,
            explored_states=explored,
            candidate_count=len(candidates),
            complete=False,
            message=(
                "No valid configuration was found within the search limits. "
                "This does not prove that no solution exists."
            ),
        )

    return SearchResult(
        placements=best_valid.placements,
        evaluation=best_valid.evaluation,
        explored_states=explored,
        candidate_count=len(candidates),
        complete=False,
        message=(
            "Best valid configuration found by bounded beam search. "
            "Global optimality is not guaranteed."
        ),
    )
