"""Smoke tests for the In Falsus solver rule evaluator."""

import math

from solver import (
    Board, Region, RegionStats, Placement, PenaltyTolerances,
    evaluate_configuration,
)

def run_tests():
    board = Board(
        playable_cells=frozenset({(0, 0)}),
        regions=(
            Region(
                id="red-origin",
                colour="Red",
                cells=frozenset({(0, 0)}),
                stats=RegionStats(power=3, defence=2),
            ),
        ),
    )

    # A wholly out-of-bounds piece is valid when connected to a board-touching
    # piece. It still incurs one OOB penalty.
    connected = [
        Placement("Red1", "Red", (0, 0), frozenset({(0, 0)})),
        Placement("Blue2", "Blue", (1, 0), frozenset({(1, 0), (2, 0)})),
    ]
    result = evaluate_configuration(
        board, connected,
        PenaltyTolerances(iota=1, out_of_bounds=0, overlap=0, disconnect=0),
    )
    assert result.valid
    assert result.activated_region_ids == ("red-origin",)
    assert result.iota_penalty == 1
    assert result.out_of_bounds_penalty == 1
    assert result.disconnect_penalty == 0
    assert result.total_excess == 2
    assert result.multiplier == 0.56
    assert math.isclose(result.final_attack, 1.68)
    assert math.isclose(result.final_defence, 1.12)

    # A wholly out-of-bounds island with no connection to the board is invalid.
    isolated = [
        Placement("Red1", "Red", (0, 0), frozenset({(0, 0)})),
        Placement("Blue2", "Blue", (4, 0), frozenset({(4, 0), (5, 0)})),
    ]
    isolated_result = evaluate_configuration(
        board, isolated,
        PenaltyTolerances(iota=10, out_of_bounds=10, overlap=10, disconnect=0),
    )
    assert not isolated_result.valid
    assert isolated_result.disconnect_penalty == 1

    # Overlap counts distinct cells, not the number of overlapping pairs.
    overlapping = [
        Placement("Red1", "Red", (0, 0), frozenset({(0, 0)})),
        Placement("Blue1", "Blue", (0, 0), frozenset({(0, 0)})),
        Placement("Green1", "Green", (0, 0), frozenset({(0, 0)})),
    ]
    overlap_result = evaluate_configuration(
        board, overlapping,
        PenaltyTolerances(iota=10, out_of_bounds=10, overlap=0, disconnect=10),
    )
    assert overlap_result.overlap_penalty == 1

    print("All solver smoke tests passed.")

if __name__ == "__main__":
    run_tests()
