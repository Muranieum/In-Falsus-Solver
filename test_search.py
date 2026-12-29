"""Focused tests for the initial In Falsus beam-search implementation."""

from solver import Board, Region, RegionStats, PieceType, PenaltyTolerances
from search import SearchConfig, generate_relevant_candidates, solve


def run_tests():
    board = Board(
        playable_cells=frozenset({(0, 0), (1, 0)}),
        regions=(
            Region(
                id="red-region",
                colour="Red",
                cells=frozenset({(0, 0), (1, 0)}),
                stats=RegionStats(power=4, defence=3),
            ),
        ),
    )
    red_pair = PieceType(
        name="Red2",
        colour="Red",
        cells=((0, 0), (1, 0)),
        tier="base",
    )

    candidates = generate_relevant_candidates(board, (red_pair,))
    assert candidates
    assert all(candidate.cells & board.regions[0].cells for candidate in candidates)

    result = solve(
        board,
        (red_pair,),
        PenaltyTolerances(iota=1),
        config=SearchConfig(beam_width=20),
    )
    assert result is not None
    assert result.evaluation.valid
    assert result.evaluation.objective == 7
    assert len(result.placements) == 1

    print("All search smoke tests passed.")


if __name__ == "__main__":
    run_tests()
