"""Cached region-first search for In Falsus Pieces.

The search retains a small set of low-PP covers per region, then builds
configurations by adding regions and connecting existing placement islands.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import time

from solver import (
    Board, DesiredOutcome, Evaluation, PenaltyTolerances, PieceType, Placement,
    evaluate_configuration, translated_cells,
)

Axial = tuple[int, int]
DIRECTIONS = ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1))


@dataclass(frozen=True)
class SearchConfig:
    beam_width: int = 100
    max_piece_count: int | None = None
    max_candidates: int = 50_000
    region_branch_width: int = 1
    max_region_configurations: int = 50
    max_states: int = 100_000
    max_connector_depth: int | None = None
    configurations_per_pp: int = 50
    max_children_per_state: int = 4
    max_connector_seeds: int = 50
    verbose: bool = True
    log_interval: int = 10_000

    def __post_init__(self):
        values = (self.beam_width, self.max_candidates, self.region_branch_width,
                  self.max_region_configurations, self.max_states,
                  self.configurations_per_pp, self.max_children_per_state,
                  self.max_connector_seeds, self.log_interval)
        if min(values) < 1:
            raise ValueError("Search limits must be positive.")
        if self.max_piece_count is not None and self.max_piece_count < 1:
            raise ValueError("max_piece_count must be positive.")
        if self.max_connector_depth is not None and self.max_connector_depth < 0:
            raise ValueError("max_connector_depth cannot be negative.")


@dataclass(frozen=True)
class SearchResult:
    placements: tuple[Placement, ...]
    evaluation: Evaluation
    explored_states: int
    candidate_count: int
    complete: bool
    message: str


@dataclass(frozen=True)
class _Cover:
    region_id: str
    placements: tuple[Placement, ...]
    pp: int
    coverage: frozenset[Axial]
    efficiency: float


@dataclass(frozen=True)
class _State:
    placements: tuple[Placement, ...]
    evaluation: Evaluation
    pp: int


def _pkey(p: Placement):
    return p.piece_name, p.anchor[0], p.anchor[1]


def _ckey(ps):
    return tuple(sorted(_pkey(p) for p in ps))


def _touches(a: Placement, b: Placement) -> bool:
    if a.cells & b.cells:
        return True
    return any((q + dq, r + dr) in b.cells
               for q, r in a.cells for dq, dr in DIRECTIONS)


def _components(ps: Sequence[Placement]):
    adjacency = [[] for _ in ps]
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            if _touches(ps[i], ps[j]):
                adjacency[i].append(j)
                adjacency[j].append(i)
    result = []
    seen = set()
    for start in range(len(ps)):
        if start in seen:
            continue
        component = []
        stack = [start]
        seen.add(start)
        while stack:
            i = stack.pop()
            component.append(i)
            for j in adjacency[i]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        result.append(tuple(component))
    return result


def _raw_costs(board: Board, ps: Sequence[Placement]):
    oob = sum(not p.cells <= board.playable_cells for p in ps)
    occupancy = {}
    for p in ps:
        for c in p.cells:
            occupancy[c] = occupancy.get(c, 0) + 1
    overlap = sum(n > 1 for n in occupancy.values())
    disconnect = max(0, len(_components(ps)) - 1)
    return oob, overlap, disconnect


def _pp(board: Board, ps: Sequence[Placement]):
    oob, overlap, disconnect = _raw_costs(board, ps)
    return len(ps) + oob + overlap + disconnect


def _allowed(ev: Evaluation, ps, max_pieces):
    return len(ps) <= max_pieces and ev.total_excess <= 1


def _region_candidates(region, types):
    result = {}
    for piece in types:
        if piece.colour != region.colour:
            continue
        for tq, tr in region.cells:
            for pq, pr in piece.cells:
                anchor = (tq - pq, tr - pr)
                p = Placement(piece.name, piece.colour, anchor,
                              translated_cells(piece, anchor))
                result[_pkey(p)] = p
    return tuple(result[k] for k in sorted(result))


def _cover_region(board, region, candidates, tolerances, desired,
                  max_pieces, config, counter):
    """Enumerate covers by increasing piece count; retain the best 50.

    The first complete cover establishes min_pp. Enumeration continues only
    through piece counts that could still produce PP <= min_pp + 1.
    """
    target = region.cells
    options = {cell: [] for cell in target}
    for p in candidates:
        for cell in p.cells & target:
            options[cell].append(p)
    for cell in options:
        options[cell].sort(key=_pkey)

    retained = {}                 # exact coverage -> best _Cover
    min_pp = None
    chosen = []
    chosen_keys = set()
    occupancy = {}

    def current_lower_bound():
        # PP cannot be lower than pieces + already-incurred OOB + overlap.
        # Disconnect is omitted because a later piece can join islands.
        return (len(chosen)
                + sum(not p.cells <= board.playable_cells for p in chosen)
                + sum(n >= 2 for n in occupancy.values()))

    def retain(ps, pp, ev):
        nonlocal min_pp, retained
        coverage = frozenset(c for piece in ps for c in piece.cells)
        item = _Cover(region.id, ps, pp, coverage,
                      (ev.attack + ev.defence) / max(1, pp))

        if min_pp is None or pp < min_pp:
            min_pp = pp
            retained = {key: old for key, old in retained.items()
                        if old.pp <= min_pp + 1}

        if pp > min_pp + 1:
            return

        old = retained.get(coverage)
        if old is not None:
            if (pp, -len(coverage), _ckey(ps)) >= (
                    old.pp, -len(old.coverage), _ckey(old.placements)):
                return
        retained[coverage] = item

        # Shared capacity: all min_PP entries first, then PP+1 entries.
        ordered = sorted(
            retained.items(),
            key=lambda pair: (pair[1].pp, -len(pair[1].coverage),
                              -pair[1].efficiency,
                              _ckey(pair[1].placements)),
        )
        retained = dict(ordered[:config.configurations_per_pp])

    def enumerate_exact_piece_count(piece_count):
        def visit(covered):
            if counter[0] >= config.max_states:
                return
            counter[0] += 1

            if min_pp is not None and current_lower_bound() > min_pp + 1:
                return

            if covered == target:
                # A cover using fewer pieces is found in an earlier level.
                if len(chosen) != piece_count:
                    return
                ps = tuple(chosen)
                pp = _pp(board, ps)
                if min_pp is not None and pp > min_pp + 1:
                    return
                ev = evaluate_configuration(board, ps, tolerances, desired)
                # A standalone cover may use the single permitted excess
                # point: with zero iota, one piece has iota excess 1 and is
                # still a legitimate M=1 starting solution. Two pieces would
                # have iota excess 2 and are excluded.
                if ev.total_excess <= 1:
                    retain(ps, pp, ev)
                return

            if len(chosen) >= piece_count:
                return

            uncovered = target - covered
            # Branch on the uncovered cell with the fewest remaining choices.
            cell = min(
                uncovered,
                key=lambda c: sum(_pkey(p) not in chosen_keys
                                  for p in options[c]),
            )
            ordered_options = sorted(
                options[cell],
                key=lambda p: (-len(p.cells & uncovered),
                               not p.cells <= board.playable_cells,
                               -len(p.cells), _pkey(p)),
            )
            for piece in ordered_options:
                key = _pkey(piece)
                if key in chosen_keys:
                    continue
                added = piece.cells & uncovered
                if not added:
                    continue
                chosen.append(piece)
                chosen_keys.add(key)
                for c in piece.cells:
                    occupancy[c] = occupancy.get(c, 0) + 1
                visit(covered | added)
                for c in piece.cells:
                    occupancy[c] -= 1
                    if occupancy[c] == 0:
                        del occupancy[c]
                chosen_keys.remove(key)
                chosen.pop()
                if counter[0] >= config.max_states:
                    break

        visit(frozenset())

    # Iterative deepening: no k-piece combinations are explored before all
    # (k-1)-piece combinations have been considered.
    piece_count = 1
    while piece_count <= max_pieces:
        if min_pp is not None and piece_count > min_pp + 1:
            break
        if counter[0] >= config.max_states:
            break
        enumerate_exact_piece_count(piece_count)
        if counter[0] >= config.max_states:
            break
        piece_count += 1

    return sorted(
        retained.values(),
        key=lambda item: (item.pp, -len(item.coverage), -item.efficiency,
                          _ckey(item.placements)),
    )


def _merge(board, state, cover, tolerances, desired, max_pieces):
    by_key = {_pkey(p): p for p in state.placements}
    by_key.update({_pkey(p): p for p in cover.placements})
    ps = tuple(by_key[k] for k in sorted(by_key))
    ev = evaluate_configuration(board, ps, tolerances, desired)
    if len(ps) > max_pieces or ev.total_excess > 1:
        return None
    newly_activated = (set(ev.activated_region_ids)
                       - set(state.evaluation.activated_region_ids))
    # A transition may spend the one available excess point only when it
    # actually activates a region that was not active before.
    if ev.total_excess > state.evaluation.total_excess and not newly_activated:
        return None
    return _State(ps, ev, _pp(board, ps))


def _marginal_rank(state, cover, board, tolerances, desired, max_pieces):
    merged = _merge(board, state, cover, tolerances, desired, max_pieces)
    if merged is None:
        return None
    old_ad = state.evaluation.attack + state.evaluation.defence
    new_ad = merged.evaluation.attack + merged.evaluation.defence
    delta_ad = max(0, new_ad - old_ad)
    delta_pp = max(1, merged.pp - state.pp)
    return (delta_ad / delta_pp, delta_ad, -delta_pp, merged)


def _connector_options(types, ps):
    """Generate placements that touch at least two current islands."""
    components = _components(ps)
    if len(components) < 2:
        return ()
    component_placements = [[ps[i] for i in comp] for comp in components]
    near_cells = set()
    for p in ps:
        for q, r in p.cells:
            near_cells.add((q, r))
            near_cells.update((q + dq, r + dr) for dq, dr in DIRECTIONS)
    existing = {_pkey(p) for p in ps}
    found = {}
    for piece in types:
        for tq, tr in near_cells:
            for pq, pr in piece.cells:
                anchor = (tq - pq, tr - pr)
                p = Placement(piece.name, piece.colour, anchor,
                              translated_cells(piece, anchor))
                key = _pkey(p)
                if key in existing or key in found:
                    continue
                touched = sum(any(_touches(p, old) for old in comp)
                              for comp in component_placements)
                if touched >= 2:
                    found[key] = p
    return tuple(found[k] for k in sorted(found))


def _connect_once(board, state, types, tolerances, desired, max_pieces):
    old_disconnect = _raw_costs(board, state.placements)[2]
    options = []
    for p in _connector_options(types, state.placements):
        ps = state.placements + (p,)
        ev = evaluate_configuration(board, ps, tolerances, desired)
        if len(ps) > max_pieces or ev.total_excess > 1:
            continue
        newly_activated = (set(ev.activated_region_ids)
                           - set(state.evaluation.activated_region_ids))
        if ev.total_excess > state.evaluation.total_excess and not newly_activated:
            continue
        new_disconnect = _raw_costs(board, ps)[2]
        if new_disconnect < old_disconnect:
            item = _State(ps, ev, _pp(board, ps))
            delta_pp = item.pp - state.pp
            delta_ad = (ev.attack + ev.defence
                        - state.evaluation.attack - state.evaluation.defence)
            options.append((delta_pp, -delta_ad, item))
    options.sort(key=lambda x: (x[0], x[1], _ckey(x[2].placements)))
    return [x[2] for x in options]


def solve(board: Board, piece_types: Sequence[PieceType],
          tolerances: PenaltyTolerances,
          desired: DesiredOutcome = DesiredOutcome(),
          config: SearchConfig = SearchConfig()) -> SearchResult | None:
    started = time.perf_counter()

    def log(message):
        if config.verbose:
            print(f"[search +{time.perf_counter() - started:8.2f}s] {message}",
                  flush=True)

    if not board.playable_cells or not board.regions or not piece_types:
        log("Stopped: board has no playable cells, no regions, or no enabled pieces.")
        return None

    max_pieces = tolerances.iota + 1
    if config.max_piece_count is not None:
        max_pieces = min(max_pieces, config.max_piece_count)

    log(f"Starting cached region search: {len(board.regions)} regions, "
        f"{len(piece_types)} piece types; max pieces={max_pieces}.")
    region_options = {}
    region_search_states = 0
    region_search_complete = True
    candidate_count = 0

    # Stage 1: each region receives its own enumeration budget. One difficult
    # region must never prevent the remaining regions from being considered.
    phase = time.perf_counter()
    for index, region in enumerate(board.regions, 1):
        candidates = _region_candidates(region, piece_types)
        candidate_count += len(candidates)
        if candidate_count > config.max_candidates:
            raise ValueError(
                f"Candidate limit exceeded ({config.max_candidates}); "
                "reduce enabled piece types or increase max_candidates."
            )
        log(f"Region {index}/{len(board.regions)} {region.id}: "
            f"{len(candidates)} candidate placements.")
        region_counter = [0]
        covers = _cover_region(board, region, candidates, tolerances, desired,
                               max_pieces, config, region_counter)
        region_search_states += region_counter[0]
        if region_counter[0] >= config.max_states:
            region_search_complete = False
        region_options[region.id] = covers
        log(f"  retained {len(covers)} covers; "
            f"best PP={covers[0].pp if covers else 'none'}; "
            f"states={region_counter[0]:,}"
            f"{' (LIMIT REACHED)' if region_counter[0] >= config.max_states else ''}.")
    log(f"Region precomputation finished in {time.perf_counter()-phase:.2f}s; "
        f"{region_search_states:,} total region states.")

    if not any(region_options.values()):
        empty = evaluate_configuration(board, (), tolerances, desired)
        return SearchResult((), empty, region_search_states, candidate_count,
                            region_search_complete,
                            "No unpenalised region-cover configuration found.")

    # Stage 2: start from each cached region cover and greedily branch on the
    # most efficient next region. Retain a bounded global frontier.
    frontier = {}
    for covers in region_options.values():
        for cover in covers:
            ev = evaluate_configuration(board, cover.placements, tolerances, desired)
            if _allowed(ev, cover.placements, max_pieces):
                state = _State(cover.placements, ev, cover.pp)
                frontier[_ckey(state.placements)] = state

    visited = set(frontier)
    valid = {}
    phase = time.perf_counter()
    expansion_states = 0
    expansion_complete = True
    round_no = 0
    while frontier and expansion_states < config.max_states:
        round_no += 1
        next_frontier = {}
        log(f"Expansion round {round_no}: {len(frontier)} states.")
        for state in frontier.values():
            if state.evaluation.valid:
                valid[_ckey(state.placements)] = state

            activated = set(state.evaluation.activated_region_ids)
            candidates = []
            for rid, covers in region_options.items():
                if rid in activated:
                    continue
                for cover in covers:
                    rank = _marginal_rank(state, cover, board, tolerances,
                                          desired, max_pieces)
                    if rank is not None:
                        candidates.append((rank[0], rank[1], rank[2],
                                           rid, rank[3]))
            if not candidates:
                continue
            candidates.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3],
                                           _ckey(x[4].placements)))
            # One most-efficient next region per state, with its best cached
            # cover. A small configurable branch count preserves alternatives.
            parent_children = {}
            chosen_regions = []
            for _, _, _, rid, merged in candidates:
                if rid in chosen_regions:
                    continue
                chosen_regions.append(rid)
                parent_children[_ckey(merged.placements)] = merged
                if len(chosen_regions) >= config.region_branch_width:
                    break

            # Add only genuinely new children; don't recount children inserted
            # by earlier parents in this same expansion round.
            for key, child in parent_children.items():
                if key not in visited:
                    visited.add(key)
                    next_frontier[key] = child
                    expansion_states += 1
                if expansion_states >= config.max_states:
                    break
            if expansion_states >= config.max_states:
                break

            # Also consider a direct connector which reduces island count.
            for connected in _connect_once(board, state, piece_types, tolerances,
                                           desired, max_pieces):
                key = _ckey(connected.placements)
                if key not in visited:
                    visited.add(key)
                    next_frontier[key] = connected
                    expansion_states += 1
                if expansion_states >= config.max_states:
                    break
        frontier = {k: v for k, v in next_frontier.items() if k in visited}
        # Bound frontier growth by prioritising AD, then PP and efficiency.
        if len(frontier) > config.beam_width:
            ordered = sorted(frontier.values(),
                             key=lambda s: (-(s.evaluation.attack+s.evaluation.defence)
                                            / max(1, s.pp),
                                            -(s.evaluation.attack+s.evaluation.defence),
                                            s.pp, _ckey(s.placements)))
            frontier = {_ckey(s.placements): s
                        for s in ordered[:config.beam_width]}
        log(f"  next frontier={len(frontier)}, valid={len(valid)}, "
            f"visited={len(visited)}, expansion states={expansion_states:,}.")
    if frontier and expansion_states >= config.max_states:
        expansion_complete = False
    log(f"Region/connection expansion finished in {time.perf_counter()-phase:.2f}s "
        f"({expansion_states:,} expansion states).")

    # Stage 3: choose the highest final penalised AD among valid states.
    final = dict(valid)
    for state in frontier.values():
        ev = evaluate_configuration(board, state.placements, tolerances, desired)
        if ev.valid and ev.total_excess <= 1:
            final[_ckey(state.placements)] = state

    complete = region_search_complete and expansion_complete
    explored_states = region_search_states + expansion_states
    if not final:
        empty = evaluate_configuration(board, (), tolerances, desired)
        return SearchResult((), empty, explored_states, candidate_count, complete,
                            "No valid configuration found within the M <= 1 search limit.")

    best = min(final.values(), key=lambda s: (
        -s.evaluation.objective, s.pp, len(s.placements), _ckey(s.placements)))
    log(f"Finished: {len(final)} valid configurations; best AD="
        f"{best.evaluation.objective}; states={explored_states:,}.")

    return SearchResult(
        best.placements, best.evaluation, explored_states, candidate_count, complete,
        "Best configuration found by cached region-first search."
        if complete else
        "Search state limit reached; best valid configuration found so far."
    )


def generate_relevant_candidates(board: Board, piece_types: Sequence[PieceType],
                                 max_candidates: int = 50_000):
    """Compatibility helper returning unique placements that can cover a region."""
    unique = {}
    for region in board.regions:
        for p in _region_candidates(region, piece_types):
            unique[_pkey(p)] = p
            if len(unique) > max_candidates:
                raise ValueError(f"Candidate limit exceeded ({max_candidates}).")
    return tuple(unique[k] for k in sorted(unique))
