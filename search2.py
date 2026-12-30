"""Fresh region/island search implementation for In Falsus Pieces.

This module intentionally does not call the legacy search implementation.
It reuses only the game's data types and authoritative evaluator from solver.py.

The expansion feasibility/termination policy is isolated in `_can_add_region`
for later refinement with the M=0/M=1 rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Iterable
import time

from solver import (
    Board, DesiredOutcome, Evaluation, PenaltyTolerances, PieceType, Placement,
    evaluate_configuration, translated_cells,
)

Axial = tuple[int, int]
DIRECTIONS: tuple[Axial, ...] = (
    (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)
)


@dataclass(frozen=True)
class SearchConfig:
    beam_width: int = 100
    max_piece_count: int | None = None
    max_candidates: int = 50_000
    max_region_configurations: int = 50
    max_states: int = 100_000
    max_connector_depth: int = 2
    verbose: bool = True
    log_interval: int = 10_000

    def __post_init__(self):
        if min(self.beam_width, self.max_candidates, self.max_region_configurations,
               self.max_states, self.log_interval) < 1:
            raise ValueError("Search limits must be positive.")
        if self.max_piece_count is not None and self.max_piece_count < 1:
            raise ValueError("max_piece_count must be positive.")
        if self.max_connector_depth < 0:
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
class RegionMetadata:
    region_id: str
    covers: tuple["RegionCover", ...]
    efficiency: float
    minimum_iota: int
    minimum_pp: int


@dataclass(frozen=True)
class RegionCover:
    region_id: str
    placements: tuple[Placement, ...]
    pp: int
    coverage: frozenset[Axial]
    efficiency: float
    excess: int


@dataclass(frozen=True)
class State:
    placements: tuple[Placement, ...]
    evaluation: Evaluation
    pp: int
    history: tuple[str, ...] = ()
    # Region IDs activated by the configuration are derived from evaluation.


@dataclass
class Counters:
    # Search/expansion states. This budget is independent of cover enumeration.
    states: int = 0
    # Region-cover enumeration has its own counter and completion flag.
    cover_states: int = 0
    candidates: int = 0
    complete: bool = True
    cover_complete: bool = True


def _pkey(p: Placement):
    return p.piece_name, p.anchor[0], p.anchor[1]


def _ckey(ps: Iterable[Placement]):
    return tuple(sorted(_pkey(p) for p in ps))


def _coverage(ps: Iterable[Placement]) -> frozenset[Axial]:
    return frozenset(cell for p in ps for cell in p.cells)


def _coverage_size(ps: Iterable[Placement]) -> int:
    return len(_coverage(ps))


def _touches(a: Placement, b: Placement) -> bool:
    if a.cells & b.cells:
        return True
    return any((q + dq, r + dr) in b.cells
               for q, r in a.cells for dq, dr in DIRECTIONS)


def _components(ps: Sequence[Placement]) -> list[tuple[int, ...]]:
    adjacency = [[] for _ in ps]
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            if _touches(ps[i], ps[j]):
                adjacency[i].append(j)
                adjacency[j].append(i)
    result, seen = [], set()
    for start in range(len(ps)):
        if start in seen:
            continue
        stack, component = [start], []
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


def _raw_costs(board: Board, ps: Sequence[Placement]) -> tuple[int, int, int]:
    oob = sum(not p.cells <= board.playable_cells for p in ps)
    occupancy: dict[Axial, int] = {}
    for p in ps:
        for cell in p.cells:
            occupancy[cell] = occupancy.get(cell, 0) + 1
    overlap = sum(count >= 2 for count in occupancy.values())
    disconnect = max(0, len(_components(ps)) - 1)
    return oob, overlap, disconnect


def _pp(board: Board, ps: Sequence[Placement]) -> int:
    oob, overlap, disconnect = _raw_costs(board, ps)
    return len(ps) + oob + overlap + disconnect


def _canonical(ps: Iterable[Placement]) -> tuple[Placement, ...]:
    by_key = {_pkey(p): p for p in ps}
    return tuple(by_key[k] for k in sorted(by_key))


def _region_candidates(region, piece_types: Sequence[PieceType]) -> tuple[Placement, ...]:
    found = {}
    for piece in piece_types:
        if piece.colour != region.colour:
            continue
        for tq, tr in region.cells:
            for pq, pr in piece.cells:
                anchor = (tq - pq, tr - pr)
                placement = Placement(piece.name, piece.colour, anchor,
                                      translated_cells(piece, anchor))
                found[_pkey(placement)] = placement
    return tuple(found[k] for k in sorted(found))


def _enumerate_region_covers(board: Board, region, candidates: Sequence[Placement],
                             tolerances: PenaltyTolerances, desired: DesiredOutcome,
                             max_pieces: int, config: SearchConfig,
                             counters: Counters, region_counter: list[int]) -> tuple[RegionCover, ...]:
    """Enumerate minimum-PP covers only; rank equal-PP covers by coverage."""
    target = region.cells
    by_cell = {cell: [] for cell in target}
    for p in candidates:
        for cell in p.cells & target:
            by_cell[cell].append(p)
    for cell in by_cell:
        by_cell[cell].sort(key=_pkey)

    chosen: list[Placement] = []
    chosen_keys: set[tuple] = set()
    occupancy: dict[Axial, int] = {}
    minimum_pp: int | None = None
    retained: dict[tuple, RegionCover] = {}

    def lower_bound() -> int:
        return (len(chosen)
                + sum(not p.cells <= board.playable_cells for p in chosen)
                + sum(n >= 2 for n in occupancy.values()))

    def retain_current():
        nonlocal minimum_pp, retained
        ps = _canonical(chosen)
        pp = _pp(board, ps)
        ev = evaluate_configuration(board, ps, tolerances, desired)
        # Only admissible covers may establish or lower the minimum PP.
        if ev.total_excess > 1:
            return
        if minimum_pp is None or pp < minimum_pp:
            minimum_pp = pp
            retained.clear()
        if pp != minimum_pp:
            return
        cov = _coverage(ps)
        item = RegionCover(region.id, ps, pp, cov,
                           (ev.attack + ev.defence) / max(1, pp),
                           ev.total_excess)
        key = (ev.total_excess, cov)
        old = retained.get(key)
        if old is None or _ckey(ps) < _ckey(old.placements):
            retained[key] = item
        ordered = sorted(retained.values(), key=lambda x: (
            x.pp, -len(x.coverage), -x.efficiency, x.excess,
            _ckey(x.placements)))
        # Preserve both excess classes if both exist, within the shared cap.
        if len({x.excess for x in ordered}) > 1 and len(ordered) > config.max_region_configurations:
            reserved = [next(x for x in ordered if x.excess == m) for m in (0, 1)]
            reserve_keys = {(x.excess, x.coverage) for x in reserved}
            rest = [x for x in ordered if (x.excess, x.coverage) not in reserve_keys]
            ordered = reserved + rest[:config.max_region_configurations - len(reserved)]
        else:
            ordered = ordered[:config.max_region_configurations]
        retained = {(x.excess, x.coverage): x for x in ordered}

    def visit(covered: frozenset[Axial], target_count: int):
        nonlocal minimum_pp
        if region_counter[0] >= config.max_states:
            counters.cover_complete = False
            return
        region_counter[0] += 1
        counters.cover_states += 1
        if minimum_pp is not None and lower_bound() > minimum_pp:
            return
        if covered == target:
            if len(chosen) == target_count:
                retain_current()
            return
        if len(chosen) >= target_count:
            return
        uncovered = target - covered
        cell = min(uncovered, key=lambda c: sum(_pkey(p) not in chosen_keys for p in by_cell[c]))
        options = sorted(by_cell[cell], key=lambda p: (
            -len(p.cells & uncovered), not p.cells <= board.playable_cells,
            -len(p.cells), _pkey(p)))
        for p in options:
            key = _pkey(p)
            if key in chosen_keys:
                continue
            added = p.cells & uncovered
            if not added:
                continue
            chosen.append(p)
            chosen_keys.add(key)
            for c in p.cells:
                occupancy[c] = occupancy.get(c, 0) + 1
            visit(covered | added, target_count)
            for c in p.cells:
                occupancy[c] -= 1
                if occupancy[c] == 0:
                    del occupancy[c]
            chosen_keys.remove(key)
            chosen.pop()
            if region_counter[0] >= config.max_states:
                break

    for count in range(1, max_pieces + 1):
        if minimum_pp is not None and count > minimum_pp:
            break
        if region_counter[0] >= config.max_states:
            counters.cover_complete = False
            break
        visit(frozenset(), count)

    return tuple(sorted(retained.values(), key=lambda x: (
        x.pp, -len(x.coverage), -x.efficiency, _ckey(x.placements))))


def _build_region_metadata(board, piece_types, tolerances, desired,
                           max_pieces, config, counters):
    metadata = {}
    for region in board.regions:
        candidates = _region_candidates(region, piece_types)
        counters.candidates += len(candidates)
        if counters.candidates > config.max_candidates:
            raise ValueError(f"Candidate limit exceeded ({config.max_candidates}).")
        # Match search.py: max_states is a per-region cover-search budget.
        # The aggregate counter is for reporting only.
        region_counter = [0]
        covers = _enumerate_region_covers(
            board, region, candidates, tolerances, desired, max_pieces,
            config, counters, region_counter)
        if region_counter[0] >= config.max_states:
            counters.cover_complete = False
        if not covers:
            continue
        min_pp = min(c.pp for c in covers)
        minimum_iota = min(len(c.placements) for c in covers if c.pp == min_pp)
        # All covers have minimum PP; use the best cached cover's AD/PP.
        efficiency = max(c.efficiency for c in covers)
        metadata[region.id] = RegionMetadata(
            region.id, covers, efficiency, minimum_iota, min_pp)
    return metadata


def _merge_region_candidate(board, state: State, placements: Iterable[Placement],
                            tolerances, desired, max_pieces, max_excess) -> State | None:
    """Merge a region before connectivity repair; temporarily ignore D excess."""
    ps = _canonical(tuple(state.placements) + tuple(placements))
    ev = evaluate_configuration(board, ps, tolerances, desired)
    non_disconnect_excess = (ev.iota_penalty + ev.out_of_bounds_penalty
                             + ev.overlap_penalty)
    # Once a state already uses the M<=1 excess allowance, do not let this
    # region addition introduce any further Iota excess.
    if (state.evaluation.total_excess >= 1
            and ev.iota_penalty > state.evaluation.iota_penalty):
        return None
    # An addition that creates a new Iota excess must connect without any
    # connector repair. If it introduces a new disconnect, reject it here
    # rather than spending the remaining search budget in Operations A/B.
    if (ev.iota_penalty > state.evaluation.iota_penalty
            and ev.disconnect_penalty > state.evaluation.disconnect_penalty):
        return None
    if len(ps) > max_pieces or non_disconnect_excess > max_excess:
        return None
    if not set(state.evaluation.activated_region_ids).issubset(ev.activated_region_ids):
        return None
    return State(ps, ev, _pp(board, ps), state.history)


def _merge_state(board, state: State, placements: Iterable[Placement],
                 tolerances, desired, max_pieces, max_excess) -> State | None:
    ps = _canonical(tuple(state.placements) + tuple(placements))
    ev = evaluate_configuration(board, ps, tolerances, desired)
    if len(ps) > max_pieces or ev.total_excess > max_excess:
        return None
    # Never silently lose an already activated region while reconfiguring.
    if not set(state.evaluation.activated_region_ids).issubset(ev.activated_region_ids):
        return None
    return State(ps, ev, _pp(board, ps), state.history)


def _hex_distance(a: Axial, b: Axial) -> int:
    dq, dr = a[0] - b[0], a[1] - b[1]
    return max(abs(dq), abs(dr), abs(dq + dr))


def _island_records(ps: Sequence[Placement]):
    records = []
    for component in _components(ps):
        placements = tuple(ps[i] for i in component)
        records.append({"placements": placements,
                        "cells": _coverage(placements),
                        "region_ids": None})
    return records


def _closest_island_pairs(ps: Sequence[Placement], limit_points: int = 5):
    islands = _island_records(ps)
    if len(islands) < 2:
        return []
    best_distance = None
    result = []
    for i in range(len(islands)):
        for j in range(i + 1, len(islands)):
            pairs = sorted((_hex_distance(a, b), a, b)
                           for a in islands[i]["cells"] for b in islands[j]["cells"])
            distance = pairs[0][0]
            record = (islands[i], islands[j], pairs[:limit_points])
            if best_distance is None or distance < best_distance:
                best_distance, result = distance, [record]
            elif distance == best_distance:
                result.append(record)
    return result


def _region_ids_in_island(board, island_ps, tolerances, desired):
    ev = evaluate_configuration(board, island_ps, tolerances, desired)
    return tuple(ev.activated_region_ids)


def _island_pool(board, state: State, island_ps: Sequence[Placement], metadata,
                 tolerances, desired, max_pieces, max_excess,
                 config: SearchConfig, counters: Counters):
    """Rebuild one island using its activated regions' cached covers only."""
    region_ids = _region_ids_in_island(board, island_ps, tolerances, desired)
    if not region_ids:
        return [tuple(island_ps)]
    # Keep connector/non-region placements already belonging to this island.
    # Only placements represented by cached region covers are candidates for
    # replacement during reconfiguration.
    region_cover_keys = {
        _pkey(p)
        for rid in region_ids if rid in metadata
        for cover in metadata[rid].covers for p in cover.placements
    }
    fixed = tuple(p for p in island_ps if _pkey(p) not in region_cover_keys)
    partial = [fixed]
    for rid in region_ids:
        info = metadata.get(rid)
        if info is None:
            return []
        expanded = {}
        for base in partial:
            for cover in info.covers:
                if counters.states >= config.max_states:
                    counters.complete = False
                    break
                counters.states += 1
                ps = _canonical(base + cover.placements)
                expanded[_ckey(ps)] = ps
            if counters.states >= config.max_states:
                break
        ordered = sorted(expanded.values(), key=lambda ps: (
            _pp(board, ps), -_coverage_size(ps), _ckey(ps)))
        partial = ordered[:config.max_region_configurations]
        if not partial:
            return []
    result = []
    old_active = set(state.evaluation.activated_region_ids)
    for local_ps in partial:
        ev_local = evaluate_configuration(board, local_ps, tolerances, desired)
        if not set(region_ids).issubset(ev_local.activated_region_ids):
            continue
        if len(local_ps) <= max_pieces and ev_local.total_excess <= max_excess:
            result.append(tuple(local_ps))
    return result


def _select_best_pair(board, state: State, island_a, island_b, metadata,
                      tolerances, desired, max_pieces, max_excess,
                      config, counters, reconfigure_a=True, reconfigure_b=True):
    """Return only shortest-distance, then largest-coverage island pair(s)."""
    pool_a = (_island_pool(board, state, island_a["placements"], metadata,
                           tolerances, desired, max_pieces, max_excess,
                           config, counters) if reconfigure_a else [island_a["placements"]])
    pool_b = (_island_pool(board, state, island_b["placements"], metadata,
                           tolerances, desired, max_pieces, max_excess,
                           config, counters) if reconfigure_b else [island_b["placements"]])
    if not pool_a or not pool_b:
        return []
    best_distance = None
    ranked = []
    for a in pool_a:
        for b in pool_b:
            if counters.states >= config.max_states:
                counters.complete = False
                break
            counters.states += 1
            distance = min((_hex_distance(x, y) for x in _coverage(a) for y in _coverage(b)),
                           default=10**9)
            coverage = len(_coverage(a) | _coverage(b))
            if best_distance is None or distance < best_distance:
                best_distance, ranked = distance, [(distance, coverage, a, b)]
            elif distance == best_distance:
                ranked.append((distance, coverage, a, b))
        if counters.states >= config.max_states:
            break
    if not ranked:
        return []
    best_coverage = max(x[1] for x in ranked)
    chosen = {}
    for distance, coverage, a, b in ranked:
        if distance == best_distance and coverage == best_coverage:
            chosen[(_ckey(a), _ckey(b))] = (a, b)
    return list(chosen.values())


def _placements_touching(types, cells, existing_keys):
    near = set(cells)
    for q, r in tuple(cells):
        near.update((q + dq, r + dr) for dq, dr in DIRECTIONS)
    found = {}
    for piece in types:
        for tq, tr in near:
            for pq, pr in piece.cells:
                anchor = (tq - pq, tr - pr)
                p = Placement(piece.name, piece.colour, anchor,
                              translated_cells(piece, anchor))
                key = _pkey(p)
                if key not in existing_keys:
                    found[key] = p
    return tuple(found[k] for k in sorted(found))


def _connector_search(board, base: State, island_a, island_b, point_pairs,
                      piece_types, tolerances, desired, max_pieces,
                      max_excess, config, counters):
    """Try 0, then 1, then 2 connector pieces; stop at first successful depth."""
    ps0 = _canonical(base.placements)
    comps_before = len(_components(ps0))
    # Zero-piece connection is the selected reconfiguration itself.
    untouched = [p for p in ps0 if _pkey(p) not in
                 ({_pkey(x) for x in island_a} | {_pkey(x) for x in island_b})]
    endpoint_a = {a for _, a, _ in point_pairs}
    endpoint_b = {b for _, _, b in point_pairs}

    def evaluate_extra(extra, history_text):
        ps = _canonical(ps0 + tuple(extra))
        ev = evaluate_configuration(board, ps, tolerances, desired)
        if len(ps) > max_pieces or ev.total_excess > max_excess:
            return None
        if not set(base.evaluation.activated_region_ids).issubset(ev.activated_region_ids):
            return None
        if len(_components(ps)) >= comps_before:
            return None
        return State(ps, ev, _pp(board, ps), base.history + (history_text,))

    # Zero-piece connection means the selected A/B island configurations now
    # touch or overlap after reconfiguration. `ps0` is already the rebuilt
    # complete configuration, so test the selected pair directly.
    ev0 = evaluate_configuration(board, ps0, tolerances, desired)
    pair_connected = any(_touches(a, b) for a in island_a for b in island_b)
    if pair_connected and ev0.total_excess <= max_excess:
        return [State(ps0, ev0, _pp(board, ps0), base.history +
                       ("Connect islands by reconfiguring existing region covers (0 connectors).",))]

    existing = {_pkey(p) for p in ps0}
    a_ps, b_ps = tuple(island_a), tuple(island_b)
    # No connector can be added if the piece/Iota budget is already exhausted.
    if len(ps0) >= max_pieces:
        return []
    one = {}
    for connector in _placements_touching(piece_types, endpoint_a | endpoint_b, existing):
        if not any(_touches(connector, p) for p in a_ps):
            continue
        if not any(_touches(connector, p) for p in b_ps):
            continue
        counters.states += 1
        item = evaluate_extra((connector,),
                              f"Connect islands with {_label(connector)} (1 connector).")
        if item:
            one[_ckey(item.placements)] = item
        if counters.states >= config.max_states:
            counters.complete = False
            break
    if one:
        return _retain_by_coverage(list(one.values()), config.max_region_configurations)

    # Two connectors are impossible unless two Iota slots remain. This avoids
    # constructing and traversing the second-placement pool needlessly.
    if config.max_connector_depth < 2 or len(ps0) + 2 > max_pieces:
        return []
    two = {}
    max_span = max((_hex_distance(a, b) for t in piece_types
                    for a in t.cells for b in t.cells), default=0)
    for first in _placements_touching(piece_types, endpoint_a, existing):
        if not any(_touches(first, p) for p in a_ps):
            continue
        if min((_hex_distance(c, b) for c in first.cells for b in endpoint_b),
               default=10**9) > max_span + 1:
            continue
        second_pool = _placements_touching(piece_types, first.cells, existing | {_pkey(first)})
        for second in second_pool:
            if not any(_touches(second, p) for p in b_ps):
                continue
            counters.states += 1
            item = evaluate_extra((first, second),
                                  f"Connect islands with {_label(first)} + {_label(second)} (2 connectors).")
            if item:
                two[_ckey(item.placements)] = item
            if counters.states >= config.max_states:
                counters.complete = False
                break
        if counters.states >= config.max_states:
            break
    return _retain_by_coverage(list(two.values()), config.max_region_configurations)


def _label(p: Placement) -> str:
    return f"{p.piece_name}@({p.anchor[0]}, {p.anchor[1]})"


def _retain_by_coverage(states: Sequence[State], limit: int) -> list[State]:
    unique = {}
    for state in states:
        key = _ckey(state.placements)
        old = unique.get(key)
        if old is None or state.pp < old.pp:
            unique[key] = state
    ordered = sorted(unique.values(), key=lambda s: (
        -_coverage_size(s.placements), s.pp, -s.evaluation.objective,
        _ckey(s.placements)))
    return ordered[:limit]


def _pool_a_b(a_states: Sequence[State], b_states: Sequence[State], limit: int) -> list[State]:
    """Merge A/B alternatives, reserving approximately half the slots for each."""
    a = _retain_by_coverage(a_states, limit)
    b = _retain_by_coverage(b_states, limit)
    half_a = (limit + 1) // 2
    half_b = limit // 2
    selected = a[:half_a] + b[:half_b]
    seen = {_ckey(s.placements) for s in selected}
    remaining = [s for s in a[half_a:] + b[half_b:] if _ckey(s.placements) not in seen]
    selected.extend(remaining[:max(0, limit - len(selected))])
    return _retain_by_coverage(selected, limit)


def _island_distance(a, b):
    return min((_hex_distance(x, y) for x in a["cells"] for y in b["cells"]),
               default=10**9)


def _operation_a(board, state, new_region: RegionMetadata, metadata,
                 piece_types, tolerances, desired, max_pieces, max_excess,
                 config, counters):
    """Add C and connect it to the closest existing island.

    Each existing island is considered once. A single-region island may be
    reconfigured from its cached covers; a multi-region island stays fixed.
    The new region C is always reconfigured from its complete cached cover pool.
    Only globally shortest-distance, then largest-coverage pairings proceed.
    """
    current_islands = _island_records(state.placements)
    if not current_islands:
        results = []
        for cover in new_region.covers:
            if counters.states >= config.max_states:
                counters.complete = False
                break
            counters.states += 1
            child = _merge_state(board, state, cover.placements, tolerances,
                                 desired, max_pieces, max_excess)
            if child:
                results.append(State(child.placements, child.evaluation, child.pp,
                                     state.history + (f"Activate {new_region.region_id}.",)))
        return results

    if not new_region.covers:
        return []
    c_seed = new_region.covers[0].placements
    c_record = {"placements": tuple(c_seed), "cells": _coverage(c_seed)}
    pairings = []
    best_distance = None
    best_coverage = None

    for island in current_islands:
        island_ids = _region_ids_in_island(
            board, island["placements"], tolerances, desired)
        # A single-region island can be reconfigured. A composite island is
        # held fixed, while C is always varied through its cached covers.
        reconfigure_existing = len(island_ids) == 1
        selected = _select_best_pair(
            board, state, island, c_record, metadata, tolerances, desired,
            max_pieces, max_excess, config, counters,
            reconfigure_existing, True)
        for existing_ps, c_ps in selected:
            distance = min((_hex_distance(x, y)
                            for x in _coverage(existing_ps)
                            for y in _coverage(c_ps)), default=10**9)
            coverage = len(_coverage(existing_ps) | _coverage(c_ps))
            if (best_distance is None or distance < best_distance or
                    (distance == best_distance and coverage > best_coverage)):
                best_distance, best_coverage = distance, coverage
                pairings = [(island, existing_ps, c_ps)]
            elif distance == best_distance and coverage == best_coverage:
                pairings.append((island, existing_ps, c_ps))

    results = []
    for island, existing_ps, c_ps in pairings:
        old_keys = {_pkey(p) for p in island["placements"]}
        combined = _canonical(
            tuple(p for p in state.placements if _pkey(p) not in old_keys)
            + tuple(existing_ps) + tuple(c_ps))
        ev = evaluate_configuration(board, combined, tolerances, desired)
        if len(combined) > max_pieces or ev.total_excess > max_excess:
            continue
        if not set(state.evaluation.activated_region_ids).issubset(ev.activated_region_ids):
            continue
        base = State(combined, ev, _pp(board, combined), state.history)
        point_pairs = sorted(
            (_hex_distance(x, y), x, y)
            for x in _coverage(existing_ps) for y in _coverage(c_ps))[:5]
        results.extend(_connector_search(
            board, base, tuple(existing_ps), tuple(c_ps), point_pairs,
            piece_types, tolerances, desired, max_pieces, max_excess,
            config, counters))
    return results


def _operation_b(board, state, metadata, piece_types, tolerances, desired,
                 max_pieces, max_excess, config, counters):
    """Connect the globally closest pair of currently existing islands."""
    results = []
    closest = _closest_island_pairs(state.placements, 5)
    for island_a, island_b, point_pairs in closest:
        # Reconfigure both selected islands from their independent cached pools.
        selected = _select_best_pair(
            board, state, island_a, island_b, metadata, tolerances, desired,
            max_pieces, max_excess, config, counters, True, True)
        for a, b in selected:
            selected_keys = {_pkey(p) for p in island_a["placements"] + island_b["placements"]}
            combined = _canonical(tuple(p for p in state.placements if _pkey(p) not in selected_keys)
                                  + tuple(a) + tuple(b))
            ev = evaluate_configuration(board, combined, tolerances, desired)
            if len(combined) > max_pieces or ev.total_excess > max_excess:
                continue
            base = State(combined, ev, _pp(board, combined), state.history)
            points = sorted(
                (_hex_distance(x, y), x, y)
                for x in _coverage(a) for y in _coverage(b))[:5]
            results.extend(_connector_search(
                board, base, tuple(a), tuple(b), points,
                piece_types, tolerances, desired, max_pieces, max_excess,
                config, counters))
    return results


def _can_add_region(board: Board, info: RegionMetadata, state: State,
                    tolerances: PenaltyTolerances, max_pieces: int,
                    max_excess: int) -> bool:
    """Cheap, safe feasibility checks using the already-cached region covers.

    This deliberately avoids calling evaluate_configuration for every possible
    region. A cover is feasible only if its genuinely new placements fit the
    remaining piece budget. In M=0, their unavoidable OOB-piece cost is also
    checked against the remaining OOB tolerance. Overlap and disconnect are
    not estimated here because combining covers can make those costs non-additive.
    """
    existing = {_pkey(p) for p in state.placements}
    current_oob = sum(not p.cells <= board.playable_cells for p in state.placements)
    for cover in info.covers:
        if cover.excess > max_excess:
            continue
        new_placements = tuple(
            p for p in cover.placements if _pkey(p) not in existing)
        new_count = len(existing) + len(new_placements)
        if new_count > max_pieces:
            continue
        # If the current state already spends the M<=1 excess allowance,
        # reject covers that would increase its Iota excess.
        current_excess = state.evaluation.total_excess
        current_iota_excess = state.evaluation.iota_penalty
        new_iota_excess = max(0, new_count - tolerances.iota)
        if current_excess >= 1 and new_iota_excess > current_iota_excess:
            continue
        added_oob = sum(not p.cells <= board.playable_cells for p in new_placements)
        if max_excess == 0:
            # Preserve the original M=0 OOB feasibility check.
            if current_oob + added_oob > tolerances.out_of_bounds:
                continue
        else:
            # M<=1: OOB is monotonic, so its minimum possible excess after
            # this addition must fit in the remaining shared excess budget.
            current_excess = state.evaluation.total_excess
            oob_min = current_oob + added_oob
            if oob_min > tolerances.out_of_bounds + (1 - current_excess):
                continue
        return True
    return False


def _retain_frontier(states: Sequence[State], limit: int) -> list[State]:
    """Legacy-style frontier retention: PP first, coverage second."""
    unique = {}
    for state in states:
        key = _ckey(state.placements)
        old = unique.get(key)
        if old is None or state.pp < old.pp:
            unique[key] = state
    return sorted(unique.values(), key=lambda x: (
        x.pp, x.evaluation.total_excess, -_coverage_size(x.placements),
        _ckey(x.placements)))[:limit]


def _run_pass(board, piece_types, tolerances, desired, config, metadata,
              max_excess, max_pieces, counters, log):
    if not metadata:
        return []

    # Rank only regions that have covers admissible in this pass. This avoids
    # an M=1-only region becoming the M=0 seed and producing an empty frontier.
    eligible = []
    for info in metadata.values():
        covers = tuple(c for c in info.covers if c.excess <= max_excess)
        if covers:
            pass_efficiency = max(c.efficiency for c in covers)
            eligible.append((info, covers, pass_efficiency))
    eligible.sort(key=lambda x: (-x[2], x[0].minimum_iota, x[0].region_id))
    if not eligible:
        return []

    first, first_covers, _ = eligible[0]
    frontier = []
    for cover in first_covers:
        if len(cover.placements) > max_pieces:
            continue
        ev = evaluate_configuration(board, cover.placements, tolerances, desired)
        frontier.append(State(
            cover.placements, ev, _pp(board, cover.placements),
            (f"Activate region {first.region_id} using " +
             ", ".join(_label(p) for p in cover.placements),)))
    frontier = _retain_frontier(frontier, config.beam_width)
    visited = {_ckey(s.placements) for s in frontier}
    if log:
        log(f"M={'0' if max_excess == 0 else '<=1'} initial frontier: "
            f"{len(frontier)} configurations from region {first.region_id}.")

    valid = {}
    round_no = 1
    while frontier and counters.states < config.max_states:
        began = time.perf_counter()
        next_frontier = []
        debug_expansion = (max_excess == 1 and round_no == 6 and log is not None)
        if debug_expansion:
            log(f"DEBUG expansion 6 START: parents={len(frontier)}, "
                f"beam_width={config.beam_width}, state_budget={config.max_states:,}, "
                f"states_used={counters.states:,}.")
        for parent_index, state in enumerate(frontier, 1):
            parent_started = time.perf_counter()
            parent_generated_start = len(next_frontier)
            parent_states_start = counters.states
            if max_excess == 1 and state.evaluation.total_excess > 1:
                continue
            if state.evaluation.valid and state.evaluation.total_excess <= max_excess:
                valid[_ckey(state.placements)] = state

            activated = set(state.evaluation.activated_region_ids)
            remaining = [info for info, covers, _ in eligible
                         if info.region_id not in activated
                         and _can_add_region(board, info, state, tolerances,
                                             max_pieces, max_excess)]
            if debug_expansion:
                log(f"DEBUG E6 P{parent_index:03d}/{len(frontier)}: "
                    f"pieces={len(state.placements)}, PP={state.pp}, "
                    f"excess={state.evaluation.total_excess} "
                    f"(I={state.evaluation.iota_penalty}, O={state.evaluation.out_of_bounds_penalty}, "
                    f"V={state.evaluation.overlap_penalty}, D={state.evaluation.disconnect_penalty}), "
                    f"activated={sorted(activated)}, feasible_regions="
                    f"{[(x.region_id, len(x.covers)) for x in remaining]}")
                if parent_index == 1:
                    log("DEBUG E6 P001 HISTORY (placement decision order):")
                    for step_no, step in enumerate(state.history, 1):
                        log(f"DEBUG E6 P001 HISTORY {step_no:02d}: {step}")
                    log("DEBUG E6 P001 CURRENT PIECES (canonical list; not placement order):")
                    for piece_no, placement in enumerate(state.placements, 1):
                        log(f"DEBUG E6 P001 PIECE {piece_no:02d}: {_label(placement)}")
            if not remaining:
                if debug_expansion:
                    log(f"DEBUG E6 P{parent_index:03d}: SKIP no feasible unactivated region "
                        f"({time.perf_counter()-parent_started:.3f}s).")
                continue

            # Try regions in naive-efficiency order. A metadata-feasible region
            # can still fail its actual merge, so do not let it block lower-ranked
            # regions. The first region with at least one legal direct merge wins.
            chosen_region = None
            direct = []
            for info in remaining:
                region_started = time.perf_counter()
                before_region_states = counters.states
                pass_covers = tuple(c for c in info.covers if c.excess <= max_excess)
                trial = []
                for cover_index, cover in enumerate(pass_covers, 1):
                    if counters.states >= config.max_states:
                        counters.complete = False
                        break
                    counters.states += 1
                    merged = _merge_region_candidate(
                        board, state, cover.placements, tolerances, desired,
                        max_pieces, max_excess)
                    if merged is not None:
                        trial.append(merged)
                        if debug_expansion and parent_index == 1:
                            added = tuple(p for p in merged.placements
                                          if _pkey(p) not in {_pkey(x) for x in state.placements})
                            log(f"DEBUG E6 P001 COVER {info.region_id} #{cover_index}: "
                                f"added={len(added)}, total_pieces={len(merged.placements)}, "
                                f"PP={merged.pp}, excess={merged.evaluation.total_excess} "
                                f"(I={merged.evaluation.iota_penalty}, "
                                f"O={merged.evaluation.out_of_bounds_penalty}, "
                                f"V={merged.evaluation.overlap_penalty}, "
                                f"D={merged.evaluation.disconnect_penalty})")
                            for added_no, placement in enumerate(added, 1):
                                log(f"DEBUG E6 P001 COVER {info.region_id} #{cover_index} "
                                    f"ADDED {added_no:02d}: {_label(placement)}")
                if debug_expansion:
                    log(f"DEBUG E6 P{parent_index:03d} REGION {info.region_id}: "
                        f"covers={len(pass_covers)}, attempted={counters.states-before_region_states}, "
                        f"merged={len(trial)}, "
                        f"elapsed={time.perf_counter()-region_started:.3f}s, "
                        f"state_budget_hit={counters.states >= config.max_states}")
                if trial:
                    chosen_region, direct = info, trial
                    break
                if counters.states >= config.max_states:
                    break
            if chosen_region is None:
                if debug_expansion:
                    log(f"DEBUG E6 P{parent_index:03d}: no direct merge; "
                        f"generated=0, states_added={counters.states-parent_states_start}, "
                        f"elapsed={time.perf_counter()-parent_started:.3f}s.")
                continue

            if debug_expansion:
                log(f"DEBUG E6 P{parent_index:03d}: CHOSE {chosen_region.region_id}; "
                    f"direct_merges={len(direct)}.")
            over_tolerance = [s for s in direct
                              if _raw_costs(board, s.placements)[2] > tolerances.disconnect]
            within_tolerance = [s for s in direct
                                if _raw_costs(board, s.placements)[2] <= tolerances.disconnect]
            next_frontier.extend(within_tolerance)
            if not over_tolerance:
                continue

            # The new architecture begins here: compare adding/connecting C (A)
            # against connecting the closest existing islands (B).
            op_started = time.perf_counter()
            before_a_states = counters.states
            a_results = _operation_a(
                board, state, chosen_region, metadata, piece_types, tolerances,
                desired, max_pieces, max_excess, config, counters)
            a_elapsed = time.perf_counter() - op_started
            a_state_delta = counters.states - before_a_states
            op_started = time.perf_counter()
            before_b_states = counters.states
            b_results = _operation_b(
                board, state, metadata, piece_types, tolerances, desired,
                max_pieces, max_excess, config, counters)
            b_elapsed = time.perf_counter() - op_started
            b_state_delta = counters.states - before_b_states
            if debug_expansion:
                log(f"DEBUG E6 P{parent_index:03d} OPERATIONS: "
                    f"A results={len(a_results)}, states={a_state_delta:,}, time={a_elapsed:.3f}s; "
                    f"B results={len(b_results)}, states={b_state_delta:,}, time={b_elapsed:.3f}s.")
                if parent_index == 1:
                    for result_no, result in enumerate(b_results, 1):
                        log(f"DEBUG E6 P001 B RESULT {result_no:02d}: "
                            f"pieces={len(result.placements)}, PP={result.pp}, "
                            f"excess={result.evaluation.total_excess}; "
                            f"history={result.history}")
            a_delta = min((s.pp - state.pp for s in a_results), default=10**9)
            b_delta = min((s.pp - state.pp for s in b_results), default=10**9)
            if a_delta < b_delta:
                next_frontier.extend(s for s in a_results if s.pp - state.pp == a_delta)
            elif b_delta < a_delta:
                next_frontier.extend(s for s in b_results if s.pp - state.pp == b_delta)
            elif a_delta < 10**9:
                next_frontier.extend(_pool_a_b(a_results, b_results,
                                               config.max_region_configurations))

            if debug_expansion:
                log(f"DEBUG E6 P{parent_index:03d} END: "
                    f"children_added={len(next_frontier)-parent_generated_start}, "
                    f"states_added={counters.states-parent_states_start:,}, "
                    f"elapsed={time.perf_counter()-parent_started:.3f}s.")
            if counters.states >= config.max_states:
                counters.complete = False
                break

        fresh = []
        for child in next_frontier:
            key = _ckey(child.placements)
            if key not in visited:
                visited.add(key)
                fresh.append(child)
        frontier = _retain_frontier(fresh, config.beam_width)
        elapsed = time.perf_counter() - began
        if debug_expansion:
            log(f"DEBUG expansion 6 END: generated={len(next_frontier)}, "
                f"unique_new={len(fresh)}, retained={len(frontier)}, "
                f"visited_total={len(visited):,}, states_used={counters.states:,}, "
                f"elapsed={elapsed:.3f}s.")
        if log:
            log(f"M={'0' if max_excess == 0 else '<=1'} expansion {round_no}: "
                f"{elapsed:.2f}s, frontier={len(frontier)}, valid={len(valid)}, "
                f"states={counters.states:,}.")
        round_no += 1

    if counters.states >= config.max_states:
        counters.complete = False
    for state in frontier:
        if state.evaluation.valid and state.evaluation.total_excess <= max_excess:
            valid[_ckey(state.placements)] = state
    return list(valid.values())


def solve(board: Board, piece_types: Sequence[PieceType],
          tolerances: PenaltyTolerances,
          desired: DesiredOutcome = DesiredOutcome(),
          config: SearchConfig = SearchConfig()) -> SearchResult | None:
    started = time.perf_counter()

    def log(message):
        if config.verbose:
            print(f"[search2 +{time.perf_counter() - started:8.2f}s] {message}", flush=True)

    if not board.playable_cells or not board.regions or not piece_types:
        return None

    counters = Counters()
    # Provisional pass budgets. The nuanced stop-condition rules are isolated
    # in _can_add_region and deliberately left for the next design iteration.
    m0_budget = tolerances.iota
    m1_budget = tolerances.iota + 1
    if config.max_piece_count is not None:
        m0_budget = min(m0_budget, config.max_piece_count)
        m1_budget = min(m1_budget, config.max_piece_count)

    phase = time.perf_counter()
    metadata = _build_region_metadata(
        board, piece_types, tolerances, desired, max(1, m1_budget), config, counters)
    log(f"Region metadata: {len(metadata)} regions, {counters.candidates:,} candidates, "
        f"{counters.cover_states:,} cover-search states in {time.perf_counter()-phase:.2f}s.")
    if not counters.cover_complete:
        log(f"WARNING: at least one region reached its per-region cover-search limit "
            f"({config.max_states:,}); other regions were searched independently.")
    if not metadata:
        empty = evaluate_configuration(board, (), tolerances, desired)
        return SearchResult((), empty, counters.cover_states, counters.candidates,
                            counters.cover_complete, "No minimum-PP region covers found.")

    all_results = []
    search_states = 0
    search_complete = True
    phase = time.perf_counter()
    if m0_budget >= 1:
        pass_counters = Counters()
        all_results.extend(_run_pass(
            board, piece_types, tolerances, desired, config, metadata,
            0, m0_budget, pass_counters, log))
        search_states += pass_counters.states
        search_complete = search_complete and pass_counters.complete
    log(f"M=0 pass finished in {time.perf_counter()-phase:.2f}s.")
    phase = time.perf_counter()
    if m1_budget >= 1:
        pass_counters = Counters()
        all_results.extend(_run_pass(
            board, piece_types, tolerances, desired, config, metadata,
            1, m1_budget, pass_counters, log))
        search_states += pass_counters.states
        search_complete = search_complete and pass_counters.complete
    log(f"M<=1 pass finished in {time.perf_counter()-phase:.2f}s.")

    unique = {}
    for state in all_results:
        key = _ckey(state.placements)
        old = unique.get(key)
        if old is None or state.evaluation.objective > old.evaluation.objective:
            unique[key] = state
    if not unique:
        empty = evaluate_configuration(board, (), tolerances, desired)
        return SearchResult((), empty, counters.cover_states + search_states,
                            counters.candidates,
                            counters.cover_complete and search_complete,
                            "No valid configuration found.")
    best = min(unique.values(), key=lambda s: (
        -s.evaluation.objective, s.pp, len(s.placements), _ckey(s.placements)))
    log(f"Finished: {len(unique)} valid configurations; best AD={best.evaluation.objective}; "
        f"{search_states:,} expansion states (+ {counters.cover_states:,} cover-search states).")
    for i, line in enumerate(best.history, 1):
        log(f"{i:02d}. {line}")
    return SearchResult(
        best.placements, best.evaluation, counters.cover_states + search_states,
        counters.candidates, counters.cover_complete and search_complete,
        "Best configuration found by fresh region/island search."
        if counters.cover_complete and search_complete else
        "A state limit was reached; best valid configuration found so far.")


def generate_relevant_candidates(board: Board, piece_types: Sequence[PieceType],
                                 max_candidates: int = 50_000):
    found = {}
    for region in board.regions:
        for p in _region_candidates(region, piece_types):
            found[_pkey(p)] = p
            if len(found) > max_candidates:
                raise ValueError(f"Candidate limit exceeded ({max_candidates}).")
    return tuple(found[k] for k in sorted(found))
