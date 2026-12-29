"""Region-first In Falsus search.

PP and efficiency rank exploration choices only. Final selection maximises
penalised AD. Search states are restricted to total excess M <= 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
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
    # beam_width remains for compatibility with existing main.py; unused.
    beam_width: int = 100
    max_piece_count: int | None = None
    max_candidates: int = 50_000
    region_branch_width: int = 4
    max_region_configurations: int = 250
    max_states: int = 100_000
    max_connector_depth: int | None = None
    # Keep at most this many configurations in each of the PP and PP+1 bands.
    configurations_per_pp: int = 50
    verbose: bool = True
    log_interval: int = 10_000

    def __post_init__(self):
        if min(self.beam_width, self.max_candidates, self.region_branch_width,
               self.max_region_configurations, self.max_states,
               self.configurations_per_pp, self.log_interval) < 1:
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
class _Config:
    region_ids: frozenset[str]
    placements: tuple[Placement, ...]
    evaluation: Evaluation
    pp: int


def _key(p: Placement):
    return p.piece_name, p.anchor[0], p.anchor[1]


def _config_key(ps):
    return tuple(sorted(_key(p) for p in ps))


def _touches(a: Placement, b: Placement) -> bool:
    if a.cells & b.cells:
        return True
    return any((q + dq, r + dr) in b.cells
               for q, r in a.cells for dq, dr in DIRECTIONS)


def _raw_costs(board: Board, ps: Sequence[Placement]):
    oob = sum(not p.cells <= board.playable_cells for p in ps)
    occupancy = {}
    for p in ps:
        for cell in p.cells:
            occupancy[cell] = occupancy.get(cell, 0) + 1
    overlap = sum(n >= 2 for n in occupancy.values())

    adjacency = [[] for _ in ps]
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            if _touches(ps[i], ps[j]):
                adjacency[i].append(j)
                adjacency[j].append(i)
    seen, islands = set(), 0
    for start in range(len(ps)):
        if start in seen:
            continue
        islands += 1
        seen.add(start)
        stack = [start]
        while stack:
            for nxt in adjacency[stack.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
    return oob, overlap, max(0, islands - 1)


def _pp(board: Board, ps: Sequence[Placement]) -> int:
    oob, overlap, disconnect = _raw_costs(board, ps)
    return len(ps) + oob + overlap + disconnect


def _allowed(ev: Evaluation, ps: Sequence[Placement], max_pieces: int) -> bool:
    return len(ps) <= max_pieces and ev.total_excess <= 1


def _region_candidates(board: Board, types: Sequence[PieceType],
                       limit: int):
    by_region = {}
    unique = set()
    for region in board.regions:
        found = {}
        for piece in types:
            if piece.colour != region.colour:
                continue
            for tq, tr in region.cells:
                for pq, pr in piece.cells:
                    anchor = (tq - pq, tr - pr)
                    p = Placement(piece.name, piece.colour, anchor,
                                  translated_cells(piece, anchor))
                    found[_key(p)] = p
        unique.update(found)
        if len(unique) > limit:
            raise ValueError(
                f"Candidate limit exceeded ({limit}); increase max_candidates "
                "or reduce enabled piece types."
            )
        by_region[region.id] = tuple(found[k] for k in sorted(found))
    return by_region


def _cover_region(board, region, candidates, tolerances, desired,
                  max_pieces, config, counter, log):
    """Enumerate covers, retaining a bounded number in the best PP bands."""
    target = region.cells
    options = {c: [] for c in target}
    for p in candidates:
        for c in p.cells & target:
            options[c].append(p)
    for c in options:
        options[c].sort(key=_key)

    # Each PP band is bounded. If a cheaper solution appears later, discard
    # bands that are no longer PP or PP+1 relative to the new minimum.
    found = {}
    best_pp = None
    chosen, chosen_keys = [], set()
    start_states = counter[0]
    last_log = start_states

    def retain(item):
        nonlocal best_pp, found
        if best_pp is None or item.pp < best_pp:
            best_pp = item.pp
            found = {k: v for k, v in found.items() if v.pp <= best_pp + 1}
        if item.pp > best_pp + 1:
            return
        band = [v for v in found.values() if v.pp == item.pp]
        if len(band) >= config.configurations_per_pp:
            return
        found[_config_key(item.placements)] = item

    def visit(covered):
        nonlocal last_log
        if counter[0] >= config.max_states:
            return
        counter[0] += 1
        if config.verbose and counter[0] - last_log >= config.log_interval:
            log(f"    {region.id}: visited {counter[0] - start_states:,} cover-search states; "
                f"retained {len(found)} configs; best PP={best_pp}")
            last_log = counter[0]
        if covered == target:
            ev = evaluate_configuration(board, chosen, tolerances, desired)
            if _allowed(ev, chosen, max_pieces):
                ps = tuple(chosen)
                retain(_Config(frozenset((region.id,)), ps, ev,
                               _pp(board, ps)))
            return
        if len(chosen) >= max_pieces:
            return
        uncovered = target - covered
        cell = min(uncovered, key=lambda c: sum(_key(p) not in chosen_keys
                                                 for p in options[c]))
        for p in options[cell]:
            if counter[0] >= config.max_states:
                break
            k = _key(p)
            if k in chosen_keys:
                continue
            chosen.append(p)
            chosen_keys.add(k)
            ev = evaluate_configuration(board, chosen, tolerances, desired)
            if _allowed(ev, chosen, max_pieces):
                visit(covered | (p.cells & target))
            chosen_keys.remove(k)
            chosen.pop()

    visit(frozenset())
    ordered = sorted(found.values(),
                     key=lambda x: (x.pp, len(x.placements),
                                    _config_key(x.placements)))
    log(f"  Region {region.id}: {counter[0] - start_states:,} states, "
        f"{len(ordered)} retained cover(s), best PP={best_pp}")
    return ordered


def _merge(board, a, b, tolerances, desired, max_pieces):
    combined = {_key(p): p for p in a.placements}
    combined.update({_key(p): p for p in b.placements})
    ps = tuple(combined[k] for k in sorted(combined))
    ev = evaluate_configuration(board, ps, tolerances, desired)
    if not _allowed(ev, ps, max_pieces):
        return None
    return _Config(a.region_ids | b.region_ids, ps, ev, _pp(board, ps))


def _starting_sets(board, desired):
    regions = list(board.regions)
    if (desired.trait_slots == desired.left_range == desired.right_range == 0
            and desired.colour_change == "None"):
        return [frozenset((r.id,)) for r in regions]
    result = []
    for n in range(1, len(regions) + 1):
        for subset in combinations(regions, n):
            traits = sum(r.stats.trait_slots for r in subset)
            left = sum(r.stats.left_range for r in subset)
            right = sum(r.stats.right_range for r in subset)
            colours = {r.stats.colour_change for r in subset
                       if r.stats.colour_change != "None"}
            if (traits >= desired.trait_slots and left >= desired.left_range
                    and right >= desired.right_range
                    and (desired.colour_change == "None"
                         or desired.colour_change in colours)):
                ids = frozenset(r.id for r in subset)
                if not any(old < ids for old in result):
                    result.append(ids)
    return result


def _region_efficiency(board, state, option):
    old = {_key(p) for p in state.placements}
    extra = [p for p in option.placements if _key(p) not in old]
    combined = state.placements + tuple(extra)
    added_pp = max(1, _pp(board, combined) - state.pp)
    added_ad = option.evaluation.attack + option.evaluation.defence
    return added_ad / added_pp, added_ad, -added_pp, min(option.region_ids)


def _connector_candidates(types, ps):
    existing = {_key(p) for p in ps}
    cells = {c for p in ps for c in p.cells}
    touch_cells = set(cells)
    for q, r in cells:
        touch_cells.update((q + dq, r + dr) for dq, dr in DIRECTIONS)
    result = {}
    for piece in types:
        for tq, tr in touch_cells:
            for pq, pr in piece.cells:
                anchor = (tq - pq, tr - pr)
                p = Placement(piece.name, piece.colour, anchor,
                              translated_cells(piece, anchor))
                if _key(p) not in existing and any(_touches(p, old) for old in ps):
                    result[_key(p)] = p
    return tuple(result[k] for k in sorted(result))


def _connect(board, state, types, tolerances, desired, max_pieces,
             config, counter):
    depth = config.max_connector_depth
    if depth is None:
        depth = max(0, max_pieces - len(state.placements))
    frontier = [state]
    results = {_config_key(state.placements): state}
    for _ in range(depth):
        nxt = {}
        for current in frontier:
            for p in _connector_candidates(types, current.placements):
                if counter[0] >= config.max_states:
                    break
                counter[0] += 1
                ps = current.placements + (p,)
                ev = evaluate_configuration(board, ps, tolerances, desired)
                if not _allowed(ev, ps, max_pieces):
                    continue
                # Retain connectors that actually reduce disconnect count.
                old_disconnect = _raw_costs(board, current.placements)[2]
                new_disconnect = _raw_costs(board, ps)[2]
                if new_disconnect >= old_disconnect:
                    continue
                item = _Config(current.region_ids, ps, ev, _pp(board, ps))
                k = _config_key(ps)
                nxt[k] = item
                results[k] = item
        frontier = list(nxt.values())
        if not frontier or counter[0] >= config.max_states:
            break
    return list(results.values())


def solve(board: Board, piece_types: Sequence[PieceType],
          tolerances: PenaltyTolerances,
          desired: DesiredOutcome = DesiredOutcome(),
          config: SearchConfig = SearchConfig()) -> SearchResult | None:
    started = time.perf_counter()

    def log(message):
        if config.verbose:
            elapsed = time.perf_counter() - started
            print(f"[search +{elapsed:8.2f}s] {message}", flush=True)

    if not board.playable_cells or not board.regions or not piece_types:
        log("Stopped: board has no playable cells, no regions, or no enabled pieces.")
        return None

    max_pieces = tolerances.iota + 1
    if config.max_piece_count is not None:
        max_pieces = min(max_pieces, config.max_piece_count)

    log(f"Starting search: {len(board.regions)} regions, {len(piece_types)} piece types; "
        f"max pieces={max_pieces}, state limit={config.max_states:,}, "
        f"retention={config.configurations_per_pp} per PP band.")
    phase = time.perf_counter()
    candidates = _region_candidates(board, piece_types, config.max_candidates)
    candidate_count = sum(len(v) for v in candidates.values())
    log(f"Candidate generation: {candidate_count:,} region-placement entries "
        f"in {time.perf_counter() - phase:.2f}s")

    counter = [0]
    region_options = {}
    phase = time.perf_counter()
    for i, region in enumerate(board.regions, 1):
        log(f"Covering region {i}/{len(board.regions)}: {region.id} "
            f"({len(candidates[region.id]):,} candidate placements)")
        region_options[region.id] = _cover_region(
            board, region, candidates[region.id], tolerances, desired,
            max_pieces, config, counter, log)
        if counter[0] >= config.max_states:
            log("State limit reached during region-cover enumeration.")
            break
    log(f"Region-cover phase finished in {time.perf_counter() - phase:.2f}s; "
        f"{sum(map(len, region_options.values()))} cover(s) retained.")

    states = {}
    phase = time.perf_counter()
    for ids in _starting_sets(board, desired):
        ordered = sorted(ids)
        partials = region_options.get(ordered[0], [])
        for rid in ordered[1:]:
            merged = {}
            for a in partials:
                for b in region_options.get(rid, []):
                    item = _merge(board, a, b, tolerances, desired, max_pieces)
                    if item:
                        merged[_config_key(item.placements)] = item
            partials = list(merged.values())
        for item in partials:
            states[_config_key(item.placements)] = item

    if not states and desired == DesiredOutcome():
        for options in region_options.values():
            for item in options:
                states[_config_key(item.placements)] = item
    log(f"Seed construction: {len(states)} unique starting configurations "
        f"in {time.perf_counter() - phase:.2f}s")

    visited = set(states)
    frontier = list(states.values())
    valid = {}
    phase = time.perf_counter()
    expansion_round = 0
    while frontier and counter[0] < config.max_states:
        expansion_round += 1
        nxt = {}
        log(f"Expansion round {expansion_round}: {len(frontier)} configurations; "
            f"{len(visited):,} unique configurations visited")
        for state in frontier:
            ev = evaluate_configuration(board, state.placements, tolerances, desired)
            if ev.valid and ev.total_excess <= 1:
                valid[_config_key(state.placements)] = state
            activated = set(ev.activated_region_ids)
            if set(region_options).issubset(activated):
                continue
            options = [option for rid, values in region_options.items()
                       if rid not in activated for option in values]
            ranked = sorted(options,
                            key=lambda x: _region_efficiency(board, state, x),
                            reverse=True)
            selected_ids = []
            for option in ranked:
                rid = next(iter(option.region_ids))
                if rid not in selected_ids:
                    selected_ids.append(rid)
                if len(selected_ids) == config.region_branch_width:
                    break
            for rid in selected_ids:
                for option in region_options[rid]:
                    if counter[0] >= config.max_states:
                        break
                    item = _merge(board, state, option, tolerances, desired, max_pieces)
                    if item is None:
                        continue
                    k = _config_key(item.placements)
                    if k not in visited:
                        visited.add(k)
                        nxt[k] = item
                        counter[0] += 1
        frontier = list(nxt.values())
        log(f"  Round {expansion_round} complete: {len(frontier)} next; "
            f"{len(valid)} valid; states={counter[0]:,}")
    log(f"Region expansion finished in {time.perf_counter() - phase:.2f}s.")

    phase = time.perf_counter()
    expanded = list(valid.values())
    connector_seeds = list(states.values()) + list(valid.values())
    log(f"Connector phase: {len(connector_seeds)} seed configurations")
    for i, state in enumerate(connector_seeds, 1):
        if counter[0] >= config.max_states:
            break
        before = counter[0]
        expanded.extend(_connect(board, state, piece_types, tolerances,
                                 desired, max_pieces, config, counter))
        if i % 25 == 0 or i == len(connector_seeds):
            log(f"  Connector seeds {i}/{len(connector_seeds)}; "
                f"{counter[0] - before:,} states in latest seed; total={counter[0]:,}")
    log(f"Connector phase finished in {time.perf_counter() - phase:.2f}s.")

    final = {}
    for state in expanded:
        ev = evaluate_configuration(board, state.placements, tolerances, desired)
        if ev.valid and ev.total_excess <= 1:
            final[_config_key(state.placements)] = _Config(
                state.region_ids, state.placements, ev,
                _pp(board, state.placements))

    complete = counter[0] < config.max_states
    if not final:
        empty = evaluate_configuration(board, (), tolerances, desired)
        log(f"Finished: no valid configuration; {counter[0]:,} states in "
            f"{time.perf_counter() - started:.2f}s")
        return SearchResult((), empty, counter[0], candidate_count, complete,
                            "No valid configuration found within the M <= 1 search limit.")

    best = min(final.values(), key=lambda x: (
        -x.evaluation.objective, x.pp, len(x.placements),
        _config_key(x.placements)))
    message = ("Best configuration found by region-first search." if complete else
               "Search state limit reached; best valid configuration found so far.")
    log(f"Finished: {len(final)} valid configurations; best objective="
        f"{best.evaluation.objective}; {counter[0]:,} states in "
        f"{time.perf_counter() - started:.2f}s")
    return SearchResult(best.placements, best.evaluation, counter[0],
                        candidate_count, complete, message)


def generate_relevant_candidates(board: Board, piece_types: Sequence[PieceType],
                                 max_candidates: int = 50_000):
    """Compatibility helper: unique placements that can cover a region cell."""
    by_region = _region_candidates(board, piece_types, max_candidates)
    unique = {_key(p): p for values in by_region.values() for p in values}
    return tuple(unique[k] for k in sorted(unique))
