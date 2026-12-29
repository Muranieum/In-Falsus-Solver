"""Cached region-first search for In Falsus Pieces.

The search retains a small set of low-PP covers per region, then builds
configurations by adding regions and connecting existing placement islands.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
from itertools import product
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



def _coverage_size(ps):
    return len({cell for piece in ps for cell in piece.cells})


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
                # Region-cover solutions must not spend the 0.89 multiplier.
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
                touched = any(any(_touches(p, old) for old in comp)
                              for comp in component_placements)
                if touched:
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



def _hex_distance(a: Axial, b: Axial) -> int:
    dq, dr = a[0] - b[0], a[1] - b[1]
    return max(abs(dq), abs(dr), abs(dq + dr))


def _closest_component_pairs(ps):
    """Return every island pair tied for the smallest cell-to-cell distance."""
    components = _components(ps)
    if len(components) < 2:
        return []
    distances = []
    best = None
    for i in range(len(components)):
        cells_i = {c for index in components[i] for c in ps[index].cells}
        for j in range(i + 1, len(components)):
            cells_j = {c for index in components[j] for c in ps[index].cells}
            distance = min(_hex_distance(a, b) for a in cells_i for b in cells_j)
            if best is None or distance < best:
                best = distance
                distances = [(components[i], components[j])]
            elif distance == best:
                distances.append((components[i], components[j]))
    return distances


def _placements_near(types, anchors, existing_keys):
    """Generate placements touching the supplied partial connector structure."""
    near_cells = set()
    for old in anchors:
        for q, r in old.cells:
            near_cells.add((q, r))
            near_cells.update((q + dq, r + dr) for dq, dr in DIRECTIONS)
    found = {}
    for piece in types:
        for tq, tr in near_cells:
            for pq, pr in piece.cells:
                anchor = (tq - pq, tr - pr)
                candidate = Placement(piece.name, piece.colour, anchor,
                                      translated_cells(piece, anchor))
                key = _pkey(candidate)
                if key in existing_keys or key in found:
                    continue
                if any(_touches(candidate, old) for old in anchors):
                    found[key] = candidate
    return tuple(found[k] for k in sorted(found))


def _retain_lowest_pp(items, limit):
    """Deduplicate and retain the lowest-PP geometries, coverage as tiebreaker."""
    unique = {}
    for item in items:
        key = _ckey(item.placements)
        old = unique.get(key)
        if old is None or item.pp < old.pp:
            unique[key] = item
    ordered = sorted(unique.values(), key=lambda x: (
        x.pp, x.evaluation.total_excess,
        -_coverage_size(x.placements), _ckey(x.placements)))
    if not ordered:
        return []
    best_pp = ordered[0].pp
    # Keep all minimum-PP entries first, then fill with PP+1 entries.
    return [x for x in ordered if x.pp <= best_pp + 1][:limit]


def _connected_variants(board, state, region_options, types, tolerances,
                        desired, max_pieces, config, counter):
    """Reconfigure active-region covers incrementally, then connect closest islands.

    At every combination stage only the best configured number of partial
    configurations survive. Connectivity considers only the closest island
    pair(s); tied pairs are all explored. Each connector depth is pruned to
    the same PP/coverage retention rule.
    """
    active = sorted(state.evaluation.activated_region_ids)
    if not active:
        return []

    # Incremental Cartesian combination with pruning after each region. This
    # deliberately avoids constructing the full 50**N product.
    partial = [_State((), evaluate_configuration(board, (), tolerances, desired), 0)]
    for rid in active:
        pool = region_options.get(rid, ())
        if not pool:
            return []
        expanded = []
        for base in partial:
            for cover in pool:
                if counter[0] >= config.max_states:
                    break
                counter[0] += 1
                by_key = {_pkey(p): p for p in base.placements}
                by_key.update({_pkey(p): p for p in cover.placements})
                ps = tuple(by_key[k] for k in sorted(by_key))
                ev = evaluate_configuration(board, ps, tolerances, desired)
                if not _allowed(ev, ps, max_pieces):
                    continue
                if not set(active[:active.index(rid) + 1]).issubset(ev.activated_region_ids):
                    continue
                expanded.append(_State(ps, ev, _pp(board, ps)))
            if counter[0] >= config.max_states:
                break
        partial = _retain_lowest_pp(expanded, config.max_region_configurations)
        if not partial or counter[0] >= config.max_states:
            break

    # Include the current configuration if it remains a valid realisation.
    current_ev = evaluate_configuration(board, state.placements, tolerances, desired)
    if _allowed(current_ev, state.placements, max_pieces) and set(active).issubset(current_ev.activated_region_ids):
        partial = _retain_lowest_pp(partial + [_State(
            state.placements, current_ev, _pp(board, state.placements))],
            config.max_region_configurations)

    connected = []
    frontier = partial
    seen = {_ckey(x.placements) for x in partial}
    depth_limit = config.max_connector_depth
    if depth_limit is None:
        depth_limit = max(0, max_pieces - min((len(x.placements) for x in partial), default=max_pieces))

    for _depth in range(depth_limit + 1):
        next_frontier = []
        for current in frontier:
            if counter[0] >= config.max_states:
                break
            pairs = _closest_component_pairs(current.placements)
            if not pairs:
                connected.append(current)
                continue
            # All pairs tied for closest are explored, no more distant pairs.
            for comp_a, comp_b in pairs:
                anchors = tuple(current.placements[i] for i in (*comp_a, *comp_b))
                base_disconnect = _raw_costs(board, current.placements)[2]
                chain_frontier = [(current.placements, anchors)]
                chain_seen = {_ckey(current.placements)}
                for _step in range(max(0, depth_limit - _depth)):
                    chain_next = []
                    for all_ps, chain_anchors in chain_frontier:
                        existing_keys = {_pkey(p) for p in all_ps}
                        for candidate in _placements_near(types, chain_anchors, existing_keys):
                            if counter[0] >= config.max_states:
                                break
                            counter[0] += 1
                            ps = tuple(sorted(all_ps + (candidate,), key=_pkey))
                            key = _ckey(ps)
                            if key in chain_seen:
                                continue
                            chain_seen.add(key)
                            ev = evaluate_configuration(board, ps, tolerances, desired)
                            if not _allowed(ev, ps, max_pieces):
                                continue
                            if not set(active).issubset(ev.activated_region_ids):
                                continue
                            item = _State(ps, ev, _pp(board, ps))
                            disconnect = _raw_costs(board, ps)[2]
                            if disconnect < base_disconnect:
                                next_frontier.append(item)
                            else:
                                # Continue a multi-piece bridge from the new
                                # connector without requiring immediate joining.
                                chain_next.append((ps, chain_anchors + (candidate,)))
                        if counter[0] >= config.max_states:
                            break
                    chain_frontier = chain_next
                    if not chain_frontier or counter[0] >= config.max_states:
                        break
        frontier = _retain_lowest_pp(next_frontier, config.max_region_configurations)
        if not frontier or counter[0] >= config.max_states:
            break

    connected.extend(x for x in frontier if _raw_costs(board, x.placements)[2] == 0)
    return _retain_lowest_pp(connected, config.max_region_configurations)


def _retain_states(items, limit):
    """Keep the lowest-PP states, using total occupied cells as tiebreaker."""
    unique = {}
    for item in items:
        key = _ckey(item.placements)
        old = unique.get(key)
        if old is None or item.pp < old.pp:
            unique[key] = item
    ordered = sorted(unique.values(), key=lambda x: (
        x.pp, x.evaluation.total_excess,
        -_coverage_size(x.placements), _ckey(x.placements)))
    return ordered[:limit]

def solve(board: Board, piece_types: Sequence[PieceType],
          tolerances: PenaltyTolerances,
          desired: DesiredOutcome = DesiredOutcome(),
          config: SearchConfig = SearchConfig()) -> SearchResult | None:
    started = time.perf_counter()

    def log(message):
        if config.verbose:
            print(f"[search +{time.perf_counter() - started:8.2f}s] {message}", flush=True)

    if not board.playable_cells or not board.regions or not piece_types:
        log("Stopped: board has no playable cells, no regions, or no enabled pieces.")
        return None

    max_pieces = tolerances.iota + 1
    if config.max_piece_count is not None:
        max_pieces = min(max_pieces, config.max_piece_count)
    log(f"Starting staged connectivity search: {len(board.regions)} regions, "
        f"{len(piece_types)} piece types; max pieces={max_pieces}.")

    region_options = {}
    region_search_states = 0
    complete = True
    candidate_count = 0
    phase = time.perf_counter()
    for index, region in enumerate(board.regions, 1):
        candidates = _region_candidates(region, piece_types)
        candidate_count += len(candidates)
        if candidate_count > config.max_candidates:
            raise ValueError(f"Candidate limit exceeded ({config.max_candidates}).")
        log(f"Region {index}/{len(board.regions)} {region.id}: {len(candidates)} candidate placements.")
        local_counter = [0]
        covers = _cover_region(board, region, candidates, tolerances, desired,
                               max_pieces, config, local_counter)
        region_search_states += local_counter[0]
        if local_counter[0] >= config.max_states:
            complete = False
        region_options[region.id] = covers
        log(f"  retained {len(covers)} covers; best PP={covers[0].pp if covers else 'none'}; "
            f"states={local_counter[0]:,}.")
    log(f"Region precomputation finished in {time.perf_counter()-phase:.2f}s; "
        f"{region_search_states:,} total region states.")

    if not any(region_options.values()):
        empty = evaluate_configuration(board, (), tolerances, desired)
        return SearchResult((), empty, region_search_states, candidate_count, complete,
                            "No region covers found within the M <= 1 limit.")

    # Start with the globally most efficient available region. Keep up to 50
    # alternatives for that region, with PP then coverage as tie-breakers.
    first_options = []
    for rid, covers in region_options.items():
        for cover in covers:
            first_options.append((cover.efficiency, -cover.pp,
                                  len(cover.coverage), rid, cover))
    first_options.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3], _ckey(x[4].placements)))
    first_rid = first_options[0][3]
    frontier = [_State(c.placements,
                       evaluate_configuration(board, c.placements, tolerances, desired), c.pp)
                for c in region_options[first_rid]]
    frontier = _retain_states(frontier, config.max_region_configurations)
    visited = {_ckey(s.placements) for s in frontier}
    valid = {}
    expansion_states = 0
    expansion_counter = [0]
    round_no = 1

    while frontier and expansion_states < config.max_states:
        log(f"Expansion round {round_no}: {len(frontier)} configurations.")
        children = []
        all_regions_done = True
        for state in frontier:
            if state.evaluation.valid and state.evaluation.total_excess <= 1:
                valid[_ckey(state.placements)] = state
            activated = set(state.evaluation.activated_region_ids)
            remaining = [rid for rid, covers in region_options.items()
                         if rid not in activated and covers]
            if not remaining:
                continue
            all_regions_done = False

            # Rank the next target region by marginal AD/PP for this exact
            # parent configuration. Only its 50 cached covers are considered.
            ranked_regions = []
            for rid in remaining:
                ranked_covers = []
                for cover in region_options[rid]:
                    merged = _merge(board, state, cover, tolerances, desired, max_pieces)
                    if merged is None:
                        continue
                    delta_pp = max(1, merged.pp - state.pp)
                    delta_ad = max(0, merged.evaluation.attack + merged.evaluation.defence
                                   - state.evaluation.attack - state.evaluation.defence)
                    ranked_covers.append((delta_ad / delta_pp, -merged.pp,
                                          sum(len(p.cells) for p in merged.placements), merged))
                if ranked_covers:
                    ranked_covers.sort(key=lambda x: (-x[0], -x[1], -x[2],
                                                      _ckey(x[3].placements)))
                    best = ranked_covers[0]
                    ranked_regions.append((best[0], -best[1], -best[2], rid,
                                           [x[3] for x in ranked_covers]))
            if not ranked_regions:
                continue
            ranked_regions.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
            # Before any disconnect penalty, take the best next region only.
            # Once a disconnect is introduced, evaluate both ways of adding
            # the next region and reconfiguring/connecting existing islands.
            current_disconnect = _raw_costs(board, state.placements)[2]
            selected = ranked_regions[:max(1, config.region_branch_width)]
            for _, _, _, rid, covers in selected:
                for child in covers[:config.max_region_configurations]:
                    if expansion_states >= config.max_states:
                        break
                    child_disconnect = _raw_costs(board, child.placements)[2]
                    children.append(child)
                    if child_disconnect > tolerances.disconnect:
                        # Compare the new-island route against reconfiguring
                        # cached covers and connecting the complete expanded
                        # region set. This is triggered on the first expansion
                        # that introduces a disconnect, not one round later.
                        connected_child = _connected_variants(
                            board, child, region_options, piece_types, tolerances,
                            desired, max_pieces, config, expansion_counter)
                        expansion_states = expansion_counter[0]
                        children.extend(connected_child)
                        if current_disconnect > 0:
                            connected_existing = _connected_variants(
                                board, state, region_options, piece_types, tolerances,
                                desired, max_pieces, config, expansion_counter)
                            expansion_states = expansion_counter[0]
                            for connected in connected_existing:
                                by_key = {_pkey(p): p for p in connected.placements}
                                by_key.update({_pkey(p): p for p in child.placements})
                                combined = tuple(by_key[k] for k in sorted(by_key))
                                combined_ev = evaluate_configuration(
                                    board, combined, tolerances, desired)
                                if _allowed(combined_ev, combined, max_pieces):
                                    children.append(_State(
                                        combined, combined_ev, _pp(board, combined)))
                    if expansion_counter[0] < config.max_states:
                        expansion_counter[0] += 1
                    expansion_states = expansion_counter[0]
                if expansion_states >= config.max_states:
                    break

            # If this state already has disconnects, also test whether its
            # active-region cover alternatives can make it cheaper to connect.
            if current_disconnect > tolerances.disconnect:
                connected = _connected_variants(
                    board, state, region_options, piece_types, tolerances,
                    desired, max_pieces, config,
                    expansion_counter)
                expansion_states = expansion_counter[0]
                children.extend(connected)

        if all_regions_done:
            break
        fresh = []
        for child in children:
            key = _ckey(child.placements)
            if key not in visited:
                visited.add(key)
                fresh.append(child)
        frontier = _retain_states(fresh, config.beam_width)
        log(f"  next frontier={len(frontier)}, valid={len(valid)}, "
            f"visited={len(visited):,}, expansion states={expansion_states:,}.")
        round_no += 1
        if not frontier:
            break

    if expansion_states >= config.max_states:
        complete = False
    log(f"Region/connectivity expansion finished in {time.perf_counter()-phase:.2f}s "
        f"({expansion_states:,} expansion states).")

    final = dict(valid)
    for state in frontier:
        ev = evaluate_configuration(board, state.placements, tolerances, desired)
        if ev.valid and ev.total_excess <= 1:
            final[_ckey(state.placements)] = state
    explored = region_search_states + expansion_states
    if not final:
        empty = evaluate_configuration(board, (), tolerances, desired)
        return SearchResult((), empty, explored, candidate_count, complete,
                            "No valid configuration found within the M <= 1 limit.")
    best = min(final.values(), key=lambda x: (-x.evaluation.objective, x.pp,
                                               len(x.placements), _ckey(x.placements)))
    log(f"Finished: {len(final)} valid configurations; best AD={best.evaluation.objective}; "
        f"states={explored:,}.")
    return SearchResult(best.placements, best.evaluation, explored, candidate_count,
                        complete, "Best configuration found by staged connectivity search."
                        if complete else
                        "Search state limit reached; best valid configuration found so far.")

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
