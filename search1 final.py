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
    excess: int


@dataclass(frozen=True)
class _State:
    placements: tuple[Placement, ...]
    evaluation: Evaluation
    pp: int
    # Chronological decisions are kept separately because placements are
    # canonicalised/sorted for state deduplication.
    history: tuple[str, ...] = ()



def _coverage_size(ps):
    return len({cell for piece in ps for cell in piece.cells})


def _pkey(p: Placement):
    return p.piece_name, p.anchor[0], p.anchor[1]


def _ckey(ps):
    return tuple(sorted(_pkey(p) for p in ps))


def _placement_label(p: Placement) -> str:
    return f"{p.piece_name}@({p.anchor[0]}, {p.anchor[1]})"


def _region_history_step(region_id, added, before_pp, after_pp):
    pieces = ", ".join(_placement_label(p) for p in added) or "(no new pieces)"
    return (f"Activate region {region_id}: {pieces} "
            f"[PP {before_pp} -> {after_pp}]")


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


def _allowed(ev: Evaluation, ps, max_pieces, max_excess=1):
    return len(ps) <= max_pieces and ev.total_excess <= max_excess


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
                  max_pieces, config, counter, log=None):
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

    retained = {}                 # (M class, exact coverage) -> best _Cover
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
                      (ev.attack + ev.defence) / max(1, pp), ev.total_excess)

        if min_pp is None or pp < min_pp:
            min_pp = pp
            retained = {key: old for key, old in retained.items()
                        if old.pp <= min_pp + 1}

        if pp > min_pp + 1:
            return

        cache_key = (ev.total_excess, coverage)
        old = retained.get(cache_key)
        if old is not None and (pp, -len(coverage), _ckey(ps)) >= (
                old.pp, -len(old.coverage), _ckey(old.placements)):
            return
        retained[cache_key] = item

        # Shared 50-entry capacity, while ensuring both M classes survive
        # whenever both have candidates. Remaining slots use the normal
        # PP/coverage/efficiency ordering.
        ordered = sorted(retained.values(), key=lambda x: (
            x.pp, -len(x.coverage), -x.efficiency, x.excess,
            _ckey(x.placements)))
        if len({x.excess for x in ordered}) > 1 and len(ordered) > config.configurations_per_pp:
            reserved = [next(x for x in ordered if x.excess == m) for m in (0, 1)]
            reserved_keys = {(x.excess, x.coverage) for x in reserved}
            rest = [x for x in ordered
                    if (x.excess, x.coverage) not in reserved_keys]
            kept = reserved + rest[:max(0, config.configurations_per_pp - len(reserved))]
            retained = {(x.excess, x.coverage): x for x in kept}
        else:
            retained = {(x.excess, x.coverage): x
                        for x in ordered[:config.configurations_per_pp]}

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
                          item.excess, _ckey(item.placements)),
    )


def _merge(board, state, cover, tolerances, desired, max_pieces, max_excess=1):
    by_key = {_pkey(p): p for p in state.placements}
    by_key.update({_pkey(p): p for p in cover.placements})
    ps = tuple(by_key[k] for k in sorted(by_key))
    ev = evaluate_configuration(board, ps, tolerances, desired)
    if len(ps) > max_pieces or ev.total_excess > max_excess:
        return None
    newly_activated = (set(ev.activated_region_ids)
                       - set(state.evaluation.activated_region_ids))
    # A transition may spend the one available excess point only when it
    # actually activates a region that was not active before.
    if ev.total_excess > state.evaluation.total_excess and not newly_activated:
        return None
    new_keys = {_pkey(p) for p in cover.placements} - {
        _pkey(p) for p in state.placements
    }
    added = [p for p in cover.placements if _pkey(p) in new_keys]
    new_pp = _pp(board, ps)
    step = _region_history_step(cover.region_id, added, state.pp, new_pp)
    return _State(ps, ev, new_pp, state.history + (step,))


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


def _placements_touching_cells(types, cells, existing_keys):
    """Generate unique placements that touch at least one supplied cell."""
    near_cells = set()
    for q, r in cells:
        near_cells.add((q, r))
        near_cells.update((q + dq, r + dr) for dq, dr in DIRECTIONS)

    found = {}
    for piece in types:
        for tq, tr in near_cells:
            for pq, pr in piece.cells:
                anchor = (tq - pq, tr - pr)
                candidate = Placement(
                    piece.name, piece.colour, anchor,
                    translated_cells(piece, anchor))
                key = _pkey(candidate)
                if key in existing_keys or key in found:
                    continue
                # The anchor construction places at least one candidate cell
                # on a supplied cell or one of its six neighbours.
                found[key] = candidate
    return tuple(found[k] for k in sorted(found))


def _closest_component_pairs(ps, limit_points=5):
    """Return all closest island pairs and their five closest cell pairs."""
    components = _components(ps)
    if len(components) < 2:
        return []
    component_cells = [
        (comp, tuple(sorted({cell for i in comp for cell in ps[i].cells})))
        for comp in components
    ]
    best = None
    result = []
    for i in range(len(component_cells)):
        comp_a, cells_a = component_cells[i]
        for j in range(i + 1, len(component_cells)):
            comp_b, cells_b = component_cells[j]
            pairs = sorted(
                (_hex_distance(a, b), a, b)
                for a in cells_a for b in cells_b)
            distance = pairs[0][0]
            if best is None or distance < best:
                best = distance
                result = [(comp_a, comp_b, pairs[:limit_points])]
            elif distance == best:
                result.append((comp_a, comp_b, pairs[:limit_points]))
    return result


def _component_region_ids(board, ps, component, tolerances, desired):
    component_ps = tuple(ps[i] for i in component)
    ev = evaluate_configuration(board, component_ps, tolerances, desired)
    return set(ev.activated_region_ids)


def _pair_realisations(board, state, comp_a, comp_b, region_options,
                       tolerances, desired, max_pieces, config, counter,
                       max_excess):
    """Reconfigure only the regions belonging to the selected two islands."""
    pair_indices = set(comp_a) | set(comp_b)
    untouched = tuple(
        p for i, p in enumerate(state.placements) if i not in pair_indices)
    ids_a = _component_region_ids(
        board, state.placements, comp_a, tolerances, desired)
    ids_b = _component_region_ids(
        board, state.placements, comp_b, tolerances, desired)
    pair_regions = sorted(ids_a | ids_b)
    if not pair_regions:
        return [state]

    partial = [_State(
        untouched,
        evaluate_configuration(board, untouched, tolerances, desired),
        _pp(board, untouched))]
    for rid in pair_regions:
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
                # Disconnect excess is temporarily allowed here: these are
                # deliberately disconnected island realisations that the
                # connector search is about to join. All other M excesses
                # remain constrained during reconfiguration.
                non_disconnect_excess = (ev.iota_penalty
                                         + ev.out_of_bounds_penalty
                                         + ev.overlap_penalty)
                if len(ps) > max_pieces or non_disconnect_excess > max_excess:
                    continue
                expanded.append(_State(ps, ev, _pp(board, ps)))
            if counter[0] >= config.max_states:
                break
        partial = _retain_lowest_pp(expanded, config.max_region_configurations)
        if not partial or counter[0] >= config.max_states:
            return []

    active = set(state.evaluation.activated_region_ids)
    valid = []
    for item in partial:
        if active.issubset(item.evaluation.activated_region_ids):
            valid.append(item)
    return valid


def _connection_candidates(board, state, comp_a, comp_b, point_pairs,
                           types, tolerances, desired, max_pieces, config,
                           counter, max_excess):
    """Find the cheapest complete connection using at most two new pieces."""
    ps0 = state.placements
    comp_a_ps = tuple(ps0[i] for i in comp_a)
    comp_b_ps = tuple(ps0[i] for i in comp_b)
    existing = {_pkey(p) for p in ps0}
    endpoint_a = {a for _, a, _ in point_pairs}
    endpoint_b = {b for _, _, b in point_pairs}

    def valid_extension(extra):
        ps = tuple(sorted(ps0 + tuple(extra), key=_pkey))
        ev = evaluate_configuration(board, ps, tolerances, desired)
        if not _allowed(ev, ps, max_pieces, max_excess):
            return None
        if not set(state.evaluation.activated_region_ids).issubset(
                ev.activated_region_ids):
            return None
        if _raw_costs(board, ps)[2] >= _raw_costs(board, ps0)[2]:
            return None
        return _State(ps, ev, _pp(board, ps))

    one_piece = {}
    for candidate in _placements_touching_cells(types, endpoint_a, existing):
        if not any(_touches(candidate, old) for old in comp_a_ps):
            continue
        if not any(_touches(candidate, old) for old in comp_b_ps):
            continue
        counter[0] += 1
        item = valid_extension((candidate,))
        if item is not None:
            one_piece[_ckey(item.placements)] = item
        if counter[0] >= config.max_states:
            return _retain_lowest_pp(list(one_piece.values()),
                                     config.max_region_configurations)

    # Any valid one-piece connection is strictly no worse in piece count
    # than a two-piece connection, so do not search two-piece bridges.
    if one_piece:
        return _retain_lowest_pp(list(one_piece.values()),
                                 config.max_region_configurations)

    # A first bridge piece must touch island A near one of the five closest
    # point pairs and be within one further piece's reach of island B.
    max_piece_span = max(
        (_hex_distance(a, b) for piece in types for a in piece.cells
         for b in piece.cells), default=0)
    b_cells = {cell for p in comp_b_ps for cell in p.cells}
    first_candidates = _placements_touching_cells(types, endpoint_a, existing)
    two_piece = {}
    for first in first_candidates:
        if not any(_touches(first, old) for old in comp_a_ps):
            continue
        if min((_hex_distance(c, b) for c in first.cells for b in b_cells),
               default=10**9) > max_piece_span + 1:
            continue
        first_key = _pkey(first)
        second_candidates = _placements_touching_cells(
            types, first.cells, existing | {first_key})
        for second in second_candidates:
            if not any(_touches(second, old) for old in comp_b_ps):
                continue
            counter[0] += 1
            item = valid_extension((first, second))
            if item is not None:
                two_piece[_ckey(item.placements)] = item
            if counter[0] >= config.max_states:
                break
        if counter[0] >= config.max_states:
            break
    return _retain_lowest_pp(list(two_piece.values()),
                             config.max_region_configurations)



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
                        desired, max_pieces, config, counter, max_excess=1,
                        connection_cache=None, explored_log=None):
    """Connect islands by reconfiguring selected regions and adding <=2 pieces.

    A single global pool is retained across tied closest island pairs and their
    five closest point-pairs. One-piece candidates are exhausted before the
    two-piece fallback is considered. The process repeats until disconnect is
    within tolerance or no legal connection can be found.
    """
    cache = connection_cache if connection_cache is not None else {}
    current = [state]
    completed = []

    def cache_candidates(point_pairs, existing_keys):
        # Cache each individual closest connection-point pair. A later cover
        # that shares a point pair reuses its candidate placements; only novel
        # point pairs are expanded. Every reused placement is still checked
        # against the new complete configuration before it can be accepted.
        pair_set = tuple(sorted(tuple(pair) for pair in point_pairs))
        if explored_log is not None and pair_set not in explored_log:
            explored_log.append(pair_set)
        merged = {}
        for point_pair in pair_set:
            if point_pair not in cache:
                _, endpoint_a, _ = point_pair
                generated = _placements_touching_cells(
                    types, {endpoint_a}, set())
                cache[point_pair] = {_pkey(x): x for x in generated}
            merged.update(cache[point_pair])
        return tuple(merged[k] for k in sorted(merged)
                     if k not in existing_keys)

    # A connector operation can add at most two pieces. Repeat separate
    # operations to resolve additional disconnected islands.
    while current and counter[0] < config.max_states:
        round_pool = {}
        any_one_piece = False
        for base in current:
            components = _components(base.placements)
            if len(components) - 1 <= tolerances.disconnect:
                completed.append(base)
                continue
            closest = _closest_component_pairs(base.placements, limit_points=5)
            for comp_a, comp_b, point_pairs in closest:
                if counter[0] >= config.max_states:
                    break
                realisations = _pair_realisations(
                    board, base, comp_a, comp_b, region_options, tolerances,
                    desired, max_pieces, config, counter, max_excess)
                for realised in realisations:
                    realised_components = _components(realised.placements)
                    if len(realised_components) - 1 <= tolerances.disconnect:
                        completed.append(realised)
                        continue
                    if len(realised_components) < 2:
                        continue
                    # Re-identify the two selected islands by overlap with the
                    # original pair's cells; reconfiguration may alter indices.
                    old_a = {c for i in comp_a for c in base.placements[i].cells}
                    old_b = {c for i in comp_b for c in base.placements[i].cells}
                    ranked = []
                    for i, comp in enumerate(realised_components):
                        cells = {c for j in comp for c in realised.placements[j].cells}
                        ranked.append((len(cells & old_a), len(cells & old_b), i))
                    ia = max(ranked, key=lambda x: (x[0], x[1]))[2]
                    ib = max(ranked, key=lambda x: (x[1], x[0]))[2]
                    if ia == ib:
                        continue
                    ca, cb = realised_components[ia], realised_components[ib]
                    points = point_pairs
                    existing = {_pkey(x) for x in realised.placements}
                    candidates = cache_candidates(points, existing)
                    a_ps = [realised.placements[i] for i in ca]
                    b_ps = [realised.placements[i] for i in cb]
                    for connector in candidates:
                        if not any(_touches(connector, x) for x in a_ps):
                            continue
                        if not any(_touches(connector, x) for x in b_ps):
                            continue
                        counter[0] += 1
                        ps = tuple(sorted(realised.placements + (connector,), key=_pkey))
                        ev = evaluate_configuration(board, ps, tolerances, desired)
                        non_disconnect_excess = (ev.iota_penalty
                                                 + ev.out_of_bounds_penalty
                                                 + ev.overlap_penalty)
                        if len(ps) > max_pieces or non_disconnect_excess > max_excess:
                            continue
                        if not set(realised.evaluation.activated_region_ids).issubset(ev.activated_region_ids):
                            continue
                        item = _State(ps, ev, _pp(board, ps), realised.history + (
                            f"Connect islands with {_placement_label(connector)} "
                            f"[PP {realised.pp} -> {_pp(board, ps)}]",))
                        round_pool[_ckey(ps)] = item
                        any_one_piece = True
                        if counter[0] >= config.max_states:
                            break
                    if counter[0] >= config.max_states:
                        break
                if counter[0] >= config.max_states:
                    break

        # If at least one one-piece result exists, never pay for a two-piece
        # bridge in this connection round. The pool is global across pairs.
        if not any_one_piece and counter[0] < config.max_states:
            two_pool = {}
            for base in current:
                components = _components(base.placements)
                if len(components) - 1 <= tolerances.disconnect:
                    continue
                for comp_a, comp_b, point_pairs in _closest_component_pairs(base.placements, 5):
                    realisations = _pair_realisations(
                        board, base, comp_a, comp_b, region_options, tolerances,
                        desired, max_pieces, config, counter, max_excess)
                    for realised in realisations:
                        comps = _components(realised.placements)
                        old_a = {c for i in comp_a for c in base.placements[i].cells}
                        old_b = {c for i in comp_b for c in base.placements[i].cells}
                        scores = []
                        for idx, comp in enumerate(comps):
                            cells = {c for j in comp for c in realised.placements[j].cells}
                            scores.append((len(cells & old_a), len(cells & old_b), idx))
                        ia = max(scores, key=lambda x:(x[0],x[1]))[2]
                        ib = max(scores, key=lambda x:(x[1],x[0]))[2]
                        if ia == ib:
                            continue
                        ca, cb = comps[ia], comps[ib]
                        a_ps = [realised.placements[i] for i in ca]
                        b_ps = [realised.placements[i] for i in cb]
                        existing = {_pkey(x) for x in realised.placements}
                        candidates = cache_candidates(point_pairs, existing)
                        max_span = max((_hex_distance(a,b) for t in types for a in t.cells for b in t.cells), default=0)
                        b_cells = {c for x in b_ps for c in x.cells}
                        for first in candidates:
                            if not any(_touches(first,x) for x in a_ps):
                                continue
                            if min((_hex_distance(c,b) for c in first.cells for b in b_cells), default=10**9) > max_span + 1:
                                continue
                            second_pool = _placements_touching_cells(types, first.cells, existing | {_pkey(first)})
                            for second in second_pool:
                                if not any(_touches(second,x) for x in b_ps):
                                    continue
                                counter[0] += 1
                                ps = tuple(sorted(realised.placements + (first,second), key=_pkey))
                                ev = evaluate_configuration(board, ps, tolerances, desired)
                                non_disconnect_excess = (ev.iota_penalty
                                                         + ev.out_of_bounds_penalty
                                                         + ev.overlap_penalty)
                                if len(ps) > max_pieces or non_disconnect_excess > max_excess:
                                    continue
                                if not set(realised.evaluation.activated_region_ids).issubset(ev.activated_region_ids):
                                    continue
                                if len(_components(ps)) >= len(_components(realised.placements)):
                                    continue
                                two_pool[_ckey(ps)] = _State(ps, ev, _pp(board,ps), realised.history + (
                                    f"Connect islands with {_placement_label(first)} + {_placement_label(second)} "
                                    f"[PP {realised.pp} -> {_pp(board,ps)}]",))
                                if counter[0] >= config.max_states:
                                    break
                            if counter[0] >= config.max_states:
                                break
                        if counter[0] >= config.max_states:
                            break
            round_pool = two_pool

        if not round_pool:
            break
        next_states = _retain_lowest_pp(list(round_pool.values()), config.max_region_configurations)
        current = []
        for item in next_states:
            if len(_components(item.placements)) - 1 <= tolerances.disconnect:
                completed.append(item)
            else:
                current.append(item)
        if not current:
            break

    completed.extend(x for x in current
                     if len(_components(x.placements)) - 1 <= tolerances.disconnect)
    return _retain_lowest_pp(completed, config.max_region_configurations)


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

def _run_expansion(board, piece_types, tolerances, desired, config, max_pieces,
                  region_options, max_excess, log=None):
    """Expand cached regions, invoking staged connectivity only past tolerance."""
    first_options = [(cover.efficiency, -cover.pp, len(cover.coverage), rid, cover)
                     for rid, covers in region_options.items() for cover in covers]
    if not first_options:
        return [], 0, True
    first_options.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3], _ckey(x[4].placements)))
    first_rid = first_options[0][3]
    frontier = [_State(c.placements,
                       evaluate_configuration(board,c.placements,tolerances,desired),
                       c.pp, (_region_history_step(c.region_id,c.placements,0,c.pp),))
                for c in region_options[first_rid] if c.excess <= max_excess]
    frontier = _retain_states(frontier, config.max_region_configurations)
    visited = {_ckey(x.placements) for x in frontier}
    valid = {}
    counter = [0]
    connection_cache = {}
    explored_point_sets = []
    round_no = 1

    while frontier and counter[0] < config.max_states:
        began = time.perf_counter()
        before = counter[0]
        children = []
        for state in frontier:
            if state.evaluation.valid and state.evaluation.total_excess <= max_excess:
                valid[_ckey(state.placements)] = state
            activated = set(state.evaluation.activated_region_ids)
            remaining = [(rid,covers) for rid,covers in region_options.items()
                         if rid not in activated and covers]
            if not remaining:
                continue
            state_keys = {_pkey(p) for p in state.placements}
            piece_budget = tolerances.iota + max_excess
            pieces_left = piece_budget - len(state_keys)
            ranked = []
            for rid, covers in remaining:
                # Region order is always based on its standalone cached
                # efficiency, never marginal AD/PP against this state.
                viable = []
                for cover in covers:
                    keys = {_pkey(p) for p in cover.placements}
                    if len(state_keys | keys) > piece_budget:
                        continue
                    merged = _merge(board,state,cover,tolerances,desired,max_pieces,max_excess)
                    if merged is not None:
                        viable.append((cover.efficiency, cover.pp,
                                       -len(cover.coverage), merged))
                if viable:
                    viable.sort(key=lambda x:(-x[0],x[1],x[2],_ckey(x[3].placements)))
                    ranked.append((viable[0][0],rid,viable))
            if not ranked:
                continue
            ranked.sort(key=lambda x:(-x[0],x[1]))
            for _, rid, viable in ranked[:max(1,config.region_branch_width)]:
                for _,_,_,child in viable[:config.max_region_configurations]:
                    if counter[0] >= config.max_states:
                        break
                    disconnect = _raw_costs(board,child.placements)[2]
                    if disconnect > tolerances.disconnect:
                        connected = _connected_variants(
                            board,child,region_options,piece_types,tolerances,desired,
                            max_pieces,config,counter,max_excess,connection_cache,
                            explored_point_sets)
                        children.extend(connected)
                    else:
                        children.append(child)
                    counter[0] += 1
                if counter[0] >= config.max_states:
                    break
        fresh=[]
        for child in children:
            key=_ckey(child.placements)
            if key not in visited:
                visited.add(key); fresh.append(child)
        frontier=_retain_states(fresh,config.beam_width)
        elapsed=time.perf_counter()-began
        if log is not None:
            pass_name="M=0" if max_excess==0 else "M<=1"
            log(f"{pass_name} expansion round {round_no}: {elapsed:.2f}s; "
                f"{counter[0]-before:,} states ({counter[0]:,} cumulative); "
                f"frontier {len(frontier)}; {len(valid)} valid; "
                f"{len(connection_cache)} cached point-pairs.")
        round_no += 1
    if log is not None and explored_point_sets:
        log(f"Explored {len(explored_point_sets)} five-point connection sets:")
        for point_set in explored_point_sets:
            details = "; ".join(
                f"d={distance} {a}<->{b}" for distance, a, b in point_set)
            log(f"  {details}")
    complete=counter[0] < config.max_states
    final=dict(valid)
    for item in frontier:
        ev=evaluate_configuration(board,item.placements,tolerances,desired)
        if ev.valid and ev.total_excess<=max_excess:
            final[_ckey(item.placements)]=item
    return list(final.values()),counter[0],complete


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
        return None

    max_pieces = tolerances.iota + 1
    if config.max_piece_count is not None:
        max_pieces = min(max_pieces, config.max_piece_count)

    region_options = {}
    region_search_states = 0
    complete = True
    candidate_count = 0
    phase = time.perf_counter()
    for region in board.regions:
        candidates = _region_candidates(region, piece_types)
        candidate_count += len(candidates)
        if candidate_count > config.max_candidates:
            raise ValueError(f"Candidate limit exceeded ({config.max_candidates}).")
        local_counter = [0]
        covers = _cover_region(board, region, candidates, tolerances, desired,
                               max_pieces, config, local_counter)
        region_search_states += local_counter[0]
        if local_counter[0] >= config.max_states:
            complete = False
        region_options[region.id] = {
            0: tuple(c for c in covers if c.excess == 0),
            1: tuple(c for c in covers if c.excess == 1),
        }
    log(f"Region precomputation: {time.perf_counter()-phase:.2f}s "
        f"({region_search_states:,} states).")

    if not any(pool[0] or pool[1] for pool in region_options.values()):
        empty = evaluate_configuration(board, (), tolerances, desired)
        return SearchResult((), empty, region_search_states, candidate_count,
                            complete, "No region covers found within the M <= 1 limit.")

    # Pass 1: strictly zero-excess configurations.
    pass0_options = {rid: pools[0] for rid, pools in region_options.items()
                     if pools[0]}
    phase = time.perf_counter()
    pass0, states0, complete0 = _run_expansion(
        board, piece_types, tolerances, desired, config, max_pieces,
        pass0_options, 0, log)
    log(f"M=0 expansion: {time.perf_counter()-phase:.2f}s ({states0:,} states).")

    # Pass 2: restart from the same region cache, allowing M=0 and M=1 covers.
    pass1_options = {rid: pools[0] + pools[1]
                     for rid, pools in region_options.items()
                     if pools[0] or pools[1]}
    phase = time.perf_counter()
    pass1, states1, complete1 = _run_expansion(
        board, piece_types, tolerances, desired, config, max_pieces,
        pass1_options, 1, log)
    log(f"M<=1 expansion: {time.perf_counter()-phase:.2f}s ({states1:,} states).")

    candidates = pass0 + pass1
    final = {}
    for state in candidates:
        key = _ckey(state.placements)
        old = final.get(key)
        if old is None or state.evaluation.objective > old.evaluation.objective:
            final[key] = state

    explored = region_search_states + states0 + states1
    complete = complete and complete0 and complete1
    if not final:
        empty = evaluate_configuration(board, (), tolerances, desired)
        return SearchResult((), empty, explored, candidate_count, complete,
                            "No valid configuration found within the M <= 1 limit.")

    best = min(final.values(), key=lambda x: (
        -x.evaluation.objective, x.pp, len(x.placements), _ckey(x.placements)))
    log(f"Finished in {time.perf_counter()-started:.2f}s; "
        f"{len(final)} valid configurations; best AD={best.evaluation.objective}; "
        f"{explored:,} states.")
    log("=" * 68)
    log("WINNING SOLUTION: CHRONOLOGICAL PIECE-PLACEMENT DECISIONS")
    log("=" * 68)
    if best.history:
        for index, step in enumerate(best.history, 1):
            log(f"{index:02d}. {step}")
    else:
        log("No chronological history was retained for this state.")
    log("-" * 68)
    log(f"Final pieces: {len(best.placements)} | Final PP: {best.pp} "
        f"| Final AD: {best.evaluation.objective}")
    log("=" * 68)
    return SearchResult(
        best.placements, best.evaluation, explored, candidate_count, complete,
        "Best configuration found by two-pass staged connectivity search."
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
