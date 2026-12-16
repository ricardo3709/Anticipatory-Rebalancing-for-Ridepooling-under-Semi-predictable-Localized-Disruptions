"""One per-wave vehicle balance shared by DP and OB.

This module holds everything DP, OB, the reactive policy and (later) FH share:
wave geometry, demand estimation, requirement, local supply, the allocation of
local supply across waves, candidate exclusion, target placement, and the
assignment model builder.

Units. kappa is "passengers one vehicle serves during one wave of length
SLICE_DURATION". The requirement of any zone over a slice of length l is
    n = ceil(lambda_z * l / kappa_z).

Demand rate (DEMAND_FORECAST_MODE). Only origin, request time and group size
are read from the observation log; never the surge tag.
    KNOWN_PHI     lambda = phi_hat * baseline, baseline from requests with
                  origin in the predicted coverage and Req_time in
                  [t - H_back, min(t, predicted_start)], divided by that window;
                  if the window is shorter than MIN_BASELINE_WINDOW the value
                  frozen at the last epoch before predicted onset is used.
                  phi is therefore applied once (observed arrivals after onset,
                  which already contain the surge, are not scaled again).
    ONLINE        before predicted onset lambda = PHI_PRIOR * baseline; after
                  onset lambda = observed in-zone rate over
                  [max(predicted_start, t - ONLINE_WINDOW), t], no multiplier.
    MISSPECIFIED  KNOWN_PHI with phi_hat = PHI_FACTOR * phi.
phi_hat is a field of the forecast object (src/simulator/forecast.py),
set from the mode when the forecast is built; zone_phi returns it.

Requirement per visible wave: n_exp = ceil(D_exp / kappa_dis),
n_req = max(ceil(theta * n_exp), n_floor) with COVERAGE_FLOOR, else
ceil(theta * n_exp); theta = REQUIREMENT_SCALE, used identically
by DP and OB; theta < 1 is equivalent to dividing kappa_dis by theta.

Local supply. Every vehicle not already committed to a wave whose available
node (from the shared terminal cache: idle now -> t; working -> end of its
schedule) lies in the zone's predicted coverage. The zone's visible waves are
processed in chronological order; wave w with deadline T_w takes
used = min(need, #local vehicles with available_time <= T_w not yet used),
need = max(0, n_req - a_kw), so each local vehicle is credited to exactly one
wave (of one zone: zones are processed in Disruption_ID order and a vehicle
credited to one zone is not credited again).

Benchmark relocations. A vehicle on a benchmark relocation (status
REBALANCING) whose destination node lies in zone k's predicted coverage is
credited to zone k in the same cascade, by its arrival time at the
destination, to the earliest visible wave whose deadline it meets; it is
then not a candidate. If it arrives after the last visible deadline it is not
credited and stays a candidate; a relocation to a node outside every forecast
zone is handled as before (local supply by its available node, candidate).

Candidate exclusion. A vehicle whose available node lies in zone k's
predicted coverage is infeasible for every slot of zone k; a vehicle credited
as local supply is not a candidate for any slot.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Set, Tuple

import gurobipy as gp
import numpy as np
import scipy.sparse as sp
from gurobipy import GRB

from src.simulator.config import (
    DEMAND_FORECAST_MODE,
    DISRUPTION_HISTORY_WINDOW,
    MAX_PICKUP_WAIT_TIME,
    MIN_BASELINE_WINDOW,
    ONLINE_WINDOW,
    PHI_FACTOR,
    PHI_PRIOR,
    SERVICE_TIME,
    SLICE_DURATION,
    COVERAGE_FLOOR,
    REQUIREMENT_SCALE,
    WALK_RESTRICTION,
    KAPPA_FOR_UNRESTRICTED_EVENTS,
)
from src.simulator.route_functions import ALL_PATH_TIME_MATRIX, NODES, get_timeCost
from src.simulator.types import VehicleStatus
from src.rebalancer.opportunity_cost import reachable_nodes_cached

DEMAND_FORECAST_MODES = ("KNOWN_PHI", "ONLINE", "MISSPECIFIED")

# ---------------------------------------------------------------------------
# Geometry helpers (moved unchanged from anticipatory_disruption_ilp*.py)
# ---------------------------------------------------------------------------


def _reachable_nodes(origin: int, tau: float) -> np.ndarray:
    """Nodes reachable from `origin` within driving time `tau` (time > 0)."""
    return reachable_nodes_cached(int(origin), float(tau), False)


def _node_coords(node_ids) -> np.ndarray:
    sub = NODES.set_index('node_id').loc[list(node_ids), ['latitude', 'longitude']]
    return sub.to_numpy()


def _kmeans_candidate_points(zone_node_ids: List[int], n_clusters: int,
                             rng: np.random.Generator,
                             max_iter: int = 25) -> List[int]:
    """Lloyd's k-means on (lat, lon), each centroid snapped to its nearest zone node."""
    if n_clusters <= 0 or len(zone_node_ids) == 0:
        return []
    n_clusters = min(n_clusters, len(zone_node_ids))

    coords = _node_coords(zone_node_ids)
    init_idx = rng.choice(len(zone_node_ids), size=n_clusters, replace=False)
    centroids = coords[init_idx].copy()

    for _ in range(max_iter):
        d2 = ((coords[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(d2, axis=1)
        new_centroids = centroids.copy()
        for k in range(n_clusters):
            mask = labels == k
            if mask.any():
                new_centroids[k] = coords[mask].mean(axis=0)
        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids

    snapped = []
    used = set()
    for c in centroids:
        d2 = ((coords - c) ** 2).sum(axis=1)
        order = np.argsort(d2)
        for i in order:
            nid = int(zone_node_ids[i])
            if nid not in used:
                snapped.append(nid)
                used.add(nid)
                break
    return snapped


def covering_set(zone_nodes: List[int], tau: float) -> List[int]:
    """Greedy set cover: the in-zone nodes it picks, in pick order.

    Repeatedly picks the zone node that covers the most still-uncovered zone
    nodes, where p covers i iff ALL_PATH_TIME_MATRIX[p, i] <= tau (p covers
    itself). A vehicle standing at every returned node at the wave start
    covers the whole zone within tau. Greedy, not an exact minimum cover.
    """
    if not zone_nodes:
        return []
    zone_set = set(int(n) for n in zone_nodes)
    reach_cache = {}
    for p in zone_set:
        reach = set(_reachable_nodes(p, tau).tolist())
        reach_cache[p] = reach & zone_set
        reach_cache[p].add(p)  # a node always covers itself

    uncovered = set(zone_set)
    selected = []
    while uncovered:
        best_p = None
        best_cover = -1
        for p in zone_set:
            cnt = len(reach_cache[p] & uncovered)
            if cnt > best_cover:
                best_cover = cnt
                best_p = p
        if best_p is None or best_cover <= 0:
            break
        uncovered -= reach_cache[best_p]
        selected.append(int(best_p))
    return selected


def _min_covering_count(zone_nodes: List[int], tau: float) -> int:
    """Greedy set cover size (at least 1 for a non-empty zone)."""
    if not zone_nodes:
        return 0
    return max(1, len(covering_set(zone_nodes, tau)))


def _zone_covering_set(zone, tau: float) -> List[int]:
    """Cached greedy covering nodes of the zone's predicted coverage."""
    cache = getattr(zone, '_covering_set_cache', None)
    if cache is not None and cache[0] == float(tau):
        return cache[1]
    nodes = covering_set(list(zone.predicted_coverage), tau)
    zone._covering_set_cache = (float(tau), nodes)
    return nodes


def _zone_floor(zone, tau: float) -> int:
    """Cached n_k^floor per disruption zone (size of the greedy cover)."""
    cached = getattr(zone, '_n_floor_cache', None)
    if cached is not None:
        return cached
    zone_nodes = list(zone.predicted_coverage)
    n_floor = max(1, len(_zone_covering_set(zone, tau))) if zone_nodes else 0
    zone._n_floor_cache = n_floor
    return n_floor


def achieved_coverage(vehicle_nodes, zone_nodes, tau) -> float:
    """Share of zone nodes reachable within tau from at least one vehicle node."""
    zone = np.array(sorted(int(n) for n in zone_nodes), dtype=np.int64)
    if len(zone) == 0:
        return float('nan')
    vnodes = np.unique(np.array([int(n) for n in vehicle_nodes], dtype=np.int64))
    if len(vnodes) == 0:
        return 0.0
    T = np.asarray(ALL_PATH_TIME_MATRIX[np.ix_(vnodes, zone)], dtype=float)
    covered = ((T >= 0) & (T <= tau)).any(axis=0)
    # a vehicle standing on a zone node covers it
    covered |= np.isin(zone, vnodes)
    return float(covered.mean())


def _disruption_source_nodes(visible_zones, system_time) -> Set[int]:
    """Nodes in active (predicted) disruption coverages; DP takes no donors there."""
    nodes = set()
    for zone in visible_zones:
        if not (zone.predicted_start_time <= system_time
                < zone.predicted_end_time):
            continue
        nodes.update(int(n) for n in zone.predicted_coverage)
    return nodes


def _wave_count(zone, slice_duration: float) -> int:
    duration = max(0.0, zone.predicted_end_time - zone.predicted_start_time)
    return max(1, int(math.ceil(duration / slice_duration)))


def _wave_deadline(zone, w: int, slice_duration: float) -> float:
    return zone.predicted_start_time + w * slice_duration


def _slice_length(zone, w: int, slice_duration: float) -> float:
    deadline = _wave_deadline(zone, w, slice_duration)
    remaining = max(0.0, zone.predicted_end_time - deadline)
    return min(slice_duration, remaining)


def _vehicle_available_state(veh, system_time: float) -> Tuple[float, int]:
    """Return when and where `veh` can start an anticipatory deadhead leg."""
    if veh.status == VehicleStatus.IDLE:
        return float(system_time), int(veh.current_node)

    if veh.status == VehicleStatus.REBALANCING:
        # A benchmark-rebalancing vehicle is available at the end of its
        # current arc, not at the end of the rebalancing trip.
        available_time = float(getattr(veh, 'veh_time', system_time))
        available_node = int(veh.current_node)
        route = list(getattr(veh, 'route', []) or [])
        if route:
            next_node = int(route[0])
            arc_time = get_timeCost(available_node, next_node)
            if not np.isfinite(arc_time) or arc_time < 0:
                return math.inf, available_node
            remaining = max(
                0.0,
                1.0 - float(getattr(veh, 'arc_completion_percentage', 0.0) or 0.0)
            )
            available_time += arc_time * remaining
            available_node = next_node
        return max(float(system_time), available_time), available_node

    return _schedule_end_state(veh, system_time)


def _schedule_end_state(veh, system_time: float) -> Tuple[float, int]:
    """When and where `veh` finishes its current route and schedule."""
    current_time = float(getattr(veh, 'veh_time', system_time))
    current_node = int(veh.current_node)

    service_time = float(getattr(veh, 'service_time', 0.0) or 0.0)
    if service_time > 0:
        current_time += service_time

    route = list(getattr(veh, 'route', []) or [])
    if route:
        first_node = int(route[0])
        arc_time = get_timeCost(current_node, first_node)
        if not np.isfinite(arc_time) or arc_time < 0:
            return math.inf, current_node
        remaining = max(
            0.0,
            1.0 - float(getattr(veh, 'arc_completion_percentage', 0.0) or 0.0)
        )
        current_time += arc_time * remaining
        current_node = first_node

        for node_id in route[1:]:
            node_id = int(node_id)
            leg_time = get_timeCost(current_node, node_id)
            if not np.isfinite(leg_time) or leg_time < 0:
                return math.inf, current_node
            current_time += leg_time
            current_node = node_id

    for node in list(getattr(veh, 'schedule', []) or []):
        target_node = int(node.get_node_id_in_use())
        if current_node != target_node:
            leg_time = get_timeCost(current_node, target_node)
            if not np.isfinite(leg_time) or leg_time < 0:
                return math.inf, current_node
            current_time += leg_time
            current_node = target_node

        if node.type == 1:
            current_time = max(current_time, float(node.req_emerging_time))
            current_time += SERVICE_TIME
        elif node.type == -1:
            current_time += SERVICE_TIME
        elif (node.type == 0
              and getattr(node, 'new_tag', None) == 'ANTICIPATORY_REBALANCE'):
            current_time = max(current_time, float(node.latest_time))

    return max(float(system_time), current_time), current_node


def benchmark_arrivals(vehs, system_time) -> Dict[int, Tuple[float, int]]:
    """veh_id -> (arrival time, destination node) of every vehicle on a
    benchmark relocation (status REBALANCING with a 'REBALANCE' schedule)."""
    out = {}
    for veh in vehs:
        if getattr(veh, 'status', None) != VehicleStatus.REBALANCING:
            continue
        sched = list(getattr(veh, 'schedule', []) or [])
        if not sched or getattr(sched[0], 'new_tag', None) != 'REBALANCE':
            continue
        t, node = _schedule_end_state(veh, system_time)
        out[veh.id] = (float(t), int(node))
    return out


def terminal_states(vehs, system_time) -> Dict[int, Tuple[float, int]]:
    """veh_id -> (available_time, available_node) for every vehicle."""
    return {veh.id: _vehicle_available_state(veh, system_time) for veh in vehs}


def committed_vehicle_ids(in_flight) -> Set[int]:
    committed = set()
    for veh_ids in in_flight.values():
        committed.update(veh_ids)
    return committed


def scaled_requirement(n_exp: int) -> int:
    """ceil(theta * n_exp) with theta = REQUIREMENT_SCALE (1 -> n_exp)."""
    if REQUIREMENT_SCALE == 1:
        return int(n_exp)
    return int(math.ceil(float(REQUIREMENT_SCALE) * n_exp - 1e-9))


def requirement_count(demand: float, kappa: float) -> int:
    """n = ceil(demand / kappa); 0 for no demand (tolerant to float noise)."""
    if demand <= 0:
        return 0
    return int(math.ceil(demand / kappa - 1e-9))


# ---------------------------------------------------------------------------
# Demand
# ---------------------------------------------------------------------------

def _pax_in_window(observed_requests, coverage, t0, t1) -> float:
    return float(sum(
        r.Num_people for r in observed_requests
        if t0 <= r.Req_time <= t1 and r.Ori_id in coverage
    ))


def _baseline_rate(zone, observed_requests, system_time, coverage=None):
    """Pre-onset in-zone rate; (rate, window_s) or (None, window_s)."""
    t0 = max(0.0, float(system_time) - float(DISRUPTION_HISTORY_WINDOW))
    t1 = min(float(system_time), float(zone.predicted_start_time))
    window = t1 - t0
    if window < float(MIN_BASELINE_WINDOW):
        return None, window
    coverage = zone.predicted_coverage if coverage is None else coverage
    return _pax_in_window(observed_requests, coverage, t0, t1) / window, window


def overlap_exclusion(zone, wave_start, wave_end, visible_zones):
    """Nodes of `zone` whose demand belongs to a lower-ID forecast zone.

    A node also inside a lower-ID visible forecast zone whose predicted
    active interval overlaps [wave_start, wave_end) is attributed to the
    lower-ID zone only (the order used for crediting local supply and for
    the label). Returns (excluded nodes, key of the lower zones used).
    """
    if not visible_zones:
        return frozenset(), ()
    cov = zone.predicted_coverage
    nodes, key = set(), []
    for z in sorted(visible_zones, key=lambda x: int(x.Disruption_ID)):
        if int(z.Disruption_ID) >= int(zone.Disruption_ID):
            break
        if z.predicted_start_time < wave_end and z.predicted_end_time > wave_start:
            shared = cov & z.predicted_coverage
            if shared:
                nodes |= shared
                key.append(int(z.Disruption_ID))
    return frozenset(nodes), tuple(key)


def estimate_zone_rate(zone, observed_requests, system_time, phi, mode=None,
                       freeze=False, exclude=frozenset(), exclude_key=()):
    """Arrival rate (pax/s) a policy plans with for `zone` at `system_time`.

    Returns a dict with rate, baseline, phi_hat, mode, source. Only the
    policy's own decision epochs (freeze=True, from build_wave_balance) store
    the pre-onset baseline on the forecast object; diagnostics read it but
    never write it, so they cannot change what a policy later uses.
    """
    mode = str(mode or DEMAND_FORECAST_MODE).upper()
    if mode not in DEMAND_FORECAST_MODES:
        raise ValueError(f"Unknown DEMAND_FORECAST_MODE {mode!r}")
    phi = 1.0 if phi is None else float(phi)

    coverage = zone.predicted_coverage if not exclude else (zone.predicted_coverage - exclude)
    baseline, window = _baseline_rate(zone, observed_requests, system_time, coverage)
    source = "window"
    frozen_store = getattr(zone, '_frozen_baseline_rates', None)
    if frozen_store is None:
        frozen_store = {}
        try:
            zone._frozen_baseline_rates = frozen_store
        except AttributeError:
            pass
    if baseline is None:
        frozen = (getattr(zone, '_frozen_baseline_rate', None) if not exclude_key
                  else frozen_store.get(exclude_key))
        if frozen is not None:
            baseline, source = frozen, "frozen"
        elif window > 0:
            # First seen with less than MIN_BASELINE_WINDOW of pre-onset
            # observations and nothing frozen: use what there is.
            t0 = max(0.0, float(system_time) - float(DISRUPTION_HISTORY_WINDOW))
            baseline = _pax_in_window(
                observed_requests, coverage, t0, t0 + window) / window
            source = "short_window"
        else:
            baseline, source = 0.0, "none"
    if freeze and source == "window" and system_time < zone.predicted_start_time:
        if not exclude_key:
            zone._frozen_baseline_rate = baseline
        else:
            frozen_store[exclude_key] = baseline

    # A Forecast carries phi_hat (mode already applied, so `phi` from
    # zone_phi is phi_hat); a realized Disruption (diagnostics only) keeps
    # the mode rule here.
    from_forecast = getattr(zone, 'phi_hat', None) is not None
    if mode == "KNOWN_PHI":
        phi_hat = phi
        rate = phi_hat * baseline
    elif mode == "MISSPECIFIED":
        phi_hat = phi if from_forecast else float(PHI_FACTOR) * phi
        rate = phi_hat * baseline
    else:  # ONLINE
        if system_time <= zone.predicted_start_time:
            phi_hat = phi if from_forecast else float(PHI_PRIOR)
            rate = phi_hat * baseline
        else:
            phi_hat = None
            t0 = max(float(zone.predicted_start_time),
                     float(system_time) - float(ONLINE_WINDOW))
            span = float(system_time) - t0
            rate = (_pax_in_window(observed_requests, coverage,
                                   t0, system_time) / span) if span > 0 else 0.0
            source = "online"
    return {"rate": rate, "baseline": baseline, "phi_hat": phi_hat,
            "mode": mode, "source": source}


# ---------------------------------------------------------------------------
# Wave balance
# ---------------------------------------------------------------------------

def zone_wave_requirements(zone, observed_requests, system_time,
                           lookahead_window, phi, kappa_dis,
                           floor_tau=MAX_PICKUP_WAIT_TIME, kappa_normal=None,
                           visible_zones=None):
    """n_req of each visible wave of `zone` (no local supply, no freezing)."""
    rate = estimate_zone_rate(zone, observed_requests, system_time, zone_phi(zone, phi))
    kappa_dis = zone_kappa(zone, kappa_dis, kappa_normal)
    n_floor = _zone_floor(zone, floor_tau)
    out = []
    for w in range(_wave_count(zone, SLICE_DURATION)):
        deadline = _wave_deadline(zone, w, SLICE_DURATION)
        if deadline < system_time or deadline > system_time + lookahead_window:
            continue
        slice_len = _slice_length(zone, w, SLICE_DURATION)
        if slice_len <= 0:
            continue
        excl, key = overlap_exclusion(zone, deadline, deadline + slice_len, visible_zones)
        r_w = rate if not excl else estimate_zone_rate(
            zone, observed_requests, system_time, zone_phi(zone, phi),
            exclude=excl, exclude_key=key)
        n_exp = requirement_count(r_w['rate'] * slice_len, kappa_dis)
        out.append({'w': w, 'deadline': deadline,
                    'n_req': max(scaled_requirement(n_exp),
                                 n_floor if COVERAGE_FLOOR else 0)})
    return out


def zone_phi(zone, phi):
    """phi a policy plans with for a zone: the event's own, else the run's."""
    own = getattr(zone, 'phi', None)
    return float(phi if own is None else own)


def zone_kappa(zone, kappa_dis, kappa_normal=None):
    """kappa for a zone: kappa_dis for a walking-restricted event; kappa_normal
    for an event without the walking restriction (KAPPA_FOR_UNRESTRICTED_EVENTS
    == "normal", the default; "dis" keeps kappa_dis for every event)."""
    restricted = WALK_RESTRICTION and getattr(zone, 'walk_restricted', True)
    if (not restricted and KAPPA_FOR_UNRESTRICTED_EVENTS == "normal"
            and kappa_normal is not None):
        return float(kappa_normal)
    return float(kappa_dis)


def build_wave_balance(visible_zones, terminal, in_flight, observed_requests,
                       system_time, lookahead_window, phi, kappa_dis,
                       floor_tau=MAX_PICKUP_WAIT_TIME, kappa_normal=None,
                       benchmark=None):
    """Requirement, local supply and residual need for every visible wave.

    Returns (waves, credited) where waves is a list of dicts in zone-ID then
    wave order and credited maps veh_id -> (zone_id, wave) for local vehicles
    credited to a wave.
    """
    committed = committed_vehicle_ids(in_flight)
    credited: Dict[int, Tuple[int, int]] = {}
    waves = []
    # Benchmark relocations (veh_id -> (arrival, destination)) toward a
    # node inside a forecast zone count as supply on its way to that zone;
    # such vehicles are handled only by this rule (not as local supply).
    benchmark = {vid: v for vid, v in (benchmark or {}).items() if vid not in committed}
    into_zone = {vid for vid, (_, dest) in benchmark.items()
                 if any(int(dest) in z.predicted_coverage for z in visible_zones)}
    for zone in sorted(visible_zones, key=lambda z: int(z.Disruption_ID)):
        zid = zone.Disruption_ID
        rate = estimate_zone_rate(zone, observed_requests, system_time,
                                  zone_phi(zone, phi), freeze=True)
        kappa_z = zone_kappa(zone, kappa_dis, kappa_normal)
        n_floor = _zone_floor(zone, floor_tau)
        coverage = zone.predicted_coverage
        local = sorted(
            [(float(t), vid, 'local') for vid, (t, node) in terminal.items()
             if vid not in committed and vid not in into_zone
             and np.isfinite(t) and int(node) in coverage]
            + [(float(t), vid, 'benchmark') for vid, (t, dest) in benchmark.items()
               if np.isfinite(t) and int(dest) in coverage]
        )
        for w in range(_wave_count(zone, SLICE_DURATION)):
            deadline = _wave_deadline(zone, w, SLICE_DURATION)
            if deadline < system_time or deadline > system_time + lookahead_window:
                continue
            slice_len = _slice_length(zone, w, SLICE_DURATION)
            if slice_len <= 0:
                continue
            excl, key = overlap_exclusion(zone, deadline, deadline + slice_len, visible_zones)
            r_w = rate if not excl else estimate_zone_rate(
                zone, observed_requests, system_time, zone_phi(zone, phi),
                freeze=True, exclude=excl, exclude_key=key)
            d_exp = r_w["rate"] * slice_len
            n_exp = requirement_count(d_exp, kappa_z)
            n_req = max(scaled_requirement(n_exp), n_floor if COVERAGE_FLOOR else 0)
            a_kw = len(in_flight.get((zid, w), set()))
            need = max(0, n_req - a_kw)
            used, used_bm = [], []
            for t_avail, vid, kind in local:
                if len(used) + len(used_bm) >= need:
                    break
                if vid in credited or t_avail > deadline:
                    continue
                credited[vid] = (zid, w)
                (used if kind == 'local' else used_bm).append(vid)
            waves.append({
                'zone': zone, 'w': w, 'deadline': deadline,
                'slice_len': slice_len, 'lambda': r_w['rate'],
                'baseline': r_w['baseline'], 'rate_source': r_w['source'],
                'overlap_excluded_nodes': len(excl),
                'D_exp': d_exp, 'n_exp': n_exp, 'n_floor': n_floor,
                'n_target': n_req, 'a_kw': a_kw,
                'local_supply': len(used), 'local_ids': used,
                'benchmark_supply': len(used_bm), 'benchmark_ids': used_bm,
                'n_kw': need - len(used) - len(used_bm),
            })
    # Each local or benchmark vehicle is credited to exactly one wave of one zone.
    assert len(credited) == sum(len(w['local_ids']) + len(w['benchmark_ids']) for w in waves)
    return waves, credited


def record_waves(statistic, system_time, policy, waves):
    """Append the per-wave diagnostic rows (rebalance_epochs.csv.gz)."""
    records = getattr(statistic, 'rebalance_wave_records', None)
    if records is None:
        return
    for info in waves:
        records.append((
            system_time, policy, info['zone'].Disruption_ID, info['w'],
            info['deadline'], info['slice_len'], info['D_exp'], info['n_exp'],
            info['n_floor'], info['n_target'], info['local_supply'],
            info['a_kw'], info['n_kw'], info.get('benchmark_supply', 0),
        ))
    credits = getattr(statistic, 'benchmark_credit_log', None)
    if credits is not None:
        for info in waves:
            for vid in info.get('benchmark_ids', []):
                credits.append((system_time, policy, vid, info['zone'].Disruption_ID, info['w']))


def place_targets(waves, vehicle_state, candidate_mask, rng, extra_infeasible=None):
    """k-means targets per zone; returns (zone_candidates, reachable_counts).

    The number of targets of a zone is the largest n_req of its visible waves.
    With COVERAGE_FLOOR the first n_floor targets are the
    greedy covering nodes and only the rest are k-means centres. It is further capped by the
    number of candidate vehicles that can reach some node of the zone by its
    latest visible deadline, since further targets could never be filled.
    """
    zone_max_target = {}
    zone_last_deadline = {}
    zones = {}
    for info in waves:
        zid = info['zone'].Disruption_ID
        zones[zid] = info['zone']
        zone_max_target[zid] = max(zone_max_target.get(zid, 0), info['n_target'])
        zone_last_deadline[zid] = max(zone_last_deadline.get(zid, -math.inf),
                                      info['deadline'])
    times = np.array([t for t, _ in vehicle_state], dtype=float)
    nodes = np.array([n for _, n in vehicle_state], dtype=np.int64)
    zone_candidates, reachable_counts = {}, {}
    for zid in sorted(zones):
        zone = zones[zid]
        n_cand = zone_max_target.get(zid, 0)
        zone_nodes = list(zone.predicted_coverage)
        if n_cand <= 0 or not zone_nodes:
            zone_candidates[zid] = []
            continue
        cov = np.array(sorted(int(n) for n in zone_nodes), dtype=np.int64)
        ok = candidate_mask & np.isfinite(times) & ~np.isin(nodes, cov)
        if extra_infeasible is not None:
            ok &= ~extra_infeasible
        idx = np.nonzero(ok)[0]
        if len(idx):
            Tm = np.asarray(ALL_PATH_TIME_MATRIX[np.ix_(nodes[idx], cov)], dtype=float)
            Tm = np.where(Tm < 0, np.inf, Tm)   # -1 marks a missing connection
            tmin = Tm.min(axis=1)
            reach = int(np.sum(np.isfinite(tmin)
                               & (times[idx] + tmin <= zone_last_deadline[zid])))
        else:
            reach = 0
        reachable_counts[zid] = reach
        n_cand = min(n_cand, reach)
        if n_cand <= 0:
            zone_candidates[zid] = []
            continue
        if COVERAGE_FLOOR:
            # The floor targets are the greedy covering nodes; only the
            # targets beyond the floor are placed by k-means (on node
            # coordinates) over the remaining zone nodes.
            floor_nodes = _zone_covering_set(zone, MAX_PICKUP_WAIT_TIME)
            targets = list(floor_nodes[:n_cand])
            extra = n_cand - len(targets)
            if extra > 0:
                rest = [n for n in zone_nodes if int(n) not in set(floor_nodes)]
                targets += _kmeans_candidate_points(rest, extra, rng)
            zone_candidates[zid] = targets
        else:
            zone_candidates[zid] = _kmeans_candidate_points(zone_nodes, n_cand, rng)
    return zone_candidates, reachable_counts


# ---------------------------------------------------------------------------
# Assignment model
# ---------------------------------------------------------------------------

def build_slots(waves, zone_candidates):
    """Slots (zone_id, wave, node) for waves with residual need, in wave order."""
    slots, slot_wave = [], []
    for wi, info in enumerate(waves):
        if info['n_kw'] <= 0:
            continue
        for m_id in zone_candidates.get(info['zone'].Disruption_ID, []):
            slots.append((info['zone'].Disruption_ID, info['w'], int(m_id)))
            slot_wave.append(wi)
    return slots, np.array(slot_wave, dtype=np.int64)


def feasible_pairs(vehicle_state, candidate_mask, slots, slot_wave, waves,
                   extra_infeasible=None):
    """(vi, si, t_vm) arrays of deadline-feasible vehicle-slot pairs.

    Vehicle-major order, with the
    rule that a vehicle available inside zone k is infeasible for zone k.
    """
    times = np.array([t for t, _ in vehicle_state], dtype=float)
    nodes = np.array([n for _, n in vehicle_state], dtype=np.int64)
    ok_v = candidate_mask & np.isfinite(times)
    if extra_infeasible is not None:
        ok_v &= ~extra_infeasible
    vidx = np.nonzero(ok_v)[0]
    if len(vidx) == 0 or not slots:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0)
    slot_nodes = np.array([m for _, _, m in slots], dtype=np.int64)
    deadline = np.array([waves[wi]['deadline'] for wi in slot_wave], dtype=float)
    T = np.asarray(ALL_PATH_TIME_MATRIX[np.ix_(nodes[vidx], slot_nodes)], dtype=float)
    mask = np.isfinite(T) & (T >= 0) & (times[vidx, None] + T <= deadline[None, :])
    # Candidate exclusion: available node inside the slot's zone coverage.
    zone_ids = sorted({zid for zid, _, _ in slots})
    zone_of_slot = np.array([zid for zid, _, _ in slots])
    for zid in zone_ids:
        cov = np.array(sorted(int(n) for n in
                              next(w['zone'] for w in waves
                                   if w['zone'].Disruption_ID == zid).predicted_coverage))
        inside = np.isin(nodes[vidx], cov)
        if inside.any():
            mask[np.ix_(inside, zone_of_slot == zid)] = False
    rows, cols = np.nonzero(mask)
    return vidx[rows], cols, T[rows, cols]


# How every DP/OB assignment is solved (recorded in manifest.json).
FACE_TOL = 1e-6            # reduced costs / duals above this define the optimal face
STEP_ABS_TOL = 1e-6        # slack on "keep this step's optimum" after a binary re-solve
INTEGRALITY_TOL = 1e-5     # a step's solution counts as whole-number within this
MODEL_PARAMS = {"LogToConsole": 0,
                "solve": "three linear programmes in priority order, x continuous in [0, 1]; "
                         "each later step is restricted to the optimal face of the step "
                         "before it (variables with a non-zero reduced cost stay at their "
                         "bound, rows with a non-zero dual become equalities)",
                "face tolerance": FACE_TOL,
                "integrality tolerance": INTEGRALITY_TOL,
                "binary re-solve": "only for a step whose linear-programme solution is not "
                                   "whole-number; its optimum is then kept by a row with "
                                   "absolute slack %g; TimeLimit none" % STEP_ABS_TOL,
                "Method": "Gurobi default (a basic solution is returned)"}


def _restrict_to_optimal_face(model):
    """Leave only the optimal solutions of the linear programme just solved.

    By complementary slackness these are the feasible points in which every
    variable with a non-zero reduced cost sits at its bound and every row with
    a non-zero dual is tight. Only bounds and row senses change, so a
    network-flow problem stays one and no tolerance row is added.
    """
    variables = model.getVars()
    rc = np.array(model.getAttr("RC", variables))
    lb = np.array(model.getAttr("LB", variables))
    ub = np.array(model.getAttr("UB", variables))
    at_lower, at_upper = rc > FACE_TOL, rc < -FACE_TOL       # minimisation
    ub[at_lower] = lb[at_lower]
    lb[at_upper] = ub[at_upper]
    model.setAttr("LB", variables, lb.tolist())
    model.setAttr("UB", variables, ub.tolist())
    rows = model.getConstrs()
    pi = np.array(model.getAttr("Pi", rows))
    sense = model.getAttr("Sense", rows)
    model.setAttr("Sense", rows, ["=" if abs(d) > FACE_TOL else c for d, c in zip(pi, sense)])
    model.update()


def _solve_step(model, x, objective, evaluate, step, stats):
    """Minimise ``objective`` over the current model, then keep only its optima.

    ``evaluate`` gives the objective's value for a 0/1 assignment.

    Returns the 0/1 solution, or None if the step produced none. The step is a
    linear programme. DP's three steps are network-flow problems, whose basic
    solutions are whole-number. OB's are too when n_j - S_j is whole-number
    (it is: both are counts) and a vehicle's outflow from its source zone does
    not depend on the target. If a solution is nevertheless fractional, the
    step is solved again with binary variables.
    """
    t0 = time.perf_counter()
    model.setObjective(objective, GRB.MINIMIZE)
    model.optimize()
    info = {"step": step, "integer_resolve": False}
    xv = x.X if model.SolCount else None
    if xv is not None and np.any((xv > INTEGRALITY_TOL) & (xv < 1.0 - INTEGRALITY_TOL)):
        info["integer_resolve"] = True
        info["fractional_values"] = int(np.sum((xv > INTEGRALITY_TOL) & (xv < 1.0 - INTEGRALITY_TOL)))
        x.setAttr("VType", GRB.BINARY)
        model.optimize()
        xv = x.X if model.SolCount else None
        # The value of the rounded assignment, not ObjVal: the solver's value
        # can sit below it by the integrality tolerance and would then exclude
        # the assignment itself from the later steps.
        value = float(evaluate(xv > 0.5)) if model.SolCount else None
        x.setAttr("VType", GRB.CONTINUOUS)
        if value is not None:
            model.addConstr(objective <= value + STEP_ABS_TOL, name=f"keep_step{step}")
        model.update()
    elif xv is not None:
        _restrict_to_optimal_face(model)
    info["time_s"] = time.perf_counter() - t0
    stats['steps'].append(info)
    return None if xv is None else xv > 0.5


def solve_assignment(name, n_vehicles, slots, slot_wave, waves, vi, si, t_vm,
                     opp_v, alpha, source=None, w_dis=1.0):
    """Lexicographic assignment, solved one objective at a time.

    Variables x_k for the given feasible pairs only. Constraints: each vehicle
    <= 1; each slot <= 1; each wave <= n_kw. Objectives (priority order):
      DP (source=None): 1) max sum x   2) min sum alpha*o_v*x   3) min sum t*x
      OB (source given): 1) min w_dis*sum_w u_dis + sum_j u_non
                         with u_dis_w = n_kw - sum_{k in w} x_k (substituted),
                              u_non_j >= n_j - S_j + sum_{k outbound of j} x_k
                         2) and 3) as DP.
    Because each wave's sum is capped at n_kw, u_dis_w = n_kw - sum x at the
    optimum, so DP's first objective is OB's without the source term.

    Step 1 optimises the first objective. Step 2 minimises the opportunity
    cost among the step-1 optima; the opportunity cost belongs to the vehicle,
    so this step decides which vehicles move. Step 3 minimises the total
    travel time among the step-2 optima, which decides the target of each
    vehicle (and, between vehicle sets that tie in steps 1 and 2, the set).
    Returns (selected pair indices, stats).
    """
    stats = {'vars': 0, 'constrs': 0, 'build_s': 0.0, 'solve_s': 0.0,
             'feasible_pairs': int(len(vi)),
             'feasible_vehicles': int(len(np.unique(vi))) if len(vi) else 0,
             'steps': [], 'integer_resolves': 0}
    if len(vi) == 0:
        return np.zeros(0, dtype=np.int64), stats
    t0 = time.perf_counter()
    F = len(vi)
    wave_of_pair = slot_wave[si]
    wave_rows = np.unique(wave_of_pair)
    n_kw = np.array([waves[w]['n_kw'] for w in wave_rows], dtype=float)
    wave_row_of_pair = np.searchsorted(wave_rows, wave_of_pair)
    ones = np.ones(F)

    model = gp.Model(name)
    model.setParam("LogToConsole", 0)
    x = model.addMVar(F, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="x")
    veh_ids, veh_row = np.unique(vi, return_inverse=True)
    slot_ids, slot_row = np.unique(si, return_inverse=True)
    A_veh = sp.csr_matrix((ones, (veh_row, np.arange(F))), shape=(len(veh_ids), F))
    A_slot = sp.csr_matrix((ones, (slot_row, np.arange(F))), shape=(len(slot_ids), F))
    A_wave = sp.csr_matrix((ones, (wave_row_of_pair, np.arange(F))), shape=(len(wave_rows), F))
    model.addConstr(A_veh @ x <= np.ones(len(veh_ids)), name="veh")
    model.addConstr(A_slot @ x <= np.ones(len(slot_ids)), name="slot")
    model.addConstr(A_wave @ x <= n_kw, name="zw")

    opp = alpha * np.asarray(opp_v, dtype=float)[vi]
    travel = np.asarray(t_vm, dtype=float)
    if source is None:
        first = -(ones @ x)                      # max sum x
        first_value = lambda b: -float(np.count_nonzero(b))
    else:
        # u_dis_w >= n_kw - sum_{k in w} x_k with sum_{k in w} x_k <= n_kw
        # means u_dis_w = n_kw - sum x at the optimum, so u_dis is substituted
        # out: w_dis * sum_w u_dis_w = w_dis * (sum n_kw - sum_k x_k). The
        # constant w_dis * sum n_kw is left out of the objective.
        src_of_pair = source['vehicle_source_zone'][vi]
        outbound = source['outbound_mask'](src_of_pair, si)
        J = len(source['n_req'])
        u_non = model.addMVar(J, lb=0.0, name="u_non")
        k = np.nonzero(outbound)[0]
        A_src = sp.csr_matrix((np.ones(len(k)), (src_of_pair[k], k)), shape=(J, F))
        rhs = np.asarray(source['n_req'], dtype=float) - np.asarray(source['supply'], dtype=float)
        model.addConstr(u_non - A_src @ x >= rhs, name="short_non")
        first = u_non.sum() - float(w_dis) * (ones @ x)
        first_value = lambda b: (float(np.maximum(0.0, rhs + A_src @ b.astype(float)).sum())
                                 - float(w_dis) * float(np.count_nonzero(b)))
    model.update()
    stats['vars'] = model.NumVars
    stats['constrs'] = model.NumConstrs
    stats['build_s'] = time.perf_counter() - t0

    t1 = time.perf_counter()
    steps = [(1, first, first_value),
             (2, opp @ x, lambda b: float(opp[b].sum())),
             (3, travel @ x, lambda b: float(travel[b].sum()))]
    best = None
    for step, objective, evaluate in steps:
        sol = _solve_step(model, x, objective, evaluate, step, stats)
        if step == 1:
            stats['status'] = model.Status
        if sol is None:
            break
        best = sol
    stats['solve_s'] = time.perf_counter() - t1
    stats['integer_resolves'] = int(sum(1 for s in stats['steps'] if s['integer_resolve']))
    model.dispose()
    if best is None:
        return np.zeros(0, dtype=np.int64), stats
    return np.nonzero(best)[0], stats


def record_epoch_solve(statistic, system_time, policy, waves, n_candidates,
                       stats, n_slots):
    """Per-epoch model size and balance totals (rebalance_epoch_solves)."""
    records = getattr(statistic, 'rebalance_epoch_solves', None)
    if records is None:
        return
    residual = sum(int(w['n_kw']) for w in waves)
    records.append((
        system_time, policy, len(waves), sum(int(w['n_target']) for w in waves),
        sum(int(w['local_supply']) for w in waves), residual, n_candidates,
        stats.get('feasible_vehicles', 0), int(residual > stats.get('feasible_vehicles', 0)),
        n_slots, stats.get('feasible_pairs', 0), stats.get('vars', 0),
        stats.get('constrs', 0), round(stats.get('build_s', 0.0), 4),
        round(stats.get('solve_s', 0.0), 4),
        0, "",        # tiebreak_limit_hits, tiebreak_limit_detail: no time limit is set
        int(stats.get('integer_resolves', 0)),
    ))
