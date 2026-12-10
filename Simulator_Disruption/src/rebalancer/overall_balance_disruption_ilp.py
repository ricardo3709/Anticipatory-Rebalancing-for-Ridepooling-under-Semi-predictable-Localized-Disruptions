"""
System-aware anticipatory disruption repositioning ILP.

This keeps the wave-sliced disrupted-zone target structure from
anticipatory_disruption_ilp, but minimizes aggregate system shortage across
disrupted waves and source balance zones, including visible disruption zones
that can act as donors when they have surplus local supply.
"""

import math

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from src.rebalancer.wave_balance import (
    _kmeans_candidate_points,
    _node_coords,
    _reachable_nodes,
    _slice_length,
    _vehicle_available_state,
    _wave_count,
    _wave_deadline,
    _zone_floor,
    build_slots,
    benchmark_arrivals,
    build_wave_balance,
    estimate_zone_rate,
    feasible_pairs,
    place_targets,
    record_epoch_solve,
    record_waves,
    requirement_count,
    solve_assignment,
    zone_wave_requirements,
    zone_phi,
)
from src.rebalancer.opportunity_cost import observed_pax_by_node
from src.simulator.config import (
    DISRUPTION_ALPHA,
    DISRUPTION_HISTORY_WINDOW,
    DISRUPTION_SURGE_EPSILON,
    MAX_PICKUP_WAIT_TIME,
    OVERALL_BALANCE_KAPPA_DIS,
    OVERALL_BALANCE_KAPPA_NON,
    OVERALL_BALANCE_W_DIS,
    SEED,
    SLICE_DURATION,
    VEH_CAPACITY,
)

from src.simulator.route_functions import NODES, get_timeCost
from src.simulator.types import VehicleStatus
from src.rebalancer.opportunity_cost import vehicle_opportunity_costs


def _kmeans_partitions(node_ids, n_clusters, rng=None):
    node_ids = [int(n) for n in node_ids]
    if not node_ids:
        return []

    n_clusters = min(max(1, int(n_clusters)), len(node_ids))
    rng = rng if rng is not None else np.random.default_rng(SEED)
    if n_clusters == 1:
        return [node_ids]

    coords = _node_coords(node_ids)
    init_idx = rng.choice(len(node_ids), size=n_clusters, replace=False)
    centroids = coords[init_idx].copy()

    labels = np.zeros(len(node_ids), dtype=np.int64)
    for _ in range(25):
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

    d2 = ((coords[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    labels = np.argmin(d2, axis=1)

    partitions = []
    for k in range(n_clusters):
        cluster_nodes = [int(node_ids[i]) for i in np.where(labels == k)[0]]
        if cluster_nodes:
            partitions.append(cluster_nodes)
    return partitions


def build_non_disruption_partitions(excluded_node_ids, n_clusters, rng=None):
    """Partition current non-disrupted nodes into k-means balance zones.

    Parameters
    ----------
    excluded_node_ids : iterable[int]
        Nodes covered by currently relevant predicted disruptions.
    n_clusters : int
        The q parameter from the formulation.

    Returns
    -------
    tuple[list[list[int]], dict[int, int]]
        Non-empty balance zones and node_id -> balance zone index.
    """
    excluded = set(int(n) for n in excluded_node_ids)
    node_ids = [
        int(n)
        for n in NODES['node_id'].tolist()
        if int(n) not in excluded
    ]
    if not node_ids:
        return [], {}

    zones = []
    node_to_zone = {}
    for cluster_nodes in _kmeans_partitions(node_ids, n_clusters, rng):
        zone_idx = len(zones)
        zones.append(cluster_nodes)
        for node_id in cluster_nodes:
            node_to_zone[node_id] = zone_idx

    return zones, node_to_zone


def _build_augmented_balance_zones(non_disruption_zones, node_to_balance_zone,
                                   visible_zones):
    """Add visible disruption coverages as source-balance zones.

    The caller's non-disruption map excludes all relevant disruption coverage.
    This helper restores a unique source-zone ownership for disruption nodes so
    vehicles inside those coverages are no longer treated as source_zone=None.
    """
    balance_zones = [[int(n) for n in nodes]
                     for nodes in (non_disruption_zones or [])]
    node_to_zone = {
        int(node_id): int(zone_idx)
        for node_id, zone_idx in (node_to_balance_zone or {}).items()
    }
    zone_meta = []
    for nodes in balance_zones:
        zone_meta.append({
            'kind': 'non_disruption',
            'disruption_id': None,
            'nodes': set(nodes),
        })

    assigned_nodes = set(node_to_zone)
    ordered_disruptions = sorted(
        visible_zones, key=lambda z: int(z.Disruption_ID))
    for disruption in ordered_disruptions:
        coverage_nodes = []
        for node_id in disruption.predicted_coverage:
            node_id = int(node_id)
            if node_id in assigned_nodes:
                continue
            coverage_nodes.append(node_id)

        if not coverage_nodes:
            continue

        zone_idx = len(balance_zones)
        balance_zones.append(coverage_nodes)
        zone_meta.append({
            'kind': 'disruption',
            'disruption_id': disruption.Disruption_ID,
            'nodes': set(coverage_nodes),
        })
        for node_id in coverage_nodes:
            node_to_zone[node_id] = zone_idx
            assigned_nodes.add(node_id)

    return balance_zones, node_to_zone, zone_meta


def _expected_supply_by_target(all_vehs, node_to_zone, visible_zones, system_time):
    num_source_zones = len(set(node_to_zone.values()))
    supply = {
        zone.Disruption_ID: [0] * num_source_zones
        for zone in visible_zones
    }

    terminal_cache = {}
    for veh in all_vehs:
        available_time, available_node = _vehicle_available_state(
            veh, system_time)
        terminal_cache[veh.id] = (available_time, available_node)

        source_zone = node_to_zone.get(int(available_node))
        if source_zone is None:
            continue

        for zone in visible_zones:
            if available_time <= zone.predicted_end_time:
                supply[zone.Disruption_ID][source_zone] += 1

    return supply, terminal_cache


def _current_idle_supply_by_source(all_vehs, node_to_zone, num_source_zones):
    """Count vehicles idle now in each balance zone."""
    supply = [0] * num_source_zones
    for veh in all_vehs:
        if veh.status != VehicleStatus.IDLE:
            continue
        source_zone = node_to_zone.get(int(veh.current_node))
        if source_zone is not None:
            supply[source_zone] += 1
    return supply


def _marginal_shortage_cost(opp_base, supply):
    """Shortage after removing one vehicle from a source with `supply` cars."""
    return max(0.0, float(opp_base) - max(0.0, float(supply) - 1.0))


def _source_planning_horizon(visible_zones, system_time, lookahead_window):
    """One wave: every unit of source shortage is "one vehicle missing
    for one wave", the same unit as a unit of disrupted-zone shortage."""
    if not visible_zones:
        return 0.0
    return float(SLICE_DURATION)


def _source_balance_info(visible_zones, balance_zones, node_to_zone,
                         all_vehs, observed_requests, system_time,
                         kappa_non, lookahead_window=None, zone_meta=None,
                         kappa_dis=None, zone_floor=None,
                         surge_epsilon=None, in_flight=None):
    """Source requirement n_j and supply S_j per balance zone.

    Same observation log, horizon (one wave, SLICE_DURATION) and definition
    of kappa as the disrupted side (wave_balance.py):
      non-disruption zone j: lambda_j = baseline observed rate (no phi),
                             n_j = ceil(lambda_j * Delta_w / kappa_normal);
      visible disruption zone acting as a source: n_j = the requirement
                             n_req of its earliest visible wave;
      S_j = vehicles whose available node is in zone j, available by
            t + Delta_w, and not committed to any wave.
    """
    zone_meta = zone_meta or [
        {'kind': 'non_disruption', 'disruption_id': None, 'nodes': set(nodes)}
        for nodes in balance_zones
    ]
    kappa_dis = kappa_non if kappa_dis is None else kappa_dis
    phi = float(DISRUPTION_SURGE_EPSILON if surge_epsilon is None else surge_epsilon)
    committed = set()
    for veh_ids in (in_flight or {}).values():
        committed.update(veh_ids)
    J = len(balance_zones)

    # Baseline observed rate per balance zone from the per-node pax vector.
    cutoff = system_time - DISRUPTION_HISTORY_WINDOW
    pax = observed_pax_by_node(observed_requests, cutoff)
    zone_of_node = np.full(pax.shape[0], -1, dtype=np.int64)
    for node_id, j in node_to_zone.items():
        zone_of_node[int(node_id)] = int(j)
    has = zone_of_node >= 0
    pax_by_zone = np.bincount(zone_of_node[has], weights=pax[has], minlength=J)
    window = float(system_time) - max(0.0, cutoff)
    lambda_by_zone = pax_by_zone / window if window > 0 else np.zeros(J)

    horizon = _source_planning_horizon(visible_zones, system_time, lookahead_window)
    zone_by_id = {z.Disruption_ID: z for z in visible_zones}
    dis_requirement = {}
    for zid, zone in zone_by_id.items():
        reqs = zone_wave_requirements(
            zone, observed_requests, system_time, lookahead_window or 0.0,
            phi, kappa_dis, kappa_normal=kappa_non, visible_zones=visible_zones)
        dis_requirement[zid] = reqs[0]['n_req'] if reqs else 0

    supply_by_target, terminal_cache = _expected_supply_by_target(
        all_vehs, node_to_zone, visible_zones, system_time)
    idle_supply = _current_idle_supply_by_source(all_vehs, node_to_zone, J)
    deadline = system_time + horizon
    system_supply = [0] * J
    for veh_id, (available_time, available_node) in terminal_cache.items():
        if veh_id in committed or not np.isfinite(available_time):
            continue
        j = node_to_zone.get(int(available_node))
        if j is not None and available_time <= deadline:
            system_supply[j] += 1

    source_system_info = {}
    for j in range(J):
        meta = zone_meta[j]
        d_exp = float(lambda_by_zone[j]) * horizon
        if meta['kind'] == 'disruption':
            need = int(dis_requirement.get(meta['disruption_id'], 0))
        else:
            need = requirement_count(d_exp, kappa_non)
        s_exp = system_supply[j]
        s_idle = idle_supply[j]
        source_system_info[j] = {
            'D_exp': d_exp,
            'horizon': horizon,
            'S_exp': s_exp,
            'S_idle': s_idle,
            'B_j': s_exp - need,
            'B_idle': s_idle - need,
            'opp_base': need,
            # Diagnostic only (Eq. 35 is not in the objective).
            'marginal_opp': _marginal_shortage_cost(need, s_exp),
            'marginal_idle_opp': _marginal_shortage_cost(need, s_idle),
        }
    # With a one-wave horizon the per-target view is the system view; kept
    # for the zone-opportunity-cost diagnostic.
    source_info_by_target = {zid: source_system_info for zid in zone_by_id}
    return source_info_by_target, source_system_info, terminal_cache


def build_source_shortage_context(
        visible_zones, non_disruption_zones, node_to_balance_zone,
        all_vehs, observed_requests, system_time, lookahead_window,
        kappa_non=None, kappa_dis=None, surge_epsilon=None,
        partition_disruptions=None, in_flight=None):
    """Build the source state shared by OB optimization and SIW accounting.

    The returned ``source_system_info`` is the exact system-horizon input to
    the SYSTEM_SHORTAGE constraints.  DP does not optimize against this
    context, but using the same context after its solve makes the diagnostic
    directly comparable across policies.
    """
    kappa_non = max(
        1e-9,
        float(
            OVERALL_BALANCE_KAPPA_NON
            if kappa_non is None else kappa_non
        ),
    )
    kappa_dis = max(
        1e-9,
        float(
            OVERALL_BALANCE_KAPPA_DIS
            if kappa_dis is None else kappa_dis
        ),
    )
    balance_zones, source_node_to_zone, balance_zone_meta = (
        _build_augmented_balance_zones(
            non_disruption_zones,
            node_to_balance_zone,
            visible_zones,
        )
    )

    # The non-disruption partition excludes every disruption considered
    # relevant by the platform, while only the currently visible disruptions
    # are augmented into the optimizer's balance zones.  Retain ownership of
    # nodes excluded by a relevant-but-not-visible disruption for audit
    # classification only.  This diagnostic map is deliberately separate
    # from source_node_to_zone, so it cannot change the OB optimization.
    partition_excluded_node_to_disruption = {}
    for disruption in sorted(
            partition_disruptions or [],
            key=lambda item: int(item.Disruption_ID)):
        for node_id in disruption.predicted_coverage:
            node_id = int(node_id)
            if node_id not in source_node_to_zone:
                partition_excluded_node_to_disruption.setdefault(
                    node_id,
                    int(disruption.Disruption_ID),
                )

    context = {
        'visible_disruption_ids': [
            int(zone.Disruption_ID) for zone in visible_zones
        ],
        'balance_zones': balance_zones,
        'source_node_to_zone': source_node_to_zone,
        'balance_zone_meta': balance_zone_meta,
        'source_info_by_target': {},
        'source_system_info': {},
        'terminal_cache': {},
        'zone_floor': {},
        'partition_excluded_node_to_disruption': (
            partition_excluded_node_to_disruption
        ),
        'source_horizon': _source_planning_horizon(
            visible_zones,
            system_time,
            lookahead_window,
        ),
    }
    if not balance_zones or not source_node_to_zone:
        return context

    zone_floor = {
        zone.Disruption_ID: _zone_floor(zone, MAX_PICKUP_WAIT_TIME)
        for zone in visible_zones
    }
    source_info_by_target, source_system_info, terminal_cache = (
        _source_balance_info(
            visible_zones,
            balance_zones,
            source_node_to_zone,
            all_vehs,
            observed_requests,
            system_time,
            kappa_non,
            lookahead_window=lookahead_window,
            zone_meta=balance_zone_meta,
            kappa_dis=kappa_dis,
            zone_floor=zone_floor,
            surge_epsilon=surge_epsilon,
            in_flight=in_flight,
        )
    )
    context.update({
        'source_info_by_target': source_info_by_target,
        'source_system_info': source_system_info,
        'terminal_cache': terminal_cache,
        'zone_floor': zone_floor,
    })
    return context


def _target_surge_pressure(visible_zones, observed_requests, system_time,
                           kappa_dis, surge_epsilon=None):
    """Disrupted-zone demand over the whole predicted window (diagnostic).

    Uses the shared rate estimate (estimate_zone_rate, phi applied once)
    instead of the former phi-weighting of pre-window requests.
    """
    phi = float(DISRUPTION_SURGE_EPSILON if surge_epsilon is None else surge_epsilon)
    pressure, zone_lambda = {}, {}
    coverage_by_zone = {
        zone.Disruption_ID: set(zone.predicted_coverage)
        for zone in visible_zones
    }
    for zone in visible_zones:
        lambda_d = estimate_zone_rate(zone, observed_requests, system_time,
                                      zone_phi(zone, phi))['rate']
        duration = max(0.0, zone.predicted_end_time - zone.predicted_start_time)
        d_surge = lambda_d * duration
        zone_lambda[zone.Disruption_ID] = lambda_d
        pressure[zone.Disruption_ID] = {
            'D_surge': d_surge,
            'opp_surge': requirement_count(d_surge, kappa_dis),
        }
    return pressure, zone_lambda, coverage_by_zone


def overall_balance_disruption_ilp(candidate_vehs, all_vehs, visible_zones,
                                   in_flight, observed_requests,
                                   system_time, lookahead_window,
                                   non_disruption_zones, node_to_balance_zone,
                                   statistic=None, rng=None,
                                   surge_epsilon=None,
                                   source_context=None, kappa_dis=None,
                                   kappa_non=None):
    """Solve OB for one decision epoch; returns (veh, zone, wave, target) tuples.

    Same per-wave balance, targets, candidate rules and opportunity cost as
    DP (wave_balance.py); the only difference is the source-shortage term in
    the first objective.
    """
    if not candidate_vehs or not all_vehs or not visible_zones:
        return []

    tau_w = MAX_PICKUP_WAIT_TIME
    alpha = DISRUPTION_ALPHA
    kappa_dis = max(1e-9, float(OVERALL_BALANCE_KAPPA_DIS if kappa_dis is None else kappa_dis))
    kappa_non = max(1e-9, float(OVERALL_BALANCE_KAPPA_NON if kappa_non is None else kappa_non))
    w_dis = max(0.0, float(OVERALL_BALANCE_W_DIS))
    phi = float(DISRUPTION_SURGE_EPSILON if surge_epsilon is None else surge_epsilon)
    rng = rng if rng is not None else np.random.default_rng(SEED + int(system_time))

    if source_context is None:
        source_context = build_source_shortage_context(
            visible_zones, non_disruption_zones, node_to_balance_zone,
            all_vehs, observed_requests, system_time, lookahead_window,
            kappa_non=kappa_non, kappa_dis=kappa_dis, surge_epsilon=surge_epsilon,
            in_flight=in_flight,
        )
    balance_zones = source_context['balance_zones']
    source_node_to_zone = source_context['source_node_to_zone']
    balance_zone_meta = source_context['balance_zone_meta']
    if not balance_zones or not source_node_to_zone:
        return []
    source_system_info = source_context['source_system_info']
    terminal = source_context['terminal_cache']

    waves, credited = build_wave_balance(
        visible_zones, terminal, in_flight, observed_requests, system_time,
        lookahead_window, phi, kappa_dis, kappa_normal=kappa_non,
        benchmark=benchmark_arrivals(all_vehs, system_time))
    record_waves(statistic, system_time, 'OVERALL_BALANCE', waves)
    print(f"  [OverallBalance t={system_time}] sources={len(balance_zones)} | "
          + " | ".join(
              f"Z{i['zone'].Disruption_ID}.w{i['w']}: D={i['D_exp']:.1f}, "
              f"n_exp={i['n_exp']}, n_floor={i['n_floor']}, "
              f"local={i['local_supply']}, a={i['a_kw']}, n_kw={i['n_kw']}"
              for i in waves))
    if not waves:
        return []

    vehicle_state = [terminal.get(v.id) or _vehicle_available_state(v, system_time)
                     for v in candidate_vehs]
    candidate_mask = np.array([v.id not in credited for v in candidate_vehs], dtype=bool)
    zone_candidates, _ = place_targets(waves, vehicle_state, candidate_mask, rng)
    for zid, cands in zone_candidates.items():
        if not cands and statistic is not None:
            statistic.disruption_rebal_skipped_zones.append(
                (system_time, zid, 'overall_balance_no_target'))
    slots, slot_wave = build_slots(waves, zone_candidates)

    capacity = VEH_CAPACITY[0]
    _opp_details = []
    opp_v_list = vehicle_opportunity_costs(
        vehicle_state, observed_requests, system_time, tau_w, capacity,
        details=_opp_details)
    _opp_records = getattr(statistic, 'opportunity_cost_records', None)
    if _opp_records is not None:
        for _v, (_t, _n), _d in zip(candidate_vehs, vehicle_state, _opp_details):
            _opp_records.append((
                system_time, 'OVERALL_BALANCE', _v.id, _t if np.isfinite(_t) else None,
                int(_n), _d['local_pax'], _d['local_vehicles'],
                _d['opp_local_pressure'], _d['opp_capped'],
            ))

    vi, si, t_vm = feasible_pairs(vehicle_state, candidate_mask, slots, slot_wave, waves)

    # Source accounting: u_non_j >= n_j - S_j + Q_out_j, Q_out_j = outbound
    # assignments of vehicles whose available node is in balance zone j.
    vehicle_source_zone = np.array([
        source_node_to_zone.get(int(n), -1) if np.isfinite(t) else -1
        for t, n in vehicle_state
    ], dtype=np.int64)
    slot_zone = np.array([zid for zid, _, _ in slots], dtype=np.int64)
    meta_kind_dis = np.array([m['kind'] == 'disruption' for m in balance_zone_meta])
    meta_dis_id = np.array([m['disruption_id'] if m['disruption_id'] is not None else -1
                            for m in balance_zone_meta], dtype=np.int64)

    def outbound_mask(src_of_pair, si_arr):
        has_src = src_of_pair >= 0
        src = np.where(has_src, src_of_pair, 0)
        same_zone = meta_kind_dis[src] & (meta_dis_id[src] == slot_zone[si_arr])
        return has_src & ~same_zone

    J = len(balance_zones)
    source = {
        'vehicle_source_zone': vehicle_source_zone,
        'outbound_mask': outbound_mask,
        'n_req': [source_system_info[j]['opp_base'] for j in range(J)],
        'supply': [source_system_info[j]['S_exp'] for j in range(J)],
    }
    chosen, stats = solve_assignment(
        "overall_balance_disruption_ilp_wave", len(candidate_vehs), slots,
        slot_wave, waves, vi, si, t_vm, opp_v_list, alpha,
        source=source, w_dis=w_dis)
    record_epoch_solve(statistic, system_time, 'OVERALL_BALANCE', waves,
                       len(candidate_vehs), stats, len(slots))

    zone_by_id = {zone.Disruption_ID: zone for zone in visible_zones}
    assignments = []
    for k in chosen:
        zid, w, m_id = slots[si[k]]
        assignments.append((candidate_vehs[vi[k]], zone_by_id[zid], w, m_id))
    return assignments
