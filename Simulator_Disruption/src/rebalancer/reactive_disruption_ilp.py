"""
Reactive Disruption Repositioning ILP.

This mirrors the anticipatory disruption ILP's assignment structure, but each
active disruption has a single reactive demand target instead of wave-sliced
targets. The expected demand term D_exp is replaced by the request count
observed in the previous REACTIVE_LAG window.
"""

import math
import numpy as np
import gurobipy as gp
from gurobipy import GRB

from src.simulator.config import (
    VEH_CAPACITY,
    DISRUPTION_HISTORY_WINDOW,
    DISRUPTION_ALPHA,
    OCCUPANCY,
    MAX_PICKUP_WAIT_TIME,
    REACTIVE_COMMITMENT_KEY,
    SEED,
)
from src.simulator.route_functions import get_timeCost
from src.rebalancer.wave_balance import (
    _kmeans_candidate_points,
    _min_covering_count,
    _reachable_nodes,
    benchmark_arrivals,
    requirement_count,
    scaled_requirement,
)
from src.rebalancer.opportunity_cost import vehicle_opportunity_costs


def _reactive_zone_floor(zone, tau: float) -> int:
    """Cached coverage floor for the true disruption zone."""
    cached = getattr(zone, '_reactive_n_floor_cache', None)
    if cached is not None:
        return cached
    n_floor = _min_covering_count(list(zone.Coverage), tau)
    zone._reactive_n_floor_cache = n_floor
    return n_floor


def reactive_disruption_ilp(idle_vehs, active_zones, in_flight,
                            observed_demand, observed_requests,
                            system_time, statistic=None, rng=None,
                            kappa_dis=None, all_vehs=None):
    """Solve the single-shot reactive disruption ILP.

    Returns a list of (veh, zone, target_node) assignments.
    """
    if not idle_vehs or not active_zones:
        return []

    capacity = VEH_CAPACITY[0]
    tau_w = MAX_PICKUP_WAIT_TIME
    alpha = DISRUPTION_ALPHA
    rng = rng if rng is not None else np.random.default_rng(SEED + int(system_time))

    # 1. Per-zone target size from observed lag-window demand.
    bench = benchmark_arrivals(all_vehs or [], system_time)
    bench_used = set()
    zone_info = []
    print_info = []
    for zone in active_zones:
        zid = zone.Disruption_ID
        D_obs = int(observed_demand.get(zid, 0))
        # Shared kappa (calibrated if set) and theta; benchmark
        # relocations into the realized zone count as sent.
        kappa = OCCUPANCY if kappa_dis is None else float(kappa_dis)
        n_demand = scaled_requirement(requirement_count(D_obs, kappa))
        n_floor = _reactive_zone_floor(zone, tau_w)
        n_target = max(n_demand, n_floor)
        a_k = len(in_flight.get((zid, REACTIVE_COMMITMENT_KEY), set()))
        b_ids = [vid for vid, (_, dest) in sorted(bench.items())
                 if vid not in bench_used and int(dest) in zone.Coverage][:max(0, n_target - a_k)]
        bench_used.update(b_ids)
        n_k = max(0, n_target - a_k - len(b_ids))

        zone_info.append({
            'zone': zone,
            'n_k': n_k,
            'n_target': n_target,
            'a_k': a_k,
            'D_obs': D_obs,
            'n_demand': n_demand,
            'n_floor': n_floor,
        })
        print_info.append(
            f"Z{zid}[start={zone.Start_time}, end={zone.End_time}]: "
            f"D_obs={D_obs}, n_d={n_demand}, "
            f"n_floor={n_floor}, a={a_k}, n_k={n_k}"
        )

    print(f"  [ReactiveRebal t={system_time}] " + " | ".join(print_info))

    zone_info = [info for info in zone_info if info['n_k'] > 0]
    if not zone_info:
        return []

    # 2. Candidate points. Use n_target, not residual n_k, so residual dispatches
    # can still choose among a full spatial cover of the disruption zone.
    zone_candidates = {}
    for info in zone_info:
        zone = info['zone']
        zid = zone.Disruption_ID
        zone_nodes = list(zone.Coverage)
        if not zone_nodes:
            zone_candidates[zid] = []
            if statistic is not None:
                statistic.disruption_rebal_skipped_zones.append(
                    (system_time, zid, 'empty_reactive_zone'))
            continue
        zone_candidates[zid] = _kmeans_candidate_points(
            zone_nodes, info['n_target'], rng)

    # 3. Build slots. C3 caps the number selected per zone at n_k.
    slots = []          # list of (zone_id, candidate_node_id)
    slot_by_zone = {}   # zone_id -> list of slot indices
    for info in zone_info:
        zid = info['zone'].Disruption_ID
        for m_id in zone_candidates.get(zid, []):
            slot_idx = len(slots)
            slots.append((zid, m_id))
            slot_by_zone.setdefault(zid, []).append(slot_idx)

    if not slots:
        return []

    # 4. Opportunity cost for idle vehicles, same proxy as anticipatory ILP.
    # Shared with DP and OB (opportunity_cost.py).
    opp_v_list = vehicle_opportunity_costs(
        [(float(system_time), int(v.current_node)) for v in idle_vehs],
        observed_requests, system_time, tau_w, capacity)

    # 5. Feasibility set. Reactive has no future wave deadline; every finite
    # route to a candidate is eligible, and the commitment lasts until arrival.
    feasible = []
    for vi, v in enumerate(idle_vehs):
        for slot_idx, (_, m_id) in enumerate(slots):
            t_vm = get_timeCost(v.current_node, m_id)
            if not np.isfinite(t_vm) or t_vm < 0:
                continue
            feasible.append((vi, slot_idx, float(t_vm)))

    if not feasible:
        return []

    # 6. Solve the ILP.
    model = gp.Model("reactive_disruption_ilp")
    model.setParam("LogToConsole", 0)

    x = {}
    for k, (vi, slot_idx, _) in enumerate(feasible):
        x[k] = model.addVar(vtype=GRB.BINARY, name=f"x_{vi}_{slot_idx}")

    # C1: each vehicle assigned at most once.
    for vi in range(len(idle_vehs)):
        terms = [x[k] for k, (vi2, _, _) in enumerate(feasible) if vi2 == vi]
        if terms:
            model.addConstr(gp.quicksum(terms) <= 1.0, name=f"veh_{vi}")

    # C2: each candidate slot used at most once.
    for slot_idx in range(len(slots)):
        terms = [x[k] for k, (_, si, _) in enumerate(feasible) if si == slot_idx]
        if terms:
            model.addConstr(gp.quicksum(terms) <= 1.0, name=f"slot_{slot_idx}")

    # C3: per-zone total assignments <= residual reactive need.
    for info in zone_info:
        zid = info['zone'].Disruption_ID
        relevant_slots = set(slot_by_zone.get(zid, []))
        terms = [x[k] for k, (_, si, _) in enumerate(feasible)
                 if si in relevant_slots]
        if terms:
            model.addConstr(gp.quicksum(terms) <= info['n_k'], name=f"zone_{zid}")

    model.ModelSense = GRB.MAXIMIZE

    p2 = gp.quicksum(x[k] for k in range(len(feasible)))
    p1 = gp.quicksum(
        x[k] * alpha * opp_v_list[vi]
        for k, (vi, _, _) in enumerate(feasible)
    )
    p0 = gp.quicksum(
        x[k] * t_vm
        for k, (_, _, t_vm) in enumerate(feasible)
    )
    model.setObjectiveN(p2, index=0, priority=3, weight=1.0,  name="slots_filled")
    model.setObjectiveN(p1, index=1, priority=2, weight=-1.0, name="opp_cost")
    model.setObjectiveN(p0, index=2, priority=1, weight=-1.0, name="travel_cost")

    model.optimize()

    assignments = []
    for k, (vi, slot_idx, _) in enumerate(feasible):
        if x[k].X > 0.5:
            zid, m_id = slots[slot_idx]
            zone = next(z for z in active_zones if z.Disruption_ID == zid)
            assignments.append((idle_vehs[vi], zone, m_id))


    return assignments
