"""
Anticipatory Disruption Repositioning ILP (DP) — wave-sliced formulation.

For every visible disruption k, the disruption window is split into waves of
length Δ (SLICE_DURATION). Wave w of zone k has arrival deadline
T_{k,w}^{dl} = T_k^{on} + w·Δ, and any vehicle assigned to it must reach its
target node by that deadline.

Requirement, local supply and residual need per wave come from the shared
per-wave balance (src/rebalancer/wave_balance.py):
  λ_k        = φ̂ · baseline_k                     (KNOWN_PHI; see wave_balance)
  D_{k,w}    = λ_k · min(Δ, T_k^{end} − T_{k,w}^{dl})
  n_exp      = ⌈ D_{k,w} / κ_dis ⌉
  n_req      = max(n_exp, n_floor)
  n_{k,w}    = max(0, n_req − a_{k,w}) − local supply credited to (k, w)

Candidates: vehicles idle now, working, or benchmark-rebalancing, screened by
their available time and node. A vehicle available inside zone k is not a
candidate for zone k; a vehicle credited as local supply is not a candidate;
a vehicle available inside an active disruption zone is not a donor (DP rule).

Decision variable x_{v,m,w} ∈ {0,1}, created only for deadline-feasible pairs.
Constraints: each veh ≤1 assignment; each (m,w) slot ≤1 veh; per (k,w)
total ≤ n_{k,w}.
Objective (lex, highest priority first):
  P2: max Σ x
  P1: min Σ x · α · o_v      (opportunity_cost.py)
  P0: min Σ x · t_{v,m}
"""

import numpy as np

from src.simulator.config import (
    DISRUPTION_ALPHA,
    DISRUPTION_SURGE_EPSILON,
    OVERALL_BALANCE_KAPPA_DIS,
    MAX_PICKUP_WAIT_TIME,
    SEED,
    VEH_CAPACITY,
)
from src.rebalancer.opportunity_cost import vehicle_opportunity_costs
from src.rebalancer.wave_balance import (
    _disruption_source_nodes,
    _vehicle_available_state,
    build_slots,
    benchmark_arrivals,
    build_wave_balance,
    feasible_pairs,
    place_targets,
    record_epoch_solve,
    record_waves,
    solve_assignment,
    terminal_states,
)


def anticipatory_disruption_ilp(candidate_vehs, visible_zones, in_flight,
                                observed_requests, system_time,
                                lookahead_window,
                                statistic=None, rng=None,
                                surge_epsilon=None, all_vehs=None,
                                terminal=None, kappa_dis=None, kappa_normal=None):
    """Solve DP for one decision epoch; returns (veh, zone, wave, target) tuples.

    observed_requests: rolling log of revealed requests; only Ori_id,
    Req_time and Num_people are read. all_vehs: the whole fleet, used for
    local supply (defaults to candidate_vehs).
    """
    if not candidate_vehs or not visible_zones:
        return []

    capacity = VEH_CAPACITY[0]
    tau_w = MAX_PICKUP_WAIT_TIME
    phi = float(DISRUPTION_SURGE_EPSILON if surge_epsilon is None else surge_epsilon)
    alpha = DISRUPTION_ALPHA
    rng = rng if rng is not None else np.random.default_rng(SEED + int(system_time))
    all_vehs = candidate_vehs if all_vehs is None else all_vehs
    terminal = terminal if terminal is not None else terminal_states(all_vehs, system_time)

    waves, credited = build_wave_balance(
        visible_zones, terminal, in_flight, observed_requests, system_time,
        lookahead_window, phi,
        OVERALL_BALANCE_KAPPA_DIS if kappa_dis is None else float(kappa_dis),
        kappa_normal=kappa_normal,
        benchmark=benchmark_arrivals(all_vehs, system_time))
    record_waves(statistic, system_time, 'DISRUPTION_PRIORITY', waves)
    print(f"  [AntiRebal t={system_time}] " + " | ".join(
        f"Z{i['zone'].Disruption_ID}.w{i['w']}: D={i['D_exp']:.1f}, "
        f"n_exp={i['n_exp']}, n_floor={i['n_floor']}, local={i['local_supply']}, "
        f"a={i['a_kw']}, n_kw={i['n_kw']}" for i in waves))
    if not waves:
        return []

    vehicle_state = [terminal.get(v.id) or _vehicle_available_state(v, system_time)
                     for v in candidate_vehs]
    candidate_mask = np.array([v.id not in credited for v in candidate_vehs], dtype=bool)
    blocked_nodes = _disruption_source_nodes(visible_zones, system_time)
    blocked = np.array([int(n) in blocked_nodes for _, n in vehicle_state], dtype=bool)

    zone_candidates, _ = place_targets(waves, vehicle_state, candidate_mask, rng,
                                       extra_infeasible=blocked)
    for zid, cands in zone_candidates.items():
        if not cands and statistic is not None:
            statistic.disruption_rebal_skipped_zones.append(
                (system_time, zid, 'no_target'))
    slots, slot_wave = build_slots(waves, zone_candidates)

    _opp_details = []
    opp_v_list = vehicle_opportunity_costs(
        vehicle_state, observed_requests, system_time, tau_w, capacity,
        details=_opp_details)
    _opp_records = getattr(statistic, 'opportunity_cost_records', None)
    if _opp_records is not None:
        for _v, (_t, _n), _d in zip(candidate_vehs, vehicle_state, _opp_details):
            _opp_records.append((
                system_time, 'DISRUPTION_PRIORITY', _v.id, _t if np.isfinite(_t) else None,
                int(_n), _d['local_pax'], _d['local_vehicles'],
                _d['opp_local_pressure'], _d['opp_capped'],
            ))

    vi, si, t_vm = feasible_pairs(vehicle_state, candidate_mask, slots, slot_wave,
                                  waves, extra_infeasible=blocked)
    chosen, stats = solve_assignment(
        "anticipatory_disruption_ilp_wave", len(candidate_vehs), slots,
        slot_wave, waves, vi, si, t_vm, opp_v_list, alpha)
    record_epoch_solve(statistic, system_time, 'DISRUPTION_PRIORITY', waves,
                       len(candidate_vehs), stats, len(slots))

    zone_by_id = {z.Disruption_ID: z for z in visible_zones}
    assignments = []
    for k in chosen:
        zid, w, m_id = slots[si[k]]
        assignments.append((candidate_vehs[vi[k]], zone_by_id[zid], w, m_id))
    return assignments
