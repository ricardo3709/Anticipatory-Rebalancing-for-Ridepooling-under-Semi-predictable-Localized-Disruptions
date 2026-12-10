"""Forecast-informed heuristic (FH), arms A3/A4 of the ladder.

Same information as DP (forecast zone, timing, phi_hat through the shared
estimate_zone_rate) and the same eligibility and availability computation
(candidate set built by the platform, terminal availability states, the
rule that a vehicle available inside zone k is not sent to zone k), but none
of DP's design: per visible forecast and per epoch, only the first upcoming
wave w (earliest deadline in [t, t + lookahead]) gets

    N = max(0, ceil(theta * ceil(lambda * l / kappa)) - a_kw - b_kw)

with l = min(Delta_w, remaining duration) the wave's slice, kappa the zone's
kappa (rule), theta = REQUIREMENT_SCALE, a_kw the vehicles already
committed to that wave and b_kw the benchmark relocations credited to it
(arrival at the destination by the wave deadline). No later waves, no
coverage floor, no local-supply netting, no source accounting, no
optimisation.

Targets: N nodes drawn (with replacement) from the forecast coverage with
probability proportional to the passengers observed there in the last
H_back seconds (uniform if none). Assignment: for each target in turn, the
nearest eligible unused vehicle by travel time that arrives by the wave
deadline; ties broken by vehicle id. Returns (veh, forecast, wave, target)
tuples like DP, so disruption_rebalance applies them unchanged.
"""

from __future__ import annotations

import numpy as np

from src.simulator.config import (
    DISRUPTION_HISTORY_WINDOW,
    OVERALL_BALANCE_KAPPA_DIS,
    SEED,
    SLICE_DURATION,
)
from src.rebalancer.opportunity_cost import observed_pax_by_node
from src.rebalancer.wave_balance import (
    ALL_PATH_TIME_MATRIX,
    _slice_length,
    _vehicle_available_state,
    _wave_count,
    _wave_deadline,
    benchmark_arrivals,
    committed_vehicle_ids,
    estimate_zone_rate,
    overlap_exclusion,
    requirement_count,
    scaled_requirement,
    terminal_states,
    zone_kappa,
    zone_phi,
)


def forecast_heuristic(candidate_vehs, visible_forecasts, in_flight,
                       observed_requests, system_time, lookahead_window,
                       statistic=None, rng=None, surge_epsilon=1.0,
                       all_vehs=None, kappa_dis=None, kappa_normal=None):
    if not candidate_vehs or not visible_forecasts:
        return []
    rng = rng if rng is not None else np.random.default_rng(SEED + int(system_time))
    kappa_dis = OVERALL_BALANCE_KAPPA_DIS if kappa_dis is None else float(kappa_dis)
    all_vehs = candidate_vehs if all_vehs is None else all_vehs
    terminal = terminal_states(all_vehs, system_time)
    committed = committed_vehicle_ids(in_flight)
    bench = {vid: v for vid, v in benchmark_arrivals(all_vehs, system_time).items()
             if vid not in committed}
    pax = observed_pax_by_node(observed_requests, system_time - DISRUPTION_HISTORY_WINDOW)

    state = {v.id: (terminal.get(v.id) or _vehicle_available_state(v, system_time))
             for v in candidate_vehs}
    credited = set()
    used = set()
    assignments = []
    records = getattr(statistic, 'rebalance_wave_records', None)
    bm_log = getattr(statistic, 'benchmark_credit_log', None)
    for zone in sorted(visible_forecasts, key=lambda z: int(z.Disruption_ID)):
        zid = zone.Disruption_ID
        first = None
        for w in range(_wave_count(zone, SLICE_DURATION)):
            deadline = _wave_deadline(zone, w, SLICE_DURATION)
            if system_time <= deadline <= system_time + lookahead_window \
                    and _slice_length(zone, w, SLICE_DURATION) > 0:
                first = (w, deadline, _slice_length(zone, w, SLICE_DURATION))
                break
        if first is None:
            continue
        w, deadline, slice_len = first
        rate = estimate_zone_rate(zone, observed_requests, system_time,
                                  zone_phi(zone, surge_epsilon), freeze=True)
        excl, key = overlap_exclusion(zone, deadline, deadline + slice_len, visible_forecasts)
        if excl:
            rate = estimate_zone_rate(zone, observed_requests, system_time,
                                      zone_phi(zone, surge_epsilon), freeze=True,
                                      exclude=excl, exclude_key=key)
        d_exp = rate['rate'] * slice_len
        n_exp = requirement_count(d_exp, zone_kappa(zone, kappa_dis, kappa_normal))
        n_req = scaled_requirement(n_exp)
        a_kw = len(in_flight.get((zid, w), set()))
        coverage = zone.predicted_coverage
        b_ids = [vid for vid, (t_arr, dest) in sorted(bench.items(), key=lambda kv: (kv[1][0], kv[0]))
                 if vid not in credited and int(dest) in coverage and t_arr <= deadline]
        b_ids = b_ids[:max(0, n_req - a_kw)]
        credited.update(b_ids)
        n = max(0, n_req - a_kw - len(b_ids))
        if records is not None:
            records.append((system_time, 'FORECAST_HEURISTIC', zid, w, deadline, slice_len,
                            d_exp, n_exp, 0, n_req, 0, a_kw, n, len(b_ids)))
        if bm_log is not None:
            for vid in b_ids:
                bm_log.append((system_time, 'FORECAST_HEURISTIC', vid, zid, w))
        if n <= 0:
            continue
        nodes = np.array(sorted(int(x) for x in coverage), dtype=np.int64)
        weights = pax[nodes]
        prob = weights / weights.sum() if weights.sum() > 0 else None
        targets = rng.choice(nodes, size=n, replace=True, p=prob)
        cov_set = set(int(x) for x in nodes)
        pool = [v for v in sorted(candidate_vehs, key=lambda v: v.id)
                if v.id not in used and v.id not in credited
                and np.isfinite(state[v.id][0]) and int(state[v.id][1]) not in cov_set]
        if not pool:
            continue
        avail_t = np.array([state[v.id][0] for v in pool])
        avail_n = np.array([state[v.id][1] for v in pool], dtype=np.int64)
        free = np.ones(len(pool), dtype=bool)
        for m in targets:
            T = np.asarray(ALL_PATH_TIME_MATRIX[avail_n, int(m)], dtype=float)
            ok = free & (T >= 0) & (avail_t + T <= deadline)
            if not ok.any():
                continue
            k = int(np.argmin(np.where(ok, T, np.inf)))   # first minimum = lowest id
            free[k] = False
            used.add(pool[k].id)
            assignments.append((pool[k], zone, w, int(m)))
    return assignments
