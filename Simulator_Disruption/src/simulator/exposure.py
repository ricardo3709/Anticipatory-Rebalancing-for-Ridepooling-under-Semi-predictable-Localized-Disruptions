"""Realized exposure of a run to its disruptions.

compute_exposure(platform) returns the dict written to exposure.json. All
quantities refer to the realized events (not the forecasts) and to the
evaluation window (WARMUP_DURATION, EVAL_END]; events are clipped to it.

  node_share_mean          mean over events overlapping the window of
                           |N_k| / |N| (|N| = NUM_NODES, all network nodes)
  node_time_share          sum_k |N_k| * duration_k_in_window / (|N| * window)
                           (overlaps counted twice)
  node_time_share_union    the same without double counting overlaps
  area_km2                 per event |N_k| * CITY_AREA_KM2 / |N|: an
                           approximation that assumes nodes are spread evenly
                           over the city area
  time_share_any_active    share of the window with at least one active event
  mean_concurrent          time-average number of active events in the window
  request_share_baseline_origin   evaluated baseline requests with origin in
                           an active zone / evaluated baseline requests
  request_share_all_origin        the same over all evaluated requests
  request_share_destination_only  evaluated requests whose destination only
                           (not origin) is in an active zone / evaluated
  demand_inflation         evaluated requests / evaluated baseline requests
Request labels are the ones (origin/destination vs realized zones at the
request time). Exposure depends on the city, the series and phi, not on the
fleet or the policy.
"""

from __future__ import annotations

from src.simulator.config import MAP_NAME, NUM_NODES, SIMULATION_DURATION, WARMUP_DURATION

CITY_AREA_KM2 = {"Manhattan": 58.7, "Utrecht": 99.0}   # service-area sizes used for the exposure shares


def _segments(events, w0, w1):
    points = {w0, w1}
    for s, e, _ in events:
        for p in (s, e):
            if w0 < p < w1:
                points.add(p)
    points = sorted(points)
    for a, b in zip(points[:-1], points[1:]):
        mid = 0.5 * (a + b)
        yield a, b, [cov for s, e, cov in events if s <= mid < e]


def compute_exposure(platform) -> dict:
    w0 = float(WARMUP_DURATION)
    w1 = float(WARMUP_DURATION + SIMULATION_DURATION)
    window = w1 - w0
    n_nodes = float(NUM_NODES)
    events = [(float(d.Start_time), float(d.End_time), set(int(n) for n in d.Coverage))
              for d in platform.disruptions]
    in_window = [(s, e, cov) for s, e, cov in events if min(e, w1) > max(s, w0)]
    dur = [min(e, w1) - max(s, w0) for s, e, _ in in_window]

    union_node_time = 0.0
    any_active = 0.0
    for a, b, covs in _segments(in_window, w0, w1):
        if covs:
            any_active += b - a
            union_node_time += len(set().union(*covs)) * (b - a)

    reqs = [r for r in platform.reqs if getattr(r, "evaluated", True)]
    base = [r for r in reqs if not getattr(r, "is_surge", False)]

    def share(rows, pred):
        return (sum(1 for r in rows if pred(r)) / len(rows)) if rows else None

    area = CITY_AREA_KM2.get(MAP_NAME)
    return {
        "map_name": MAP_NAME,
        "window_s": [w0, w1],
        "num_nodes": int(n_nodes),
        "num_events_total": len(events),
        "num_events_in_window": len(in_window),
        "node_share_mean": (sum(len(c) for _, _, c in in_window) / len(in_window) / n_nodes)
        if in_window else 0.0,
        "node_time_share": sum(len(c) * d for (_, _, c), d in zip(in_window, dur)) / (n_nodes * window),
        "node_time_share_union": union_node_time / (n_nodes * window),
        "area_km2": [len(c) * area / n_nodes for _, _, c in in_window] if area else None,
        "city_area_km2": area,
        "time_share_any_active": any_active / window,
        "mean_concurrent": sum(dur) / window,
        "request_share_baseline_origin": share(base, lambda r: r.In_zone_PU_event >= 0),
        "request_share_all_origin": share(reqs, lambda r: r.In_zone_PU_event >= 0),
        "request_share_destination_only": share(
            reqs, lambda r: r.In_zone_PU_event < 0 and r.In_zone_DO_event >= 0),
        "demand_inflation": (len(reqs) / len(base)) if base else None,
        "evaluated_requests": len(reqs),
        "evaluated_baseline_requests": len(base),
    }
