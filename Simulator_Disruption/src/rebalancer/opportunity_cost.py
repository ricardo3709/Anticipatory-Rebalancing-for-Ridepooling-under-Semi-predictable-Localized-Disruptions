"""Observed-demand helpers shared by the disruption rebalancers.

Every rebalancer receives ``observed_requests``: the platform's rolling log of
all requests revealed in the last ``max(DISRUPTION_HISTORY_WINDOW,
REACTIVE_LAG)`` seconds (``Simulator_Platform.demand_log``). Only observable
fields are read from it: origin (``Ori_id``), request time (``Req_time``) and
group size (``Num_people``). Never ``Status``, ``Disruption_PU`` or
``is_surge``: an operator cannot see whether a request is a surge request.

Vehicle opportunity cost ``o_v`` (local pressure):

    o_v = (pax with origin in B(eta_v, tau) observed in the last H_back
           seconds, scaled to one wave: x SLICE_DURATION / H_back)
          / max(1, number of candidate vehicles whose available node lies in
                   B(eta_v, tau) and whose available time <= t + SLICE_DURATION)

where B(eta, tau) is the set of nodes reachable from eta within tau
(MAX_PICKUP_WAIT_TIME), eta itself included, and H_back =
DISRUPTION_HISTORY_WINDOW.

The run output ``opportunity_costs.csv.gz`` also reports the capped local
demand, min(capacity, pax with origin in R(eta_v, tau) in the last H_back),
where R excludes eta itself. It does not enter any decision.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.simulator.config import (
    DISRUPTION_HISTORY_WINDOW,
    SLICE_DURATION,
)
from src.simulator.route_functions import ALL_PATH_TIME_MATRIX



@lru_cache(maxsize=None)
def reachable_nodes_cached(origin: int, tau: float,
                           include_origin: bool = False) -> np.ndarray:
    """Read-only int32 array of nodes reachable from ``origin`` within ``tau``.

    ``include_origin=False`` reproduces ``_reachable_nodes`` exactly
    (travel time > 0); ``True`` also keeps ``origin`` (travel time 0).
    """
    row = ALL_PATH_TIME_MATRIX[int(origin)]
    if include_origin:
        mask = row <= tau
        mask = mask & ((row > 0) | (np.arange(row.shape[0]) == int(origin)))
    else:
        mask = (row <= tau) & (row > 0)
    nodes = np.where(mask)[0].astype(np.int32)
    nodes.setflags(write=False)
    return nodes


def clear_caches() -> None:
    reachable_nodes_cached.cache_clear()


def observed_pax_by_node(observed_requests, cutoff: float,
                         num_slots: int | None = None) -> np.ndarray:
    """Passengers by origin node among requests with Req_time >= cutoff."""
    size = int(num_slots or ALL_PATH_TIME_MATRIX.shape[0])
    pax = np.zeros(size, dtype=np.float64)
    for req in observed_requests:
        if req.Req_time >= cutoff:
            pax[int(req.Ori_id)] += req.Num_people
    return pax


def vehicle_opportunity_costs(vehicle_state, observed_requests, system_time,
                              tau, capacity, details=None):
    """Return ``o_v`` for every (available_time, available_node) in vehicle_state.

    ``details``, if a list, receives one dict per vehicle with o_v and the
    capped local demand (the latter is written to the run output only).
    """
    cutoff = system_time - DISRUPTION_HISTORY_WINDOW
    pax = observed_pax_by_node(observed_requests, cutoff)

    horizon = system_time + SLICE_DURATION
    veh_by_node = np.zeros(pax.shape[0], dtype=np.float64)
    for available_time, available_node in vehicle_state:
        if np.isfinite(available_time) and available_time <= horizon:
            veh_by_node[int(available_node)] += 1.0
    scale = float(SLICE_DURATION) / float(DISRUPTION_HISTORY_WINDOW)

    costs = []
    for available_time, available_node in vehicle_state:
        if not np.isfinite(available_time):
            # Such vehicles have no feasible slot: a neutral 0 (and the
            # capacity for the capped value in the run output).
            capped = float(capacity)
            pressure = 0.0
            local_pax = local_veh = None
        else:
            ring = reachable_nodes_cached(int(available_node), float(tau), False)
            capped = float(min(capacity, pax[ring].sum()))
            ball = reachable_nodes_cached(int(available_node), float(tau), True)
            local_pax = float(pax[ball].sum())
            local_veh = float(veh_by_node[ball].sum())
            pressure = local_pax * scale / max(1.0, local_veh)
        costs.append(pressure)
        if details is not None:
            details.append({
                "local_pax": local_pax,
                "local_vehicles": local_veh,
                "opp_local_pressure": pressure,
                "opp_capped": capped,
            })
    return costs
