#!/usr/bin/env python3
"""Reconstruct realized user cost for served requests from raw pickles.

The simulator's stored ``total_user_cost`` is a matching-time schedule score.
It is not used here.  Instead, this script joins final, request-level records
by request ID and computes

    user_cost = PW * (waiting_time + do_walking_time)
                + PV * (actual_in_vehicle_time - private_in_vehicle_time)

where ``waiting_time`` is the stored time from request emergence to actual
pickup.  It already contains pickup walking, so only drop-off walking is added
separately.  ``private_in_vehicle_time`` is ``Req.Shortest_TT``.  Negative
detour is retained because a meeting-point trip can have a shorter in-vehicle
leg than the original origin-to-destination private trip.

The default values are PW = 4.64 USD/h, PV = 2.32 USD/h, and walking speed =
1.4 m/s.  A pickle file may contain one Statistic or a list of Statistics.  A
directory input is interpreted as a split-pickle directory and only its
top-level .pkl/.pickle files are processed.

Examples
--------
Process one split-pickle directory::

    python NCI_results/scripts/reconstruct_served_user_cost.py \
        statistic_results/Utrecht/<result>_split

Restrict requests to the two-hour evaluation window after a 30-minute warmup::

    python NCI_results/scripts/reconstruct_served_user_cost.py INPUT \
        --request-time-from-s 1800 --request-time-to-s 9000

Write the optional, potentially large request-level audit file::

    python NCI_results/scripts/reconstruct_served_user_cost.py INPUT \
        --write-request-details
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import pickle
import re
import statistics as py_statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_PW_USD_PER_HOUR = 4.64
DEFAULT_PV_USD_PER_HOUR = 2.32
DEFAULT_WALKING_SPEED_MPS = 1.4


@dataclass(frozen=True)
class CostParameters:
    """Time valuations used to reconstruct realized user cost."""

    pw_usd_per_hour: float = DEFAULT_PW_USD_PER_HOUR
    pv_usd_per_hour: float = DEFAULT_PV_USD_PER_HOUR
    walking_speed_mps: float = DEFAULT_WALKING_SPEED_MPS

    @property
    def pw_usd_per_second(self) -> float:
        return self.pw_usd_per_hour / 3600.0

    @property
    def pv_usd_per_second(self) -> float:
        return self.pv_usd_per_hour / 3600.0

    def validate(self) -> None:
        values = (
            self.pw_usd_per_hour,
            self.pv_usd_per_hour,
            self.walking_speed_mps,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("PW, PV, and walking speed must be finite.")
        if self.pw_usd_per_hour < 0 or self.pv_usd_per_hour < 0:
            raise ValueError("PW and PV cannot be negative.")
        if self.walking_speed_mps <= 0:
            raise ValueError("Walking speed must be greater than zero.")


def _clean_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, bytes, bool, int, float)):
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return _clean_scalar(obj.get(name, default))
    return _clean_scalar(getattr(obj, name, default))


def _finite_float(value: Any) -> float | None:
    value = _clean_scalar(value)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _normalise_request_id(value: Any) -> Any:
    value = _clean_scalar(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _index_records(
    records: Iterable[Any],
    label: str,
    value_index: int,
) -> dict[Any, Any]:
    indexed: dict[Any, Any] = {}
    for position, record in enumerate(records):
        if not isinstance(record, (tuple, list)):
            raise ValueError(
                f"{label}[{position}] must be a tuple/list, got "
                f"{type(record).__name__}."
            )
        required_length = max(0, value_index) + 1
        if len(record) < required_length:
            raise ValueError(
                f"{label}[{position}] has {len(record)} fields; "
                f"expected at least {required_length}."
            )
        request_id = _normalise_request_id(record[0])
        if request_id in indexed:
            raise ValueError(f"Duplicate request ID {request_id!r} in {label}.")
        indexed[request_id] = _clean_scalar(record[value_index])
    return indexed


def _index_requests(requests: Iterable[Any]) -> dict[Any, Any]:
    indexed: dict[Any, Any] = {}
    for position, request in enumerate(requests):
        request_id = _normalise_request_id(_get(request, "Req_ID"))
        if request_id is None:
            raise ValueError(f"reqs[{position}] has no Req_ID.")
        if request_id in indexed:
            raise ValueError(f"Duplicate request ID {request_id!r} in reqs.")
        indexed[request_id] = request
    return indexed


def get_realized_served_user_cost(
    *,
    waiting_time_including_pu_walk_s: Any,
    do_walking_distance_m: Any,
    actual_in_vehicle_time_s: Any,
    private_in_vehicle_time_s: Any,
    parameters: CostParameters = CostParameters(),
) -> dict[str, Any]:
    """Return component times and costs for one completed request.

    Pickup walking is deliberately not added separately because the stored
    waiting time already spans request emergence to actual pickup.  Negative
    detour is valid and is not clipped.
    """

    parameters.validate()
    waiting_time = _finite_float(waiting_time_including_pu_walk_s)
    do_walking_distance = _finite_float(do_walking_distance_m)
    actual_in_vehicle_time = _finite_float(actual_in_vehicle_time_s)
    private_in_vehicle_time = _finite_float(private_in_vehicle_time_s)

    values = {
        "waiting_time_including_pu_walk_s": waiting_time,
        "do_walking_distance_m": do_walking_distance,
        "actual_in_vehicle_time_s": actual_in_vehicle_time,
        "private_in_vehicle_time_s": private_in_vehicle_time,
    }
    invalid = [name for name, value in values.items() if value is None]
    if invalid:
        return {
            "valid_cost": False,
            "invalid_reason": "non-finite " + ", ".join(invalid),
        }
    assert waiting_time is not None
    assert do_walking_distance is not None
    assert actual_in_vehicle_time is not None
    assert private_in_vehicle_time is not None

    if waiting_time < 0:
        return {"valid_cost": False, "invalid_reason": "negative waiting time"}
    if do_walking_distance < 0:
        return {
            "valid_cost": False,
            "invalid_reason": "negative DO walking distance",
        }
    if actual_in_vehicle_time < 0:
        return {
            "valid_cost": False,
            "invalid_reason": "negative actual in-vehicle time",
        }
    if private_in_vehicle_time < 0:
        return {
            "valid_cost": False,
            "invalid_reason": "negative private in-vehicle time",
        }

    do_walking_time = do_walking_distance / parameters.walking_speed_mps
    detour_time = actual_in_vehicle_time - private_in_vehicle_time
    do_walking_cost = do_walking_time * parameters.pw_usd_per_second
    waiting_cost = waiting_time * parameters.pw_usd_per_second
    detour_cost = detour_time * parameters.pv_usd_per_second
    served_user_cost = do_walking_cost + waiting_cost + detour_cost

    return {
        "do_walking_time_s": do_walking_time,
        "waiting_time_including_pu_walk_s": waiting_time,
        "actual_in_vehicle_time_s": actual_in_vehicle_time,
        "private_in_vehicle_time_s": private_in_vehicle_time,
        "detour_time_s": detour_time,
        "do_walking_cost_usd": do_walking_cost,
        "waiting_cost_usd": waiting_cost,
        "detour_cost_usd": detour_cost,
        "served_user_cost_usd": served_user_cost,
        "valid_cost": True,
        "invalid_reason": "",
    }


def average_realized_served_user_cost_from_records(
    requests: Iterable[Any],
    waiting_time_records: Iterable[Any],
    in_vehicle_time_records: Iterable[Any],
    selected_meeting_points_do_records: Iterable[Any],
    *,
    parameters: CostParameters = CostParameters(),
    allow_incomplete: bool = False,
) -> float:
    """Return mean realized cost in USD across completed request records.

    ``in_vehicle_time_records`` defines the completed/served request set.  The
    other three inputs are joined to it by request ID.  Invalid numeric records
    are excluded, consistent with the request-level reconstruction output.
    """

    parameters.validate()
    requests_by_id = _index_requests(requests)
    waiting_by_id = _index_records(
        waiting_time_records,
        "waiting_time_list",
        1,
    )
    in_vehicle_by_id = _index_records(
        in_vehicle_time_records,
        "in_vehicle_time_list",
        1,
    )
    do_walking_by_id = _index_records(
        selected_meeting_points_do_records,
        "selected_meeting_points_DO",
        2,
    )

    completed_ids = set(in_vehicle_by_id)
    missing_waiting = completed_ids - set(waiting_by_id)
    missing_do_walking = completed_ids - set(do_walking_by_id)
    missing_requests = completed_ids - set(requests_by_id)
    incomplete_ids = missing_waiting | missing_do_walking | missing_requests
    if incomplete_ids and not allow_incomplete:
        raise ValueError(
            "Cannot reconstruct all completed requests: "
            f"missing waiting={len(missing_waiting)}, "
            f"DO walking={len(missing_do_walking)}, "
            f"request objects={len(missing_requests)}."
        )

    costs = []
    for request_id in completed_ids - incomplete_ids:
        result = get_realized_served_user_cost(
            waiting_time_including_pu_walk_s=waiting_by_id[request_id],
            do_walking_distance_m=do_walking_by_id[request_id],
            actual_in_vehicle_time_s=in_vehicle_by_id[request_id],
            private_in_vehicle_time_s=_get(
                requests_by_id[request_id],
                "Shortest_TT",
            ),
            parameters=parameters,
        )
        if result.get("valid_cost", False):
            costs.append(float(result["served_user_cost_usd"]))

    return math.fsum(costs) / len(costs) if costs else math.nan

