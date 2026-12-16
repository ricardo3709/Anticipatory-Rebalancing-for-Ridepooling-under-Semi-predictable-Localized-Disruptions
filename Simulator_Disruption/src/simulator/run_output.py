"""Compact, analysis-ready run outputs.

``write_run_outputs(platform, out_dir, task)`` is called by the worker at the
end of every simulation and writes plain tables instead of a pickle of live
simulator objects:

    requests.csv.gz           one row per request (baseline and surge)
    vehicles.csv.gz           one row per vehicle
    rebalance_epochs.csv.gz   one row per (anticipatory epoch, zone, wave)
    rebalance_epoch_totals.csv.gz  one row per anticipatory epoch
    opportunity_costs.csv.gz  one row per (anticipatory epoch, candidate vehicle)
    source_zones.csv.gz       OB/DP source-zone diagnostic, one row per (epoch, zone)
    dispatches.csv.gz         anticipatory / reactive dispatches
    events.csv                realized (and forecast) disruptions
    exposure.json             realized exposure to the disruptions
    run_summary.json          scalar metrics, counts by group, seeds, resolved spec

All tables are gzip CSV written with the standard library, so no
pyarrow is needed on Gadi.

``merge_run_summaries(arm_dir)`` concatenates the ``run_summary.json`` files
of an arm into ``runs.csv``.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
from pathlib import Path

from src.simulator.config import (
    ARM_ID,
    FORECAST_ERROR,
    MAP_NAME,
    PV,
    PW,
    WALKING_SPEED,
    WARMUP_DURATION,
    COOLDOWN_DURATION,
)
from src.simulator.request import EVAL_END
from src.simulator.run_spec import resolved_spec
from src.simulator.types import OrderStatus

REJECTED_STATUSES = (OrderStatus.REJECTED, OrderStatus.REJECTED_REBALANCED)

REQUEST_COLUMNS = (
    "req_id", "req_time", "ori", "des", "num_people", "is_surge", "surge_event_id",
    "in_zone_pu_event", "in_zone_do_event", "zone_label",
    "walk_restricted_pu", "walk_restricted_do", "evaluated", "status", "outcome",
    "veh_id", "pu_node", "do_node", "pu_walk_m", "do_walk_m",
    "pu_time", "do_time", "wait_s", "ivt_s", "direct_ivt_s",
    "shortest_tt_s", "stops_between_pu_do", "user_cost", "pu_in_zone",
)
# Columns that carry request locations or times. They are dropped from the
# public export of Utrecht runs; analysis code must not depend on them.
LOCATION_TIME_COLUMNS = (
    "req_time", "ori", "des", "pu_node", "do_node", "pu_walk_m", "do_walk_m",
    "pu_time", "do_time",
)


def _fmt(value):
    if value is None:
        return ""
    if type(value).__module__ == "numpy":  # numpy scalars -> Python scalars
        value = value.item()
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        return repr(value)
    return value


def _write_csv_gz(path: Path, columns, rows) -> int:
    count = 0
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    # mtime=0 keeps the gzip bytes deterministic for identical content.
    with open(tmp, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            text = _TextWriter(gz)
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow(columns)
            for row in rows:
                writer.writerow([_fmt(v) for v in row])
                count += 1
    os.replace(tmp, path)
    return count


class _TextWriter:
    """Minimal text adapter so csv.writer can write into a GzipFile."""

    def __init__(self, binary):
        self._binary = binary

    def write(self, text):
        return self._binary.write(text.encode("utf-8"))


def _write_csv(path: Path, columns, rows) -> int:
    count = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_fmt(v) for v in row])
            count += 1
    return count


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _service_records(platform):
    """req_id -> dict with vehicle, PU/DO node objects and visit indices."""
    service = {}
    for veh in platform.vehs:
        for idx, node in enumerate(veh.visited_nodes):
            if node.type == 1:
                rec = service.setdefault(node.req_id, {})
                rec["veh"] = veh.id
                rec["pu"] = node
                rec["pu_idx"] = idx
            elif node.type == -1:
                rec = service.setdefault(node.req_id, {})
                rec["do_veh"] = veh.id
                rec["do"] = node
                rec["do_idx"] = idx
    return service


def outcome_of(req, delivered: bool) -> str:
    if delivered:
        return "SERVED"
    if req.Status in REJECTED_STATUSES:
        return "REJECTED"
    if req.Status == OrderStatus.PENDING:
        return "NOT_DISPATCHED"
    # Assigned but not delivered by the end of the cool-down.
    return "UNFINISHED"


# Travel-time function; None means src.simulator.route_functions.get_timeCost
# (imported lazily so that importing this module does not load the network).
TIME_COST_FN = None


def request_rows(platform):
    get_timeCost = TIME_COST_FN
    if get_timeCost is None:
        from src.simulator.route_functions import get_timeCost
    events = [(float(d.Start_time), float(d.End_time), d.Coverage)
              for d in getattr(platform, 'disruptions', [])]

    service = _service_records(platform)
    for req in sorted(platform.reqs, key=lambda r: r.Req_ID):
        rec = service.get(req.Req_ID, {})
        pu = rec.get("pu")
        do = rec.get("do")
        delivered = pu is not None and do is not None
        veh_id = pu_node = do_node = pu_walk = do_walk = None
        pu_time = do_time = wait_s = ivt_s = direct_ivt = stops = user_cost = None
        pu_in_zone = None
        if pu is not None:
            veh_id = rec["veh"]
            pu_node = pu.get_node_id_in_use()
            pu_walk = float(pu.walking_distance)
            pu_time = float(pu.actual_pickup_time)
            wait_s = float(pu.actual_pickup_time - pu.req_emerging_time)
            # Pickup inside a realized zone active at the pickup time.
            pu_in_zone = any(s <= pu_time <= e and pu_node in cov
                             for s, e, cov in events)
        if delivered:
            do_node = do.get_node_id_in_use()
            do_walk = float(do.walking_distance)
            do_time = float(do.actual_dropoff_time)
            ivt_s = float(do.actual_dropoff_time - pu.actual_pickup_time)
            direct_ivt = float(get_timeCost(pu_node, do_node))
            if rec.get("do_veh") == veh_id:
                stops = int(rec["do_idx"] - rec["pu_idx"] - 1)
            # Realized user cost of a served request, as in
            # NCI_results/scripts/reconstruct_served_user_cost.py: waiting
            # (includes pick-up walking) plus drop-off walking at PW, extra
            # in-vehicle time over the private trip at PV.
            user_cost = (
                PW * (wait_s + do_walk / WALKING_SPEED)
                + PV * (ivt_s - float(req.Shortest_TT))
            )
        yield (
            req.Req_ID, req.Req_time, req.Ori_id, req.Des_id, req.Num_people,
            bool(req.is_surge), int(req.surge_event_id),
            int(req.In_zone_PU_event), int(req.In_zone_DO_event), req.zone_label,
            bool(req.Disruption_PU), bool(req.Disruption_DO),
            bool(getattr(req, 'evaluated', True)),
            req.Status.name, outcome_of(req, delivered),
            veh_id, pu_node, do_node, pu_walk, do_walk,
            pu_time, do_time, wait_s, ivt_s, direct_ivt,
            float(req.Shortest_TT), stops, user_cost, pu_in_zone,
        )


DIST_STATES = ('loaded', 'empty_to_pickup', 'rebalance_base',
               'rebalance_anticipatory', 'other')
TIME_STATES = ('idle', 'parked_commitment', 'empty_moving', 'loaded')
VEHICLE_COLUMNS = (
    "veh_id", "final_node", "final_status", "total_distance_m",
    "rebalance_base_distance_m",
    "n_pickups", "n_dropoffs", "n_base_rebalance_trips",
    "n_anticipatory_dispatches",
    # Distance by state over the whole run (sums to total_distance_m)
    *(f"dist_{s}_m" for s in DIST_STATES),
    # Seconds by state, inside / outside an active realized zone, after
    # warm-up (sums to main + cool-down duration), and passenger-seconds
    *(f"sec_{s}_{z}" for s in TIME_STATES for z in ("in", "out")),
    "pax_sec_in", "pax_sec_out",
)


def vehicle_rows(platform):
    dispatch_count = {}
    for record in platform.statistic.disruption_rebal_dispatches:
        dispatch_count[record[3]] = dispatch_count.get(record[3], 0) + 1
    for veh in sorted(platform.vehs, key=lambda v: v.id):
        n_pu = sum(1 for n in veh.visited_nodes if n.type == 1)
        n_do = sum(1 for n in veh.visited_nodes if n.type == -1)
        n_base = sum(
            1 for sched in veh.assigned_schedules
            if sched and getattr(sched[0], "new_tag", None) == "REBALANCE"
        )
        dist = getattr(veh, "dist_by_state", {})
        secs = getattr(veh, "seconds_by_state", {})
        paxs = getattr(veh, "pax_seconds", {True: 0.0, False: 0.0})
        yield (
            veh.id, veh.current_node, veh.status.name, float(veh.total_distance),
            float(getattr(veh, "rebalance_base_distance", 0.0)),
            n_pu, n_do, n_base, dispatch_count.get(veh.id, 0),
            *(float(dist.get(s, 0.0)) for s in DIST_STATES),
            *(float(secs.get((s, z), 0.0)) for s in TIME_STATES for z in (True, False)),
            float(paxs.get(True, 0.0)), float(paxs.get(False, 0.0)),
        )


WAVE_COLUMNS = (
    "t", "policy", "event_id", "wave", "deadline", "slice_len", "D_exp",
    "n_exp", "n_floor", "n_req", "local_supply_used", "committed",
    "n_residual", "benchmark_credited", "assigned",
)


def wave_rows(platform):
    records = getattr(platform.statistic, "rebalance_wave_records", [])
    assigned = {}
    for t, zid, wave, *_ in platform.statistic.disruption_rebal_dispatches:
        assigned[(t, zid, wave)] = assigned.get((t, zid, wave), 0) + 1
    for rec in records:
        yield (*rec, assigned.get((rec[0], rec[2], rec[3]), 0))


EPOCH_TOTAL_COLUMNS = (
    "t", "policy", "visible_zones", "candidates_idle", "candidates_working",
    "candidates_rebalancing", "assignments", "wall_s",
)


def source_zone_rows(platform):
    for record in platform.statistic.shortage_inducing_withdrawal_records:
        for src in record.get("source_records", []):
            yield (
                record["system_time"], record["policy"], src["source_zone_idx"],
                "non_disruption", src.get("source_node_count"), src.get("S_exp"),
                src.get("n_normal"), src.get("Q_out"),
                src.get("shortage_before"), src.get("shortage_after"),
                src.get("shortage_increment"),
            )


COVERAGE_COLUMNS = (
    "event_id", "wave", "t", "coverage_idle", "coverage_any",
    "n_idle_in_zone", "n_committed_in_zone", "floor_nodes_occupied",
)

EPOCH_SOLVE_COLUMNS = (
    "t", "policy", "waves", "sum_n_req", "sum_local_supply", "sum_residual",
    "candidates", "feasible_vehicles", "residual_exceeds_feasible", "slots",
    "feasible_pairs", "vars", "constrs", "build_s", "solve_s",
    "tiebreak_limit_hits", "tiebreak_limit_detail", "integer_resolves",
)

OPP_COST_COLUMNS = (
    "t", "policy", "veh_id", "available_time", "available_node", "local_pax",
    "local_vehicles", "opp_local_pressure", "opp_capped",
)

SOURCE_COLUMNS = (
    "t", "policy", "zone_idx", "kind", "node_count", "S_exp", "n_req",
    "Q_out", "shortage_before", "shortage_after", "shortage_increment",
)

DISPATCH_COLUMNS = (
    "t", "event_id", "wave", "veh_id", "origin_node", "target_node",
    "source_status", "arrival_time", "release_time", "release_reason",
)


def dispatch_rows(platform):
    outcomes = getattr(platform.statistic, "dispatch_outcomes", [])
    for i, rec in enumerate(platform.statistic.disruption_rebal_dispatches):
        out = outcomes[i] if i < len(outcomes) else [None, None, None]
        yield (*rec, *out)

EVENT_COLUMNS = (
    "event_id", "start_time", "end_time", "center", "radius_m",
    "n_coverage_nodes", "predicted_start_time", "predicted_end_time",
    "predicted_center", "predicted_radius_m", "n_predicted_coverage_nodes",
    "eval_start", "eval_end", "duration_in_eval_window", "truncated_at_window_end",
    "scenario_family", "series_id", "series_seed", "walk_restricted", "phi",
    "has_forecast",
)

# One row per forecast object (what the policies saw).
FORECAST_COLUMNS = (
    "forecast_id", "true_event_id", "is_false_alarm", "predicted_start_time",
    "predicted_end_time", "predicted_center", "predicted_radius_m",
    "n_predicted_coverage_nodes", "phi_hat", "walk_restricted", "level_id",
)


def forecast_rows(platform):
    level = FORECAST_ERROR.get("level_id")
    for f in getattr(platform, "forecasts", []):
        yield (f.Forecast_ID, f.true_event_id, f.is_false_alarm,
               float(f.predicted_start_time), float(f.predicted_end_time),
               int(f.predicted_center), float(f.predicted_radius),
               len(f.predicted_coverage), f.phi_hat, f.walk_restricted, level)


def event_rows(platform, task=None):
    task = task or {}
    for d in platform.disruptions:
        yield (
            d.Disruption_ID, float(d.Start_time), float(d.End_time), int(d.Center),
            float(d.Radius), len(d.Coverage), float(d.predicted_start_time),
            float(d.predicted_end_time), int(d.predicted_center),
            float(d.predicted_radius), len(d.predicted_coverage),
            # The part of the realized event inside the evaluation window.
            max(float(d.Start_time), float(WARMUP_DURATION)),
            min(float(d.End_time), float(EVAL_END)),
            max(0.0, min(float(d.End_time), float(EVAL_END))
                - max(float(d.Start_time), float(WARMUP_DURATION))),
            float(d.End_time) > float(EVAL_END),
            task.get("scenario_family"), task.get("disruption_series_id"),
            task.get("disruption_series_seed"),
            bool(getattr(d, "walk_restricted", True)), getattr(d, "phi", None),
            getattr(d, "forecast", d) is not None,
        )


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _rate(num, den):
    return num / den if den else None


def _main_pickups(request_table):
    """Pickups in the main period by in-zone flag (for the kappa calibration)."""
    out = {"in": {"requests": 0, "pax": 0}, "out": {"requests": 0, "pax": 0}}
    for row in request_table:
        record = dict(zip(REQUEST_COLUMNS, row))
        t = record["pu_time"]
        if t is None or not (WARMUP_DURATION < t <= EVAL_END):
            continue
        key = "in" if record["pu_in_zone"] else "out"
        out[key]["requests"] += 1
        out[key]["pax"] += int(record["num_people"])
    return out


SLOW_EPOCH_SOLVE_S = 60.0


def _solve_time_warning(st):
    solve_by_t = {}
    for r in getattr(st, "rebalance_epoch_solves", []):
        solve_by_t[r[0]] = solve_by_t.get(r[0], 0.0) + float(r[14] or 0.0)
    walls = [float(r[7]) for r in getattr(st, "rebalance_epoch_totals", [])]
    return {
        "slow_solve_epochs_over_60s": int(sum(1 for v in solve_by_t.values() if v > SLOW_EPOCH_SOLVE_S)),
        "max_epoch_solve_s": float(max(solve_by_t.values())) if solve_by_t else 0.0,
        "max_epoch_rebalance_wall_s": float(max(walls)) if walls else 0.0,
    }


def build_summary(platform, task, request_table):
    st = platform.statistic
    # Outcome, status and group counts are over evaluated requests
    # (revealed in the main period); all_request_* keep every loaded request.
    counts = {"SERVED": 0, "REJECTED": 0, "NOT_DISPATCHED": 0, "UNFINISHED": 0}
    all_counts = dict(counts)
    status_counts = {}
    groups = {}
    categories = {"warmup": 0, "evaluated": 0, "after_window_loaded": 0}
    for row in request_table:
        record = dict(zip(REQUEST_COLUMNS, row))
        all_counts[record["outcome"]] += 1
        if record["evaluated"]:
            categories["evaluated"] += 1
        elif record["req_time"] <= WARMUP_DURATION:
            categories["warmup"] += 1
        else:
            categories["after_window_loaded"] += 1
        if not record["evaluated"]:
            continue
        counts[record["outcome"]] += 1
        status_counts[record["status"]] = status_counts.get(record["status"], 0) + 1
        # Groups by realized in-zone origin (policy independent), by the
        # four-way zone label, and by baseline / surge.
        key = ("disrupted_origin" if record["in_zone_pu_event"] >= 0
               else "non_disrupted_origin")
        for group in (key, f"zone_{record['zone_label']}",
                      "surge" if record["is_surge"] else "baseline"):
            g = groups.setdefault(group, {"requests": 0, "served": 0, "rejected": 0,
                                          "not_dispatched": 0})
            g["requests"] += 1
            if record["outcome"] == "SERVED":
                g["served"] += 1
            elif record["outcome"] == "REJECTED":
                g["rejected"] += 1
            elif record["outcome"] == "NOT_DISPATCHED":
                g["not_dispatched"] += 1
    base_relocations = getattr(st, "base_rebalance_relocations", [])
    # fleet totals and pickups after warm-up by zone.
    dist_km = {s: sum(float(getattr(v, "dist_by_state", {}).get(s, 0.0))
                      for v in platform.vehs) / 1000.0 for s in DIST_STATES}
    secs = {f"{s}_{'in' if z else 'out'}": sum(
        float(getattr(v, "seconds_by_state", {}).get((s, z), 0.0)) for v in platform.vehs)
        for s in TIME_STATES for z in (True, False)}
    pax_secs = {zz: sum(float(getattr(v, "pax_seconds", {}).get(z, 0.0)) for v in platform.vehs)
                for zz, z in (("in", True), ("out", False))}
    pickups = {"in": [0, 0], "out": [0, 0]}
    for row in request_table:
        record = dict(zip(REQUEST_COLUMNS, row))
        if record["pu_time"] is None or record["pu_time"] <= WARMUP_DURATION:
            continue
        key = "in" if record["pu_in_zone"] else "out"
        pickups[key][0] += 1
        pickups[key][1] += int(record["num_people"])
    summary = {
        "arm_id": task.get("arm_id", ARM_ID) if task else ARM_ID,
        "map_name": MAP_NAME,
        "run_dir": None,
        "simulation_id": task.get("simulation_id") if task else None,
        "surge_epsilon": task.get("surge_epsilon") if task else None,
        "fleet_size": task.get("fleet_size") if task else platform.fleet_size,
        "test_day": task.get("test_day") if task else None,
        "test_workday": task.get("test_workday") if task else None,
        "disruption_series_id": task.get("disruption_series_id") if task else None,
        "disruption_series_seed": task.get("disruption_series_seed") if task else None,
        "repeat_id": task.get("repeat_id") if task else None,
        "simulation_seed": platform.simulation_seed,
        "demand_surge_seed": platform.demand_surge_seed,
        "disruption_path": task.get("disruption_path") if task else None,
        "scenario_family": task.get("scenario_family") if task else None,
        "num_requests": len(request_table),
        "num_surge_requests": len(getattr(st, "surge_requests_injected", [])),
        "num_events": len(platform.disruptions),
        # forecast objects.
        "forecast_error": dict(FORECAST_ERROR),
        "forecast_seed": getattr(platform, "forecast_seed_series", None),
        "num_forecasts": len(getattr(platform, "forecasts", [])),
        "num_false_alarms": sum(1 for f in getattr(platform, "forecasts", []) if f.is_false_alarm),
        "num_missed_events": sum(1 for d in platform.disruptions
                                 if getattr(d, "forecast", d) is None),
        # Evaluation window: (WARMUP_DURATION, EVAL_END].
        "eval_window_start": float(WARMUP_DURATION),
        "eval_window_end": float(EVAL_END),
        "request_categories": {
            **categories,
            "after_window_not_loaded": int(getattr(st, "requests_dropped_after_window", 0)),
        },
        "outcome_counts": counts,
        "status_counts": dict(sorted(status_counts.items())),
        "group_counts": groups,
        "evaluated_requests": categories["evaluated"],
        "evaluated_served": counts["SERVED"],
        "evaluated_rejected": counts["REJECTED"],
        "evaluated_unfinished": counts["UNFINISHED"],
        "evaluated_not_dispatched": counts["NOT_DISPATCHED"],
        "rejection_rate": _rate(counts["REJECTED"], categories["evaluated"]),
        "all_request_outcome_counts": all_counts,
        # Statistic object (now over evaluated requests).
        "total_rejected_requests": int(st.total_rejected_requests),
        "final_rej_rate": float(st.final_rej_rate),
        "disrupted_origin_requests": int(st.disrupted_origin_requests),
        "disrupted_origin_rejected_requests": int(st.disrupted_origin_rejected_requests),
        "non_disrupted_origin_requests": int(st.non_disrupted_origin_requests),
        "non_disrupted_origin_rejected_requests": int(st.non_disrupted_origin_rejected_requests),
        # Submitted denominator for comparison: every request in the loaded
        # file, including warm-up and never-dispatched requests.
        "legacy_all_requests": int(getattr(st, "legacy_all_requests", 0))
        + int(getattr(st, "requests_dropped_after_window", 0)),
        "legacy_all_rejected_requests": int(getattr(st, "legacy_all_rejected_requests", 0)),
        "legacy_rejection_rate_all_requests": _rate(
            int(getattr(st, "legacy_all_rejected_requests", 0)),
            int(getattr(st, "legacy_all_requests", 0))
            + int(getattr(st, "requests_dropped_after_window", 0))),
        "total_vkt_km": float(st.total_vkt),
        "avg_occupancy": float(st.avg_occupancy),
        "matching_total_user_cost": float(st.total_user_cost),
        "num_anticipatory_dispatches": len(st.disruption_rebal_dispatches),
        "tiebreak_time_limit_hits": int(sum(
            int(r[15]) for r in getattr(st, "rebalance_epoch_solves", []) if len(r) > 15)),
        # Decisions in which a step of the sequential solve had to be solved
        # again with binary variables (its linear programme was not whole-number).
        "integer_resolve_epochs": int(sum(
            1 for r in getattr(st, "rebalance_epoch_solves", []) if len(r) > 17 and int(r[17]) > 0)),
        # Solve-time warning (no limit is applied): anticipatory epochs whose
        # assignment solve took longer than SLOW_EPOCH_SOLVE_S, and the maxima.
        **_solve_time_warning(st),
        "kappa_dis": float(getattr(platform, "kappa_dis", float("nan"))),
        "kappa_normal": float(getattr(platform, "kappa_non", float("nan"))),
        "kappa_source": getattr(platform, "kappa_source", None),
        "dist_by_state_km": dist_km,
        "seconds_by_state": secs,
        "pax_seconds": pax_secs,
        "pickups_after_warmup": {k: {"requests": v[0], "pax": v[1]} for k, v in pickups.items()},
        "seconds_by_state_phase": {
            f"{ph}.{s}_{'in' if z else 'out'}": float(val)
            for (ph, s, z), val in sorted(getattr(st, "seconds_by_state_phase", {}).items(),
                                          key=lambda kv: str(kv[0]))},
        "pax_seconds_phase": {
            f"{ph}.{'in' if z else 'out'}": float(val)
            for (ph, z), val in sorted(getattr(st, "pax_seconds_phase", {}).items(),
                                       key=lambda kv: str(kv[0]))},
        "pickups_main_period": _main_pickups(request_table),
        "accounting_window_s": [float(WARMUP_DURATION),
                                float(EVAL_END) + float(COOLDOWN_DURATION)],
        "benchmark_vehicles_credited": len(getattr(st, "benchmark_credit_log", [])),
        "benchmark_credited_vehicles_retargeted": len(getattr(st, "benchmark_retargets", [])),
        "benchmark_credits_relocated_same_cycle": int(getattr(st, "benchmark_credits_same_cycle", 0)),
        "stale_commitments_dropped_before_policy": int(
            getattr(st, "stale_commitments_dropped_before_policy", 0)),
        "commitments_open_at_end": len(getattr(platform, "_open_dispatches", {})),
        "dispatch_records_unclosed": int(sum(
            1 for o in getattr(st, "dispatch_outcomes", []) if o[2] is None)),
        "commitment_release_counts": dict(sorted(
            getattr(st, "commitment_release_counts", {}).items())),
        "num_base_rebalance_epochs": len(base_relocations),
        "num_base_rebalance_relocations": int(sum(n for _, n in base_relocations)),
        "rebalance_base_vkt_km": float(sum(
            getattr(v, "rebalance_base_distance", 0.0) for v in platform.vehs)) / 1000.0,
        "resolved_spec": resolved_spec(),
    }
    return summary


def write_run_outputs(platform, out_dir, task=None) -> dict:
    """Write the compact tables of one finished run; return its summary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    request_table = list(request_rows(platform))
    _write_csv_gz(out_dir / "requests.csv.gz", REQUEST_COLUMNS, request_table)
    _write_csv_gz(out_dir / "vehicles.csv.gz", VEHICLE_COLUMNS, vehicle_rows(platform))
    _write_csv_gz(out_dir / "rebalance_epochs.csv.gz", WAVE_COLUMNS, wave_rows(platform))
    _write_csv_gz(
        out_dir / "rebalance_epoch_totals.csv.gz", EPOCH_TOTAL_COLUMNS,
        getattr(platform.statistic, "rebalance_epoch_totals", []),
    )
    _write_csv_gz(out_dir / "source_zones.csv.gz", SOURCE_COLUMNS, source_zone_rows(platform))
    _write_csv_gz(
        out_dir / "coverage.csv.gz", COVERAGE_COLUMNS,
        getattr(platform.statistic, "coverage_records", []),
    )
    _write_csv_gz(
        out_dir / "rebalance_epoch_solves.csv.gz", EPOCH_SOLVE_COLUMNS,
        getattr(platform.statistic, "rebalance_epoch_solves", []),
    )
    _write_csv_gz(
        out_dir / "opportunity_costs.csv.gz", OPP_COST_COLUMNS,
        getattr(platform.statistic, "opportunity_cost_records", []),
    )
    _write_csv_gz(out_dir / "dispatches.csv.gz", DISPATCH_COLUMNS, dispatch_rows(platform))
    _write_csv(out_dir / "events.csv", EVENT_COLUMNS, event_rows(platform, task))
    _write_csv(out_dir / "forecasts.csv", FORECAST_COLUMNS, forecast_rows(platform))

    from src.simulator.exposure import compute_exposure
    exposure = compute_exposure(platform)
    (out_dir / "exposure.json").write_text(json.dumps(exposure, indent=2, sort_keys=True))

    summary = build_summary(platform, task, request_table)
    summary["run_dir"] = out_dir.name
    tmp = out_dir / f"run_summary.json.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True))
    os.replace(tmp, out_dir / "run_summary.json")
    return summary


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def _flatten(prefix, value, out):
    """prefix ends with '.'; nested dict keys are joined with '.'."""
    if isinstance(value, dict):
        for key in sorted(value):
            _flatten(f"{prefix}{key}.", value[key], out)
    else:
        out[prefix[:-1]] = value


def flatten_summary(summary: dict) -> dict:
    flat = {}
    for key, value in summary.items():
        if key == "resolved_spec":
            continue
        if isinstance(value, dict):
            _flatten(f"{key}.", value, flat)
        elif isinstance(value, list):
            flat[key] = json.dumps(value)
        else:
            flat[key] = value
    return flat


def merge_run_summaries(arm_dir) -> Path:
    """Concatenate <arm_dir>/*/run_summary.json into <arm_dir>/runs.csv."""
    arm_dir = Path(arm_dir)
    rows = []
    for path in sorted(arm_dir.glob("*/run_summary.json")):
        rows.append(flatten_summary(json.loads(path.read_text())))
    if not rows:
        raise FileNotFoundError(f"No run_summary.json under {arm_dir}")
    rows.sort(key=lambda r: (r.get("simulation_id") is None, r.get("simulation_id"), r.get("run_dir")))
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    out = arm_dir / "runs.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(v) for k, v in row.items()})
    return out
