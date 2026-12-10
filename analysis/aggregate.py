#!/usr/bin/env python3
"""One row per run, and request-pooled rates per regime.

    python analysis/aggregate.py --results <runs dir> --out <dir>

Reads every <arm>/<run>/run_summary.json under --results (and the run's
requests.csv.gz for the served user cost) and writes
  runs.csv     one row per run: identifiers, regime key, request counts by
               outcome and group, distance by vehicle state, user cost,
               dispatches, solve-time and timing fields
  pooled.csv   per regime and arm: request-pooled rates (sum rejected / sum
               evaluated) overall and per group, with the request counts,
               plus the unweighted mean of run rates for reference

Regime key: city, scenario family, fleet, phi, walking restriction, run
length and the policy parameters of the arm ("variant": theta, kappa,
W_dis, slice, q, floor, lookahead, forecast-error level, phi mode). Policies
without forecasts (A0, A1, A2) carry variant "-" and are the reference for
every variant of the same base regime. Replication unit: (day, series,
repeat); day is a constant column.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Scenario names used in every table and figure. The run outputs, arm ids and
# series folders keep the generator's family key: key CURRENT is the stress
# scenario, and LOCALIZED is the main scenario.
FAMILY_LABELS = {"CURRENT": "STRESS"}


def family_label(family):
    """Name of a scenario family in the tables (the generator key if not renamed)."""
    return FAMILY_LABELS.get(family, family)


GROUPS = ("disrupted_origin", "non_disrupted_origin", "baseline", "surge",
          "zone_origin", "zone_destination_only", "zone_both", "zone_none")
VARIANT_KEYS = ("REQUIREMENT_SCALE", "OVERALL_BALANCE_W_DIS",
                "SLICE_DURATION", "OVERALL_BALANCE_NONDISRUPTION_K", "COVERAGE_FLOOR",
                "LOOKAHEAD_WINDOW", "DEMAND_FORECAST_MODE", "PHI_FACTOR")
VARIANT_DEFAULTS = {"REQUIREMENT_SCALE": 1.0, "OVERALL_BALANCE_W_DIS": 1.0, "SLICE_DURATION": 600,
                    "OVERALL_BALANCE_NONDISRUPTION_K": 32, "COVERAGE_FLOOR": True,
                    "LOOKAHEAD_WINDOW": 1800, "DEMAND_FORECAST_MODE": "KNOWN_PHI", "PHI_FACTOR": 1.0}
FORECAST_POLICIES = ("FH", "DP", "OB")


def ladder_label(policy, base, working):
    """Ladder arm of a run from its POLICY / base / eligibility."""
    if policy == "NONE":
        return "A1" if base == "NJO" else "A0"
    if policy == "REACTIVE":
        return "A2"
    first = {"FH": 3, "DP": 5, "OB": 7}.get(policy)
    if first is None:
        return policy
    label = f"A{first + (1 if working else 0)}"
    return label if base == "NJO" else f"{label}_nobase"


def _fe_level(spec, summary):
    fe = summary.get("forecast_error") or spec.get("FORECAST_ERROR") or {}
    if fe.get("level_id"):
        return str(fe["level_id"])
    ds = fe.get("ds_max_m", spec.get("DISRUPTION_FORECAST_DS_MAX"))
    dt = fe.get("dt_std_s", spec.get("DISRUPTION_FORECAST_DT_STD"))
    extra = [k for k in ("radius_factor_logsd", "duration_factor_logsd", "p_miss",
                         "false_alarm_rate_per_h") if float(fe.get(k, 0) or 0) > 0]
    if not extra and float(ds or 0) == 0 and float(dt or 0) == 0:
        return "PF"
    return f"ds{float(ds or 0):g}_dt{float(dt or 0):g}" + "".join(f"_{k}{float(fe[k]):g}" for k in extra)


def variant_of(spec, summary, policy):
    if policy not in FORECAST_POLICIES:
        return "-"
    parts = []
    for k in VARIANT_KEYS:
        v = spec.get(k)
        if v is None or v == VARIANT_DEFAULTS.get(k, object()):
            continue
        parts.append(f"{k}={v}")
    if not spec.get("KAPPA_CALIBRATION_FILE"):
        # explicit kappa (b5 kappa variants, overrides)
        parts.append(f"kappa={summary.get('kappa_dis'):g}/{summary.get('kappa_normal'):g}")
    lvl = _fe_level(spec, summary)
    if lvl != "PF":
        parts.append(f"FE={lvl}")
    return ";".join(parts) if parts else "default"


def served_user_cost(requests_path):
    """(sum of user_cost, count) over evaluated served requests (requests.csv.gz).
    """
    total, n = 0.0, 0
    for name in (requests_path, requests_path.with_name("requests_public.csv.gz")):
        if name.exists():
            with gzip.open(name, "rt", newline="") as fh:
                for r in csv.DictReader(fh):
                    if r.get("evaluated") == "1" and r.get("outcome") == "SERVED" and r.get("user_cost"):
                        total += float(r["user_cost"])
                        n += 1
            return total, n
    return float("nan"), 0


def run_row(path):
    s = json.loads(path.read_text())
    spec = s.get("resolved_spec", {})
    policy = spec.get("POLICY")
    base = spec.get("BASE_REBALANCER")
    working = bool(spec.get("ANTICIPATORY_INCLUDE_WORKING_VEHICLES", True))
    uc, n_uc = served_user_cost(path.parent / "requests.csv.gz")
    dist = s.get("dist_by_state_km", {})
    picked = s.get("pickups_after_warmup", {})
    row = {
        "run_path": str(path.parent), "arm_id": s.get("arm_id"), "city": s.get("map_name"),
        "family": family_label(s.get("scenario_family")), "fleet": s.get("fleet_size"), "phi": s.get("surge_epsilon"),
        "walk_restriction": bool(spec.get("WALK_RESTRICTION", True)),
        "run_length": f"{spec.get('WARMUP_DURATION')}/{spec.get('SIMULATION_DURATION')}/{spec.get('COOLDOWN_DURATION')}",
        "policy": policy, "base": base, "working": working,
        "arm": ladder_label(policy, base, working),
        "variant": variant_of(spec, s, policy), "fe_level": _fe_level(spec, s),
        "day": s.get("test_day"), "series": s.get("disruption_series_id"), "repeat": s.get("repeat_id"),
        "evaluated": s.get("evaluated_requests", 0), "rejected": s.get("evaluated_rejected", 0),
        "served": s.get("evaluated_served", 0), "unfinished": s.get("evaluated_unfinished", 0),
        "not_dispatched": s.get("evaluated_not_dispatched", 0),
        "served_user_cost_sum": uc, "served_user_cost_n": n_uc,
        "dispatches": s.get("num_anticipatory_dispatches", 0),
        "vkt_total_km": s.get("total_vkt_km"),
        "vkt_loaded_km": dist.get("loaded", 0.0),
        "vkt_empty_km": dist.get("empty_to_pickup", 0.0),
        "vkt_reposition_km": dist.get("rebalance_anticipatory", 0.0) + dist.get("rebalance_base", 0.0),
        "served_after_warmup": sum(v.get("requests", 0) for v in picked.values()),
        "avg_occupancy": s.get("avg_occupancy"),
        "kappa_dis": s.get("kappa_dis"), "kappa_normal": s.get("kappa_normal"),
        "num_events": s.get("num_events"), "num_forecasts": s.get("num_forecasts"),
        "num_false_alarms": s.get("num_false_alarms"), "num_missed_events": s.get("num_missed_events"),
        "tiebreak_time_limit_hits": s.get("tiebreak_time_limit_hits"),
        "slow_solve_epochs_over_60s": s.get("slow_solve_epochs_over_60s"),
        "max_epoch_solve_s": s.get("max_epoch_solve_s"),
        "wall_time_s": s.get("wall_time_s"), "worker_peak_rss_mb": s.get("worker_peak_rss_mb"),
    }
    g = s.get("group_counts", {})
    for grp in GROUPS:
        c = g.get(grp, {})
        row[f"{grp}_requests"] = c.get("requests", 0)
        row[f"{grp}_rejected"] = c.get("rejected", 0)
        row[f"{grp}_served"] = c.get("served", 0)
    return row


def find_summaries(results):
    """run_summary.json files under `results` (symbolic links followed)."""
    import os
    found = []
    for root, _, files in os.walk(results, followlinks=True):
        if "run_summary.json" in files:
            found.append(Path(root) / "run_summary.json")
    return sorted(found)


def load_runs(results, arm_glob=None):
    """Runs under `results`; arm_glob (fnmatch on ARM_ID, several separated by
    commas) restricts to some arms, e.g. "b1_*,b2_*"."""
    import fnmatch
    rows = [run_row(p) for p in find_summaries(results)]
    if arm_glob:
        pats = [g.strip() for g in arm_glob.split(",") if g.strip()]
        rows = [r for r in rows if any(fnmatch.fnmatch(str(r["arm_id"]), g) for g in pats)]
    if not rows:
        raise SystemExit(f"no run_summary.json under {results}")
    df = pd.DataFrame(rows)
    df["unit"] = (df["day"].astype(str) + "/" + df["series"].astype(str) + "/" + df["repeat"].astype(str))
    # The same configuration can sit in two arm directories (e.g. a b3 cell
    # equal to a b1 case, or a re-run): it is counted once.
    dup = df.duplicated(REGIME + ["arm", "variant", "unit"], keep="first")
    if dup.any():
        print(f"[aggregate] {int(dup.sum())} duplicate runs of the same regime/arm/variant/unit "
              f"dropped (first kept): {sorted(df.loc[dup, 'arm_id'].unique())}")
    df["duplicate_of_earlier"] = dup
    return df[~dup].reset_index(drop=True)


REGIME = ["city", "family", "fleet", "phi", "walk_restriction", "run_length"]


def rate(num, den):
    return num / den if den else float("nan")


def pooled(df):
    out = []
    for key, g in df.groupby(REGIME + ["arm", "variant"], dropna=False, sort=True):
        rec = dict(zip(REGIME + ["arm", "variant"], key))
        rec["runs"] = len(g)
        rec["units"] = g["unit"].nunique()
        rec["evaluated"] = int(g["evaluated"].sum())
        rec["rejected"] = int(g["rejected"].sum())
        rec["rej_overall"] = rate(rec["rejected"], rec["evaluated"])
        rec["rej_overall_mean_of_runs"] = float(np.mean(g["rejected"] / g["evaluated"].replace(0, np.nan)))
        for grp in GROUPS:
            n, r = int(g[f"{grp}_requests"].sum()), int(g[f"{grp}_rejected"].sum())
            rec[f"{grp}_requests"], rec[f"{grp}_rejected"] = n, r
            rec[f"rej_{grp}"] = rate(r, n)
        rec["unfinished"] = int(g["unfinished"].sum())
        rec["mean_dispatches"] = float(g["dispatches"].mean())
        out.append(rec)
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm-glob", help="only arms whose ARM_ID matches (comma-separated fnmatch patterns)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_runs(args.results, args.arm_glob)
    df.to_csv(out / "runs.csv", index=False)
    pooled(df).to_csv(out / "pooled.csv", index=False)
    print(f"{len(df)} runs -> {out / 'runs.csv'}, {out / 'pooled.csv'}")


if __name__ == "__main__":
    main()
