#!/usr/bin/env python3
"""DP matched to OB's dispatch count (block B7).

    python analysis/matched_dp.py --runs <dir> [<dir> ...] --out <dir>

The --runs directories are searched recursively for run_summary.json. Three
kinds of run are used, all with working vehicles, the walking restriction and
a perfect forecast:

  DP original  POLICY DP, arm id not starting with "b7" (requirement scale 1)
  OB           POLICY OB (requirement scale 1)
  DP scaled    POLICY DP, arm id starting with "b7" (blocks B7 and B7b)

For every regime (city, scenario, fleet, phi) the script takes, among the DP
scales that were run (the B7 scales and the original scale 1), the one whose
mean anticipatory dispatches per run is closest to OB's. That arm is
"DP matched". Nothing is interpolated.

Outputs in --out:
  matched_dp_points.csv  one row per regime and DP scale: dispatches, ratio to
                         OB, rejection rates
  matched_dp.csv         one row per regime: the three arms side by side and
                         the paired differences over the disruption series
                         (percentage points; percentile bootstrap 95% interval,
                         Wilcoxon signed-rank p)
  matched_dp_summary.csv counts per city and scenario

A regime whose matched dispatch count is more than --tolerance (default 0.10)
away from OB's is flagged match_ok = 0 and left out of the summary counts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import family_label  # noqa: E402
from paired import bootstrap_ci, wilcoxon_p  # noqa: E402

METRICS = ("overall", "disrupted", "non_disrupted")


def load(dirs):
    runs = []
    for d in dirs:
        for path in sorted(Path(d).rglob("run_summary.json")):
            s = json.loads(path.read_text())
            spec = s.get("resolved_spec", {})
            policy = spec.get("POLICY")
            if policy not in ("DP", "OB"):
                continue
            if not spec.get("ANTICIPATORY_INCLUDE_WORKING_VEHICLES", True):
                continue
            if not spec.get("WALK_RESTRICTION", True):
                continue
            if (spec.get("FORECAST_ERROR") or {}).get("level_id", "PF") != "PF":
                continue
            arm_id = str(s.get("arm_id") or "")
            g = s.get("group_counts", {})
            dis = g.get("disrupted_origin", {})
            non = g.get("non_disrupted_origin", {})
            ev = s.get("evaluated_requests", 0)
            runs.append({
                "regime": (s.get("map_name"), family_label(s.get("scenario_family")),
                           s.get("fleet_size"), s.get("surge_epsilon")),
                "policy": policy, "b7": arm_id.startswith("b7"), "arm_id": arm_id,
                "theta": float(spec.get("REQUIREMENT_SCALE", 1.0)),
                "unit": (s.get("test_day"), s.get("disruption_series_id"), s.get("repeat_id")),
                "dispatches": s.get("num_anticipatory_dispatches", 0),
                "evaluated": ev, "rejected": s.get("evaluated_rejected", 0),
                "dis_req": dis.get("requests", 0), "dis_rej": dis.get("rejected", 0),
                "non_req": non.get("requests", 0), "non_rej": non.get("rejected", 0),
                "vkt": float(s.get("total_vkt_km") or "nan"),
            })
    return runs


def _pct(num, den):
    return 100.0 * num / den if den else float("nan")


def _unit_rates(r):
    return {"overall": _pct(r["rejected"], r["evaluated"]),
            "disrupted": _pct(r["dis_rej"], r["dis_req"]),
            "non_disrupted": _pct(r["non_rej"], r["non_req"]),
            "vkt": r["vkt"]}


def _pooled(rs):
    return {"runs": len(rs),
            "dispatches": float(np.mean([r["dispatches"] for r in rs])),
            "overall": _pct(sum(r["rejected"] for r in rs), sum(r["evaluated"] for r in rs)),
            "disrupted": _pct(sum(r["dis_rej"] for r in rs), sum(r["dis_req"] for r in rs)),
            "non_disrupted": _pct(sum(r["non_rej"] for r in rs), sum(r["non_req"] for r in rs)),
            "vkt": float(np.mean([r["vkt"] for r in rs]))}


def _paired(a_runs, b_runs, key):
    """Mean of a - b over common units, interval, p-value, number of units."""
    a = {r["unit"]: _unit_rates(r)[key] for r in a_runs}
    b = {r["unit"]: _unit_rates(r)[key] for r in b_runs}
    units = sorted(set(a) & set(b), key=str)
    d = [a[u] - b[u] for u in units]
    if not d:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0
    lo, hi = bootstrap_ci(d)
    return float(np.mean(d)), lo, hi, wilcoxon_p(d), len(d)


def build(runs, tolerance=0.10):
    by = defaultdict(lambda: {"OB": [], "DP": defaultdict(list)})
    for r in runs:
        if r["policy"] == "OB":
            if not r["b7"] and r["theta"] == 1.0:
                by[r["regime"]]["OB"].append(r)
        elif r["b7"] or r["theta"] == 1.0:
            by[r["regime"]]["DP"][(r["theta"], r["b7"])].append(r)
    points, rows = [], []
    for regime, d in sorted(by.items(), key=lambda kv: str(kv[0])):
        ob_runs = d["OB"]
        orig = [rs for (theta, b7), rs in d["DP"].items() if not b7 and theta == 1.0]
        if not ob_runs or not orig or not any(b7 for (_, b7) in d["DP"]):
            continue
        orig_runs = orig[0]
        ob, dp0 = _pooled(ob_runs), _pooled(orig_runs)
        head = dict(zip(("city", "scenario", "fleet", "phi"), regime))
        best = None
        for (theta, b7), rs in sorted(d["DP"].items()):
            p = _pooled(rs)
            ratio = p["dispatches"] / ob["dispatches"] if ob["dispatches"] else float("nan")
            points.append({**head, "theta": theta, "block": "B7" if b7 else "original",
                           "runs": p["runs"], "dp_dispatches": p["dispatches"],
                           "ob_dispatches": ob["dispatches"], "dp_over_ob": ratio,
                           "overall_rej": p["overall"], "disrupted_rej": p["disrupted"],
                           "non_disrupted_rej": p["non_disrupted"], "vkt_km": p["vkt"]})
            gap = abs(ratio - 1.0)
            if best is None or gap < best[0]:
                best = (gap, theta, rs, p)
        gap, theta, m_runs, dpm = best
        row = {**head, "ob_dispatches": ob["dispatches"], "dp_dispatches": dp0["dispatches"],
               "matched_theta": theta, "matched_dispatches": dpm["dispatches"],
               "matched_over_ob": dpm["dispatches"] / ob["dispatches"],
               "match_ok": int(gap <= tolerance)}
        for k in METRICS + ("vkt",):
            row[f"dp_{k}"] = dp0[k]
            row[f"dpm_{k}"] = dpm[k]
            row[f"ob_{k}"] = ob[k]
        for label, a, b in (("ob_minus_dpm", ob_runs, m_runs),
                            ("dpm_minus_dp", m_runs, orig_runs),
                            ("ob_minus_dp", ob_runs, orig_runs)):
            for k in METRICS + ("vkt",):
                mean, lo, hi, p, n = _paired(a, b, k)
                row.update({f"{label}_{k}": mean, f"{label}_{k}_lo": lo,
                            f"{label}_{k}_hi": hi, f"{label}_{k}_p": p})
            row[f"{label}_units"] = n
        rows.append(row)
    return points, rows


def summarize(rows):
    out = []
    groups = defaultdict(list)
    for r in rows:
        groups[(r["city"], r["scenario"])].append(r)
    for (city, scen), rs in sorted(groups.items()):
        ok = [r for r in rs if r["match_ok"]]
        rec = {"city": city, "scenario": scen, "regimes": len(rs), "matched_within_tolerance": len(ok)}
        for label in ("ob_minus_dpm", "dpm_minus_dp", "ob_minus_dp"):
            for k in METRICS:
                lower = sum(1 for r in ok if r[f"{label}_{k}_hi"] < 0)
                higher = sum(1 for r in ok if r[f"{label}_{k}_lo"] > 0)
                rec[f"{label}_{k}_sig_lower"] = lower
                rec[f"{label}_{k}_sig_higher"] = higher
                rec[f"{label}_{k}_ns"] = len(ok) - lower - higher
                vals = [r[f"{label}_{k}"] for r in ok]
                rec[f"{label}_{k}_min"] = min(vals) if vals else float("nan")
                rec[f"{label}_{k}_max"] = max(vals) if vals else float("nan")
        out.append(rec)
    return out


def write_csv(path, records):
    cols = []
    for r in records:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in records:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tolerance", type=float, default=0.10)
    args = ap.parse_args(argv)
    points, rows = build(load(args.runs), args.tolerance)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "matched_dp_points.csv", points)
    write_csv(out / "matched_dp.csv", rows)
    write_csv(out / "matched_dp_summary.csv", summarize(rows))
    ok = sum(r["match_ok"] for r in rows)
    print(f"{len(rows)} regimes; {ok} matched within {args.tolerance:.0%} of OB's dispatches -> {out}")


if __name__ == "__main__":
    main()
