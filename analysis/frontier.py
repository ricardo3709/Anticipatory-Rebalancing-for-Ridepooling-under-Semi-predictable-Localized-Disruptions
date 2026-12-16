#!/usr/bin/env python3
"""DP-OB aggressiveness frontier.

    python analysis/frontier.py --runs <dir> [<dir> ...] --out <dir>

Each --runs directory is searched recursively for run_summary.json files
(one per run, written by src/simulator/run_output.py). Runs are grouped into
regimes (map, scenario family, fleet, phi) and points (policy, theta = REQUIREMENT_SCALE, plus
any other swept key given with --point-keys). For every point the script
reports request-pooled rejection rates over evaluated requests (overall,
disrupted-origin, non-disrupted-origin) and mean anticipatory dispatches.

Outputs in --out:
  frontier.csv      one row per (regime, policy, point)
  best_vs_best.csv  per regime: each policy's best point (lowest overall
                    rejection) and the paired OB - DP difference at
                    best-vs-best over matched (series, repeat) units, with a
                    percentile bootstrap 95% CI (10,000 resamples, seed 0;
                    a single unit gives a degenerate interval)
  frontier.png      two panels per regime: disrupted vs non-disrupted
                    rejection, and dispatches vs overall rejection; one
                    curve per policy, points ordered by theta.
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
from aggregate import family_label  # noqa: E402  (scenario names used in the tables)


def _load(dirs):
    runs = []
    for d in dirs:
        for path in sorted(Path(d).rglob("run_summary.json")):
            s = json.loads(path.read_text())
            spec = s.get("resolved_spec", {})
            g = s.get("group_counts", {})
            dis = g.get("disrupted_origin", {"requests": 0, "rejected": 0})
            non = g.get("non_disrupted_origin", {"requests": 0, "rejected": 0})
            runs.append({
                "map": s.get("map_name"), "family": family_label(s.get("scenario_family")),
                "fleet": s.get("fleet_size"),
                "phi": s.get("surge_epsilon"),
                "policy": spec.get("POLICY"),
                "theta": float(spec.get("REQUIREMENT_SCALE", 1.0)),
                "spec": spec,
                "unit": (s.get("disruption_series_id"), s.get("repeat_id")),
                "evaluated": s.get("evaluated_requests", 0),
                "rejected": s.get("evaluated_rejected", 0),
                "dis_req": dis["requests"], "dis_rej": dis["rejected"],
                "non_req": non["requests"], "non_rej": non["rejected"],
                "dispatches": s.get("num_anticipatory_dispatches", 0),
                "path": str(path.parent),
            })
    return runs


def _rate(num, den):
    return num / den if den else float("nan")


def _bootstrap_ci(diffs, n=10_000, seed=0):
    diffs = np.asarray(diffs, dtype=float)
    if len(diffs) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, len(diffs), size=(n, len(diffs)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def build(runs, point_keys):
    points = defaultdict(list)
    for r in runs:
        extra = tuple(r["spec"].get(k) for k in point_keys)
        points[((r["map"], r["family"], r["fleet"], r["phi"]), r["policy"], r["theta"], extra)].append(r)
    rows = []
    for (regime, policy, theta, extra), rs in sorted(points.items(), key=lambda kv: str(kv[0])):
        row = {
            "map": regime[0], "family": regime[1], "fleet": regime[2], "phi": regime[3],
            "policy": policy, "theta": theta,
            **{k: v for k, v in zip(point_keys, extra)},
            "runs": len(rs),
            "evaluated": sum(r["evaluated"] for r in rs),
            "overall_rej": _rate(sum(r["rejected"] for r in rs), sum(r["evaluated"] for r in rs)),
            "disrupted_rej": _rate(sum(r["dis_rej"] for r in rs), sum(r["dis_req"] for r in rs)),
            "non_disrupted_rej": _rate(sum(r["non_rej"] for r in rs), sum(r["non_req"] for r in rs)),
            "mean_dispatches": float(np.mean([r["dispatches"] for r in rs])),
        }
        rows.append((row, rs))
    return rows


def best_vs_best(rows):
    by_regime = defaultdict(list)
    for row, rs in rows:
        by_regime[(row["map"], row["family"], row["fleet"], row["phi"])].append((row, rs))
    out = []
    for regime, items in sorted(by_regime.items(), key=lambda kv: str(kv[0])):
        best = {}
        for row, rs in items:
            p = row["policy"]
            if p not in best or row["overall_rej"] < best[p][0]["overall_rej"]:
                best[p] = (row, rs)
        rec = {"map": regime[0], "family": regime[1], "fleet": regime[2], "phi": regime[3]}
        for p, (row, _) in best.items():
            rec[f"{p}_best_theta"] = row["theta"]
            rec[f"{p}_best_overall_rej"] = row["overall_rej"]
        if "OB" in best and "DP" in best:
            ob = {r["unit"]: _rate(r["rejected"], r["evaluated"]) for r in best["OB"][1]}
            dp = {r["unit"]: _rate(r["rejected"], r["evaluated"]) for r in best["DP"][1]}
            units = sorted(set(ob) & set(dp), key=str)
            diffs = [100.0 * (ob[u] - dp[u]) for u in units]
            lo, hi = _bootstrap_ci(diffs)
            rec.update({"paired_units": len(units),
                        "OB_minus_DP_pp": float(np.mean(diffs)) if diffs else float("nan"),
                        "ci95_lo_pp": lo, "ci95_hi_pp": hi})
        out.append(rec)
    return out


def _write_csv(path, records):
    cols = []
    for r in records:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    regimes = sorted({(r["map"], r["family"], r["fleet"], r["phi"]) for r, _ in rows}, key=str)
    fig, axes = plt.subplots(len(regimes), 2, figsize=(10, 4 * len(regimes)), squeeze=False)
    for i, regime in enumerate(regimes):
        sel = [r for r, _ in rows if (r["map"], r["family"], r["fleet"], r["phi"]) == regime]
        for policy in sorted({r["policy"] for r in sel}, key=str):
            pts = sorted([r for r in sel if r["policy"] == policy], key=lambda r: r["theta"])
            x1 = [100 * r["disrupted_rej"] for r in pts]
            y1 = [100 * r["non_disrupted_rej"] for r in pts]
            x2 = [r["mean_dispatches"] for r in pts]
            y2 = [100 * r["overall_rej"] for r in pts]
            axes[i][0].plot(x1, y1, marker="o", label=policy)
            axes[i][1].plot(x2, y2, marker="o", label=policy)
            for r, a, b in zip(pts, x1, y1):
                axes[i][0].annotate(f"θ={r['theta']:g}", (a, b), fontsize=7)
        axes[i][0].set_xlabel("disrupted-origin rejection (%)")
        axes[i][0].set_ylabel("non-disrupted-origin rejection (%)")
        axes[i][1].set_xlabel("anticipatory dispatches per run")
        axes[i][1].set_ylabel("overall rejection (%)")
        axes[i][0].set_title(f"{regime[0]}, {regime[1]}, fleet {regime[2]}, φ={regime[3]}")
        axes[i][0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--point-keys", nargs="*", default=[],
                    help="extra spec keys that distinguish frontier points")
    args = ap.parse_args(argv)
    runs = _load(args.runs)
    if not runs:
        raise SystemExit("no run_summary.json found")
    rows = build(runs, args.point_keys)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "frontier.csv", [r for r, _ in rows])
    _write_csv(out / "best_vs_best.csv", best_vs_best(rows))
    plot(rows, out / "frontier.png")
    print(f"{len(runs)} runs, {len(rows)} points -> {out}")


if __name__ == "__main__":
    main()
