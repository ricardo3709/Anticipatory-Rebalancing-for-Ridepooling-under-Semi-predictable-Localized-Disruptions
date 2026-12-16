#!/usr/bin/env python3
"""Exposure table by city x scenario family x phi.

    python analysis/exposure_table.py --runs <dir> [<dir> ...] --out <file.csv>

Reads exposure.json and run_summary.json of every run directory. Exposure
depends only on the city, the series and phi, not on the fleet or the
policy: the script asserts that all runs of the same (city, family, phi,
series) report identical exposure, then averages over series. Event-level
lists (area_km2) are summarised by their mean.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import family_label  # noqa: E402  (scenario names used in the tables)

METRICS = ("node_share_mean", "node_time_share", "node_time_share_union",
           "time_share_any_active", "mean_concurrent",
           "request_share_baseline_origin", "request_share_all_origin",
           "request_share_destination_only", "demand_inflation",
           "num_events_in_window", "area_km2_mean")


def _row(exposure):
    area = exposure.get("area_km2") or []
    return {**{k: exposure.get(k) for k in METRICS if k != "area_km2_mean"},
            "area_km2_mean": (sum(area) / len(area)) if area else 0.0}


def build(dirs):
    per_series = {}
    for d in dirs:
        for path in sorted(Path(d).rglob("exposure.json")):
            s = json.loads((path.parent / "run_summary.json").read_text())
            key = (s["map_name"], family_label(s.get("scenario_family")), s.get("surge_epsilon"),
                   s.get("disruption_series_id"))
            row = _row(json.loads(path.read_text()))
            if key in per_series:
                prev = per_series[key]
                for k in METRICS:
                    a, b = prev[k], row[k]
                    same = (a == b) or (a is not None and b is not None
                                        and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12))
                    assert same, f"exposure differs across fleet/policy for {key}: {k} {a} != {b}"
            else:
                per_series[key] = row
    groups = defaultdict(list)
    for (city, family, phi, _), row in per_series.items():
        groups[(city, family, phi)].append(row)
    table = []
    for (city, family, phi), rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        rec = {"city": city, "family": family, "phi": phi, "series": len(rows)}
        for k in METRICS:
            vals = [r[k] for r in rows if r[k] is not None]
            rec[k] = (sum(vals) / len(vals)) if vals else None
        table.append(rec)
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    table = build(args.runs)
    if not table:
        raise SystemExit("no exposure.json found")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    for rec in table:
        print(", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
