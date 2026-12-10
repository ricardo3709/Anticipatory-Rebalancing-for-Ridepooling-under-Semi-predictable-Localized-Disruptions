#!/usr/bin/env python3
"""Fleet sizes from undisrupted service levels.

    python analysis/fleet_sizing.py --runs <dir> [<dir> ...] --out calibration/

Uses the block-B0 runs with POLICY=NONE and no events (scenario family
NO_EVENTS), for each base rebalancer (NONE, NJO) separately. Rejection is the
rate over evaluated requests, pooled over the runs of a fleet. Rejection
is interpolated linearly between tested fleets (it is assumed to decrease
with fleet size; a violation is reported) to find

  main_low_rej  smallest fleet with rejection <= 5 %
  main_mid_rej  smallest fleet with rejection <= 10 %
  stress        fleet with rejection ~ 25 %; clipped to the tested range
                and flagged

each rounded up to the next 100 vehicles. Writes calibration/fleets_<city>.json
with the tested points and the choices per base rebalancer; the benchmark
(NJO) choice is reported as "recommended".
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

TARGETS = {"main_low_rej": 0.05, "main_mid_rej": 0.10, "stress": 0.25}


def _load(dirs):
    pts = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for d in dirs:
        for path in sorted(Path(d).rglob("run_summary.json")):
            s = json.loads(path.read_text())
            spec = s.get("resolved_spec", {})
            if spec.get("POLICY") != "NONE" or s.get("num_events", 0) != 0:
                continue
            key = (s["map_name"], spec.get("BASE_REBALANCER", "NJO"))
            acc = pts[key][int(s["fleet_size"])]
            acc[0] += int(s["evaluated_rejected"])
            acc[1] += int(s["evaluated_requests"])
    return pts


def fleet_for(points, target):
    """Smallest fleet whose interpolated rejection is <= target."""
    fleets = sorted(points)
    rates = [points[f] for f in fleets]
    if rates[0] <= target:
        return fleets[0], "at_or_below_smallest_tested"
    for (f0, r0), (f1, r1) in zip(zip(fleets, rates), zip(fleets[1:], rates[1:])):
        if r1 <= target < r0 or r1 <= target <= r0:
            f = f0 + (r0 - target) * (f1 - f0) / (r0 - r1) if r0 != r1 else f1
            return int(math.ceil(f / 100.0) * 100), "interpolated"
    return fleets[-1], "above_largest_tested"


def size(dirs):
    out = defaultdict(dict)
    for (city, base), by_fleet in _load(dirs).items():
        points = {f: r / n for f, (r, n) in by_fleet.items() if n}
        fleets = sorted(points)
        monotone = all(points[a] >= points[b] for a, b in zip(fleets, fleets[1:]))
        choice = {k: dict(zip(("fleet", "how"), fleet_for(points, t))) for k, t in TARGETS.items()}
        out[city][base] = {"points": {str(f): points[f] for f in fleets},
                           "monotone_decreasing": monotone, "targets": TARGETS, **choice}
    result = {}
    for city, per_base in out.items():
        result[city] = {"city": city, "by_base_rebalancer": per_base,
                        "recommended": per_base.get("NJO") or next(iter(per_base.values()))}
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    result = size(args.runs)
    if not result:
        raise SystemExit("no POLICY=NONE runs without events found")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for city, rec in result.items():
        path = out / f"fleets_{city.lower()}.json"
        path.write_text(json.dumps(rec, indent=2, sort_keys=True))
        for base, r in rec["by_base_rebalancer"].items():
            pts = ", ".join(f"{f}: {100 * v:.1f}%" for f, v in r["points"].items())
            print(f"{city} base={base}: {pts}" + ("" if r["monotone_decreasing"] else "  [NOT monotone]"))
            print("   " + ", ".join(f"{k}={r[k]['fleet']} ({r[k]['how']})" for k in TARGETS))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
