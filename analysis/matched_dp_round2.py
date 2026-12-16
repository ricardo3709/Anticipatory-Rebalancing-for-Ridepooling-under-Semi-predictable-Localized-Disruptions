#!/usr/bin/env python3
"""Scales of the second sweep of DP matched to OB's dispatch count (block B7b).

    python analysis/matched_dp_round2.py --points <matched_dp_points.csv> --out <dp_matched_round2.json>
        [--tolerance 0.05] [--first-round <dp_matched_guess.json>]

Input: matched_dp_points.csv of analysis/matched_dp.py after block B7 (one row
per regime and tested requirement scale, with the mean dispatches per run of
DP at that scale and of OB). With --first-round, only the scales of the first
sweep (guess x factors of that file) and the original scale 1 are used; this
gives the scales of the second sweep from a table that already holds its
results, such as tables/all/matched_dp_points.csv.

A regime whose closest tested scale is within --tolerance of OB's dispatch
count needs no second sweep. For the others:

  between  OB's count lies between the counts of two neighbouring tested
           scales: three scales, 0.93, 1 and 1.07 times the linear
           interpolation between the two.
  below    OB's count is below the count of the lowest tested scale: scales
           geometrically spaced from 0.87 times the lower to 1.15 times the
           higher of two extrapolations from the two lowest tested scales
           (proportional, and log-log with a slope of at least 0.4), and not
           above 0.97 times the lowest tested scale. Their number is one more
           than the number of 10% steps in that range, at least three and at
           most eight.

A regime where OB dispatches more than DP at every tested scale is reported
and gets no scales (the requirement would have to be scaled up).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

BETWEEN = (0.93, 1.0, 1.07)
LOW, HIGH, CAP = 0.87, 1.15, 0.97
MIN_SLOPE = 0.4
STEP = 1.1
N_MIN, N_MAX = 3, 8


def read_points(path, first_round=None):
    keep = None
    if first_round:
        rec = json.loads(Path(first_round).read_text())
        keep = defaultdict(set)
        for r in rec["regimes"]:
            fam = "STRESS" if r["family"] == "CURRENT" else r["family"]
            for fac in rec.get("factors", (0.8, 1.0, 1.25)):
                keep[(r["city"], fam, int(r["fleet"]), float(r["phi"]))].add(round(r["guess"] * fac, 3))
    regimes = defaultdict(lambda: {"ob": None, "points": []})
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["city"], r["scenario"], int(float(r["fleet"])), float(r["phi"]))
            theta = float(r["theta"])
            if keep is not None and r["block"] != "original" and round(theta, 3) not in keep[key]:
                continue
            regimes[key]["ob"] = float(r["ob_dispatches"])
            regimes[key]["points"].append((theta, float(r["dp_dispatches"])))
    return regimes


def second_sweep(points, ob, tolerance):
    """(kind, scales) for one regime, or (None, []) if it is matched already."""
    points = sorted(points)
    if min(abs(d / ob - 1.0) for _, d in points) <= tolerance:
        return None, []
    for (t0, d0), (t1, d1) in zip(points, points[1:]):
        if min(d0, d1) <= ob <= max(d0, d1) and d1 != d0:
            centre = t0 + (ob - d0) / (d1 - d0) * (t1 - t0)
            return "between", [round(centre * f, 3) for f in BETWEEN]
    (t0, d0), (t1, d1) = points[0], points[1]
    if ob > max(d for _, d in points):
        return "above", []
    proportional = t0 * ob / d0
    slope = max(math.log(d1 / d0) / math.log(t1 / t0), MIN_SLOPE) if d1 > d0 else MIN_SLOPE
    loglog = t0 * (ob / d0) ** (1.0 / slope)
    lo = LOW * min(proportional, loglog)
    hi = min(HIGH * max(proportional, loglog), CAP * t0)
    n = max(N_MIN, min(N_MAX, round(math.log(hi / lo) / math.log(STEP)) + 1))
    ratio = (hi / lo) ** (1.0 / (n - 1))
    return "below", [round(lo * ratio ** i, 3) for i in range(n)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--first-round")
    args = ap.parse_args(argv)

    out, above = [], []
    regimes = read_points(args.points, args.first_round)
    for (city, scenario, fleet, phi), rec in sorted(regimes.items()):
        kind, thetas = second_sweep(rec["points"], rec["ob"], args.tolerance)
        if kind == "above":
            above.append((city, scenario, fleet, phi))
        elif kind:
            out.append({"city": city, "family": scenario, "fleet": fleet, "phi": phi,
                        "ob_dispatches": round(rec["ob"], 2), "kind": kind, "thetas": thetas})
    doc = {
        "what": f"Second sweep of DP requirement scales for the regimes not within {args.tolerance:.0%} of OB's "
                "dispatch count after block B7. 'between': three scales around the linear interpolation between "
                "the two tested scales on either side of OB's count. 'below': three to eight scales, "
                "geometrically spaced below the lowest tested scale, spanning the proportional and the log-log "
                "extrapolation from the two lowest tested scales.",
        "source": str(args.points),
        "regimes": out,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
    arms = sum(len(r["thetas"]) for r in out)
    print(f"{len(regimes)} regimes; {len(out)} need a second sweep "
          f"({sum(r['kind'] == 'between' for r in out)} between, {sum(r['kind'] == 'below' for r in out)} below); "
          f"{arms} arms, {arms * 12} runs -> {args.out}")
    for a in above:
        print("OB dispatches more than DP at every tested scale (no scales written):", *a)


if __name__ == "__main__":
    main()
