#!/usr/bin/env python3
"""Calibrate kappa from realized vehicle productivity.

    python analysis/calibrate_kappa.py --runs <dir> [<dir> ...] --out calibration/

Reads run directories (run_summary.json, written by run_output.py with the
state accounting) of the calibration block B0. Both cells are runs
without events, POLICY=NONE, BASE_REBALANCER=NJO, on the B0 fleet grid:
  * walking   - the normal service (b0_<city>_sizing_base_njo)  -> kappa_normal
  * no walking - WALK_RESTRICTION_CITYWIDE: every request is served
                door to door (b0_<city>_kappa_nowalk)           -> kappa_dis

kappa is "passengers one busy vehicle serves during one wave of length
Delta_w" (SLICE_DURATION), measured over the main period (warm-up and
cool-down excluded):
    kappa = passengers picked up / (busy vehicle-seconds / Delta_w)
Passengers picked up: group sizes of the requests whose actual pick-up time
lies in the main period. Busy vehicle-seconds: summed over all vehicles and
all time steps of the main period in which the vehicle is not idle
(empty_moving + loaded + parked_commitment).

For reference each entry also carries the occupancy of the same runs
(passenger-seconds on board / loaded vehicle-seconds) as occupancy_normal /
occupancy_nowalk. It is not used by any arm: occupancy is almost the same
with and without walking, because without walking a vehicle is as full but
each passenger stays on board longer.

Writes calibration/kappa_<city>.json:
  {"city", "slice_duration",
   "fleets": {"<fleet>": {"kappa_normal", "kappa_dis",
                          "occupancy_normal", "occupancy_nowalk",
                          "runs": {...}}}}
Arms read it through the run spec key KAPPA_CALIBRATION_FILE (the
platform picks the entry of its own fleet size; a missing fleet is an error).

The calibration runs on the B0 fleet grid, before the fleets of B1-B6 are
known. With --fleets-file calibration/fleets_<city>.json (written by
analysis/fleet_sizing.py, run first) the recommended fleets that are not on
the grid get an entry linearly interpolated in the fleet size between the two
neighbouring calibrated fleets (clamped to the nearest end outside the grid),
marked "interpolated_from": [f0, f1].
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

NON_IDLE = ("empty_moving", "loaded", "parked_commitment")
CELL_KEY = {"walk": ("kappa_normal", "occupancy_normal"),
            "nowalk": ("kappa_dis", "occupancy_nowalk")}


def _cell(summary):
    spec = summary.get("resolved_spec", {})
    if spec.get("POLICY") != "NONE" or summary.get("num_events", 0) != 0:
        return None
    if spec.get("BASE_REBALANCER", "NJO") != "NJO":
        return None
    return "nowalk" if bool(spec.get("WALK_RESTRICTION_CITYWIDE", False)) else "walk"


def _main_seconds(summary, states):
    secs = summary.get("seconds_by_state_phase", {})
    return sum(float(secs.get(f"main.{s}_{z}", 0.0)) for s in states for z in ("in", "out"))


def measure(summary):
    slice_s = float(summary.get("resolved_spec", {}).get("SLICE_DURATION", 600.0))
    pax_s = sum(float(summary.get("pax_seconds_phase", {}).get(f"main.{z}", 0.0)) for z in ("in", "out"))
    loaded_s = _main_seconds(summary, ("loaded",))
    non_idle_s = _main_seconds(summary, NON_IDLE)
    pick = summary["pickups_main_period"]
    pax = pick["in"]["pax"] + pick["out"]["pax"]
    return {"slice_duration": slice_s, "pax_seconds": pax_s, "loaded_s": loaded_s,
            "pax_picked_up": pax, "non_idle_s": non_idle_s,
            "occupancy": pax_s / loaded_s if loaded_s > 0 else None,
            "productivity": pax / (non_idle_s / slice_s) if non_idle_s > 0 else None}


def calibrate(dirs):
    per_city = defaultdict(lambda: defaultdict(lambda: {"walk": [], "nowalk": []}))
    for d in dirs:
        for path in sorted(Path(d).rglob("run_summary.json")):
            s = json.loads(path.read_text())
            cell = _cell(s)
            if cell is None:
                continue
            per_city[s["map_name"]][int(s["fleet_size"])][cell].append(
                {"run": str(path.parent), **measure(s)})
    out = {}
    for city, fleets in per_city.items():
        rec = {"city": city, "fleets": {}}
        for fleet, cells in sorted(fleets.items()):
            entry = {"runs": cells}
            rows_any = cells["walk"] or cells["nowalk"]
            slice_s = rows_any[0]["slice_duration"]
            for cell, (kappa_key, occ_key) in CELL_KEY.items():
                rows = cells[cell]
                if not rows:
                    continue
                loaded = sum(r["loaded_s"] for r in rows)
                non_idle = sum(r["non_idle_s"] for r in rows)
                entry[kappa_key] = (sum(r["pax_picked_up"] for r in rows) / (non_idle / slice_s)
                                    if non_idle else None)
                entry[occ_key] = sum(r["pax_seconds"] for r in rows) / loaded if loaded else None
            rec["slice_duration"] = slice_s
            rec["fleets"][str(fleet)] = entry
        out[city] = rec
    return out


def add_interpolated(rec, fleets):
    """Add linearly interpolated kappa entries for `fleets` missing from rec."""
    have = sorted(int(f) for f, e in rec["fleets"].items()
                  if e.get("kappa_dis") is not None and e.get("kappa_normal") is not None)
    if not have:
        return rec
    for f in sorted(set(int(x) for x in fleets)):
        if str(f) in rec["fleets"]:
            continue
        lo = max([g for g in have if g <= f], default=have[0])
        hi = min([g for g in have if g >= f], default=have[-1])
        w = 0.0 if hi == lo else (f - lo) / (hi - lo)
        entry = {"interpolated_from": [lo, hi]}
        for k in ("kappa_dis", "kappa_normal"):
            a, b = rec["fleets"][str(lo)][k], rec["fleets"][str(hi)][k]
            entry[k] = a + w * (b - a)
        rec["fleets"][str(f)] = entry
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fleets-file", nargs="*", default=[],
                    help="fleets_<city>.json files whose recommended fleets get interpolated entries")
    args = ap.parse_args(argv)
    result = calibrate(args.runs)
    for ff in args.fleets_file:
        fr = json.loads(Path(ff).read_text())
        if fr["city"] in result:
            add_interpolated(result[fr["city"]],
                             [fr["recommended"][k]["fleet"] for k in ("main_low_rej", "main_mid_rej", "stress")])
    if not result:
        raise SystemExit("no calibration runs (no events, POLICY=NONE, BASE_REBALANCER=NJO) found")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Measured: passengers picked up per busy vehicle per wave, main period; "
          f"in brackets the occupancy (passengers per loaded vehicle).")
    for city, rec in result.items():
        path = out / f"kappa_{city.lower()}.json"
        path.write_text(json.dumps(rec, indent=2, sort_keys=True))
        for fleet, e in sorted(rec["fleets"].items(), key=lambda kv: int(kv[0])):
            def fmt(k, pk):
                v = e.get(k)
                if v is None:
                    return "n/a"
                occ = e.get(pk)
                return f"{v:.3f}" + (f" [{occ:.3f}]" if occ is not None else "")
            note = f"  (interpolated from {e['interpolated_from']})" if "interpolated_from" in e else ""
            print(f"{city} fleet {fleet}: kappa_normal={fmt('kappa_normal', 'occupancy_normal')}, "
                  f"kappa_dis={fmt('kappa_dis', 'occupancy_nowalk')}{note}")
        print(f"wrote {path}")

if __name__ == "__main__":
    main()
