#!/usr/bin/env python3
"""Aggregates that need the per-run outputs (run on Gadi, where the runs are).

Reads Simulator_Disruption/runs/<arm>/run_details.tar (the packed per-run files) and the
per-run files kept in place, and writes small aggregate files that the figure scripts read.
No per-request row leaves this script: requests are only counted.

    python analysis/run_details.py siw     # tables/all/source_depletion.csv (+ _runs.csv)
    python analysis/run_details.py maps    # tables/all/maps/<city>.json
    python analysis/run_details.py series --city manhattan --series 11   # tables/all/maps/<city>_series.json
    python analysis/run_details.py series --city utrecht --series 8
    python analysis/run_details.py zone_ops  # tables/all/zone_ops{,_runs,_paired}.csv

"siw": shortage-inducing withdrawal share of DP (arm A6) and OB (arm A8) in the main arms of
both scenarios (blocks B1 and B2). For one run, with the rows of source_zones.csv.gz whose
kind is a non-disruption source zone,

    I = sum over decision times and zones of [Q_out - (S_exp - n_req)_+]_+
    share = I / sum of Q_out

The file's own column shortage_increment is checked against this formula. Per regime the share
is averaged over the 12 disruption series, with a 95% bootstrap interval (10,000 resamples of
the series, fixed seed).

"zone_ops": operation inside and outside the active disrupted zones (occupancy, stops, busy
vehicle time per served pickup, meeting-point saving), for the main arms of both scenarios
(b1, b2: A0, A1, A6, A8), the walking x surge arms (b3) and the fine surge grid (b8). See
cmd_zone_ops.

"maps": for one run per city (localized scenario; --phi, --fleet, --series), the disruptions
of the series (centre, radius, start, end, number of additional requests) and, for every
disruption, the disruption-aware anticipatory dispatches of DP and OB committed up to its
onset (origin, target, state of the vehicle, route on the network).
"""
import argparse
import csv
import gzip
import io
import json
import pickle
import re
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUN_RE = re.compile(r"phi(\d+)p(\d+)_fleet(\d+)_day\d+_series(\d+)_rep(\d+)$")
ARM_RE = re.compile(r"b[12]_(a6|a8)_(manhattan|utrecht)_(current|localized)$")
POLICY = {"a6": "DP", "a8": "OB"}
FAMILY = {"current": "STRESS", "localized": "LOCALIZED"}
CITY = {"manhattan": "Manhattan", "utrecht": "Utrecht"}
CITY_FILES = {
    "Manhattan": ("NYC/Manhattan_Nodes.pickle", "NYC/NYC_Manhattan_AllPathMatrix.npy"),
    "Utrecht": ("Utrecht/Utrecht_Nodes_Zone.pickle", "Utrecht/Utrecht_AllPathMatrix_NEW.npy"),
}


def parse_run(name):
    m = RUN_RE.match(name)
    if not m:
        return None
    return float(f"{m.group(1)}.{m.group(2)}"), int(m.group(3)), int(m.group(4))


def tar_rows(tar, member):
    """Rows (dicts) of one csv or csv.gz member of an open tar file."""
    raw = tar.extractfile(member).read()
    if member.name.endswith(".gz"):
        raw = gzip.decompress(raw)
    return list(csv.DictReader(io.StringIO(raw.decode())))


def bootstrap_ci(values, rng, n=10000):
    v = np.asarray(values, dtype=float)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def requests_file(run_dir):
    """The request table of a run: requests.csv.gz, or requests_public.csv.gz (Utrecht runs of
    the data deposit), which has every column read here."""
    path = Path(run_dir) / "requests.csv.gz"
    return path if path.exists() else path.with_name("requests_public.csv.gz")


def cmd_siw(args):
    runs_dir = Path(args.runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_run = []
    max_dev = 0.0
    kinds = defaultdict(int)
    for arm_dir in sorted(runs_dir.iterdir()):
        m = ARM_RE.match(arm_dir.name)
        if not m:
            continue
        policy, city, fam = POLICY[m.group(1)], CITY[m.group(2)], FAMILY[m.group(3)]
        with tarfile.open(arm_dir / "run_details.tar") as tar:
            for member in tar:
                if not member.name.endswith("/source_zones.csv.gz"):
                    continue
                key = parse_run(member.name.split("/")[-2])
                if key is None:
                    continue
                phi, fleet, series = key
                q_tot = i_tot = i_file = 0.0
                for r in tar_rows(tar, member):
                    kinds[r["kind"]] += 1
                    if r["kind"] != "non_disruption":
                        continue
                    q, s, n = float(r["Q_out"]), float(r["S_exp"]), float(r["n_req"])
                    q_tot += q
                    i_tot += max(q - max(s - n, 0.0), 0.0)
                    i_file += float(r["shortage_increment"])
                max_dev = max(max_dev, abs(i_tot - i_file))
                per_run.append(dict(city=city, family=fam, fleet=fleet, phi=phi, policy=policy,
                                    series=series, withdrawals=q_tot, shortage_inducing=i_tot,
                                    share=(i_tot / q_tot) if q_tot > 0 else ""))
        print(arm_dir.name, "done", flush=True)
    print("kinds of source zone rows:", dict(kinds))
    print("largest difference between the formula and the column shortage_increment, per run:",
          max_dev)
    per_run.sort(key=lambda r: (r["city"], r["family"], r["fleet"], r["phi"], r["policy"],
                                r["series"]))
    with open(out / "source_depletion_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_run[0]))
        w.writeheader()
        w.writerows(per_run)
    rng = np.random.default_rng(20261203)
    groups = defaultdict(list)
    for r in per_run:
        groups[(r["city"], r["family"], r["fleet"], r["phi"], r["policy"])].append(r)
    with open(out / "source_depletion.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["city", "family", "fleet", "phi", "policy", "runs", "runs_with_withdrawals",
                    "mean_withdrawals", "mean_shortage_inducing", "mean_share", "ci95_lo",
                    "ci95_hi", "pooled_share"])
        for k in sorted(groups):
            rs = groups[k]
            shares = [r["share"] for r in rs if r["share"] != ""]
            q = sum(r["withdrawals"] for r in rs)
            i = sum(r["shortage_inducing"] for r in rs)
            if shares:
                lo, hi = bootstrap_ci(shares, rng)
                stats = [float(np.mean(shares)), lo, hi]
            else:
                stats = ["", "", ""]
            w.writerow(list(k) + [len(rs), len(shares), q / len(rs), i / len(rs)] + stats
                       + [(i / q) if q > 0 else ""])
    print("wrote", out / "source_depletion.csv", "and", out / "source_depletion_runs.csv")


def route_nodes(path_matrix, origin, target, limit=100000):
    """Node sequence from origin to target; the matrix holds the next node on the way."""
    route = [origin]
    cur = origin
    while cur != target:
        cur = int(path_matrix[cur, target])
        route.append(cur)
        if len(route) > limit:
            raise ValueError(f"route {origin}->{target} does not end")
    return route


def cmd_maps(args):
    runs_dir = Path(args.runs)
    out = Path(args.out) / "maps"
    out.mkdir(parents=True, exist_ok=True)
    sim = ROOT / "Simulator_Disruption"
    for city_key, city in CITY.items():
        fleet = args.fleet
        run = (f"phi{str(args.phi).replace('.', 'p')}_fleet{fleet}_day{args.day[city]}"
               f"_series{args.series:03d}_rep0")
        nodes_file, matrix_file = CITY_FILES[city]
        with open(sim / nodes_file, "rb") as f:
            nodes = pickle.load(f)
        lonlat = {int(r.node_id): (float(r.longitude), float(r.latitude))
                  for r in nodes.itertuples()}
        path_matrix = np.load(sim / matrix_file, mmap_mode="r")
        print(city, "nodes", len(lonlat), "ids", min(lonlat), "-", max(lonlat),
              "path matrix", path_matrix.shape)
        data = dict(city=city, family="LOCALIZED", phi=args.phi, fleet=fleet, series=args.series,
                    run=run,
                    bounds=dict(lon=[min(v[0] for v in lonlat.values()),
                                     max(v[0] for v in lonlat.values())],
                                lat=[min(v[1] for v in lonlat.values()),
                                     max(v[1] for v in lonlat.values())]))
        used = set()
        for pol_key, policy in POLICY.items():
            arm_dir = runs_dir / f"b2_{pol_key}_{city_key}_localized"
            with tarfile.open(arm_dir / "run_details.tar") as tar:
                events = tar_rows(tar, tar.getmember(f"./{run}/events.csv"))
                dispatches = tar_rows(tar, tar.getmember(f"./{run}/dispatches.csv.gz"))
            if "disruptions" not in data:
                # Additional requests are counted per disruption; no request row is kept.
                surge = defaultdict(int)
                with gzip.open(requests_file(arm_dir / run), "rt", newline="") as f:
                    for r in csv.DictReader(f):
                        if r["is_surge"] in ("1", "True", "true") and r["surge_event_id"] != "":
                            surge[int(float(r["surge_event_id"]))] += 1
                with open(arm_dir / run / "run_summary.json") as f:
                    summary = json.load(f)
                data["window_s"] = [float(events[0]["eval_start"]),
                                    max(float(e["eval_end"]) for e in events)]
                data["run_length"] = summary.get("run_length", summary.get("RUN_LENGTH"))
                data["disruptions"] = [
                    dict(id=int(e["event_id"]), start=float(e["start_time"]),
                         end=float(e["end_time"]), center=int(e["center"]),
                         center_lonlat=lonlat[int(e["center"])], radius_m=float(e["radius_m"]),
                         nodes_in_zone=int(e["n_coverage_nodes"]),
                         additional_requests=surge.get(int(e["event_id"]), 0))
                    for e in events]
            onset = {d["id"]: d["start"] for d in data["disruptions"]}
            by_event = defaultdict(list)
            n_all = defaultdict(int)
            for r in dispatches:
                e = int(r["event_id"])
                n_all[e] += 1
                if float(r["t"]) > onset[e]:
                    continue
                o, t = int(r["origin_node"]), int(r["target_node"])
                route = route_nodes(path_matrix, o, t)
                used.update(route)
                by_event[e].append(dict(t=float(r["t"]), origin=o, target=t,
                                        state=r["source_status"], route=route))
            data.setdefault("dispatches", {})[policy] = {str(e): v for e, v in by_event.items()}
            data.setdefault("dispatch_counts", {})[policy] = dict(
                total=len(dispatches),
                per_disruption={str(e): n for e, n in sorted(n_all.items())},
                per_disruption_up_to_onset={str(e): len(v) for e, v in sorted(by_event.items())})
            print(city, policy, data["dispatch_counts"][policy])
        missing = [n for n in used if n not in lonlat]
        if missing:
            raise ValueError(f"{len(missing)} route nodes have no coordinates, e.g. {missing[:5]}")
        data["node_lonlat"] = {str(n): lonlat[n] for n in sorted(used)}
        with open(out / f"{city_key}.json", "w") as f:
            json.dump(data, f, separators=(",", ":"))
        print("wrote", out / f"{city_key}.json", [
            (d["id"], d["radius_m"], d["additional_requests"]) for d in data["disruptions"]])


# --------------------------------------------------------------------------------------
# series: the disruptions of one series in both scenarios (comparison figure)
# --------------------------------------------------------------------------------------
SERIES_FAMILY = {"LOCALIZED": "b2_a8_{}_localized", "STRESS": "b1_a8_{}_current"}


def cmd_series(args):
    """Disruptions of one series under the localized and the stress scenario, per city.

    Written to <out>/maps/<city>_series.json. Per disruption: window, centre node, radius and
    the number of additional requests injected (a count; no request row is kept).
    """
    runs_dir = Path(args.runs)
    out = Path(args.out) / "maps"
    out.mkdir(parents=True, exist_ok=True)
    for city_key, city in CITY.items():
        if args.city and city_key != args.city:
            continue
        run = (f"phi{str(args.phi).replace('.', 'p')}_fleet{args.fleet}_day{args.day[city]}"
               f"_series{args.series:03d}_rep0")
        data = dict(city=city, phi=args.phi, fleet=args.fleet, series=args.series, run=run,
                    families={})
        for fam, key in SERIES_FAMILY.items():
            arm_dir = runs_dir / key.format(city_key)
            with tarfile.open(arm_dir / "run_details.tar") as tar:
                events = tar_rows(tar, tar.getmember(f"./{run}/events.csv"))
            surge = defaultdict(int)
            with gzip.open(requests_file(arm_dir / run), "rt", newline="") as f:
                for r in csv.DictReader(f):
                    if r["is_surge"] in ("1", "True", "true") and r["surge_event_id"] != "":
                        surge[int(float(r["surge_event_id"]))] += 1
            data["families"][fam] = [
                dict(id=int(e["event_id"]), start=float(e["start_time"]),
                     end=float(e["end_time"]), center=int(e["center"]),
                     radius_m=float(e["radius_m"]), nodes_in_zone=int(e["n_coverage_nodes"]),
                     additional_requests=surge.get(int(e["event_id"]), 0))
                for e in events]
            print(city, fam, len(events), "disruptions,", sum(surge.values()),
                  "additional requests")
        with open(out / f"{city_key}_series.json", "w") as f:
            json.dump(data, f, separators=(",", ":"))
        print("wrote", out / f"{city_key}_series.json")


# --------------------------------------------------------------------------------------
# zone_ops: operation inside and outside the active disrupted zones
# --------------------------------------------------------------------------------------
ZONE_OPS_ARM_RE = re.compile(r"(b[12]_a[0168]_|b3_a[168]_|b8_a1_)")
ZONE_STATES = ("loaded", "empty_moving", "idle", "parked_commitment")
REQ_GROUPS = ("dis", "non", "dest_only")
REQ_SUMS = ("n_served", "pax_served", "stops_sum", "wait_s_sum", "ivt_s_sum", "direct_ivt_s_sum",
            "shortest_tt_s_sum", "pu_walk_m_sum", "do_walk_m_sum")
ZONE_OPS_SEED = 20261203
ZONE_OPS_BOOT = 10000


def _f(x):
    return float(x) if x not in ("", None) else 0.0


def zone_ops_run(path):
    """One row of sums for one run (run_summary.json and requests.csv.gz, both kept in place).

    Vehicle side, from the summary: seconds by state, passenger-seconds and pickups, inside
    ("in") and outside ("out") the active disrupted zones, over the accounting window after
    the warm-up and over the main period (suffix _main). Request side, from the request log:
    sums over evaluated served requests by group -- dis (origin in an active disrupted zone),
    non (the others), dest_only (origin outside, destination inside). Requests are only summed.
    """
    import aggregate
    path = Path(path)
    s = json.loads(path.read_text())
    spec = s.get("resolved_spec", {})
    policy, base = spec.get("POLICY"), spec.get("BASE_REBALANCER")
    working = bool(spec.get("ANTICIPATORY_INCLUDE_WORKING_VEHICLES", True))
    row = {
        "arm_id": s.get("arm_id"), "city": s.get("map_name"),
        "family": aggregate.family_label(s.get("scenario_family")),
        "fleet": s.get("fleet_size"), "phi": s.get("surge_epsilon"),
        "walk_restriction": bool(spec.get("WALK_RESTRICTION", True)),
        "run_length": f"{spec.get('WARMUP_DURATION')}/{spec.get('SIMULATION_DURATION')}/"
                      f"{spec.get('COOLDOWN_DURATION')}",
        "arm": aggregate.ladder_label(policy, base, working),
        "variant": aggregate.variant_of(spec, s, policy),
        "unit": f"{s.get('test_day')}/{s.get('disruption_series_id')}/{s.get('repeat_id')}",
        "series": s.get("disruption_series_id"),
        "evaluated": s.get("evaluated_requests", 0), "rejected": s.get("evaluated_rejected", 0),
    }
    g = s.get("group_counts", {})
    for name, key in (("dis", "disrupted_origin"), ("non", "non_disrupted_origin")):
        row[f"requests_{name}"] = g.get(key, {}).get("requests", 0)
        row[f"rejected_{name}"] = g.get(key, {}).get("rejected", 0)
    sec, sec_ph = s.get("seconds_by_state", {}), s.get("seconds_by_state_phase", {})
    pax, pax_ph = s.get("pax_seconds", {}), s.get("pax_seconds_phase", {})
    pu, pu_main = s.get("pickups_after_warmup", {}), s.get("pickups_main_period", {})
    for z in ("in", "out"):
        for st in ZONE_STATES:
            row[f"{st}_s_{z}"] = _f(sec.get(f"{st}_{z}"))
            row[f"{st}_s_{z}_main"] = _f(sec_ph.get(f"main.{st}_{z}"))
        row[f"pax_s_{z}"] = _f(pax.get(z))
        row[f"pax_s_{z}_main"] = _f(pax_ph.get(f"main.{z}"))
        row[f"pickups_{z}"] = pu.get(z, {}).get("requests", 0)
        row[f"pickups_pax_{z}"] = pu.get(z, {}).get("pax", 0)
        row[f"pickups_{z}_main"] = pu_main.get(z, {}).get("requests", 0)
        row[f"pickups_pax_{z}_main"] = pu_main.get(z, {}).get("pax", 0)
    sums = {(grp, k): 0.0 for grp in REQ_GROUPS for k in REQ_SUMS}
    n_eval_dis = 0
    with gzip.open(requests_file(path.parent), "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["evaluated"] != "1":
                continue
            pu_in = int(float(r["in_zone_pu_event"])) >= 0
            n_eval_dis += pu_in
            if r["outcome"] != "SERVED":
                continue
            grps = ["dis"] if pu_in else ["non"]
            if not pu_in and int(float(r["in_zone_do_event"])) >= 0:
                grps.append("dest_only")
            vals = (1.0, _f(r["num_people"]), _f(r["stops_between_pu_do"]), _f(r["wait_s"]),
                    _f(r["ivt_s"]), _f(r["direct_ivt_s"]), _f(r["shortest_tt_s"]),
                    _f(r["pu_walk_m"]), _f(r["do_walk_m"]))
            for grp in grps:
                for k, v in zip(REQ_SUMS, vals):
                    sums[(grp, k)] += v
    for (grp, k), v in sums.items():
        row[f"{k}_{grp}"] = v
    # check of the group definition against the simulator's own count
    row["dis_count_mismatch"] = int(n_eval_dis != row["requests_dis"])
    return row


def _ratio(num, den):
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def zone_ops_metrics(c):
    """Metrics from a dict of columns of sums (scalars, or arrays over runs or resamples)."""
    m = {
        "rej_overall_pp": 100.0 * _ratio(c["rejected"], c["evaluated"]),
        "rej_dis_pp": 100.0 * _ratio(c["rejected_dis"], c["requests_dis"]),
        "rej_non_pp": 100.0 * _ratio(c["rejected_non"], c["requests_non"]),
    }
    for sfx in ("", "_main"):
        for z in ("in", "out"):
            loaded = c[f"loaded_s_{z}{sfx}"]
            busy = loaded + c[f"empty_moving_s_{z}{sfx}"]
            total = busy + c[f"idle_s_{z}{sfx}"] + c[f"parked_commitment_s_{z}{sfx}"]
            m[f"occ_loaded_{z}{sfx}"] = _ratio(c[f"pax_s_{z}{sfx}"], loaded)
            m[f"occ_busy_{z}{sfx}"] = _ratio(c[f"pax_s_{z}{sfx}"], busy)
            m[f"busy_vmin_per_pu_{z}{sfx}"] = _ratio(busy / 60.0, c[f"pickups_{z}{sfx}"])
            m[f"busy_vh_per_pu_{z}{sfx}"] = _ratio(busy / 3600.0, c[f"pickups_{z}{sfx}"])
            m[f"idle_share_{z}{sfx}"] = _ratio(c[f"idle_s_{z}{sfx}"], total)
    for g in REQ_GROUPS:
        n = c[f"n_served_{g}"]
        m[f"mean_stops_{g}"] = _ratio(c[f"stops_sum_{g}"], n)
        m[f"mean_wait_s_{g}"] = _ratio(c[f"wait_s_sum_{g}"], n)
        m[f"mean_ivt_s_{g}"] = _ratio(c[f"ivt_s_sum_{g}"], n)
        m[f"mp_route_saved_s_{g}"] = _ratio(c[f"shortest_tt_s_sum_{g}"] - c[f"direct_ivt_s_sum_{g}"], n)
        m[f"sharing_detour_s_{g}"] = _ratio(c[f"ivt_s_sum_{g}"] - c[f"direct_ivt_s_sum_{g}"], n)
        m[f"net_detour_s_{g}"] = _ratio(c[f"ivt_s_sum_{g}"] - c[f"shortest_tt_s_sum_{g}"], n)
        m[f"mean_pu_walk_m_{g}"] = _ratio(c[f"pu_walk_m_sum_{g}"], n)
        m[f"mean_do_walk_m_{g}"] = _ratio(c[f"do_walk_m_sum_{g}"], n)
    return m


def cmd_zone_ops(args):
    """tables/all/zone_ops_runs.csv, zone_ops.csv and zone_ops_paired.csv.

    zone_ops_runs.csv   one row of sums per run (no request rows).
    zone_ops.csv        per (city, family, fleet, phi, walking restriction, arm, variant): every
                        metric as a ratio of sums over the series, with a 95% percentile
                        bootstrap interval (10,000 resamples of the series, seed 20261203;
                        columns <metric>_lo, <metric>_hi).
    zone_ops_paired.csv differences paired over the series, as in paired.csv (mean of the
                        per-series differences of the per-run metric, bootstrap interval of the
                        mean): walking restricted minus allowed for the same arm, and DP - BM,
                        OB - BM for the same walking condition.
    A configuration that sits in two arm folders is counted once (first folder in sorted
    order), as in aggregate.py.
    """
    import sys
    from multiprocessing import Pool
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    runs_dir, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for arm_dir in sorted(runs_dir.iterdir()):
        if arm_dir.is_dir() and ZONE_OPS_ARM_RE.match(arm_dir.name):
            paths += sorted(arm_dir.glob("*/run_summary.json"))
    print(f"{len(paths)} runs to read", flush=True)
    with Pool(args.jobs) as pool:
        rows = pool.map(zone_ops_run, paths, chunksize=8)
    key_cols = ["city", "family", "fleet", "phi", "walk_restriction", "run_length", "arm", "variant"]
    seen, kept, dropped = set(), [], defaultdict(int)
    for r in rows:                       # rows are in sorted path order
        k = tuple(r[c] for c in key_cols) + (r["unit"],)
        if k in seen:
            dropped[r["arm_id"]] += 1
            continue
        seen.add(k)
        kept.append(r)
    print(f"{len(kept)} runs kept; duplicates dropped: {dict(dropped)}")
    print("runs whose disrupted-origin count differs from the run summary:",
          sum(r["dis_count_mismatch"] for r in kept))
    lengths = sorted({r["run_length"] for r in kept})
    if len(lengths) != 1:
        raise SystemExit(f"more than one run length: {lengths}")
    kept.sort(key=lambda r: tuple(str(r[c]) if c in ("city", "family", "arm", "variant") else r[c]
                                  for c in ("city", "family", "fleet", "phi", "walk_restriction",
                                            "arm", "variant", "series")))
    id_cols = ["arm_id"] + key_cols + ["unit", "series"]
    sum_cols = [c for c in kept[0] if c not in id_cols and c != "dis_count_mismatch"]
    with open(out / "zone_ops_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=id_cols + sum_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)

    groups = defaultdict(dict)           # regime key -> {unit: row}
    for r in kept:
        groups[tuple(r[c] for c in key_cols)][r["unit"]] = r

    def columns(rs):
        return {c: np.array([float(r[c]) for r in rs]) for c in sum_cols}

    rng = np.random.default_rng(ZONE_OPS_SEED)
    names = list(zone_ops_metrics({c: 1.0 for c in sum_cols}))
    with open(out / "zone_ops.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(key_cols + ["series"] + [x for n in names for x in (n, f"{n}_lo", f"{n}_hi")])
        for k in sorted(groups, key=lambda t: tuple(map(str, t[:2])) + t[2:5] + tuple(map(str, t[5:]))):
            rs = list(groups[k].values())
            cols = columns(rs)
            point = zone_ops_metrics({c: v.sum() for c, v in cols.items()})
            idx = rng.integers(0, len(rs), size=(ZONE_OPS_BOOT, len(rs)))
            boot = zone_ops_metrics({c: v[idx].sum(axis=1) for c, v in cols.items()})
            line = list(k) + [len(rs)]
            for n in names:
                b = boot[n][np.isfinite(boot[n])]
                lo, hi = (np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan))
                line += [float(point[n]), float(lo), float(hi)]
            w.writerow(line)

    def contrast(ka, kb):
        A, B = groups.get(ka), groups.get(kb)
        if not A or not B:
            return None
        units = sorted(set(A) & set(B))
        if not units:
            return None
        ma = zone_ops_metrics(columns([A[u] for u in units]))
        mb = zone_ops_metrics(columns([B[u] for u in units]))
        res = {}
        for n in names:
            d = ma[n] - mb[n]
            d = d[np.isfinite(d)]
            if len(d) == 0:
                res[n] = (0, np.nan, np.nan, np.nan)
                continue
            means = d[rng.integers(0, len(d), size=(ZONE_OPS_BOOT, len(d)))].mean(axis=1)
            res[n] = (len(d), float(d.mean()), float(np.percentile(means, 2.5)),
                      float(np.percentile(means, 97.5)))
        return res

    with open(out / "zone_ops_paired.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["city", "family", "fleet", "phi", "contrast", "a", "b", "metric", "units",
                    "mean_diff", "ci95_lo", "ci95_hi", "ci_excludes_zero"])

        def write(k, name, a, b, res):
            if res is None:
                return
            for n, (u, d, lo, hi) in res.items():
                w.writerow(list(k[:4]) + [name, a, b, n, u, d, lo, hi,
                                          bool(np.isfinite(lo) and (lo > 0 or hi < 0))])

        for k in sorted(groups, key=lambda t: tuple(map(str, t))):
            city, fam, fleet, phi, walk, length, arm, variant = k
            if walk:                     # walking restricted minus walking allowed, same arm
                kb = (city, fam, fleet, phi, False, length, arm, variant)
                write(k, "restricted-allowed", f"{arm} restricted", f"{arm} allowed", contrast(k, kb))
            if arm in ("A6", "A8") and variant == "default":       # DP - BM, OB - BM
                kb = (city, fam, fleet, phi, walk, length, "A1", "-")
                label = ("DP" if arm == "A6" else "OB") + "-BM, walking " + ("restricted" if walk else "allowed")
                write(k, label, arm, "A1", contrast(k, kb))
    print("wrote", out / "zone_ops_runs.csv", out / "zone_ops.csv", out / "zone_ops_paired.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["siw", "maps", "series", "zone_ops"])
    ap.add_argument("--runs", default=str(ROOT / "Simulator_Disruption" / "runs"))
    ap.add_argument("--out", default=str(ROOT / "tables" / "all"))
    ap.add_argument("--phi", type=float, default=3.0)
    ap.add_argument("--fleet", type=int, default=2500)
    ap.add_argument("--series", type=int, default=8)
    ap.add_argument("--city", default=None, choices=sorted(CITY),
                    help="series: one city only (the two cities may show different series)")
    ap.add_argument("--jobs", type=int, default=8, help="zone_ops: processes reading runs")
    args = ap.parse_args()
    args.day = {"Manhattan": 8, "Utrecht": None}
    if args.command == "siw":
        cmd_siw(args)
    elif args.command == "zone_ops":
        cmd_zone_ops(args)
    else:
        # The demand day is part of the run folder name; read it from the folder itself.
        for city_key, city in CITY.items():
            arm = Path(args.runs) / f"b2_a6_{city_key}_localized"
            names = [p.name for p in arm.iterdir() if p.is_dir()]
            pat = re.compile(rf"phi{str(args.phi).replace('.', 'p')}_fleet{args.fleet}_day(\d+)"
                             rf"_series{args.series:03d}_rep0$")
            days = [pat.match(n).group(1) for n in names if pat.match(n)]
            if len(days) != 1:
                raise SystemExit(f"{city}: expected one run folder, found {days}")
            args.day[city] = days[0]
        if args.command == "series":
            cmd_series(args)
        else:
            cmd_maps(args)


if __name__ == "__main__":
    main()
