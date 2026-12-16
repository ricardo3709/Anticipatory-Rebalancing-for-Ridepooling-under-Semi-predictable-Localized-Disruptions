"""
Synthetic disruption generator and scenario families.

Produces disruption-series CSVs consumable by
`Simulator_platform.disruption_loader` (columns Start_time, End_time, Center,
Radius; generated files add event_id, walk_restricted, phi).

Scenario family (run spec key SCENARIO, a JSON object; FAMILY defaults to
CURRENT):

  CURRENT    the stress scenario (default family), named STRESS in the
             analysis tables (analysis/aggregate.py):
             onsets Poisson 8/h over the 2 h main window, durations
             {15, 30, 60} min and radii {1000, 2000, 3000} m with equal
             weights, centres uniform over nodes, no concurrency cap.
  LOCALIZED  the main scenario: onsets 2/h,
             durations {15, 30, 60} min, radii {500, 750, 1000} m in Manhattan and the Utrecht radii
             in FAMILIES below (chosen so the mean node share of an event
             matches Manhattan's, see --measure-share), at most 2 events
             active at once.
  NO_EVENTS  rate 0: no disruptions (undisrupted runs, block B0).

Any field of a family can be overridden in SCENARIO (POISSON_RATE_PER_HOUR,
DURATION_VALUES_S, DURATION_WEIGHTS, RADIUS_VALUES_M, RADIUS_WEIGHTS,
MAX_CONCURRENT, CENTER_SAMPLING, EVENT_MIX, GEN_WINDOW_S); a spec that
changes the parameters of CURRENT or LOCALIZED must give its own FAMILY name,
because the series files carry the family name.

Series files live in the repository (they contain no request data):
    experiments/disruption_series/<city>/<family>/series_<id>_seed_<seed>.csv
Series i uses seed SEED + i. Files are generated once with
    SIM_RUN_SPEC=<spec> python disruption_generation.py --write
(or the runners' --regenerate-disruptions) and committed; runs only read them.

Temporal model: onsets follow a Poisson process with the family rate over
[0, GEN_WINDOW_S) of the main period (the simulator adds the warm-up).
With MAX_CONCURRENT, a candidate onset at which MAX_CONCURRENT events are
still active is discarded and the Poisson process continues from it.
Spatial model: centre uniform over nodes ("uniform_node") or weighted by the
number of baseline request origins at the node ("demand_weighted").
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from src.simulator.config import (
    NUM_NODES,
    MAP_NAME,
    ROOT_PATH,
    SEED,
    NUM_DISRUPTION_SERIES,  # from the run spec; default 12
    SCENARIO,
)
from src.simulator.run_spec import REPO_ROOT

# ---------------------------------------------------------------------------
# Scenario families
# ---------------------------------------------------------------------------

_EQUAL = (1 / 3, 1 / 3, 1 / 3)
_COMMON = {
    "GEN_WINDOW_S": 7200,           # onset window = the 2 h main period
    "DURATION_VALUES_S": (15 * 60, 30 * 60, 60 * 60),
    "DURATION_WEIGHTS": _EQUAL,
    "RADIUS_WEIGHTS": _EQUAL,
    "MAX_CONCURRENT": None,
    "CENTER_SAMPLING": "uniform_node",
    "EVENT_MIX": {"walk_restricted": 1.0},   # share of walking-restricted events
}
FAMILIES = {
    "CURRENT": {
        "Manhattan": {**_COMMON, "POISSON_RATE_PER_HOUR": 8.0, "RADIUS_VALUES_M": (1000, 2000, 3000)},
        "Utrecht": {**_COMMON, "POISSON_RATE_PER_HOUR": 8.0, "RADIUS_VALUES_M": (1000, 2000, 3000)},
    },
    "LOCALIZED": {
        "Manhattan": {**_COMMON, "POISSON_RATE_PER_HOUR": 2.0, "RADIUS_VALUES_M": (500, 750, 1000),
                      "MAX_CONCURRENT": 2},
        # Utrecht radii chosen so that the mean share of all nodes covered by
        # one event matches Manhattan's (--measure-share, 300 random centres,
        # seed 0): Manhattan (500, 750, 1000) m -> 0.02427; Utrecht
        # (850, 1250, 1700) m -> 0.02429 (scale ~1.7; 1.0 gives 0.00965).
        "Utrecht": {**_COMMON, "POISSON_RATE_PER_HOUR": 2.0, "RADIUS_VALUES_M": (850, 1250, 1700),
                    "MAX_CONCURRENT": 2},
    },
    "NO_EVENTS": {
        "Manhattan": {**_COMMON, "POISSON_RATE_PER_HOUR": 0.0, "RADIUS_VALUES_M": (1000, 2000, 3000)},
        "Utrecht": {**_COMMON, "POISSON_RATE_PER_HOUR": 0.0, "RADIUS_VALUES_M": (1000, 2000, 3000)},
    },
}
_FIELDS = set(_COMMON) | {"POISSON_RATE_PER_HOUR", "RADIUS_VALUES_M"}


def resolve_scenario(scenario=None, map_name=MAP_NAME):
    """(family, parameters) for a SCENARIO spec object."""
    scenario = dict(SCENARIO if scenario is None else scenario)
    family = str(scenario.pop("FAMILY", "CURRENT")).upper()
    unknown = set(scenario) - _FIELDS - {"BASE_FAMILY"}
    if unknown:
        raise KeyError(f"SCENARIO has unknown keys {sorted(unknown)}")
    base_family = str(scenario.pop("BASE_FAMILY", family)).upper() if "BASE_FAMILY" in scenario else family
    if base_family not in FAMILIES:
        if not scenario:
            raise KeyError(f"Unknown scenario family {family!r} and no parameters given")
        base = dict(FAMILIES["CURRENT"][map_name])
    else:
        base = dict(FAMILIES[base_family][map_name])
    params = {**base, **{k: (tuple(v) if isinstance(v, list) else v) for k, v in scenario.items()}}
    if family in FAMILIES and params != FAMILIES[family][map_name]:
        raise ValueError(
            f"SCENARIO changes the parameters of family {family}; give the "
            f"modified family its own FAMILY name (series files carry it).")
    return family, params


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def _validate_weights(weights, name):
    if len(weights) != 3:
        raise ValueError(f"{name} must have length 3, got {len(weights)}")
    s = sum(weights)
    if not np.isclose(s, 1.0, atol=1e-6):
        raise ValueError(f"{name} must sum to 1.0, got {s:.6f}")
    if any(w < 0 for w in weights):
        raise ValueError(f"{name} entries must be non-negative")


def _origin_weights(num_nodes):
    """Baseline request origins per node (for CENTER_SAMPLING demand_weighted)."""
    if MAP_NAME == "Manhattan":
        path = os.path.join(ROOT_PATH, "NYC", "Yellow_Taxi_Data", "2016_03", "NYC_full_day_8.csv")
        df = pd.read_csv(path)
        df = df[(df["ReqTime"] >= 36000) & (df["ReqTime"] < 46800)]
    else:
        df = pd.read_csv(os.path.join(ROOT_PATH, "Utrecht", "Utrecht_Requests_distributed_bfs.csv"))
    counts = np.bincount(df["Oid"].astype(int), minlength=num_nodes + 1)[1:num_nodes + 1]
    return counts / counts.sum()


def generate_disruptions(params=None, num_nodes: int = NUM_NODES, seed=SEED) -> pd.DataFrame:
    """One disruption series for the family parameters `params`.

    Without MAX_CONCURRENT and with uniform centres the RNG calls
    are made in a fixed order, so the CURRENT files can be regenerated
    bit-for-bit.
    """
    if params is None:
        params = resolve_scenario()[1]
    rate_per_hour = float(params["POISSON_RATE_PER_HOUR"])
    durations_s = params["DURATION_VALUES_S"]
    radii_m = params["RADIUS_VALUES_M"]
    _validate_weights(params["DURATION_WEIGHTS"], "DURATION_WEIGHTS")
    _validate_weights(params["RADIUS_WEIGHTS"], "RADIUS_WEIGHTS")
    columns = ["Start_time", "End_time", "Center", "Radius"]
    if rate_per_hour <= 0:
        return pd.DataFrame(columns=columns)
    gen_end_time = float(params["GEN_WINDOW_S"])
    rng = np.random.default_rng(seed)
    rate_per_sec = rate_per_hour / 3600.0
    max_conc = params.get("MAX_CONCURRENT")

    if max_conc is None and params["CENTER_SAMPLING"] == "uniform_node":
        onsets = []
        t = 0.0
        while True:
            t = t + rng.exponential(scale=1.0 / rate_per_sec)
            if t >= gen_end_time:
                break
            onsets.append(t)
        n = len(onsets)
        if n == 0:
            return pd.DataFrame(columns=columns)
        durations = rng.choice(durations_s, size=n, p=params["DURATION_WEIGHTS"])
        radii = rng.choice(radii_m, size=n, p=params["RADIUS_WEIGHTS"])
        centers = rng.integers(low=1, high=num_nodes + 1, size=n)  # [1, NUM_NODES]
        onsets_arr = np.asarray(onsets, dtype=float)
    else:
        weights = (_origin_weights(num_nodes)
                   if params["CENTER_SAMPLING"] == "demand_weighted" else None)
        onsets_l, durations, radii, centers = [], [], [], []
        t = 0.0
        while True:
            t = t + rng.exponential(scale=1.0 / rate_per_sec)
            if t >= gen_end_time:
                break
            duration = float(rng.choice(durations_s, p=params["DURATION_WEIGHTS"]))
            radius = int(rng.choice(radii_m, p=params["RADIUS_WEIGHTS"]))
            if weights is None:
                center = int(rng.integers(low=1, high=num_nodes + 1))
            else:
                center = int(rng.choice(np.arange(1, num_nodes + 1), p=weights))
            active = sum(1 for s, d in zip(onsets_l, durations) if s + d > t)
            if max_conc is not None and active >= int(max_conc):
                continue      # discard this onset; the process continues from t
            onsets_l.append(t)
            durations.append(duration)
            radii.append(radius)
            centers.append(center)
        if not onsets_l:
            return pd.DataFrame(columns=columns)
        onsets_arr = np.asarray(onsets_l, dtype=float)
        durations, radii, centers = np.asarray(durations), np.asarray(radii), np.asarray(centers)

    df = pd.DataFrame({
        "Start_time": np.rint(onsets_arr).astype(int),
        "End_time": np.rint(onsets_arr + durations.astype(float)).astype(int),
        "Center": centers.astype(int),
        "Radius": radii.astype(int),
    })
    return df


def add_event_columns(df: pd.DataFrame, params, seed) -> pd.DataFrame:
    """event_id, walk_restricted (EVENT_MIX share) and phi (blank = run phi)."""
    df = df.copy()
    df["event_id"] = np.arange(len(df), dtype=int)
    share = float(params.get("EVENT_MIX", {}).get("walk_restricted", 1.0))
    if share >= 1.0:
        df["walk_restricted"] = 1
    else:
        rng = np.random.default_rng([int(seed), 15])
        df["walk_restricted"] = (rng.random(len(df)) < share).astype(int)
    df["phi"] = ""
    return df


def _series_seed(series_id: int, base_seed: int = SEED) -> int:
    return int((int(base_seed) + int(series_id)) % (2**32))


def series_dir(family: str, map_name: str = MAP_NAME) -> str:
    return os.path.join(str(REPO_ROOT), "experiments", "disruption_series",
                        map_name.lower(), family.lower())


def get_disruption_series_specs(num_series: int = NUM_DISRUPTION_SERIES,
                                base_seed: int = SEED, scenario=None):
    """Series of the arm's family: [{series_id, seed, path, family}].

    path is None for a family with no events (NO_EVENTS).
    """
    if num_series <= 0:
        raise ValueError("num_series must be > 0")
    family, params = resolve_scenario(scenario)
    specs = []
    for series_id in range(num_series):
        seed = _series_seed(series_id, base_seed)
        path = (None if float(params["POISSON_RATE_PER_HOUR"]) <= 0 else
                os.path.join(series_dir(family), f"series_{series_id:03d}_seed_{seed}.csv"))
        specs.append({"series_id": series_id, "seed": seed, "path": path, "family": family})
    return specs


def write_series(spec, params) -> int:
    """Generate and atomically write one series file; returns the event count."""
    df = add_event_columns(generate_disruptions(params, seed=spec["seed"]), params, spec["seed"])
    os.makedirs(os.path.dirname(spec["path"]), exist_ok=True)
    tmp = f"{spec['path']}.tmp.{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, spec["path"])
    return len(df)


def mean_node_share(radii, weights=_EQUAL, n_centers=300, seed=0):
    """Mean share of all nodes within an event's radius over random centres."""
    from src.simulator.route_functions import get_nodes_within_distance
    rng = np.random.default_rng(seed)
    centers = rng.integers(1, NUM_NODES + 1, size=n_centers)
    shares = []
    for r, w in zip(radii, weights):
        s = np.mean([len(get_nodes_within_distance(int(c), float(r))) / NUM_NODES for c in centers])
        shares.append(w * s)
    return float(sum(shares))


def main():
    ap = argparse.ArgumentParser(description="Disruption series of the run spec's scenario family.")
    ap.add_argument("--write", action="store_true",
                    help="(Re)generate and write every series file of the family.")
    ap.add_argument("--measure-share", nargs="*", type=float, metavar="RADIUS",
                    help="Print the mean node share of an event for these radii "
                         "(default: the family radii).")
    args = ap.parse_args()
    family, params = resolve_scenario()
    print(f"Map {MAP_NAME}, family {family}: {json.dumps(params, default=list)}")
    if args.measure_share is not None:
        radii = args.measure_share or params["RADIUS_VALUES_M"]
        print(f"mean node share for radii {list(radii)}: {mean_node_share(radii):.5f}")
    if args.write:
        for spec in get_disruption_series_specs():
            if spec["path"] is None:
                print("family has no events; nothing to write")
                break
            n = write_series(spec, params)
            print(f"series {spec['series_id']:03d} seed {spec['seed']}: {n} events -> {spec['path']}")


if __name__ == "__main__":
    main()
