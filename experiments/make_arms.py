#!/usr/bin/env python3
"""Generate experiment-arm run specs and block files (the single way they are made).

    python experiments/make_arms.py b0                        # experiments/b0/    + blocks/b0.txt
    python experiments/make_arms.py b1                        # stress scenario (family CURRENT)
    python experiments/make_arms.py b2                        # localized scenario (main)
    python experiments/make_arms.py b3 --family LOCALIZED     # 2x2 walking x surge
    python experiments/make_arms.py b4 --family LOCALIZED     # ladder arms not in b1/b2
    python experiments/make_arms.py b5 --family LOCALIZED     # sensitivity / frontier
    python experiments/make_arms.py b6 --family LOCALIZED     # forecast-error levels
    python experiments/make_arms.py b7                        # DP matched to OB's dispatch count
    python experiments/make_arms.py b7b                       # second sweep of the matched DP scales
    python experiments/make_arms.py b8 --family LOCALIZED     # walking x surge on a fine surge grid
    python experiments/make_arms.py fe-levels                 # print the B6 error settings

Every block writes experiments/<block>/<ARM_ID>.json and the list
experiments/blocks/<block>.txt that NCI/submit_block.sh reads.

Calibration (b1-b6): fleets from calibration/fleets_<city>.json
(analysis/fleet_sizing.py, "recommended": main_low_rej, main_mid_rej, stress)
and kappa from calibration/kappa_<city>.json (analysis/calibrate_kappa.py,
referenced through KAPPA_CALIBRATION_FILE; every fleet used must be in it).
Generation fails with a message if a file is missing, unless the values are
given explicitly: --fleets Manhattan=2700,3100,2300 Utrecht=..., and
--kappa-dis / --kappa-normal (one number, or CITY=value). --cal-dir points
to another calibration directory (tests).

Block contents ([choice] marks a design choice):
  b0     fleet sizing (NONE x {no base, NJO}, no events, one series per fleet),
         kappa_dis runs (NONE, NJO, no events, walking removed city-wide, all
         grid fleets; kappa_normal comes from the NJO sizing runs) and exposure
         (NONE, NJO, phi 2, 12 series, one fleet; exposure does not depend on
         the fleet)                                                     96 runs
  b1/b2  A0 A1 A6 A8 x 2 cities x 3 fleets x phi {1, 1.5, 2, 3} x 12   1152 each
  b3     2x2 (walking x surge; surge on = phi 2, off = phi 1): A1, A6 and A8
         in the 4 cells; 2 cities x the two main fleets x 12 series; events
         without the walking restriction are sized with kappa_normal     576
  b4     A2 A3 A4 A5 A7 x 2 cities x 1 fleet [choice: main_mid_rej] x phi
         [choice: {2, 3}] x 12                                           240
  b5     DP (A6) and OB (A8), 2 cities x 1 fleet [main_mid_rej] x phi 2 [choice]
         x 12: theta {0.25, 0.5, 0.75, 1.5}; OB kappa_normal {0.5x, 2x}
         calibrated; OB W_dis {2, 4}; Delta_w {300, 900}; OB q {16, 64};
         COVERAGE_FLOOR off; LOOKAHEAD_WINDOW {600, 1200}. The default values
         (theta 1, 1x, W_dis 1, Delta_w 600, q 32, floor on, 1800 s) are the
         b1/b2 arm at the same fleet and phi [choice: reused, not rerun]  576
  b6     A6 A8 x 11 forecast-error levels x 2 cities x 1 fleet [main_mid_rej]
         x phi {2, 3} [choice] x 12 (BM and the perfect forecast reused)  1056
  b7     DP (A6) with its requirement scaled so that it dispatches about as
         many vehicles as OB in the same regime: every main regime of
         b1/b2 (2 scenarios x 2 cities x 3 fleets x 4 phi = 48), three scales
         per regime = guess x {0.8, 1, 1.25}, where guess = OB dispatches /
         DP dispatches in that regime (calibration/dp_matched_guess.json,
         written from the pooled table with --from-pooled). One arm per
         regime and scale, 12 series each. The scale whose dispatch count is
         closest to OB's is picked afterwards                          1728
  b7b    DP (A6) at explicit requirement scales for the regimes that no
         scale of b7 matches within 5% of OB's dispatch count
         (calibration/dp_matched_round2.json, written by
         analysis/matched_dp_round2.py from the matched_dp_points.csv of
         b1, b2 and b7), 12 series each                                1512
  b8     A1 on a fine surge grid, with and without the walking restriction,
         the cells that b2 and b3 do not hold: restricted, all fleets, phi
         {1.25, 1.75, 2.5}; not restricted, main fleets, phi {1.25, 1.5, 1.75,
         2.5, 3}; not restricted, stress fleet, phi {1, 1.25, 1.5, 1.75, 2,
         2.5, 3}; 2 cities x 12 series                                   624
All arms of b1-b8 set FORECAST_ERROR explicitly (perfect forecast except b6;
the config default is 1000 m / 300 s). No arm sets a solve time limit: DP and OB assignments are solved step by step
as linear programmes (src/rebalancer/wave_balance.py).

Ladder, all with BASE_REBALANCER=NJO except A0:
  A0 NONE, no base; A1 NONE (benchmark); A2 REACTIVE; A3/A4 FH with benchmark /
  full eligibility; A5/A6 DP benchmark / full; A7/A8 OB benchmark / full.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments"
CAL = REPO / "calibration"
CITIES = ("Manhattan", "Utrecht")

B0_FLEETS = {"Manhattan": [1500, 1750, 2000, 2500, 2750, 3000, 3250, 3500],
             "Utrecht": [1000, 1250, 1500, 2000, 2500, 3000, 3500, 4000]}
B0_EXPOSURE_FLEET = {"Manhattan": 2000, "Utrecht": 2000}
LADDER = [
    # arm, POLICY, BASE_REBALANCER, ANTICIPATORY_INCLUDE_WORKING_VEHICLES
    ("A0", "NONE", "NONE", None),
    ("A1", "NONE", "NJO", None),
    ("A2", "REACTIVE", "NJO", None),
    ("A3", "FH", "NJO", False),
    ("A4", "FH", "NJO", True),
    ("A5", "DP", "NJO", False),
    ("A6", "DP", "NJO", True),
    ("A7", "OB", "NJO", False),
    ("A8", "OB", "NJO", True),
]
LADDER_BY_ID = {a[0]: a for a in LADDER}
MAIN_ARMS = ["A0", "A1", "A6", "A8"]
# B6 forecast-error settings, as data. level id -> FORECAST_ERROR
# fields (+ DEMAND_FORECAST_MODE / PHI_FACTOR where phi is not known).
# Radius and duration errors (logsd 0.3) form one setting, so there are 11.
FE_LEVELS = {
    "PF": {"ds_max_m": 0, "dt_std_s": 0},
    "POS500_T150": {"ds_max_m": 500, "dt_std_s": 150},
    "POS1000_T300": {"ds_max_m": 1000, "dt_std_s": 300},
    "POS2000_T600": {"ds_max_m": 2000, "dt_std_s": 600},
    "SIZE_DUR_0P3": {"ds_max_m": 1000, "dt_std_s": 300,
                     "radius_factor_logsd": 0.3, "duration_factor_logsd": 0.3},
    "MISS0P25": {"ds_max_m": 1000, "dt_std_s": 300, "p_miss": 0.25},
    "MISS0P5": {"ds_max_m": 1000, "dt_std_s": 300, "p_miss": 0.5},
    "FA1": {"ds_max_m": 1000, "dt_std_s": 300, "false_alarm_rate_per_h": 1.0},
    "FA2": {"ds_max_m": 1000, "dt_std_s": 300, "false_alarm_rate_per_h": 2.0},
    "PHI0P5": {"ds_max_m": 1000, "dt_std_s": 300, "_mode": "MISSPECIFIED", "_phi_factor": 0.5},
    "PHI2P0": {"ds_max_m": 1000, "dt_std_s": 300, "_mode": "MISSPECIFIED", "_phi_factor": 2.0},
    "ONLINE": {"ds_max_m": 1000, "dt_std_s": 300, "_mode": "ONLINE"},
}
B6_LEVELS = [k for k in FE_LEVELS if k != "PF"]   # 11 settings
FULL = {"NUM_DISRUPTION_SERIES": 12, "REPEAT_SIMULATION": 1}


def _write(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=2) + "\n")


def fe_fields(level):
    """Run-spec fields for a forecast-error level (FORECAST_ERROR)."""
    spec = dict(FE_LEVELS[level])
    out = {}
    mode = spec.pop("_mode", None)
    factor = spec.pop("_phi_factor", None)
    out["FORECAST_ERROR"] = {"level_id": level, **spec}
    if mode:
        out["DEMAND_FORECAST_MODE"] = mode
    if factor is not None:
        out["PHI_FACTOR"] = factor
    return out


def ladder_arm(arm, city, family, phis, fleets, aid, desc, extra=None, fe="PF"):
    _, policy, base, working = LADDER_BY_ID[arm]
    d = {"ARM_ID": aid, "DESCRIPTION": desc, "MAP_NAME": city, "SCENARIO": {"FAMILY": family},
         "POLICY": policy, "BASE_REBALANCER": base}
    if working is not None:
        d["ANTICIPATORY_INCLUDE_WORKING_VEHICLES"] = working
    if fe is not None:
        d.update(fe_fields(fe))
    d.update(extra or {})
    d.update({"SURGE_EPSILON_LIST": [float(p) for p in phis], "FLEET_SIZE_LIST": [int(f) for f in fleets],
              **FULL})
    return d


class Block:
    def __init__(self, name, out=None):
        self.name = name
        self.dir = Path(out).resolve() if out else EXP / name
        self.paths = []

    def add(self, d):
        path = self.dir / f"{d['ARM_ID']}.json"
        _write(path, d)
        try:
            self.paths.append(str(path.relative_to(REPO)))
        except ValueError:
            self.paths.append(str(path))

    def finish(self, blocks_dir=None):
        bdir = Path(blocks_dir) if blocks_dir else EXP / "blocks"
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / f"{self.name}.txt").write_text("\n".join(self.paths) + "\n")
        print("\n".join(self.paths))
        return self.paths


# ---------------------------------------------------------------------------
# Calibration inputs
# ---------------------------------------------------------------------------

def _per_city(values, cast):
    """['Manhattan=1,2', 'Utrecht=3'] or ['1.5'] -> {city: value}."""
    if not values:
        return {}
    out = {}
    for v in values:
        if "=" in v:
            c, x = v.split("=", 1)
            out[c.strip().capitalize()] = cast(x)
        else:
            for c in CITIES:
                out[c] = cast(v)
    return out


def _fleet_list(x):
    return [int(f) for f in str(x).split(",") if f.strip()]


class Calibration:
    def __init__(self, args):
        self.dir = Path(args.cal_dir).resolve() if getattr(args, "cal_dir", None) else CAL
        self.fleets = _per_city(getattr(args, "fleets", None), _fleet_list)
        self.kdis = _per_city(getattr(args, "kappa_dis", None), float)
        self.knon = _per_city(getattr(args, "kappa_normal", None), float)

    def fleet_choice(self, city):
        if city in self.fleets:
            f = self.fleets[city]
            return {"main_low_rej": f[0], "main_mid_rej": f[min(1, len(f) - 1)],
                    "stress": f[min(2, len(f) - 1)], "_given": f}
        path = self.dir / f"fleets_{city.lower()}.json"
        if not path.exists():
            raise SystemExit(f"{path} does not exist: run block b0 and analysis/fleet_sizing.py "
                             f"first, or give --fleets {city}=<low>,<mid>,<stress>")
        rec = json.loads(path.read_text())["recommended"]
        return {k: int(rec[k]["fleet"]) for k in ("main_low_rej", "main_mid_rej", "stress")}

    def fleets_for(self, city, which):
        ch = self.fleet_choice(city)
        if "_given" in ch and which == "all":
            return list(dict.fromkeys(ch["_given"]))
        keys = {"all": ["main_low_rej", "main_mid_rej", "stress"], "main": ["main_low_rej", "main_mid_rej"],
                "mid": ["main_mid_rej"]}[which]
        return list(dict.fromkeys(ch[k] for k in keys))

    def kappa_fields(self, city, fleets):
        if city in self.kdis or city in self.knon:
            if city not in self.kdis or city not in self.knon:
                raise SystemExit(f"give both --kappa-dis and --kappa-normal for {city}")
            return {"OVERALL_BALANCE_KAPPA_DIS": self.kdis[city], "OVERALL_BALANCE_KAPPA_NON": self.knon[city]}
        path = self.dir / f"kappa_{city.lower()}.json"
        if not path.exists():
            raise SystemExit(f"{path} does not exist: run analysis/calibrate_kappa.py on block b0 "
                             f"first, or give --kappa-dis {city}=<x> --kappa-normal {city}=<y>")
        rec = json.loads(path.read_text())
        missing = [f for f in fleets if str(f) not in rec.get("fleets", {})
                   or rec["fleets"][str(f)].get("kappa_dis") is None
                   or rec["fleets"][str(f)].get("kappa_normal") is None]
        if missing:
            raise SystemExit(f"{path} has no kappa for fleets {missing}: rerun analysis/calibrate_kappa.py "
                             f"with --fleets-file {self.dir}/fleets_{city.lower()}.json (adds interpolated "
                             f"entries), or give --kappa-dis/--kappa-normal")
        try:
            ref = str(path.relative_to(REPO))
        except ValueError:
            ref = str(path)
        return {"KAPPA_CALIBRATION_FILE": ref}

    def kappa_values(self, city, fleet):
        """(kappa_dis, kappa_normal) at a fleet (for b5's scaled kappa_normal)."""
        if city in self.kdis and city in self.knon:
            return self.kdis[city], self.knon[city]
        rec = json.loads((self.dir / f"kappa_{city.lower()}.json").read_text())["fleets"][str(fleet)]
        return float(rec["kappa_dis"]), float(rec["kappa_normal"])


def _cities(args):
    return [args.city] if getattr(args, "city", None) else list(CITIES)


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------

def b0(args=None):
    out = getattr(args, "out", None)
    b = Block("b0", out)
    for city in (_cities(args) if args else CITIES):
        fl = B0_FLEETS[city]
        c = city.lower()

        def w(aid, d):
            b.add({"ARM_ID": aid, **d})
        for base in ["NONE", "NJO"]:
            w(f"b0_{c}_sizing_base_{base.lower()}", {
                "DESCRIPTION": f"B0 fleet sizing (E14): {city}, POLICY=NONE, benchmark {base}, no events, full-length runs.",
                "MAP_NAME": city, "SCENARIO": {"FAMILY": "NO_EVENTS"}, "POLICY": "NONE", "BASE_REBALANCER": base,
                "SURGE_EPSILON_LIST": [1.0], "FLEET_SIZE_LIST": fl, "NUM_DISRUPTION_SERIES": 1, "REPEAT_SIMULATION": 1})
        w(f"b0_{c}_kappa_nowalk", {
            "DESCRIPTION": f"B0 kappa_dis calibration (E10): {city}, POLICY=NONE, benchmark NJO, no events, walking removed for every request (city-wide), every grid fleet. kappa_normal comes from b0_{c}_sizing_base_njo (same runs with walking).",
            "MAP_NAME": city, "SCENARIO": {"FAMILY": "NO_EVENTS"}, "POLICY": "NONE", "BASE_REBALANCER": "NJO",
            "WALK_RESTRICTION_CITYWIDE": True,
            "SURGE_EPSILON_LIST": [1.0], "FLEET_SIZE_LIST": fl, "NUM_DISRUPTION_SERIES": 1, "REPEAT_SIMULATION": 1})
        for fam in ["CURRENT", "LOCALIZED"]:
            w(f"b0_{c}_exposure_{fam.lower()}", {
                "DESCRIPTION": f"B0 exposure (E12/E13): {city}, family {fam}, POLICY=NONE, benchmark NJO, phi 2.0, 12 series, one fleet (exposure does not depend on fleet or policy).",
                "MAP_NAME": city, "SCENARIO": {"FAMILY": fam}, "POLICY": "NONE", "BASE_REBALANCER": "NJO",
                "SURGE_EPSILON_LIST": [2.0], "FLEET_SIZE_LIST": [B0_EXPOSURE_FLEET[city]], "NUM_DISRUPTION_SERIES": 12, "REPEAT_SIMULATION": 1})
    return b.finish(getattr(args, "blocks_dir", None))


def main_block(args, name, family):
    cal = Calibration(args)
    b = Block(name, args.out)
    for city in _cities(args):
        fleets = cal.fleets_for(city, "all")
        kap = cal.kappa_fields(city, fleets)
        for arm in MAIN_ARMS:
            aid = f"{name}_{arm.lower()}_{city.lower()}_{family.lower()}"
            b.add(ladder_arm(arm, city, family, [1.0, 1.5, 2.0, 3.0], fleets, aid,
                             f"{name.upper()} main test case: ladder arm {arm}, {city}, {family}, fleets {fleets}, "
                             f"phi 1/1.5/2/3, 12 series, perfect forecast, calibrated kappa.",
                             extra=kap))
    return b.finish(args.blocks_dir)


def b3(args):
    cal = Calibration(args)
    fam = args.family.upper()
    b = Block("b3", args.out)
    cells = [(True, True), (True, False), (False, True), (False, False)]
    for city in _cities(args):
        fleets = cal.fleets_for(city, "main")
        kap = cal.kappa_fields(city, fleets)
        for walk, surge in cells:
            tag = f"walk{'on' if walk else 'off'}_surge{'on' if surge else 'off'}"
            for arm in ["A1", "A6", "A8"]:
                aid = f"b3_{arm.lower()}_{city.lower()}_{fam.lower()}_{tag}"
                b.add(ladder_arm(arm, city, fam, [2.0 if surge else 1.0], fleets, aid,
                                 f"B3 2x2 cell ({tag}): ladder arm {arm}, {city}, {fam}, main fleets {fleets}, "
                                 f"{'phi 2' if surge else 'phi 1' if (arm != 'A1' and not walk) else 'no surge (phi 1)'}, "
                                 f"12 series.",
                                 extra={**kap, "WALK_RESTRICTION": walk,
                                        # events without the walking restriction are
                                        # sized with kappa_normal (decision of 2 Dec 2026)
                                        "KAPPA_FOR_UNRESTRICTED_EVENTS": "normal"}))
    return b.finish(args.blocks_dir)


def b4(args):
    cal = Calibration(args)
    fam = args.family.upper()
    b = Block("b4", args.out)
    for city in _cities(args):
        fleets = cal.fleets_for(city, "mid")
        kap = cal.kappa_fields(city, fleets)
        for arm in ["A2", "A3", "A4", "A5", "A7"]:
            aid = f"b4_{arm.lower()}_{city.lower()}_{fam.lower()}"
            b.add(ladder_arm(arm, city, fam, [2.0, 3.0], fleets, aid,
                             f"B4 ladder arm {arm}: {city}, {fam}, fleet {fleets}, phi 2/3, 12 series.",
                             extra=kap))
    return b.finish(args.blocks_dir)


def b5_variants(kappa_normal):
    """(tag, arms, extra) for the B5 sensitivity grid (defaults excluded)."""
    v = []
    for th in (0.25, 0.5, 0.75, 1.5):
        v.append((f"theta{th:g}".replace(".", "p"), ["A6", "A8"], {"REQUIREMENT_SCALE": th}))
    for fac in (0.5, 2.0):
        v.append((f"kappanormal{fac:g}x".replace(".", "p"), ["A8"], {"_kappa_normal_factor": fac}))
    for wd in (2.0, 4.0):
        v.append((f"wdis{wd:g}", ["A8"], {"OVERALL_BALANCE_W_DIS": wd}))
    for dw in (300, 900):
        v.append((f"slice{dw}", ["A6", "A8"], {"SLICE_DURATION": dw}))
    for q in (16, 64):
        v.append((f"q{q}", ["A8"], {"OVERALL_BALANCE_NONDISRUPTION_K": q}))
    v.append(("flooroff", ["A6", "A8"], {"COVERAGE_FLOOR": False}))
    for lw in (600, 1200):
        v.append((f"lookahead{lw}", ["A6", "A8"], {"LOOKAHEAD_WINDOW": lw}))
    return v


def b5(args):
    cal = Calibration(args)
    fam = args.family.upper()
    b = Block("b5", args.out)
    for city in _cities(args):
        fleets = cal.fleets_for(city, "mid")
        kap = cal.kappa_fields(city, fleets)
        for tag, arms, extra in b5_variants(None):
            for arm in arms:
                ex = {**kap, **{k: v for k, v in extra.items() if not k.startswith("_")}}
                if "_kappa_normal_factor" in extra:
                    kd, kn = cal.kappa_values(city, fleets[0])
                    ex.pop("KAPPA_CALIBRATION_FILE", None)
                    ex.update({"OVERALL_BALANCE_KAPPA_DIS": kd,
                               "OVERALL_BALANCE_KAPPA_NON": kn * extra["_kappa_normal_factor"]})
                aid = f"b5_{arm.lower()}_{city.lower()}_{fam.lower()}_{tag}"
                b.add(ladder_arm(arm, city, fam, [2.0], fleets, aid,
                                 f"B5 sensitivity ({tag}): ladder arm {arm}, {city}, {fam}, fleet {fleets}, phi 2, 12 series.",
                                 extra=ex))
    return b.finish(args.blocks_dir)


def b6(args):
    cal = Calibration(args)
    fam = args.family.upper()
    b = Block("b6", args.out)
    for city in _cities(args):
        fleets = cal.fleets_for(city, "mid")
        kap = cal.kappa_fields(city, fleets)
        for level in B6_LEVELS:
            for arm in ["A6", "A8"]:
                aid = f"b6_{arm.lower()}_{city.lower()}_{fam.lower()}_{level.lower()}"
                b.add(ladder_arm(arm, city, fam, [2.0, 3.0], fleets, aid,
                                 f"B6 forecast error {level}: ladder arm {arm}, {city}, {fam}, fleet {fleets}, phi 2/3, 12 series.",
                                 extra=kap, fe=level))
    return b.finish(args.blocks_dir)

def b8(args):
    """A1 on a fine surge grid, with and without the walking restriction: the
    cells of the grid phi 1-3 x walking that b2 and b3 do not hold."""
    cal = Calibration(args)
    fam = args.family.upper()
    b = Block("b8", args.out)
    for city in _cities(args):
        ch = cal.fleet_choice(city)
        main = sorted({ch["main_low_rej"], ch["main_mid_rej"]})
        stress = [ch["stress"]]
        allf = sorted(set(main + stress))
        kap = cal.kappa_fields(city, allf)
        cells = [("walkon_fine", True, allf, [1.25, 1.75, 2.5]),
                 ("walkoff_fine_mainfleets", False, main, [1.25, 1.5, 1.75, 2.5, 3.0]),
                 (f"walkoff_fine_f{stress[0]}", False, stress, [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])]
        for tag, walk, fleets, phis in cells:
            extra = {**kap, "WALK_RESTRICTION": walk}
            if not walk:
                extra["KAPPA_FOR_UNRESTRICTED_EVENTS"] = "normal"
            aid = f"b8_a1_{city.lower()}_{fam.lower()}_{tag}"
            b.add(ladder_arm("A1", city, fam, phis, fleets, aid,
                             f"B8 fine surge grid (walking {'restricted' if walk else 'allowed'}): ladder arm A1, "
                             f"{city}, {fam}, fleets {fleets}, phi {'/'.join(str(float(x)) for x in phis)}, "
                             f"12 series; fills the grid phi 1-3 x walking around B2 and B3.",
                             extra=extra))
    return b.finish(args.blocks_dir)


MATCH_FILE = "dp_matched_guess.json"
MATCH_FACTORS = (0.8, 1.0, 1.25)
MAIN_PHIS = [1.0, 1.5, 2.0, 3.0]
# Scenario names in the tables -> generator family keys.
FAMILY_KEY = {"STRESS": "CURRENT", "LOCALIZED": "LOCALIZED", "CURRENT": "CURRENT"}


def matched_guess_from_pooled(pooled_csv):
    """Per main regime: mean dispatches of OB (A8) and DP (A6) at the default
    settings, from analysis/aggregate.py's pooled table, and their ratio."""
    import csv
    found = {}
    with open(pooled_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            if (r["arm"] not in ("A6", "A8") or r["variant"] != "default"
                    or r["walk_restriction"] != "True"):
                continue
            key = (r["city"], FAMILY_KEY[r["family"]], int(float(r["fleet"])), float(r["phi"]))
            found.setdefault(key, {})[r["arm"]] = float(r["mean_dispatches"])
    regimes = []
    for (city, fam, fleet, phi), d in sorted(found.items()):
        if "A6" not in d or "A8" not in d or d["A6"] <= 0:
            continue
        regimes.append({"city": city, "family": fam, "fleet": fleet, "phi": phi,
                        "ob_dispatches": round(d["A8"], 2), "dp_dispatches": round(d["A6"], 2),
                        "guess": round(d["A8"] / d["A6"], 4)})
    return {"what": "Starting requirement scale for DP matched to OB's dispatch count: "
                    "OB dispatches / DP dispatches per run at the default settings (12 series).",
            "source": "pooled.csv of analysis/reproduce.py over blocks b1 and b2",
            "factors": list(MATCH_FACTORS), "regimes": regimes}


def b7(args):
    cal = Calibration(args)
    path = cal.dir / MATCH_FILE
    if getattr(args, "from_pooled", None):
        _write(path, matched_guess_from_pooled(args.from_pooled))
    if not path.exists():
        raise SystemExit(f"{path} does not exist: give --from-pooled <pooled.csv of blocks b1 and b2>")
    rec = json.loads(path.read_text())
    b = Block("b7", args.out)
    n = 0
    for city in _cities(args):
        fleets = cal.fleets_for(city, "all")
        kap = cal.kappa_fields(city, fleets)
        for r in rec["regimes"]:
            if r["city"] != city or r["fleet"] not in fleets or r["phi"] not in MAIN_PHIS:
                continue
            n += 1
            for fac in rec.get("factors", MATCH_FACTORS):
                theta = round(r["guess"] * fac, 3)
                tag = (f"f{r['fleet']}_phi{r['phi']:g}_m{fac:g}").replace(".", "p")
                aid = f"b7_a6_{city.lower()}_{r['family'].lower()}_{tag}"
                b.add(ladder_arm("A6", city, r["family"], [r["phi"]], [r["fleet"]], aid,
                                 f"B7 DP matched to OB's dispatch count: {city}, {r['family']}, fleet {r['fleet']}, "
                                 f"phi {r['phi']:g}, requirement scale {theta:g} = {fac:g} x guess "
                                 f"{r['guess']:g} (OB {r['ob_dispatches']:g} / DP {r['dp_dispatches']:g} "
                                 f"dispatches per run), 12 series.",
                                 extra={**kap, "REQUIREMENT_SCALE": theta}))
    if n == 0:
        raise SystemExit(f"{path} has no regime for the calibrated fleets")
    return b.finish(args.blocks_dir)


ROUND2_FILE = "dp_matched_round2.json"


def b7b(args):
    """Second sweep for the regimes B7 did not match: explicit scales per regime."""
    cal = Calibration(args)
    path = cal.dir / ROUND2_FILE
    if not path.exists():
        raise SystemExit(f"{path} does not exist")
    rec = json.loads(path.read_text())
    b = Block("b7b", args.out)
    n = 0
    for city in _cities(args):
        fleets = cal.fleets_for(city, "all")
        kap = cal.kappa_fields(city, fleets)
        for r in rec["regimes"]:
            if r["city"] != city or r["fleet"] not in fleets or r["phi"] not in MAIN_PHIS:
                continue
            n += 1
            family = FAMILY_KEY[r["family"]]   # the tables say STRESS, the generator key is CURRENT
            for theta in r["thetas"]:
                tag = (f"f{r['fleet']}_phi{r['phi']:g}_t{theta:g}").replace(".", "p")
                aid = f"b7b_a6_{city.lower()}_{family.lower()}_{tag}"
                b.add(ladder_arm("A6", city, family, [r["phi"]], [r["fleet"]], aid,
                                 f"B7 second sweep, DP matched to OB's dispatch count: {city}, {family}, "
                                 f"fleet {r['fleet']}, phi {r['phi']:g}, requirement scale {theta:g} "
                                 f"(OB {r['ob_dispatches']:g} dispatches per run), 12 series.",
                                 extra={**kap, "REQUIREMENT_SCALE": theta}))
    if n == 0:
        raise SystemExit(f"{path} has no regime for the calibrated fleets")
    return b.finish(args.blocks_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, family=False):
        p.add_argument("--city", choices=CITIES)
        p.add_argument("--out", help="arm directory (default experiments/<block>)")
        p.add_argument("--blocks-dir", help="where <block>.txt goes (default experiments/blocks)")
        p.add_argument("--cal-dir", help="calibration directory (default calibration/)")
        p.add_argument("--fleets", nargs="*", help="CITY=low,mid,stress (overrides fleets_<city>.json)")
        p.add_argument("--kappa-dis", nargs="*", help="value or CITY=value (overrides kappa_<city>.json)")
        p.add_argument("--kappa-normal", nargs="*", help="value or CITY=value")
        if family:
            p.add_argument("--family", required=True, help="scenario family (CURRENT or LOCALIZED)")
        return p

    common(sub.add_parser("b0"))
    common(sub.add_parser("b1"))
    common(sub.add_parser("b2"))
    for n in ("b3", "b4", "b5", "b6", "b8"):
        common(sub.add_parser(n), family=True)
    common(sub.add_parser("b7")).add_argument(
        "--from-pooled", help="pooled.csv of blocks b1 and b2: (re)write calibration/dp_matched_guess.json from it")
    common(sub.add_parser("b7b"))
    sub.add_parser("fe-levels")
    args = ap.parse_args(argv)
    if args.cmd == "b0":
        b0(args)
    elif args.cmd == "b1":
        main_block(args, "b1", "CURRENT")
    elif args.cmd == "b2":
        main_block(args, "b2", "LOCALIZED")
    elif args.cmd in ("b3", "b4", "b5", "b6", "b7", "b7b", "b8"):
        globals()[args.cmd](args)
    else:
        print(json.dumps({k: fe_fields(k) for k in FE_LEVELS}, indent=2))
        print(f"B6 settings ({len(B6_LEVELS)}): {B6_LEVELS}")


if __name__ == "__main__":
    main()
