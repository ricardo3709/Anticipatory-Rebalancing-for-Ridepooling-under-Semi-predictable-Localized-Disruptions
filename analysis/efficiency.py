#!/usr/bin/env python3
"""Efficiency, system cost, group, coverage and forecast-error tables.

Functions used by analysis/reproduce.py (each returns a DataFrame):
  efficiency(df)        per regime and arm: loaded / empty / repositioning /
                        total VKT per served request (requests picked up after
                        warm-up, the window the distance is accounted over)
  marginal_vkt(df)      against BM (A1) on the same units: Delta VKT_total /
                        Delta served and Delta VKT_empty / Delta served (ratio
                        of unit sums), bootstrap CI over units; "not defined"
                        when the mean Delta served <= 0
  system_cost(df, R)    mean generalized cost over evaluated requests that
                        ended served or rejected: (served user cost + R x
                        rejected) / (served + rejected), for each R given
  coverage(results)     mean achieved coverage per wave start (coverage.csv.gz)
  protection(pooled)    B6: protection retained = (REJ_dis^BM - REJ_dis^{p,FE})
                        / (REJ_dis^BM - REJ_dis^{p,PF}) from pooled rates
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from aggregate import REGIME
    from paired import N_BOOT, SEED, arm_frames
except ImportError:
    from analysis.aggregate import REGIME
    from analysis.paired import N_BOOT, SEED, arm_frames

KEY = REGIME + ["arm", "variant"]


def efficiency(df):
    rows = []
    for key, g in df.groupby(KEY, dropna=False, sort=True):
        served = float(g["served_after_warmup"].sum())
        rec = dict(zip(KEY, key))
        rec["served_after_warmup"] = int(served)
        for c in ("vkt_loaded_km", "vkt_empty_km", "vkt_reposition_km", "vkt_total_km"):
            rec[c] = float(g[c].astype(float).sum())
            rec[f"{c}_per_served"] = rec[c] / served if served else float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def _ratio_ci(num, den, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n, len(num)))
    s_den = den[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(s_den > 0, num[idx].sum(axis=1) / s_den, np.nan)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def marginal_vkt(df, reference="A1"):
    rows = []
    for key, arms in arm_frames(df).items():
        if reference not in arms:
            continue
        B = arms[reference]
        for arm, A in arms.items():
            if arm == reference:
                continue
            units = sorted(set(A.index) & set(B.index))
            if not units:
                continue
            d_served = (A.loc[units, "served_after_warmup"] - B.loc[units, "served_after_warmup"]).to_numpy(float)
            rec = {**dict(zip(REGIME + ["variant"], key)), "arm": arm, "reference": reference,
                   "units": len(units), "mean_delta_served": float(d_served.mean())}
            for c, name in (("vkt_total_km", "dvkt_total_per_dserved"), ("vkt_empty_km", "dvkt_empty_per_dserved")):
                d = (A.loc[units, c].astype(float) - B.loc[units, c].astype(float)).to_numpy(float)
                if d_served.mean() <= 0:
                    rec[name], rec[f"{name}_ci95"] = "not defined", "not defined"
                else:
                    lo, hi = _ratio_ci(d, d_served)
                    rec[name] = float(d.sum() / d_served.sum())
                    rec[f"{name}_ci95"] = f"[{lo:.4g}, {hi:.4g}]"
            rows.append(rec)
    return pd.DataFrame(rows)


def system_cost(df, rejection_costs):
    rows = []
    for key, g in df.groupby(KEY, dropna=False, sort=True):
        served, rej = float(g["served_user_cost_n"].sum()), float(g["rejected"].sum())
        cost = float(g["served_user_cost_sum"].sum())
        rec = {**dict(zip(KEY, key)), "served": int(served), "rejected": int(rej),
               "unfinished": int(g["unfinished"].sum()),
               "mean_served_user_cost": cost / served if served else float("nan")}
        for R in rejection_costs:
            rec[f"system_cost_R{R:g}"] = (cost + R * rej) / (served + rej) if served + rej else float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def coverage(df):
    rows = []
    for key, g in df.groupby(KEY, dropna=False, sort=True):
        vals = {"coverage_idle": [], "coverage_any": [], "floor_nodes_occupied": []}
        for run in g["run_path"]:
            p = Path(run) / "coverage.csv.gz"
            if not p.exists():
                continue
            with gzip.open(p, "rt", newline="") as fh:
                for r in csv.DictReader(fh):
                    for k in vals:
                        if r.get(k) not in ("", None, "nan"):
                            vals[k].append(float(r[k]))
        rows.append({**dict(zip(KEY, key)), "wave_starts": len(vals["coverage_idle"]),
                     **{f"mean_{k}": (float(np.mean(v)) if v else float("nan")) for k, v in vals.items()}})
    return pd.DataFrame(rows)


def protection(pooled):
    """Protection retained per (regime, arm, FE variant) against the same arm at PF."""
    rows = []
    for key, g in pooled.groupby(REGIME, dropna=False, sort=True):
        bm = g[g["arm"] == "A1"]
        if bm.empty:
            continue
        r_bm = float(bm["rej_disrupted_origin"].iloc[0])
        for arm, ga in g[g["arm"].isin(["A3", "A4", "A5", "A6", "A7", "A8"])].groupby("arm"):
            base = ga[~ga["variant"].str.contains("FE=", na=False)]
            if base.empty:
                continue
            # Reference without forecast error: the default settings. A regime
            # can also hold sensitivity variants (B5) without forecast error.
            default = base[base["variant"] == "default"]
            r_pf = float((default if not default.empty else base)["rej_disrupted_origin"].iloc[0])
            for _, r in ga[ga["variant"].str.contains("FE=", na=False)].iterrows():
                den = r_bm - r_pf
                rows.append({**dict(zip(REGIME, key)), "arm": arm, "variant": r["variant"],
                             "rej_dis_BM": r_bm, "rej_dis_PF": r_pf, "rej_dis_FE": r["rej_disrupted_origin"],
                             "protection_retained": (r_bm - r["rej_disrupted_origin"]) / den if den else float("nan")})
    return pd.DataFrame(rows)
