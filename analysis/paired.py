#!/usr/bin/env python3
"""Paired differences over replication units with bootstrap CIs.

    python analysis/paired.py --runs-csv <out>/runs.csv --out <dir>

For every base regime (city, family, fleet, phi, walking, run length), every
variant and every policy pair (DP-BM, OB-BM, OB-DP and the ladder steps),
the per-unit differences a - b over the units (day, series, repeat) both
arms share, for: overall / disrupted-origin / non-disrupted-origin rejection
(percentage points), mean served user cost, total VKT. Reported: mean, 95%
percentile bootstrap CI (10,000 resamples of units, seed 0), Wilcoxon
signed-rank p-value, and the number of units. Arms without forecasts (A0,
A1, A2) have variant "-" and are paired with every variant.

paired_summary.csv: per scenario family, walking condition, variant, pair and
metric, over regimes: N regimes, X with a negative mean (a better than b for
rejection), Y whose CI excludes zero (split into lower and higher).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from aggregate import REGIME
except ImportError:  # imported as analysis.paired
    from analysis.aggregate import REGIME

N_BOOT = 10_000
SEED = 0
# (name, a, b): difference a - b.
PAIRS = [
    ("DP-BM", "A6", "A1"), ("OB-BM", "A8", "A1"), ("OB-DP", "A8", "A6"),
    ("BM-none", "A1", "A0"),
    ("reactive-BM", "A2", "A1"),
    ("FHbench-BM", "A3", "A1"),
    ("FHfull-FHbench", "A4", "A3"),
    ("DPbench-FHbench", "A5", "A3"),
    ("DPfull-DPbench", "A6", "A5"),
    ("DPfull-FHfull", "A6", "A4"),
    ("OBbench-DPbench", "A7", "A5"),
    ("OBfull-OBbench", "A8", "A7"),
]
METRICS = {
    "rej_overall_pp": lambda g: 100.0 * g["rejected"] / g["evaluated"],
    "rej_disrupted_pp": lambda g: 100.0 * g["disrupted_origin_rejected"] / g["disrupted_origin_requests"],
    "rej_non_disrupted_pp": lambda g: 100.0 * g["non_disrupted_origin_rejected"] / g["non_disrupted_origin_requests"],
    "served_user_cost_mean": lambda g: g["served_user_cost_sum"] / g["served_user_cost_n"],
    "vkt_total_km": lambda g: g["vkt_total_km"].astype(float),
}


def bootstrap_ci(diffs, n=N_BOOT, seed=SEED):
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(diffs):
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 2 or np.allclose(d, 0):
        return float("nan")
    from scipy.stats import wilcoxon
    try:
        return float(wilcoxon(d).pvalue)
    except ValueError:
        return float("nan")


def arm_frames(df):
    """{(regime..., variant): {arm: frame indexed by unit}} with '-' arms copied to every variant."""
    out = {}
    for key, g in df.groupby(REGIME, dropna=False, sort=True):
        variants = sorted(set(g["variant"]) - {"-"}) or ["-"]
        for v in variants:
            sel = g[(g["variant"] == v) | (g["variant"] == "-")]
            # The same arm can appear twice in one regime (e.g. a b3 cell that
            # equals a b1 case); identical configurations give identical runs,
            # so the first is kept.
            out[(*key, v)] = {a: x.drop_duplicates("unit").set_index("unit")
                              for a, x in sel.groupby("arm")}
    return out


def paired(df, pairs=PAIRS):
    rows = []
    for key, arms in arm_frames(df).items():
        for name, a, b in pairs:
            if a not in arms or b not in arms:
                continue
            A, B = arms[a], arms[b]
            units = sorted(set(A.index) & set(B.index))
            if not units:
                continue
            for metric, fn in METRICS.items():
                diffs = (fn(A.loc[units]) - fn(B.loc[units])).to_numpy(dtype=float)
                lo, hi = bootstrap_ci(diffs)
                fin = diffs[np.isfinite(diffs)]
                rows.append({**dict(zip(REGIME + ["variant"], key)), "pair": name, "a": a, "b": b,
                             "metric": metric, "units": int(len(fin)),
                             "mean_diff": float(np.mean(fin)) if len(fin) else float("nan"),
                             "ci95_lo": lo, "ci95_hi": hi, "wilcoxon_p": wilcoxon_p(diffs),
                             "ci_excludes_zero": bool(np.isfinite(lo) and (lo > 0 or hi < 0))})
    return pd.DataFrame(rows)


def summary(p):
    """"Lower in X of N regimes" per scenario, walking condition, variant, pair and metric.

    Regimes are counted within one scenario family and one variant, so the
    main comparison (variant "default"), the sensitivity variants and the
    forecast-error levels each have their own statement.
    """
    if p.empty:
        return pd.DataFrame()
    rows = []
    keys = ["family", "walk_restriction", "variant", "pair", "metric"]
    for key, g in p.groupby(keys, dropna=False, sort=True):
        family, walk, variant, pair, metric = key
        neg, sig = int((g["mean_diff"] < 0).sum()), int(g["ci_excludes_zero"].sum())
        sig_neg = int((g["ci_excludes_zero"] & (g["mean_diff"] < 0)).sum())
        sig_pos = int((g["ci_excludes_zero"] & (g["mean_diff"] > 0)).sum())
        rows.append({**dict(zip(keys, key)), "regimes": len(g),
                     "negative_mean": neg, "positive_mean": int((g["mean_diff"] > 0).sum()),
                     "ci_excludes_zero": sig, "significantly_lower": sig_neg, "significantly_higher": sig_pos,
                     "statement": f"{family}, {variant}{'' if walk else ', walking allowed'}: {pair} {metric} "
                                  f"lower in {neg} of {len(g)} regimes; CI excludes zero in {sig} of {len(g)} "
                                  f"({sig_neg} lower, {sig_pos} higher)"})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    df = pd.read_csv(args.runs_csv, dtype={"unit": str, "variant": str})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    p = paired(df)
    p.to_csv(out / "paired.csv", index=False)
    summary(p).to_csv(out / "paired_summary.csv", index=False)
    print(f"{len(p)} paired rows -> {out / 'paired.csv'}")


if __name__ == "__main__":
    main()
