#!/usr/bin/env python3
"""Rebuild every table and figure from a runs directory.

    python analysis/reproduce.py --results Simulator_Disruption/runs --out results_tables \
        [--rejection-cost 5 20]

--results holds arm directories <ARM_ID>/<run>/ (or a public export of them).
Writes into --out:
  runs.csv               one row per run (analysis/aggregate.py)
  pooled.csv / .tex      request-pooled rates with counts per regime and arm
  groups.csv             the same per request group (origin zone, baseline / surge)
  ladder.csv             pooled rates of the ladder arms A0-A8 side by side
  paired.csv             paired differences with bootstrap CIs (analysis/paired.py)
  paired_summary.csv     "lower in X of N regimes; CI excludes zero in Y of N", per
                         scenario family and variant
  paired_main.tex        DP-BM, OB-BM, OB-DP overall / disrupted / non-disrupted
  efficiency.csv         VKT by state per served request
  marginal_vkt.csv       Delta VKT / Delta served against BM, with CIs
  system_cost.csv        generalized cost incl. rejections, one column per R
  coverage.csv           achieved coverage at wave starts
  protection.csv         B6 protection retained
  exposure.csv           exposure by city x family x phi (analysis/exposure_table.py)
  frontier/              frontier.csv, best_vs_best.csv, frontier.png (analysis/frontier.py);
                         full DP and OB over the requirement scale, per scenario family
  paired_main_<scenario>_<city>.png   forest plots of the main paired differences
Numbers from shortened local runs are meaningless; the pipeline is the same.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import aggregate  # noqa: E402
import efficiency  # noqa: E402
import paired as paired_mod  # noqa: E402

MAIN_PAIRS = ("DP-BM", "OB-BM", "OB-DP")
MAIN_METRICS = ("rej_overall_pp", "rej_disrupted_pp", "rej_non_disrupted_pp")


def _tex(df, path, columns, caption):
    def fmt(v):
        if isinstance(v, float):
            return "--" if not np.isfinite(v) else f"{v:.4g}"
        return str(v).replace("_", r"\_")
    lines = [r"\begin{table}[ht]", r"\centering", f"\\caption{{{caption}}}",
             r"\begin{tabular}{" + "l" * len(columns) + "}", r"\toprule",
             " & ".join(c.replace("_", r"\_") for c in columns) + r" \\", r"\midrule"]
    lines += [" & ".join(fmt(r[c]) for c in columns) + r" \\" for _, r in df.iterrows()]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path(path).write_text("\n".join(lines) + "\n")


def groups_long(pooled):
    rows = []
    for _, r in pooled.iterrows():
        for g in aggregate.GROUPS:
            rows.append({**{k: r[k] for k in aggregate.REGIME + ["arm", "variant"]}, "group": g,
                         "requests": r[f"{g}_requests"], "rejected": r[f"{g}_rejected"],
                         "rejection_rate": r[f"rej_{g}"]})
    return pd.DataFrame(rows)


def ladder(pooled):
    p = pooled[pooled["arm"].str.match(r"^A\d$")]
    if p.empty:
        return p
    return p.pivot_table(index=aggregate.REGIME + ["variant"], columns="arm",
                         values="rej_overall", aggfunc="first").reset_index()


def forest(p, out):
    """One forest plot per scenario family and city: main pairs and metrics,
    default settings, walking-restricted events."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main_rows = p[p["pair"].isin(MAIN_PAIRS) & p["metric"].isin(MAIN_METRICS) & p["walk_restriction"]]
    default = main_rows[main_rows["variant"] == "default"]
    main_rows = default if not default.empty else main_rows
    for (family, city), sel in main_rows.groupby(["family", "city"], sort=True):
        sel = sel.sort_values(["metric", "pair", "fleet", "phi"]).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(7, 0.22 * len(sel) + 1.5))
        y = np.arange(len(sel))
        ax.errorbar(sel["mean_diff"], y, xerr=[sel["mean_diff"] - sel["ci95_lo"], sel["ci95_hi"] - sel["mean_diff"]],
                    fmt="o", ms=3, color="#2b6cb0", ecolor="#2b6cb0", capsize=2)
        ax.axvline(0, color="#888", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r.metric[4:-3]} {r.pair} f{r.fleet} φ{r.phi}" for r in sel.itertuples()], fontsize=6)
        ax.invert_yaxis()
        ax.set_xlabel("paired difference (pp), 95% bootstrap CI")
        ax.set_title(f"{city}, {family}", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"paired_main_{str(family).lower()}_{str(city).lower()}.png", dpi=150)
        plt.close(fig)


def frontier_run_dirs(df):
    """Run directories of the DP-OB frontier (B5): full DP and OB (A6, A8),
    walking-restricted events, at the default settings or with only the
    requirement scale changed, in the regimes where the scale was varied.
    Without such runs, all runs are used."""
    is_theta = df["variant"].str.fullmatch(r"REQUIREMENT_SCALE=[^;]+", na=False)
    sel = df[df["arm"].isin(["A6", "A8"]) & df["walk_restriction"] & ((df["variant"] == "default") | is_theta)]
    swept = set(map(tuple, sel.loc[is_theta.reindex(sel.index), aggregate.REGIME].itertuples(index=False)))
    keep = [tuple(r) in swept for r in sel[aggregate.REGIME].itertuples(index=False)]
    sel = sel[keep]
    return [str(Path(r)) for r in (sel if not sel.empty else df)["run_path"]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rejection-cost", type=float, nargs="+", default=[5.0, 20.0],
                    help="cost per rejected request in USD, the unit of the user cost "
                         "(PW, PV in config.py); two stated values")
    ap.add_argument("--arm-glob", help="only arms whose ARM_ID matches, e.g. 'b1_*,b2_*'")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = aggregate.load_runs(args.results, args.arm_glob)
    df.to_csv(out / "runs.csv", index=False)
    pooled = aggregate.pooled(df)
    pooled.to_csv(out / "pooled.csv", index=False)
    main_cols = aggregate.REGIME[:4] + ["arm", "variant", "units", "evaluated", "rejected", "rej_overall",
                                        "rej_disrupted_origin", "rej_non_disrupted_origin"]
    _tex(pooled[pooled["arm"].isin(["A0", "A1", "A6", "A8"])], out / "pooled.tex", main_cols,
         "Request-pooled rejection rates (counts over all runs of a regime).")
    groups_long(pooled).to_csv(out / "groups.csv", index=False)
    ladder(pooled).to_csv(out / "ladder.csv", index=False)

    p = paired_mod.paired(df)
    p.to_csv(out / "paired.csv", index=False)
    paired_mod.summary(p).to_csv(out / "paired_summary.csv", index=False)
    if not p.empty:
        pm = p[p["pair"].isin(MAIN_PAIRS) & p["metric"].isin(MAIN_METRICS)]
        _tex(pm, out / "paired_main.tex",
             aggregate.REGIME[:4] + ["variant", "pair", "metric", "units", "mean_diff", "ci95_lo", "ci95_hi"],
             "Paired differences (percentage points) with 95\\% bootstrap CIs over series.")
        forest(p, out)

    efficiency.efficiency(df).to_csv(out / "efficiency.csv", index=False)
    efficiency.marginal_vkt(df).to_csv(out / "marginal_vkt.csv", index=False)
    efficiency.system_cost(df, args.rejection_cost).to_csv(out / "system_cost.csv", index=False)
    efficiency.coverage(df).to_csv(out / "coverage.csv", index=False)
    efficiency.protection(pooled).to_csv(out / "protection.csv", index=False)

    import exposure_table
    run_dirs = [str(Path(r)) for r in df["run_path"]]
    expo_dirs = [d for d, a in zip(run_dirs, df["arm_id"]) if "exposure" in str(a)] or run_dirs
    try:
        table = exposure_table.build(expo_dirs)
        pd.DataFrame(table).to_csv(out / "exposure.csv", index=False)
    except AssertionError as exc:
        print(f"[reproduce] exposure table skipped: {exc}")

    import frontier
    runs = frontier._load(frontier_run_dirs(df))
    rows = frontier.build(runs, [])
    (out / "frontier").mkdir(exist_ok=True)
    frontier._write_csv(out / "frontier" / "frontier.csv", [r for r, _ in rows])
    frontier._write_csv(out / "frontier" / "best_vs_best.csv", frontier.best_vs_best(rows))
    frontier.plot(rows, out / "frontier" / "frontier.png")
    print(f"{len(df)} runs, {len(pooled)} regime-arm rows, {len(p)} paired rows -> {out}")


if __name__ == "__main__":
    main()
