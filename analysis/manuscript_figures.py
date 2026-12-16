#!/usr/bin/env python3
"""Build the figures of the paper from the aggregate result tables.

Reads tables/all/runs.csv (one row per run) and tables/all/paired.csv, and writes PDF and
PNG files. Needs matplotlib; everything else is standard library.

    python analysis/manuscript_figures.py                 # writes output/figures/
    python analysis/manuscript_figures.py --out some/dir

Figure "requirement_scale": the three rejection rates against the requirement scale theta for
DP and OB (tables/all/frontier/frontier.csv), with the benchmark as a dashed line.

Figure "forecast_error_<city>": distribution over the 12 disruption series of the deviation of
each rejection rate from its value with a perfect forecast, in percentage points, for each
forecast error (rows), for DP and OB (rows of panels) and each rejection rate (columns), at
2,500 vehicles and phi = 2 and 3. The diamond is the mean with a 95% bootstrap interval
(10,000 resamples of the 12 series, fixed seed).

Figure "ladder_steps": distribution over the 12 disruption series of the paired difference in
rejection rate between successive steps of the ladder of comparison policies, at 2,500 vehicles
and phi = 2 and 3, with the mean and the 95% bootstrap interval of tables/all/paired.csv.

Figure "walking_nonlinear_impact": the benchmark in the disrupted zones over the surge level
phi = 1 to 3, with walking allowed and with walking restricted (localized scenario). Columns:
REJ_dis; the paired difference restricted minus allowed in REJ_dis with its 95% bootstrap
interval; busy vehicle-minutes per pickup inside the active disrupted zones. Reads
tables/all/pooled.csv, zone_ops.csv and zone_ops_paired.csv (analysis/run_details.py zone_ops);
skipped while those files or the fine surge grid (block B8) are missing.

Figure "paired_<city>_<scenario>": distribution over the 12 disruption series of the paired
difference in rejection rate between two policies, in percentage points. One row of panels per
pair of policies (DP - BM, OB - BM, OB - DP), one column per rejection rate (overall,
disruption zone, non-disruption zone). Each box holds the 12 per-series differences of one
regime; the diamond is their mean with the 95% bootstrap interval of tables/all/paired.csv.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "tables" / "all"

CITIES = ["Manhattan", "Utrecht"]
FLEETS = {"Manhattan": [2000, 2500, 3000], "Utrecht": [1500, 2500, 3500]}
PHIS = [1.0, 1.5, 2.0, 3.0]
SCEN = {"LOCALIZED": "localized", "STRESS": "stress"}

# The surge level is an ordered quantity, so it is drawn as one hue from light to dark.
# Its position inside each fleet group (left to right) encodes it a second time.
PHI_COLORS = ["#C6DBEF", "#8FBBDD", "#4A90C4", "#1F5A99"]
INK = "#222222"
# Every legend sits in a box with a white background.
LEGEND_BOX = dict(frameon=True, facecolor="white", edgecolor="#999999", framealpha=1.0,
                  fancybox=False)
GRID = "#E6E6E6"

ARMS = {"BM": ("A1", "-"), "DP": ("A6", "default"), "OB": ("A8", "default")}
PAIRS = [("DP", "BM"), ("OB", "BM"), ("OB", "DP")]
METRICS = [  # (title, numerator column, denominator column, metric name in paired.csv)
    (r"$\mathrm{REJ}_{\mathrm{overall}}$", "rejected", "evaluated", "rej_overall_pp"),
    (r"$\mathrm{REJ}_{\mathrm{dis}}$", "disrupted_origin_rejected", "disrupted_origin_requests",
     "rej_disrupted_pp"),
    (r"$\mathrm{REJ}_{\mathrm{non}}$", "non_disrupted_origin_rejected",
     "non_disrupted_origin_requests", "rej_non_disrupted_pp"),
]


def load():
    runs = defaultdict(dict)  # (city, family, fleet, phi, arm, variant) -> {series: row}
    with open(TAB / "runs.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["walk_restriction"] != "True":
                continue
            k = (r["city"], r["family"], int(r["fleet"]), float(r["phi"]), r["arm"], r["variant"])
            runs[k][int(r["series"])] = r
    paired = {}
    with open(TAB / "paired.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["walk_restriction"] != "True" or r["variant"] != "default":
                continue
            k = (r["city"], r["family"], int(r["fleet"]), float(r["phi"]), r["pair"], r["metric"])
            paired[k] = (float(r["mean_diff"]), float(r["ci95_lo"]), float(r["ci95_hi"]))
    return runs, paired


def series_diffs(runs, city, fam, fleet, phi, a, b, num, den):
    ra = runs[(city, fam, fleet, phi) + ARMS[a]]
    rb = runs[(city, fam, fleet, phi) + ARMS[b]]
    rate = lambda r: 100.0 * float(r[num]) / float(r[den])
    return [rate(ra[s]) - rate(rb[s]) for s in sorted(ra) if s in rb]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, labelsize=8)


def fig_paired(runs, paired, city, fam, out):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "mathtext.fontset": "dejavusans"})
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 7.0), sharex=True)
    width, step = 0.16, 0.19
    for i, (a, b) in enumerate(PAIRS):
        for j, (title, num, den, metric) in enumerate(METRICS):
            ax = axes[i][j]
            style(ax)
            ax.axhline(0, color="#666666", linewidth=0.9, linestyle="--", zorder=1)
            for g, fleet in enumerate(FLEETS[city]):
                for h, phi in enumerate(PHIS):
                    x = g + (h - 1.5) * step
                    d = series_diffs(runs, city, fam, fleet, phi, a, b, num, den)
                    bp = ax.boxplot([d], positions=[x], widths=width, patch_artist=True,
                                    medianprops=dict(color=INK, linewidth=1.0),
                                    whiskerprops=dict(color=INK, linewidth=0.8),
                                    capprops=dict(color=INK, linewidth=0.8),
                                    flierprops=dict(marker="o", markersize=2.5, markerfacecolor=PHI_COLORS[h],
                                                    markeredgecolor=INK, markeredgewidth=0.4),
                                    zorder=2)
                    bp["boxes"][0].set(facecolor=PHI_COLORS[h], edgecolor=INK, linewidth=0.7)
                    m, lo, hi = paired[(city, fam, fleet, phi, f"{a}-{b}", metric)]
                    ax.errorbar([x], [m], yerr=[[m - lo], [hi - m]], fmt="D", markersize=3.6,
                                markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.9,
                                ecolor=INK, elinewidth=1.1, capsize=2.2, zorder=4)
            ax.set_xticks(range(3))
            ax.set_xticklabels([f"{n:,}" for n in FLEETS[city]])
            ax.set_xlim(-0.55, 2.55)
            if i == 0:
                ax.set_title(title, fontsize=10, color=INK, pad=6)
            if j == 0:
                ax.set_ylabel(f"{a} $-$ {b} (pp)", fontsize=9, color=INK)
            if i == 2:
                ax.set_xlabel("Fleet size", fontsize=9, color=INK)
    handles = [Patch(facecolor=c, edgecolor=INK, linewidth=0.7, label=rf"$\phi={p:g}$")
               for c, p in zip(PHI_COLORS, PHIS)]
    handles.append(Line2D([0], [0], marker="D", color=INK, markerfacecolor="white", markersize=4,
                          linewidth=1.1, label="Mean, 95% CI"))
    fig.legend(handles=handles, loc="upper center", ncol=5, **LEGEND_BOX, fontsize=9,
               handlelength=1.4, columnspacing=1.4, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.0, w_pad=0.8)
    name = f"paired_{city.lower()}_{SCEN[fam]}"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    return name


LADDER_FLEET = 2500
FE_SETTINGS = [  # (variant in runs.csv, label); the first three are position and onset errors
    ("FE=POS500_T150", "500 m, 150 s"),
    ("FE=POS1000_T300", "1,000 m, 300 s"),
    ("FE=POS2000_T600", "2,000 m, 600 s"),
    ("FE=SIZE_DUR_0P3", "Radius and duration wrong"),
    ("FE=MISS0P25", "25% of disruptions missed"),
    ("FE=MISS0P5", "50% of disruptions missed"),
    ("FE=FA1", "False alarms, 1 per hour"),
    ("FE=FA2", "False alarms, 2 per hour"),
    ("DEMAND_FORECAST_MODE=MISSPECIFIED;PHI_FACTOR=0.5;FE=PHI0P5", r"$\phi$ assumed at half"),
    ("DEMAND_FORECAST_MODE=MISSPECIFIED;PHI_FACTOR=2.0;FE=PHI2P0", r"$\phi$ assumed at twice"),
    ("DEMAND_FORECAST_MODE=ONLINE;FE=ONLINE", r"$\phi$ estimated online"),
]
FE_PHIS = [2.0, 3.0]


def bootstrap_ci(values, rng, n=10000):
    v = np.asarray(values, dtype=float)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fig_forecast_error(runs, city, out):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "mathtext.fontset": "dejavusans"})
    rng = np.random.default_rng(20261203)
    fam, fleet = "LOCALIZED", LADDER_FLEET
    colors = {2.0: PHI_COLORS[2], 3.0: PHI_COLORS[3]}
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 7.6), sharey=True)
    ypos = {k: len(FE_SETTINGS) - 1 - k for k in range(len(FE_SETTINGS))}  # first error on top
    for i, pol in enumerate(("DP", "OB")):
        arm = ARMS[pol][0]
        for j, (title, num, den, _) in enumerate(METRICS):
            ax = axes[i][j]
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.xaxis.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=INK, labelsize=8)
            ax.axvline(0, color="#666666", linewidth=0.9, linestyle="--", zorder=1)
            ax.axhline(ypos[2] - 0.5, color="#999999", linewidth=0.7, zorder=1)
            rate = lambda r: 100.0 * float(r[num]) / float(r[den])
            for k, (var, _) in enumerate(FE_SETTINGS):
                for h, phi in enumerate(FE_PHIS):
                    pf = runs[(city, fam, fleet, phi, arm, "default")]
                    fe = runs[(city, fam, fleet, phi, arm, var)]
                    d = [rate(fe[s]) - rate(pf[s]) for s in sorted(fe) if s in pf]
                    y = ypos[k] + (0.19 if h == 0 else -0.19)
                    bp = ax.boxplot([d], positions=[y], widths=0.3, vert=False, patch_artist=True,
                                    medianprops=dict(color=INK, linewidth=1.0),
                                    whiskerprops=dict(color=INK, linewidth=0.8),
                                    capprops=dict(color=INK, linewidth=0.8),
                                    flierprops=dict(marker="o", markersize=2.5, markerfacecolor=colors[phi],
                                                    markeredgecolor=INK, markeredgewidth=0.4),
                                    zorder=2)
                    bp["boxes"][0].set(facecolor=colors[phi], edgecolor=INK, linewidth=0.7)
                    m = float(np.mean(d))
                    lo, hi = bootstrap_ci(d, rng)
                    ax.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt="D", markersize=3.4,
                                markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.9,
                                ecolor=INK, elinewidth=1.1, capsize=2.0, zorder=4)
            ax.set_yticks([ypos[k] for k in range(len(FE_SETTINGS))])
            ax.set_yticklabels([lab for _, lab in FE_SETTINGS])
            ax.set_ylim(-0.6, len(FE_SETTINGS) - 0.4)
            ax.set_title(f"{pol}: {title}", fontsize=10, color=INK, pad=6)
            if i == 1:
                ax.set_xlabel("Deviation from perfect forecast (pp)", fontsize=8.5, color=INK)
    handles = [Patch(facecolor=colors[p], edgecolor=INK, linewidth=0.7, label=rf"$\phi={p:g}$")
               for p in FE_PHIS]
    handles.append(Line2D([0], [0], marker="D", color=INK, markerfacecolor="white", markersize=4,
                          linewidth=1.1, label="Mean, 95% CI"))
    fig.legend(handles=handles, loc="upper center", ncol=3, **LEGEND_BOX, fontsize=9,
               handlelength=1.4, columnspacing=1.4, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.2, w_pad=0.8)
    name = f"forecast_error_{city.lower()}"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    return name


LADDER_ARMS = {"BM": ("A1", "-"), "FH idle": ("A3", "default"), "FH full": ("A4", "default"),
               "DP idle": ("A5", "default"), "DP full": ("A6", "default"),
               "OB idle": ("A7", "default"), "OB full": ("A8", "default")}
LADDER_STEPS = [  # (label, a, b, pair name in paired.csv); the difference is a - b
    ("Forecast heuristic $-$ BM\n(idle vehicles)", "FH idle", "BM", "FHbench-BM"),
    ("DP $-$ forecast heuristic\n(idle vehicles)", "DP idle", "FH idle", "DPbench-FHbench"),
    ("OB $-$ DP\n(idle vehicles)", "OB idle", "DP idle", "OBbench-DPbench"),
    ("Forecast heuristic:\nadding working vehicles", "FH full", "FH idle", "FHfull-FHbench"),
    ("DP: adding\nworking vehicles", "DP full", "DP idle", "DPfull-DPbench"),
    ("OB: adding\nworking vehicles", "OB full", "OB idle", "OBfull-OBbench"),
    ("DP $-$ forecast heuristic\n(idle and working vehicles)", "DP full", "FH full", "DPfull-FHfull"),
]


def fig_ladder_steps(runs, paired, out):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "mathtext.fontset": "dejavusans"})
    fam, fleet = "LOCALIZED", LADDER_FLEET
    colors = {2.0: PHI_COLORS[2], 3.0: PHI_COLORS[3]}
    n = len(LADDER_STEPS)
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 7.2), sharey=True)
    for i, city in enumerate(CITIES):
        for j, (title, num, den, metric) in enumerate(METRICS):
            ax = axes[i][j]
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.xaxis.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=INK, labelsize=8)
            ax.axvline(0, color="#666666", linewidth=0.9, linestyle="--", zorder=1)
            for sep in (3, 6):  # between the idle-vehicle steps, the working-vehicle steps, the last
                ax.axhline(n - sep - 0.5, color="#999999", linewidth=0.7, zorder=1)
            rate = lambda r: 100.0 * float(r[num]) / float(r[den])
            for k, (_, a, b, pair) in enumerate(LADDER_STEPS):
                for h, phi in enumerate(FE_PHIS):
                    ra = runs[(city, fam, fleet, phi) + LADDER_ARMS[a]]
                    rb = runs[(city, fam, fleet, phi) + LADDER_ARMS[b]]
                    d = [rate(ra[s]) - rate(rb[s]) for s in sorted(ra) if s in rb]
                    y = (n - 1 - k) + (0.19 if h == 0 else -0.19)
                    bp = ax.boxplot([d], positions=[y], widths=0.3, vert=False, patch_artist=True,
                                    medianprops=dict(color=INK, linewidth=1.0),
                                    whiskerprops=dict(color=INK, linewidth=0.8),
                                    capprops=dict(color=INK, linewidth=0.8),
                                    flierprops=dict(marker="o", markersize=2.5, markerfacecolor=colors[phi],
                                                    markeredgecolor=INK, markeredgewidth=0.4),
                                    zorder=2)
                    bp["boxes"][0].set(facecolor=colors[phi], edgecolor=INK, linewidth=0.7)
                    m, lo, hi = paired[(city, fam, fleet, phi, pair, metric)]
                    ax.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt="D", markersize=3.4,
                                markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.9,
                                ecolor=INK, elinewidth=1.1, capsize=2.0, zorder=4)
            ax.set_yticks([n - 1 - k for k in range(n)])
            ax.set_yticklabels([lab for lab, *_ in LADDER_STEPS], fontsize=7.5)
            ax.set_ylim(-0.6, n - 0.4)
            ax.set_title(f"{city}: {title}", fontsize=10, color=INK, pad=6)
            if i == 1:
                ax.set_xlabel("Difference (pp)", fontsize=8.5, color=INK)
    handles = [Patch(facecolor=colors[p], edgecolor=INK, linewidth=0.7, label=rf"$\phi={p:g}$")
               for p in FE_PHIS]
    handles.append(Line2D([0], [0], marker="D", color=INK, markerfacecolor="white", markersize=4,
                          linewidth=1.1, label="Mean, 95% CI"))
    fig.legend(handles=handles, loc="upper center", ncol=3, **LEGEND_BOX, fontsize=9,
               handlelength=1.4, columnspacing=1.4, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.2, w_pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"ladder_steps.{ext}", dpi=300)
    plt.close(fig)
    return "ladder_steps"


RC = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
      "mathtext.fontset": "dejavusans"}
POLICY_COLORS = {"DP": "#C8553D", "OB": "#1F5A99"}
def load_pooled():
    pooled = {}  # (city, family, fleet, phi, arm, variant) -> row
    with open(TAB / "pooled.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["walk_restriction"] != "True":
                continue
            pooled[(r["city"], r["family"], int(r["fleet"]), float(r["phi"]), r["arm"],
                    r["variant"])] = r
    return pooled


FINE_PHIS = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
# Fleet size is ordered (tight, medium, large): one hue from dark to light.
FLEET_COLORS = ["#08306B", "#2F7FBF", "#8CC0E3"]
BURDEN_FLEET = 2500


WALK_SEED = 20261203


def walking_relative(fam="LOCALIZED", n_boot=10000):
    """Relative increase of the pooled REJ_dis of the benchmark caused by the walking restriction.

    (REJ_dis restricted - REJ_dis allowed) / REJ_dis allowed, in %, both rates pooled over the
    12 disruption series (tables/all/zone_ops_runs.csv). Interval: the series are resampled
    together, 10,000 times, and the ratio is recomputed. Returns
    {(city, fleet, phi): (value, lo, hi)}.
    """
    cells = defaultdict(dict)  # (city, fleet, phi) -> series -> {walk: (rejected, requests)}
    with open(TAB / "zone_ops_runs.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["family"] == fam and r["arm"] == "A1":
                key = (r["city"], int(r["fleet"]), float(r["phi"]))
                cells[key].setdefault(int(r["series"]), {})[r["walk_restriction"] == "True"] = (
                    float(r["rejected_dis"]), float(r["requests_dis"]))
    rng = np.random.default_rng(WALK_SEED)
    out = {}
    for key in sorted(cells):
        series = [v for v in cells[key].values() if len(v) == 2]
        if len(series) != 12:
            continue
        a = np.array([[v[False][0], v[False][1], v[True][0], v[True][1]] for v in series])

        def rel(x):
            return 100.0 * ((x[..., 2].sum(-1) / x[..., 3].sum(-1))
                            / (x[..., 0].sum(-1) / x[..., 1].sum(-1)) - 1.0)
        boot = rel(a[rng.integers(0, 12, size=(n_boot, 12))])
        out[key] = (float(rel(a)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    return out


def fig_walking_relative(out, fam="LOCALIZED"):
    """Relative increase in REJ_dis under the walking restriction against the surge level (BM).

    One file per city: walking_relative_impact_<city>.{pdf,png}.
    """
    if not (TAB / "zone_ops_runs.csv").exists():
        print("walking_relative_impact skipped: run analysis/run_details.py zone_ops first")
        return []
    plt.rcParams.update(RC)
    data = walking_relative(fam)
    names = []
    for city in CITIES:
        fig, ax = plt.subplots(figsize=(3.9, 3.0))
        style(ax)
        ax.axhline(0.0, color="#666666", linewidth=0.9, zorder=1)
        for fleet, colour in zip(FLEETS[city], FLEET_COLORS):
            pts = [(phi,) + data[(city, fleet, phi)] for phi in FINE_PHIS if (city, fleet, phi) in data]
            x = [q[0] for q in pts]
            ax.fill_between(x, [q[2] for q in pts], [q[3] for q in pts], color=colour, alpha=0.14,
                            linewidth=0, zorder=2)
            ax.plot(x, [q[1] for q in pts], color=colour, linewidth=1.4, zorder=3)
            for phi, value, lo, hi in pts:
                excludes_zero = lo > 0 or hi < 0
                ax.plot(phi, value, marker="o", markersize=4.8, zorder=4, markeredgewidth=0.9,
                        markerfacecolor=colour if excludes_zero else "white",
                        markeredgecolor="white" if excludes_zero else colour)
        ax.set_xticks(FINE_PHIS)
        ax.set_xticklabels(["1", "1.25", "1.5", "1.75", "2", "2.5", "3"])
        ax.set_xlabel(r"Surge multiplier $\phi$", fontsize=9, color=INK)
        ax.set_ylabel(r"Relative increase in $\mathrm{REJ}_{\mathrm{dis}}$ (%)", fontsize=9, color=INK)
        handles = [Line2D([0], [0], color=c, marker="o", markersize=4.8, linewidth=1.4,
                          markeredgecolor="white", label=f"{fl:,} vehicles")
                   for fl, c in zip(FLEETS[city], FLEET_COLORS)]
        ax.legend(handles=handles, loc="upper right", fontsize=8, handlelength=1.8, **LEGEND_BOX)
        fig.tight_layout()
        name = f"walking_relative_impact_{city.lower()}"
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=300)
        plt.close(fig)
        names.append(name)
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "output" / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs, paired = load()
    pooled = load_pooled()
    for name in fig_walking_relative(out):
        print("wrote", out / (name + ".pdf"))
    print("wrote", out / (fig_ladder_steps(runs, paired, out) + ".pdf"))
    for city in CITIES:
        print("wrote", out / (fig_forecast_error(runs, city, out) + ".pdf"))
    for fam in ("LOCALIZED", "STRESS"):
        for city in CITIES:
            print("wrote", out / (fig_paired(runs, paired, city, fam, out) + ".pdf"))


if __name__ == "__main__":
    main()
