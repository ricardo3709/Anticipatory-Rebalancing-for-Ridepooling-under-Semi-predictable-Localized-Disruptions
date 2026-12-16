#!/usr/bin/env python3
"""Plotting utilities for the disruption paper.

Run as:
    python plot_all.py <plot_name> [--city Manhattan|Utrecht] [other args]
    python plot_all.py all_paper [--nci-results-dir PATH]

Available plots:
    all_paper            Reproduce the eight figures currently used by the paper.
    error_confidence     Paired forecast-error vs perfect-prediction boxplots
                         with bootstrap confidence intervals.
    nodes                Node hierarchy + meeting points (original Manhattan figure).
    disruption_series    Map of all disruptions in a series + Gantt timeline (plot q).
    zone_opp_cost        Recorded opportunity cost of disruption and non-disruption zones;
                         use --zone-opp-time predicted|onset|finish.
    method_bars          Three-method grouped bars for core performance metrics.
    pareto               Relative Pareto: Dis-Rej vs Non-Dis-Rej, three-method trajectories.
    regime_heatmap       Fleet x epsilon heatmap of DP/OB gains vs Non-Anti,
                         or OB gains vs DP.
    rejection_boxplots   12-series rejection-rate distributions by method.
    rejection_series     Accumulated rejected requests over one disruption series.
    source_depletion     Single-city DP vs OB rho_SIW line plot.
    source_depletion_combined
                         Matched Manhattan/Utrecht rho_SIW panels, saved separately.
    surge_injections     Disruption map/timeline sized by injected surge requests.
    source_flow          Source-zone to disruption-zone flow, DP vs OB,
                         or one direct-pickle flow with --stat-pickle.
    vehicle_snapshot     Fleet position snapshots (predicted vs onset) for one disruption.
    rebalance_schedule   Rebalance routes for vehicles committed to one disruption.
"""

import argparse
import gc
import glob
import os
import pickle
import re
import sys
from urllib.parse import quote

# The plotting script lives one level below NCI_results/.  Add both the
# simulator root (for `import src...`) and repository root (for
# `import Simulator_Disruption...`) to the module search path.
_SCRIPT_PATH = os.path.abspath(__file__)
_NCI_RESULTS_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_PATH))
_SIMULATOR_ROOT = os.path.dirname(_NCI_RESULTS_ROOT)
_REPOSITORY_ROOT = os.path.dirname(_SIMULATOR_ROOT)
sys.path.insert(0, _SIMULATOR_ROOT)
sys.path.insert(0, _REPOSITORY_ROOT)

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patches import Patch, PathPatch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox

from Simulator_Disruption.NCI_results.scripts.reconstruct_served_user_cost import (
    average_realized_served_user_cost_from_records,
)

try:
    import contextily as ctx
except ModuleNotFoundError:
    ctx = None

try:
    import geopandas as gpd
except ModuleNotFoundError:
    gpd = None


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
NCI_RESULTS_ROOT = os.path.dirname(SCRIPT_DIR)
PROJECT_ROOT = os.path.dirname(NCI_RESULTS_ROOT)
FIGURES_DIR = os.path.join(SCRIPT_DIR, "figures")
CARTO_BASEMAP_API_KEY = os.environ.get("CARTO_BASEMAP_API_KEY", "").strip()

ACTIVE_PREDICTION_ERROR = False
ACTIVE_EPS1 = False
PREDICTION_ERROR_OUTPUT_SUFFIX = "_prediction_error"
EPS1_OUTPUT_SUFFIX = "_eps1"


# Method directory keys (substring of the processed_results folder name) plus
# the labels and markers used across all method-comparison plots.
METHODS = [
    {"key": "non_anticipatory",
     "label": "Non-Anti", "marker": "o"},
    {"key": "disruption_priority",
     "label": "DP",       "marker": "s"},
    {"key": "overall_balance_system_shortage",
     "label": "OB",       "marker": "D"},
]


REGIME_HEATMAP_METRICS = {
    "avg_improvement": {
        "title": (
            "{target_label} relative overall rejection improvement vs "
            "{baseline_label}"
        ),
        "colorbar": (
            "Overall rejection improvement vs {baseline_label} (%)"
        ),
        "annotation_fmt": "{:.1f}",
    },
    "save_per_dispatch": {
        "title": "{target_label} disrupted requests saved per dispatch",
        "colorbar": "Disrupted requests saved per {target_label} dispatch",
        "annotation_fmt": "{:.2f}",
    },
}

REGIME_HEATMAP_COMPARISONS = {
    "method_vs_non_anti": {
        "baseline_method_key": "non_anticipatory",
        "target_method_key": None,
    },
    "ob_vs_dp": {
        "baseline_method_key": "disruption_priority",
        "target_method_key": "overall_balance_system_shortage",
    },
}


SOURCE_DEPLETION_SUMMARY_CSV = os.path.join(
    NCI_RESULTS_ROOT,
    "processed_results",
    "source_depletion_share",
    "source_depletion_share_summary.csv",
)
SOURCE_DEPLETION_POLICIES = {
    "DP": {"color": "#d62728", "marker": "s"},
    "OB": {"color": "#1f77b4", "marker": "o"},
}
SOURCE_DEPLETION_LINESTYLES = (
    "-",
    "--",
    "-.",
    ":",
    (0, (5, 2, 1, 2)),
    (0, (3, 1, 1, 1, 1, 1)),
)
SOURCE_DEPLETION_LABEL_FONTSIZE = 21
SOURCE_DEPLETION_TICK_FONTSIZE = 17
SOURCE_DEPLETION_LEGEND_FONTSIZE = 17
SOURCE_DEPLETION_PANEL_WIDTH = 6.6
SOURCE_DEPLETION_PANEL_GAP = 0.30
SOURCE_DEPLETION_LEGEND_WIDTH = 2.7
SOURCE_DEPLETION_FIGURE_HEIGHT = 6.0

# Simulation timeline (matches src/simulator/config.py)
WARMUP_DURATION = 1800.0       # 30 minutes
SIMULATION_DURATION = 7200.0   # 2 hours of disruption-active window
COOLDOWN_DURATION = 3600.0     # 60 minutes


CITY_DATA = {
    "Manhattan": {
        "nodes_pickle": os.path.join(PROJECT_ROOT, "NYC", "Manhattan_Nodes.pickle"),
        "all_path_matrix_npy": os.path.join(
            PROJECT_ROOT, "NYC", "NYC_Manhattan_AllPathMatrix.npy"),
        "hierarchy_csv": os.path.join(
            PROJECT_ROOT, "NYC", "NYC_Manhattan_node_hierarchy.csv"),
        "meeting_points_csv": os.path.join(
            PROJECT_ROOT, "NYC", "NYC_Manhattan_Meeting_Points_SRS.csv"),
        "disruption_series_dir": os.path.join(
            PROJECT_ROOT, "NYC", "disruption_series"),
        "disruption_series_prefix": "NYC_Manhattan_disruptions_series_",
        "utm_epsg": 32618,
        "figsize_map": (11, 11),
        "box_aspect": 3 / 2,
    },
    "Utrecht": {
        "nodes_pickle": os.path.join(
            PROJECT_ROOT, "Utrecht", "Utrecht_Nodes_Zone.pickle"),
        "all_path_matrix_npy": os.path.join(
            PROJECT_ROOT, "Utrecht", "Utrecht_AllPathMatrix_NEW.npy"),
        "hierarchy_csv": os.path.join(
            PROJECT_ROOT, "Utrecht", "Utrecht_node_hierarchy.csv"),
        "meeting_points_csv": None,
        "disruption_series_dir": os.path.join(
            PROJECT_ROOT, "Utrecht", "disruption_series"),
        "disruption_series_prefix": "Utrecht_disruptions_series_",
        "utm_epsg": 32631,
        "figsize_map": (12, 10),
        "box_aspect": 1.0,
    },
}


# ---------------------------------------------------------------------------
# Reusable basemap helpers
# ---------------------------------------------------------------------------

def load_nodes_gdf(city):
    """Load all city nodes as a GeoDataFrame in Web Mercator (EPSG:3857)."""
    if gpd is None:
        raise ModuleNotFoundError(
            "geopandas is required for map plots but is not installed."
        )
    info = CITY_DATA[city]
    with open(info["nodes_pickle"], "rb") as f:
        nodes_df = pickle.load(f)

    rows = []
    for _, row in nodes_df.iterrows():
        nid = int(row["node_id"])
        rows.append({
            "node": nid,
            "lon": float(row["longitude"]),
            "lat": float(row["latitude"]),
        })
    gdf = gpd.GeoDataFrame(
        rows,
        geometry=gpd.points_from_xy(
            [r["lon"] for r in rows],
            [r["lat"] for r in rows],
        ),
        crs="EPSG:4326",
    ).to_crs(epsg=3857)
    return gdf


def setup_basemap(ax, bounds_gdf, pad_ratio=0.05):
    """Standard basemap: CartoDB Positron + faint grey overlay.

    The caller is responsible for hiding axes and locking aspect if desired —
    keeping this function pure means the same style works for both pure-map
    plots and combined map/timeline figures.
    """
    xmin, ymin, xmax, ymax = bounds_gdf.total_bounds
    padx, pady = (xmax - xmin) * pad_ratio, (ymax - ymin) * pad_ratio
    ax.set_xlim(xmin - padx, xmax + padx)
    ax.set_ylim(ymin - pady, ymax + pady)

    if ctx is None:
        raise ModuleNotFoundError(
            "contextily is required for map plots but is not installed."
        )
    source = ctx.providers.CartoDB.Positron
    if CARTO_BASEMAP_API_KEY:
        source = source.copy()
        source["url"] += "?key=" + quote(CARTO_BASEMAP_API_KEY, safe="")
    try:
        ctx.add_basemap(
            ax,
            source=source,
            crs=bounds_gdf.crs,
            attribution_size=5,
            alpha=0.9,
            zorder=0,
        )
    except Exception:
        if CARTO_BASEMAP_API_KEY:
            # HTTP errors can include the credential-bearing tile URL.
            raise RuntimeError(
                "Could not load the CARTO basemap; check the API key and network."
            ) from None
        raise
    ax.add_patch(plt.Rectangle(
        (xmin - padx, ymin - pady),
        (xmax + padx) - (xmin - padx),
        (ymax + pady) - (ymin - pady),
        facecolor="lightgrey",
        alpha=0.05,
        zorder=1,
    ))


# ---------------------------------------------------------------------------
# Raw NCI result-source helpers
# ---------------------------------------------------------------------------


def _configure_carto_key_file(path):
    """Read a CARTO key without including the credential in output or logs."""
    global CARTO_BASEMAP_API_KEY
    with open(os.path.expanduser(path), encoding="utf-8") as key_file:
        key = key_file.read().strip()
    if not key:
        raise ValueError("The CARTO API key file is empty.")
    CARTO_BASEMAP_API_KEY = key


# ---------------------------------------------------------------------------
# Plot: shortage-inducing withdrawal share by fleet size and surge epsilon
# ---------------------------------------------------------------------------

def _load_source_depletion_summary(city, csv_path):
    """Load and validate the DP/OB SIW summary rows for one city."""
    csv_path = os.path.abspath(os.path.expanduser(csv_path))
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"Source-depletion summary CSV does not exist: {csv_path}"
        )

    data = pd.read_csv(csv_path)
    required = {
        "city",
        "policy",
        "fleet_size",
        "surge_epsilon",
        "rho_siw_mean",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            "Source-depletion summary is missing columns: "
            f"{sorted(missing)}"
        )

    data = data[
        (data["city"] == city)
        & data["policy"].isin(SOURCE_DEPLETION_POLICIES)
    ].copy()
    if data.empty:
        raise ValueError(
            f"No DP/OB source-depletion rows found for city={city!r} in "
            f"{csv_path}"
        )

    numeric_columns = ("fleet_size", "surge_epsilon", "rho_siw_mean")
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    invalid_numeric = ~np.isfinite(data[list(numeric_columns)]).all(axis=1)
    if invalid_numeric.any():
        bad_rows = data.index[invalid_numeric].tolist()
        raise ValueError(
            "Source-depletion summary contains non-numeric or non-finite "
            f"plot values at row(s): {bad_rows}"
        )

    duplicate_keys = ["policy", "fleet_size", "surge_epsilon"]
    duplicates = data.duplicated(duplicate_keys, keep=False)
    if duplicates.any():
        duplicate_values = (
            data.loc[duplicates, duplicate_keys]
            .drop_duplicates()
            .to_dict("records")
        )
        raise ValueError(
            "Source-depletion summary contains duplicate policy/fleet/"
            f"epsilon rows for {city}: {duplicate_values}"
        )

    policy_combos = {
        policy: {
            (int(row["fleet_size"]), float(row["surge_epsilon"]))
            for _, row in data[data["policy"] == policy].iterrows()
        }
        for policy in SOURCE_DEPLETION_POLICIES
    }
    missing_policies = [
        policy for policy, combos in policy_combos.items() if not combos
    ]
    if missing_policies:
        raise ValueError(
            f"Source-depletion summary has no rows for {missing_policies} "
            f"in {city}."
        )
    if policy_combos["DP"] != policy_combos["OB"]:
        raise ValueError(
            "DP and OB source-depletion rows do not cover the same "
            f"fleet/epsilon combinations for {city}."
        )

    if (
        (data["rho_siw_mean"] < -1e-12)
        | (data["rho_siw_mean"] > 1.0 + 1e-12)
    ).any():
        raise ValueError("rho_siw_mean must be a share between 0 and 1.")

    data["fleet_size"] = data["fleet_size"].astype(int)
    return data.sort_values(
        ["policy", "surge_epsilon", "fleet_size"]
    ).reset_index(drop=True)


def _source_depletion_epsilon_styles(data_frames):
    epsilon_values = sorted({
        float(epsilon)
        for data in data_frames
        for epsilon in data["surge_epsilon"].unique()
    })
    if len(epsilon_values) > len(SOURCE_DEPLETION_LINESTYLES):
        raise ValueError(
            "Too many surge_epsilon values for the configured line styles: "
            f"{len(epsilon_values)} > {len(SOURCE_DEPLETION_LINESTYLES)}"
        )
    return epsilon_values, dict(zip(
        epsilon_values,
        SOURCE_DEPLETION_LINESTYLES,
    ))


def _draw_source_depletion_panel(ax, data, epsilon_values,
                                  epsilon_styles, show_ylabel=True,
                                  show_legend=True):
    """Draw one city panel using shared policy and epsilon encodings."""
    fleets = sorted(data["fleet_size"].unique())
    if len(fleets) > 1:
        minimum_fleet_spacing = float(np.min(np.diff(fleets)))
    else:
        minimum_fleet_spacing = max(abs(float(fleets[0])), 1.0)
    relative_offsets = (
        np.zeros(1)
        if len(epsilon_values) == 1
        else np.linspace(-0.04, 0.04, len(epsilon_values))
    )
    epsilon_offsets = dict(zip(
        epsilon_values,
        relative_offsets * minimum_fleet_spacing,
    ))

    for policy, policy_style in SOURCE_DEPLETION_POLICIES.items():
        policy_data = data[data["policy"] == policy]
        for epsilon in epsilon_values:
            series = policy_data[np.isclose(
                policy_data["surge_epsilon"].astype(float),
                float(epsilon),
            )].sort_values("fleet_size")
            if series.empty:
                continue
            ax.plot(
                series["fleet_size"] + epsilon_offsets[epsilon],
                series["rho_siw_mean"],
                color=policy_style["color"],
                marker=policy_style["marker"],
                linestyle=epsilon_styles[epsilon],
                linewidth=2.0,
                markersize=7.5,
                markerfacecolor=policy_style["color"],
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=3,
            )

    ax.set_xticks(fleets)
    ax.set_xlabel("Fleet size", fontsize=SOURCE_DEPLETION_LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=SOURCE_DEPLETION_TICK_FONTSIZE)
    if show_ylabel:
        ax.set_ylabel(
            r"level of source-zone depletion $\rho_{\mathrm{SIW}}$",
            fontsize=SOURCE_DEPLETION_LABEL_FONTSIZE,
        )
    else:
        ax.set_ylabel("")
    ax.set_xlim(
        float(fleets[0]) - minimum_fleet_spacing * 0.12,
        float(fleets[-1]) + minimum_fleet_spacing * 0.12,
    )
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if not show_legend:
        return

    policy_handles = [
        Line2D(
            [0], [0],
            color=style["color"],
            marker=style["marker"],
            linestyle="-",
            linewidth=2.0,
            markersize=7.5,
            label=policy,
        )
        for policy, style in SOURCE_DEPLETION_POLICIES.items()
    ]
    epsilon_handles = [
        Line2D(
            [0], [0],
            color="black",
            linestyle=epsilon_styles[epsilon],
            linewidth=2.0,
            label=rf"$\phi={float(epsilon):g}$",
        )
        for epsilon in epsilon_values
    ]
    legend_style = {
        "fontsize": SOURCE_DEPLETION_LEGEND_FONTSIZE,
        "title_fontsize": SOURCE_DEPLETION_LEGEND_FONTSIZE,
        "frameon": True,
        "fancybox": False,
        "edgecolor": "black",
        "facecolor": "white",
        "framealpha": 1.0,
        "borderaxespad": 0.0,
    }
    policy_legend = ax.legend(
        handles=policy_handles,
        title="Policy",
        loc="upper left",
        bbox_to_anchor=(1.03, 1.0),
        **legend_style,
    )
    ax.add_artist(policy_legend)
    ax.legend(
        handles=epsilon_handles,
        title="Level of\nAdditional Demand",
        loc="upper left",
        bbox_to_anchor=(1.03, 0.65),
        **legend_style,
    )


def _source_depletion_summary_path():
    if not ACTIVE_PREDICTION_ERROR and not ACTIVE_EPS1:
        return SOURCE_DEPLETION_SUMMARY_CSV
    root, ext = os.path.splitext(SOURCE_DEPLETION_SUMMARY_CSV)
    suffix = (
        PREDICTION_ERROR_OUTPUT_SUFFIX
        if ACTIVE_PREDICTION_ERROR
        else EPS1_OUTPUT_SUFFIX
    )
    return f"{root}{suffix}{ext}"


def plot_source_depletion_combined(csv_path=None):
    """Build matched city panels with an external legend area on the right.

    The right export includes additional canvas width for its legends. Equal
    export heights and fixed margins preserve equal plot areas in the paper.
    """
    csv_path = csv_path or _source_depletion_summary_path()
    cities = ("Manhattan", "Utrecht")
    city_data = {
        city: _load_source_depletion_summary(city, csv_path)
        for city in cities
    }
    epsilon_values, epsilon_styles = _source_depletion_epsilon_styles(
        city_data.values()
    )

    left_margin = 0.14 * SOURCE_DEPLETION_PANEL_WIDTH
    plot_width = 0.83 * SOURCE_DEPLETION_PANEL_WIDTH
    plot_right = (
        left_margin + 2 * plot_width + SOURCE_DEPLETION_PANEL_GAP
    )
    figure_width = (
        plot_right + 0.03 * SOURCE_DEPLETION_PANEL_WIDTH
        + SOURCE_DEPLETION_LEGEND_WIDTH
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(figure_width, SOURCE_DEPLETION_FIGURE_HEIGHT),
        sharey=True,
    )
    for panel_idx, (ax, city) in enumerate(zip(axes, cities)):
        _draw_source_depletion_panel(
            ax,
            city_data[city],
            epsilon_values,
            epsilon_styles,
            show_ylabel=(panel_idx == 0),
            show_legend=(panel_idx == 1),
        )
        ax.tick_params(
            axis="y", which="both",
            left=(panel_idx == 0), labelleft=(panel_idx == 0),
        )

    maximum_share = max(
        float(data["rho_siw_mean"].max())
        for data in city_data.values()
    )
    y_padding = max(0.015, maximum_share * 0.04)
    axes[0].set_ylim(-y_padding, maximum_share + y_padding)
    fig.subplots_adjust(
        left=left_margin / figure_width,
        right=plot_right / figure_width,
        bottom=0.16, top=0.97,
        wspace=SOURCE_DEPLETION_PANEL_GAP / plot_width,
    )
    return fig


# ---------------------------------------------------------------------------
# Plot h: regime heatmap — separate city figures with a shared color scale
# ---------------------------------------------------------------------------

def _method_label(method_key):
    for method in METHODS:
        if method["key"] == method_key:
            return method["label"]
    raise ValueError(f"Unknown method key: {method_key}")


def _regime_heatmap_value(baseline_row, target_row, metric):
    if metric == "avg_improvement":
        base = float(baseline_row["system_rejection_rate_pct"])
        target = float(target_row["system_rejection_rate_pct"])
        if not np.isfinite(base) or abs(base) <= 1e-12:
            return np.nan
        return (base - target) / base * 100.0

    if metric == "save_per_dispatch":
        saved = (
            float(baseline_row["disrupted_origin_rejected_requests_mean"])
            - float(target_row["disrupted_origin_rejected_requests_mean"])
        )
        dispatches = float(target_row["disruption_dispatch_count_mean"])
        if not np.isfinite(dispatches) or abs(dispatches) <= 1e-12:
            return np.nan
        return saved / dispatches

    raise ValueError(f"Unknown regime heatmap metric: {metric}")


def _regime_heatmap_methods(comparison, method_key):
    if comparison not in REGIME_HEATMAP_COMPARISONS:
        raise ValueError(
            "comparison must be one of "
            f"{sorted(REGIME_HEATMAP_COMPARISONS)}"
        )

    comparison_info = REGIME_HEATMAP_COMPARISONS[comparison]
    baseline_method_key = comparison_info["baseline_method_key"]
    fixed_target = comparison_info["target_method_key"]
    target_method_key = fixed_target or method_key

    if target_method_key is None:
        raise ValueError(
            "method_key is required for comparison='method_vs_non_anti'."
        )
    if comparison == "method_vs_non_anti" and (
            target_method_key == baseline_method_key):
        raise ValueError(
            "method_vs_non_anti uses Non-Anti as the baseline; choose DP or "
            "OB."
        )
    if fixed_target is not None and method_key not in {None, fixed_target}:
        raise ValueError(
            f"comparison={comparison!r} fixes the target method to "
            f"{_method_label(fixed_target)}; do not select "
            f"{_method_label(method_key)}."
        )
    return baseline_method_key, target_method_key


def _load_regime_heatmap_panel(
    city,
    metric,
    target_method_key,
    baseline_method_key="non_anticipatory",
):
    method_keys = (baseline_method_key, target_method_key)
    required = {
        "surge_epsilon",
        "fleet_size",
        "system_rejection_rate_pct",
    }
    if metric == "save_per_dispatch":
        required.update({
            "disrupted_origin_rejected_requests_mean",
            "disruption_dispatch_count_mean",
        })

    frames = []
    combo_sets = []
    for method_key in method_keys:
        method_data = _load_method_aggregated(city, method_key).copy()
        missing = required.difference(method_data.columns)
        if missing:
            raise ValueError(
                f"{method_key} results for {city} are missing columns "
                f"required for regime_heatmap metric={metric!r}: "
                f"{sorted(missing)}"
            )
        method_data["method_key"] = method_key
        frames.append(method_data)
        combo_sets.append({
            (int(row["fleet_size"]), float(row["surge_epsilon"]))
            for _, row in method_data.iterrows()
        })

    data = pd.concat(frames, ignore_index=True)
    combos = set.intersection(*combo_sets) if combo_sets else set()
    if not combos:
        raise ValueError(
            f"No common (fleet, epsilon) cells for {city}: "
            f"{_method_label(baseline_method_key)} vs "
            f"{_method_label(target_method_key)}."
        )

    fleets = sorted({fleet for fleet, _ in combos})
    epss = sorted({eps for _, eps in combos})
    values = np.full((len(fleets), len(epss)), np.nan)

    for r, fleet in enumerate(fleets):
        for c, eps in enumerate(epss):
            panel = data[
                (data["fleet_size"].astype(int) == int(fleet))
                & np.isclose(data["surge_epsilon"].astype(float), float(eps))
            ]
            baseline = panel[
                panel["method_key"] == baseline_method_key
            ]
            target = panel[panel["method_key"] == target_method_key]
            if baseline.empty or target.empty:
                continue
            values[r, c] = _regime_heatmap_value(
                baseline.iloc[0], target.iloc[0], metric,
            )

    return {
        "city": city,
        "fleets": fleets,
        "epss": epss,
        "values": values,
    }


def _annotate_regime_heatmap(ax, image, values, fmt):
    cmap = image.cmap
    norm = image.norm
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            value = values[r, c]
            if not np.isfinite(value):
                ax.text(c, r, "NA", ha="center", va="center",
                        fontsize=14, color="dimgrey")
                continue
            rgba = cmap(norm(value))
            luminance = (
                0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            )
            text_color = "white" if luminance < 0.45 else "black"
            ax.text(
                c, r, fmt.format(value),
                ha="center", va="center",
                fontsize=14, color=text_color,
            )


def plot_regime_heatmap(cities=("Manhattan", "Utrecht"),
                        metric="avg_improvement",
                        method_key="overall_balance_system_shortage",
                        comparison="method_vs_non_anti"):
    """Return one fleet x epsilon heatmap figure per city.

    All cities share the same color normalization. Only the first city keeps
    the fleet-size axis label, and only the last city has a colorbar. Compact
    canvases preserve equal plot sizes for adjacent manuscript subfigures.

    By default, the baseline is Non-Anti and method_key selects DP or OB. With
    comparison="ob_vs_dp", the baseline is DP and the target is OB. The
    avg_improvement metric is the relative improvement in system rejection
    rate from the baseline to the target within the same city, fleet, and
    epsilon cell. The optional save_per_dispatch metric is available only for
    the Non-Anti comparison and reports disrupted-origin requests saved per
    target-method disruption dispatch.
    """
    if metric not in REGIME_HEATMAP_METRICS:
        raise ValueError(
            f"metric must be one of {sorted(REGIME_HEATMAP_METRICS)}"
        )
    baseline_method_key, target_method_key = _regime_heatmap_methods(
        comparison, method_key,
    )
    if comparison == "ob_vs_dp" and metric == "save_per_dispatch":
        raise ValueError(
            "save_per_dispatch is defined only for method_vs_non_anti; use "
            "avg_improvement for ob_vs_dp."
        )

    panels = [
        _load_regime_heatmap_panel(
            city,
            metric,
            target_method_key=target_method_key,
            baseline_method_key=baseline_method_key,
        )
        for city in cities
    ]
    all_values = np.concatenate([
        panel["values"].ravel() for panel in panels
    ])
    norm = _regime_heatmap_norm(all_values)
    metric_info = REGIME_HEATMAP_METRICS[metric]
    figures = {}
    plot_width, plot_height = 3.56, 3.08
    fig_height, bottom_margin = 4.0, 0.70
    for panel_idx, panel in enumerate(panels):
        # Margins are in inches; keep the data rectangles equal while
        # removing unused colorbar space from the left export.
        show_colorbar = panel_idx == len(panels) - 1
        left_margin = 1.0 if panel_idx == 0 else 0.65
        right_margin = 1.09 if show_colorbar else 0.14
        fig_width = left_margin + plot_width + right_margin
        fig = plt.figure(figsize=(fig_width, fig_height))
        ax = fig.add_axes([
            left_margin / fig_width, bottom_margin / fig_height,
            plot_width / fig_width, plot_height / fig_height,
        ])
        values = panel["values"]
        image = ax.imshow(
            values,
            cmap="RdYlGn",
            norm=norm,
            origin="lower",
            aspect="auto",
        )
        _annotate_regime_heatmap(
            ax, image, values, metric_info["annotation_fmt"],
        )

        ax.set_xlabel(r"Level of additional demand $\phi$", fontsize=16)
        ax.set_xticks(np.arange(len(panel["epss"])))
        ax.set_xticklabels([f"{eps:g}" for eps in panel["epss"]])
        ax.set_yticks(np.arange(len(panel["fleets"])))
        ax.set_yticklabels([f"{fleet}" for fleet in panel["fleets"]])
        ax.tick_params(axis="both", which="major", labelsize=14)
        if panel_idx == 0:
            ax.set_ylabel("Fleet size", fontsize=16)

        ax.set_xticks(np.arange(-0.5, len(panel["epss"]), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(panel["fleets"]), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)

        if show_colorbar:
            colorbar_ax = fig.add_axes([
                (left_margin + plot_width + 0.08) / fig_width,
                bottom_margin / fig_height,
                0.156 / fig_width, plot_height / fig_height,
            ])
            # Keep colorbar tick density independent of label size.
            fig.colorbar(
                image, cax=colorbar_ax,
                ticks=MaxNLocator(nbins=9, steps=[1, 2, 2.5, 5, 10]),
            )
            colorbar_ax.tick_params(axis="y", labelsize=14)
        figures[panel["city"]] = fig
    return figures


# ---------------------------------------------------------------------------
# Plot: vehicle position snapshot pair (predicted vs onset) for one disruption
# ---------------------------------------------------------------------------


SNAPSHOT_COVERAGE_COLOR = "#ff7f0e"
PREDICTED_COVERAGE_COLOR = "#ff7f0e"
REBALANCE_ROUTE_COLOR = "#6e6e6e"
REBALANCE_ENDPOINT_COLOR = "#d62728"
REBALANCE_ORIGIN_COLOR = "#a7a7a7"


def _coverage_matches(snap):
    if not _same_int(snap.get("predicted_center"), snap.get("true_center")):
        return False
    try:
        return (
            abs(float(snap.get("predicted_radius"))
                - float(snap.get("true_radius"))) <= 1e-6
        )
    except (TypeError, ValueError):
        return False


def _draw_one_snapshot_coverage(ax, snap, nodes_lookup, city,
                                coverage_kind, color, marker):
    """Draw coverage; use marker=None to omit the center and its legend entry."""
    center_key = f"{coverage_kind}_center"
    radius_key = f"{coverage_kind}_radius"
    label = f"{coverage_kind} coverage"

    center = snap.get(center_key)
    radius = snap.get(radius_key)
    if center is None or radius is None:
        return []
    if int(center) not in nodes_lookup.index:
        return []

    info = CITY_DATA[city]
    center_3857 = gpd.GeoSeries(
        [nodes_lookup.loc[int(center), "geometry"]],
        crs="EPSG:3857",
    )
    center_utm = center_3857.to_crs(epsg=info["utm_epsg"])
    coverage_utm = gpd.GeoSeries(
        [center_utm.iloc[0].buffer(float(radius))],
        crs=f"EPSG:{info['utm_epsg']}",
    )
    coverage_3857 = coverage_utm.to_crs(epsg=3857)

    gpd.GeoSeries([coverage_3857.iloc[0]], crs="EPSG:3857").plot(
        ax=ax,
        color=color,
        alpha=0.30,
        edgecolor=color,
        linewidth=1.5,
        zorder=5,
    )
    coverage_handle = Patch(
        facecolor=color,
        edgecolor=color,
        alpha=0.30,
        label=label,
    )
    if marker is None:
        return [coverage_handle]

    pt = center_3857.iloc[0]
    center_handle = ax.plot(
        pt.x, pt.y,
        marker=marker,
        color=color,
        markersize=8,
        markeredgecolor="black",
        markeredgewidth=0.8,
        linestyle="",
        zorder=30,
        label=f"{coverage_kind} centre",
    )[0]
    return [coverage_handle, center_handle]


def _draw_snapshot_coverages(ax, snap, nodes_lookup, city, true_color,
                             *, show_centers=True):
    if _coverage_matches(snap):
        return _draw_one_snapshot_coverage(
            ax, snap, nodes_lookup, city,
            "true", true_color, "o" if show_centers else None,
        )

    predicted_handles = _draw_one_snapshot_coverage(
        ax, snap, nodes_lookup, city,
        "predicted", PREDICTED_COVERAGE_COLOR, "X" if show_centers else None,
    )
    true_handles = _draw_one_snapshot_coverage(
        ax, snap, nodes_lookup, city,
        "true", true_color, "o" if show_centers else None,
    )
    return true_handles + predicted_handles


def _same_int(left, right):
    try:
        return int(left) == int(right)
    except (TypeError, ValueError):
        return False


def _vehicle_snapshot_figure(info):
    """Create one map figure using the city map figure size."""
    fig = plt.figure(figsize=info["figsize_map"])
    return fig, fig.add_subplot(111)


# ---------------------------------------------------------------------------
# Plot m: surge injections per disruption
# ---------------------------------------------------------------------------


def _visual_injection_radii(counts, actual_radii):
    counts = np.asarray(counts, dtype=float)
    actual_radii = np.asarray(actual_radii, dtype=float)
    max_actual = max(1.0, float(np.nanmax(actual_radii)))
    max_count = float(np.nanmax(counts)) if counts.size else 0.0
    if max_count <= 0.0:
        return np.full_like(counts, max_actual * 0.03, dtype=float)

    scaled = np.sqrt(np.clip(counts, 0.0, None) / max_count)
    return np.where(counts > 0.0, max_actual * scaled, max_actual * 0.03)


def _surge_polygons_from_radii(centers_utm, radii, utm_epsg):
    polygons_utm = gpd.GeoSeries(
        [pt.buffer(float(radii[i])) for i, pt in enumerate(centers_utm)],
        crs=f"EPSG:{utm_epsg}",
    )
    return polygons_utm.to_crs(epsg=3857)


def _add_panel_bottom_label(ax, label, y=-0.06):
    if not label:
        return
    ax.text(
        0.5, y, label,
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=12,
        clip_on=False,
    )


def _draw_surge_map_panel(ax, nodes_gdf, centers_3857, coverage_3857,
                          radii, disruption_colors, title=None,
                          bottom_label=None):
    setup_basemap(ax, nodes_gdf)
    nodes_gdf.plot(
        ax=ax, color="dimgrey", markersize=0.5,
        alpha=0.35, zorder=2,
    )

    n_dis = len(coverage_3857)
    draw_order = sorted(range(n_dis), key=lambda i: -float(radii[i]))
    for rank, i in enumerate(draw_order):
        gpd.GeoSeries([coverage_3857.iloc[i]], crs="EPSG:3857").plot(
            ax=ax,
            color=disruption_colors[i], alpha=0.30,
            edgecolor=disruption_colors[i], linewidth=1.5,
            zorder=5 + rank,
        )

    for i in range(n_dis):
        pt = centers_3857.iloc[i]
        ax.plot(
            pt.x, pt.y,
            marker="o", color=disruption_colors[i], markersize=8,
            markeredgecolor="black", markeredgewidth=0.8,
            zorder=30 + i,
        )

    ax.set_axis_off()
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=12)
    _add_panel_bottom_label(ax, bottom_label)


def _draw_surge_injection_timeline(ax, disruption_df, counts,
                                   disruption_colors, bottom_label=None):
    warmup_end = WARMUP_DURATION
    sim_end = WARMUP_DURATION + SIMULATION_DURATION
    cooldown_end = sim_end + COOLDOWN_DURATION
    y_max = max(cooldown_end, float(disruption_df["End_time"].max()))

    ax.axhspan(0.0, warmup_end,
               facecolor="lightgrey", alpha=0.45, zorder=1)
    ax.axhspan(sim_end, cooldown_end,
               facecolor="lightgrey", alpha=0.45, zorder=1)

    n_dis = len(disruption_df)
    bar_spacing = 1.2
    bar_width = 1.2
    bar_x = np.arange(n_dis, dtype=float) * bar_spacing
    for i, row in disruption_df.iterrows():
        start = float(row["Start_time"])
        end = float(row["End_time"])
        ax.bar(
            bar_x[i], end - start, bottom=start,
            color=disruption_colors[i], edgecolor="black",
            linewidth=0.6, width=bar_width, zorder=3,
        )
        ax.text(
            bar_x[i], (start + end) / 2.0, str(int(counts[i])),
            rotation=90, ha="center", va="center",
            fontsize=8, color="black", zorder=4,
        )

    band_x = float(np.mean(bar_x)) if n_dis else 0.0
    ax.text(band_x, warmup_end / 2.0, "Warm-up",
            rotation=90, ha="center", va="center",
            fontsize=10, color="dimgrey", alpha=0.9, zorder=2)
    ax.text(band_x, (sim_end + cooldown_end) / 2.0, "Cool-down",
            rotation=90, ha="center", va="center",
            fontsize=10, color="dimgrey", alpha=0.9, zorder=2)
    ax.set_xticks([])
    x_max = float(bar_x[-1]) if n_dis else 0.0
    ax.set_xlim(-0.6 * bar_spacing, x_max + 0.6 * bar_spacing)
    ax.set_ylim(0.0, y_max)
    ax.invert_yaxis()
    ax.set_ylabel("Time (s)")
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    _add_panel_bottom_label(ax, bottom_label, y=-0.08)


def plot_surge_injections(city, surge_epsilon, fleet_size, series_id,
                          method_key="overall_balance_system_shortage",
                          repeat_id=0, seed=None, layout="scaled"):
    """Plot disruption map/timeline with bubble size based on surge injections."""
    if layout not in {"scaled", "coverage_compare"}:
        raise ValueError(
            "layout must be either 'scaled' or 'coverage_compare'"
        )

    info = CITY_DATA[city]
    series_csv = _find_disruption_series_csv(city, series_id, seed)
    stat = _load_stat_for_run(
        city, method_key, surge_epsilon, fleet_size,
        series_id, repeat_id, seed=seed,
    )
    disruption_df = _shifted_disruption_series(series_csv)
    n_dis = len(disruption_df)

    nodes_gdf = load_nodes_gdf(city)
    nodes_lookup = nodes_gdf.set_index("node")
    missing = [
        int(c) for c in disruption_df["Center"]
        if int(c) not in nodes_lookup.index
    ]
    if missing:
        raise ValueError(
            f"Disruption Center node(s) {missing} not present in nodes pickle"
        )

    counts, count_info = _assign_surge_injection_counts(
        stat, disruption_df, nodes_lookup, city,
    )
    if count_info["unmatched"] or count_info["ambiguous"]:
        print(
            "[warn] surge injection assignment: "
            f"{count_info['unmatched']} unmatched, "
            f"{count_info['ambiguous']} ambiguous assigned by nearest center."
        )

    centers_3857 = gpd.GeoSeries(
        [nodes_lookup.loc[int(c), "geometry"] for c in disruption_df["Center"]],
        crs="EPSG:3857",
    )
    centers_utm = centers_3857.to_crs(epsg=info["utm_epsg"])
    true_radii = disruption_df["Radius"].astype(float).to_numpy()
    true_coverage_3857 = _surge_polygons_from_radii(
        centers_utm, true_radii, info["utm_epsg"],
    )
    visual_radii = _visual_injection_radii(
        counts, true_radii,
    )
    bubbles_3857 = _surge_polygons_from_radii(
        centers_utm, visual_radii, info["utm_epsg"],
    )

    cmap = plt.colormaps["tab10"] if n_dis <= 10 else plt.colormaps["tab20"]
    disruption_colors = [cmap(i % cmap.N) for i in range(n_dis)]

    if layout == "scaled":
        fig = plt.figure(figsize=info["figsize_map"])
        if city == "Manhattan":
            gs = fig.add_gridspec(1, 2, width_ratios=[4, 1.2],
                                  wspace=-0.35)
        elif city == "Utrecht":
            gs = fig.add_gridspec(1, 2, width_ratios=[3, 1],
                                  wspace=-0.25)
        ax_map = fig.add_subplot(gs[0])
        ax_time = fig.add_subplot(gs[1])
        _draw_surge_map_panel(
            ax_map, nodes_gdf, centers_3857, bubbles_3857,
            visual_radii, disruption_colors,
            bottom_label="(a) Raw Coverage",
        )
        _draw_surge_injection_timeline(
            ax_time, disruption_df, counts, disruption_colors,
            bottom_label="(b) Injection Count Gantt Chart",
        )
    else:
        if city == "Manhattan":
            fig = plt.figure(figsize=(11, 8.5))
            width_ratios = [3.2, 3.2, 2.2]
        elif city == "Utrecht":
            fig = plt.figure(figsize=(14.5, 8.5))
            width_ratios = [3.0, 3.0, 1.5]
        gs = fig.add_gridspec(1, 3, width_ratios=width_ratios,
                              wspace=0.01)
        ax_true = fig.add_subplot(gs[0])
        ax_scaled = fig.add_subplot(gs[1])
        ax_time = fig.add_subplot(gs[2])
        _draw_surge_map_panel(
            ax_true, nodes_gdf, centers_3857, true_coverage_3857,
            true_radii, disruption_colors,
        )
        _draw_surge_map_panel(
            ax_scaled, nodes_gdf, centers_3857, bubbles_3857,
            visual_radii, disruption_colors,
        )
        _draw_surge_injection_timeline(
            ax_time, disruption_df, counts, disruption_colors,
        )

    fig.tight_layout(rect=(0, 0.06, 1, 1.0))
    return fig


# ---------------------------------------------------------------------------
# Plot j: accumulated rejected requests through one disruption series
# ---------------------------------------------------------------------------


def _route_xy(route, nodes_lookup):
    xs = []
    ys = []
    for nid in route:
        try:
            nid = int(nid)
        except (TypeError, ValueError):
            continue
        if nid < 0 or nid not in nodes_lookup.index:
            continue
        pt = nodes_lookup.loc[nid, "geometry"]
        xs.append(pt.x)
        ys.append(pt.y)
    return xs, ys


def _draw_rebalance_routes(ax, dispatches, nodes_lookup, city):
    get_route = _load_get_route(city)
    legend_handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=REBALANCE_ORIGIN_COLOR,
               markeredgecolor="black",
               markeredgewidth=0.4, markersize=7, label="Rebalancing Origin"),
        Line2D([0], [0], color=REBALANCE_ROUTE_COLOR, lw=0.8, alpha=0.65,
               label="Rebalancing Route"),
        Line2D([0], [0], marker="v", color="w",
               markerfacecolor=REBALANCE_ENDPOINT_COLOR,
               markeredgecolor="black",
               markeredgewidth=0.4, markersize=7, label="Rebalancing Target"),
    ]

    origins = []
    targets = []
    skipped = 0
    for record in dispatches:
        origin = record.get("origin")
        target = record.get("target")
        if origin is None or target is None:
            skipped += 1
            continue
        try:
            origin = int(origin)
            target = int(target)
            route = get_route(origin, target)
        except Exception:
            skipped += 1
            continue

        xs, ys = _route_xy(route, nodes_lookup)
        if len(xs) < 2:
            skipped += 1
            continue
        ax.plot(
            xs, ys,
            color=REBALANCE_ROUTE_COLOR,
            linewidth=0.7,
            alpha=0.55,
            zorder=7,
        )
        if origin in nodes_lookup.index:
            origins.append(origin)
        if target in nodes_lookup.index:
            targets.append(target)

    if origins:
        sub = nodes_lookup.loc[sorted(set(origins))]
        ax.scatter(
            [pt.x for pt in sub.geometry],
            [pt.y for pt in sub.geometry],
            c=REBALANCE_ORIGIN_COLOR,
            s=35,
            edgecolors="black",
            linewidths=0.4,
            zorder=20,
        )
    if targets:
        sub = nodes_lookup.loc[sorted(set(targets))]
        ax.scatter(
            [pt.x for pt in sub.geometry],
            [pt.y for pt in sub.geometry],
            c=REBALANCE_ENDPOINT_COLOR,
            marker="v",
            s=35,
            edgecolors="black",
            linewidths=0.4,
            zorder=21,
        )

    if skipped:
        print(f"[warn] skipped {skipped} rebalance route(s).")
    return legend_handles


def plot_rebalance_schedule(city, method_key, surge_epsilon, fleet_size,
                            series_id, dis_idx, seed=None, repeat_id=0):
    """Plot O-to-D routes for all commitments to one disruption."""
    info = CITY_DATA[city]
    stat = _load_stat_for_run(
        city, method_key, surge_epsilon, fleet_size,
        series_id, repeat_id, seed=seed,
    )

    series_csv = _find_disruption_series_csv(city, series_id, seed)
    _, onset = _resolve_snapshot_pair(stat, series_csv, dis_idx)
    if onset is None:
        raise ValueError(
            f"No onset snapshot found for series={series_id}, dis_idx={dis_idx}"
        )
    dispatches = _cumulative_commitment_dispatches(stat, onset)
    if not dispatches:
        raise ValueError(
            f"No rebalance commitments found for disruption "
            f"{onset.get('disruption_id')} up to t={onset.get('system_time')}"
        )

    nodes_gdf = load_nodes_gdf(city)
    nodes_lookup = nodes_gdf.set_index("node")

    fig, ax = _vehicle_snapshot_figure(info)
    setup_basemap(ax, nodes_gdf)
    legend_handles = _draw_snapshot_coverages(
        ax, onset, nodes_lookup, city,
        SNAPSHOT_COVERAGE_COLOR,
        show_centers=False,
    )
    if len(legend_handles) == 1:
        legend_handles[0].set_label("Disruption Coverage")
    legend_handles.extend(
        _draw_rebalance_routes(ax, dispatches, nodes_lookup, city)
    )
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.legend(
        handles=legend_handles,
        loc="upper right" if city == "Utrecht" else "lower right",
        fontsize=14,
        framealpha=0.85,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _regime_heatmap_default_path(
    method_key,
    metric,
    comparison="method_vs_non_anti",
    city=None,
):
    if comparison == "ob_vs_dp":
        comparison_token = comparison
    else:
        method_token = _method_label(method_key).lower().replace("-", "_")
        comparison_token = method_token
    city_suffix = f"_{city}" if city is not None else ""
    return os.path.join(
        FIGURES_DIR,
        "Regime_heatmap",
        f"regime_heatmap_{comparison_token}_{metric}{city_suffix}.png",
    )


def _source_depletion_default_path(city):
    return os.path.join(
        FIGURES_DIR,
        "Source_depletion",
        f"source_depletion_dp_vs_ob_{city}.png",
    )


def _surge_injections_default_path(city, method_key, eps, fleet,
                                   series_id, repeat_id, layout="scaled"):
    eps_token = str(eps).replace(".", "p")
    layout_suffix = "" if layout == "scaled" else f"_{layout}"
    name = (
        f"surge_injections_{city}_{method_key}_eps{eps_token}_fleet{fleet}_"
        f"series{series_id:03d}_repeat{repeat_id}{layout_suffix}.png"
    )
    return os.path.join(FIGURES_DIR, "Surge_injections", name)


def _rebalance_schedule_default_path(city, method_key, eps, fleet,
                                     series_id, dis_idx):
    eps_token = str(eps).replace(".", "p")
    name = (
        f"rebal_schedule_{city}_{method_key}_eps{eps_token}_fleet{fleet}_"
        f"series{series_id:03d}_dis{dis_idx:02d}.png"
    )
    return os.path.join(FIGURES_DIR, "Rebalance_schedule", name)


def _add_prediction_error_suffix(path):
    """Distinguish nonstandard result-variant figures from default figures."""
    suffix = (
        PREDICTION_ERROR_OUTPUT_SUFFIX if ACTIVE_PREDICTION_ERROR
        else EPS1_OUTPUT_SUFFIX if ACTIVE_EPS1
        else ""
    )
    if not suffix:
        return path
    root, ext = os.path.splitext(path)
    if root.endswith(suffix):
        return path
    return f"{root}{suffix}{ext}"


def _save_figure(fig, path, *, bbox_inches="tight"):
    path = _add_prediction_error_suffix(path)
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(path, bbox_inches=bbox_inches, dpi=200)
    print(f"Saved to {path}")
    return path

