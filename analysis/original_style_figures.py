#!/usr/bin/env python3
"""Map-style figures of the paper, drawn from the aggregate result tables.

The drawing code is in Simulator_Disruption/NCI_results/create_plots_scripts/plot_all.py.
This script supplies its data loaders, so that the drawing functions read the aggregate
tables:

    regime heatmaps        tables/all/pooled.csv (colour bar fixed at -60% to +60%)
    source depletion       tables/all/source_depletion.csv   (analysis/run_details.py siw)
    surge injections map   tables/all/maps/<city>.json       (analysis/run_details.py maps)
    localized vs stress    tables/all/maps/<city>_series.json (analysis/run_details.py series)
    rebalance schedule     tables/all/maps/<city>.json

Files are written to output/figures/<folder>/. The source
depletion figure of the stress scenario is written with the suffix _stress; the heatmaps are
drawn for the localized scenario only. Needs pandas, geopandas, contextily and the node
files of both cities (Simulator_Disruption/NYC, Simulator_Disruption/Utrecht).

    python analysis/original_style_figures.py [--out DIR] [--disruption EVENT_ID]
"""
import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "tables" / "all"
sys.path.insert(0, str(ROOT / "Simulator_Disruption" / "NCI_results" / "create_plots_scripts"))
import plot_all as P  # noqa: E402

CITIES = ("Manhattan", "Utrecht")
ARM = {"non_anticipatory": ("A1", "-"), "disruption_priority": ("A6", "default"),
       "overall_balance_system_shortage": ("A8", "default")}
SUFFIX = {"LOCALIZED": "", "STRESS": "_stress"}
FAMILY = "LOCALIZED"


def with_suffix(path, fam):
    root, ext = os.path.splitext(path)
    return f"{root}{SUFFIX[fam]}{ext}"


# --- regime heatmaps -------------------------------------------------------------------

def load_method_aggregated(city, method_key):
    """Replacement of plot_all._load_method_aggregated: pooled rejection rate per regime."""
    arm, variant = ARM[method_key]
    rows = []
    with open(TAB / "pooled.csv", newline="") as f:
        for r in csv.DictReader(f):
            if (r["city"], r["family"], r["walk_restriction"], r["arm"], r["variant"]) == (
                    city, FAMILY, "True", arm, variant):
                rows.append(dict(surge_epsilon=float(r["phi"]), fleet_size=int(r["fleet"]),
                                 system_rejection_rate_pct=100.0 * float(r["rej_overall"])))
    return pd.DataFrame(rows)


HEATMAP_LIMIT = 60.0  # colour bar from -60% to +60%, the same in every heatmap


def heatmap_norm(all_values):
    """Replacement of plot_all._regime_heatmap_norm: one fixed colour scale."""
    finite = np.asarray([v for v in all_values if np.isfinite(v)], dtype=float)
    if finite.size and float(np.abs(finite).max()) > HEATMAP_LIMIT:
        print(f"[warn] {FAMILY}: a value of {float(np.abs(finite).max()):.1f}% is outside the "
              f"colour bar of +-{HEATMAP_LIMIT:g}%")
    return P.mcolors.TwoSlopeNorm(vmin=-HEATMAP_LIMIT, vcenter=0.0, vmax=HEATMAP_LIMIT)


def heatmaps(fam):
    global FAMILY
    FAMILY = fam
    P._load_method_aggregated = load_method_aggregated
    P._regime_heatmap_norm = heatmap_norm
    for method_key, comparison in (("disruption_priority", "method_vs_non_anti"),
                                   ("overall_balance_system_shortage", "method_vs_non_anti"),
                                   ("overall_balance_system_shortage", "ob_vs_dp")):
        figures = P.plot_regime_heatmap(metric="avg_improvement", method_key=method_key,
                                        comparison=comparison)
        for city, fig in figures.items():
            path = P._regime_heatmap_default_path(method_key, "avg_improvement",
                                                  comparison=comparison, city=city)
            P._save_figure(fig, with_suffix(path, fam), bbox_inches=None)
            plt.close(fig)


# --- source depletion ------------------------------------------------------------------

def source_depletion(fam):
    data = pd.read_csv(TAB / "source_depletion.csv")
    data = data[data["family"] == fam].rename(columns={
        "fleet": "fleet_size", "phi": "surge_epsilon", "mean_share": "rho_siw_mean"})
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = os.path.join(tmp, "summary.csv")
        data[["city", "policy", "fleet_size", "surge_epsilon", "rho_siw_mean"]].to_csv(
            csv_path, index=False)
        fig = P.plot_source_depletion_combined(csv_path)
    # Saved one city at a time, as in plot_all.main.
    width, height = fig.get_size_inches()
    panel_width = P.SOURCE_DEPLETION_PANEL_WIDTH
    for panel_idx, city in enumerate(CITIES):
        for axis_idx, ax in enumerate(fig.axes):
            ax.set_visible(axis_idx == panel_idx)
        P._save_figure(
            fig, with_suffix(P._source_depletion_default_path(city), fam),
            bbox_inches=Bbox.from_bounds(panel_idx * panel_width, 0,
                                         panel_width if panel_idx == 0 else width - panel_width,
                                         height))
    plt.close(fig)


# --- maps ------------------------------------------------------------------------------

def load_map(city):
    with open(TAB / "maps" / f"{city.lower()}.json") as f:
        return json.load(f)


def surge_injections(city):
    d = load_map(city)
    dis = d["disruptions"]
    frame = pd.DataFrame(dict(Center=[x["center"] for x in dis],
                              Radius=[x["radius_m"] for x in dis],
                              Start_time=[x["start"] for x in dis],   # warm-up included
                              End_time=[x["end"] for x in dis]))
    counts = np.array([x["additional_requests"] for x in dis], dtype=int)
    P._find_disruption_series_csv = lambda *a, **k: None
    P._load_stat_for_run = lambda *a, **k: None
    P._shifted_disruption_series = lambda path: frame
    P._assign_surge_injection_counts = lambda *a, **k: (
        counts, {"total": int(counts.sum()), "unmatched": 0, "ambiguous": 0})
    method = "overall_balance_system_shortage"
    fig = P.plot_surge_injections(city, d["phi"], d["fleet"], d["series"], method_key=method,
                                  layout="coverage_compare")
    path = P._surge_injections_default_path(city, method, d["phi"], d["fleet"], d["series"], 0,
                                            "coverage_compare")
    P._save_figure(fig, path)
    plt.close(fig)


# --- localized against stress: one series in both scenarios -----------------------------

MAP_FIGSIZE = {"Manhattan": (3.0, 6.4), "Utrecht": (4.4, 6.6)}  # one map per file


def series_compare_path(city, fam, kind):
    return os.path.join(P.FIGURES_DIR, "Surge_injections",
                        f"disruption_series_{city}_{fam.lower()}_{kind}.png")


def series_compare(city):
    """Four maps, one file each: raw and demand-weighted coverage, localized and stress."""
    with open(TAB / "maps" / f"{city.lower()}_series.json") as f:
        d = json.load(f)
    info = P.CITY_DATA[city]
    nodes_gdf = P.load_nodes_gdf(city)
    lookup = nodes_gdf.set_index("node")
    for fam in ("LOCALIZED", "STRESS"):
        dis = d["families"][fam]
        centres = P.gpd.GeoSeries([lookup.loc[x["center"], "geometry"] for x in dis],
                                  crs="EPSG:3857")
        centres_utm = centres.to_crs(epsg=info["utm_epsg"])
        radii = np.array([x["radius_m"] for x in dis], dtype=float)
        counts = np.array([x["additional_requests"] for x in dis], dtype=int)
        visual = P._visual_injection_radii(counts, radii)
        cmap = plt.colormaps["tab10"] if len(dis) <= 10 else plt.colormaps["tab20"]
        colours = [cmap(i % cmap.N) for i in range(len(dis))]
        print(f"  {city} series {d['series']} {fam}: {len(dis)} disruptions, additional requests "
              f"{counts.tolist()}")
        for kind, shown in (("raw", radii), ("weighted", visual)):
            fig, ax = plt.subplots(figsize=MAP_FIGSIZE[city])
            P._draw_surge_map_panel(
                ax, nodes_gdf, centres,
                P._surge_polygons_from_radii(centres_utm, shown, info["utm_epsg"]), shown,
                colours)
            fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
            P._save_figure(fig, series_compare_path(city, fam, kind))
            plt.close(fig)


def rebalance_schedule(city, wanted=None):
    d = load_map(city)
    dis = d["disruptions"]
    event = wanted if wanted is not None else max(dis, key=lambda x: x["additional_requests"])["id"]
    idx = next(i for i, x in enumerate(dis) if x["id"] == event)
    x = dis[idx]
    onset = dict(disruption_id=event, system_time=x["start"], true_center=x["center"],
                 predicted_center=x["center"], true_radius=x["radius_m"],
                 predicted_radius=x["radius_m"])
    for method, policy in (("disruption_priority", "DP"),
                           ("overall_balance_system_shortage", "OB")):
        rows = d["dispatches"][policy].get(str(event), [])
        routes = {(r["origin"], r["target"]): tuple(r["route"]) for r in rows}
        P._load_stat_for_run = lambda *a, **k: None
        P._find_disruption_series_csv = lambda *a, **k: None
        P._resolve_snapshot_pair = lambda *a, **k: (None, onset)
        P._cumulative_commitment_dispatches = lambda *a, **k: [
            dict(origin=r["origin"], target=r["target"]) for r in rows]
        P._load_get_route = lambda c: (lambda o, t: routes[(int(o), int(t))])
        fig = P.plot_rebalance_schedule(city, method, d["phi"], d["fleet"], d["series"], idx)
        path = P._rebalance_schedule_default_path(city, method, d["phi"], d["fleet"],
                                                  d["series"], idx)
        P._save_figure(fig, path)
        plt.close(fig)
        print(f"  {city} {policy}: {len(rows)} dispatches up to the onset of disruption {idx}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "output" / "figures"))
    ap.add_argument("--disruption", type=int, default=None,
                    help="event_id of the disruption of the schedule figure")
    ap.add_argument("--carto-key-file", default=None)
    ap.add_argument("--only", nargs="*", default=["heatmaps", "depletion", "series", "compare", "schedule"])
    args = ap.parse_args()
    P.FIGURES_DIR = args.out
    if args.carto_key_file:
        P._configure_carto_key_file(args.carto_key_file)
    for fam in ("LOCALIZED", "STRESS"):
        if "heatmaps" in args.only and fam == "LOCALIZED":  # no heatmaps for the stress scenario
            heatmaps(fam)
        if "depletion" in args.only:
            source_depletion(fam)
    for city in CITIES:
        if "series" in args.only:
            surge_injections(city)
        if "compare" in args.only:
            series_compare(city)
        if "schedule" in args.only:
            rebalance_schedule(city, args.disruption)


if __name__ == "__main__":
    main()
