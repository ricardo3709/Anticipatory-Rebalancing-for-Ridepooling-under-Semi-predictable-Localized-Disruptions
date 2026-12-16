#!/usr/bin/env python3
"""Build the LaTeX tables of the paper from the aggregate result tables.

Reads only aggregate files (tables/all/*.csv and calibration/*.json) and writes one
.tex file per table, each a complete table environment with caption and label, so the
manuscript can \\input it. Standard library only.

    python3 analysis/manuscript_tables.py                 # writes output/tables/
    python3 analysis/manuscript_tables.py --out some/dir

Conventions
  - Rejection rates are pooled over evaluated requests, in %. Headers use the notation of
    the manuscript: REJ_overall, REJ_dis (requests that originate in an active disrupted zone
    at request time) and REJ_non (all other requests), with the policy as a superscript.
  - A table computed for one regime states the regime in its caption. A footnote
    holds only what is specific to the table.
  - Uncertainty (paired differences over the 12 disruption series with 95% bootstrap
    intervals) is shown in the figures built by analysis/manuscript_figures.py, not in the
    tables.
  - Files without prefix are main-body tables and app_* are appendix tables.
  - Arms: A0 no rebalancing (NR), A1 benchmark (BM), A3/A4 forecast heuristic on idle / idle
    and working vehicles, A5/A6 DP on idle / idle and working vehicles, A7/A8 OB on idle /
    idle and working vehicles. A6 and A8 are DP and OB. The reactive rule (A2) is not reported.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "tables" / "all"
CAL = ROOT / "calibration"

CITIES = ["Manhattan", "Utrecht"]
FLEETS = {"Manhattan": [2000, 2500, 3000], "Utrecht": [1500, 2500, 3500]}
PHIS = [1.0, 1.5, 2.0, 3.0]
SCEN = {"LOCALIZED": "localized", "STRESS": "stress"}
LADDER_FLEET = 2500  # fleet of the ladder, sensitivity and forecast-error blocks


# ----------------------------------------------------------------------------- data
def read(name):
    with open(TAB / name, newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class Data:
    def __init__(self):
        self.pooled = {}
        for r in read("pooled.csv"):
            k = (r["city"], r["family"], int(r["fleet"]), float(r["phi"]),
                 r["walk_restriction"] == "True", r["arm"], r["variant"])
            self.pooled[k] = r
        self.paired = {}
        for r in read("paired.csv"):
            k = (r["city"], r["family"], int(r["fleet"]), float(r["phi"]),
                 r["walk_restriction"] == "True", r["variant"], r["pair"], r["metric"])
            self.paired[k] = r
        self.eff = {}
        for r in read("efficiency.csv"):
            k = (r["city"], r["family"], int(r["fleet"]), float(r["phi"]),
                 r["walk_restriction"] == "True", r["arm"], r["variant"])
            self.eff[k] = r
        self.marg = {}
        for r in read("marginal_vkt.csv"):
            k = (r["city"], r["family"], int(r["fleet"]), float(r["phi"]),
                 r["walk_restriction"] == "True", r["variant"], r["arm"])
            self.marg[k] = r
        self.cost = {}
        for r in read("system_cost.csv"):
            k = (r["city"], r["family"], int(r["fleet"]), float(r["phi"]),
                 r["walk_restriction"] == "True", r["arm"], r["variant"])
            self.cost[k] = r
        self.cov = {}
        for r in read("coverage.csv"):
            k = (r["city"], r["family"], int(r["fleet"]), float(r["phi"]),
                 r["walk_restriction"] == "True", r["arm"], r["variant"])
            self.cov[k] = r
        self.prot = {}
        for r in read("protection.csv"):
            k = (r["city"], int(r["fleet"]), float(r["phi"]), r["arm"], r["variant"])
            self.prot[k] = r
        self.exposure = {(r["city"], r["family"], float(r["phi"])): r for r in read("exposure.csv")}
        self.matched = {(r["city"], r["scenario"], int(r["fleet"]), float(r["phi"])): r
                        for r in read("matched_dp.csv")}
        self.frontier = {(r["map"], r["policy"], float(r["theta"])): r
                         for r in read("frontier/frontier.csv")}
        self.runs = read("runs.csv")
        # Operation inside and outside the disrupted zones (analysis/run_details.py zone_ops).
        self.zone, self.zone_paired = {}, {}
        if (TAB / "zone_ops.csv").exists():
            for r in read("zone_ops.csv"):
                k = (r["city"], r["family"], int(r["fleet"]), float(r["phi"]),
                     r["walk_restriction"] == "True", r["arm"], r["variant"])
                self.zone[k] = r
            for r in read("zone_ops_paired.csv"):
                k = (r["city"], r["family"], int(r["fleet"]), float(r["phi"]), r["contrast"],
                     r["a"], r["metric"])
                self.zone_paired[k] = r

    # pooled rate in % for one arm; variant is "-" for A0-A2 and "default" otherwise
    def rate(self, city, fam, fleet, phi, arm, col, walk=True, variant=None):
        if variant is None:
            variant = "-" if arm in ("A0", "A1", "A2") else "default"
        r = self.pooled.get((city, fam, fleet, phi, walk, arm, variant))
        if r is None or r[col] == "":
            return None
        return 100.0 * float(r[col])

    def raw(self, city, fam, fleet, phi, arm, col, walk=True, variant=None):
        if variant is None:
            variant = "-" if arm in ("A0", "A1", "A2") else "default"
        r = self.pooled.get((city, fam, fleet, phi, walk, arm, variant))
        return None if r is None else fnum(r[col])

    def zone_value(self, city, fam, fleet, phi, arm, col, walk=True):
        variant = "-" if arm in ("A0", "A1", "A2") else "default"
        r = self.zone.get((city, fam, fleet, phi, walk, arm, variant))
        return None if r is None else fnum(r[col])

    def walk_diff(self, city, fam, fleet, phi, arm, metric):
        """Walking restricted minus allowed for one arm, paired over the series."""
        r = self.zone_paired.get((city, fam, fleet, phi, "restricted-allowed",
                                  f"{arm} restricted", metric))
        if r is None or r["mean_diff"] in ("", "nan"):
            return None
        return (float(r["mean_diff"]), float(r["ci95_lo"]), float(r["ci95_hi"]),
                r["ci_excludes_zero"] == "True")

    def diff(self, city, fam, fleet, phi, pair, metric, walk=True, variant="default"):
        r = self.paired.get((city, fam, fleet, phi, walk, variant, pair, metric))
        if r is None:
            return None
        return (float(r["mean_diff"]), float(r["ci95_lo"]), float(r["ci95_hi"]),
                r["ci_excludes_zero"] == "True")


OV, DIS, NON = "rej_overall", "rej_disrupted_origin", "rej_non_disrupted_origin"
# Notation of the manuscript: REJ_mu with mu in {overall, dis, non}
S_OV = r"$\mathrm{REJ}_{\mathrm{overall}}$"
S_DIS = r"$\mathrm{REJ}_{\mathrm{dis}}$"
S_NON = r"$\mathrm{REJ}_{\mathrm{non}}$"
M_OV, M_DIS, M_NON = "rej_overall_pp", "rej_disrupted_pp", "rej_non_disrupted_pp"


# ----------------------------------------------------------------------- formatting
def f2(x, nd=2):
    return "--" if x is None else f"{x:.{nd}f}"


def signed(x, nd=2):
    if x is None:
        return "--"
    s = f"{abs(x):.{nd}f}"
    return f"$-${s}" if x < 0 and float(s) != 0 else (f"+{s}" if x > 0 and float(s) != 0 else s)


def ci(d, nd=2):
    """mean [lo, hi], with a star when the interval excludes zero."""
    if d is None:
        return "--"
    m, lo, hi, sig = d
    star = "$^{*}$" if sig else ""
    return f"{signed(m, nd)}{star} [{signed(lo, nd)}, {signed(hi, nd)}]"


def fleet_s(n):
    return f"{n:,}".replace(",", "{,}")


def phi_s(p):
    return f"{p:g}"


def table(caption, label, colspec, header, rows, note=None, size=r"\small",
          resize=False, placement="!htbp"):
    out = [rf"\begin{{table}}[{placement}]", r"\centering", size,
           rf"\caption{{{caption}}}", rf"\label{{{label}}}"]
    if resize:
        out.append(r"\resizebox{\textwidth}{!}{%")
    out.append(rf"\begin{{tabular}}{{{colspec}}}")
    out.append(r"\toprule")
    out += header
    out.append(r"\midrule")
    out += rows
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}" + ("}" if resize else ""))
    if note:
        out.append(r"\par\smallskip")
        out.append(rf"\parbox{{\textwidth}}{{\footnotesize {note}}}")
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


def city_block(ncols, city):
    return rf"\multicolumn{{{ncols}}}{{l}}{{\textit{{{city}}}}} \\"


def regime(phi=None, fam="LOCALIZED"):
    """Caption suffix that states the regime of a table computed for one fleet and surge level."""
    parts = [f"{SCEN[fam].capitalize()} Scenario", f"{fleet_s(LADDER_FLEET)} Vehicles"]
    if phi is not None:
        parts.append(f"$\\phi={phi_s(phi)}$")
    return " (" + ", ".join(parts) + ")."


# The symbols REJ_overall, REJ_dis and REJ_non are defined in the manuscript and are not
# repeated in the table notes.
# --------------------------------------------------------------------------- tables
def tab_fleet_kappa(D):
    rows = []
    for city in CITIES:
        fl = json.load(open(CAL / f"fleets_{city.lower()}.json"))["by_base_rebalancer"]
        ka = json.load(open(CAL / f"kappa_{city.lower()}.json"))["fleets"]
        rows.append(city_block(5, city))
        for n in FLEETS[city]:
            k = ka[str(n)]
            rows.append(" & ".join([
                fleet_s(n),
                f2(100 * fl["NONE"]["points"][str(n)]),
                f2(100 * fl["NJO"]["points"][str(n)]),
                f2(k["kappa_normal"]), f2(k["kappa_dis"])]) + r" \\")
        rows.append(r"\addlinespace")
    rows.pop()
    header = [rf" & \multicolumn{{2}}{{c}}{{\shortstack{{{S_OV}\\without disruptions (\%)}}}} & "
              r"\multicolumn{2}{c}{\shortstack{Passengers per busy\\vehicle per wave}} \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
              r"Fleet & NR & BM & $\kappa^{\text{normal}}$ & "
              r"$\kappa^{\text{dis}}$ \\"]
    note = None  # every symbol and term is defined in the manuscript text
    return table("Fleet Sizes, Rejection Rates without Disruptions, and Calibrated Vehicle "
                 "Productivity.", "tab:fleet_kappa", "lcccc", header, rows, note)


def tab_exposure(D):
    rows = []
    for city in CITIES:
        for fam in ("LOCALIZED", "STRESS"):
            e1 = D.exposure[(city, fam, 1.0)]
            e2 = D.exposure[(city, fam, 2.0)]
            e3 = D.exposure[(city, fam, 3.0)]
            rows.append(" & ".join([
                city if fam == "LOCALIZED" else "", SCEN[fam].capitalize(),
                f2(float(e1["num_events_in_window"]), 1),
                f2(float(e1["mean_concurrent"])),
                f2(100 * float(e1["time_share_any_active"]), 0),
                f2(100 * float(e1["node_share_mean"]), 1),
                f2(100 * float(e1["request_share_baseline_origin"]), 1),
                f2(100 * float(e2["request_share_all_origin"]), 1),
                f2(100 * float(e3["request_share_all_origin"]), 1),
                f2(float(e3["demand_inflation"]))]) + r" \\")
        rows.append(r"\addlinespace")
    rows.pop()
    header = [r" & & & & & & \multicolumn{3}{c}{Requests in Disrupted-zone (\%)} & \\",
              r"\cmidrule(lr){7-9}",
              r"City & Scenario & \shortstack{Disruptions\\per run} & "
              r"\shortstack{Mean concurrent\\disruptions} & "
              r"\shortstack{Time with an active\\disruption (\%)} & "
              r"\shortstack{Disruption\\coverage (\%)} & $\phi=1$ & $\phi=2$ & $\phi=3$ & "
              r"\shortstack{Demand\\factor, $\phi=3$} \\"]
    note = None  # every symbol and term is defined in the manuscript text
    return table("Realized Exposure to Disruptions in the Localized and the Stress Scenario.",
                 "tab:exposure", "llcccccccc", header, rows, note, resize=True)


def tab_bm_impact(D, fam="LOCALIZED", label="tab:baseline_rejection_gap_summary"):
    """Layout of the manuscript's table of rejection rates under the benchmark:
    one block per surge level, the two cities side by side."""
    def cells(city, n, p):
        e = D.eff[(city, fam, n, p, True, "A1", "-")]
        c = D.cost[(city, fam, n, p, True, "A1", "-")]
        runs = float(D.pooled[(city, fam, n, p, True, "A1", "-")]["runs"])
        z, o = D.rate(city, fam, n, p, "A1", DIS), D.rate(city, fam, n, p, "A1", NON)
        vkt = f"{float(e['vkt_total_km']) / runs:,.0f}".replace(",", "{,}")
        return [str(n), f2(D.rate(city, fam, n, p, "A1", OV)), f2(z), f2(o), signed(z - o).replace("+", ""),
                f2(float(c["mean_served_user_cost"])), vkt]
    rows = []
    for p in PHIS:
        rows.append(rf"\multirow{{3}}{{*}}{{$\phi={p:.1f}$}}")
        for i in range(3):
            r = cells("Manhattan", FLEETS["Manhattan"][i], p) + cells("Utrecht", FLEETS["Utrecht"][i], p)
            rows.append("& " + " & ".join(r) + r" \\")
        rows.append(r"\midrule")
    rows.pop()
    b = lambda x: rf"\textbf{{{x}}}"
    city_cols = (r"\shortstack{\textbf{Fleet}\\\textbf{Size}} & " + b(S_OV) + " & " + b(S_DIS)
                 + " & " + b(S_NON) + r" & \textbf{$G_{\phi,f}$} & "
                 r"\shortstack{\textbf{Served}\\\textbf{$C_u^{\mathrm{real}}$}} & "
                 r"\shortstack{\textbf{VKT}\\\textbf{(km)}}")
    header = [r"\multirow{2}{*}{\textbf{Surge}} & \multicolumn{7}{c}{\textbf{Manhattan}} & "
              r"\multicolumn{7}{c}{\textbf{Utrecht}} \\",
              r"\cmidrule(lr){2-8}\cmidrule(lr){9-15}",
              " & " + city_cols + " & " + city_cols + r" \\"]
    note = None  # every symbol and term is defined in the manuscript text
    return table("Rejection Rates under the Benchmark by Surge Level and Fleet Size"
                 + ("." if fam == "LOCALIZED" else " in the Stress Scenario."),
                 label, "l" + "r" * 14, header, rows, note, resize=True)


B3_CASES = [("Manhattan", 2500), ("Manhattan", 3000), ("Utrecht", 2500), ("Utrecht", 3500)]


def table_panels(caption, label, colspec, header, panels, note=None, size=r"\small"):
    """One table with stacked subtables that share a column layout; panels = [(title, rows)]."""
    out = [r"\begin{table}[!htbp]", r"\centering", size, rf"\caption{{{caption}}}",
           rf"\label{{{label}}}"]
    for k, panel in enumerate(panels):
        title, rows = panel[:2]
        # a panel may carry its own (colspec, header) as third and fourth entries
        p_colspec, p_header = (panel[2], panel[3]) if len(panel) == 4 else (colspec, header)
        if k:
            out.append(r"\par\medskip")
        own = len(panel) == 4  # a panel with its own layout is shrunk to the text width if wider
        out += [r"\begin{subtable}{\textwidth}", r"\centering", rf"\caption{{{title}}}"]
        if own:
            out.append(r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%")
        out += [rf"\begin{{tabular}}{{{p_colspec}}}", r"\toprule"]
        out += p_header + [r"\midrule"] + rows
        out += [r"\bottomrule", r"\end{tabular}"] + (["}"] if own else []) + [r"\end{subtable}"]
    if note:
        out += [r"\par\smallskip", rf"\parbox{{\textwidth}}{{\footnotesize {note}}}"]
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


def tab_walk_surge(D):
    """2 x 2 design: walking (allowed / restricted) crossed with the surge (phi = 1 / 2),
    one subtable per policy."""
    order = [(1.0, False), (1.0, True), (2.0, False), (2.0, True)]

    def rows_for(arm):
        rows = []
        for city, n in B3_CASES:
            r = [city, fleet_s(n)]
            for col in (DIS, OV):
                r += [f2(D.rate(city, "LOCALIZED", n, p, arm, col, walk=w)) for p, w in order]
            rows.append(" & ".join(r) + r" \\")
        return rows
    phis = (r"\multicolumn{2}{c}{$\phi=1$ (no surge)} & "
            r"\multicolumn{2}{c}{$\phi=2$ (surge)}")
    walk = r" & \shortstack{Walking\\allowed} & \shortstack{Walking\\restricted}" * 2
    header = [rf" & & \multicolumn{{4}}{{c}}{{{S_DIS} (\%)}} & "
              rf"\multicolumn{{4}}{{c}}{{{S_OV} (\%)}} \\",
              r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
              " & & " + phis + " & " + phis + r" \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
              "City & Fleet" + walk * 2 + r" \\"]
    panels = [("Benchmark (BM).", rows_for("A1")),
              ("Disruption-priority rebalancing (DP).", rows_for("A6")),
              ("Overall-balance rebalancing (OB).", rows_for("A8"))]
    notes = []
    if any(D.rate(c, "LOCALIZED", n, 1.0, arm, DIS, walk=False) is None
           for c, n in B3_CASES for arm in ("A6", "A8")):
        notes.append("DP and OB were not run with walking allowed at $\\phi=1$.")
    if D.zone_paired:
        # Walking restricted minus walking allowed, paired over the 12 disruption series.
        d_rows = []
        for arm, pol in (("A1", "BM"), ("A6", "DP"), ("A8", "OB")):
            for k, (city, n) in enumerate(B3_CASES):
                r = [pol if k == 0 else "", city, fleet_s(n)]
                for metric in ("rej_dis_pp", "rej_overall_pp"):
                    r += [ci(D.walk_diff(city, "LOCALIZED", n, p, arm, metric)) for p in (1.0, 2.0)]
                d_rows.append(" & ".join(r) + r" \\")
            if arm != "A8":
                d_rows.append(r"\addlinespace")
        d_header = [rf" & & & \multicolumn{{2}}{{c}}{{{S_DIS} (percentage points)}} & "
                    rf"\multicolumn{{2}}{{c}}{{{S_OV} (percentage points)}} \\",
                    r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
                    r"Policy & City & Fleet & $\phi=1$ & $\phi=2$ & $\phi=1$ & $\phi=2$ \\"]
        panels.append(("Walking restricted minus walking allowed.", d_rows, "lllcccc", d_header))
        notes.append("In subtable (d), each entry is the mean over the 12 disruption series of "
                     "the difference between the run with the walking restriction and the run "
                     "without it, with the 95\\% bootstrap interval in brackets; $^{*}$ marks an "
                     "interval that excludes zero.")
    note = " ".join(notes) or None
    return table_panels("Rejection Rates with the Walking Restriction and the Demand Surge "
                        "Switched on Separately and Jointly (Localized Scenario).",
                        "tab:walk_surge", "ll" + "cccc" * 2, header, panels, note,
                        size=r"\footnotesize\setlength{\tabcolsep}{4.5pt}")


def tab_zone_ops(D):
    """Operation inside and outside the active disrupted zones: loaded occupancy,
    intermediate stops, busy vehicle time per pickup, meeting-point saving."""
    fam = "LOCALIZED"

    def cells(city, n, p, arm, walk, service=False):
        z = lambda col, nd=2: f2(D.zone_value(city, fam, n, p, arm, col, walk=walk), nd)
        out = [z("occ_loaded_in"), z("occ_loaded_out"), z("mean_stops_dis"), z("mean_stops_non"),
               z("busy_vmin_per_pu_in"), z("busy_vmin_per_pu_out"),
               z("mp_route_saved_s_dis", 1), z("mp_route_saved_s_non", 1)]
        if service:  # waiting time and detour of served requests, by group (Section 6.3.3)
            out += [z("mean_wait_s_dis", 1), z("mean_wait_s_non", 1),
                    z("net_detour_s_dis", 1), z("net_detour_s_non", 1)]
        return out
    groups = (r"\multicolumn{2}{c}{\shortstack{Loaded\\occupancy}} & "
              r"\multicolumn{2}{c}{\shortstack{Intermediate\\stops}} & "
              r"\multicolumn{2}{c}{\shortstack{Busy vehicle-min.\\per pickup}} & "
              r"\multicolumn{2}{c}{\shortstack{Meeting-point\\saving (s)}}")
    inout = " & In & Out & Dis & Non & In & Out & Dis & Non"
    rule = r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}"
    head_a = [" & & & & " + groups + r" \\", rule,
              r"City & Fleet & $\phi$ & Walking" + inout + r" \\"]
    rows_a = []
    for k, (city, n) in enumerate(B3_CASES):
        if k:
            rows_a.append(r"\addlinespace")
        for p in (1.0, 2.0):
            for walk, name in ((False, "Allowed"), (True, "Restricted")):
                first = [city, fleet_s(n)] if (p == 1.0 and not walk) else ["", ""]
                rows_a.append(" & ".join(first + [phi_s(p) if not walk else "", name]
                                         + cells(city, n, p, "A1", walk)) + r" \\")
    head_b = [" & & & & " + groups + r" & \multicolumn{2}{c}{\shortstack{Waiting\\time (s)}} & "
              r"\multicolumn{2}{c}{\shortstack{Detour\\(s)}} \\",
              rule + r"\cmidrule(lr){13-14}\cmidrule(lr){15-16}",
              r"City & Fleet & $\phi$ & Policy" + inout + r" & Dis & Non & Dis & Non \\"]
    rows_b = []
    for k, city in enumerate(CITIES):
        if k:
            rows_b.append(r"\addlinespace")
        for p in (1.0, 2.0, 3.0):
            for arm, pol in (("A1", "BM"), ("A6", "DP"), ("A8", "OB")):
                first = [city, fleet_s(LADDER_FLEET)] if (p == 1.0 and arm == "A1") else ["", ""]
                rows_b.append(" & ".join(first + [phi_s(p) if arm == "A1" else "", pol]
                                         + cells(city, LADDER_FLEET, p, arm, True, service=True))
                              + r" \\")
    note = ("``In'' and ``Out'' refer to vehicle time and pickups inside and outside the active "
            "disrupted zones; ``Dis'' and ``Non'' to served requests with and without their "
            "origin in an active disrupted zone. Loaded occupancy is passenger time divided by "
            "loaded vehicle time. Intermediate stops are the stops of the vehicle between the "
            "pick-up and the drop-off of a request. Busy vehicle time is loaded time plus empty "
            "driving to pick-ups, in minutes per pickup. The meeting-point saving is the "
            "shortest driving time from origin to destination minus the shortest driving time "
            "from the pick-up point to the drop-off point, per served request. The detour is the "
            "in-vehicle time minus the shortest driving time from origin to destination.")
    colspec = "llll" + "rr" * 4
    panels = [("Benchmark with walking allowed and with walking restricted.", rows_a, colspec, head_a),
              ("BM, DP and OB with walking restricted, 2{,}500 vehicles.", rows_b,
               colspec + "rr" * 2, head_b)]
    return table_panels("Operation Inside and Outside the Disrupted Zones (Localized Scenario).",
                        "tab:zone_ops", colspec, head_a, panels, note,
                        size=r"\footnotesize\setlength{\tabcolsep}{4pt}")


def _surge_blocks(cell_fn):
    """Rows of the manuscript's result tables: one block per surge level, cities side by side."""
    rows = []
    for p in PHIS:
        rows.append(rf"\multirow{{3}}{{*}}{{$\phi={p:.1f}$}}")
        for i in range(3):
            r = cell_fn("Manhattan", FLEETS["Manhattan"][i], p) + cell_fn("Utrecht", FLEETS["Utrecht"][i], p)
            rows.append("& " + " & ".join(r) + r" \\")
        rows.append(r"\midrule")
    rows.pop()
    return rows


def _two_city_header(city_cols, k):
    return [r"\multirow{2}{*}{\textbf{Surge}} & " + rf"\multicolumn{{{k}}}{{c}}{{\textbf{{Manhattan}}}} & "
            rf"\multicolumn{{{k}}}{{c}}{{\textbf{{Utrecht}}}} \\",
            rf"\cmidrule(lr){{2-{k + 1}}}\cmidrule(lr){{{k + 2}-{2 * k + 1}}}",
            " & " + city_cols + " & " + city_cols + r" \\"]


def _imp(ref, val, d, nd=2):
    """Relative improvement (ref - val) / ref in %, starred when the paired difference in
    percentage points has a 95% interval that excludes zero."""
    if ref is None or val is None or ref == 0:
        return "--"
    return signed(100.0 * (ref - val) / ref, nd).replace("+", "")


def _imp_name(mu, pol, ref):
    return rf"$\operatorname{{IMP}}_{{{mu}}}^{{\mathrm{{{pol}}}\mid\mathrm{{{ref}}}}}$ (\%)"


def table_by_city(caption, label, colspec, header_fn, rows_fn, note, size=r"\small"):
    """One table with a subtable per city, stacked, so that the font stays readable."""
    out = [r"\begin{table}[!htbp]", r"\centering", size, rf"\caption{{{caption}}}",
           rf"\label{{{label}}}"]
    for k, city in enumerate(CITIES):
        out += [r"\begin{subtable}{\textwidth}", r"\centering", rf"\caption{{{city}.}}",
                rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
        out += header_fn(city) + [r"\midrule"] + rows_fn(city)
        out += [r"\bottomrule", r"\end{tabular}", r"\end{subtable}"]
        if k == 0:
            out.append(r"\par\medskip")
    if note:
        out += [r"\par\smallskip", rf"\parbox{{\textwidth}}{{\footnotesize {note}}}"]
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


def _city_blocks(city, cell_fn):
    rows = []
    for p in PHIS:
        rows.append(rf"\multirow{{3}}{{*}}{{$\phi={p:.1f}$}}")
        for n in FLEETS[city]:
            rows.append("& " + " & ".join(cell_fn(city, n, p)) + r" \\")
        rows.append(r"\midrule")
    rows.pop()
    return rows


def _rej(mu, pol):
    return rf"$\mathrm{{REJ}}_{{\mathrm{{{mu}}}}}^{{\mathrm{{{pol}}}}}$"


def _star(value, d, nd=2):
    return f2(value, nd)


FLEET_H = r"\shortstack{\textbf{Fleet}\\\textbf{Size}}"


def tab_complete(D, fam, arm, pol, label, caption):
    """Results of DP (or OB) relative to the benchmark, one subtable per city, ordered as
    protection of the disruption zones, its price outside them, the net effect, and effort."""
    def cells(city, n, p):
        rate = lambda a, col: D.rate(city, fam, n, p, a, col)
        disp = D.raw(city, fam, n, p, arm, "mean_dispatches")
        runs = float(D.pooled[(city, fam, n, p, True, arm, "default")]["runs"])
        avoided = (D.raw(city, fam, n, p, "A1", "disrupted_origin_rejected")
                   - D.raw(city, fam, n, p, arm, "disrupted_origin_rejected")) / runs
        return [str(n),
                f2(rate("A1", DIS)), f2(rate(arm, DIS)), _imp(rate("A1", DIS), rate(arm, DIS), None),
                f2(rate("A1", NON)), f2(rate(arm, NON)),
                f2(rate("A1", OV)), f2(rate(arm, OV)),
                f"{disp:,.1f}".replace(",", "{,}"), f2(avoided / disp)]
    header = lambda city: [
        r"\textbf{Surge} & " + " & ".join([
            FLEET_H, _rej("dis", "BM"), _rej("dis", pol), _imp_name(r"\mathrm{dis}", pol, "BM"),
            _rej("non", "BM"), _rej("non", pol), _rej("overall", "BM"), _rej("overall", pol),
            r"\shortstack{Avg\\Disp.}",
            r"\shortstack{Gain per\\Disp.}"]) + r" \\"]
    note = ("Avg Disp. is the mean number of disruption-aware anticipatory dispatches per run. "
            "Gain per Disp. is the number of disruption-zone rejections avoided relative to the "
            "benchmark, divided by the number of disruption-aware anticipatory dispatches.")
    return table_by_city(caption, label, "l" + "r" * 10, header,
                         lambda city: _city_blocks(city, cells), note,
                         size=r"\footnotesize\setlength{\tabcolsep}{3pt}")


def tab_ob_vs_dp(D, fam, label, caption):
    """The manuscript's table of incremental effects of OB relative to DP, one subtable per
    city, with the disruption-zone rates of the two policies side by side."""
    def cells(city, n, p):
        rate = lambda a, col: D.rate(city, fam, n, p, a, col)
        dd = lambda met: D.diff(city, fam, n, p, "OB-DP", met)
        cd = float(D.cost[(city, fam, n, p, True, "A6", "default")]["mean_served_user_cost"])
        co = float(D.cost[(city, fam, n, p, True, "A8", "default")]["mean_served_user_cost"])
        return [str(n),
                _imp(rate("A6", OV), rate("A8", OV), dd(M_OV)),
                f2(rate("A6", DIS)), _star(rate("A8", DIS), dd(M_DIS)),
                _imp(rate("A6", NON), rate("A8", NON), dd(M_NON)),
                _imp(cd, co, dd("served_user_cost_mean")),
                f2(D.raw(city, fam, n, p, "A8", "mean_dispatches")
                   / D.raw(city, fam, n, p, "A6", "mean_dispatches"))]
    header = lambda city: [
        r"\textbf{Surge} & " + " & ".join([
            FLEET_H, _imp_name(r"\mathrm{overall}", "OB", "DP"),
            _rej("dis", "DP"), _rej("dis", "OB"),
            _imp_name(r"\mathrm{non}", "OB", "DP"),
            _imp_name(r"C_u^{\mathrm{real}}", "OB", "DP"),
            r"\shortstack{\textbf{Disp.}\\\textbf{Ratio}}"]) + r" \\"]
    note = (r"Disp. Ratio $=N_{\mathrm{disp}}^{\mathrm{OB}}/N_{\mathrm{disp}}^{\mathrm{DP}}$, where "
            r"$N_{\mathrm{disp}}$ is the number of disruption-aware anticipatory dispatches.")
    return table_by_city(caption, label, "l" + "r" * 7, header,
                         lambda city: _city_blocks(city, cells), note)


def tab_norebal(D, fam, label):
    """The system without rebalancing (NR) in the layout of the benchmark table."""
    def cells(city, n, p):
        e = D.eff[(city, fam, n, p, True, "A0", "-")]
        c = D.cost[(city, fam, n, p, True, "A0", "-")]
        runs = float(D.pooled[(city, fam, n, p, True, "A0", "-")]["runs"])
        vkt = f"{float(e['vkt_total_km']) / runs:,.0f}".replace(",", "{,}")
        return [str(n)] + [f2(D.rate(city, fam, n, p, "A0", col)) for col in (OV, DIS, NON)] + [
            f2(float(c["mean_served_user_cost"])), vkt]
    city_cols = (FLEET_H + " & " + " & ".join(_rej(m, "NR") for m in ("overall", "dis", "non"))
                 + r" & \shortstack{\textbf{Served}\\\textbf{$C_u^{\mathrm{real}}$}} & "
                 r"\shortstack{\textbf{VKT}\\\textbf{(km)}}")
    note = None  # every symbol and term is defined in the manuscript text
    return table("Rejection Rates without Rebalancing by Surge Level and Fleet Size"
                 + ("." if fam == "LOCALIZED" else " in the Stress Scenario."),
                 label, "l" + "r" * 12, _two_city_header(city_cols, 6), _surge_blocks(cells),
                 note, resize=True)


LADDER = [("A1", "Benchmark (BM)", "No", "Idle"),
          ("A3", "Forecast heuristic", "Yes", "Idle"),
          ("A5", "DP", "Yes", "Idle"),
          ("A7", "OB", "Yes", "Idle"),
          ("A4", "Forecast heuristic", "Yes", "Idle + working"),
          ("A6", "DP", "Yes", "Idle + working"),
          ("A8", "OB", "Yes", "Idle + working")]


def tab_ladder(D):
    """The ladder of comparison policies, one panel per surge level."""
    def rows_for(phi):
        rows = []
        for j, (arm, name, fc, veh) in enumerate(LADDER):
            if j in (1, 4):
                rows.append(r"\addlinespace")
            r = [name, veh]
            for city in CITIES:
                r += [f2(D.rate(city, "LOCALIZED", LADDER_FLEET, phi, arm, c)) for c in (OV, DIS, NON)]
                r.append(f2(D.raw(city, "LOCALIZED", LADDER_FLEET, phi, arm, "mean_dispatches"), 0)
                         if arm not in ("A0", "A1") else "--")
            rows.append(" & ".join(r) + r" \\")
        return rows
    header = [r" & & \multicolumn{4}{c}{Manhattan} & \multicolumn{4}{c}{Utrecht} \\",
              r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
              r"Policy & Vehicles" + f" & {S_OV} & {S_DIS} & {S_NON} & Disp." * 2
              + r" \\"]
    note = None  # every symbol and term is defined in the manuscript text
    return table_panels("Rejection Rates along the Ladder of Comparison Policies" + regime(),
                        "tab:ladder", "ll" + "cccc" * 2, header,
                        [(rf"$\phi={phi_s(p)}$.", rows_for(p)) for p in (2.0, 3.0)], note,
                        size=r"\footnotesize\setlength{\tabcolsep}{4pt}")


def matched_rows(D, scen, phis, flag_unmatched=False, with_diff=True):
    rows = []
    for city in CITIES:
        rows.append(city_block(9 if with_diff else 8, city))
        for n in FLEETS[city]:
            for i, p in enumerate(phis):
                m = D.matched[(city, scen, n, p)]
                g = lambda c: float(m[c])
                ok = m["match_ok"] == "1"
                d = (g("ob_minus_dpm_overall"), g("ob_minus_dpm_overall_lo"),
                     g("ob_minus_dpm_overall_hi"),
                     g("ob_minus_dpm_overall_lo") > 0 or g("ob_minus_dpm_overall_hi") < 0)
                rows.append(" & ".join(([
                    fleet_s(n) if i == 0 or len(phis) == 1 else "", phi_s(p),
                    f2(g("ob_dispatches"), 0),
                    f2(g("matched_dispatches"), 0) + ("$^{\\dagger}$" if flag_unmatched and not ok else ""),
                    f2(g("dp_dispatches"), 0),
                    f"{f2(g('dp_overall'))} ({f2(g('dp_disrupted'), 1)})",
                    f"{f2(g('dpm_overall'))} ({f2(g('dpm_disrupted'), 1)})",
                    f"{f2(g('ob_overall'))} ({f2(g('ob_disrupted'), 1)})"]
                    + ([ci(d)] if with_diff else []))) + r" \\")
            if len(phis) > 1:
                rows.append(r"\addlinespace")
        if len(phis) > 1:
            rows.pop()
        rows.append(r"\midrule")
    rows.pop()
    return rows


MATCH_HEADER = [r" & & \multicolumn{3}{c}{Dispatches per run} & "
                rf"\multicolumn{{3}}{{c}}{{{S_OV} ({S_DIS}), \%}} & OB $-$ Matched DP, \\",
                r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
                r"Fleet & $\phi$ & OB & \shortstack{Matched\\DP} & DP & DP & "
                rf"\shortstack{{Matched\\DP}} & OB & {S_OV} (pp) \\"]


def tab_matched_full(D, scen, label):
    note = ("The last column is the mean over the 12 disruption series of the paired difference, "
            "in percentage points, with the 95\\% bootstrap interval in brackets; $^{*}$ marks an "
            "interval that excludes zero.")
    if scen == "STRESS":
        note += (" $^{\\dagger}$ marks a regime in which the closest requirement scale leaves "
                "the dispatch count more than 5\\% away from that of OB.")
    return table(f"DP at the Dispatch Count of OB in the {SCEN[scen].capitalize()} Scenario.",
                 label, "llccccccc", MATCH_HEADER,
                 matched_rows(D, scen, PHIS, flag_unmatched=True, with_diff=True), note,
                 size=r"\footnotesize")


def regime_mean(D, city, fam, arm, col, src="eff"):
    vals = []
    for n in FLEETS[city]:
        for p in PHIS:
            variant = "-" if arm in ("A0", "A1", "A2") else "default"
            r = getattr(D, src)[(city, fam, n, p, True, arm, variant)]
            vals.append(float(r[col]))
    return vals


def tab_distance(D, fam="LOCALIZED", label="tab:distance"):
    rows, defined = [], {}
    for city in CITIES:
        rows.append(city_block(7, city))
        bm_tot = regime_mean(D, city, fam, "A1", "vkt_total_km")
        for arm, name in (("A1", "BM"), ("A6", "DP"), ("A8", "OB")):
            r = [name]
            for col in ("vkt_loaded_km_per_served", "vkt_empty_km_per_served",
                        "vkt_reposition_km_per_served", "vkt_total_km_per_served"):
                r.append(f2(statistics.mean(regime_mean(D, city, fam, arm, col))))
            if arm == "A1":
                r += ["--", "--"]
            else:
                tot = regime_mean(D, city, fam, arm, "vkt_total_km")
                ch = [100 * (a / b - 1) for a, b in zip(tot, bm_tot)]
                r.append(f2(statistics.mean(ch), 1))
                mk = [v for v in (fnum(D.marg[(city, fam, n, p, True, "default", arm)]["dvkt_total_per_dserved"])
                                  for n in FLEETS[city] for p in PHIS) if v is not None]
                defined[(city, name)] = len(mk)
                r.append(f2(statistics.median(mk), 1) if mk else "--")
            rows.append(" & ".join(r) + r" \\")
        rows.append(r"\addlinespace")
    rows.pop()
    header = [r" & \multicolumn{4}{c}{Distance per served request (km)} & & \\",
              r"\cmidrule(lr){2-5}",
              r"Policy & Loaded & \shortstack{Empty to\\pick-up} & Rebalancing & Total & "
              r"$\Delta$VKT (\%) & \shortstack{Marginal km\\per request} \\"]
    cnt = lambda pol: " and ".join(f"{defined[(c, pol)]} of 12 regimes in {c}" for c in CITIES)
    note = ("Distances per served request and $\\Delta$VKT are means over the 12 regimes of each "
            "city. ``Marginal km per request'' is the median over the regimes in which the "
            "policy serves more requests than BM "
            f"({cnt('DP')} for DP; {cnt('OB')} for OB).")
    return table("Distance Travelled per Served Request and per Additional Served Request"
                 + ("." if fam == "LOCALIZED" else " in the Stress Scenario."),
                 label, "lcccccc", header, rows, note)


def tab_cost_service(D, fam="LOCALIZED", label="tab:cost_service"):
    """Section 6.3.3: fleet distance next to the cost of served requests and the rejection
    rates, over all requests and by request group. Means over the 12 regimes of each city."""
    mean = statistics.mean
    cells_of = lambda city: [(n, p) for n in FLEETS[city] for p in PHIS]
    rows = []
    for city in CITIES:
        rows.append(city_block(11, city))
        bm_tot = regime_mean(D, city, fam, "A1", "vkt_total_km")
        for arm, name in (("A1", "BM"), ("A6", "DP"), ("A8", "OB")):
            r = [name]
            if arm == "A1":
                r += ["--", "--"]
            else:
                tot = regime_mean(D, city, fam, arm, "vkt_total_km")
                r.append(f2(mean(100 * (a / b - 1) for a, b in zip(tot, bm_tot)), 1))
                mk = [v for v in (fnum(D.marg[(city, fam, n, p, True, "default", arm)]
                                       ["dvkt_total_per_dserved"]) for n, p in cells_of(city))
                      if v is not None]
                r.append(f2(statistics.median(mk), 1) if mk else "--")
            r.append(f2(mean(regime_mean(D, city, fam, arm, "mean_served_user_cost", "cost")), 3))
            rej = lambda col: f2(mean(D.rate(city, fam, n, p, arm, col) for n, p in cells_of(city)))
            zon = lambda col: f2(mean(D.zone_value(city, fam, n, p, arm, col)
                                      for n, p in cells_of(city)), 1)
            r += [rej(OV), rej(DIS), zon("mean_wait_s_dis"), zon("net_detour_s_dis"),
                  rej(NON), zon("mean_wait_s_non"), zon("net_detour_s_non")]
            rows.append(" & ".join(r) + r" \\")
        rows.append(r"\addlinespace")
    rows.pop()
    grp = lambda s: (s + r" & \shortstack{Waiting\\time (s)} & \shortstack{Detour\\(s)}")
    header = [r" & \multicolumn{2}{c}{Fleet distance} & \multicolumn{2}{c}{All requests} & "
              r"\multicolumn{3}{c}{Disrupted requests} & "
              r"\multicolumn{3}{c}{Non-disrupted requests} \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
              r"Policy & \shortstack{$\Delta$VKT\\(\%)} & \shortstack{Marginal km\\per request} & "
              r"\shortstack{$C_u^{\mathrm{real}}$\\(USD)} & " + S_OV + " & " + grp(S_DIS) + " & "
              + grp(S_NON) + r" \\"]
    note = ("Entries are means over the 12 regimes of each city; ``Marginal km per request'' "
            "is the median defined in Table~\\ref{tab:distance}.")
    return table("Fleet Distance, Served-User Cost, and Rejection Rates by Request Group ("
                 + SCEN[fam].capitalize() + " Scenario).", label, "l" + "c" * 10, header, rows,
                 note, size=r"\footnotesize\setlength{\tabcolsep}{4pt}")


def tab_stress_summary(D, label="tab:stress_summary"):
    """Section 6.7: rejection rates of BM, DP and OB in the localized and the stress scenario,
    side by side. Means over the 12 regimes of each city."""
    rows = []
    for city in CITIES:
        rows.append(city_block(7, city))
        for arm, name in (("A1", "BM"), ("A6", "DP"), ("A8", "OB")):
            r = [name]
            for fam in ("LOCALIZED", "STRESS"):
                for col in (OV, DIS, NON):
                    r.append(f2(statistics.mean(D.rate(city, fam, n, p, arm, col)
                                                for n in FLEETS[city] for p in PHIS)))
            rows.append(" & ".join(r) + r" \\")
        rows.append(r"\addlinespace")
    rows.pop()
    header = [r" & \multicolumn{3}{c}{Localized scenario} & \multicolumn{3}{c}{Stress scenario} \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
              "Policy" + f" & {S_OV} & {S_DIS} & {S_NON}" * 2 + r" \\"]
    return table("Rejection Rates in the Localized and the Stress Scenario (Means over the 12 "
                 "Regimes of Each City).", label, "lcccccc", header, rows, None)


FE = [("PF", "None (perfect forecast)"),
      ("FE=POS500_T150", "Position 500 m, onset 150 s"),
      ("FE=POS1000_T300", "Position 1{,}000 m, onset 300 s"),
      ("FE=POS2000_T600", "Position 2{,}000 m, onset 600 s"),
      ("FE=SIZE_DUR_0P3", "Radius and duration wrong"),
      ("FE=MISS0P25", "25\\% of disruptions missed"),
      ("FE=MISS0P5", "50\\% of disruptions missed"),
      ("FE=FA1", "False alarms, 1 per hour"),
      ("FE=FA2", "False alarms, 2 per hour"),
      ("DEMAND_FORECAST_MODE=MISSPECIFIED;PHI_FACTOR=0.5;FE=PHI0P5", "$\\phi$ assumed at half its value"),
      ("DEMAND_FORECAST_MODE=MISSPECIFIED;PHI_FACTOR=2.0;FE=PHI2P0", "$\\phi$ assumed at twice its value"),
      ("DEMAND_FORECAST_MODE=ONLINE;FE=ONLINE", "$\\phi$ estimated online")]


FE_GROUPS = [
    (r"Position and onset error", [
        ("FE=POS500_T150", "500 m, 150 s"),
        ("FE=POS1000_T300", "1{,}000 m, 300 s"),
        ("FE=POS2000_T600", "2{,}000 m, 600 s")]),
    (r"In addition to a position and onset error of 1{,}000 m and 300 s", [
        ("FE=SIZE_DUR_0P3", "Radius and duration wrong"),
        ("FE=MISS0P25", "25\\% of disruptions missed"),
        ("FE=MISS0P5", "50\\% of disruptions missed"),
        ("FE=FA1", "False alarms, 1 per hour"),
        ("FE=FA2", "False alarms, 2 per hour"),
        ("DEMAND_FORECAST_MODE=MISSPECIFIED;PHI_FACTOR=0.5;FE=PHI0P5", "$\\phi$ assumed at half its value"),
        ("DEMAND_FORECAST_MODE=MISSPECIFIED;PHI_FACTOR=2.0;FE=PHI2P0", "$\\phi$ assumed at twice its value"),
        ("DEMAND_FORECAST_MODE=ONLINE;FE=ONLINE", "$\\phi$ estimated online")])]


def tab_forecast_error(D, phi=2.0, label="tab:forecast_error_vs_perfect_paired_results"):
    """One subtable per city: forecast errors as rows, DP and OB as column blocks, with the
    disruption-zone and the overall rejection rate and the protection retained for each."""
    n = LADDER_FLEET

    def cells(bm, pf, fe, disp):
        # disruption zone: rate and protection retained (share of the perfect-forecast
        # reduction relative to BM that remains); overall: rate and deviation from the
        # perfect forecast in percentage points; mean dispatches per run
        return [f2(fe[DIS]), f2(100.0 * (bm[DIS] - fe[DIS]) / (bm[DIS] - pf[DIS]), 1),
                f2(fe[OV]), signed(fe[OV] - pf[OV]), f2(disp, 0)]

    def rows_fn(city):
        rate = lambda arm, col, var=None: D.rate(city, "LOCALIZED", n, phi, arm, col, variant=var)
        disp = lambda arm, var=None: D.raw(city, "LOCALIZED", n, phi, arm, "mean_dispatches",
                                           variant=var)
        bm = {c: rate("A1", c) for c in (DIS, OV)}
        pf = {arm: {c: rate(arm, c) for c in (DIS, OV)} for arm in ("A6", "A8")}
        rows = ["BM (no forecast) & " + " & ".join([f2(bm[DIS]), "--", f2(bm[OV]), "--", "--"] * 2) + r" \\"]
        rows.append(" & ".join(["Perfect forecast"] + cells(bm, pf["A6"], pf["A6"], disp("A6"))
                               + cells(bm, pf["A8"], pf["A8"], disp("A8"))) + r" \\")
        for title, items in FE_GROUPS:
            rows.append(r"\addlinespace")
            rows.append(rf"\multicolumn{{11}}{{l}}{{\textit{{{title}}}}} \\")
            for var, name in items:
                r = [r"\quad " + name]
                for arm in ("A6", "A8"):
                    r += cells(bm, pf[arm], {c: rate(arm, c, var) for c in (DIS, OV)},
                               disp(arm, var))
                rows.append(" & ".join(r) + r" \\")
        return rows
    pr = lambda pol: rf"$\mathrm{{PR}}_{{\mathrm{{dis}}}}^{{\mathrm{{{pol}}}}}$"
    dl = lambda pol: rf"$\Delta_{{\mathrm{{overall}}}}^{{\mathrm{{{pol}}}}}$"
    nd = lambda pol: rf"$N_{{\mathrm{{disp}}}}^{{\mathrm{{{pol}}}}}$"
    header = lambda city: ["Forecast error & " + " & ".join(
        [_rej("dis", "DP"), pr("DP"), _rej("overall", "DP"), dl("DP"), nd("DP"),
         _rej("dis", "OB"), pr("OB"), _rej("overall", "OB"), dl("OB"), nd("OB")]) + r" \\"]
    note = None  # every symbol and term is defined in the manuscript text
    return table_by_city("Disruption-Zone Protection and Overall Rejection under Forecast Errors"
                         + regime(phi),
                         label, "l" + "r" * 10, header, rows_fn, note,
                         size=r"\footnotesize\setlength{\tabcolsep}{1.9pt}")


SENS = [("default", "Default", True),
        ("REQUIREMENT_SCALE=0.25", "Requirement scale 0.25", True),
        ("REQUIREMENT_SCALE=0.5", "Requirement scale 0.5", True),
        ("REQUIREMENT_SCALE=0.75", "Requirement scale 0.75", True),
        ("REQUIREMENT_SCALE=1.5", "Requirement scale 1.5", True),
        ("SLICE_DURATION=300", "Wave length 5 min", True),
        ("SLICE_DURATION=900", "Wave length 15 min", True),
        ("LOOKAHEAD_WINDOW=600", "Lookahead 10 min", True),
        ("LOOKAHEAD_WINDOW=1200", "Lookahead 20 min", True),
        ("COVERAGE_FLOOR=False", "Coverage floor removed", True),
        ("KAPPA_HALF", "$\\kappa^{\\text{normal}}$ halved", False),
        ("KAPPA_DOUBLE", "$\\kappa^{\\text{normal}}$ doubled", False),
        ("OVERALL_BALANCE_NONDISRUPTION_K=16", "16 source zones", False),
        ("OVERALL_BALANCE_NONDISRUPTION_K=64", "64 source zones", False),
        ("OVERALL_BALANCE_W_DIS=2.0", "Disruption weight 2", False),
        ("OVERALL_BALANCE_W_DIS=4.0", "Disruption weight 4", False)]


def kappa_variants(D, city):
    """The two kappa variants of a city, ordered by kappa_normal (halved, doubled)."""
    vs = sorted({k[6] for k in D.pooled if k[0] == city and k[6].startswith("kappa=")},
                key=lambda v: float(v.split("/")[1]))
    return {"KAPPA_HALF": vs[0], "KAPPA_DOUBLE": vs[1]}


def tab_sensitivity(D):
    rows = []
    kv = {c: kappa_variants(D, c) for c in CITIES}
    for j, (var, name, has_dp) in enumerate(SENS):
        if j in (1, 5, 7, 9, 10, 12, 14):
            rows.append(r"\addlinespace")
        r = [name]
        for city in CITIES:
            v = kv[city].get(var, var)
            for arm in ("A8", "A6"):
                if arm == "A6" and not has_dp:
                    r += ["--", "--"]
                    continue
                r.append(f2(D.rate(city, "LOCALIZED", LADDER_FLEET, 2.0, arm, OV, variant=v)))
                r.append(f2(D.rate(city, "LOCALIZED", LADDER_FLEET, 2.0, arm, DIS, variant=v)))
        rows.append(" & ".join(r) + r" \\")
    header = [r" & \multicolumn{4}{c}{Manhattan} & \multicolumn{4}{c}{Utrecht} \\",
              r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
              r" & \multicolumn{2}{c}{OB} & \multicolumn{2}{c}{DP} & \multicolumn{2}{c}{OB} & "
              r"\multicolumn{2}{c}{DP} \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
              "Setting" + f" & {S_OV} & {S_DIS}" * 4 + r" \\"]
    note = ("Each row changes one setting and keeps all others at their default. Settings "
            "that exist only in OB have no DP entry.")
    return table("Sensitivity of OB and DP to Their Design Parameters" + regime(2.0), "tab:sensitivity",
                 "lcccccccc", header, rows, note, size=r"\footnotesize", resize=True)


def tab_dp_theta(D):
    """DP over the requirement scale, OB at its default (best-against-best comparison)."""
    thetas = [("REQUIREMENT_SCALE=0.25", "0.25"), ("REQUIREMENT_SCALE=0.5", "0.5"),
              ("REQUIREMENT_SCALE=0.75", "0.75"), ("default", "1"), ("REQUIREMENT_SCALE=1.5", "1.5")]
    rows = []
    for k, city in enumerate(CITIES):
        if k:
            rows.append(r"\addlinespace")
        for j, (col, sym) in enumerate(((OV, S_OV), (DIS, S_DIS))):
            r = [city if j == 0 else "", sym]
            r += [f2(D.rate(city, "LOCALIZED", LADDER_FLEET, 2.0, "A6", col, variant=v)) for v, _ in thetas]
            r.append(f2(D.rate(city, "LOCALIZED", LADDER_FLEET, 2.0, "A8", col, variant="default")))
            rows.append(" & ".join(r) + r" \\")
    header = [r" & & \multicolumn{5}{c}{DP, requirement scale $\theta$} & OB \\",
              r"\cmidrule(lr){3-7}\cmidrule(lr){8-8}",
              "City & Rate (\\%) & " + " & ".join(t for _, t in thetas) + r" & $\theta=1$ \\"]
    return table("Rejection Rates under DP against the Requirement Scale $\\theta$, with OB at Its "
                 "Default" + regime(2.0), "tab:requirement_scale", "llcccccc", header, rows)


def tab_coverage(D):
    arms = [("A1", "-", "BM"), ("A6", "default", "DP"),
            ("A6", "COVERAGE_FLOOR=False", "DP, coverage floor removed"),
            ("A8", "default", "OB"), ("A8", "COVERAGE_FLOOR=False", "OB, coverage floor removed")]
    rows = []
    for arm, var, name in arms:
        r = [name]
        for city in CITIES:
            c = D.cov[(city, "LOCALIZED", LADDER_FLEET, 2.0, True, arm, var)]
            r.append(f2(100 * float(c["mean_coverage_idle"]), 1))
        rows.append(" & ".join(r) + r" \\")
    header = [r"Policy & Manhattan & Utrecht \\"]
    note = ("Achieved coverage is the mean share of the nodes of a disrupted zone, in \\%, that an "
            "idle vehicle can reach within the maximum waiting time at the start of a wave.")
    return table("Achieved Coverage of the Disrupted Zones at the Start of a Wave" + regime(2.0),
                 "tab:coverage", "lcc", header, rows, note)


def tab_runtime(D):
    """Layout of the manuscript's runtime table: one row per city and policy at the largest
    fleet and the highest surge level. Values are medians over the 12 disruption series."""
    phi, fam = 3.0, "LOCALIZED"
    rows = []
    for city in CITIES:
        n = max(FLEETS[city])
        for arm, name in (("A1", "BM"), ("A6", "DP"), ("A8", "OB")):
            v = [r for r in D.runs
                 if r["city"] == city and r["family"] == fam and int(r["fleet"]) == n
                 and float(r["phi"]) == phi and r["arm"] == arm and r["walk_restriction"] == "True"
                 and r["variant"] in ("-", "default")]
            wall = statistics.median(float(r["wall_time_s"]) for r in v) / 60.0
            if arm == "A1":
                solve = ["--", "--", "--"]
            else:
                t = [float(r["max_epoch_solve_s"]) for r in v]
                solve = [f2(statistics.median(t)), f2(max(t)),
                         str(sum(int(r["slow_solve_epochs_over_60s"] or 0) for r in v))]
            rows.append(" & ".join([city, name, fleet_s(n), f2(wall)] + solve) + r" \\")
        rows.append(r"\midrule")
    rows.pop()
    b = lambda a, c: rf"\shortstack{{\textbf{{{a}}}\\\textbf{{{c}}}}}"
    header = [r"\textbf{City} & \textbf{Policy} & " + b("Fleet", "size") + " & "
              + b("Total runtime", "(min)") + " & " + b("Slowest decision,", "median (s)") + " & "
              + b("Slowest decision,", "maximum (s)") + " & "
              + r"\shortstack{\textbf{Decisions}\\$>60$\textbf{ s}} \\"]
    note = None  # every symbol and term is defined in the manuscript text
    return table("Simulation Runtime under the Largest Fleet and Highest Demand Settings.",
                 "tab:runtime_summary", "llrrrrr", header, rows, note,
                 size=r"\small\setlength{\tabcolsep}{4pt}")


# ----------------------------------------------------------------------------- main
MAIN = [("runtime_summary", tab_runtime), ("exposure", tab_exposure),
        ("bm_impact", tab_bm_impact),
        ("dp_complete", lambda D: tab_complete(
            D, "LOCALIZED", "A6", "DP", "tab:dp_complete_results",
            "Complete DP Results for Manhattan and Utrecht Relative to the Benchmark.")),
        ("ob_vs_dp_incremental", lambda D: tab_ob_vs_dp(
            D, "LOCALIZED", "tab:ob_vs_dp_incremental_results",
            "Incremental Effects of Overall-Balance Rebalancing Relative to "
            "Disruption-Priority Rebalancing.")),
        ("cost_service", tab_cost_service),
        ("dp_requirement_scale", tab_dp_theta),
        ("forecast_error", tab_forecast_error),
        ("stress_summary", tab_stress_summary)]

APPENDIX = [
    ("app_fleet_kappa", tab_fleet_kappa),
    ("app_walk_surge", tab_walk_surge),
    ("app_zone_ops", tab_zone_ops),
    ("app_nr", lambda D: tab_norebal(D, "LOCALIZED", "tab:nr")),
    ("app_ob_complete", lambda D: tab_complete(
        D, "LOCALIZED", "A8", "OB", "tab:ob_complete_results",
        "Complete OB Results for Manhattan and Utrecht Relative to the Benchmark.")),
    ("app_bm_stress", lambda D: tab_bm_impact(D, "STRESS", "tab:bm_stress")),
    ("app_dp_complete_stress", lambda D: tab_complete(
        D, "STRESS", "A6", "DP", "tab:dp_complete_stress",
        "Complete DP Results Relative to the Benchmark in the Stress Scenario.")),
    ("app_ob_complete_stress", lambda D: tab_complete(
        D, "STRESS", "A8", "OB", "tab:ob_complete_stress",
        "Complete OB Results Relative to the Benchmark in the Stress Scenario.")),
    ("app_ob_vs_dp_stress", lambda D: tab_ob_vs_dp(
        D, "STRESS", "tab:ob_vs_dp_stress",
        "Incremental Effects of Overall-Balance Rebalancing Relative to "
        "Disruption-Priority Rebalancing in the Stress Scenario.")),
    ("app_nr_stress", lambda D: tab_norebal(D, "STRESS", "tab:nr_stress")),
    ("app_ladder", tab_ladder),
    ("app_sensitivity", tab_sensitivity), ("app_coverage", tab_coverage),
    ("app_matched_localized", lambda D: tab_matched_full(D, "LOCALIZED", "tab:matched_localized")),
    ("app_matched_stress", lambda D: tab_matched_full(D, "STRESS", "tab:matched_stress")),
    ("app_forecast_error_phi3", lambda D: tab_forecast_error(D, 3.0, "tab:forecast_error_phi3")),
    ("app_distance", tab_distance),
    ("app_distance_stress", lambda D: tab_distance(D, "STRESS", "tab:distance_stress"))]

# Figures built by analysis/manuscript_figures.py, shown in the preview when they exist.
FIG_DIR = "figures"
PAIRED_CAP = ("Paired differences in rejection rates between policies in {city} in the {scen} "
              "scenario. Rows of panels show DP $-$ BM, OB $-$ BM and OB $-$ DP; columns show "
              "$\\mathrm{{REJ}}_{{\\mathrm{{overall}}}}$, $\\mathrm{{REJ}}_{{\\mathrm{{dis}}}}$ and "
              "$\\mathrm{{REJ}}_{{\\mathrm{{non}}}}$. Each box contains the differences of the 12 "
              "disruption series of one regime, in percentage points, and the diamond is their "
              "mean with the 95\\% bootstrap interval. Boxes are grouped by fleet size and shaded "
              "by surge level. The vertical scale differs between panels.")
FE_CAP = ("Deviation of the rejection rates from their values with a perfect forecast under "
          "each forecast error in {city} (localized scenario, 2{{,}}500 vehicles). Rows of panels "
          "show DP and OB; columns show $\\mathrm{{REJ}}_{{\\mathrm{{overall}}}}$, "
          "$\\mathrm{{REJ}}_{{\\mathrm{{dis}}}}$ and $\\mathrm{{REJ}}_{{\\mathrm{{non}}}}$. Each box "
          "contains the deviations of the 12 disruption series, in percentage points, and the "
          "diamond is their mean with the 95\\% bootstrap interval. The errors below the "
          "horizontal line are applied in addition to a position and onset error of 1{{,}}000 m "
          "and 300 s. The horizontal scale differs between panels, and is several times wider "
          "for DP than for OB.")
LADDER_CAP = ("Paired differences in rejection rates between successive steps of the ladder of "
              "comparison policies (localized scenario, 2{,}500 vehicles). Each box contains the "
              "differences of the 12 disruption series, in percentage points, and the diamond is "
              "their mean with the 95\\% bootstrap interval. The first three steps use idle "
              "vehicles only; the next three add working vehicles to one policy; the last step "
              "compares DP with the forecast heuristic when both use idle and working vehicles. "
              "The horizontal scale differs between panels.")
# The map-style figures (disruption series, rebalancing schedule, regime heatmaps,
# source depletion) are drawn by analysis/original_style_figures.py and keep their
# figure environments in the manuscript.
WALK_CAP = ("Relative increase in $\\mathrm{{REJ}}_{{\\mathrm{{dis}}}}$ under the benchmark caused by "
            "the walking restriction, against the surge level $\\phi$ ({city}, localized "
            "scenario). The relative increase is the difference between the pooled "
            "$\\mathrm{{REJ}}_{{\\mathrm{{dis}}}}$ with and without the walking restriction, divided "
            "by the rate without it. Bands are 95\\% bootstrap intervals over the 12 disruption "
            "series; an open marker is an interval that includes zero.")
FIGURES = ([(f"walking_relative_impact_{c.lower()}", WALK_CAP.format(city=c))
            for c in ("Manhattan", "Utrecht")] + [("ladder_steps", LADDER_CAP)]
           + [(f"forecast_error_{c.lower()}", FE_CAP.format(city=c)) for c in CITIES]
           + [(f"paired_{c.lower()}_{SCEN[f]}", PAIRED_CAP.format(city=c, scen=SCEN[f]))
              for f in ("LOCALIZED", "STRESS") for c in CITIES])

PREVIEW = r"""\documentclass[a4paper,11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[top=2.5cm,bottom=2.5cm,left=2.5cm,right=2.5cm]{geometry}
\usepackage{booktabs,multirow,graphicx,amsmath,float}
\usepackage[labelsep=endash,textfont=it]{caption}
\usepackage{subcaption}
\begin{document}
\section*{Main body}
%MAIN%
\clearpage
\section*{Appendix}
%APPENDIX%
\section*{Figures}
%FIGURES%
\end{document}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "output" / "tables"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    D = Data()
    head = "% Generated by analysis/manuscript_tables.py from tables/all/. Do not edit by hand.\n"
    appendix = [(n, fn) for n, fn in APPENDIX if n != "app_zone_ops" or D.zone]
    if len(appendix) < len(APPENDIX):
        print("app_zone_ops skipped: tables/all/zone_ops.csv is missing "
              "(analysis/run_details.py zone_ops, on Gadi)")
    for name, fn in MAIN + appendix:
        (out / f"{name}.tex").write_text(head + fn(D), encoding="utf-8")
        print("wrote", out / f"{name}.tex")
    inp = lambda items: "\n".join(rf"\input{{{n}}}" + "\n" + r"\clearpage" for n, _ in items)
    figs = []
    for name, cap in FIGURES:
        if (out.parent / FIG_DIR / f"{name}.pdf").exists():
            figs.append("\\begin{figure}[p]\n\\centering\n"
                        f"\\includegraphics[width=\\textwidth]{{../{FIG_DIR}/{name}.pdf}}\n"
                        f"\\caption{{{cap}}}\n\\label{{fig:{name}}}\n\\end{{figure}}\n\\clearpage")
    (out / "preview.tex").write_text(
        PREVIEW.replace("%MAIN%", inp(MAIN)).replace("%APPENDIX%", inp(appendix))
        .replace("%FIGURES%", "\n".join(figs)), encoding="utf-8")
    print("wrote", out / "preview.tex")


if __name__ == "__main__":
    main()
