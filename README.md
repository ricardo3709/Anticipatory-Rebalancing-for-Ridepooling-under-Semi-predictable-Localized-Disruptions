# Replication package: Anticipatory Rebalancing for Ridepooling under Semi-predictable Localized Disruptions to Walking Willingness

This repository exists for one purpose: to replicate the results of the paper
named above. It holds the simulator, the experiment specifications, the
analysis scripts and the aggregate result tables. It is not a general-purpose
ridepooling library and is not developed further.

The run-level outputs and the input data are too large for git and are
deposited separately:

> **Data deposit:** https://doi.org/10.6084/m9.figshare.35351065

Release v1.0.0 of this repository is archived with its own DOI:

> **Code archive:** https://doi.org/10.6084/m9.figshare.35351596

## What is where

| Path | Content |
|---|---|
| `Simulator_Disruption/src/` | simulator, dispatcher and rebalancing policies (benchmark, reactive, forecast heuristic, DP, OB) |
| `Simulator_Disruption/main_parallel.py` | runs one experiment arm on a process pool |
| `Simulator_Disruption/disruption_generation.py` | generator of the disruption series (localized and stress scenarios) |
| `Simulator_Disruption/NCI_results/` | plotting helpers used by `analysis/original_style_figures.py` |
| `experiments/b0` … `b8`, `b7b` | one JSON run specification per experiment arm; `blocks/<block>.txt` lists the arms of a block |
| `experiments/disruption_series/` | the 12 disruption series per city and scenario |
| `experiments/make_arms.py` | generator of the run specifications of blocks b0 to b8 |
| `calibration/` | calibrated fleet sizes and wave productivity |
| `analysis/` | scripts that build every table and figure from the run outputs |
| `tables/` | aggregate result tables built by `analysis/` |
| `NCI/` | job scripts used on the NCI Gadi supercomputer (PBS) |
| `DATA.md` | input data: sources, time windows, what is and is not published |
| `HEURISTICS.md` | implementation rules of the simulator beyond the paper's description |
| `checksums.txt` | SHA-256 of every input file |

The data deposit holds `inputs.tar` (networks, travel-time matrices, meeting
points, Manhattan requests, aggregate demand summaries) and one archive of run
outputs per experiment block (`runs_b0.tar` … `runs_b8.tar`, 8,712 runs).

In file names, arm names and run outputs the stress scenario carries the key
`CURRENT`; the tables name it `STRESS`. The localized scenario is `LOCALIZED`.

## Install

    conda env create -f environment.yml        # Python 3.9, local
    # or, as on Gadi: Python 3.11 venv, pip install -r requirements-gadi.txt

Running simulations needs Gurobi 12.0.2 with a licence. Rebuilding the tables
from the deposited run outputs does not need Gurobi.

## Replicate the tables from the deposited run outputs

Extract the deposit into the repository so that the paths recorded in the run
outputs resolve:

    tar xf inputs.tar && mv inputs/NYC inputs/Utrecht Simulator_Disruption/
    for f in runs_b*.tar; do tar xf "$f" -C Simulator_Disruption; done   # -> Simulator_Disruption/runs/

Then, from the repository root:

    R=Simulator_Disruption/runs
    python analysis/reproduce.py --results $R --out tables/all --rejection-cost 5 20 \
        --arm-glob "b1_*,b2_*,b3_*,b4_*,b5_*,b6_*,b8_*"
    python analysis/matched_dp.py --runs $R/b1_a6_* $R/b1_a8_* $R/b2_a6_* $R/b2_a8_* $R/b7_* $R/b7b_* \
        --out tables/all --tolerance 0.05
    python analysis/run_details.py zone_ops --runs $R --out tables/all
    python analysis/run_details.py siw      --runs $R --out tables/all
    python analysis/run_details.py maps     --runs $R --out tables/all
    python analysis/run_details.py series --city manhattan --series 11 --runs $R --out tables/all
    python analysis/run_details.py series --city utrecht   --series 8  --runs $R --out tables/all
    python analysis/exposure_table.py --out tables/b0/exposure.csv --runs \
        $R/b0_manhattan_exposure_current $R/b0_manhattan_exposure_localized \
        $R/b0_utrecht_exposure_current $R/b0_utrecht_exposure_localized
    python analysis/fleet_sizing.py --out check/ --runs \
        $R/b0_manhattan_sizing_base_none $R/b0_manhattan_sizing_base_njo \
        $R/b0_utrecht_sizing_base_none $R/b0_utrecht_sizing_base_njo
    python analysis/calibrate_kappa.py --out check/ --runs \
        $R/b0_manhattan_sizing_base_njo $R/b0_utrecht_sizing_base_njo \
        $R/b0_manhattan_kappa_nowalk $R/b0_utrecht_kappa_nowalk \
        --fleets-file calibration/fleets_manhattan.json calibration/fleets_utrecht.json
    python analysis/matched_dp_round2.py --points tables/all/matched_dp_points.csv \
        --first-round calibration/dp_matched_guess.json --out check/dp_matched_round2.json

These commands rebuild the files of `tables/all/` and `tables/b0/` exactly as
stored here; `check/kappa_<city>.json` equals `calibration/kappa_<city>.json`,
and `check/dp_matched_round2.json` equals `calibration/dp_matched_round2.json`.
`check/fleets_<city>.json` holds the fleet sizes recommended by the script; the
stored `calibration/fleets_<city>.json` additionally records the fleet sizes
chosen by the authors, which the experiments and the kappa calibration use.
`calibration/dp_matched_guess.json`, the starting requirement scales of block
b7, is written from `tables/all/pooled.csv` by
`python experiments/make_arms.py b7 --from-pooled tables/all/pooled.csv`, which
also rewrites the specifications of b7. The LaTeX tables and the figures of the
paper are then produced from `tables/` by

    python analysis/manuscript_tables.py                 # -> output/tables/
    python analysis/manuscript_figures.py                # -> output/figures/
    python analysis/original_style_figures.py            # map figures; needs geopandas, contextily

## Re-run the simulations

    cd Simulator_Disruption
    SIM_RUN_SPEC=../experiments/b2/b2_a6_manhattan_localized.json python main_parallel.py --dry-run
    SIM_RUN_SPEC=../experiments/b2/b2_a6_manhattan_localized.json python main_parallel.py --processes 8

Each run writes `runs/<ARM_ID>/<run>/`. On a PBS cluster, a whole block is
submitted with `NCI/submit_block.sh experiments/blocks/<block>.txt` after
setting the project code in the `NCI/*.pbs` headers. All random seeds are
recorded in every `run_summary.json` and in the run specifications.

The blocks build on each other: b0 gives the fleet sizes and kappa in
`calibration/`, the results of b1 and b2 give the requirement scales of b7,
and those of b7 give the scales of b7b (see the section on the tables). The run
specifications in `experiments/` are regenerated by `experiments/make_arms.py`.

The Manhattan experiments can be re-run from the deposit. The Utrecht
experiments cannot, because the Utrecht request data are confidential (see
`DATA.md`); for Utrecht the deposit holds the run outputs without request
locations and times, which is sufficient to rebuild every table.

## Implementation heuristics

The simulator solves the paper's dispatching and rebalancing problems with a
few implementation rules: a request is inserted without reordering the stops
already scheduled, walking nodes are chosen after the insertion positions,
each request and each benchmark target consider their 50 nearest vehicles, and
the k-means and demand-estimation steps of DP and OB use fixed iteration and
window settings. `HEURISTICS.md` lists all of them, with the file and function
that implement each.

## Code version

All experiments were run on 14 and 15 December 2026 on NCI Gadi (Intel Xeon
Platinum 8470Q, Python 3.11.0, Gurobi 12.0.2) with one version of the
simulator code. This repository holds that code without the parts that no
experiment executes (support for other cities, options that no experiment
switches on, functions that are never called) and without development
comments; it is the reference version for replication.

As a check, one full-length run from each of 97 arms (all arms of B0, B1, B2,
B4 and B8 and a selection from B3, B5, B6, B7 and B7b, covering every policy
and both cities) was repeated with the code of this repository on the same
hardware. Every output file was identical to that of the paper run, apart from
timing and memory measurements and bookkeeping fields of `run_summary.json`
(the position of the run in its arm and the recorded settings of options that
are not part of this release).

## Licence and citation

* Code: MIT licence (`LICENSE`).
* Result tables in `tables/` and `calibration/`, and the run outputs and demand
  summaries of the data deposit: CC BY 4.0.
* Road networks, travel-time matrices and meeting points in the deposit are
  derived from OpenStreetMap data (© OpenStreetMap contributors) and are
  available under the Open Database License (ODbL).
* The Manhattan requests are derived from the NYC TLC trip records and keep
  the terms of that source.

Please cite the paper, the data deposit (doi:10.6084/m9.figshare.35351065) and
the code archive (doi:10.6084/m9.figshare.35351596) when using this material.
