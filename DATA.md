# Input data

The input data are not in git. They are in `inputs.tar` of the data deposit
(see `README.md`) and belong in `Simulator_Disruption/NYC/` and
`Simulator_Disruption/Utrecht/`. `checksums.txt` lists the SHA-256 of every
file the configuration reads:

    python analysis/make_checksums.py | diff - checksums.txt

## Manhattan (published)

* Requests: NYC TLC yellow-taxi trip records of 8 March 2016
  (`NYC/Yellow_Taxi_Data/2016_03/NYC_full_day_8.csv`), mapped to the nodes of
  the Manhattan network.
* Time window: the simulator reads the requests from 10:00 and sets 10:00 as
  time zero. A run covers a 30-minute warm-up, a two-hour main window and a
  one-hour cool-down without new requests, so the requests used are those of
  10:00–12:30 and the evaluated requests are those of 10:30–12:30.
* Filtering at load: requests with more passengers than the vehicle capacity,
  or with the same origin and destination, are dropped.
* Network (from OpenStreetMap) and travel times: `NYC_Manhattan_AllPath{,Time,Distance}Matrix.npy`,
  `Manhattan_Node_Adjacency_Matrix.npy`, `Manhattan_Nodes.pickle`,
  `NYC_Manhattan_Node_Hierarchy.csv`; meeting points
  `NYC_Manhattan_Meeting_Points_SRS.csv`.
* Preparation notebook: `NYC/Manhattan_Map_Preparation.ipynb` (outputs cleared).

## Utrecht (requests not published)

* The Utrecht demand is adapted from smart-card tap data and cannot be
  published. The deposit therefore contains no Utrecht request file, and the
  Utrecht run outputs contain no request-level location or time.
* The demand set carries no clock time; a run uses its first 2.5 hours
  (warm-up and main window), as in Manhattan.
* Expected request schema, for readers who obtain the data from the provider
  (`Utrecht/Utrecht_Requests_distributed_bfs.csv`): `ReqID, Oid, Did, ReqTime, Size`.
* Aggregate description: `demand_summary_utrecht.csv` in the deposit (number of
  requests and passengers, requests per 15 minutes, group sizes, direct travel
  times). `demand_summary_manhattan.csv` gives the same for Manhattan.
* Network (from OpenStreetMap), travel-time matrices and meeting points are published:
  `Utrecht_*_NEW.npy`, `Utrecht_Nodes_Zone.pickle`, `Utrecht_IsolatedNodes.pkl`,
  `Utrecht_node_hierarchy.csv`,
  `Utrecht_Meeting_Points_ILP_Weighted_0.5_r400_d100_log.csv`.
* Processing notebooks: `Utrecht/data_processing.ipynb`,
  `Utrecht/map_preparation.ipynb` (outputs cleared).

### Utrecht run outputs in the deposit

* `requests_public.csv.gz` replaces `requests.csv.gz`. It has one row per
  request with group labels, outcome, waiting, in-vehicle and walking values,
  but without `req_time`, `ori`, `des`, `pu_node`, `do_node`, `pu_time`, `do_time`.
* `opportunity_costs.csv.gz` is not included, and `vehicles.csv.gz` has no
  `final_node` column. No table or figure uses either.
* All other files are as written by the simulator.

## Generated inputs (published)

* Disruption series: `experiments/disruption_series/<city>/<family>/series_<id>_seed_<seed>.csv`
  (`Simulator_Disruption/disruption_generation.py`, seed 42 + series id).
* Forecast realizations: `forecasts.csv` of every run.
* Random seeds: `run_summary.json` of every run (`simulation_seed`,
  `demand_surge_seed`, `disruption_series_seed`, `forecast_seed`) and the arm
  `manifest*.json`.
