"""
constants are found here

Experiment-relevant constants are wrapped as ``X = spec_get("X", default)``:
a run-spec JSON named by the SIM_RUN_SPEC environment variable overrides the
default (see src/simulator/run_spec.py). Without a spec every default applies.
"""
from src.simulator.run_spec import spec_get, check_all_keys_consumed

import pickle
import os
import pandas as pd
from dateutil.parser import parse

class ConfigManager:
    def __init__(self):
        self.settings = {
            "PENALTY": 100000.0,
            "MAX_NUM_VEHICLES_TO_CONSIDER": 50,
            "MOVING_AVG_WINDOW": 40,
            "TEST_DAY": 8, # dummy value
            "TEST_WORKDAY": "Monday", 
            "TEST_MONTH": "2016_03",
        }
    def get(self, key):
        return self.settings[key]
    def set(self, key, value):
        self.settings[key] = value

# Simulation Config
SIMULATION_DURATION = spec_get("SIMULATION_DURATION", 3600*2)# 60 minutes = 3600 seconds
WARMUP_DURATION = spec_get("WARMUP_DURATION", 3600*0.5) # 60 minutes = 3600 seconds
COOLDOWN_DURATION = spec_get("COOLDOWN_DURATION", 3600*1) # 60 minutes = 3600 seconds
TIME_STEP = 15 # 15 seconds

REBALANCE_FREQUENCY = spec_get("REBALANCE_FREQUENCY", 600) # 10 mins

# Benchmark (base-layer) rebalancer. "NJO": every NJO_INTERVAL seconds,
# also during warm-up and before the disruption layer, idle and rebalancing
# vehicles are sent toward requests rejected in the last MAX_REBALANCE_CONSIDER
# seconds (rebalancer_njo). "NONE": no base rebalancing. NJO_INTERVAL is separate from
# REBAL_DECISION_INTERVAL (the disruption layer's cadence).
BASE_REBALANCER = str(spec_get("BASE_REBALANCER", "NJO")).upper()
if BASE_REBALANCER not in ("NONE", "NJO"):
    raise ValueError(f"Unknown BASE_REBALANCER {BASE_REBALANCER!r}; expected NONE or NJO")
NJO_INTERVAL = spec_get("NJO_INTERVAL", REBALANCE_FREQUENCY)

WALKING_SPEED = 1.4 # m/s
MAX_WALKING_DISTANCE = spec_get("MAX_WALKING_DISTANCE", 400) # meters
MAX_WALKING_TIME = MAX_WALKING_DISTANCE / WALKING_SPEED # seconds

PW = 4.64/3600 # usd/s User's Cost of waiting
PV = 2.32/3600 # usd/s User's Cost of travelling in vehicle
PO = 3.48/3600 # usd/s Operator's Cost of operating a vehicle

COST_IN_WALK = 0 # usd/s 

# ================================================================================
# Disruption Settings
# ----- Anticipatory Disruption Rebalancing (Group 3) -----
# POLICY selects the disruption-rebalancing layer of the arm:
#   NONE     no disruption rebalancing ("non_anticipatory" in old filenames)
#   DP       anticipatory, disruption priority
#   OB       anticipatory, overall balance
#   REACTIVE reactive disruption rebalancing
#   FH       forecast-informed heuristic (src/rebalancer/forecast_heuristic.py)
# The legacy booleans below are derived from it and must not be set in a spec.
POLICY = str(spec_get("POLICY", "OB")).upper()
_POLICY_FLAGS = {
    "NONE": (False, False, "OVERALL_BALANCE"),
    "DP": (True, False, "DISRUPTION_PRIORITY"),
    "OB": (True, False, "OVERALL_BALANCE"),
    "REACTIVE": (False, True, "OVERALL_BALANCE"),
    "FH": (True, False, "FORECAST_HEURISTIC"),
}
if POLICY not in _POLICY_FLAGS:
    raise ValueError(f"Unknown POLICY {POLICY!r}; expected one of {sorted(_POLICY_FLAGS)}")
ANTICIPATORY_REBALANCE, REACTIVE_REBALANCE, ANTICIPATORY_REBALANCE_METHOD = _POLICY_FLAGS[POLICY]
# Eligibility: True = idle, working and benchmark-rebalancing vehicles
# are candidates (DP/OB/FH full eligibility); False = the benchmark's
# eligibility, idle and benchmark-rebalancing vehicles only.
ANTICIPATORY_INCLUDE_WORKING_VEHICLES = spec_get("ANTICIPATORY_INCLUDE_WORKING_VEHICLES", True)

#only for overall balance anticipatory rebalancing
OVERALL_BALANCE_KAPPA_DIS = spec_get("OVERALL_BALANCE_KAPPA_DIS", 1.0)  # κ^dis — expected pax served per veh in disrupted zones
OVERALL_BALANCE_KAPPA_NON = spec_get("OVERALL_BALANCE_KAPPA_NON", 2.0)       # κ^non — expected pax served per veh in normal zones
# Optional calibration JSON (analysis/calibrate_kappa.py output, e.g.
# calibration/kappa_manhattan.json). When set, each run uses the kappa_dis /
# kappa_normal of its own fleet size from that file instead of the two values
# above; relative paths are resolved against the repository root.
KAPPA_CALIBRATION_FILE = spec_get("KAPPA_CALIBRATION_FILE", None)
OVERALL_BALANCE_W_DIS = spec_get("OVERALL_BALANCE_W_DIS", 1.0)           # weight on Σu_dis in p_balance (1.0 = original symmetric, >1 biases toward filling disrupted waves)

REBAL_DECISION_INTERVAL = spec_get("REBAL_DECISION_INTERVAL", 120)         # ILP cadence (s); proposal §Decision frequency
REACTIVE_LAG = spec_get("REACTIVE_LAG", 10*60)   # Observation lag/cadence (s) for reactive disruption rebalancing
REACTIVE_COMMITMENT_KEY = "reactive" # in-flight key used in place of an anticipatory wave index
LOOKAHEAD_WINDOW = spec_get("LOOKAHEAD_WINDOW", 1800)               # W — wave (k, w) is visible iff its arrival deadline T_{k,w}^dl ∈ [t, t+W]
SLICE_DURATION = spec_get("SLICE_DURATION", 10 * 60)              # Δ — wave length (s); 30-min disruption splits into 3 waves
OCCUPANCY = OVERALL_BALANCE_KAPPA_DIS          # κ — empirical pax served per anti veh per slice (replaces C as divisor)
OVERALL_BALANCE_NONDISRUPTION_K = spec_get("OVERALL_BALANCE_NONDISRUPTION_K", 32)  # q — k-means zones for the current non-disrupted area
FORECAST_WINDOW = spec_get("FORECAST_WINDOW", 30*60) # 30 mins, the time window to consider the emerging disruptions

DISRUPTION_HISTORY_WINDOW = spec_get("DISRUPTION_HISTORY_WINDOW", 30 * 60)   # X — backward window for arrival-rate estimation; must be ≥ longest disruption duration
DISRUPTION_ALPHA = spec_get("DISRUPTION_ALPHA", 1.0)                # α — opportunity-cost weight in P1
# Demand forecast for the per-wave balance (src/rebalancer/wave_balance.py):
#   KNOWN_PHI     phi_hat * pre-onset baseline (phi applied once)
#   ONLINE        PHI_PRIOR * baseline before onset, observed rate after onset
#   MISSPECIFIED  KNOWN_PHI with phi_hat = PHI_FACTOR * phi
DEMAND_FORECAST_MODE = str(spec_get("DEMAND_FORECAST_MODE", "KNOWN_PHI")).upper()
if DEMAND_FORECAST_MODE not in ("KNOWN_PHI", "ONLINE", "MISSPECIFIED"):
    raise ValueError(f"Unknown DEMAND_FORECAST_MODE {DEMAND_FORECAST_MODE!r}")
MIN_BASELINE_WINDOW = spec_get("MIN_BASELINE_WINDOW", 300)  # s; shorter pre-onset window -> frozen value
PHI_PRIOR = spec_get("PHI_PRIOR", 1.0)        # ONLINE: multiplier before onset
ONLINE_WINDOW = spec_get("ONLINE_WINDOW", 600)  # s; ONLINE: observation window after onset
PHI_FACTOR = spec_get("PHI_FACTOR", 1.0)      # MISSPECIFIED: phi_hat = PHI_FACTOR * phi
# Coverage floor: requirement >= greedy covering count and floor targets
# placed at the covering nodes. False: requirement is demand-based only.
COVERAGE_FLOOR = spec_get("COVERAGE_FLOOR", True)
# Aggressiveness theta: disrupted-zone requirement ceil(theta * n_exp),
# applied identically by DP and OB. 1.0 leaves the method unchanged.
REQUIREMENT_SCALE = spec_get("REQUIREMENT_SCALE", 1.0)
# Run-level walking restriction. False: no request is walking-restricted
# (pure surge); in-zone group labels are set either way. Per event, the
# series column walk_restricted (default 1) and phi (blank = run-level phi).
WALK_RESTRICTION = bool(spec_get("WALK_RESTRICTION", True))
# kappa calibration: every request is walking-restricted at both ends,
# with or without events. In-zone group labels are not affected.
WALK_RESTRICTION_CITYWIDE = bool(spec_get("WALK_RESTRICTION_CITYWIDE", False))
# kappa that DP/OB use for an event without the walking restriction (or with
# WALK_RESTRICTION false): "normal" (default) is kappa_normal, because
# passengers in such a zone can still walk and are pooled as in normal
# operation; "dis" uses kappa_dis for every event. No effect when every event
# is walking-restricted.
KAPPA_FOR_UNRESTRICTED_EVENTS = str(spec_get("KAPPA_FOR_UNRESTRICTED_EVENTS", "normal")).lower()
if KAPPA_FOR_UNRESTRICTED_EVENTS not in ("dis", "normal"):
    raise ValueError(f"Unknown KAPPA_FOR_UNRESTRICTED_EVENTS {KAPPA_FOR_UNRESTRICTED_EVENTS!r}")

DISRUPTION_SURGE_EPSILON = spec_get("DISRUPTION_SURGE_EPSILON", 3.0)       # ε — demand-surge multiplier (1.0 = off)

# Forecast-error sweep hooks (zero ⇒ perfect forecast)
DISRUPTION_FORECAST_DT_STD = spec_get("DISRUPTION_FORECAST_DT_STD", 300)     # s  — magnitude of Δt temporal shift (std of normal distribution)
DISRUPTION_FORECAST_DS_MAX = spec_get("DISRUPTION_FORECAST_DS_MAX", 1000)     # m  — magnitude of Δs spatial offset (max disrance of shift)
# forecast-error model (forecast objects separate from realized events).
#   ds_max_m / dt_std_s        centre offset (uniform node within ds_max of the
#                              true centre) and onset/end shift N(0, dt_std);
#                              default to the two legacy keys above
#   radius_factor_logsd        predicted radius = radius * exp(logsd * z)
#   duration_factor_logsd      predicted duration = duration * exp(logsd * z)
#   p_miss                     probability that an event has no forecast
#   false_alarm_rate_per_h     Poisson rate of forecasts without an event,
#                              drawn with the scenario generator of the family
#   level_id                   label only (run outputs)
# The forecast RNG is seeded by the series seed and the numeric error fields
# only (not policy, fleet, phi or level_id).
_FE_DEFAULTS = {"level_id": None, "ds_max_m": DISRUPTION_FORECAST_DS_MAX,
                "dt_std_s": DISRUPTION_FORECAST_DT_STD, "radius_factor_logsd": 0.0,
                "duration_factor_logsd": 0.0, "p_miss": 0.0, "false_alarm_rate_per_h": 0.0}
_fe_given = dict(spec_get("FORECAST_ERROR", {}) or {})
_fe_unknown = set(_fe_given) - set(_FE_DEFAULTS)
if _fe_unknown:
    raise KeyError(f"FORECAST_ERROR has unknown fields {sorted(_fe_unknown)}")
FORECAST_ERROR = {**_FE_DEFAULTS, **_fe_given}
if not 0.0 <= float(FORECAST_ERROR["p_miss"]) <= 1.0:
    raise ValueError("FORECAST_ERROR.p_miss must be in [0, 1]")

# Single source of truth for all randomness. Every RNG in the simulator
# should be seeded from this value so runs are bit-reproducible.
SEED = spec_get("SEED", 42)

SERVICE_TIME = 30 # seconds for each PU/DO

SIM_PENALTY = 100000.0 #penalty for ignoring a request
SIM_MAX_NUM_VEHICLES_TO_CONSIDER = 50
REBALANCE_MAX_NUM_VEHICLES_TO_CONSIDER = 50

# Data File Path
ROOT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

MAP_NAME = spec_get("MAP_NAME", "Manhattan")

if MAP_NAME == "Manhattan":
    PATH_ALL_PATH_MATRIX_MEMMAP = f"{ROOT_PATH}/NYC/NYC_Manhattan_AllPathMatrix.npy"
    PATH_ALL_PATH_TIME_MATRIX_MEMMAP = f"{ROOT_PATH}/NYC/NYC_Manhattan_AllPathTimeMatrix.npy"
    PATH_ALL_PATH_DISTANCE_MATRIX_MEMMAP = f"{ROOT_PATH}/NYC/NYC_Manhattan_AllPathDistanceMatrix.npy"
    PATH_NODE_ADJ_MATRIX_MEMMAP = f"{ROOT_PATH}/NYC/Manhattan_Node_Adjacency_Matrix.npy"
    PATH_NODES = f"{ROOT_PATH}/NYC/Manhattan_Nodes.pickle"
    PATH_NODE_HIERARCHY = f"{ROOT_PATH}/NYC/NYC_Manhattan_Node_Hierarchy.csv"
    NUM_NODES = 4091
    NUM_AREA = 32

    PATH_MEETING_POINTS = f"{ROOT_PATH}/NYC/NYC_Manhattan_Meeting_Points_SRS.csv"

    PATH_DISRUPTION = f"{ROOT_PATH}/NYC/disruption_series/NYC_Manhattan_disruptions_series_010_seed_52.csv"

elif MAP_NAME == "Utrecht":
    PATH_ALL_PATH_MATRIX_MEMMAP = f"{ROOT_PATH}/Utrecht/Utrecht_AllPathMatrix_NEW.npy"
    PATH_ALL_PATH_TIME_MATRIX_MEMMAP = f"{ROOT_PATH}/Utrecht/Utrecht_AllPathTimeMatrix_NEW.npy"
    PATH_ALL_PATH_DISTANCE_MATRIX_MEMMAP = f"{ROOT_PATH}/Utrecht/Utrecht_AllPathDistanceMatrix_NEW.npy"
    PATH_NODE_ADJ_MATRIX_MEMMAP = f"{ROOT_PATH}/Utrecht/Utrecht_Node_Adjacency_Matrix_NEW.npy"
    PATH_NODES = f"{ROOT_PATH}/Utrecht/Utrecht_Nodes_ZONE.pickle"
    PATH_NODE_HIERARCHY = f"{ROOT_PATH}/Utrecht/Utrecht_node_hierarchy.csv"
    PATH_ISOLATED_NODES = f"{ROOT_PATH}/Utrecht/Utrecht_IsolatedNodes.pkl"
    NUM_NODES = 9616
    NUM_AREA = 32

    PATH_MEETING_POINTS = f"{ROOT_PATH}/Utrecht/Utrecht_Meeting_Points_ILP_Weighted_0.5_r400_d100_log.csv"

    PATH_DISRUPTION = f"{ROOT_PATH}/Utrecht/disruption_series/Utrecht_disruptions_series_000_seed_42.csv"


PATH_DISRUPTION = spec_get("PATH_DISRUPTION", PATH_DISRUPTION)  # default; sweeps pass the series path per task

AREA_IDS = list(range(NUM_AREA))

if MAP_NAME == 'Manhattan':
    FLEET_SIZE = [3000]
    VEH_CAPACITY = [3]
elif MAP_NAME == 'Utrecht':
    FLEET_SIZE = [2000]
    VEH_CAPACITY = [3]

FLEET_SIZE = spec_get("FLEET_SIZE", FLEET_SIZE)

MAX_PICKUP_WAIT_TIME = 5*60 # 5 min
MAX_DETOUR_TIME = 10*60 # 10 min


MAX_DELAY_REBALANCE = 10*60 # 10 min

REBALANCER_PENALTY = 80000.0 #penalty for ignoring a request in rebalancer
MAX_REBALANCE_CONSIDER = spec_get("MAX_REBALANCE_CONSIDER", 3600)

# Experiment arm and sweep (run spec)
# ARM_ID names the experiment arm; the output directory and file names derive
# from it only (<out_root>/<ARM_ID>/<run>/).
ARM_ID = str(spec_get("ARM_ID", "default"))

# Sweep lists used by main_parallel.py and NCI/main_parallel_nci.py.
SURGE_EPSILON_LIST = spec_get("SURGE_EPSILON_LIST", [1.25, 1.5, 2.0, 3.0])
if MAP_NAME == "Manhattan":
    _DEFAULT_FLEET_SIZE_LIST = [1500, 2000, 3000]
elif MAP_NAME == "Utrecht":
    _DEFAULT_FLEET_SIZE_LIST = [1000, 1500, 2000]
else:
    _DEFAULT_FLEET_SIZE_LIST = list(FLEET_SIZE)
FLEET_SIZE_LIST = spec_get("FLEET_SIZE_LIST", _DEFAULT_FLEET_SIZE_LIST)
NUM_DISRUPTION_SERIES = spec_get("NUM_DISRUPTION_SERIES", 12)
# Scenario family of the disruption series (disruption_generation.py):
# {"FAMILY": "CURRENT" | "LOCALIZED" | "NO_EVENTS" | <custom>, ...overrides}.
SCENARIO = spec_get("SCENARIO", {"FAMILY": "CURRENT"})
# Optional subset of series ids to run (default: all NUM_DISRUPTION_SERIES).
DISRUPTION_SERIES_IDS = spec_get("DISRUPTION_SERIES_IDS", None)
REPEAT_SIMULATION = spec_get("REPEAT_SIMULATION", 1)

# Fail on spec keys that no constant above reads (typos, removed keys).
check_all_keys_consumed()
