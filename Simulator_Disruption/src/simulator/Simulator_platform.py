from src.simulator.disruption import Disruption
from src.simulator.config import * #defines the constants
import math
import pandas as pd
import numpy as np
from src.simulator.types import *
from src.simulator.config import *
from src.simulator.vehicle import Veh
from src.simulator.request import Req, EVAL_END
from src.simulator.statistic import Statistic
from src.simulator.route_functions import *
from src.dispatcher.dispatch_sba import *
from src.dispatcher.ilp_assign import *
from src.dispatcher.scheduling import *
from src.rebalancer.rebalancer_ilp_assignment import *
from src.rebalancer.rebalancer_njo import *
from src.rebalancer.anticipatory_disruption_ilp import anticipatory_disruption_ilp
from src.rebalancer.overall_balance_disruption_ilp import (
    build_source_shortage_context,
    build_non_disruption_partitions,
    overall_balance_disruption_ilp,
)
from src.rebalancer.source_withdrawal_accounting import (
    build_shortage_inducing_withdrawal_record,
)
from src.rebalancer.reactive_disruption_ilp import reactive_disruption_ilp
from src.utility.utility_functions import *
import logging
from tqdm import tqdm
import pickle
import time
import json
from pathlib import Path


class Simulator_Platform(object):
    @staticmethod
    def _scalar_setting(value):
        if isinstance(value, (list, tuple, np.ndarray)):
            return value[0]
        return value
     
    def __init__(self, config: ConfigManager, init_type='UNIFORM'):
        self.config = config
        self.fleet_size = int(
            self._scalar_setting(self.config.settings.get("FLEET_SIZE", FLEET_SIZE))
        )
        self.disruption_surge_epsilon = float(
            self._scalar_setting(
                self.config.settings.get(
                    "DISRUPTION_SURGE_EPSILON", DISRUPTION_SURGE_EPSILON
                )
            )
        )
        self.simulation_seed = int(self.config.settings.get("SIMULATION_SEED", SEED))
        self.demand_surge_seed = int(
            self.config.settings.get("DEMAND_SURGE_SEED", self.simulation_seed)
        )
        if self.fleet_size <= 0:
            raise ValueError(f"FLEET_SIZE must be positive, got {self.fleet_size}")
        self.kappa_dis, self.kappa_non, self.kappa_source = self._resolve_kappa()
        self.statistic = Statistic() #initialize the statistic class, Need to check whether there will be multiple instances of this class
        self.statistic.demand_surge_seed = self.demand_surge_seed
        self.system_time = 0      
        self.accumulated_request = []
        # Rolling log of every request revealed in the last
        # max(DISRUPTION_HISTORY_WINDOW, REACTIVE_LAG) seconds. This is
        # the demand observation the rebalancers receive; accumulated_request
        # only ever holds the current 15-second step.
        self.demand_log = deque()
        self.demand_log_window = max(DISRUPTION_HISTORY_WINDOW, REACTIVE_LAG)
        self._demand_logged_until = -math.inf
        # Rejected requests the benchmark rebalancer may target. Trimmed to the
        # last MAX_REBALANCE_CONSIDER seconds of request time (rebalancer_njo
        # ignores older ones anyway), so it no longer grows without bound.
        self.rejected_reqs = deque()
        self._rejected_ids = set()
        self.last_req_ID = 0
        self.warm_up_last_req_ID = 0

        self.current_month = None
        self.current_date = None
        self.current_workday = None

        # Use deque to achieve moving average. 12 means 3 minutes
        MOVING_AVG_WINDOW = self.config.get("MOVING_AVG_WINDOW")    
        self.num_of_generate_req_for_areas_dict_movingAvg = {i: deque(maxlen=MOVING_AVG_WINDOW) for i in AREA_IDS} # {area_id: generate_req} used in reward calculation
        self.num_of_rejected_req_for_areas_dict_movingAvg = {i: deque(maxlen=MOVING_AVG_WINDOW) for i in AREA_IDS} # {area_id: rejected_req} used in reward calculation
        self.num_of_attraction_for_areas_dict_movingAvg = {i: deque(maxlen=MOVING_AVG_WINDOW) for i in AREA_IDS} # {destination area_id: generate_req} used in reward calculation

        # Initialize the fleet with random initial positions.
        self.vehs = []
        # Initialize the demand generator.
        self.reqs = []
        # Baseline requests after the evaluation window are not loaded;
        # surge request IDs still start after the largest ID in the file so
        # that they are unchanged by the drop.
        self.num_requests_dropped_after_window = 0
        self._max_loaded_req_id = 0
        self.current_cycle_rej_rate = []

        self.total_time_step = int(SIMULATION_DURATION/TIME_STEP)
        
        if init_type == 'UNIFORM':
            self.theta = 30.0
        else:
            self.theta = float(np.random.uniform(5,55)) #initialize the theta value for reward calculation
        
        # override the theta value for simple walking
        self.theta = 0.0

        self.past_rejections = []
        self.past_costs = []
        self.past_operators_costs = []
        self.past_users_costs = []
        self.idle_veh_num_list = []
        self.past_thetas = []
        
        print("---------------------------------")
        print(f"[INFO] Platform is initialized.")
        print(f"[INFO] Fleet size: {self.fleet_size}")
        print(f"[INFO] Disruption surge epsilon: {self.disruption_surge_epsilon}")
        print(f"[INFO] Vehicle capacity: {VEH_CAPACITY[0]}")
        print(f"[INFO] Walking cost: {COST_IN_WALK} usd/s")
        print(f"[INFO] Walking max distance: {MAX_WALKING_DISTANCE} meters") 
        print("---------------------------------")

        if MAP_NAME == 'Manhattan': # [ReqID Oid Did ReqTime Size]
            if init_type == 'UNIFORM': #eval mode
                self.full_req_loader(0,0, fixed_day=10, config=self.config)
            else:
                self.full_req_loader(0,0, config=self.config)

            node_id_uniform = self.initial_nodes(self.fleet_size)
            for i in range(self.fleet_size):
                if init_type == 'UNIFORM':
                    # Evenly spaced over node index.
                    self.vehs.append(Veh(i, self.system_time, node_id_uniform[i], VEH_CAPACITY[0]))
                elif init_type == 'RANDOM':
                    # Initialize the vehicles with random initial positions.
                    node_id_random = np.random.randint(1, NUM_NODES+1)
                    self.vehs.append(Veh(i, self.system_time, node_id_random, VEH_CAPACITY[0]))
        
        
        elif MAP_NAME == 'Utrecht':
            if init_type == 'UNIFORM': #eval mode
                self.full_req_loader(0,0, fixed_day=10, config=self.config)
            else:
                self.full_req_loader(0,0, config=self.config)

            # read isolated nodes from pkl
            with open(PATH_ISOLATED_NODES, 'rb') as f:
                isolated_nodes = pickle.load(f)
                
            node_id_uniform = self.initial_nodes(self.fleet_size, isolated_nodes)
            for i in range(self.fleet_size):
                if init_type == 'UNIFORM':
                    # Evenly spaced over the index of non-isolated nodes.
                    self.vehs.append(Veh(i, self.system_time, node_id_uniform[i], VEH_CAPACITY[0]))
                elif init_type == 'RANDOM':
                    # Initialize the vehicles with random initial positions.
                    node_id_random = np.random.randint(1, NUM_NODES+1)
                    while node_id_random in isolated_nodes:
                        node_id_random = np.random.randint(1, NUM_NODES+1)
                    self.vehs.append(Veh(i, self.system_time, node_id_random, VEH_CAPACITY[0]))
        
        else:
            assert (False and "[ERROR] WRONG MAP NAME SETTING! Please check the name of map in config!")
        
        self.req_init_idx = 1
        self._veh_by_id = {v.id: v for v in self.vehs}

        # Initialize the dispatcher and the rebalancer.
        self.dispatcher = DispatcherMethod.SBA
        self.rebalancer = RebalancerMethod.NJO
        
        # Preload historical requests into cache for better performance
        
        # Load disruptions
        self.disruptions = []
        self.disruption_loader()
        # Forecast objects (what the policies see), separate from the
        # realized events in self.disruptions.
        self.forecasts = []
        self._build_forecasts()

        # Stamp ground-truth disruption status onto all already-loaded requests.
        self.stamp_req_disruption()

        # Demand surge (proposal §2). When ε > 1 we materialise additional
        # requests inside each disruption's ground-truth window so the simulator
        # actually experiences the surge, instead of only the ILP's residual
        # calculation seeing an inflated D_k. ε ≤ 1 ⇒ no-op.
        # Surge on if any event's phi (its own, else the run's) exceeds 1.
        if self.disruptions and any(
                (d.phi if d.phi is not None else self.disruption_surge_epsilon) > 1.0
                for d in self.disruptions):
            from src.simulator.surge_requests_generator import generate_surge_requests
            surge_rng = np.random.default_rng(self.demand_surge_seed)
            starting_id = max(
                [self._max_loaded_req_id] + [r.Req_ID for r in self.reqs]) + 1
            surge_reqs, _ = generate_surge_requests(
                self.disruptions, self.reqs, starting_id, surge_rng,
                self.disruption_surge_epsilon, window_end=EVAL_END,
                log=self.statistic.surge_generation_log,
            )
            for r in surge_reqs:
                r.stamp_disruption(self.disruptions)
            self.reqs.extend(surge_reqs)
            # get_current_cycle_request iterates self.reqs with an early break
            # on Req_time > current_time — keep the list sorted by Req_time.
            self.reqs.sort(key=lambda r: r.Req_time)
            self.statistic.surge_requests_injected = [
                (r.Req_ID, r.Req_time, r.Ori_id, r.Des_id) for r in surge_reqs
            ]
            print(f"[INFO] Demand surge: injected {len(surge_reqs)} requests "
                  f"across {len(self.disruptions)} disruptions "
                  f"(ε={self.disruption_surge_epsilon}).")

        # Disruption rebalancing in-flight bookkeeping:
        # {(disruption_id, wave_idx_or_reactive_key) → {veh_id, ...}}.
        # Populated when a disruption rebalance dispatches a vehicle, then
        # rebuilt each cycle from vehicles that still carry a rebalance tail.
        self.in_flight_commitments = {}
        # veh_id -> index of its open dispatch record (bookkeeping).
        self._open_dispatches = {}
        # Last processed reactive epoch per disruption id. This makes the
        # reactive cadence explicitly per-zone and independent of
        # REBAL_DECISION_INTERVAL.
        self.reactive_rebalance_epochs = {}
        # Overall-balance non-disrupted partition cache. Rebuilt only when the
        # relevant predicted disruption set changes.
        self.overall_balance_partition_signature = None
        self.overall_balance_non_disruption_zones = []
        self.overall_balance_node_to_zone = {}

        # Disruption position snapshot bookkeeping. Each disruption is captured
        # at most once per snapshot type: 'predicted' when the system first
        # becomes aware (system_time + FORECAST_WINDOW >= predicted_start_time)
        # and 'onset' when system_time first crosses the true Start_time.
        self._predicted_snapshot_taken = set()
        self._onset_snapshot_taken = set()

        # Zone-opp-cost records are captured once per disruption and timing
        # label: 'predicted', 'onset', and 'finish'.
        self._zone_opp_cost_recorded_keys = set()
        # Backward-compatible alias used only to preserve older local code that
        # may inspect the object after construction.
        self._opp_cost_disruptions_seen = set()

    @staticmethod
    def initial_nodes(fleet_size, isolated_nodes=()):
        """Initial vehicle nodes, UNIFORM mode.

        Vehicles are evenly spaced over the index of the usable nodes (all
        nodes 1..NUM_NODES, minus Utrecht's isolated nodes):
        node_i = usable[(i * |usable|) // fleet_size]. Without isolated nodes
        this is node = 1 + (i * NUM_NODES) // fleet_size. It spans the whole
        index range for every fleet size; a fleet larger than the number of
        usable nodes puts ceil(fleet / |usable|) or fewer vehicles per node.
        """
        isolated = set(int(n) for n in isolated_nodes)
        usable = [n for n in range(1, NUM_NODES + 1) if n not in isolated]
        return [usable[(i * len(usable)) // fleet_size] for i in range(fleet_size)]

    def _resolve_kappa(self):
        """kappa_dis / kappa_normal for this run.

        Default: OVERALL_BALANCE_KAPPA_DIS / _NON from the run spec. With
        KAPPA_CALIBRATION_FILE set, the entry of this run's fleet size in that
        calibration JSON (analysis/calibrate_kappa.py) is used; a fleet that
        is not in the file is an error, never a silent default.
        """
        path = KAPPA_CALIBRATION_FILE
        if not path:
            return float(OVERALL_BALANCE_KAPPA_DIS), float(OVERALL_BALANCE_KAPPA_NON), "spec"
        from src.simulator.run_spec import REPO_ROOT
        p = Path(path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        data = json.loads(p.read_text())
        if str(data.get("city", MAP_NAME)).lower() != MAP_NAME.lower():
            raise ValueError(f"{p} is a calibration for {data.get('city')}, not {MAP_NAME}")
        entry = data.get("fleets", {}).get(str(self.fleet_size))
        if entry is None or entry.get("kappa_dis") is None or entry.get("kappa_normal") is None:
            raise KeyError(f"{p} has no calibrated kappa for fleet {self.fleet_size}")
        return float(entry["kappa_dis"]), float(entry["kappa_normal"]), str(p)

    def run_simulation(self):     
        if WARMUP_DURATION > 0:
            self.config.set("PENALTY", SIM_PENALTY)
            self.config.set("MAX_NUM_VEHICLES_TO_CONSIDER", SIM_MAX_NUM_VEHICLES_TO_CONSIDER)
            print(f"PENALTY: {self.config.get('PENALTY')}")
            print(f"MAX_NUM_VEHICLES_TO_CONSIDER: {self.config.get('MAX_NUM_VEHICLES_TO_CONSIDER')}")
            for _ in tqdm(range(int(WARMUP_DURATION/TIME_STEP)), desc=f"Warmup"):
                self.system_time += TIME_STEP
                self.run_cycle()

        self.config.set("PENALTY", SIM_PENALTY)
        self.config.set("MAX_NUM_VEHICLES_TO_CONSIDER", SIM_MAX_NUM_VEHICLES_TO_CONSIDER)
        self.warm_up_last_req_ID = self.last_req_ID
        print(f"PENALTY: {self.config.get('PENALTY')}")
        print(f"MAX_NUM_VEHICLES_TO_CONSIDER: {self.config.get('MAX_NUM_VEHICLES_TO_CONSIDER')}")
        for _ in tqdm(range(int(SIMULATION_DURATION/TIME_STEP)), desc=f"Simulation:{self.config.get('TEST_DAY')}-{self.config.get('TEST_WORKDAY')}"):
            self.system_time += TIME_STEP
            self.run_cycle()

        # cool down
        for _ in tqdm(range(int(COOLDOWN_DURATION/TIME_STEP)), desc=f"Cool down"):
            self.system_time += TIME_STEP
            self.update_veh_to_time()

        # get rejection rate
        self.update_final_statistic()
        return self.statistic

    
    def run_cycle(self):
        # Capture pre-disruption / onset fleet snapshots before any per-cycle
        # logic runs so positions reflect end-of-previous-cycle state — i.e.,
        # before this cycle's anticipatory or reactive rebalance can react.
        self._maybe_record_disruption_snapshot()

        # Record per-zone opp-cost whenever a previously-unseen disruption
        # enters the relevant predicted set.
        self._maybe_record_zone_opp_cost()

        # 2. Load requests that emerge in the current cycle.
        current_cycle_requests = self.get_current_cycle_request(self.system_time)
        self._update_demand_log(current_cycle_requests)

        # 2.1 Prune the accumulated requests. (Assigned requests and rejected requests are removed.)
        self.accumulated_request.extend(current_cycle_requests)
        current_rejected_reqs = self.prune_requests()
        # A request whose Req_time is a multiple of TIME_STEP is returned by
        # get_current_cycle_request in two consecutive cycles; it is decided
        # in the first and pruned before the dispatcher in the second (no
        # second dispatch attempt), but would be appended here twice.
        new_rejected = [r for r in current_rejected_reqs
                        if r.Req_ID not in self._rejected_ids]
        self._rejected_ids.update(r.Req_ID for r in new_rejected)
        self.rejected_reqs.extend(new_rejected)
        while (self.rejected_reqs and self.rejected_reqs[0].Req_time
               <= self.system_time - MAX_REBALANCE_CONSIDER):
            self.rejected_reqs.popleft()

        # 2.2 Load disruptions that emerge in forecast window.
        current_cycle_disruptions = self.get_current_cycle_disruption(self.system_time)

        # 3. Assign pending orders to vehicles.
        if self.dispatcher == DispatcherMethod.SBA:
            operators_cost_sum, users_cost_sum, users_cost_series, num_of_rejected_req_for_areas_dict_movingAvg = assign_orders_through_sba(self.accumulated_request, self.vehs, self.system_time, 
                                      self.num_of_rejected_req_for_areas_dict_movingAvg, self.num_of_generate_req_for_areas_dict_movingAvg, self.config, self.theta, self.reqs)
            self.num_of_rejected_req_for_areas_dict_movingAvg = num_of_rejected_req_for_areas_dict_movingAvg

        # Commitments as they stand after the dispatcher (a tail it
        # dropped in this cycle no longer counts when the policy solves).
        self._refresh_commitments(count_stale=True)

        # 4. Benchmark (base-layer) rebalancer: reposition idle and
        # rebalancing vehicles toward recently rejected requests. Runs in
        # warm-up too, and before the disruption layer below, so DP/OB see
        # REBALANCING vehicles as candidates. Off with BASE_REBALANCER="NONE".
        if BASE_REBALANCER == "NJO" and self.system_time % NJO_INTERVAL == 0:
            # Bookkeeping: destinations of vehicles credited to a zone at
            # the last anticipatory epoch, to count re-targets by the benchmark.
            last = {}
            for t_c, _, vid, _, _ in self.statistic.benchmark_credit_log:
                last[vid] = t_c
            latest_t = max(last.values()) if last else None
            credited_now = {vid: getattr(self._veh_by_id[vid], 'benchmark_destination', None)
                            for vid, t_c in last.items() if t_c == latest_t}
            relocations = rebalancer_njo(
                self.rejected_reqs, self.vehs, self.system_time)
            for vid, dest in credited_now.items():
                veh = self._veh_by_id[vid]
                if (getattr(veh, 'benchmark_assigned_at', None) == self.system_time
                        and veh.benchmark_destination != dest):
                    self.statistic.benchmark_retargets.append(
                        (self.system_time, vid, dest, veh.benchmark_destination))
            self.statistic.base_rebalance_relocations.append(
                (self.system_time, int(relocations)))

        # 4.5 Stamp feasibility flag on rejected disrupted-origin requests.
        # Counterfactual test: ignoring capacity and existing schedules, could
        # any veh's current position reach the Ori by Latest_PU_Time? If yes,
        # the rejection was due to fleet allocation (busy/misplaced), leaving
        # headroom for smarter policies. If no, the request is structurally
        # infeasible — no policy could save it given current spatial supply.
        if self.system_time > WARMUP_DURATION:
            for req in current_cycle_requests:
                if req.In_zone_PU_event < 0:
                    continue
                if req.Status not in (OrderStatus.REJECTED,
                                      OrderStatus.REJECTED_REBALANCED):
                    continue
                if req.Feasibility_Flag is not None:
                    continue
                deadline = req.Latest_PU_Time - self.system_time
                if deadline < 0:
                    req.Feasibility_Flag = 'impossible'
                    req.Idle_Feasibility_Flag = 'impossible'
                    req.Anticipatory_Feasibility_Flag = 'impossible'
                    continue
                any_flag = 'impossible'
                idle_flag = 'impossible'       # IDLE vehs only
                anti_flag = 'impossible'       # ANTICIPATORY_REBALANCING vehs
                for veh in self.vehs:
                    if get_timeCost(veh.current_node, req.Ori_id) <= deadline:
                        any_flag = 'feasible'
                        if veh.status == VehicleStatus.IDLE:
                            idle_flag = 'feasible'
                        elif veh.status == VehicleStatus.ANTICIPATORY_REBALANCING:
                            anti_flag = 'feasible'
                        if idle_flag == 'feasible' and anti_flag == 'feasible':
                            break
                req.Feasibility_Flag = any_flag
                req.Idle_Feasibility_Flag = idle_flag
                req.Anticipatory_Feasibility_Flag = anti_flag

        # 5. Get current cycle rejection rate
        # Per-cycle rejection series over requests revealed in this cycle only
        # (boundary requests returned again are not counted twice).
        current_rej_rate = self.get_rej_rate(
            [r for r in current_cycle_requests
             if r.Req_time > self.system_time - TIME_STEP
             or self.system_time == TIME_STEP])
        self.current_cycle_rej_rate.append(current_rej_rate)

        # 6. Update statistic after warmup
        if self.system_time > WARMUP_DURATION:
            # number of assigned req will be calculated at the end of simulation

            self.statistic.users_cost_series.extend(users_cost_series)
            
            self.past_rejections.append(current_rej_rate)
            self.statistic.rejection_rate_series.append(current_rej_rate)
            self.past_costs.append(operators_cost_sum + users_cost_sum)
            self.statistic.total_user_cost += users_cost_sum
            self.past_operators_costs.append(operators_cost_sum)
            self.past_users_costs.append(users_cost_sum)
            self.idle_veh_num_list.append(self.get_idle_veh_num())
            self.past_thetas.append(self.theta)
        
        # Disruption Rebalance (anticipatory ILP — proposal Group 3)
        if self.system_time > WARMUP_DURATION and self.system_time % REBAL_DECISION_INTERVAL == 0 and ANTICIPATORY_REBALANCE:
            self.disruption_rebalance(current_cycle_disruptions)
            # Check: benchmark relocations decided in this same cycle
            # (step 4, before the disruption layer) are visible to it.
            for t_c, _, vid, _, _ in self.statistic.benchmark_credit_log:
                if t_c == self.system_time and getattr(
                        self._veh_by_id[vid], 'benchmark_assigned_at', None) == self.system_time:
                    self.statistic.benchmark_credits_same_cycle += 1

        # Reactive Disruption Rebalance.
        if self.system_time > WARMUP_DURATION and REACTIVE_REBALANCE:
            self.reactive_disruption_rebalance()

        # 1. Update the vehicles' positions
        self.update_veh_to_time()
        self._record_achieved_coverage()

        # Rebuild in_flight_commitments from each disruption-rebalance type-0 tail.
        # A veh contributes to (zone_id, wave_idx_or_key) iff its status is still
        # ANTICIPATORY_REBALANCING AND its schedule still ends with the
        # corresponding tail node (status alone is insufficient because
        # scheduling.py may drop the tail upon surge-req insertion or
        # an expired deadline; vehicle.py releases vehs at the tail deadline
        # or, for reactive dispatches, on arrival).
        self._refresh_commitments()

        return operators_cost_sum, users_cost_sum

    def _overall_balance_relevant_disruptions(self):
        # Forecasts only.
        return [
            d for d in self.forecasts
            if (d.predicted_start_time <= self.system_time + LOOKAHEAD_WINDOW
                and d.predicted_end_time > self.system_time)
        ]

    def _overall_balance_signature(self, relevant_disruptions):
        return tuple(sorted(
            (
                d.Disruption_ID,
                float(d.predicted_start_time),
                float(d.predicted_end_time),
                int(d.predicted_center),
                float(d.predicted_radius),
            )
            for d in relevant_disruptions
        ))

    @staticmethod
    def _partition_rng(relevant_disruptions):
        """k-means RNG for the OB source partition.

        Seeded by the run seed and the ids of the relevant disruptions only,
        so the partition is a function of the visible/relevant set. It no
        longer depends on when the cache was refreshed (formerly
        SEED + refresh time, which the zone-opportunity diagnostic could
        trigger and thereby change OB's partition).
        """
        ids = sorted(int(d.Disruption_ID) for d in relevant_disruptions)
        return np.random.default_rng([int(SEED)] + ids)

    def _get_overall_balance_partition(self, relevant_disruptions=None):
        relevant = (
            self._overall_balance_relevant_disruptions()
            if relevant_disruptions is None else list(relevant_disruptions)
        )
        signature = self._overall_balance_signature(relevant)
        if signature == self.overall_balance_partition_signature:
            return (self.overall_balance_non_disruption_zones,
                    self.overall_balance_node_to_zone)

        excluded_nodes = set()
        for d in relevant:
            excluded_nodes.update(int(n) for n in d.predicted_coverage)

        rng = self._partition_rng(relevant)
        zones, node_to_zone = build_non_disruption_partitions(
            excluded_nodes, OVERALL_BALANCE_NONDISRUPTION_K, rng)

        self.overall_balance_partition_signature = signature
        self.overall_balance_non_disruption_zones = zones
        self.overall_balance_node_to_zone = node_to_zone

        if hasattr(self.statistic, 'overall_balance_partition_events'):
            self.statistic.overall_balance_partition_events.append(
                (self.system_time, len(relevant), len(excluded_nodes),
                 len(zones))
            )

        print(f"[INFO] Overall balance partition refreshed at time "
              f"{self.system_time}: relevant_disruptions={len(relevant)}, "
              f"excluded_nodes={len(excluded_nodes)}, "
              f"non_disruption_zones={len(zones)}.")

        return zones, node_to_zone

    def _get_siw_partition_without_state_change(
            self, relevant_disruptions=None):
        """Return OB-equivalent source zones without mutating DP state.

        DP needs the same partition definition for mechanism accounting, but
        refreshing the platform's OB cache would change pre-existing
        opportunity-cost diagnostics.  Reuse an already-matching cache when
        available; otherwise reproduce OB's deterministic partition locally.
        """
        relevant = (
            self._overall_balance_relevant_disruptions()
            if relevant_disruptions is None
            else list(relevant_disruptions)
        )
        signature = self._overall_balance_signature(relevant)
        if signature == self.overall_balance_partition_signature:
            return (
                self.overall_balance_non_disruption_zones,
                self.overall_balance_node_to_zone,
            )

        excluded_nodes = set()
        for disruption in relevant:
            excluded_nodes.update(
                int(node_id)
                for node_id in disruption.predicted_coverage
            )
        rng = self._partition_rng(relevant)
        return build_non_disruption_partitions(
            excluded_nodes,
            OVERALL_BALANCE_NONDISRUPTION_K,
            rng,
        )

    def disruption_rebalance(self, current_cycle_disruptions):
        _epoch_started = time.perf_counter()
        # A zone is visible iff at least one of its wave deadlines
        # T_{k,w}^{dl} = predicted_start + w·Δ falls in [t, t+W]. The ILP
        # itself iterates waves per zone and applies the per-wave filter, so
        # we just need to surface zones with any candidate wave.
        visible = []
        for d in self.forecasts:   # Forecasts only
            duration = max(0.0, d.predicted_end_time - d.predicted_start_time)
            num_waves = max(1, int(math.ceil(duration / SLICE_DURATION)))
            for w in range(num_waves):
                deadline = d.predicted_start_time + w * SLICE_DURATION
                if self.system_time <= deadline <= self.system_time + LOOKAHEAD_WINDOW:
                    visible.append(d)
                    break
        if not visible:
            return
        # Idle vehicles can depart now. When enabled, working vehicles are
        # screened inside the ILP by predicted schedule finish time and
        # terminal node.
        if ANTICIPATORY_INCLUDE_WORKING_VEHICLES:
            candidate_vehs = [
                v for v in self.vehs
                if v.status in (VehicleStatus.IDLE, VehicleStatus.WORKING, VehicleStatus.REBALANCING)
            ]
        else:
            candidate_vehs = [
                v for v in self.vehs
                # if v.status == VehicleStatus.IDLE
                if v.status in (VehicleStatus.IDLE, VehicleStatus.REBALANCING)
            ]
        if not candidate_vehs:
            return
        idle_candidates = sum(
            1 for v in candidate_vehs if v.status == VehicleStatus.IDLE)
        working_candidates = len(candidate_vehs) - idle_candidates
        _rebalancing_candidates = sum(
            1 for v in candidate_vehs if v.status == VehicleStatus.REBALANCING)

        if ANTICIPATORY_REBALANCE_METHOD == "OVERALL_BALANCE":
            # Build the source state once and pass it into OB, so the audit and
            # the optimization constraints consume the exact same values.
            partition_disruptions = (
                self._overall_balance_relevant_disruptions()
            )
            non_disruption_zones, node_to_balance_zone = (
                self._get_overall_balance_partition(partition_disruptions)
            )
            source_context = build_source_shortage_context(
                visible,
                non_disruption_zones,
                node_to_balance_zone,
                self.vehs,
                self.demand_log,
                self.system_time,
                LOOKAHEAD_WINDOW,
                surge_epsilon=self.disruption_surge_epsilon,
                partition_disruptions=partition_disruptions,
                in_flight=self.in_flight_commitments,
                kappa_non=self.kappa_non, kappa_dis=self.kappa_dis,
            )
            assignments = overall_balance_disruption_ilp(
                candidate_vehs, self.vehs, visible, self.in_flight_commitments,
                self.demand_log, self.system_time,
                LOOKAHEAD_WINDOW,
                non_disruption_zones, node_to_balance_zone,
                statistic=self.statistic,
                surge_epsilon=self.disruption_surge_epsilon,
                source_context=source_context,
                kappa_dis=self.kappa_dis, kappa_non=self.kappa_non,
            )
        elif ANTICIPATORY_REBALANCE_METHOD == "FORECAST_HEURISTIC":
            # Arm: same candidates, forecasts, rate estimate, kappa,
            # theta and benchmark crediting as DP; no optimisation.
            from src.rebalancer.forecast_heuristic import forecast_heuristic
            assignments = forecast_heuristic(
                candidate_vehs, visible, self.in_flight_commitments,
                self.demand_log, self.system_time, LOOKAHEAD_WINDOW,
                statistic=self.statistic,
                surge_epsilon=self.disruption_surge_epsilon,
                all_vehs=self.vehs,
                kappa_dis=self.kappa_dis, kappa_normal=self.kappa_non,
            )
            # Same post-solve source diagnostic as DP (SIW comparability).
            partition_disruptions = self._overall_balance_relevant_disruptions()
            non_disruption_zones, node_to_balance_zone = (
                self._get_siw_partition_without_state_change(partition_disruptions))
            source_context = build_source_shortage_context(
                visible, non_disruption_zones, node_to_balance_zone, self.vehs,
                self.demand_log, self.system_time, LOOKAHEAD_WINDOW,
                surge_epsilon=self.disruption_surge_epsilon,
                partition_disruptions=partition_disruptions,
                in_flight=self.in_flight_commitments,
                kappa_non=self.kappa_non, kappa_dis=self.kappa_dis,
            )
        elif ANTICIPATORY_REBALANCE_METHOD == "DISRUPTION_PRIORITY":
            assignments = anticipatory_disruption_ilp(
                candidate_vehs, visible, self.in_flight_commitments,
                self.demand_log, self.system_time,
                LOOKAHEAD_WINDOW,
                statistic=self.statistic,
                surge_epsilon=self.disruption_surge_epsilon,
                all_vehs=self.vehs,
                kappa_dis=self.kappa_dis, kappa_normal=self.kappa_non,
            )
            # DP does not use source shortage in its optimization.  Build the
            # diagnostic only after its solve, while vehicles and requests are
            # still unchanged, to guarantee that instrumentation cannot alter
            # DP's selected assignments or random-number sequence.
            partition_disruptions = (
                self._overall_balance_relevant_disruptions()
            )
            non_disruption_zones, node_to_balance_zone = (
                self._get_siw_partition_without_state_change(
                    partition_disruptions
                )
            )
            source_context = build_source_shortage_context(
                visible,
                non_disruption_zones,
                node_to_balance_zone,
                self.vehs,
                self.demand_log,
                self.system_time,
                LOOKAHEAD_WINDOW,
                surge_epsilon=self.disruption_surge_epsilon,
                partition_disruptions=partition_disruptions,
                in_flight=self.in_flight_commitments,
                kappa_non=self.kappa_non, kappa_dis=self.kappa_dis,
            )
        else:
            raise ValueError(
                f"Unknown ANTICIPATORY_REBALANCE_METHOD: "
                f"{ANTICIPATORY_REBALANCE_METHOD}"
            )

        # Record before mutating vehicle schedules/statuses below.  The
        # terminal cache therefore reflects the same predicted available
        # nodes used when source supply was computed.
        self.statistic.shortage_inducing_withdrawal_records.append(
            build_shortage_inducing_withdrawal_record(
                assignments,
                source_context,
                self.system_time,
                ANTICIPATORY_REBALANCE_METHOD,
                formulation=None,
            )
        )

        dispatched_idle = 0
        dispatched_working = 0
        for veh, zone, wave_idx, target_node in assignments:
            # Capture origin and source status before mutating the veh state —
            # needed by post-hoc visualisation to draw O→D arrows and
            # distinguish idle vs working dispatches.
            origin_node = veh.current_node
            source_status = veh.status.name
            if veh.status == VehicleStatus.IDLE:
                dispatched_idle += 1
            elif veh.status == VehicleStatus.WORKING:
                dispatched_working += 1

            # type=0 + 'ANTICIPATORY_REBALANCE' tag is the dispatcher's signal
            # to drop the tail when a surge req comes in (scheduling.py). The
            # tail's latest_time is the wave's arrival deadline; vehicle.py
            # parking guard releases the veh once system_time reaches it.
            wave_deadline = zone.predicted_start_time + wave_idx * SLICE_DURATION
            tail = Node(target_node, target_node, 0, 0, -1,
                        wave_deadline, 0, 0,
                        self.system_time, 0, 'ANTICIPATORY_REBALANCE')
            # Stash (zone, wave) on the tail so the prune step can reconstruct
            # in_flight_commitments without a separate vehicle-side mapping.
            tail.zone_id = zone.Disruption_ID
            tail.wave_idx = wave_idx
            if veh.status == VehicleStatus.WORKING and veh.schedule:
                new_schedule = pickle.loads(pickle.dumps(veh.schedule))
                new_schedule.append(tail)
                veh.update_schedule(new_schedule)
            else:
                veh.update_schedule([tail])
            veh.status = VehicleStatus.ANTICIPATORY_REBALANCING
            self.in_flight_commitments.setdefault(
                (zone.Disruption_ID, wave_idx), set()).add(veh.id)
            self._open_dispatch(veh)
            self.statistic.disruption_rebal_dispatches.append(
                (self.system_time, zone.Disruption_ID, wave_idx, veh.id,
                 origin_node, target_node, source_status))

        # Output-only per-epoch totals (rebalance_epoch_totals.csv.gz).
        self.statistic.rebalance_epoch_totals.append((
            self.system_time, ANTICIPATORY_REBALANCE_METHOD, len(visible),
            idle_candidates, working_candidates - _rebalancing_candidates,
            _rebalancing_candidates,
            len(assignments), time.perf_counter() - _epoch_started,
        ))
        print(f"[INFO] Disruption Rebalance at time {self.system_time}: "
              f"{len(assignments)} {ANTICIPATORY_REBALANCE_METHOD} "
              f"anticipatory dispatches across {len(visible)} visible zones "
              f"(candidates: idle={idle_candidates}, "
              f"working={working_candidates}; dispatched: "
              f"idle={dispatched_idle}, working={dispatched_working}).")

    def _reactive_trigger_epoch(self, disruption):
        if REACTIVE_LAG <= 0:
            return None

        elapsed = self.system_time - disruption.Start_time
        if elapsed < REACTIVE_LAG:
            return None

        trigger_idx = int(math.floor(elapsed / REACTIVE_LAG))
        if trigger_idx < 1:
            return None

        trigger_time = disruption.Start_time + trigger_idx * REACTIVE_LAG
        if trigger_time <= self.system_time - TIME_STEP:
            return None
        if trigger_time > disruption.End_time:
            return None
        if trigger_idx <= self.reactive_rebalance_epochs.get(
                disruption.Disruption_ID, 0):
            return None
        return trigger_idx, trigger_time

    def reactive_disruption_rebalance(self):
        active = []
        trigger_times = {}
        trigger_epochs = {}
        for d in self.disruptions:
            trigger = self._reactive_trigger_epoch(d)
            if trigger is None:
                continue
            trigger_idx, trigger_time = trigger
            active.append(d)
            trigger_times[d.Disruption_ID] = trigger_time
            trigger_epochs[d.Disruption_ID] = trigger_idx

        if not active:
            return

        for zid, trigger_idx in trigger_epochs.items():
            self.reactive_rebalance_epochs[zid] = trigger_idx

        idle_vehs = [v for v in self.vehs if v.status == VehicleStatus.IDLE]
        if not idle_vehs:
            return

        observed_demand = {}
        trigger_info = []
        for d in active:
            trigger_time = trigger_times[d.Disruption_ID]
            window_start = max(d.Start_time, trigger_time - REACTIVE_LAG)
            coverage = set(d.Coverage)
            # Half-open windows avoid double-counting requests that land exactly
            # on a reactive boundary.
            # From the observation log (passengers, like kappa), not
            # from the full request list.
            observed_demand[d.Disruption_ID] = sum(
                r.Num_people for r in self.demand_log
                if window_start <= r.Req_time < trigger_time
                and r.Ori_id in coverage
            )
            trigger_info.append(
                f"Z{d.Disruption_ID}.e{trigger_epochs[d.Disruption_ID]} "
                f"start={d.Start_time}, end={d.End_time}, "
                f"trigger={trigger_time}, window=[{window_start},{trigger_time})")

        print(f"  [ReactiveTrigger t={self.system_time}] "
              + " | ".join(trigger_info))

        assignments = reactive_disruption_ilp(
            idle_vehs, active, self.in_flight_commitments,
            observed_demand, self.demand_log,
            self.system_time,
            statistic=self.statistic,
            kappa_dis=self.kappa_dis,
            all_vehs=self.vehs,
        )

        for veh, zone, target_node in assignments:
            # Reactive idle_vehs filter guarantees source status is IDLE; still
            # capture explicitly so the dispatch record format matches the
            # anticipatory site.
            origin_node = veh.current_node
            source_status = veh.status.name
            # Reuse the target-preserving type-0 tail protocol. Unlike
            # anticipatory waves, the reactive deadline is "now"; the vehicle is
            # counted as in-flight while travelling, then released on arrival.
            tail = Node(target_node, target_node, 0, 0, -1,
                        self.system_time, 0, 0,
                        self.system_time, 0, 'ANTICIPATORY_REBALANCE')
            tail.zone_id = zone.Disruption_ID
            tail.wave_idx = REACTIVE_COMMITMENT_KEY
            veh.update_schedule([tail])
            veh.status = VehicleStatus.ANTICIPATORY_REBALANCING
            self.in_flight_commitments.setdefault(
                (zone.Disruption_ID, REACTIVE_COMMITMENT_KEY), set()).add(veh.id)
            self._open_dispatch(veh)
            self.statistic.disruption_rebal_dispatches.append(
                (self.system_time, zone.Disruption_ID, REACTIVE_COMMITMENT_KEY,
                 veh.id, origin_node, target_node, source_status))

        zone_info = ", ".join(
            f"Z{d.Disruption_ID}[start={d.Start_time}, end={d.End_time}]"
            for d in active
        )
        print(f"[INFO] Reactive Disruption Rebalance at time {self.system_time}: "
              f"{len(assignments)} dispatches across {len(active)} active zones "
              f"({zone_info}).")


    def update_final_statistic(self):
        in_vehicle_time_list = [] # list of (req_id, in_vehicle_time)
        waiting_time_list = []   # list of (req_id, waiting_time_s)
        detour_time_list = []    # list of (req_id, detour_time_s)
        total_weighted_load = 0.0    # numerator for avg_occupancy
        total_active_veh_time = 0.0  # denominator for avg_occupancy (seconds with load > 0)
        for veh in self.vehs:
            for idx, node in enumerate(veh.visited_nodes):
                # Distance of Walking
                if node.type == 1: # PU
                    self.statistic.distances_of_walking_PU.append(node.walking_distance)
                    self.statistic.selected_meeting_points_PU.append((node.req_id, node.walking_id, node.walking_distance))

                    # Waiting Time: from request emergence to actual boarding
                    waiting_time_list.append((node.req_id, node.actual_pickup_time - node.req_emerging_time))

                elif node.type == -1: # DO
                    # In Vehicle Time + Detour Time
                    for prev_node in veh.visited_nodes[:idx]:
                        if prev_node.req_id == node.req_id and prev_node.type == 1:
                            in_vehicle_time = node.actual_dropoff_time - prev_node.actual_pickup_time
                            in_vehicle_time_list.append((node.req_id, in_vehicle_time))
                            # Detour Time: in-vehicle time minus direct travel between boarding/alighting nodes
                            direct_time = get_timeCost(prev_node.get_node_id_in_use(), node.get_node_id_in_use())
                            detour_time_list.append((node.req_id, in_vehicle_time - direct_time))
                            break
                    self.statistic.distances_of_walking_DO.append(node.walking_distance)
                    self.statistic.selected_meeting_points_DO.append((node.req_id, node.walking_id, node.walking_distance))
                    
            # Time Costs of Served Requests
            for req_id, time_cost in veh.time_costs_for_served_reqs:
                self.statistic.time_costs_for_served_reqs.append((req_id, time_cost))

            # Avg Occupancy: time-weighted passengers over loaded (load > 0) intervals
            events = sorted(
                [(n.actual_pickup_time,  +n.num_people) for n in veh.visited_nodes if n.type == 1] +
                [(n.actual_dropoff_time, -n.num_people) for n in veh.visited_nodes if n.type == -1],
                key=lambda x: x[0]
            )
            load = 0
            for i, (t, dl) in enumerate(events):
                if i > 0:
                    interval = t - events[i - 1][0]
                    if load > 0:
                        total_weighted_load += load * interval
                        total_active_veh_time += interval
                load += dl

        self.statistic.in_vehicle_time_list = in_vehicle_time_list
        self.statistic.waiting_time_list = waiting_time_list
        self.statistic.detour_time_list = detour_time_list
        self.statistic.total_vkt = sum(veh.total_distance for veh in self.vehs) / 1000.0  # m → km
        self.statistic.avg_occupancy = (total_weighted_load / total_active_veh_time
                                        if total_active_veh_time > 0 else 0.0)

        # Rebuild the final system counts from request states rather than
        # incrementing counters that may already contain run-cycle updates.
        # The D/N rejection metrics below partition the complete request set,
        # so the overall rejection denominator must use that same set.
        # Legacy counts over every loaded request (kept for
        # comparison only).
        self.statistic.legacy_all_requests = len(self.reqs)
        self.statistic.legacy_all_rejected_requests = sum(
            req.Status in (OrderStatus.REJECTED, OrderStatus.REJECTED_REBALANCED)
            for req in self.reqs
        )
        # Every count below is over evaluated requests, i.e. requests
        # revealed in the main period (WARMUP_DURATION, EVAL_END]. All of
        # them have been offered to the dispatcher by EVAL_END.
        evaluated_reqs = [req for req in self.reqs if req.evaluated]
        pending = [req.Req_ID for req in evaluated_reqs
                   if req.Status == OrderStatus.PENDING]
        assert not pending, (
            f"{len(pending)} evaluated requests were never offered to the "
            f"dispatcher (first ids {pending[:5]})")
        self.statistic.evaluated_requests = len(evaluated_reqs)
        self.statistic.warmup_requests = sum(
            1 for req in self.reqs if req.Req_time <= WARMUP_DURATION)
        self.statistic.requests_dropped_after_window = (
            self.num_requests_dropped_after_window)
        final_rejected_requests = sum(
            req.Status
            in (OrderStatus.REJECTED, OrderStatus.REJECTED_REBALANCED)
            for req in evaluated_reqs
        )
        final_requests = len(evaluated_reqs)
        self.statistic.total_rejected_requests = final_rejected_requests
        self.statistic.total_assigned_requests = (
            final_requests - final_rejected_requests
        )
        self.statistic.final_rej_rate = (
            final_rejected_requests / final_requests
            if final_requests
            else float("nan")
        )

        # Disrupted-origin rejection definition:
        # requests whose Req_time is inside a true disruption interval and whose
        # origin lies in that disruption zone, including surge-injected requests.
        # Groups by realized in-zone origin (policy independent).
        disrupted_reqs = [req for req in evaluated_reqs if req.In_zone_PU_event >= 0]
        disrupted_rejected = [
            req for req in disrupted_reqs
            if req.Status in (OrderStatus.REJECTED, OrderStatus.REJECTED_REBALANCED)
        ]
        self.statistic.disrupted_origin_requests = len(disrupted_reqs)
        self.statistic.disrupted_origin_rejected_requests = len(disrupted_rejected)
        self.statistic.disrupted_origin_rejection_rate = (
            len(disrupted_rejected) / len(disrupted_reqs)
            if disrupted_reqs
            else math.nan
        )

        # Non-disruption-origin counterpart — the "sacrifice" paid by
        # non-disruption zones. Mirrors the disrupted_origin definition so
        # post-hoc analysis can compare the two directly without rerunning the
        # categorisation in process_mp_results.py.
        non_disrupted_reqs = [req for req in evaluated_reqs if req.In_zone_PU_event < 0]
        non_disrupted_rejected = [
            req for req in non_disrupted_reqs
            if req.Status in (OrderStatus.REJECTED, OrderStatus.REJECTED_REBALANCED)
        ]
        self.statistic.non_disrupted_origin_requests = len(non_disrupted_reqs)
        self.statistic.non_disrupted_origin_rejected_requests = len(non_disrupted_rejected)
        self.statistic.non_disrupted_origin_rejection_rate = (
            len(non_disrupted_rejected) / len(non_disrupted_reqs)
            if non_disrupted_reqs
            else math.nan
        )

        self.statistic.reqs = list(self.reqs)


    def _record_achieved_coverage(self):
        """Achieved coverage of every realized zone at each wave start.

        Runs for every policy (including NONE and the benchmark), after the
        vehicles were moved to system_time, for realized wave starts
        Start_time + w*SLICE_DURATION in (system_time - TIME_STEP,
        system_time]. coverage_idle: share of realized zone nodes reachable
        within MAX_PICKUP_WAIT_TIME from an idle vehicle or one parked on a
        commitment; coverage_any: the same from any vehicle with free
        capacity (at its current node).
        """
        from src.rebalancer.wave_balance import achieved_coverage, _zone_covering_set
        for d in self.disruptions:
            n_waves = max(1, int(math.ceil(
                max(0.0, d.End_time - d.Start_time) / SLICE_DURATION)))
            for w in range(n_waves):
                start = d.Start_time + w * SLICE_DURATION
                if not (self.system_time - TIME_STEP < start <= self.system_time):
                    continue
                cov = d.Coverage
                idle_nodes, any_nodes = [], []
                n_idle_in, n_comm_in = 0, 0
                for v in self.vehs:
                    parked = (v.status == VehicleStatus.ANTICIPATORY_REBALANCING
                              and len(v.route) == 0)
                    if v.status == VehicleStatus.IDLE or parked:
                        idle_nodes.append(v.current_node)
                    if v.load < v.capacity:
                        any_nodes.append(v.current_node)
                    if v.current_node in cov:
                        if v.status == VehicleStatus.IDLE:
                            n_idle_in += 1
                        elif v.status == VehicleStatus.ANTICIPATORY_REBALANCING:
                            n_comm_in += 1
                # Share of the zone's floor (greedy covering) nodes, from the
                # forecast coverage, with an idle or parked vehicle on them.
                fc = getattr(d, 'forecast', d)
                floor_nodes = (_zone_covering_set(fc, MAX_PICKUP_WAIT_TIME)
                               if fc is not None else [])
                occupied = set(idle_nodes)
                floor_share = (sum(1 for n in floor_nodes if n in occupied)
                               / len(floor_nodes)) if floor_nodes else float('nan')
                self.statistic.coverage_records.append((
                    d.Disruption_ID, w, self.system_time,
                    achieved_coverage(idle_nodes, cov, MAX_PICKUP_WAIT_TIME),
                    achieved_coverage(any_nodes, cov, MAX_PICKUP_WAIT_TIME),
                    n_idle_in, n_comm_in, floor_share,
                ))

    def _refresh_commitments(self, count_stale=False):
        """Rebuild in_flight_commitments from the vehicles' tails.

        A vehicle counts for (zone, wave) iff it is ANTICIPATORY_REBALANCING
        and its schedule still ends with that tail. Called at the end of the
        cycle and also right after the dispatcher so that a
        vehicle whose tail the dispatcher dropped in this cycle is no longer
        counted in a_kw (nor excluded from local supply) when the policy
        solves. Releases are closed here.
        """
        new_commitments = {}
        for v in self.vehs:
            if v.status != VehicleStatus.ANTICIPATORY_REBALANCING:
                continue
            if not v.schedule:
                continue
            tail = v.schedule[-1]
            if tail.type != 0 or tail.new_tag != 'ANTICIPATORY_REBALANCE':
                continue
            zid = getattr(tail, 'zone_id', None)
            wi = getattr(tail, 'wave_idx', None)
            if zid is None or wi is None:
                continue
            new_commitments.setdefault((zid, wi), set()).add(v.id)
        if count_stale:
            old = set().union(*self.in_flight_commitments.values()) if self.in_flight_commitments else set()
            new = set().union(*new_commitments.values()) if new_commitments else set()
            self.statistic.stale_commitments_dropped_before_policy += len(old - new)
        self._close_released_dispatches(new_commitments)
        self.in_flight_commitments = new_commitments

    def _open_dispatch(self, veh):
        """Start the lifetime record of a new commitment (bookkeeping).

        If the vehicle still has an open record (its tail was dropped
        by the dispatcher earlier in this cycle and it is re-dispatched
        before the end-of-cycle close step), that record is closed first,
        with the release reason the dispatcher recorded.
        """
        if veh.id in self._open_dispatches:
            idx = self._open_dispatches.pop(veh.id)
            reason = getattr(veh, 'commitment_release', None) or 'other'
            self.statistic.dispatch_outcomes[idx] = [
                getattr(veh, 'tail_arrival_time', None), self.system_time, reason]
            self.statistic.commitment_release_counts[reason] = (
                self.statistic.commitment_release_counts.get(reason, 0) + 1)
        veh.commitment_release = None
        veh.tail_arrival_time = None
        self._open_dispatches[veh.id] = len(self.statistic.disruption_rebal_dispatches)
        self.statistic.dispatch_outcomes.append([None, None, None])

    def _close_released_dispatches(self, new_commitments):
        """Record arrival time, release time and reason of ended commitments.

        A commitment counts in a_kw from assignment until the earliest of:
        the wave deadline (vehicle released to idle), the dispatcher inserting
        a disrupted-origin request (tail dropped), or an insertion after the
        tail deadline. Pure bookkeeping; no decision reads it.
        """
        still = set()
        for veh_ids in new_commitments.values():
            still.update(veh_ids)
        by_id = {v.id: v for v in self.vehs}
        for veh_id in [v for v in self._open_dispatches if v not in still]:
            idx = self._open_dispatches.pop(veh_id)
            veh = by_id[veh_id]
            reason = getattr(veh, 'commitment_release', None) or 'other'
            self.statistic.dispatch_outcomes[idx] = [
                getattr(veh, 'tail_arrival_time', None), self.system_time, reason]
            self.statistic.commitment_release_counts[reason] = (
                self.statistic.commitment_release_counts.get(reason, 0) + 1)

    def _update_demand_log(self, new_requests):
        """Append newly revealed requests; drop those older than the window.

        Runs from the first cycle (warm-up included), so a warm-up at least as
        long as the window fills it before the first decision epoch.
        """
        # get_current_cycle_request returns Req_time in [t - TIME_STEP, t],
        # closed at both ends, so a request whose Req_time is a multiple of
        # TIME_STEP is returned in two consecutive cycles. Log it once.
        self.demand_log.extend(
            r for r in new_requests if r.Req_time > self._demand_logged_until)
        self._demand_logged_until = self.system_time
        oldest = self.system_time - self.demand_log_window
        while self.demand_log and self.demand_log[0].Req_time < oldest:
            self.demand_log.popleft()

    def get_idle_veh_num(self):
        idle_veh_num = 0
        for veh in self.vehs:
            if veh.status == VehicleStatus.IDLE:
                idle_veh_num += 1
        return idle_veh_num

    def prune_requests(self):

        req_to_be_pruned = []
        rejected_reqs = []
        for req in self.accumulated_request:
            # 1. Remove the assigned requests from the accumulated requests.
            if req.Status == OrderStatus.PICKING:
                req_to_be_pruned.append(req)
            # 2. Remove the rejected requests from the accumulated requests.
            elif req.Status == OrderStatus.REJECTED or req.Status == OrderStatus.REJECTED_REBALANCED:
                req_to_be_pruned.append(req)
                rejected_reqs.append(req)

        self.accumulated_request = [req for req in self.accumulated_request if req not in req_to_be_pruned]
        return rejected_reqs
    
    
    # update vehs and reqs status to their planned positions at time self.system_time
    def update_veh_to_time(self):

        # update the vehicles' positions to the current time
        for veh in self.vehs:
            veh.move_to_time(self.system_time)
        self._accumulate_state_time()

    def _active_zone_mask(self):
        """Node mask of the union of realized coverages active now (cached)."""
        active = tuple(d.Disruption_ID for d in self.disruptions
                       if d.Start_time <= self.system_time <= d.End_time)
        if active != getattr(self, '_active_zone_key', None):
            nodes = set()
            for d in self.disruptions:
                if d.Disruption_ID in active:
                    nodes.update(int(n) for n in d.Coverage)
            self._active_zone_key = active
            self._active_zone_nodes = nodes
        return self._active_zone_nodes

    def _accumulate_state_time(self):
        """Add TIME_STEP per vehicle to its (state, in active zone) clock.

        Only after warm-up (system_time > WARMUP_DURATION); the main period
        and the cool-down are included so that evaluated requests complete.
        Pure accounting: nothing reads it during the run.
        """
        if self.system_time <= WARMUP_DURATION:
            return
        zone_nodes = self._active_zone_mask()
        phase = 'main' if self.system_time <= WARMUP_DURATION + SIMULATION_DURATION else 'cooldown'
        fleet_secs = self.statistic.seconds_by_state_phase
        fleet_pax = self.statistic.pax_seconds_phase
        for veh in self.vehs:
            key = (veh.time_state(), veh.current_node in zone_nodes)
            veh.seconds_by_state[key] = veh.seconds_by_state.get(key, 0.0) + TIME_STEP
            veh.pax_seconds[key[1]] += veh.load * TIME_STEP
            fkey = (phase,) + key
            fleet_secs[fkey] = fleet_secs.get(fkey, 0.0) + TIME_STEP
            pkey = (phase, key[1])
            fleet_pax[pkey] = fleet_pax.get(pkey, 0.0) + veh.load * TIME_STEP


    def get_current_cycle_request(self, current_time) -> list:
        last_req_ID = self.reqs[-1].Req_ID
        prev_len = len(self.reqs)
        reloaded = False
        if MAP_NAME == 'Manhattan':
            if current_time % (3600*8) == 0:
                self.full_req_loader(current_time, last_req_ID)
                reloaded = True
        elif MAP_NAME == 'Utrecht':
            if current_time % (3600*3) == 0:
                self.full_req_loader(current_time, last_req_ID)
                reloaded = True
        if reloaded and len(self.reqs) > prev_len:
            for req in self.reqs[prev_len:]:
                req.stamp_disruption(self.disruptions)
            
        current_cycle_requests = []

        gen_reqs_per_area = [0] * len(AREA_IDS)
        attraction_per_area = [0] * len(AREA_IDS)

        req_idx = 0
        
        for req in self.reqs:
            if req.Req_time > current_time:
                break


            # Then check if the request is within the current time step
            if current_time - TIME_STEP <= req.Req_time:
                current_cycle_requests.append(req)
                ori_area_id = map_node_to_area(req.Ori_id)
                dest_area_id = map_node_to_area(req.Des_id)
                gen_reqs_per_area[ori_area_id] += 1
                gen_reqs_per_area[dest_area_id] += 1
            
            req_idx += 1
        
        for area_id in AREA_IDS: #0 to 31, 32 areas
            self.num_of_generate_req_for_areas_dict_movingAvg[area_id].append(gen_reqs_per_area[area_id])
            self.num_of_attraction_for_areas_dict_movingAvg[area_id].append(attraction_per_area[area_id])

        if len(current_cycle_requests) == 0:
            self.last_req_ID = last_req_ID
        else:
            self.last_req_ID = current_cycle_requests[-1].Req_ID

        return current_cycle_requests

    
    def full_req_loader(self, current_sim_time, last_req_ID, fixed_day=None, config=None):
        if MAP_NAME == 'Manhattan':
            FOLDER_PATH = f"{ROOT_PATH}/NYC/Yellow_Taxi_Data/"
            month_list = ['2015_01', '2016_01', '2016_02', '2016_03']

            SELECTED_MONTH = config.get("TEST_MONTH")
            # random_day = TEST_DAY
            random_day = config.get("TEST_DAY")
            SELECTED_FILE = f"NYC_full_day_{random_day}.csv"
            # workday = TEST_WORKDAY
            workday = config.get("TEST_WORKDAY")
                

            with open(os.path.join(FOLDER_PATH, SELECTED_MONTH, SELECTED_FILE), 'r') as f:
                temp_req_matrix = pd.read_csv(f)
            
            # filter desired req period
            temp_req_matrix = filter_req_period(temp_req_matrix)
            
            temp_req_matrix['ReqID'] += last_req_ID
            temp_req_matrix['ReqTime'] += current_sim_time

            reqs_data = temp_req_matrix.to_numpy()
            for i in range(reqs_data.shape[0]):
                if reqs_data[i,4] > VEH_CAPACITY[0]: # exclude request with more people than vehicle capacity
                    continue
                if reqs_data[i,1] == reqs_data[i,2]: # exclude request with same origin and destination
                    continue
                self._max_loaded_req_id = max(self._max_loaded_req_id, int(reqs_data[i, 0]))
                if reqs_data[i, 3] > EVAL_END: # Never dispatched; not loaded
                    self.num_requests_dropped_after_window += 1
                    continue
                self.reqs.append(Req(int(reqs_data[i, 0]), int(reqs_data[i, 1]), int(reqs_data[i, 2]), int(reqs_data[i, 3]), int(reqs_data[i,4])))
                # add utility coefficient 
            print(f"[INFO] Loading ManhattanData: {SELECTED_MONTH} {SELECTED_FILE} {workday}")
            
            self.config.set("CURRENT_MONTH", SELECTED_MONTH)
            self.config.set("CURRENT_WORKDAY", workday)
            self.config.set("CURRENT_DAY", random_day)


        elif MAP_NAME == 'Utrecht': #only 3 hours data
            FOLDER_PATH = f"{ROOT_PATH}/Utrecht/Utrecht_Requests_distributed_bfs.csv"
            with open(FOLDER_PATH, 'r') as f:
                temp_req_matrix = pd.read_csv(f)
            
            temp_req_matrix['ReqID'] += last_req_ID
            temp_req_matrix['ReqTime'] += current_sim_time

            # The redistributed demand file places some trip ends on isolated
            # nodes (no route to or from them); such requests cannot be served
            # by any fleet and are not part of the demand set.
            with open(PATH_ISOLATED_NODES, 'rb') as f:
                isolated_nodes = set(int(n) for n in pickle.load(f))
            num_isolated_dropped = 0

            reqs_data = temp_req_matrix.to_numpy()
            for i in range(reqs_data.shape[0]):
                if reqs_data[i,4] > VEH_CAPACITY[0]: # exclude request with more people than vehicle capacity
                    continue
                if reqs_data[i,1] == reqs_data[i,2]: # exclude request with same origin and destination
                    continue
                self._max_loaded_req_id = max(self._max_loaded_req_id, int(reqs_data[i, 0]))
                if int(reqs_data[i,1]) in isolated_nodes or int(reqs_data[i,2]) in isolated_nodes:
                    num_isolated_dropped += 1
                    continue
                if reqs_data[i, 3] > EVAL_END: # Never dispatched; not loaded
                    self.num_requests_dropped_after_window += 1
                    continue
                self.reqs.append(Req(int(reqs_data[i, 0]), int(reqs_data[i, 1]), int(reqs_data[i, 2]), int(reqs_data[i, 3]), int(reqs_data[i,4])))

            print(f"[INFO] Loading Utrecht Data: {num_isolated_dropped} requests with an isolated origin or destination excluded.")
        

    def disruption_loader(self):
        disruption_path = self.config.settings.get("PATH_DISRUPTION", PATH_DISRUPTION)
        if disruption_path is None:   # scenario family without events
            print("[INFO] No disruption series (family without events).")
            return
        with open(disruption_path, 'r') as f:
            disruption_data = pd.read_csv(f) # [Start_time, End_time, Center, Radius]

        # Read column-wise so each column keeps its own dtype (generated files
        # add event_id / walk_restricted / phi columns, phi may be blank).
        starts = disruption_data['Start_time']
        ends = disruption_data['End_time']
        centers = disruption_data['Center']
        radii = disruption_data['Radius']
        walk = disruption_data['walk_restricted'] if 'walk_restricted' in disruption_data else None
        phis = disruption_data['phi'] if 'phi' in disruption_data else None
        for i in range(disruption_data.shape[0]):
            disruption_item = Disruption(i, starts.iloc[i]+WARMUP_DURATION, ends.iloc[i]+WARMUP_DURATION, centers.iloc[i], radii.iloc[i])
            if walk is not None and not pd.isna(walk.iloc[i]):
                disruption_item.walk_restricted = bool(int(walk.iloc[i]))
            if phis is not None and not pd.isna(phis.iloc[i]) and str(phis.iloc[i]).strip() != '':
                disruption_item.phi = float(phis.iloc[i])
            self.disruptions.append(disruption_item)
        print(f"[INFO] Loading Disruption Data from {disruption_path}, total disruptions: {len(self.disruptions)}")

    def _build_forecasts(self):
        """self.forecasts from the realized events and FORECAST_ERROR.

        A matched event keeps a reference to its forecast (d.forecast) and
        mirrors its predicted_* fields, for the realized-side diagnostics
        (events.csv, snapshots, opportunity-cost onset/finish, coverage floor
        share); a missed event has d.forecast = None. Policies read only
        self.forecasts.
        """
        from src.simulator.forecast import build_forecasts
        series_seed = int(self.config.settings.get("DISRUPTION_SERIES_SEED", SEED))
        fe = FORECAST_ERROR

        def fa_events(rng):
            from disruption_generation import generate_disruptions, resolve_scenario
            _, params = resolve_scenario()
            params = {**params, "POISSON_RATE_PER_HOUR": float(fe["false_alarm_rate_per_h"]),
                      "GEN_WINDOW_S": float(SIMULATION_DURATION)}
            df = generate_disruptions(params, seed=rng)
            share = float(params.get("EVENT_MIX", {}).get("walk_restricted", 1.0))
            out = []
            for i in range(len(df)):
                walk = True if share >= 1.0 else bool(rng.random() < share)
                out.append((int(df["Start_time"].iloc[i]) + WARMUP_DURATION,
                            int(df["End_time"].iloc[i]) + WARMUP_DURATION,
                            int(df["Center"].iloc[i]), int(df["Radius"].iloc[i]), walk))
            return out

        day = int(self.config.settings.get("TEST_DAY", 0) or 0)
        repeat = int(self.config.settings.get("SIMULATION_REPEAT_ID", 0) or 0)
        self.forecasts, of_event = build_forecasts(
            self.disruptions, fe, series_seed, self.disruption_surge_epsilon,
            DEMAND_FORECAST_MODE, PHI_FACTOR, PHI_PRIOR, fa_events=fa_events,
            day=day, repeat=repeat)
        self.forecast_seed_series = [series_seed, day, repeat]
        for d in self.disruptions:
            fc = of_event.get(d.Disruption_ID)
            d.forecast = fc
            if fc is not None:
                d.predicted_start_time = fc.predicted_start_time
                d.predicted_end_time = fc.predicted_end_time
                d.predicted_center = fc.predicted_center
                d.predicted_radius = fc.predicted_radius
                d.predicted_coverage = fc.predicted_coverage
        n_fa = sum(1 for f in self.forecasts if f.is_false_alarm)
        print(f"[INFO] Forecasts: {len(self.forecasts)} "
              f"({len(self.forecasts) - n_fa} of {len(self.disruptions)} events, "
              f"{n_fa} false alarms), error {fe}.")

    def stamp_req_disruption(self):
        """Stamp ground-truth Disruption_PU / Disruption_DO on every loaded request."""
        if not self.disruptions:
            return
        n_pu = 0
        n_do = 0
        for req in self.reqs:
            req.stamp_disruption(self.disruptions)
            if req.Disruption_PU:
                n_pu += 1
            if req.Disruption_DO:
                n_do += 1
        print(f"[INFO] Disruption stamping: {n_pu}/{len(self.reqs)} PU-disrupted, "
              f"{n_do}/{len(self.reqs)} DO-disrupted.")

    def get_current_cycle_disruption(self, current_time):
        return [disruption for disruption in self.disruptions if current_time <= disruption.Start_time <= current_time + FORECAST_WINDOW]

    def _maybe_record_disruption_snapshot(self):
        # Skip during warmup — fleet hasn't reached steady state yet.
        if self.system_time <= WARMUP_DURATION:
            return
        for d in self.disruptions:
            # Predicted snapshot trigger uses predicted_start_time so that with
            # forecast errors the snapshot reflects the moment the system first
            # *believes* the disruption will occur within the forecast horizon.
            if (d.Disruption_ID not in self._predicted_snapshot_taken
                    and getattr(d, 'forecast', d) is not None
                    and self.system_time + FORECAST_WINDOW >= d.predicted_start_time
                    and self.system_time < d.Start_time):
                self._record_disruption_snapshot(d, 'predicted')
                self._predicted_snapshot_taken.add(d.Disruption_ID)
            # Onset uses the ground-truth Start_time.
            if (d.Disruption_ID not in self._onset_snapshot_taken
                    and self.system_time >= d.Start_time):
                self._record_disruption_snapshot(d, 'onset')
                self._onset_snapshot_taken.add(d.Disruption_ID)

    def _maybe_record_zone_opp_cost(self):
        # Skip warmup: history-based λ estimates are not yet meaningful.
        if self.system_time <= WARMUP_DURATION:
            return
        relevant = self._overall_balance_relevant_disruptions()
        newly_predicted = [
            d for d in relevant
            if not self._zone_opp_cost_recorded(d, 'predicted')
        ]
        if newly_predicted:
            if self._record_zone_opp_cost(
                    'predicted', newly_predicted, relevant):
                self._mark_zone_opp_cost_recorded(
                    newly_predicted, 'predicted')
                self._opp_cost_disruptions_seen.update(
                    d.Disruption_ID for d in newly_predicted)

        onset = [
            d for d in self.disruptions
            if getattr(d, 'forecast', d) is not None
            and (not self._zone_opp_cost_recorded(d, 'onset')
                and self.system_time >= d.Start_time)
        ]
        if onset:
            relevant_with_onset = self._zone_opp_relevant_with_events(onset)
            if self._record_zone_opp_cost(
                    'onset', onset, relevant_with_onset):
                self._mark_zone_opp_cost_recorded(onset, 'onset')

        finish = [
            d for d in self.disruptions
            if getattr(d, 'forecast', d) is not None
            and (not self._zone_opp_cost_recorded(d, 'finish')
                and self.system_time >= d.End_time)
        ]
        if finish:
            relevant_with_finish = self._zone_opp_relevant_with_events(finish)
            if self._record_zone_opp_cost(
                    'finish', finish, relevant_with_finish):
                self._mark_zone_opp_cost_recorded(finish, 'finish')

    def _zone_opp_cost_key(self, disruption, zone_opp_time):
        return (int(disruption.Disruption_ID), str(zone_opp_time))

    def _zone_opp_cost_recorded(self, disruption, zone_opp_time):
        return (
            self._zone_opp_cost_key(disruption, zone_opp_time)
            in self._zone_opp_cost_recorded_keys
        )

    def _mark_zone_opp_cost_recorded(self, disruptions, zone_opp_time):
        for disruption in disruptions:
            self._zone_opp_cost_recorded_keys.add(
                self._zone_opp_cost_key(disruption, zone_opp_time)
            )

    def _zone_opp_event_time(self, disruption, zone_opp_time):
        if zone_opp_time == 'onset':
            return float(disruption.Start_time)
        if zone_opp_time == 'finish':
            return float(disruption.End_time)
        return float(self.system_time)

    def _zone_opp_relevant_with_events(self, event_disruptions):
        by_id = {}
        for disruption in self._overall_balance_relevant_disruptions():
            by_id[int(disruption.Disruption_ID)] = disruption
        for disruption in event_disruptions:
            by_id[int(disruption.Disruption_ID)] = disruption
        return list(by_id.values())

    def _record_zone_opp_cost(self, zone_opp_time, trigger_disruptions,
                              relevant_disruptions):
        relevant_by_id = {}
        for disruption in relevant_disruptions:
            relevant_by_id[int(disruption.Disruption_ID)] = disruption
        for disruption in trigger_disruptions:
            relevant_by_id[int(disruption.Disruption_ID)] = disruption
        relevant = list(relevant_by_id.values())
        if not relevant:
            return False
        trigger_ids = [int(d.Disruption_ID) for d in trigger_disruptions]

        # Reuse the overall-balance partition + opp-cost helpers regardless of
        # the active rebalance method, so the metric is comparable across runs.
        non_disruption_zones, node_to_balance_zone = (
            self._get_overall_balance_partition(relevant)
        )
        if not non_disruption_zones:
            return False

        from src.rebalancer.overall_balance_disruption_ilp import (
            _build_augmented_balance_zones, _source_balance_info,
            _target_surge_pressure, _zone_floor,
        )
        kappa_dis = max(1e-9, float(self.kappa_dis))
        kappa_non = max(1e-9, float(self.kappa_non))

        target_pressure, _, _ = _target_surge_pressure(
            relevant, self.demand_log, self.system_time, kappa_dis,
            surge_epsilon=self.disruption_surge_epsilon,
        )
        balance_zones, source_node_to_zone, source_zone_meta = (
            _build_augmented_balance_zones(
                non_disruption_zones, node_to_balance_zone, relevant)
        )
        zone_floor = {
            d.Disruption_ID: _zone_floor(d, MAX_PICKUP_WAIT_TIME)
            for d in relevant
        }
        disruption_by_id = {d.Disruption_ID: d for d in relevant}

        def _is_active_disruption(disruption):
            return (
                disruption.predicted_start_time <= self.system_time
                < disruption.predicted_end_time
            )

        record_source_zone_meta = []
        for meta in source_zone_meta:
            record_meta = dict(meta)
            # Source-side surplus is a local supply-demand balance. It should
            # use the same demand model as ordinary non-disruption zones; the
            # disruption surge coefficient is recorded separately through
            # target_pressure and should not inflate source surplus.
            if record_meta.get('disruption_id') is not None:
                record_meta['kind'] = 'non_disruption'
            record_source_zone_meta.append(record_meta)

        source_info_by_target, source_system_info, _ = _source_balance_info(
            relevant, balance_zones, source_node_to_zone,
            self.vehs, self.demand_log, self.system_time, kappa_non,
            lookahead_window=LOOKAHEAD_WINDOW,
            zone_meta=record_source_zone_meta,
            kappa_dis=kappa_dis, zone_floor=zone_floor,
            surge_epsilon=self.disruption_surge_epsilon,
        )

        def source_balance_record(info):
            return {
                'D_exp': float(info['D_exp']),
                'opp_cost': int(info['opp_base']),
                'S_exp': int(info['S_exp']),
                'S_idle': int(info['S_idle']),
                'B_j': int(info['B_j']),
                'B_idle': int(info['B_idle']),
                'marginal_opp': float(info['marginal_opp']),
                'marginal_idle_opp': float(info['marginal_idle_opp']),
            }

        disruption_source_zone_idx = {
            int(meta['disruption_id']): k
            for k, meta in enumerate(source_zone_meta)
            if meta.get('disruption_id') is not None
        }

        disruption_zones_record = []
        for d in relevant:
            zid = d.Disruption_ID
            source_zone_idx = disruption_source_zone_idx.get(int(zid))
            source_balance = None
            source_per_disruption = {}
            if source_zone_idx is not None:
                source_balance = {
                    **source_balance_record(
                        source_system_info[source_zone_idx]),
                    'horizon': float(
                        source_system_info[source_zone_idx]['horizon']),
                }
                source_per_disruption = {
                    target.Disruption_ID: source_balance_record(
                        source_info_by_target[
                            target.Disruption_ID][source_zone_idx])
                    for target in relevant
                }
            disruption_zones_record.append({
                'disruption_id': zid,
                'predicted_coverage': [int(n) for n in d.predicted_coverage],
                'predicted_start_time': float(d.predicted_start_time),
                'predicted_end_time': float(d.predicted_end_time),
                'is_active_disruption': bool(_is_active_disruption(d)),
                'D_surge': float(target_pressure[zid]['D_surge']),
                'opp_cost': int(target_pressure[zid]['opp_surge']),
                'source_zone_idx': source_zone_idx,
                'source_balance': source_balance,
                'source_per_disruption': source_per_disruption,
            })

        non_disruption_zones_record = []
        for k, nodes in enumerate(non_disruption_zones):
            non_disruption_zones_record.append({
                'zone_idx': k,
                'nodes': [int(n) for n in nodes],
                'system': {
                    **source_balance_record(source_system_info[k]),
                    'horizon': float(source_system_info[k]['horizon']),
                },
                # opp_base depends on each disruption's duration, so record
                # one entry per currently-relevant disruption.
                'per_disruption': {
                    d.Disruption_ID: source_balance_record(
                        source_info_by_target[d.Disruption_ID][k])
                    for d in relevant
                },
            })

        source_zones_record = []
        for k, nodes in enumerate(balance_zones):
            meta = source_zone_meta[k]
            disruption_id = meta.get('disruption_id')
            source_type = meta.get('kind', 'non_disruption')
            source_is_active_disruption = False
            predicted_start_time = None
            predicted_end_time = None
            if disruption_id is not None:
                disruption_id = int(disruption_id)
                source_disruption = disruption_by_id.get(disruption_id)
                if source_disruption is not None:
                    predicted_start_time = float(
                        source_disruption.predicted_start_time)
                    predicted_end_time = float(
                        source_disruption.predicted_end_time)
                    source_is_active_disruption = bool(
                        _is_active_disruption(source_disruption))
            source_zones_record.append({
                'zone_idx': k,
                'source_type': source_type,
                'disruption_id': disruption_id,
                'is_active_disruption': bool(source_is_active_disruption),
                'predicted_start_time': predicted_start_time,
                'predicted_end_time': predicted_end_time,
                'nodes': [int(n) for n in nodes],
                'system': {
                    **source_balance_record(source_system_info[k]),
                    'horizon': float(source_system_info[k]['horizon']),
                },
                'per_disruption': {
                    d.Disruption_ID: source_balance_record(
                        source_info_by_target[d.Disruption_ID][k])
                    for d in relevant
                },
            })

        self.statistic.zone_opp_cost_records.append({
            'system_time': float(self.system_time),
            'zone_opp_time': str(zone_opp_time),
            'trigger_disruption_ids': trigger_ids,
            'trigger_event_times': {
                int(d.Disruption_ID): self._zone_opp_event_time(
                    d, zone_opp_time)
                for d in trigger_disruptions
            },
            'newly_predicted_ids': (
                trigger_ids if zone_opp_time == 'predicted' else []
            ),
            'kappa_dis': kappa_dis,
            'kappa_non': kappa_non,
            'history_window': float(DISRUPTION_HISTORY_WINDOW),
            'disruption_zones': disruption_zones_record,
            'non_disruption_zones': non_disruption_zones_record,
            'source_zones': source_zones_record,
        })
        return True

    def _record_disruption_snapshot(self, d, snapshot_type):
        veh_states = []
        for v in self.vehs:
            tail_node = None
            tail_zone_id = None
            tail_wave_idx = None
            if v.schedule:
                tail = v.schedule[-1]
                tail_node = getattr(tail, 'original_id', None)
                tail_zone_id = getattr(tail, 'zone_id', None)
                tail_wave_idx = getattr(tail, 'wave_idx', None)
            veh_states.append({
                'veh_id': v.id,
                'current_node': int(v.current_node) if v.current_node is not None else None,
                'status': v.status.name,
                'load': v.load,
                'tail_node': int(tail_node) if tail_node is not None else None,
                'tail_zone_id': tail_zone_id,
                'tail_wave_idx': tail_wave_idx,
            })
        self.statistic.disruption_position_snapshots.append({
            'disruption_id': d.Disruption_ID,
            'snapshot_type': snapshot_type,
            'system_time': float(self.system_time),
            'true_start_time': float(d.Start_time),
            'true_end_time': float(d.End_time),
            'true_center': int(d.Center),
            'true_radius': float(d.Radius),
            'true_coverage': [int(n) for n in d.Coverage],
            'predicted_start_time': float(d.predicted_start_time),
            'predicted_end_time': float(d.predicted_end_time),
            'predicted_center': int(d.predicted_center),
            'predicted_radius': float(d.predicted_radius),
            'predicted_coverage': [int(n) for n in d.predicted_coverage],
            'veh_states': veh_states,
        })

    def get_rej_rate(self, current_reqs):
        total_rejected_requests = 0
        total_picked_requests = 0
        total_pending_requests = 0
        # To handle the case where no requests are picked up
        for req in current_reqs:
            if req.Status == OrderStatus.REJECTED or req.Status == OrderStatus.REJECTED_REBALANCED:
                total_rejected_requests += 1
            elif req.Status == OrderStatus.PICKING:
                total_picked_requests += 1
            elif req.Status == OrderStatus.PENDING:
                total_pending_requests += 1

        assert(total_pending_requests == 0)        
        if total_picked_requests + total_rejected_requests == 0:
            current_cycle_rejection_rate = 0
        else:
            current_cycle_rejection_rate = total_rejected_requests/(total_picked_requests+total_rejected_requests)
        return current_cycle_rejection_rate
