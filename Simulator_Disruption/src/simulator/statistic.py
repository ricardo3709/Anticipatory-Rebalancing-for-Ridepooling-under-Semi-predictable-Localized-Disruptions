class Statistic(object):
    def __init__(self):
        self.total_delay = 0.0
        self.total_detour = 0.0
        self.total_rejected_requests = 0
        self.total_user_cost = 0.0
        self.rejection_rate_series = []
        self.total_assigned_requests = 0
        self.walking_distance_series = []
        self.users_cost_series = []

        # Dictionary to store requests with walking distances
        # Key: request ID, Value: (PU walking distance, DO walking distance)
        self.req_with_walking = {}

        self.total_requests = 0
        self.num_of_walking_PU = 0
        self.num_of_walking_DO = 0
        self.num_of_walking_DO_last_node = 0
        self.num_of_walking_DO_mid_node = 0
        self.distances_of_walking_PU = []
        self.distances_of_walking_DO = []
        self.distances_of_walking_DO_last_node = []
        self.distances_of_walking_DO_mid_node = []
        self.total_assigned_requests = 0
        self.total_rejected_requests = 0
        self.final_rej_rate = 0.0
        self.disrupted_origin_requests = 0
        self.disrupted_origin_rejected_requests = 0
        self.disrupted_origin_rejection_rate = float("nan")
        # Non-disruption-zone counterparts. The rejected count tracks the
        # "sacrifice" paid by non-disruption zones — requests rejected outside
        # any disruption coverage, including those displaced by anticipatory
        # rebalance dispatches.
        self.non_disrupted_origin_requests = 0
        self.non_disrupted_origin_rejected_requests = 0
        self.non_disrupted_origin_rejection_rate = float("nan")
        self.reqs = []  # final Req objects, including surge-injected requests
        # Evaluation window: counts over evaluated requests are the
        # fields above; these keep the request categories.
        self.evaluated_requests = 0
        self.warmup_requests = 0
        self.requests_dropped_after_window = 0
        self.legacy_all_requests = 0
        self.legacy_all_rejected_requests = 0
        self.surge_generation_log = []  # one dict per disruption

        
        self.time_costs_for_served_reqs = [] # list of (req_id, time_cost), time costs of served requests

        self.current_day = None
        self.current_workday = None

        self.veh_schedule_snapshots = [] # list of (veh_id, schedule)

        # --- Meeting Points ---
        self.selected_meeting_points_PU = [] # list of (req_id, meeting_point_id, walking_distance)
        self.selected_meeting_points_DO = [] # list of (req_id, meeting_point_id, walking_distance)
        self.in_vehicle_time_list = [] # list of (req_id, in_vehicle_time)


        # --- Additional Performance Metrics ---
        self.total_vkt = 0.0            # total fleet vehicle kilometres travelled (km)
        self.waiting_time_list = []     # list of (req_id, waiting_time_s): actual PU time minus request emergence time
        self.detour_time_list = []      # list of (req_id, detour_time_s): in-vehicle time minus direct travel time
                                        #   between boarding and alighting nodes (excludes walking to/from MP)
        self.avg_occupancy = 0.0        # time-weighted avg passengers per active vehicle (load > 0 intervals only)

        # --- Disruption Rebalancing (anticipatory/reactive) ---
        self.disruption_rebal_dispatches = []     # list of (system_time, disruption_id, wave_idx_or_key, veh_id, origin_node, target_node, source_status)
        self.disruption_rebal_skipped_zones = []  # list of (system_time, disruption_id, reason)
        self.overall_balance_partition_events = []  # list of (system_time, relevant_disruptions, excluded_nodes, zones)
        # One record per anticipatory epoch that reaches source selection.
        # Stores the exact pre-withdrawal source supply/requirement state and
        # new outbound assignments used to compute the SIW share. Epochs with
        # no visible disruption or no candidate vehicle contribute zero and
        # are omitted.
        self.shortage_inducing_withdrawal_records = []
        # Compact-output diagnostics. One tuple per (anticipatory epoch,
        # zone, visible wave): (t, policy, event_id, wave, deadline, slice_len,
        # D_exp, n_exp, n_floor, n_req, local_supply_used, committed,
        # n_residual). One tuple per anticipatory epoch: (t, policy,
        # visible_zones, candidates_idle, candidates_working,
        # candidates_rebalancing, assignments, wall_s).
        self.rebalance_wave_records = []
        self.rebalance_epoch_totals = []
        # One tuple per (anticipatory epoch, candidate vehicle): (t,
        # policy, veh_id, available_time, available_node, local_pax,
        # local_vehicles, opp_local_pressure, opp_capped).
        self.opportunity_cost_records = []
        # One tuple per anticipatory epoch with a model: (t, policy,
        # waves, sum_n_req, sum_local_supply, sum_residual, candidates,
        # feasible_vehicles, residual_exceeds_feasible, slots, feasible_pairs,
        # vars, constrs, build_s, solve_s, tiebreak_limit_hits,
        # tiebreak_limit_detail, integer_resolves).
        self.rebalance_epoch_solves = []
        # Per dispatch record (same index as disruption_rebal_dispatches):
        # [tail_arrival_time, release_time, release_reason]; counts by reason.
        self.dispatch_outcomes = []
        # Achieved coverage at each realized wave start: (event_id, wave,
        # t, coverage_idle, coverage_any, n_idle_in_zone, n_committed_in_zone,
        # floor_nodes_occupied).
        self.coverage_records = []
        # Fleet totals by phase ('main' / 'cooldown'): seconds keyed
        # (phase, state, in_zone) and passenger-seconds keyed (phase, in_zone).
        self.seconds_by_state_phase = {}
        # Benchmark vehicles credited to a zone, (t, policy, veh_id,
        # event_id, wave); re-targets of credited vehicles by the benchmark,
        # (t, veh_id, old destination, new destination).
        self.benchmark_credit_log = []
        self.benchmark_retargets = []
        self.benchmark_credits_same_cycle = 0
        # Committed vehicles found released by the dispatcher in the
        # same cycle, i.e. dropped from in_flight before the policy solved.
        self.stale_commitments_dropped_before_policy = 0
        self.pax_seconds_phase = {}
        self.commitment_release_counts = {}
        # Benchmark (NJO) base rebalancer: (system_time, relocations).
        self.base_rebalance_relocations = []

        # --- Demand surge generator (proposal §2) ---
        self.surge_requests_injected = []         # list of (req_id, req_time, ori, des)
        self.demand_surge_seed = None

        # --- Per-zone opportunity cost (opp cost) records ---
        # One entry per disruption timing trigger: 'predicted' when a
        # disruption first enters the predicted relevant set, 'onset' when the
        # true disruption starts, and 'finish' when the true disruption ends.
        # Each entry holds the system_time, the currently visible disruption
        # zones (with predicted_coverage and opp_surge), and the k-means
        # non-disruption zones (with per-visible-disruption opp_base values).
        # Reuses the overall-balance ILP's opp-cost computation.
        self.zone_opp_cost_records = []

        # --- Disruption position snapshots ---
        # Per-disruption pair of fleet-state snapshots: one when the system
        # first becomes aware of the disruption (predicted_start_time enters
        # the forecast horizon) and one at the true Start_time. Used by a
        # standalone plotting script to visualise fleet redistribution induced
        # by anticipatory/reactive policies.
        self.disruption_position_snapshots = []
