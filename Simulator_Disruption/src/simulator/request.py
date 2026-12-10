from src.simulator.config import (
    MAX_DETOUR_TIME, MAX_PICKUP_WAIT_TIME, SIMULATION_DURATION, WARMUP_DURATION,
    WALK_RESTRICTION,
    WALK_RESTRICTION_CITYWIDE,
)

# Evaluation window: the main period (WARMUP_DURATION, EVAL_END].
# Warm-up requests are simulated but not evaluated; baseline requests after
# EVAL_END are not loaded, and no surge request is generated after it.
EVAL_END = WARMUP_DURATION + SIMULATION_DURATION


def in_evaluation_window(req_time) -> bool:
    return WARMUP_DURATION < req_time <= EVAL_END
from src.simulator.types import OrderStatus

class Req(object):
    """
    Req is a class for requests
    Attributes:
    
        Ori_id: id of Origin node
        Des_id: id of Destination node
        Req_time: request time
        Num_people: number of people in the request
        Max_wait: max waiting time of this request
        Req_ID: ID of the request
        Latest_PU_Time: latest pickup time
        Latest_DO_Time: latest dropoff time
        Shortest_TT: shortest travel time
        # Shortest_TD: shortest travel distance
        Actual_PU_Time: actual pickup time
        Actual_DO_Time: actual dropoff time

        Status: Pending/Onboard/Complete

        ---Not in Use---
        D: detour factor
        
    """

    # Manhattan Data
    def __init__(self, Req_ID: int, Ori_id: int, Des_id: int, Req_time: int, Num_people: int):
        from src.simulator.route_functions import get_timeCost

        self.Ori_id = Ori_id
        self.Des_id = Des_id
        self.Req_time = Req_time
        self.Num_people = Num_people
        self.Req_ID = Req_ID
        self.Shortest_TT = get_timeCost(self.Ori_id, self.Des_id)
        self.Latest_PU_Time = self.Req_time + MAX_PICKUP_WAIT_TIME
        self.Latest_DO_Time = self.Req_time + MAX_PICKUP_WAIT_TIME + self.Shortest_TT + MAX_DETOUR_TIME 
        self.Status = OrderStatus.PENDING
        # True iff the request is revealed in the evaluation window;
        # every reported rate is computed over evaluated requests only.
        self.evaluated = in_evaluation_window(self.Req_time)

        # Walking option
        self.Walking_Ori_id = None
        self.Walking_Des_id = None
        self.Walking_Time_PU = 0
        self.Walking_Time_DO = 0

        # Disruption status (ground truth). Set by stamp_disruption() after the
        # Simulator has loaded the disruption list.
        # NOTE: Disruption_DO is evaluated at Req_time against the ground-truth
        # [Start_time, End_time] window, even though in reality a passenger
        # cannot foresee whether the disruption will still be active when they
        # are dropped off. Treat this as a modelling approximation; a future
        # extension could re-evaluate Disruption_DO at the actual drop-off time.
        self.Disruption_PU = WALK_RESTRICTION_CITYWIDE
        self.Disruption_DO = WALK_RESTRICTION_CITYWIDE
        # Policy-independent group labels. Id of the first realized
        # event (by Disruption_ID) whose coverage contains the origin /
        # destination and whose [Start_time, End_time] contains Req_time;
        # -1 if none. Disruption_PU/DO above are the walking-restriction
        # flags; they equal (In_zone_*_event >= 0) only
        # when the event restricts walking.
        self.In_zone_PU_event = -1
        self.In_zone_DO_event = -1
        # Synthetic surge request and the event it was generated for.
        self.is_surge = False
        self.surge_event_id = -1


        self.Actual_PU_Time = None
        self.Actual_DO_Time = None

        # Feasibility diagnostic for rejected disrupted-origin reqs: 'feasible'
        # if at dispatch time any veh's current_node could have reached Ori by
        # Latest_PU_Time (ignoring capacity/schedule), else 'impossible'. None
        # means not evaluated. Stamped in Simulator_platform.run_cycle.
        self.Feasibility_Flag = None
        # Tighter variant: only counts IDLE vehs. Distinguishes "no idle veh
        # to serve" (anticipation opportunity) from "nearby veh busy with
        # other reqs" (dispatcher / schedule-insertion constraint).
        self.Idle_Feasibility_Flag = None
        # Counts ANTICIPATORY_REBALANCING vehs (en-route to candidate OR parked
        # at candidate waiting for onset). These are anticipation's direct
        # product — they exist near the zone only because the anticipatory ILP
        # put them there. If present but the req still rejected, the dispatcher
        # couldn't insert the req into the anticipatory schedule (deadline /
        # capacity conflict with the type-0 tail).
        self.Anticipatory_Feasibility_Flag = None


    def stamp_disruption(self, disruptions):
        """
        Stamp ground-truth disruption status onto this request.
        In_zone_PU_event is the id of the first event (by Disruption_ID) whose
        Coverage contains Ori_id and whose ground-truth active window contains
        Req_time, else -1; In_zone_DO_event analogous with Des_id.
        Disruption_PU/DO (walking restriction) follow from them.
        Idempotent — repeated calls reset and recompute.
        """
        self.Disruption_PU = WALK_RESTRICTION_CITYWIDE
        self.Disruption_DO = WALK_RESTRICTION_CITYWIDE
        self.In_zone_PU_event = -1
        self.In_zone_DO_event = -1
        for d in sorted(disruptions, key=lambda e: e.Disruption_ID):
            if d.Start_time <= self.Req_time <= d.End_time:
                restricted = WALK_RESTRICTION and getattr(d, 'walk_restricted', True)
                if self.Ori_id in d.Coverage:
                    if self.In_zone_PU_event < 0:
                        self.In_zone_PU_event = int(d.Disruption_ID)
                    self.Disruption_PU = self.Disruption_PU or restricted
                if self.Des_id in d.Coverage:
                    if self.In_zone_DO_event < 0:
                        self.In_zone_DO_event = int(d.Disruption_ID)
                    self.Disruption_DO = self.Disruption_DO or restricted
        # Disruption_PU/DO (walking restriction) = WALK_RESTRICTION and
        # some matching event restricts walking; in-zone labels regardless.

    @property
    def zone_label(self) -> str:
        """Four-way group label: origin, destination_only, both, none."""
        pu = self.In_zone_PU_event >= 0
        do = self.In_zone_DO_event >= 0
        if pu and do:
            return "both"
        if pu:
            return "origin"
        if do:
            return "destination_only"
        return "none"


    