from src.simulator.Simulator_platform import *
from src.rebalancer.rebalancer_ilp_assignment import *
import random

# rebalance vehicles to area of nearst rejected orders
def rebalancer_njo(reqs: List[Req], vehs: List[Veh], system_time: float) -> int:
    """Benchmark rebalancer; returns the number of vehicles relocated.

    Only IDLE and REBALANCING vehicles are drawn, so vehicles en route to or
    parked at an anticipatory target (ANTICIPATORY_REBALANCING) are untouched.
    """
    
    # get idle and rebalancing vehicles
    avaliable_vehs = [veh for veh in vehs if veh.status == VehicleStatus.IDLE or veh.status == VehicleStatus.REBALANCING]
    
    # get rejected requests from last 1 hour
    rejected_reqs = [req for req in reqs if req.Status == OrderStatus.REJECTED and req.Req_time > system_time - MAX_REBALANCE_CONSIDER]
    if len(rejected_reqs) == 0: #no rejected requests
        return 0
    if len(rejected_reqs) > 2*len(avaliable_vehs):
        # random select 2*len(avaciable_vehs) reqs
        rejected_reqs = sorted(rejected_reqs, key=lambda x: x.Req_ID)
        rejected_reqs = rejected_reqs[:2*len(avaliable_vehs)]

    # 1. Compute all possible veh-req pairs, each indicating that the request can be served by the vehicle.
    candidate_veh_req_pairs, considered_vehs = compute_candidate_veh_req_pairs(rejected_reqs, avaliable_vehs, system_time)
    # 1.1 Remove identical vehs in considered_vehs
    considered_vehs = list(set(considered_vehs))

    # Sort to make sure the order is consistent
    candidate_veh_req_pairs.sort(key=lambda x: x[3])
    rejected_reqs.sort(key=lambda x: x.Req_ID)
    considered_vehs.sort(key=lambda x: x.id)

    # 2. Compute the assignment policy, indicating which vehicle to pick which request.
    selected_veh_req_pair_indices = rebalancer_ilp_assignment(candidate_veh_req_pairs, rejected_reqs, considered_vehs)
    # print("considered_vehs: ", len(considered_vehs), "considered reqs: ", len(rejected_reqs), 
    #           "candidate_veh_req_pairs: ", len(candidate_veh_req_pairs), "selected_veh_req_pair_indices: ", len(selected_veh_req_pair_indices))
    # 3. Update the assigned vehicles' schedules and the assigned requests' statuses.
    upd_schedule_for_vehicles_in_selected_vt_pairs(candidate_veh_req_pairs, selected_veh_req_pair_indices)
    for idx in selected_veh_req_pair_indices:      # bookkeeping only
        veh, req = candidate_veh_req_pairs[idx][0], candidate_veh_req_pairs[idx][1]
        veh.benchmark_assigned_at = system_time
        veh.benchmark_destination = int(req.Ori_id)
    return len(selected_veh_req_pair_indices)


def compute_candidate_veh_req_pairs(reqs: List[Req], vehs:List[Veh], system_time: float) \
        -> List[Tuple[Veh, List[Req], List[Tuple[int, int, int, float]], float, float]]:    
    # Each veh_req_pair = [veh, trip, sche, cost, score]
    candidate_veh_req_pairs = []
    considered_vehs = []
    # 1. Compute all veh-req pairs for new received requests.
    for req in reqs:
        available_veh = []
        for veh in vehs: 
            # Check if the vehicle can reach the origin node before the MAX_DELAY_REBALANCE
            time_to_origin = get_timeCost(veh.current_node, req.Ori_id)
            if time_to_origin > MAX_DELAY_REBALANCE:
                continue
            if time_to_origin == np.inf or time_to_origin == -1: # bad connection
                continue
            available_veh.append([veh, time_to_origin])

        if len(available_veh) == 0: #no vehicle can reach the origin node before the MAX_DELAY_REBALANCE
            continue

        if len(available_veh) > REBALANCE_MAX_NUM_VEHICLES_TO_CONSIDER:
            available_veh.sort(key = lambda x: x[1])
            available_veh = available_veh[:REBALANCE_MAX_NUM_VEHICLES_TO_CONSIDER]

        # Delete time to origin and add vehicle to considered_vehs
        available_veh = [available_veh[0] for available_veh in available_veh]
        considered_vehs.extend(available_veh)    
    
        # All other vehicles are able to serve current request, find best schedule for each vehicle.
        for veh in available_veh:
            best_sche, cost = compute_schedule(veh, req)
            candidate_veh_req_pairs.append([veh, req, best_sche, cost, 0.0]) #vt_pair = [veh, trip, sche, cost, score]
            
    return candidate_veh_req_pairs, considered_vehs

def compute_schedule(veh: Veh, req: Req):


    current_schedule = [Node(req.Ori_id, req.Ori_id, 0, req.Num_people, req.Req_ID, req.Latest_PU_Time, 0, 0, req.Req_time, req.Shortest_TT, 'REBALANCE')]
    time_cost = get_timeCost(veh.current_node, req.Ori_id)

    return current_schedule, time_cost


def upd_schedule_for_vehicles_in_selected_vt_pairs(candidate_veh_trip_pairs: list,
                                                   selected_veh_trip_pair_indices: List[int]):
    for idx in selected_veh_trip_pair_indices:
        #For Simonetto's Method, there is only one req for each trip.
        [veh, req, sche, cost, score] = candidate_veh_trip_pairs[idx]
        veh.update_schedule(sche)
        veh.status = VehicleStatus.REBALANCING
        req.Status = OrderStatus.REJECTED_REBALANCED
        