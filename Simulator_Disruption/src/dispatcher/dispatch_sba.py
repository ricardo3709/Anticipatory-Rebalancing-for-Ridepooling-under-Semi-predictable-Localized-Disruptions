"""
single request batch assignment, where requests cannot be combined in the same interval
"""

from src.dispatcher.ilp_assign import *
from src.utility.utility_functions import *
from src.simulator.Simulator_platform import *
from src.simulator.config import ConfigManager

def assign_orders_through_sba(current_cycle_requests: List[Req], vehs: List[Veh], system_time: float, num_of_rejected_req_for_areas_dict_movingAvg: dict,
                               num_of_generate_req_for_nodes_dict_movingAvg: dict, config: ConfigManager, reward_theta: float, all_reqs):

    candidate_veh_req_pairs, considered_vehs = compute_candidate_veh_req_pairs(current_cycle_requests, vehs, system_time, 
                                                                               num_of_rejected_req_for_areas_dict_movingAvg, reward_theta, config)
    # 1.1 Remove identical vehs in considered_vehs
    considered_vehs = list(set(considered_vehs))

    candidate_veh_req_pairs.sort(key=lambda x: x[3])
    current_cycle_requests.sort(key=lambda x: x.Req_ID)
    considered_vehs.sort(key=lambda x: x.id)
    
    selected_veh_req_pair_indices, operators_cost_sum, users_cost_sum, users_cost_series = ilp_assignment(candidate_veh_req_pairs, current_cycle_requests, considered_vehs, 
                                                   num_of_rejected_req_for_areas_dict_movingAvg, 
                                                   num_of_generate_req_for_nodes_dict_movingAvg, config, reward_theta)

    # 4. Update the assigned vehicles' schedules and the assigned requests' statuses.
    assigned_reqs, updated_veh_ids = upd_schedule_for_vehicles_in_selected_vt_pairs(candidate_veh_req_pairs, selected_veh_req_pair_indices)

    # 5. Immediate reject all request that are not assigned.
    num_of_rejected_req_for_areas_dict_movingAvg = immediate_reject_unassigned_requests(current_cycle_requests, assigned_reqs, num_of_rejected_req_for_areas_dict_movingAvg, config)

    return operators_cost_sum, users_cost_sum, users_cost_series, num_of_rejected_req_for_areas_dict_movingAvg

                
def compute_candidate_veh_req_pairs(current_cycle_requests, vehs, system_time, num_of_rejected_req_for_areas_dict_movingAvg, reward_theta, config):    

    # Lists to store results
    # Each veh_req_pair = [veh, trip, sche, cost, score]
    candidate_veh_req_pairs = []
    considered_vehs = []
    MAX_NUM_VEHICLES_TO_CONSIDER = config.get('MAX_NUM_VEHICLES_TO_CONSIDER')

    # Precompute vehicle current nodes and loads to avoid repeated attribute access
    veh_info = [(veh, veh.current_node, veh.capacity - veh.load) for veh in vehs]

    # Process each request in the current cycle
    for req in current_cycle_requests:
        # Filter vehicles that meet basic requirements (time and capacity constraints)
        available_veh = []
        latest_pickup = req.Latest_PU_Time
        req_people = req.Num_people
        req_ori = req.Ori_id

        for veh, current_node, available_capacity in veh_info:
            # Skip vehicles that can't meet time or capacity constraints
            if available_capacity < req_people:
                continue
                
            time_to_origin = get_timeCost(current_node, req_ori)
            if time_to_origin + system_time > latest_pickup:
                continue
                
            available_veh.append([veh, time_to_origin])

        # No feasible vehicles found for this request
        if not available_veh:
            continue
        
        # Sort available vehicles by travel time
        available_veh.sort(key=lambda x: x[1])
        if len(available_veh) > MAX_NUM_VEHICLES_TO_CONSIDER:
            available_veh = available_veh[:MAX_NUM_VEHICLES_TO_CONSIDER]
        
        vehicles_only = [pair[0] for pair in available_veh]
        considered_vehs.extend(vehicles_only)

        # Compute best schedule for each feasible vehicle
        for veh in vehicles_only:
            detached_schedules = compute_schedule(veh, req, num_of_rejected_req_for_areas_dict_movingAvg, reward_theta, config)
            for best_sche, cost in detached_schedules:
                if best_sche:  # Only add if feasible schedule exists
                    candidate_veh_req_pairs.append([veh, req, best_sche, cost, 0.0])

    
    # Remove duplicates from considered vehicles while maintaining order
    if considered_vehs:
        considered_vehs = list(dict.fromkeys(considered_vehs))
        
    return candidate_veh_req_pairs, considered_vehs


def immediate_reject_unassigned_requests(current_cycle_requests: List[Req], assigned_reqs: List[Req], num_of_rejected_req_for_areas_dict_movingAvg,config: ConfigManager):
    rej_req_per_area = [0] * len(AREA_IDS)
    
    for req in current_cycle_requests:
        if req not in assigned_reqs:
            req.Status = OrderStatus.REJECTED
            rej_node_id = req.Ori_id
            area_id = map_node_to_area(rej_node_id)
            rej_req_per_area[area_id] += 1

    for area_id in AREA_IDS:
        num_of_rejected_req_for_areas_dict_movingAvg[area_id].append(rej_req_per_area[area_id])

    return num_of_rejected_req_for_areas_dict_movingAvg