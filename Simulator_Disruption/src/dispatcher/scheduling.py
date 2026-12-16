import copy

from src.simulator.request import Req
from src.simulator.vehicle import Veh
from src.simulator.node import Node
from src.simulator.route_functions import *
from src.utility.utility_functions import *
from src.simulator.config import *
from typing import List, Tuple, Union

from collections import defaultdict

from src.dispatcher.paper_cost import paper_insertion_cost

def compute_schedule(veh: Veh, req: Req, num_of_rejected_req_for_areas_dict_movingAvg, reward_theta, config):
    if veh.status == VehicleStatus.REBALANCING: #temp clear rebalancing schedule, if not assigned, schedule will not be changed
        current_schedule = []
    elif veh.status == VehicleStatus.ANTICIPATORY_REBALANCING:
        # Target-preserving by default: keep the trailing type-0 ANTICIPATORY_REBALANCE
        # node so the dispatcher inserts en-route PU/DO BEFORE it, with the deadline
        # (latest_time = predicted_start_time) enforced by test_constraints. EXCEPT
        # in two cases the tail is dropped before insertion:
        #   (a) the request originates in a realized disruption zone (the
        #       policy-independent label In_zone_PU_event >= 0; before round 5
        #       this keyed on the walking flag Disruption_PU, identical when
        #       the walking restriction is on) — the new req is itself a surge req,
        #       which is exactly the demand the anticipatory dispatch was meant to
        #       enable. Serving it supersedes the candidate-waiting commitment.
        #   (b) tail.latest_time <= veh.veh_time — the predicted onset has already
        #       passed (e.g. cross-disruption assignment, or 1-cycle dispatch lag at
        #       the moment of onset). The tail is no longer a valid commitment.
        # In both cases the resulting WORKING/IDLE veh is auto-pruned from
        # in_flight_commitments by Simulator_platform's status check (next cycle),
        # so the ILP can dispatch a fresh veh to replace it.
        current_schedule = pickle.loads(pickle.dumps(veh.schedule))
        if (current_schedule
                and current_schedule[-1].type == 0
                and current_schedule[-1].new_tag == 'ANTICIPATORY_REBALANCE'
                and (getattr(req, 'In_zone_PU_event', -1) >= 0
                     or current_schedule[-1].latest_time <= veh.veh_time)):
            current_schedule = current_schedule[:-1]
    else:
        current_schedule = pickle.loads(pickle.dumps(veh.schedule))

    if current_schedule == []: #if the vehicle has no schedule
        # For new req, one extra elements at last. Use in anticipatory ILP
        current_schedule.append(Node(req.Ori_id, req.Ori_id, 1, req.Num_people, req.Req_ID, req.Latest_PU_Time, 0, 0, req.Req_time, req.Shortest_TT, 'NEW_PU')) 
        current_schedule.append(Node(req.Des_id, req.Des_id, -1, req.Num_people, req.Req_ID, req.Latest_DO_Time, 0, 0, req.Req_time, req.Shortest_TT, 'NEW_DO'))
        current_schedule[-1].last_node_flag = True # set the last node flag to True

        constrain_flag, time_cost = test_constraints(current_schedule, veh) #this time_cost includes time for veh travelling from current node to first node in new_schedule
        if constrain_flag:
            walking_schedule = update_schedule_with_walking_option(req, veh, current_schedule, config)
            constrain_flag, walking_time_cost = test_constraints(walking_schedule, veh)
            if not constrain_flag:
                print("Error: Simple walking schedule is not feasible, use original schedule")
            else:
                current_schedule = walking_schedule
                time_cost = walking_time_cost
            return [(current_schedule, time_cost)]
        
    current_schedule, time_cost = compute_schedule_normal(veh, req, current_schedule)
    if current_schedule is None:
        return [(None, None)]
        
    walking_schedule = update_schedule_with_walking_option(req, veh, current_schedule, config)
    constrain_flag, walking_time_cost = test_constraints(walking_schedule, veh)
    if not constrain_flag:
        print("Error: Simple walking schedule is not feasible, use original schedule")
    else:
        current_schedule = walking_schedule
        time_cost = walking_time_cost

    # calculate the delay arrival time

    return [(current_schedule, time_cost)]


def update_schedule_with_walking_option(req, veh, current_schedule, config):
    schedule = copy.deepcopy(current_schedule)


    target_PU_node = target_DO_node = None
    PU_node_idx = DO_node_idx = None
    for idx, node in enumerate(schedule):
        if node.original_id == req.Ori_id and node.req_id == req.Req_ID:
            target_PU_node = node
            PU_node_idx = idx
        elif node.original_id == req.Des_id and node.req_id == req.Req_ID:
            target_DO_node = node
            DO_node_idx = idx
    if target_PU_node is None or target_DO_node is None:
        raise ValueError(f"[FATAL] veh {veh.id}, req {req.Req_ID}, schedule {schedule}, target_PU_node or target_DO_node not found")

    # Disrupted PU: force d2d, skip walking search (node already defaults to walking_id == original_id).
    if not req.Disruption_PU:
        best_walking_node_PU, walking_distance = search_best_walking_node_bfs_diff_arrival_time(target_PU_node, veh, schedule, test_constraints = test_constraints)
        if best_walking_node_PU != req.Ori_id and best_walking_node_PU != schedule[PU_node_idx].get_node_id_in_use():
            if walking_distance <= 0:
                pass
            else:
                schedule[PU_node_idx].walking_id = best_walking_node_PU
                schedule[PU_node_idx].walking_distance = walking_distance

    # 再搜索DO
    if not req.Disruption_DO:
        best_walking_node_DO, walking_distance = search_best_walking_node_bfs_diff_arrival_time(target_DO_node, veh, schedule, test_constraints = test_constraints)
        if best_walking_node_DO != req.Des_id and best_walking_node_DO != schedule[DO_node_idx].get_node_id_in_use():
            if walking_distance <= 0:
                pass
            else:
                schedule[DO_node_idx].walking_id = best_walking_node_DO
                schedule[DO_node_idx].walking_distance = walking_distance
    

    return schedule


def compute_schedule_normal(veh: Veh, req: Req, current_schedule: list):
    best_schedule = None
    min_time_cost = np.inf   # completion time of the schedule chosen
    best_cost = np.inf       # C_u + C_o of the insertion (paper_cost.py), the criterion of the choice

    # For an ANTICIPATORY_REBALANCING vehicle the trailing type-0 node is the
    # commitment to the predicted disrupted zone — PU/DO must be inserted strictly
    # before it. Cap insertion positions so the type-0 tail stays last.
    if (veh.status == VehicleStatus.ANTICIPATORY_REBALANCING
            and current_schedule and current_schedule[-1].type == 0):
        pu_upper = len(current_schedule)        # exclusive: 0..L-1
        do_upper = len(current_schedule) + 1    # exclusive: PU+1..L
    else:
        pu_upper = len(current_schedule) + 1
        do_upper = len(current_schedule) + 2

    for PU_node_position in range(pu_upper):
        for DO_node_position in range(PU_node_position + 1, do_upper):
            new_schedule = insert_request_into_schedule(current_schedule, req, PU_node_position, DO_node_position)
            if DO_node_position > len(current_schedule): # if the DO node is the last node
                new_schedule[-1].last_node_flag = True # set the last node flag to True
            constrain_flag, time_cost = test_constraints(new_schedule, veh) #this time_cost includes time for veh travelling from current node to first node in new_schedule
            if constrain_flag: #check if the new schedule satisfies all constraints
                operator_cost, user_cost = paper_insertion_cost(new_schedule, veh, req)
                cost = operator_cost + user_cost
                if cost < best_cost: #update the best schedule
                    best_schedule = new_schedule #try shallow copy first. If it doesn't work, use deep copy
                    min_time_cost = time_cost
                    best_cost = cost

    return best_schedule, min_time_cost


def test_constraints(schedule: list, veh: Veh): 
    if veh.target_node == None: #if the vehicle has no target node
        start_node = veh.current_node
        start_time = veh.veh_time
    else:
        start_node = veh.target_node
        start_time = veh.veh_time + veh.time_to_complete_current_arc 

    accumulated_time = start_time #initial accumulated time
    current_node = start_node

    current_load = pickle.loads(pickle.dumps(veh.load)) #initial load
    max_capacity = pickle.loads(pickle.dumps(veh.capacity)) #initial capacity

    for next_node in schedule:
        if type(current_node) == int:
            time_to_next_node = get_timeCost(current_node, next_node.get_node_id_in_use())
        else:
            time_to_next_node = get_timeCost(current_node.get_node_id_in_use(), next_node.get_node_id_in_use())
        
        # 非有限意味着不可达/非法，直接判不可行
        if (not np.isfinite(time_to_next_node)) or (time_to_next_node < 0):
            return False, None
        
        accumulated_time += time_to_next_node

        if next_node.type == 1: #PU
            # Wait for walking passenger
            req_walking_arrive_time = next_node.req_emerging_time + next_node.walking_distance/WALKING_SPEED
            accumulated_time = max(accumulated_time, req_walking_arrive_time) + SERVICE_TIME

            # 1. Capacity
            current_load += next_node.num_people
            if current_load > max_capacity: #if the current load exceeds the vehicle's capacity
                return False, None
            
            # 2. Max Waiting for Pickup
            if accumulated_time > next_node.latest_time:
                return False, None
            
        else: #DO
            # 1. Capacity
            current_load -= next_node.num_people
            if current_load < 0: #if the load is negative
                assert "Error: Negative load"
                return False, None

            # 2. Max Waiting for Dropoff
            # Add walking time to consider the actual arrive time
            actual_arrive_time = accumulated_time + next_node.walking_distance/WALKING_SPEED + SERVICE_TIME
            if actual_arrive_time > next_node.latest_time:
                return False, None
            
            accumulated_time += SERVICE_TIME
        current_node = next_node

    return True, accumulated_time - start_time

    for idx in range(len(schedule)-1):
        node = schedule[idx]
        time_to_next_node = get_timeCost(schedule[idx][0], schedule[idx+1][0])
        accumulated_time += time_to_next_node #time to travel to node + current time

        if node[1] == 1: #PU [req.Ori_id, 1, req.Num_people, req.Latest_PU_Time, req.Shortest_TT, req.Req_ID, 'NEW_PU']
            #1. Capacity
            current_load += node[2] #add the number of people to the current load
            if current_load > max_capacity: #if the current load exceeds the vehicle's capacity
                return False, None
            
            #2.1 Max Waiting for Pickup
            if accumulated_time > node[3]:
                return False, None

        else: #DO [req.Des_id, -1, req.Num_people, req.Latest_DO_Time, req.Shortest_TT, req.Req_ID, 'NEW_DO']
            #1. Capacity
            current_load -= node[2] #subtract the number of people from the capacity
            if current_load < 0: #if the load is negative
                assert "Error: Negative load"
                return False, None

            #2.2 Max Waiting for Dropoff 
            if accumulated_time > node[3]:
                return False, None
            current_node = node[0] #update current node

    schedule_time = accumulated_time - start_time
    return True, schedule_time


def insert_request_into_schedule(schedule: list, request: Req, PU_node_position: int, DO_node_position: int):

        PU_node = Node(request.Ori_id, request.Ori_id, 1, request.Num_people, request.Req_ID, request.Latest_PU_Time, 0, 0, request.Req_time, request.Shortest_TT, 'NEW_PU')
        DO_node = Node(request.Des_id, request.Des_id, -1, request.Num_people, request.Req_ID, request.Latest_DO_Time, 0, 0, request.Req_time, request.Shortest_TT, 'NEW_DO')
        
        # use extend/append instead of insert, much faster when shcedule is long
        new_schedule = pickle.loads(pickle.dumps(schedule))
        new_schedule_part1 = new_schedule[:PU_node_position]
        new_schedule_part2 = new_schedule[PU_node_position:]
        new_schedule_part1.append(PU_node)
        new_schedule_part1.extend(new_schedule_part2)

        new_schedule_part3 = new_schedule_part1[:DO_node_position]
        new_schedule_part4 = new_schedule_part1[DO_node_position:]
        new_schedule_part3.append(DO_node)
        new_schedule_part3.extend(new_schedule_part4)

        return new_schedule_part3
    
def upd_schedule_for_vehicles_in_selected_vt_pairs(candidate_veh_trip_pairs: list,
                                                   selected_veh_trip_pair_indices: List[int]):
    assigned_reqs = []
    updated_veh_ids = []

    for idx in selected_veh_trip_pair_indices:
        #For Simonetto's Method, there is only one req for each trip.
        [veh, req, sche, cost, score] = candidate_veh_trip_pairs[idx]
        assert sche != []

        req.Status = OrderStatus.PICKING
        # Status transition rules:
        #   * ANTICIPATORY_REBALANCING with new sche STILL ending in the type-0
        #     ANTICIPATORY tail → keep status (commitment intact, en-route
        #     insertion preserved the tail).
        #   * ANTICIPATORY_REBALANCING with new sche NOT ending in tail →
        #     compute_schedule dropped it (surge req or expired deadline);
        #     commitment is fulfilled/superseded, flip to WORKING so the prune
        #     in Simulator_platform releases this veh from in_flight_commitments.
        #   * Anything else → WORKING.
        new_has_anti_tail = (sche and sche[-1].type == 0
                             and sche[-1].new_tag == 'ANTICIPATORY_REBALANCE')
        if veh.status == VehicleStatus.ANTICIPATORY_REBALANCING and new_has_anti_tail:
            pass  # preserve status
        else:
            if veh.status == VehicleStatus.ANTICIPATORY_REBALANCING:
                # Commitment released by this insertion (bookkeeping only):
                # compute_schedule dropped the tail because the request is a
                # walking-restricted (disrupted-origin) request or the tail
                # deadline had passed.
                veh.commitment_release = (
                    'disrupted_request' if getattr(req, 'In_zone_PU_event', -1) >= 0
                    else 'tail_expired')
            veh.status = VehicleStatus.WORKING
        veh.update_schedule(sche)
        assigned_reqs.append(req)
        veh.assigned_reqs.append(req.Req_ID)
        updated_veh_ids.append(veh.id)


    return assigned_reqs, updated_veh_ids
        