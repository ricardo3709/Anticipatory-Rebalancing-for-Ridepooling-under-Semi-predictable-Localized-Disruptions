"""
compute an assignment plan from all possible matches
"""

from src.dispatcher.scheduling import *
from src.dispatcher.paper_cost import paper_insertion_cost, OBJECTIVE_SCALE
import gurobipy as gp
from gurobipy import GRB
from typing import List, Tuple

def ilp_assignment(veh_trip_pairs: List[Tuple[Veh, List[Req], List[Tuple[int, int, int, float]], float, float]], #list[[Veh, list[Req], list[(int, int, int, float)], float, float]]
                #    considered_rids: List[int],
                   reqs: List[Req],
                   vehs: List[Veh],
                   num_of_rejected_req_for_areas_dict_movingAvg,
                   num_of_generate_req_for_areas_dict_movingAvg,
                   config: ConfigManager, reward_theta) -> List[int]:
    PENALTY = config.get("PENALTY")
    # Create a new model
    gp.setParam('LogToConsole', 0)
    gp.setParam('OutputFlag', 0)
    model = gp.Model("ilp")
    model.setParam("LogToConsole", 0) #0: no log output, 1: log output
    model.setParam(GRB.Param.PoolGap, 0)

    # 强制寻找最优解的参数设置
    model.setParam("MIPGap", 0)  # 相对间隙设为0，确保找到最优解
    model.setParam("TimeLimit", 60)  # 可以设置更长的时间限制，如60秒
    model.setParam("MIPFocus", 2)  # 专注于找到最优解
    model.setParam("IntFeasTol", 1e-6)  # 更小的整数可行性容差
    model.setParam("LogToConsole", 0)
    model.setParam(GRB.Param.PoolGap, 0)

    vehicle_check = [] #check if vehicle is assigned, 1 for assigned, 0 for not assigned
    request_check = [] #check if request is assigned, 1 for assigned, 0 for not assigned
    veh_trip_pairs_check = [] #check if vehicle-trip pair is assigned, 1 for assigned, 0 for not assigned
    selected_veh_trip_pair_indices = []

    # for statistics
    users_cost_series = []

    # Declare Model Variables
    for i in range(len(vehs)):
        vehicle_check.append(0)
    for i in range(len(reqs)):
        request_check.append(0)
    for i in range(len(veh_trip_pairs)):
        veh_trip_pairs_check.append(model.addVar(vtype=GRB.BINARY))
    
    # Constrain 1: each vehicle can only be assigned at most one veh_trip_pair(request).
    for i in range(len(vehs)): #iterates over vehicles
        for j in range(len(veh_trip_pairs)): #iterates over vehicle-trip pairs
            if vehs[i] == veh_trip_pairs[j][0]: #veh_trip_pairs contain current vehicle
                vehicle_check[i] += veh_trip_pairs_check[j] 
        model.addConstr(vehicle_check[i] <= 1) #Number of constrain equal to number of vehicles
    
    # Constrain 2: each request can only be assigned to at most one veh_trip_pair(vehicle).
    for i in range(len(reqs)): #iterates over requests
        for j in range(len(veh_trip_pairs)): #iterates over vehicle-trip pairs
            if reqs[i] == veh_trip_pairs[j][1]: #veh_trip_pairs contain current request
                request_check[i] += veh_trip_pairs_check[j]
        model.addConstr(request_check[i] <= 1) #Number of constrain equal to number of requests
    
    # Objective: minimize the sum of anticipatory cost
    object_score = 0.0

    # for RL: return sum of cost
    anticipatory_cost_sum = 0.0
    user_cost_sum = 0.0
    operator_cost_sum = 0.0
    user_costs = []
    operator_costs = []
    costs = []

    for i in range(len(veh_trip_pairs)):
        tiny_weight = 1e-6 * (i + 1)


        # C_o and C_u in USD (paper_cost.py); the objective coefficient is that
        # cost in hourly rates x seconds.
        operator_cost, user_cost = paper_insertion_cost(
            veh_trip_pairs[i][2], veh_trip_pairs[i][0], veh_trip_pairs[i][1])
        total_cost = OBJECTIVE_SCALE * (operator_cost + user_cost)

        object_score += veh_trip_pairs_check[i] * (total_cost + tiny_weight)
        operator_costs.append(operator_cost)
        user_costs.append(user_cost)
        
    for req_check in request_check:
        object_score += (1 - req_check) * PENALTY 

    model.setObjective(object_score, GRB.MINIMIZE) #set the objective function to be minimized
    
    # Optimize model.
    model.optimize()
    
    for i, var in enumerate(veh_trip_pairs_check):
        x = var.X                # 解值
        operator_cost_sum += x * operator_costs[i]
        user_cost_sum     += x * user_costs[i]
        # users_cost_series.append(x*user_costs[i]) if x == 1 else users_cost_series.append(None) # all user costs, including those are rejected
        if x == 1:
            selected_veh_trip_pair_indices.append(i)


    return selected_veh_trip_pair_indices, operator_cost_sum, user_cost_sum, users_cost_series #index of selected vehicle-trip pairs, optimized by ILP

