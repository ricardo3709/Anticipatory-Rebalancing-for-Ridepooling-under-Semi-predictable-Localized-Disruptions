"""
route planning functions
"""
from collections import defaultdict
import copy
import pickle
import os
import os.path as osp
import pandas as pd
from src.simulator.config import *
import numpy as np
from collections import deque
from datetime import datetime
from functools import lru_cache

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Any

ALL_PATH_MATRIX         = np.load(PATH_ALL_PATH_MATRIX_MEMMAP,         mmap_mode='r')  # int32
ALL_PATH_TIME_MATRIX    = np.load(PATH_ALL_PATH_TIME_MATRIX_MEMMAP,    mmap_mode='r')  # float64
ALL_PATH_DISTANCE_MATRIX= np.load(PATH_ALL_PATH_DISTANCE_MATRIX_MEMMAP,mmap_mode='r')  # float64
NODE_ADJ_MATRIX         = np.load(PATH_NODE_ADJ_MATRIX_MEMMAP,         mmap_mode='r')  # int32
print(f"[INFO] Memmap matrices loaded: shape {ALL_PATH_MATRIX.shape}, {ALL_PATH_TIME_MATRIX.shape}, {ALL_PATH_DISTANCE_MATRIX.shape}, {NODE_ADJ_MATRIX.shape}")

with open(PATH_NODES, 'rb') as n:
    NODES = pickle.load(n)

with open(PATH_NODE_HIERARCHY, 'rb') as node_hierarchy:
    NODE_HIERARCHY = pd.read_csv(node_hierarchy)

with open(PATH_MEETING_POINTS, 'r') as mp:
    MEETING_POINTS = pd.read_csv(PATH_MEETING_POINTS).iloc[:, 0].tolist()
    print(f"[INFO] Loaded {len(MEETING_POINTS)} meeting points from {PATH_MEETING_POINTS}")


# Convert matrices to numpy arrays for faster access using efficient method
print("[INFO] Converting matrices to numpy arrays for optimization...")

# —— 约定：所有矩阵统一按 [origin, destination] 访问 —— #
# —— 约定：所有矩阵统一按 [origin, destination] 访问 —— #
# —— 约定：所有矩阵统一按 [origin, destination] 访问 —— #

# 启用numpy优化，通过在函数内部交换参数来解决访问约定问题
ENABLE_NUMPY_OPTIMIZATION = True

if ENABLE_NUMPY_OPTIMIZATION:
    # ——— 1. 跳点矩阵 ALL_PATH_MATRIX: 已经包含哑节点 0，直接转换
    if not isinstance(ALL_PATH_MATRIX, np.ndarray):
        ALL_PATH_MATRIX = np.array(ALL_PATH_MATRIX, dtype=np.int32)
        print(f"[INFO] Path matrix converted to numpy: shape {ALL_PATH_MATRIX.shape}")
    else:
        print(f"[INFO] Path matrix already converted to numpy: shape {ALL_PATH_MATRIX.shape}")

    # ——— 2. 时间矩阵
    if not isinstance(ALL_PATH_TIME_MATRIX, np.ndarray):

        raw_time = ALL_PATH_TIME_MATRIX.T # transpose: Df to ndarray
    
        # Padding with 0
        T = np.zeros((NUM_NODES + 1, NUM_NODES + 1), dtype=np.float64)
        # 标准转换：DataFrame.values 直接复制到 numpy 数组
        T[1:, 1:] = raw_time.values.astype(np.float64)

        ALL_PATH_TIME_MATRIX = T
        print(f"[INFO] Time matrix converted to numpy: shape {ALL_PATH_TIME_MATRIX.shape}")
    else:
        print(f"[INFO] Time matrix already converted to numpy: shape {ALL_PATH_TIME_MATRIX.shape}")

    # ——— 3. 距离矩阵
    if not isinstance(ALL_PATH_DISTANCE_MATRIX, np.ndarray):

        raw_dist = ALL_PATH_DISTANCE_MATRIX.T # transpose: Df to ndarray
        # Padding with 0
        D = np.zeros((NUM_NODES + 1, NUM_NODES + 1), dtype=np.float64)
        # 标准转换：DataFrame.values 直接复制到 numpy 数组
        D[1:, 1:] = raw_dist.values.astype(np.float64)
        
        ALL_PATH_DISTANCE_MATRIX = D
        print(f"[INFO] Distance matrix converted to numpy: shape {ALL_PATH_DISTANCE_MATRIX.shape}")
    else:
        print(f"[INFO] Distance matrix already converted to numpy: shape {ALL_PATH_DISTANCE_MATRIX.shape}")
    
    # ——— 4. Node adjacency matrix
    if not isinstance(NODE_ADJ_MATRIX, np.ndarray):
        raw_adj = NODE_ADJ_MATRIX.T
        # Padding with 0
        A = np.zeros((NUM_NODES + 1, NUM_NODES + 1), dtype=np.int32)
        # 标准转换：DataFrame.values 直接复制到 numpy 数组
        A[1:, 1:] = raw_adj.values.astype(np.int32)
        NODE_ADJ_MATRIX = A
        print(f"[INFO] Node adjacency matrix converted to numpy: shape {NODE_ADJ_MATRIX.shape}")
    else:
        print(f"[INFO] Node adjacency matrix already converted to numpy: shape {NODE_ADJ_MATRIX.shape}")

else:
    print("[INFO] NumPy optimization disabled - using original matrix formats")

print(f"[INFO] Route functions are ready. Matrix optimization completed.")

# Global cache for all historical requests (preloaded)
_GLOBAL_HISTORY_REQUESTS = []  # Single list sorted by Req_Time
_CACHE_LOADED = False
_OPTIMAL_WALKING_NODE_CACHE = []

#=====Important: Make NODE_ADJ_MATRIX undirected=====#
# Keep adjacency compact. The source matrix is binary, and using Python ``int``
# here materializes an int64 copy in every worker process.
NODE_ADJ_MATRIX = np.maximum(NODE_ADJ_MATRIX, NODE_ADJ_MATRIX.T).astype(
    np.uint8,
    copy=False,
)

print(type(ALL_PATH_TIME_MATRIX), ALL_PATH_TIME_MATRIX.flags['OWNDATA'])
print(type(ALL_PATH_DISTANCE_MATRIX), ALL_PATH_DISTANCE_MATRIX.flags['OWNDATA'])
print(type(ALL_PATH_MATRIX), ALL_PATH_MATRIX.flags['OWNDATA'])
print(type(NODE_ADJ_MATRIX), NODE_ADJ_MATRIX.flags['OWNDATA'])


def clear_history_cache():
    """
    Clear the global history cache to free memory.
    """
    global _GLOBAL_HISTORY_REQUESTS, _CACHE_LOADED
    _GLOBAL_HISTORY_REQUESTS.clear()
    _CACHE_LOADED = False
    print("[INFO] History cache cleared.")

def clear_route_caches():
    """
    Clear all LRU caches for route functions to free memory.
    Call this when memory usage becomes too high.
    """
    get_distance.cache_clear()
    get_timeCost.cache_clear()
    get_walking_time.cache_clear()
    _get_route_cached.cache_clear()
    get_surrounding_nodes.cache_clear()
    print("[INFO] All route function caches cleared.")


def get_route(origin: int, destination: int):
    route_tuple = _get_route_cached(origin, destination) #Use cached version
    return list(route_tuple)  # Convert back to list for compatibility

def retrive_distance(origin: int, destination: int):

    distance_fwd = ALL_PATH_DISTANCE_MATRIX[origin, destination]
    distance_bwd = ALL_PATH_DISTANCE_MATRIX[destination, origin]


    distance = min(distance_fwd, distance_bwd)
    return distance

@lru_cache(maxsize=NUM_NODES*NUM_NODES)
def get_distance(origin: int, destination: int):
    return retrive_distance(origin, destination)

@lru_cache(maxsize=NUM_NODES*NUM_NODES)
def get_timeCost(origin: int, destination: int):
    time = ALL_PATH_TIME_MATRIX[origin, destination]
    return time

@lru_cache(maxsize=NUM_NODES*NUM_NODES)
def get_walking_time(origin: int, destination: int):
    distance = get_distance(origin, destination)
    time = distance / WALKING_SPEED
    return time

def get_route_by_matrix(Oid: int, Did: int, all_path_matrix):
    current_node = Oid
    route = [Oid]
    while current_node != Did:
        next_node = int(all_path_matrix[current_node, Did])
        route.append(next_node)         
        current_node = next_node

    return tuple(route)  # Return tuple for hashability with lru_cache

# Cached wrapper function
@lru_cache(maxsize=NUM_NODES)
def _get_route_cached(Oid: int, Did: int):
    """Cached version of route calculation using global ALL_PATH_MATRIX"""
    return get_route_by_matrix(Oid, Did, ALL_PATH_MATRIX)

@lru_cache(maxsize=NUM_NODES)
def get_surrounding_nodes(target_node_id, num_layers):
    connected_nodes = set()
    connected_nodes.add(target_node_id)
    
    for layer in range(1, num_layers+1):
        new_nodes = set()
        for node in connected_nodes:
            
            row = NODE_ADJ_MATRIX[node]
            
            neighbors = np.where(row == 1)[0]

            new_nodes.update(neighbors.tolist())
        connected_nodes.update(new_nodes)
        
    connected_nodes.remove(target_node_id)
    return connected_nodes

def map_node_to_area(node_id):
    zone_id = NODES[NODES['node_id'] == node_id]['zone_id'].values[0]
    return zone_id

def filter_req_period(temp_req_matrix, history_flag = False):
        if not history_flag: # normal loading
            # filter desired req period
            temp_req_matrix = temp_req_matrix[(temp_req_matrix['ReqTime'] >= 3600*10) & (temp_req_matrix['ReqTime'] < 3600*13)].copy() # 10am to 1pm
            # subtract the req_time to make the req_time start from 0
            temp_req_matrix['ReqTime'] -= 3600*10
            
        else: # history loading, add 1 hour buffer to beginning and end of the period
            # filter desired req period
            temp_req_matrix = temp_req_matrix[(temp_req_matrix['ReqTime'] >= 3600*9) & (temp_req_matrix['ReqTime'] < 3600*14)].copy() # 10am to 1pm
            # subtract the req_time to make the req_time start from 0
            temp_req_matrix['ReqTime'] -= 3600*9
            
        return temp_req_matrix


#     """
#     Get the walking node in the route.
#     route: from the second last node to the picked center node
#     """
#     # for idx, node in enumerate(route):
#     #     temp_schedule = copy.deepcopy(veh.schedule)
#     #     temp_schedule[-1].walking_id = node
#     #     temp_schedule[-1].walking_distance = get_distance(temp_schedule[-1].original_id, node)
#     #     constraint_flag, _ = test_constraints(temp_schedule, veh)
#     #     if not constraint_flag:
#     #         return node
#     # return None
        
def get_nodes_within_distance(central_node_id, max_distance):
    """
    Get all nodes within a certain time from the central node.
    
    Args:
        central_node_id: The central node ID
        max_distance: Maximum distance in meters
        
    Returns:
        Set of node IDs within the time
    """
    nodes_in_range = set()
    
    # Use BFS to explore nodes layer by layer
    queue = deque([central_node_id])
    visited = set([central_node_id])
    nodes_in_range.add(central_node_id)
    
    while queue:
        current_node = queue.popleft()
        
        # Get surrounding nodes (1 layer at a time)
        surrounding_nodes = get_surrounding_nodes(current_node, 1)
        
        for neighbor in surrounding_nodes:
            if neighbor in visited:
                continue
                
            # Check if within distance
            distance = get_distance(central_node_id, neighbor)
            if distance <= max_distance:
                nodes_in_range.add(neighbor)
                visited.add(neighbor)
                queue.append(neighbor)
    
    return nodes_in_range


def search_best_walking_node_bfs_diff_arrival_time(target_node, veh, current_schedule, test_constraints): # Used in Static Walking and Dynamic Walking 
    original = target_node.original_id
    original_schedule = copy.deepcopy(current_schedule)
    # locate the target node in the schedule, change back to no wakling
    for node in original_schedule:
        if node.original_id == target_node.original_id and node.type == target_node.type and node.req_id == target_node.req_id:
            node.walking_id = node.original_id
            node.walking_distance = 0
            break
    
    # 原始成本只算一次
    base_cost = get_schedule_delay_cost(original_schedule, veh) # note: if schedule contain walking (dynamic), the cost here is the cost with walking (consider change this cost to schedule without walking)

    best = (original, 0, base_cost)  # (node, distance, cost)
    
    visited = {original}
    queue = deque([original])
    
    while queue:
        node = queue.popleft()
        
        # 测试从 original 到 node 的步行代价
        walk_t = get_walking_time(original, node)
        if (not np.isfinite(walk_t)) or (walk_t < 0) or (walk_t > MAX_WALKING_TIME):
            continue

        # 仅在潜在有更优时才拷贝调度并计算
        temp_sched = copy.deepcopy(original_schedule)
        for n in temp_sched:
            if (n.original_id == target_node.original_id and
                n.type == target_node.type and
                n.req_id == target_node.req_id):
                dist = get_distance(original, node)
                if not np.isfinite(dist) or dist < 0:
                    temp_sched = None
                    raise ValueError(f"[FATAL] Skipped walking, distance: {dist}")
                    break
                n.walking_id = node
                n.walking_distance = dist
                break
        if temp_sched is None:
            continue
        
        ok, _ = test_constraints(temp_sched, veh)
        if ok:
            cost = get_schedule_delay_cost(temp_sched, veh)
            if cost < best[2]:
                best = (node, dist, cost)

        # 扩展邻居
        for nbr in get_surrounding_nodes(node, 1):
            if nbr not in visited:
                visited.add(nbr)
                queue.append(nbr)

    # 返回最优解（若仍是原地，则 distance=0）
    best_node, best_dist, _ = best
    return best_node, best_dist


def get_schedule_delay_cost(schedule, veh):
    # 1. update time until start of schedule
    accumulated_time = veh.veh_time
    if veh.target_node:
        veh_to_schedule_start_time = (1-veh.arc_completion_percentage)*get_timeCost(veh.current_node, veh.target_node) + get_timeCost(veh.target_node, schedule[0].get_node_id_in_use())
    else:
        veh_to_schedule_start_time = get_timeCost(veh.current_node, schedule[0].get_node_id_in_use())
    
    accumulated_time += veh_to_schedule_start_time
    
    # 2. iterate through schedule, calculate the difference in arrival time for each req
    accumulated_diff_arrival_time = 0
    current_node = schedule[0].get_node_id_in_use() # start from the first node in the schedule
    for node in schedule:
        accumulated_time += get_timeCost(current_node, node.get_node_id_in_use())
        current_node = node.get_node_id_in_use() # forward to the current node

        
        if node.type == 1: # PU node
            # Due to discrete time step
            # if the accumulated time < the req_emerging_time, the driver need to wait for the passenger

            t_walking_PU = node.walking_distance/WALKING_SPEED
            # if passenger walking to PU is later than driver arrives, driver need to wait for the passenger
            t_pickup_actual = max(node.req_emerging_time + t_walking_PU, accumulated_time)
            accumulated_time = t_pickup_actual

        elif node.type == 0:
            # Anticipatory-rebalance tail node (ANTICIPATORY_REBALANCING veh): carries
            # no passenger, so contributes nothing to arrival-delay cost. accumulated_time
            # was already advanced above, which is all downstream DOs (if any) need.
            continue

        else: # DO node
            assert node.type == -1 # exclude rebalance schedule
            t_dropoff = accumulated_time
            t_walking_DO = node.walking_distance/WALKING_SPEED
            t_shortest_trip = node.shortest_trip_time
            t_req_emerging_time = node.req_emerging_time

            delta_t = t_dropoff + t_walking_DO - t_shortest_trip - t_req_emerging_time
            accumulated_diff_arrival_time += delta_t * node.num_people

    return accumulated_diff_arrival_time


                # 保持原始schedule不变


#             target_node_idx = idx
#         if node.req_id == req.Req_ID and node.type == 1:  # PU node
#             req_PU_idx = idx
#             PU_node = node
#         if node.req_id == req.Req_ID and node.type == -1:  # DO node
#             req_DO_idx = idx
#             DO_node = node


#     # partial_schedule = temp_sched[req_PU_idx:req_DO_idx+1]
#     # for i in range(len(partial_schedule)-1):
#     #     t = get_timeCost(partial_schedule[i].get_node_id_in_use(), partial_schedule[i+1].get_node_id_in_use())
#     #     in_vehicle_time += t
    

def get_operator_utility_cost(temp_sched, veh):
    """
    Operator Utility: The drop-off of last passenger - the time vehicle becomes idle
    """
    t_op = get_timeCost(veh.current_node, temp_sched[-1].get_node_id_in_use())
    for i in range(len(temp_sched)-1):
        t = get_timeCost(temp_sched[i].get_node_id_in_use(), temp_sched[i+1].get_node_id_in_use())
        t_op += t
    return t_op
