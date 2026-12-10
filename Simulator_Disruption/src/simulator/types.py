"""
definition of routes for the AMoD system
"""

from collections import deque
from enum import Enum


# Request (order) and Vehicle Status Types
class OrderStatus(Enum):
    PENDING = 1
    PICKING = 2
    ONBOARD = 3

    COMPLETE = 4
    REJECTED = 5
    REJECTED_REBALANCED = 6


class VehicleStatus(Enum):
    IDLE = 1
    WORKING = 2
    REBALANCING = 3
    # Target-preserving rebalance: dispatcher may insert en-route PU/DO before the
    # anticipatory target node, but must not discard the target itself. Reverts to
    # IDLE when the type-0 anticipatory target is reached (vehicle.py:119-123).
    ANTICIPATORY_REBALANCING = 4


# Dispatch Types
class DispatcherMethod(Enum):
    SBA = 1
    OSP_NR = 2
    OSP = 3


class RebalancerMethod(Enum):
    NONE = 1
    RVS = 2
    NPO = 3
    NJO = 4


# Route Types
#     """
#     Step is a class for steps in a leg
#     Attributes:
#         t: duration
#         d: distance
#         nid_pair: [origin_node_id, destination_node_id]
#         geo_pair: [origin_node_geo, destination_node_geo] #WIP: geo is [lng, lat]
#     """


#     """
#     Leg is a class for legs in the route
#     A leg may consists of a series of steps
#     Attributes:
#         rid: request id (if rebalancing then -1)
#         pod: pickup (+1) or dropoff (-1), rebalancing (0)
#         tnid: target (end of leg) node id in network
#         ddl: latest arriving time
#         t: total duration
#         d: total distance
#         steps: a list of steps
#     """


# Types Only Used For Loading Node and Request Info From Files

