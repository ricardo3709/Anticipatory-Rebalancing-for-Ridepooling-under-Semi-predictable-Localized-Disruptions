"""User cost C_u and operator cost C_o of inserting a request into a vehicle's schedule.

The dispatcher uses C_u + C_o as the cost of a request-vehicle pair in the
matching ILP (ilp_assign.py) and to choose the insertion positions of a request
among the feasible ones (scheduling.compute_schedule_normal). For a request r
inserted into the schedule of vehicle v (paper, Section "User Cost and Operator
Cost"):

    C_u = p_w * w_r + p_d * d_r
          + sum over requests r' already assigned to v of
                (p_w * dw_r' + p_d * dd_r')
    C_o = p_o * dT_end

    w_r     time from the request until boarding (pick-up walking and waiting)
            plus the walking time from the drop-off node to the destination
    d_r     in-vehicle time minus the private trip time of r
    dw_r'   increase of the boarding time of r' caused by the insertion
            (0 for a request already on board)
    dd_r'   increase of the in-vehicle time of r' caused by the insertion
    dT_end  increase of the time at which v finishes its last passenger stop
            (a vehicle without passenger stops finishes "now")

w_r and d_r are the quantities of the realized user cost in
src/simulator/run_output.py (not weighted by group size, as there).

Times are planned times, computed with the timing rules of
scheduling.test_constraints. The schedule before the insertion is the given
schedule without the two stops of r; the walking nodes of the other requests
are the same in both. The insertion positions are chosen on door-to-door stops,
before the walking nodes of the new request are chosen.
"""

from src.simulator.config import PO, PV, PW, SERVICE_TIME, WALKING_SPEED
from src.simulator.route_functions import get_timeCost

# The objective coefficient of a pair is its cost in USD times 3600, i.e. hourly
# rates times seconds, so that the rejection penalty and the 1e-6 tie-break term
# of ilp_assignment keep a suitable relative size. A positive factor on every
# pair cost does not change which matching is optimal among those that serve
# the same requests.
OBJECTIVE_SCALE = 3600.0


def planned_times(schedule, veh):
    """Planned boarding and alighting times of the requests in `schedule`.

    Returns (start, board, alight, end): the time the vehicle is free to start
    the schedule, {req_id: boarding time}, {req_id: arrival time at the
    drop-off node} and the time the last passenger stop is completed (start
    if there is none). Same timeline as scheduling.test_constraints.
    """
    if veh.target_node is None:
        node, t = veh.current_node, veh.veh_time
    else:
        node, t = veh.target_node, veh.veh_time + veh.time_to_complete_current_arc
    start = end = t
    board, alight = {}, {}
    for stop in schedule:
        stop_node = stop.get_node_id_in_use()
        t += get_timeCost(node, stop_node)
        node = stop_node
        if stop.type == 1:
            t = max(t, stop.req_emerging_time + stop.walking_distance / WALKING_SPEED)
            board[stop.req_id] = t
            t += SERVICE_TIME
            end = t
        elif stop.type == -1:
            alight[stop.req_id] = t
            t += SERVICE_TIME
            end = t
        # type 0: rebalancing target, no passenger
    return start, board, alight, end


def paper_insertion_cost(schedule, veh, req):
    """(C_o, C_u) in USD of inserting `req` into `veh`, for the schedule chosen."""
    new_id = req.Req_ID
    before = [s for s in schedule if not (s.req_id == new_id and s.type in (1, -1))]
    _, board_0, alight_0, end_0 = planned_times(before, veh)
    _, board_1, alight_1, end_1 = planned_times(schedule, veh)

    drop = next(s for s in schedule if s.req_id == new_id and s.type == -1)
    waiting = board_1[new_id] - req.Req_time + drop.walking_distance / WALKING_SPEED
    detour = (alight_1[new_id] - board_1[new_id]) - req.Shortest_TT
    user_cost = PW * waiting + PV * detour

    for rid, alight_before in alight_0.items():
        if rid in board_0:      # not picked up yet
            d_wait = board_1[rid] - board_0[rid]
            d_detour = (alight_1[rid] - board_1[rid]) - (alight_before - board_0[rid])
        else:                   # on board
            d_wait = 0.0
            d_detour = alight_1[rid] - alight_before
        user_cost += PW * d_wait + PV * d_detour

    operator_cost = PO * (end_1 - end_0)
    return operator_cost, user_cost
