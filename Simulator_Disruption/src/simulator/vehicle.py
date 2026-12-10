"""
definition of vehicles for the AMoD system
"""

from src.simulator.route_functions import *
from src.simulator.Simulator_platform import *
from src.simulator.types import VehicleStatus

DIST_STATES = ('loaded', 'empty_to_pickup', 'rebalance_base',
               'rebalance_anticipatory', 'other')
TIME_STATES = ('idle', 'parked_commitment', 'empty_moving', 'loaded')
_STATUS_DIST_STATE = {
    VehicleStatus.WORKING: 'empty_to_pickup',
    VehicleStatus.REBALANCING: 'rebalance_base',
    VehicleStatus.ANTICIPATORY_REBALANCING: 'rebalance_anticipatory',
}


class Veh(object):
    """
    Veh is a class for vehicles
    Attributes:
        id: vehicle ID
        status: idle/working/rebalancing
        veh_time: time recording by veh 
        arc_completion_percentage: percentage of the current arc that has been completed
        time_to_complete_current_arc: time needed to complete the current arc
        current_node: id of current node in network (last node visited by the vehicle)
        target_node: id of next node the vehicle will visit (route[0])
        route: a list of nodes that the vehicle will visit
        capacity: capacity of the vehicle
        load: number of passengers on board
        schedule: a list of nodes that the vehicle plan to visit(planned PU/DO nodes, includes visited nodes)
        
    """

    def __init__(self, id: int, system_time: float, current_node: int, capacity: int): 
        self.id = id
        self.status = VehicleStatus.IDLE
        self.veh_time = system_time
        self.arc_completion_percentage = 0.0 #update when call move_to_time
        self.time_to_complete_current_arc = 0.0 #update when call move_to_time
        self.current_node = current_node 
        self.target_node = None
        self.route = []
        self.capacity = capacity
        self.load = 0
        self.schedule = []
        self.served_req_IDs = []
        self.run_time = 0.0
        self.total_distance = 0.0 # metres, accumulated across all traversed arcs (for VKT)
        # Metres by state (whole run); sums to total_distance. State of an
        # arc = 'loaded' if passengers on board when it is completed, else by
        # status: WORKING -> empty_to_pickup, REBALANCING -> rebalance_base,
        # ANTICIPATORY_REBALANCING -> rebalance_anticipatory, IDLE -> other.
        self.dist_by_state = dict.fromkeys(DIST_STATES, 0.0)
        # Seconds by (state, in_zone) after warm-up, filled by the
        # platform; states idle, parked_commitment, empty_moving, loaded.
        self.seconds_by_state = {}
        self.pax_seconds = {True: 0.0, False: 0.0}
        self.assigned_reqs = [] #for debug
        self.visited_nodes = [] #for debug
        self.assigned_schedules = [] #for debug
        self.time_costs_for_served_reqs = [] #for debug
        self.service_time = 0 #seconds for each PU/DO

    @property
    def rebalance_base_distance(self):
        """Metres driven while benchmark-rebalancing (= dist_by_state)."""
        return self.dist_by_state['rebalance_base']

    def distance_state(self) -> str:
        if self.load > 0:
            return 'loaded'
        return _STATUS_DIST_STATE.get(self.status, 'other')

    def time_state(self) -> str:
        """time state: idle, parked_commitment, empty_moving or loaded."""
        if self.load > 0:
            return 'loaded'
        if self.status == VehicleStatus.IDLE:
            return 'idle'
        if (self.status == VehicleStatus.ANTICIPATORY_REBALANCING
                and len(self.route) == 0):
            return 'parked_commitment'
        return 'empty_moving'

    # schedule for trips, routes for each nodes need to be visited.
    def move_to_time(self, current_system_time:float):
        # Anticipatory veh parked at its commitment candidate, waiting for the
        # wave deadline T_{k,w}^{dl} (= tail.latest_time, set by disruption_rebalance
        # to predicted_start + w·SLICE_DURATION). Release to IDLE only once
        # system_time reaches that deadline; before that, stay ANTICIPATORY_
        # REBALANCING so the dispatcher cannot steal the reservation (the
        # prune step in Simulator_platform.py reconstructs in_flight_commitments
        # from each tail's stashed (zone_id, wave_idx)).
        if (self.status == VehicleStatus.ANTICIPATORY_REBALANCING
                and len(self.route) == 0
                and len(self.schedule) > 0
                and self.schedule[0].type == 0
                and self.schedule[0].new_tag == 'ANTICIPATORY_REBALANCE'):
            if current_system_time >= self.schedule[0].latest_time:
                self.commitment_release = 'deadline'  # bookkeeping
                self.status = VehicleStatus.IDLE
                self.schedule = []
            self.veh_time = current_system_time
            return

        if len(self.schedule) == 0: #no more nodes to visit
            self.status = VehicleStatus.IDLE
            self.veh_time = current_system_time
        else:
            while self.veh_time < current_system_time: #update veh_time until it reaches current_system_time
                keep_moving = self.wait_for_service(current_system_time)
                if not keep_moving:
                    break
                assert self.current_node != None
                self.target_node = self.route[0]

                arc_time = get_timeCost(self.current_node, self.target_node)
                self.time_to_complete_current_arc = arc_time * (1 - self.arc_completion_percentage)

                if self.veh_time + self.time_to_complete_current_arc <= current_system_time: #able to complete the arc
                    self.veh_time += self.time_to_complete_current_arc
                    self.arc_completion_percentage = 0
                    _arc_distance = get_distance(self.current_node, self.target_node)
                    self.total_distance += _arc_distance
                    self.dist_by_state[self.distance_state()] += _arc_distance
                    self.current_node = self.target_node

                    self.route.pop(0) #remove the visited node from route

                    if len(self.route) == 0: #no more nodes to visit, arrive at node in schedule
                        self.update_PUDO(current_system_time)
                        if self.status == VehicleStatus.IDLE:
                            break # vehicle finished rebalancing, no more nodes to visit
                        elif (self.status == VehicleStatus.ANTICIPATORY_REBALANCING
                                and len(self.schedule) > 0
                                and self.schedule[0].type == 0
                                and self.schedule[0].new_tag == 'ANTICIPATORY_REBALANCE'):
                            # Arrived at the anticipatory type-0 tail before onset —
                            # hold the tail in schedule (do NOT pop) so the
                            # commitment remains visible to the ILP and the
                            # dispatcher's en-route insertion path. Must be gated
                            # on schedule[0].type == 0 because status stays
                            # ANTICIPATORY_REBALANCING through PU/DO service, and
                            # those nodes MUST be popped to advance the schedule.
                            self.veh_time = current_system_time
                            break
                        else:
                            self.schedule.pop(0) #remove the visited node from schedule
                            if len(self.schedule) == 0: #no more nodes to visit
                                self.status = VehicleStatus.IDLE
                                self.veh_time = current_system_time #vehicle will stay idle until next round of requests
                                break
                            else:
                                self.update_route(self.schedule[0].get_node_id_in_use())
                                assert self.route != [] #DEBUG CODE, vehicle should have a route

                else: #unable to complete the arc
                    self.arc_completion_percentage += (current_system_time - self.veh_time)/arc_time
                    self.veh_time = current_system_time


    def update_PUDO(self, system_time):
        if self.current_node == self.schedule[0].get_node_id_in_use(): # reaches the PU/DO node
            self.service_time = SERVICE_TIME # reset service time
            if self.schedule[0].type == 1: #PU node
                # if veh arrives earlier than emerging, need to wait.
                if self.veh_time < self.schedule[0].req_emerging_time:
                    assert self.schedule[0].req_emerging_time <= system_time
                    self.veh_time = self.schedule[0].req_emerging_time
                self.load += self.schedule[0].num_people
                self.update_private_arrival_time()
                self.schedule[0].actual_pickup_time = self.veh_time
                self.visited_nodes.append(self.schedule[0])
                
            elif self.schedule[0].type == -1: #DO node
                self.load -= self.schedule[0].num_people
                is_delivered, actual_delay = self.check_req_delivery(self.schedule[0]) #check if the request is delivered on time
                if is_delivered:
                    req_id = self.schedule[0].req_id
                    self.served_req_IDs.append(req_id)
                    assert req_id in self.assigned_reqs #DEBUG CODE, request should be in assigned_reqs
                    self.time_costs_for_served_reqs.append((req_id, actual_delay))
                    self.schedule[0].actual_dropoff_time = self.veh_time
                    
                else: #request is not delivered on time
                    raise KeyError("Request is not delivered on time")
                self.visited_nodes.append(self.schedule[0])
                
            else: # reaches the balancing node
                if (self.schedule[0].new_tag == 'ANTICIPATORY_REBALANCE'
                        and system_time < self.schedule[0].latest_time):
                    # Early arrival at anticipatory candidate: hold position
                    # until predicted onset (latest_time). Keep the type-0 tail
                    # in schedule so in_flight_commitments prune and scheduling's
                    # en-route insertion path continue to see the reservation.
                    # Release to IDLE is handled in move_to_time once the onset
                    # is reached.
                    self.status = VehicleStatus.ANTICIPATORY_REBALANCING
                    self.veh_time = system_time
                    self.route = []
                    self.tail_arrival_time = system_time  # bookkeeping
                else:
                    if self.schedule[0].new_tag == 'ANTICIPATORY_REBALANCE':
                        # Bookkeeping: arrival at or after the deadline
                        # (reactive dispatches are released on arrival).
                        self.tail_arrival_time = system_time
                        self.commitment_release = (
                            'reactive_arrival'
                            if getattr(self.schedule[0], 'wave_idx', None) == REACTIVE_COMMITMENT_KEY
                            else 'arrival_after_deadline')
                    self.status = VehicleStatus.IDLE # finish rebalancing, vehicle is idle
                    self.veh_time = system_time # stay idle until next round of requests
                    self.schedule = []
                    self.route = []
        else:
            raise ValueError("Vehicle is not at the PU/DO node")


    def update_schedule(self, new_schedule: list):
        assert new_schedule != [] #DEBUG CODE, new_schedule should not be empty
        self.schedule = pickle.loads(pickle.dumps(new_schedule)) 
        self.assigned_schedules.append(new_schedule)
        
        #update route according to the new schedule
        if len(self.route) == 0: # vehicle has no route
            # if self.current_node == self.schedule[0][0]: #vehicle is at target end node
            if self.current_node == self.schedule[0].get_node_id_in_use(): #vehicle is at target end node
                self.route = [self.current_node]
                assert len(self.route) != 0 #DEBUG CODE, vehicle should have a route
            else:
                new_route = get_route(self.current_node, self.schedule[0].get_node_id_in_use())
                if new_route == [-1]:
                    raise ValueError(f"[FATAL] veh {self.id}, current_node {self.current_node}, schedule[0].get_node_id_in_use() {self.schedule[0].get_node_id_in_use()}")
                self.route = new_route
                assert len(self.route) != 0 #DEBUG CODE, vehicle should have a route
            
        else: # vehicle has a route, but overwrites it, self.target_node = self.route[0](where the vehicle is going to visit next)
            if self.target_node is None:
                self.target_node = self.route[0]
            new_route = get_route(self.target_node, self.schedule[0].get_node_id_in_use())
            if new_route == [-1]:
                raise ValueError(f"[FATAL] veh {self.id}, target_node {self.target_node}, schedule[0].get_node_id_in_use() {self.schedule[0].get_node_id_in_use()}")
            self.route = new_route  
            assert len(self.route) != 0 #DEBUG CODE, vehicle should have a route


    def update_route(self, target_end_node):
        assert len(self.route) == 0 #DEBUG CODE, when trigger this, vehicle should have no route
    
        route_to_target = get_route(self.current_node, target_end_node)
        if route_to_target == [-1]:
            raise ValueError(f"[FATAL] veh {self.id}, current_node {self.current_node}, target_end_node {target_end_node}")
        self.route = pickle.loads(pickle.dumps(route_to_target)) 

        
    def check_req_delivery(self, schedule_node):
        current_time = self.veh_time
        req_Latest_DO_Time = schedule_node.latest_time
        actual_arrival_time = current_time + schedule_node.walking_distance/WALKING_SPEED
        actual_delay = actual_arrival_time - schedule_node.req_emerging_time - schedule_node.shortest_trip_time
        if actual_arrival_time <= req_Latest_DO_Time:
            return True, actual_delay
        else:
            raise ValueError(f"[FATAL] veh {self.id}, req {schedule_node.req_id}, schedule_node {schedule_node}, actual_arrival_time {actual_arrival_time}, req_Latest_DO_Time {req_Latest_DO_Time}")
            print(f"[FATAL] veh {self.id}, req {schedule_node.req_id}, schedule_node {schedule_node}, actual_arrival_time {actual_arrival_time}, req_Latest_DO_Time {req_Latest_DO_Time}")
            print(f"walking_distance {schedule_node.walking_distance}, used node {schedule_node.get_node_id_in_use()}, original node: {schedule_node.original_id}")                
            return True, actual_delay
        
    def update_private_arrival_time(self):
        # veh pickup the request, update the private arrival time
        current_time = self.veh_time
        current_req_PU = self.schedule[0] # the first node is the node that the vehicle currently is visiting
        current_req_ID = current_req_PU.req_id

        # find the DO node of this request in the schedule
        for idx, node in enumerate(self.schedule):
            node_req_ID = node.req_id
            if node.type == -1:
                if node_req_ID == current_req_ID:
                    current_req_DO = node
                    current_req_DO_idx = idx
                    break

        current_req_private_arrival_time = current_time + get_timeCost(self.current_node, current_req_DO.get_node_id_in_use())
        self.schedule[current_req_DO_idx].private_arrival_time = current_req_private_arrival_time
        

    def wait_for_service(self, current_system_time:float):
        if self.service_time > 0: #need to wait for service time
            if self.veh_time + self.service_time <= current_system_time:
                self.veh_time += self.service_time
                self.service_time = 0
                return True
            else: #unable to finish service time
                self.service_time -= (current_system_time - self.veh_time)
                self.veh_time = current_system_time
                return False
        else:
            return True
