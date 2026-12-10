"""
definition of nodes in schedule
"""

class Node(object):
    """
    Node is a class for nodes in schedule
    """

    def __init__(self, original_id, walking_id, type, num_people, req_id, latest_time, private_arrival_time, walking_distance, req_emerging_time, shortest_trip_time, new_tag): 
        self.original_id = original_id
        self.walking_id = walking_id
        self.type = type
        self.num_people = num_people
        self.req_id = req_id
        self.latest_time = latest_time # PU: latest_PU_time, DO: latest_DO_time
        self.private_arrival_time = private_arrival_time # PU: private_arrival_time, DO: 0
        self.actual_arrival_time = None
        self.actual_pickup_time = None
        self.actual_dropoff_time = None
        self.walking_distance = walking_distance
        self.new_tag = new_tag
        self.req_emerging_time = req_emerging_time
        self.shortest_trip_time = shortest_trip_time
        self.last_node_flag = False # True if the node is inserted at the last node of the schedule


    def get_node_id_in_use(self):
        if self.walking_id == self.original_id:
            return int(self.original_id)
        else:
            return int(self.walking_id)

