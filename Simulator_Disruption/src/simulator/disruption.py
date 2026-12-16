from src.simulator.Simulator_platform import *
from src.simulator.route_functions import *

class Disruption(object):
    def __init__(self, Disruption_ID, Start_time, End_time, Center, Radius):
        self.Disruption_ID = Disruption_ID
        self.Start_time = Start_time
        self.End_time = End_time
        self.Center = Center
        self.Radius = Radius

        self.Coverage = get_nodes_within_distance(self.Center, self.Radius)
        # event attributes (series columns walk_restricted, phi).
        self.walk_restricted = True
        self.phi = None   # None: the run-level phi

        # ----- Predicted (forecast) view, for realized-side diagnostics only: the
        # fields of this event's forecast (src/simulator/forecast.py), or
        # the ground truth if the event has no forecast. Policies read only
        # the Forecast objects.
        self.predicted_start_time = Start_time
        self.predicted_end_time = End_time
        self.predicted_center = Center
        self.predicted_radius = Radius
        self.predicted_coverage = self.Coverage
