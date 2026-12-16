# Implementation heuristics

The paper defines the dispatching and rebalancing problems. The simulator
solves them with the rules below, which go beyond that description. Paths are
relative to `Simulator_Disruption/src/`.

| # | Step | Rule in the code | Where |
|---|---|---|---|
| | **Dispatching** | | |
| 1 | Insertion of a request | The stops already in a vehicle's schedule keep their order. Every feasible pair of positions for the new pick-up and drop-off is evaluated, and the one with the lowest C_u + C_o is kept, so each request–vehicle pair enters the matching ILP with one schedule. | `dispatcher/scheduling.py`, `compute_schedule_normal` |
| 2 | Walking nodes | Chosen after the insertion positions: first the pick-up node, then the drop-off node, each by a breadth-first search over the road network within the maximum walking distance (400 m). The criterion is the total planned arrival delay of the vehicle's passengers. The walking distance is the shorter of the two directed network distances. | `dispatcher/scheduling.py`, `update_schedule_with_walking_option`; `simulator/route_functions.py`, `search_best_walking_node_bfs_diff_arrival_time` |
| 3 | Candidate vehicles | For each request, only vehicles with enough free seats now and able to reach the origin before the latest pick-up time are considered, and of those the 50 with the shortest travel time to the origin. | `dispatcher/dispatch_sba.py` |
| 4 | Matching ILP | Solved by Gurobi with `MIPGap = 0` and a time limit of 60 s per epoch. | `dispatcher/ilp_assign.py`, `ilp_assignment` |
| 5 | Ties in the matching | A term of 1e-6 × (index of the pair + 1) is added to each pair cost, so that ties are broken deterministically. | `dispatcher/ilp_assign.py`, `ilp_assignment` |
| | **Benchmark rebalancing** | | |
| 6 | Targets | If there are more than twice as many rejected requests as idle vehicles, only the 2 × (number of idle vehicles) requests with the smallest IDs are used as targets. | `rebalancer/rebalancer_njo.py` |
| 7 | Candidate vehicles | Each target considers the 50 nearest vehicles by travel time. | `rebalancer/rebalancer_njo.py` |
| 8 | Assignment | Solved as a linear programme (continuous variables); the vehicle–target pairs with value 1 are assigned. | `rebalancer/rebalancer_ilp_assignment.py` |
| | **DP and OB rebalancing** | | |
| 9 | k-means | Target points in a zone (DP, OB) and the partition of the non-disrupted area (OB) use Lloyd's algorithm on latitude and longitude, with seeded random initial centres and at most 25 iterations; each target centre is snapped to the nearest node of the zone. | `rebalancer/wave_balance.py`, `_kmeans_candidate_points`; `rebalancer/overall_balance_disruption_ilp.py`, `_kmeans_partitions` |
| 10 | Pre-onset demand rate | Estimated from the requests of the last 30 min before the predicted onset. If that window is shorter than 300 s, the rate frozen at the last epoch before onset is used. | `rebalancer/wave_balance.py`, `_baseline_rate` |
| 11 | Overlapping forecast zones | The demand of a node shared by two zones with overlapping predicted intervals is attributed to the zone with the lower ID only. | `rebalancer/wave_balance.py`, `overlap_exclusion` |
