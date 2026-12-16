"""
Demand-surge request generator (proposal §2 "Demand surge").

For each disruption D with ground-truth active window [D.Start_time, D.End_time]
and coverage D.Coverage, synthesize additional Req objects so the simulator
physically experiences inflated load inside the zone (not just the ILP's
planner view of it). Baseline count is the number of real requests whose
origin falls inside D.Coverage during the window; surge count is
ceil(N_baseline · (ε − 1)).

Surge-request attributes:
  * Ori_id     — uniform random node from D.Coverage
  * Des_id     — uniform random pick from the destinations of baseline
                 requests with Req_time in the window and origin in
                 D.Coverage (all-origin pool only if that is empty)
  * Req_time   — uniform random integer in [D.Start, min(D.End, window_end)]
  * Num_people — the group size of the template request, so that phi
                 multiplies requests and, in expectation, passengers
"""

import math
import numpy as np

from src.simulator.request import Req
from src.simulator.route_functions import get_timeCost


_MAX_RESAMPLE_TRIES = 20


def generate_surge_requests(disruptions, baseline_reqs, starting_req_id, rng,
                            surge_epsilon, num_people=1, window_end=None,
                            log=None):
    """Generate synthetic surge Req objects for every disruption.

    Args:
        disruptions: iterable of Disruption objects.
        baseline_reqs: list of already-loaded Req objects; the generator reads
            but does not mutate this list.
        starting_req_id: first Req_ID to assign; subsequent surge requests get
            contiguous IDs from this base.
        rng: numpy.random.Generator.
        surge_epsilon: demand-surge multiplier ε. ε ≤ 1 ⇒ no-op.
        num_people: party size for every surge request (default 1).
        window_end: end of the evaluation window. Each disruption
            window is clipped to [Start_time, min(End_time, window_end)]
            for the baseline count and for the sampled request times.
        log: optional list; one dict per disruption is appended.

    Returns:
        (surge_reqs, next_req_id): list of new Req objects and the next free ID.
    """
    if not any(float(surge_epsilon if getattr(d, 'phi', None) is None else d.phi) > 1.0
               for d in disruptions):
        return [], starting_req_id
    if not disruptions:
        return [], starting_req_id

    surge_reqs = []
    next_id = int(starting_req_id)

    for d in disruptions:
        start = int(d.Start_time)
        end = int(d.End_time)
        if window_end is not None:
            end = min(end, int(window_end))
        entry = {'event_id': int(d.Disruption_ID), 'start': start, 'end': end,
                 'baseline': 0, 'target_surge': 0, 'emitted': 0,
                 'destination_pool': 'none'}
        if log is not None:
            log.append(entry)
        if end <= start:
            continue
        coverage = list(d.Coverage) if not isinstance(d.Coverage, list) else d.Coverage
        if not coverage:
            continue

        window_reqs = [r for r in baseline_reqs
                       if start <= r.Req_time <= end]
        if not window_reqs:
            print(f"[WARN] surge_generator: disruption {d.Disruption_ID} "
                  f"has no baseline requests in [{start}, {end}]; skipped.")
            continue

        baseline_count = sum(1 for r in window_reqs if r.Ori_id in d.Coverage)
        if baseline_count == 0:
            print(f"[WARN] surge_generator: disruption {d.Disruption_ID} "
                  f"has no baseline requests originating in its coverage; skipped.")
            continue

        # Destinations of baseline requests that originate in the zone
        # during the window (as stated in the text); the all-origin pool is
        # used only if that is empty.
        # Template requests; a surge request takes its destination and
        # its group size from the template.
        templates = [r for r in window_reqs if r.Ori_id in d.Coverage]
        entry['destination_pool'] = 'in_zone_origin'
        if not templates:
            templates = list(window_reqs)
            entry['destination_pool'] = 'all_origin_fallback'
            print(f"[WARN] surge_generator: disruption {d.Disruption_ID} "
                  f"falls back to the all-origin destination pool.")
        entry['baseline'] = baseline_count
        # The event's own phi, else the run-level phi.
        phi_k = getattr(d, 'phi', None)
        phi_k = float(surge_epsilon if phi_k is None else phi_k)
        surge_count = math.ceil(baseline_count * (phi_k - 1.0))
        entry['target_surge'] = surge_count
        if surge_count <= 0:
            continue

        emitted = 0
        for _ in range(surge_count):
            req_time = int(rng.integers(start, end + 1))
            ori_id = None
            des_id = None
            for _try in range(_MAX_RESAMPLE_TRIES):
                ori_candidate = int(rng.choice(coverage))
                # Same random draw as choosing from the destination list.
                template = templates[int(rng.choice(len(templates)))]
                des_candidate = int(template.Des_id)
                if ori_candidate == des_candidate:
                    continue
                tt = get_timeCost(ori_candidate, des_candidate)
                if tt is None or not np.isfinite(tt) or tt < 0:
                    continue
                ori_id = ori_candidate
                des_id = des_candidate
                people = int(getattr(template, 'Num_people', num_people))
                break
            if ori_id is None:
                continue

            req = Req(next_id, ori_id, des_id, req_time, people)
            req.is_surge = True
            req.surge_event_id = int(d.Disruption_ID)
            surge_reqs.append(req)
            next_id += 1
            emitted += 1

        entry['emitted'] = emitted
        print(f"[INFO] surge_generator: disruption {d.Disruption_ID} "
              f"baseline={baseline_count}, target_surge={surge_count}, "
              f"emitted={emitted}.")

    return surge_reqs, next_id
