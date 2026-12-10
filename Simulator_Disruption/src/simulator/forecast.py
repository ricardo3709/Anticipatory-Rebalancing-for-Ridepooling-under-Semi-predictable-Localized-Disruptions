"""Forecast objects, separate from realized events.

A policy (DP, OB, FH and the benchmark crediting) sees only Forecast
objects; walking restrictions, surge requests, request labels, exposure and
achieved coverage use the realized Disruption objects. A forecast carries only
forecast fields:

    Forecast_ID (Disruption_ID)  = the event id for a forecast of event k,
                                   FALSE_ALARM_ID_BASE + j for false alarm j
    predicted_start_time / predicted_end_time / predicted_center /
    predicted_radius / predicted_coverage
    phi_hat (also .phi)          multiplier the policy plans with
    walk_restricted              forecast of the event's walking restriction
    true_event_id                the event it forecasts, None for a false alarm
                                 (bookkeeping for outputs; no policy reads it)

Error model (FORECAST_ERROR), per realized event. Common random numbers
across error levels: the unit draws come from independent streams spawned
from SeedSequence([series_seed, day, repeat]) only (not the level, policy,
fleet or phi); the level only scales them or sets a threshold, so levels are
paired.
    miss      u ~ U(0,1); no forecast if u < p_miss
    timing    shift = dt_std_s * z, added to onset and end
    duration  predicted duration = duration * exp(duration_factor_logsd * z)
              (median-unbiased, not mean-unbiased)
    radius    predicted radius = radius * exp(radius_factor_logsd * z)
    centre    point at distance ds_max_m * sqrt(u_m) in direction 2*pi*u_d
              from the true centre (uniform over the disc; planar metres from
              node latitude/longitude), snapped to the nearest node (isolated
              Utrecht nodes excluded)
Every component is drawn for every event (whether or not it is missed), so
the draws of one component do not depend on the others.

False alarms: a Poisson(false_alarm_rate_per_h) process over the main period
drawn from its own series-seeded stream with the family's own scenario
generator (generate_disruptions, same
duration / radius / centre distributions and MAX_CONCURRENT), its own stream;
walk_restricted from the family's EVENT_MIX share; phi_hat as for an event
with blank phi. They receive no further error (the drawn event is the
forecast). Vehicles committed to a false alarm are released at the wave
deadline, or earlier by the dispatcher like any commitment (any request with
an in-zone origin label).

phi_hat (DEMAND_FORECAST_MODE): KNOWN_PHI -> the event's phi, else the run's;
MISSPECIFIED -> PHI_FACTOR times that; ONLINE -> PHI_PRIOR (before onset;
after onset the policy uses the observed in-zone rate, wave_balance).
With all error fields zero, forecasts equal the events field by field.
"""

from __future__ import annotations

import math

import numpy as np

from src.simulator.route_functions import get_nodes_within_distance

FALSE_ALARM_ID_BASE = 1000
_ERROR_FIELDS = ("ds_max_m", "dt_std_s", "radius_factor_logsd",
                 "duration_factor_logsd", "p_miss", "false_alarm_rate_per_h")


class Forecast(object):
    def __init__(self, forecast_id, start, end, center, radius, coverage,
                 phi_hat, walk_restricted, true_event_id=None):
        self.Forecast_ID = int(forecast_id)
        self.predicted_start_time = start
        self.predicted_end_time = end
        self.predicted_center = center
        self.predicted_radius = radius
        self.predicted_coverage = coverage
        self.phi_hat = None if phi_hat is None else float(phi_hat)
        self.walk_restricted = bool(walk_restricted)
        self.true_event_id = true_event_id

    @property
    def Disruption_ID(self):
        return self.Forecast_ID

    @property
    def phi(self):
        return self.phi_hat

    @property
    def is_false_alarm(self):
        return self.true_event_id is None


def error_fields(fe):
    return {k: float(fe.get(k, 0.0) or 0.0) for k in _ERROR_FIELDS}


def forecast_seed_sequence(series_seed, day=0, repeat=0):
    """Seed of the forecast unit draws: series, day and repeat only."""
    return np.random.SeedSequence([int(series_seed) % (2 ** 32), int(day), int(repeat)])


_PLANAR = {}


def _planar_nodes():
    """(node ids, x m, y m) of all non-isolated nodes, cached."""
    if "ids" not in _PLANAR:
        import pickle
        from src.simulator.config import MAP_NAME
        from src.simulator.route_functions import NODES
        ids = NODES["node_id"].to_numpy().astype(int)
        lat = NODES["latitude"].to_numpy(dtype=float)
        lon = NODES["longitude"].to_numpy(dtype=float)
        keep = np.ones(len(ids), dtype=bool)
        if MAP_NAME == "Utrecht":
            from src.simulator.config import PATH_ISOLATED_NODES
            with open(PATH_ISOLATED_NODES, "rb") as fh:
                iso = {int(n) for n in pickle.load(fh)}
            keep = np.array([i not in iso for i in ids])
        lat0 = float(np.mean(lat))
        _PLANAR.update(ids=ids[keep], lat0=lat0, lon0=float(np.mean(lon)),
                       x=(lon[keep] - np.mean(lon)) * 111320.0 * math.cos(math.radians(lat0)),
                       y=(lat[keep] - lat0) * 110540.0,
                       by_id={int(n): k for k, n in enumerate(ids)}, lat=lat, lon=lon)
    return _PLANAR


def offset_center(center, dist_m, angle):
    """Nearest node to the point dist_m away from `center` in direction angle."""
    P = _planar_nodes()
    k = P["by_id"][int(center)]
    x0 = (P["lon"][k] - P["lon0"]) * 111320.0 * math.cos(math.radians(P["lat0"]))
    y0 = (P["lat"][k] - P["lat0"]) * 110540.0
    tx, ty = x0 + dist_m * math.cos(angle), y0 + dist_m * math.sin(angle)
    j = int(np.argmin((P["x"] - tx) ** 2 + (P["y"] - ty) ** 2))
    return int(P["ids"][j])


def phi_hat_for(event_phi, run_phi, mode, phi_factor, phi_prior):
    base = float(run_phi if event_phi is None else event_phi)
    mode = str(mode).upper()
    if mode == "MISSPECIFIED":
        return float(phi_factor) * base
    if mode == "ONLINE":
        return float(phi_prior)
    return base


def build_forecasts(events, fe, series_seed, run_phi, mode, phi_factor, phi_prior,
                    fa_events=None, day=0, repeat=0):
    """(forecasts, forecast_of_event) for the realized `events`.

    fa_events: callable(rng) -> list of (start, end, center, radius,
    walk_restricted) for the false alarms, used only if the rate is > 0.
    """
    f = error_fields(fe)
    ss = forecast_seed_sequence(series_seed, day, repeat)
    r_miss, r_time, r_dur, r_rad, r_mag, r_dir, r_fa = [
        np.random.default_rng(s) for s in ss.spawn(7)]
    forecasts, of_event = [], {}
    for d in events:
        u_miss = r_miss.random()
        z_t = r_time.standard_normal()
        z_d = r_dur.standard_normal()
        z_r = r_rad.standard_normal()
        u_mag = r_mag.random()
        u_dir = r_dir.random()
        if u_miss < f["p_miss"]:
            continue
        start, end = d.Start_time, d.End_time
        if f["dt_std_s"] > 0:
            shift = f["dt_std_s"] * z_t
            start, end = d.Start_time + shift, d.End_time + shift
        if f["duration_factor_logsd"] > 0:
            end = start + (d.End_time - d.Start_time) * math.exp(f["duration_factor_logsd"] * z_d)
        radius = d.Radius
        if f["radius_factor_logsd"] > 0:
            radius = float(d.Radius) * math.exp(f["radius_factor_logsd"] * z_r)
        center = d.Center
        if f["ds_max_m"] > 0:
            center = offset_center(d.Center, f["ds_max_m"] * math.sqrt(u_mag),
                                   2.0 * math.pi * u_dir)
        coverage = (d.Coverage if (center == d.Center and radius == d.Radius)
                    else get_nodes_within_distance(center, radius))
        fc = Forecast(d.Disruption_ID, start, end, center, radius, coverage,
                      phi_hat_for(d.phi, run_phi, mode, phi_factor, phi_prior),
                      d.walk_restricted, true_event_id=d.Disruption_ID)
        forecasts.append(fc)
        of_event[d.Disruption_ID] = fc
    if f["false_alarm_rate_per_h"] > 0 and fa_events is not None:
        for j, (start, end, center, radius, walk) in enumerate(fa_events(r_fa)):
            forecasts.append(Forecast(
                FALSE_ALARM_ID_BASE + j, start, end, center, radius,
                get_nodes_within_distance(center, radius),
                phi_hat_for(None, run_phi, mode, phi_factor, phi_prior), walk))
    return forecasts, of_event
