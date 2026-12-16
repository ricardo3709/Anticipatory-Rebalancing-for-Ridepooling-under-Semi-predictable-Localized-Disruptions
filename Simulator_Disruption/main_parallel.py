#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
并行版本的模拟器主程序
使用 multiprocessing 来并行运行多次模拟，接受 lru_cache 重复计算的代价

The experiment arm is defined by a run-spec JSON, named by the
environment variable SIM_RUN_SPEC; without it every config.py default applies.

    SIM_RUN_SPEC=experiments/<arm>.json python main_parallel.py [--processes N]

Outputs go to <output-dir>/<ARM_ID>/<run>/ (default output dir: ./runs), one
directory of compact tables per run (src/simulator/run_output.py), plus
<ARM_ID>/manifest.json and <ARM_ID>/runs.csv.
"""

from src.simulator.config import *
import src.simulator.config as simulator_config
from disruption_generation import get_disruption_series_specs
from src.simulator.manifest import write_manifest
from src.simulator.run_output import merge_run_summaries, write_run_outputs
import argparse
import json
import numpy as np
import pickle
import time
import multiprocessing as mp
import sys
import os
import platform
import random
import gc
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path


SIM_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = SIM_ROOT / "runs"

# Sweep lists (SURGE_EPSILON_LIST, FLEET_SIZE_LIST, NUM_DISRUPTION_SERIES,
# DISRUPTION_SERIES_IDS, REPEAT_SIMULATION) now come from the run spec via
# src/simulator/config.py.

# Keep simulator/worker chatter quiet when launched from this parallel runner.
# Set to False locally if you need the detailed simulator debug prints again.
SUPPRESS_SIMULATOR_OUTPUT = True


def _epsilon_seed_token(surge_epsilon):
    return int(round(float(surge_epsilon) * 1000))


def _paired_seed(surge_epsilon, disruption_series_seed, repeat_id):
    """Seed shared by paired runs for the same demand realisation.

    The seed intentionally excludes fleet size and rebalance method so those
    scenarios face the same synthetic surge requests.
    """
    seed = (
        int(SEED)
        + 1_000_003 * _epsilon_seed_token(surge_epsilon)
        + 10_007 * int(disruption_series_seed)
        + int(repeat_id)
    )
    return int(seed % (2**32))


@contextmanager
def _quiet_simulator_output(enabled=SUPPRESS_SIMULATOR_OUTPUT):
    if not enabled:
        yield
        return

    with open(os.devnull, "w") as devnull:
        with redirect_stdout(devnull), redirect_stderr(devnull):
            yield


def _clear_loaded_simulator_caches():
    """Clear simulator caches only if route_functions is already imported."""
    route_functions = sys.modules.get("src.simulator.route_functions")
    if route_functions is None:
        return

    clear_history_cache = getattr(route_functions, "clear_history_cache", None)
    clear_route_caches = getattr(route_functions, "clear_route_caches", None)
    optimal_walking_node_cache = getattr(
        route_functions,
        "_OPTIMAL_WALKING_NODE_CACHE",
        None,
    )

    if callable(clear_history_cache):
        clear_history_cache()
    if callable(clear_route_caches):
        clear_route_caches()
    if optimal_walking_node_cache is not None:
        optimal_walking_node_cache.clear()

    opportunity_cost = sys.modules.get("src.rebalancer.opportunity_cost")
    if opportunity_cost is not None:
        opportunity_cost.clear_caches()


# ---------------------------------------------------------------------------
# Disruption series and tasks
# ---------------------------------------------------------------------------

def _count_csv_records(path):
    with open(path, newline="", encoding="utf-8") as file_obj:
        return max(0, sum(1 for _ in file_obj) - 1)


def prepare_disruption_series(regenerate=False, verbose=False):
    """Return the disruption-series specs of this arm (scenario family).

    The CSVs under experiments/disruption_series/<city>/<family>/ are read,
    never rewritten, unless ``regenerate`` is set (--regenerate-disruptions).
    A missing CSV is an error. A family without events has no files.
    """
    from disruption_generation import resolve_scenario, write_series
    family, params = resolve_scenario()
    specs = get_disruption_series_specs(num_series=NUM_DISRUPTION_SERIES)
    if DISRUPTION_SERIES_IDS is not None:
        wanted = {int(i) for i in DISRUPTION_SERIES_IDS}
        unknown = wanted - {spec["series_id"] for spec in specs}
        if unknown:
            raise ValueError(
                f"DISRUPTION_SERIES_IDS {sorted(unknown)} not in "
                f"0..{NUM_DISRUPTION_SERIES - 1}"
            )
        specs = [spec for spec in specs if spec["series_id"] in wanted]

    prepared = []
    for spec in specs:
        if spec["path"] is None:
            prepared.append({**spec, "num_disruptions": 0})
            continue
        path = Path(spec["path"])
        if regenerate:
            num_disruptions = write_series(spec, params)
            action = "generated"
        elif not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Disruption series file missing: {path}. Pass "
                "--regenerate-disruptions to generate it explicitly."
            )
        else:
            num_disruptions = _count_csv_records(path)
            action = "found"
        prepared.append({**spec, "path": str(path), "num_disruptions": num_disruptions})
        if verbose:
            print(
                f"  {family} series={spec['series_id']:03d} seed={spec['seed']} "
                f"{action}: {num_disruptions} events -> {path}",
                flush=True,
            )
    return prepared


def build_tasks(disruption_series_specs, out_root=None, save_pickle=False):
    """One task dict per (epsilon, fleet, series, repeat) of this arm."""
    if not SURGE_EPSILON_LIST:
        raise ValueError("SURGE_EPSILON_LIST must not be empty")
    if not FLEET_SIZE_LIST:
        raise ValueError("FLEET_SIZE_LIST must not be empty")
    if not disruption_series_specs:
        raise ValueError("disruption_series_specs must not be empty")

    base_config = ConfigManager()
    test_day = base_config.get("TEST_DAY")
    test_workday = base_config.get("TEST_WORKDAY")
    out_root = str(Path(out_root).resolve()) if out_root else str(DEFAULT_OUTPUT_ROOT)

    tasks = []
    sim_counter = 0
    for surge_epsilon in SURGE_EPSILON_LIST:
        for fleet_size in FLEET_SIZE_LIST:
            for disruption_series in disruption_series_specs:
                for repeat_id in range(REPEAT_SIMULATION):
                    tasks.append({
                        "simulation_id": sim_counter,
                        "repeat_id": repeat_id,
                        "surge_epsilon": surge_epsilon,
                        "fleet_size": fleet_size,
                        "test_day": test_day,
                        "test_workday": test_workday,
                        "disruption_series_id": disruption_series["series_id"],
                        "disruption_series_seed": disruption_series["seed"],
                        "demand_surge_seed": _paired_seed(
                            surge_epsilon, disruption_series["seed"], repeat_id),
                        "disruption_path": disruption_series["path"],
                        "scenario_family": disruption_series.get("family"),
                        "arm_id": ARM_ID,
                        "out_root": out_root,
                        "save_pickle": bool(save_pickle),
                    })
                    sim_counter += 1
    return tasks


def _filename_token(value):
    return str(value).replace("-", "m").replace(".", "p")


def arm_dir(out_root=None):
    return Path(out_root or DEFAULT_OUTPUT_ROOT) / ARM_ID


def run_dir_name(task):
    return (
        f"phi{_filename_token(task['surge_epsilon'])}"
        f"_fleet{task['fleet_size']}"
        f"_day{_filename_token(task['test_day'])}"
        f"_series{int(task['disruption_series_id']):03d}"
        f"_rep{task['repeat_id']}"
    )


# ---------------------------------------------------------------------------
# Single simulation
# ---------------------------------------------------------------------------

def simulate_task(task):
    """Run one simulation and return the finished Simulator_Platform."""
    # Same epsilon/series/repeat gets the same seed across fleet sizes
    # and rebalance methods, giving paired demand realisations.
    seed = task["demand_surge_seed"]
    random.seed(seed)
    np.random.seed(seed)

    # 为每个进程创建独立的配置管理器，避免共享对象引起的竞态或串行化
    config = ConfigManager()
    config.set("TEST_DAY", task["test_day"])
    config.set("TEST_WORKDAY", task["test_workday"])
    config.set("DISRUPTION_SURGE_EPSILON", task["surge_epsilon"])
    config.set("FLEET_SIZE", task["fleet_size"])
    config.set("SIMULATION_SEED", seed)
    config.set("DEMAND_SURGE_SEED", task["demand_surge_seed"])
    config.set("PATH_DISRUPTION", task["disruption_path"])
    config.set("DISRUPTION_SERIES_ID", task["disruption_series_id"])
    config.set("DISRUPTION_SERIES_SEED", task["disruption_series_seed"])
    config.set("SIMULATION_REPEAT_ID", task["repeat_id"])

    # 创建模拟器并运行
    # 注意：每个进程都有自己的 lru_cache，会重复计算但避免了进程间通信的复杂性
    from src.simulator.Simulator_platform import Simulator_Platform

    simulator = Simulator_Platform(config, init_type='UNIFORM')
    statistics_item = simulator.run_simulation()
    statistics_item.arm_id = task["arm_id"]
    statistics_item.current_day = task["test_day"]
    statistics_item.current_workday = task["test_workday"]
    statistics_item.surge_epsilon = task["surge_epsilon"]
    statistics_item.fleet_size = task["fleet_size"]
    statistics_item.simulation_seed = seed
    statistics_item.demand_surge_seed = task["demand_surge_seed"]
    statistics_item.forecast_ds_max = float(DISRUPTION_FORECAST_DS_MAX)
    statistics_item.forecast_dt_std = float(DISRUPTION_FORECAST_DT_STD)
    statistics_item.disruption_series_id = task["disruption_series_id"]
    statistics_item.disruption_series_seed = task["disruption_series_seed"]
    statistics_item.disruption_path = task["disruption_path"]
    statistics_item.repeat_id = task["repeat_id"]
    return simulator


def _peak_rss_mb():
    """Peak resident set size of this process so far, in MB."""
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def run_state(task):
    """'complete' (run_summary.json with wall_time_s), 'partial' or 'absent'."""
    run_dir = arm_dir(task["out_root"]) / run_dir_name(task)
    if not run_dir.exists():
        return "absent"
    try:
        summary = json.loads((run_dir / "run_summary.json").read_text())
        if "wall_time_s" in summary:
            return "complete"
    except (OSError, ValueError):
        pass
    return "partial"


def clean_partial_run(task):
    import shutil
    shutil.rmtree(arm_dir(task["out_root"]) / run_dir_name(task), ignore_errors=True)


def _finalise_summary(run_dir, summary, wall_s):
    """Add wall time and peak RSS; written last, so its presence marks a
    complete run (resumable arms)."""
    summary["wall_time_s"] = float(wall_s)
    summary["worker_peak_rss_mb"] = float(_peak_rss_mb())
    tmp = run_dir / f"run_summary.json.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True))
    os.replace(tmp, run_dir / "run_summary.json")
    return summary


def run_single_simulation(task):
    """Worker entry point: run one task, write its compact outputs.

    Returns (simulation_id, run summary dict); the simulator objects stay in
    the worker. With task["save_pickle"] the Statistic object is also pickled
    to <run_dir>/statistic.pkl (opt-in, for snapshot/schedule figures).
    """
    try:
        run_dir = arm_dir(task["out_root"]) / run_dir_name(task)
        t_start = time.perf_counter()
        with _quiet_simulator_output():
            simulator = simulate_task(task)
            summary = write_run_outputs(simulator, run_dir, task=task)
            if task.get("save_pickle"):
                with open(run_dir / "statistic.pkl", "wb") as fh:
                    pickle.dump(simulator.statistic, fh)
            summary = _finalise_summary(run_dir, summary, time.perf_counter() - t_start)
        del simulator
        return task["simulation_id"], summary

    except Exception as e:
        raise RuntimeError(
            f"Simulation #{task['simulation_id'] + 1} "
            f"(arm={task['arm_id']}, epsilon={task['surge_epsilon']}, "
            f"fleet={task['fleet_size']}, repeat={task['repeat_id']}, "
            f"series={task['disruption_series_id']}, "
            f"surge_seed={task['demand_surge_seed']}) failed: {str(e)}"
        ) from e
    finally:
        # Clear cache to free memory after simulation; keep cache logs quiet too.
        with _quiet_simulator_output():
            _clear_loaded_simulator_caches()
        gc.collect()


def run_parallel_simulations(tasks, num_processes=None, initializer=None,
                             log_prefix="", maxtasksperchild=None,
                             task_function=None):
    """Run ``tasks`` on a process pool; return results sorted by simulation id.

    ``task_function`` replaces run_single_simulation as the worker entry point
    (the Gadi runner wraps it with a check of the solver settings)."""
    if task_function is None:
        task_function = run_single_simulation
    total = len(tasks)
    pool = None
    try:
        pool = mp.Pool(processes=num_processes, initializer=initializer,
                       maxtasksperchild=maxtasksperchild)
        results = []
        completed = 0
        progress_start_time = time.time()
        print(f"{log_prefix}Progress: finished testcase 0/{total}", flush=True)
        for result in pool.imap_unordered(task_function, tasks, chunksize=1):
            results.append(result)
            completed += 1
            elapsed_minutes = (time.time() - progress_start_time) / 60
            print(
                f"{log_prefix}Progress: finished testcase {completed}/{total} "
                f"({completed / total * 100:.1f}%), elapsed {elapsed_minutes:.1f} min",
                flush=True,
            )
        pool.close()
        pool.join()
        pool = None
        results.sort(key=lambda x: x[0])
        return results

    except KeyboardInterrupt:
        print("Detected interrupt signal, cleaning up processes...")
        if pool is not None:
            pool.terminate()
            pool.join()
        raise
    except Exception as e:
        print(f"Parallel execution error: {str(e)}")
        if pool is not None:
            pool.terminate()
            pool.join()
        raise


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _default_processes():
    if MAP_NAME == 'Manhattan':
        return 8 if platform.system() == 'Windows' else 5
    if MAP_NAME == 'Utrecht':
        return 10
    raise ValueError(f"Unsupported MAP_NAME: {MAP_NAME}")


def print_arm_summary(tasks, series_specs):
    print(f"Arm:                {ARM_ID}")
    print(f"Run spec:           {os.environ.get('SIM_RUN_SPEC') or '(none: config.py defaults)'}")
    print(f"Map:                {MAP_NAME}")
    print(f"Policy:             {POLICY}")
    print(
        "Base rebalancer:    "
        + (f"NJO every {NJO_INTERVAL} s" if BASE_REBALANCER == "NJO" else "NONE")
    )
    print(f"Surge epsilons:     {SURGE_EPSILON_LIST}")
    print(f"Fleet sizes:        {FLEET_SIZE_LIST}")
    print(f"Scenario family:    {series_specs[0].get('family') if series_specs else None}")
    print(f"Disruption series:  {[s['series_id'] for s in series_specs]}")
    print(f"Repeats:            {REPEAT_SIMULATION}")
    print(
        "Forecast error:     "
        f"ds_max={DISRUPTION_FORECAST_DS_MAX} m, dt_std={DISRUPTION_FORECAST_DT_STD} s"
    )
    print(
        "Durations:          "
        f"warm-up {WARMUP_DURATION} s, main {SIMULATION_DURATION} s, "
        f"cool-down {COOLDOWN_DURATION} s"
    )
    print(f"Total tasks:        {len(tasks)}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run one experiment arm locally.")
    parser.add_argument("--processes", type=int, default=None,
                        help="Worker processes (default depends on MAP_NAME).")
    parser.add_argument("--output-dir", default=None,
                        help=f"Output root (default {DEFAULT_OUTPUT_ROOT}).")
    parser.add_argument("--regenerate-disruptions", action="store_true",
                        help="Regenerate the disruption-series CSVs (overwrites them).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the resolved config and task count, run nothing.")
    parser.add_argument("--save-pickle", action="store_true",
                        help="Also pickle each run's Statistic object (large; opt-in).")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print("Ridepooling Simulator - Parallel version")
    series_specs = prepare_disruption_series(
        regenerate=args.regenerate_disruptions, verbose=True)
    tasks = build_tasks(series_specs, out_root=args.output_dir,
                        save_pickle=args.save_pickle)
    print_arm_summary(tasks, series_specs)
    if args.dry_run:
        print(json.dumps(simulator_config_resolved(), indent=2, sort_keys=True))
        print("Dry run complete. No simulations were executed.")
        return

    num_processes = args.processes or _default_processes()
    num_processes = max(1, min(num_processes, len(tasks)))
    out_dir = arm_dir(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(out_dir / "manifest.json", extra={
        "runner": "main_parallel.py",
        "total_tasks": len(tasks),
        "processes": num_processes,
    })

    run_parallel_simulations(tasks, num_processes=num_processes)
    runs_csv = merge_run_summaries(out_dir)
    print(f"Wrote run outputs under {out_dir} and {runs_csv}")

    with _quiet_simulator_output():
        _clear_loaded_simulator_caches()
    gc.collect()


def simulator_config_resolved():
    from src.simulator.run_spec import resolved_spec
    return resolved_spec()


if __name__ == "__main__":
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        # 如果已经设置过，忽略错误
        pass

    # 运行主程序
    main()
