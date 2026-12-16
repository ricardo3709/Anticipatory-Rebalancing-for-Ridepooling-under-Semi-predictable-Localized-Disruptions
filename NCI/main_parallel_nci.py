#!/usr/bin/env python3
"""NCI/Gadi entry point for the disruption simulator parallel sweep.

This wrapper keeps the experiment logic in ``Simulator_Disruption/main_parallel.py``
and adds the pieces that are useful on Gadi: PBS CPU detection, deterministic
task grouping, stricter input checks, and partial-output naming.

The experiment arm is defined by the run spec named by SIM_RUN_SPEC:

    SIM_RUN_SPEC=experiments/<arm>.json python3 NCI/main_parallel_nci.py --dry-run
    qsub -v SIM_RUN_SPEC=experiments/<arm>.json NCI/run_disruption_parallel_sr.pbs

A relative SIM_RUN_SPEC is resolved against the directory the job starts in
(the repository root under PBS) before this script changes directory.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path


THREAD_ENV_DEFAULTS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "NCI_GUROBI_THREADS": "1",
}


def _set_thread_env_defaults() -> None:
    for name, value in THREAD_ENV_DEFAULTS.items():
        os.environ.setdefault(name, value)


_set_thread_env_defaults()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIMULATOR_ROOT = PROJECT_ROOT / "Simulator_Disruption"

if not SIMULATOR_ROOT.is_dir():
    raise RuntimeError(f"Cannot find simulator root: {SIMULATOR_ROOT}")

for path in (str(SIMULATOR_ROOT), str(PROJECT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

# Resolve the run spec before changing directory; spawned workers inherit the
# absolute path through the environment.
if os.environ.get("SIM_RUN_SPEC", "").strip():
    _spec_path = Path(os.environ["SIM_RUN_SPEC"].strip()).expanduser()
    if not _spec_path.is_absolute():
        for _base in (Path.cwd(), PROJECT_ROOT):
            if (_base / _spec_path).is_file():
                _spec_path = _base / _spec_path
                break
    os.environ["SIM_RUN_SPEC"] = str(_spec_path.resolve())

os.chdir(SIMULATOR_ROOT)


def count_tasks() -> int:
    """Number of runs of the arm in SIM_RUN_SPEC, without loading the network.

    Same product as main_parallel.build_tasks: phi x fleet x series x repeat
    (series filtered by DISRUPTION_SERIES_IDS).
    """
    import src.simulator.config as cfg
    from disruption_generation import get_disruption_series_specs
    specs = get_disruption_series_specs(num_series=cfg.NUM_DISRUPTION_SERIES)
    if cfg.DISRUPTION_SERIES_IDS is not None:
        wanted = {int(i) for i in cfg.DISRUPTION_SERIES_IDS}
        specs = [s for s in specs if s["series_id"] in wanted]
    return (len(cfg.SURGE_EPSILON_LIST) * len(cfg.FLEET_SIZE_LIST)
            * len(specs) * int(cfg.REPEAT_SIMULATION))


if __name__ == "__main__" and "--count-tasks" in sys.argv[1:]:
    # Printed alone on stdout (NCI/submit_block.sh reads it).
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        _n = count_tasks()
    print(_n)
    sys.exit(0)

import main_parallel as local_parallel  # noqa: E402
import src.simulator.config as simulator_config  # noqa: E402
from src.simulator.manifest import write_manifest  # noqa: E402
from src.simulator.run_output import merge_run_summaries  # noqa: E402


def _env_int(name: str, default: int | None = None) -> int | None:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer") from exc


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _patch_config_path(attr_name: str, candidates: list[Path]) -> None:
    current = Path(str(getattr(simulator_config, attr_name, "")))
    if current.exists():
        return

    for candidate in candidates:
        if candidate.exists():
            setattr(simulator_config, attr_name, str(candidate))
            if hasattr(local_parallel, attr_name):
                setattr(local_parallel, attr_name, str(candidate))
            print(
                f"[NCI] Patched {attr_name}: {current} -> {candidate}",
                flush=True,
            )
            return


def _fix_known_case_sensitive_paths() -> None:
    """Patch paths that work on macOS but may fail on Linux due to case."""
    root = Path(simulator_config.ROOT_PATH)

    if simulator_config.MAP_NAME == "Utrecht":
        _patch_config_path(
            "PATH_NODES",
            [
                root / "Utrecht" / "Utrecht_Nodes_Zone.pickle",
                root / "Utrecht" / "Utrecht_Nodes_ZONE.pickle",
                root / "Utrecht" / "Utrecht_Nodes_NEW.pickle",
            ],
        )


# Creating gurobipy's default environment takes a token from the licence
# server, which refuses connections when a few thousand workers start at the
# same moment. A worker that gives up would later connect with Gurobi's own
# defaults (Threads = 0, all cores), so the connection is retried here and
# checked again before every run.
GUROBI_CONNECT_ATTEMPTS = 30
GUROBI_CONNECT_PAUSE_S = (5.0, 30.0)


def _configure_gurobi(strict: bool, attempts: int = 1) -> bool:
    """Set the default-environment parameters; True if they are in effect."""
    threads = int(os.environ.get("NCI_GUROBI_THREADS", "1"))
    try:
        import gurobipy as gp
    except ImportError as exc:
        if strict:
            raise RuntimeError(
                "gurobipy is required by the dispatcher/rebalancer ILPs. "
                "Load a Gurobi module or activate a Python environment that "
                "contains gurobipy before running this job."
            ) from exc
        print("[NCI] gurobipy not imported during worker setup.", flush=True)
        return False

    import random
    pause = random.Random()          # own generator: the simulation seeds are untouched
    last_exc = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            gp.setParam("Threads", threads)
            gp.setParam("LogToConsole", 0)
            gp.setParam("OutputFlag", 0)
            if attempt > 1:
                print(f"[NCI] gurobipy configured on attempt {attempt}.", flush=True)
            return True
        except Exception as exc:
            last_exc = exc
            if attempt < attempts:
                time.sleep(pause.uniform(*GUROBI_CONNECT_PAUSE_S))
    if strict:
        raise RuntimeError(f"Could not configure gurobipy: {last_exc}") from last_exc
    print(f"[NCI] Could not configure gurobipy: {last_exc}", flush=True)
    return False


def _prepare_worker_environment() -> None:
    _set_thread_env_defaults()
    _fix_known_case_sensitive_paths()
    # Not strict: an exception in a pool initializer makes the pool respawn
    # the worker forever. _run_single_task checks again and fails the job.
    _configure_gurobi(strict=False, attempts=GUROBI_CONNECT_ATTEMPTS)


def _important_input_paths() -> list[tuple[str, Path]]:
    matrix_attrs = [
        "PATH_ALL_PATH_MATRIX_MEMMAP",
        "PATH_ALL_PATH_TIME_MATRIX_MEMMAP",
        "PATH_ALL_PATH_DISTANCE_MATRIX_MEMMAP",
        "PATH_NODE_ADJ_MATRIX_MEMMAP",
    ]

    attrs = matrix_attrs + [
        "PATH_NODES",
        "PATH_NODE_HIERARCHY",
        "PATH_MEETING_POINTS",
    ]

    return [
        (attr, Path(str(getattr(simulator_config, attr))))
        for attr in attrs
        if hasattr(simulator_config, attr)
    ]


def _check_input_paths() -> None:
    missing = [
        (attr, path)
        for attr, path in _important_input_paths()
        if not path.exists()
    ]
    if missing:
        lines = "\n".join(f"  - {attr}: {path}" for attr, path in missing)
        raise FileNotFoundError(
            "Required simulator input files are missing. On Gadi this is often "
            f"a path/case-sensitivity issue.\n{lines}"
        )


def _check_runtime_imports() -> None:
    for module_name in ("numpy", "pandas", "gurobipy"):
        try:
            __import__(module_name)
        except ImportError as exc:
            raise RuntimeError(
                f"Required Python package is not available: {module_name}"
            ) from exc
    _configure_gurobi(strict=True)


def _ensure_disruption_series(regenerate: bool) -> list[dict]:
    """Disruption series of this arm; read only unless --regenerate-disruptions."""
    return local_parallel.prepare_disruption_series(
        regenerate=regenerate, verbose=True
    )


def _build_tasks(disruption_series_specs: list[dict], output_root: Path,
                 save_pickle: bool = False) -> list[dict]:
    return local_parallel.build_tasks(
        disruption_series_specs, out_root=output_root, save_pickle=save_pickle
    )


def _select_task_group(
    tasks: list[dict],
    group_index: int,
    group_count: int,
) -> list[dict]:
    if group_count <= 0:
        raise ValueError("task group count must be positive")
    if group_index < 0 or group_index >= group_count:
        raise ValueError(
            f"task group index must be in [0, {group_count - 1}], got {group_index}"
        )

    selected = [
        task
        for task_position, task in enumerate(tasks)
        if task_position % group_count == group_index
    ]
    if not selected:
        raise ValueError(
            f"task group {group_index}/{group_count} is empty for {len(tasks)} tasks"
        )
    return selected


def _part_suffix(group_index: int, group_count: int) -> str:
    if group_count == 1:
        return ""
    return f"_part{group_index + 1:03d}of{group_count:03d}"


def _output_root(args: argparse.Namespace) -> Path:
    return Path(args.output_dir).resolve() if args.output_dir else (
        local_parallel.DEFAULT_OUTPUT_ROOT
    )


def _merge_part_outputs(args: argparse.Namespace) -> None:
    """Concatenate the run_summary.json files of this arm into runs.csv."""
    arm_dir = local_parallel.arm_dir(_output_root(args))
    runs_csv = merge_run_summaries(arm_dir)
    print(f"[NCI] Merged run summaries -> {runs_csv}")


def _run_single_task(task: dict) -> tuple[int, object]:
    # No run starts in a worker whose Gurobi thread setting is not in effect.
    _configure_gurobi(strict=True, attempts=GUROBI_CONNECT_ATTEMPTS)
    return local_parallel.run_single_simulation(task)


def _run_tasks(tasks: list[dict], processes: int) -> list[tuple[int, dict]]:
    # One run per worker process (maxtasksperchild=1), so the peak RSS in each
    # run_summary.json is that run's own.
    return local_parallel.run_parallel_simulations(
        tasks,
        num_processes=processes,
        initializer=_prepare_worker_environment,
        log_prefix="[NCI] ",
        maxtasksperchild=1,
        task_function=_run_single_task,
    )


def _drop_completed(tasks: list[dict]) -> list[dict]:
    """Resumable arms: skip runs whose run_summary.json is complete.

    A run directory without a complete summary (a walltime kill or a crash)
    is removed and the run is done again. Called after the task group is
    selected, so group membership does not depend on what is done.
    """
    remaining = []
    for task in tasks:
        state = local_parallel.run_state(task)
        if state == "complete":
            print(f"[NCI] skipped (complete): {local_parallel.run_dir_name(task)}", flush=True)
            continue
        if state == "partial":
            local_parallel.clean_partial_run(task)
            print(f"[NCI] cleaned partial run: {local_parallel.run_dir_name(task)}", flush=True)
        remaining.append(task)
    return remaining


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the disruption simulator parallel sweep on NCI/Gadi."
    )
    parser.add_argument(
        "--processes",
        type=_positive_int,
        default=_env_int("PBS_NCPUS", os.cpu_count() or 1),
        help="Worker processes to use. Defaults to PBS_NCPUS.",
    )
    parser.add_argument(
        "--task-group-index",
        type=_nonnegative_int,
        default=_env_int("NCI_TASK_GROUP_INDEX", 0),
        help="Zero-based task group index for manually split runs.",
    )
    parser.add_argument(
        "--task-group-count",
        type=_positive_int,
        default=_env_int("NCI_TASK_GROUP_COUNT", 1),
        help="Number of manual task groups.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("NCI_OUTPUT_DIR"),
        help="Output root; results go to <output-dir>/<ARM_ID>/. "
             "Defaults to Simulator_Disruption/runs.",
    )
    parser.add_argument(
        "--regenerate-disruptions",
        action="store_true",
        help="Regenerate (overwrite) the disruption CSVs. Without this flag "
             "they are only read, and a missing file is an error.",
    )
    parser.add_argument(
        "--skip-import-check",
        action="store_true",
        help="Skip strict runtime import checks before starting workers.",
    )
    parser.add_argument(
        "--save-pickle",
        action="store_true",
        help="Also pickle each run's Statistic object (large; opt-in for the "
             "few representative runs that snapshot/schedule figures need).",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print '<complete> <total>' runs of the arm under the output "
             "root (complete = run_summary.json with wall_time_s); run nothing.",
    )
    parser.add_argument(
        "--count-tasks",
        action="store_true",
        help="Print only the number of runs of the arm (handled before the "
             "simulator is imported).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved config and task count without running simulations.",
    )
    parser.add_argument(
        "--merge-parts",
        "--merge",
        dest="merge_parts",
        action="store_true",
        help="Concatenate the run_summary.json files of this arm into runs.csv "
             "(run once after all part jobs have finished).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.merge_parts:
        _merge_part_outputs(args)
        return

    if args.status:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            tasks = _build_tasks(_ensure_disruption_series(regenerate=False), _output_root(args))
        done = sum(1 for t in tasks if local_parallel.run_state(t) == "complete")
        print(f"{done} {len(tasks)}")
        return

    _prepare_worker_environment()
    _check_input_paths()

    output_root = _output_root(args)
    disruption_specs = _ensure_disruption_series(
        regenerate=args.regenerate_disruptions
    )
    tasks = _build_tasks(disruption_specs, output_root,
                         save_pickle=args.save_pickle)
    selected_tasks = _select_task_group(
        tasks, args.task_group_index, args.task_group_count
    )
    n_selected = len(selected_tasks)
    if not args.dry_run:
        selected_tasks = _drop_completed(selected_tasks)

    pbs_ncpus = _env_int("PBS_NCPUS")
    processes = args.processes
    if pbs_ncpus is not None and processes > pbs_ncpus:
        print(
            f"[NCI] Requested processes ({processes}) exceed PBS_NCPUS "
            f"({pbs_ncpus}); capping to PBS_NCPUS.",
            flush=True,
        )
        processes = pbs_ncpus
    processes = max(1, min(processes, len(selected_tasks)))

    arm_dir = local_parallel.arm_dir(output_root)
    suffix = _part_suffix(args.task_group_index, args.task_group_count)
    manifest_path = arm_dir / f"manifest{suffix}.json"

    print("=" * 72)
    print("[NCI] Ridepooling disruption simulation")
    print(f"[NCI] Project root:     {PROJECT_ROOT}")
    print(f"[NCI] Simulator root:   {SIMULATOR_ROOT}")
    local_parallel.print_arm_summary(tasks, disruption_specs)
    print(
        f"[NCI] Selected group:   {args.task_group_index + 1}/"
        f"{args.task_group_count} ({n_selected} tasks, "
        f"{len(selected_tasks)} still to run)"
    )
    print(f"[NCI] Worker processes: {processes}")
    print(f"[NCI] Arm directory:    {arm_dir}")
    print("=" * 72, flush=True)

    if args.dry_run:
        print("[NCI] Resolved run spec:")
        print(json.dumps(local_parallel.simulator_config_resolved(),
                         indent=2, sort_keys=True))
        print(f"[NCI] Total tasks: {len(tasks)}; selected: {len(selected_tasks)}")
        print("[NCI] Dry run complete. No simulations were executed.")
        return

    if not selected_tasks:
        print("[NCI] Every run of this group is already complete.", flush=True)
        if args.task_group_count == 1:
            print(f"[NCI] Wrote {merge_run_summaries(arm_dir)}")
        return

    if not args.skip_import_check:
        _check_runtime_imports()

    arm_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(manifest_path, extra={
        "runner": "NCI/main_parallel_nci.py",
        "total_tasks": len(tasks),
        "selected_tasks": len(selected_tasks),
        "processes": processes,
        "task_group_index": args.task_group_index,
        "task_group_count": args.task_group_count,
        "pbs_ncpus": os.environ.get("PBS_NCPUS"),
    })
    print(f"[NCI] Wrote manifest:          {manifest_path}", flush=True)

    results = _run_tasks(selected_tasks, processes)
    print(f"[NCI] Wrote {len(results)} run directories under {arm_dir}")
    if args.task_group_count == 1:
        runs_csv = merge_run_summaries(arm_dir)
        print(f"[NCI] Wrote {runs_csv}")
    else:
        print("[NCI] Split job: run with --merge once all parts have finished.")

    del results
    gc.collect()


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
