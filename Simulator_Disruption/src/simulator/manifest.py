"""Job manifest.

``manifest.json`` records what a job ran: the resolved run spec (every
spec-able key with its value, so the manifest can be fed back as a spec via
``SIM_RUN_SPEC``), every upper-case JSON-serialisable constant of the config
module, the git commit, interpreter and package versions, and the PBS job id.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path

import src.simulator.config as simulator_config
from src.simulator import run_spec

REPO_ROOT = run_spec.REPO_ROOT
MANIFEST_VERSION = 1


def _jsonable(value):
    if isinstance(value, (bool, int, float, str)) or value is None:
        return True
    if isinstance(value, (list, tuple)):
        return all(_jsonable(v) for v in value)
    return False


def resolved_config() -> dict:
    out = {}
    for name in sorted(vars(simulator_config)):
        if not name.isupper() or name.startswith("_"):
            continue
        value = getattr(simulator_config, name)
        if _jsonable(value):
            out[name] = list(value) if isinstance(value, tuple) else value
    return out


def _git(*args):
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args],
            capture_output=True, text=True, timeout=20, check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def git_info() -> dict:
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": (bool(status) if status is not None else None),
    }


def package_versions() -> dict:
    versions = {"python": platform.python_version()}
    for module_name in ("numpy", "pandas", "gurobipy"):
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", None)
            if module_name == "gurobipy":
                try:
                    versions["gurobi"] = ".".join(map(str, module.gurobi.version()))
                except Exception:
                    pass
        except Exception:
            versions[module_name] = None
    return versions


def gurobi_params() -> dict:
    """Gurobi parameters in effect: default-environment values (after any
    gp.setParam by the runner) and those set per model by the code."""
    out = {}
    try:
        import gurobipy as gp
        m = gp.Model("manifest_probe")
        out["version"] = ".".join(map(str, gp.gurobi.version()))
        out["default_env"] = {p: m.getParamInfo(p)[2] for p in (
            "Threads", "TimeLimit", "MIPGap", "OutputFlag", "LogToConsole",
            "MultiObjPre", "IntFeasTol")}
        m.dispose()
    except Exception as exc:  # no licence / gurobipy
        out["error"] = str(exc)
    try:
        from src.rebalancer.wave_balance import MODEL_PARAMS
        out["dp_ob_models"] = dict(MODEL_PARAMS)
    except Exception as exc:
        out["dp_ob_models_error"] = str(exc)
    out["dispatcher_model"] = {"TimeLimit": 60, "MIPGap": 0, "MIPFocus": 2,
                               "IntFeasTol": 1e-6, "PoolGap": 0,
                               "global OutputFlag": 0,
                               "source": "src/dispatcher/ilp_assign.py"}
    return out


def build_manifest(extra: dict | None = None) -> dict:
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "arm_id": simulator_config.ARM_ID,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "spec_source": str(run_spec.SPEC_PATH) if run_spec.SPEC_PATH else None,
        "spec_as_given": run_spec.SPEC,
        "resolved_spec": run_spec.resolved_spec(),
        "config": resolved_config(),
        "git": git_info(),
        "versions": package_versions(),
        "pbs_job_id": os.environ.get("PBS_JOBID"),
        "gurobi_params": gurobi_params(),
        "host": socket.gethostname(),
        "argv": sys.argv,
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(path, extra: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(build_manifest(extra), indent=2, sort_keys=True))
    os.replace(tmp, path)
    return path
