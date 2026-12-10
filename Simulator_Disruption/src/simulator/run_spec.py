"""Run-spec loader.

An experiment arm is described by one JSON file whose keys override the
defaults in ``src/simulator/config.py``.  The file is named by the environment
variable ``SIM_RUN_SPEC`` and read once, at import time.  Without the variable
the spec is empty and every constant keeps its default.

``config.py`` wraps each experiment-relevant constant as
``X = spec_get("X", <default>)``.  Every key read this way is recorded with
its resolved value, so ``resolved_spec()`` returns a complete spec that
reproduces the run (it is stored in ``manifest.json``).  After ``config.py``
has defined all constants it calls ``check_all_keys_consumed()``, which fails
on any spec key that no constant reads (typically a typo), instead of silently
running the default.

A ``manifest.json`` written by the runner can be fed back as a spec: if the
file has a top-level ``"resolved_spec"`` object, that object is the spec.

Relative paths in ``SIM_RUN_SPEC`` are resolved against the current working
directory, then against the repository root; the absolute path is written back
to the environment so that spawned worker processes read the same file even
after a ``chdir``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ENV_VAR = "SIM_RUN_SPEC"
REPO_ROOT = Path(__file__).resolve().parents[3]

# Keys that document a spec but do not configure anything.
_COMMENT_KEYS = {"DESCRIPTION", "NOTES"}


def _resolve_spec_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [Path.cwd() / path, REPO_ROOT / path,
                      REPO_ROOT / "Simulator_Disruption" / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"{ENV_VAR}={raw!r} does not name a file (tried: "
        + ", ".join(str(c) for c in candidates) + ")"
    )


def _load() -> tuple[dict, Path | None]:
    raw = os.environ.get(ENV_VAR, "").strip()
    if not raw:
        return {}, None
    path = _resolve_spec_path(raw)
    os.environ[ENV_VAR] = str(path)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"run spec {path} must contain a JSON object")
    if isinstance(data.get("resolved_spec"), dict):  # a manifest fed back
        data = dict(data["resolved_spec"])
    return data, path


SPEC, SPEC_PATH = _load()
_RESOLVED: dict = {}


def spec_get(key: str, default):
    """Return the spec value for ``key`` or ``default``; record the result."""
    value = SPEC[key] if key in SPEC else default
    if isinstance(value, tuple):
        value = list(value)
    _RESOLVED[key] = value
    return value


def resolved_spec() -> dict:
    """Every spec-able key with the value this process resolved for it."""
    return dict(_RESOLVED)


def check_all_keys_consumed() -> None:
    unknown = sorted(
        key for key in SPEC
        if key not in _RESOLVED
        and key not in _COMMENT_KEYS
        and not key.startswith("_")
    )
    if unknown:
        raise KeyError(
            f"run spec {SPEC_PATH} has keys that no config constant reads: "
            f"{unknown}. Fix the spelling or add the key to config.py."
        )
