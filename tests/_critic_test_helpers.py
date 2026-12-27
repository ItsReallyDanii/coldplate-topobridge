"""Shared test utilities for EXPERIMENTAL_SANDBOX critic test suites."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]

_EXPERIMENT_LOCAL_NAMES = (
    "run_demo",
    "run_robustness",
    "generate_fields",
    "generate_stack",
    "extract_descriptors",
)


def load_experiment_module(experiment_dir_name: str, module_name: str) -> ModuleType:
    """Import an experiment-local module with cross-experiment isolation.

    Flushes any ``sys.modules`` entries for bare experiment-local names that
    belong to a different experiment directory so identically named modules
    (``run_demo``, ``extract_descriptors``) never shadow one another across
    pytest collection orders, while preserving class identity when loading
    multiple modules from the same experiment directory.
    """
    experiment_root = (REPO_ROOT / "experiments" / experiment_dir_name).resolve()

    for local_name in _EXPERIMENT_LOCAL_NAMES:
        existing = sys.modules.get(local_name)
        if existing is None:
            continue
        existing_file = getattr(existing, "__file__", None)
        if (
            existing_file is None
            or Path(existing_file).resolve().parent != experiment_root
        ):
            sys.modules.pop(local_name, None)

    exp_str = str(experiment_root)
    if exp_str in sys.path:
        sys.path.remove(exp_str)
    sys.path.insert(0, exp_str)

    return importlib.import_module(module_name)


def load_json(path: Path):
    """Read and parse a UTF-8 JSON file."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
