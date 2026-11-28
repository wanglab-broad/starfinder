"""Snakemake subprocesses for the workflow's engine tests: real runs of ``workflow/Snakefile`` with one configuration.

Snakemake 9 comes from the ``workflow`` dependency group, beside the interpreter; ``_snakemake`` skips with the reason
"Snakemake not installed" where it is absent. Each Snakemake process runs with one numerical thread and the
``starfinder`` command of this environment first on PATH. ``TRIGGERS`` are the rerun triggers of the engine record's
profile setting, and ``downstream`` the tasks of a manifest that need given tasks, transitively.

Snakemake writes its runtime source cache under ``XDG_CACHE_HOME``, ``~/.cache`` by default (``snakemake/workflow.py``,
``Workflow.source_cache_path``, line 361: ``get_appdirs().user_cache_dir`` joined with ``snakemake/source-cache``, in
Snakemake 9.27.1). ``cache_home`` gives the Snakemake processes of a session one folder under the temporary root
for it (W-932).
"""
from __future__ import annotations

import atexit
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from starfinder._execution import THREAD_VARIABLES

from .workflow_fixture import ROOT

SNAKEFILE = ROOT / "workflow" / "Snakefile"
TRIGGERS = ["--rerun-triggers", "mtime", "params", "input"]


def _snakemake():
    executable = Path(sys.executable).with_name("snakemake")
    if importlib.util.find_spec("snakemake") is None or not executable.is_file():
        pytest.skip("Snakemake not installed")
    return executable


_CACHE = []


def cache_home():
    """The ``XDG_CACHE_HOME`` of the session's Snakemake processes: one folder under the temporary root (``TMPDIR``),
    made on first use by each process (each pytest-xdist worker has its own) and removed when it exits."""
    if not _CACHE:
        _CACHE.append(tempfile.mkdtemp(prefix="snakemake-cache-"))
        atexit.register(shutil.rmtree, _CACHE[0], ignore_errors=True)
    return _CACHE[0]


def snakemake(work, config, *arguments):
    """Run Snakemake on ``workflow/Snakefile`` with one configuration file; return the completed process."""
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **dict.fromkeys(THREAD_VARIABLES, "1"),
                       ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="1", XDG_CACHE_HOME=cache_home())
    environment["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), environment.get("PATH", "")])
    command = [str(_snakemake()), "-s", str(SNAKEFILE), "--directory", str(Path(work) / "snakemake"), "--cores", "1",
               "--nocolor", "--printshellcmds", "--configfile", str(config), *arguments]
    return subprocess.run(command, capture_output=True, text=True, env=environment)


def downstream(plan, tasks):
    """``tasks`` and every task that needs one of them, transitively (the manifest's order respects needs)."""
    found = set(tasks)
    for task in plan["tasks"]:
        if found.intersection(task["needs"]):
            found.add(task["id"])
    return found
