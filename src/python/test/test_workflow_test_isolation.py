"""W-932: a test's processes write inside the test's temporary root, not into the home directory or the checkout.

Snakemake writes its runtime source cache under ``XDG_CACHE_HOME`` (``~/.cache`` by default), and a git command takes git's
transient ``index.lock`` in the checkout's ``.git`` unless ``GIT_OPTIONAL_LOCKS=0`` reaches it. A test's child that
clears or replaces the environment (the stand-in container runtimes of the SGE and UGER tests) drops that variable, so
the stand-ins set it themselves. Both checks here are routine: a dry run of a small workflow, and a ``git status`` of a
scratch repository.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

import pytest

from .test_workflow_nextflow_sge import APPTAINER as SGE_APPTAINER
from .test_workflow_uger_profile import APPTAINER as UGER_APPTAINER
from . import workflow_snakemake
from .workflow_snakemake import _snakemake, snakemake

pytestmark = [pytest.mark.workflow, pytest.mark.contract]


def test_a_snakemake_run_writes_nothing_under_the_home_directory(tmp_path, monkeypatch):
    """With ``HOME`` an empty folder and no ``XDG_CACHE_HOME`` of the caller's, a Snakemake dry run leaves the folder
    empty: the helper that starts every engine test's Snakemake points its source cache under the temporary root. The
    workflow is a small one with an included file, as ``workflow/Snakefile`` includes ``rules/tasks.smk``, because the
    cache holds the workflow's source files; Snakemake's start-up alone takes seconds on the real one."""
    _snakemake()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(workflow_snakemake, "SNAKEFILE", tmp_path / "Snakefile")
    (tmp_path / "Snakefile").write_text('include: "rules.smk"\n')
    (tmp_path / "rules.smk").write_text('rule make:\n    output: "result.txt"\n    shell: "touch {output}"\n')
    (tmp_path / "config.yaml").write_text("{}\n")
    done = snakemake(tmp_path, tmp_path / "config.yaml", "--dry-run", "result.txt")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Job stats" in done.stdout and "make" in done.stdout
    assert sorted(str(p.relative_to(home)) for p in home.rglob("*")) == []


def git(folder, *arguments):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-C", str(folder), *arguments],
                          capture_output=True, text=True, check=True).stdout


def stale_repository(folder):
    """A repository whose one tracked file has the committed content and a newer modification time: a ``git status``
    refreshes the index entry and, unless ``GIT_OPTIONAL_LOCKS=0`` is set, takes ``index.lock`` to write it back."""
    folder.mkdir()
    git(folder, "init", "-q")
    (folder / "file.txt").write_text("content\n")
    git(folder, "add", "file.txt")
    git(folder, "commit", "-q", "-m", "one")
    stat = (folder / "file.txt").stat()
    os.utime(folder / "file.txt", ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    return folder / ".git" / "index"


def sge_run(tools, command):
    """The SGE test's stand-in ``apptainer``: ``exec`` with one ``--env`` pair, an image, and the command."""
    return [str(tools / "apptainer"), "exec", "--env", "STAND_IN=1", "image.sif", *command]


def uger_run(tools, command):
    """The UGER test's stand-in ``apptainer`` with the caches it requires, which must exist before it runs."""
    scratch = tools / "scratch"
    for name in ("cache", "matplotlib", "numba"):
        (scratch / name).mkdir(parents=True, exist_ok=True)
    return [sys.executable, str(tools / "apptainer"), "exec", "--cleanenv", "--bind", "/stanley,/local/scratch",
            "--env", f"XDG_CACHE_HOME={scratch / 'cache'}", "--env", f"MPLCONFIGDIR={scratch / 'matplotlib'}",
            "--env", f"NUMBA_CACHE_DIR={scratch / 'numba'}", "--env", f"TMPDIR={scratch}", "image.sif", *command]


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not on PATH")
@pytest.mark.parametrize("script,run", [(SGE_APPTAINER, sge_run), (UGER_APPTAINER, uger_run)], ids=["sge", "uger"])
def test_a_git_command_in_a_stand_in_container_takes_no_index_lock(tmp_path, monkeypatch, script, run):
    """The stand-in starts its command with a replaced environment. The records' revision lookup (``git status`` of the
    checkout) runs in it, so the variable must be set there: the index of a repository with a stale entry stays as it was."""
    monkeypatch.delenv("GIT_OPTIONAL_LOCKS", raising=False)
    index = stale_repository(tmp_path / "repo")
    before = index.read_bytes()
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "apptainer").write_text(script)
    (tools / "apptainer").chmod(0o755)
    env = dict(os.environ, CALLS=str(tmp_path / "calls.json"), TMPDIR=str(tools / "scratch"),
               APPTAINERENV_NXF_TASK_WORKDIR=str(tmp_path / "task"))
    done = subprocess.run(run(tools, ["git", "-C", str(tmp_path / "repo"), "status", "--porcelain"]), env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout == ""
    assert index.read_bytes() == before
    assert not index.with_name("index.lock").exists()
