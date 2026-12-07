"""Run the RAG benchmark (chat models from ``tests/test_benchmark.py``) through deepeval.

deepeval only writes its run file when run through ``deepeval test run``, so this wraps that
command. ``--family`` limits the run to one provider's models (via ``EVAL_FAMILY``, read by the
test file). ``--model`` narrows that to one model of the family (via ``EVAL_MODEL``). Other
arguments are passed on to deepeval.

With the default ``all``, each family runs as its own process, in parallel. Each family writes its
run file to ``<reports>/<family>/`` and its HTML report to ``docs/<family>/``. All families use the
same questions (see ``QUESTION_SEED`` in the test file).

deepeval keeps its state (``.deepeval/``) in the working directory, and parallel processes sharing
one directory corrupt each other's run data. So each family runs from its own working directory,
``.benchmark_runs/<family>/``, which holds symlinks to the shared project files.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from grupo_mexico_evals.agent import build_vector_store
from grupo_mexico_evals.report import RESULTS_DIR

BENCHMARK_FILE = "tests/test_benchmark.py"
FAMILIES = ("all", "openai", "claude", "gemini")
PARALLEL_FAMILIES = ("openai", "claude", "gemini")
WORK_ROOT = Path(".benchmark_runs")  # git-ignored
# Project files and folders each family's working directory links to. The vector store is shared,
# so it is built once (in ``main``) and every family reads the same index.
SHARED_PATHS = ("data", "tests", "pyproject.toml", ".env", ".vector_db", "docs")


def family_workdir(family: str, project: Path) -> Path:
    """The family's working directory, with symlinks to the shared project paths."""
    work = project / WORK_ROOT / family
    work.mkdir(parents=True, exist_ok=True)
    for name in SHARED_PATHS:
        link = work / name
        if link.is_symlink() or link.exists():
            continue
        target = project / name
        if name in ("docs", ".vector_db"):
            target.mkdir(exist_ok=True)  # create the target so the link is never dangling
        if target.exists():
            os.symlink(target, link, target_is_directory=target.is_dir())
    return work


def family_env(family: str, model: str | None, results_root: Path) -> dict[str, str]:
    """Environment for one deepeval process: its own results folder and family/model selection."""
    env = dict(os.environ)
    env["DEEPEVAL_RESULTS_FOLDER"] = str(results_root / family)
    env["EVAL_FAMILY"] = family
    env["EVAL_MODEL"] = model or ""
    return env


def deepeval_cmd(deepeval_args: list[str]) -> list[str]:
    return ["deepeval", "test", "run", BENCHMARK_FILE, "-m", "eval", *deepeval_args]


def run_family(
    family: str, model: str | None, deepeval_args: list[str], project: Path, results_root: Path
) -> subprocess.Popen:
    """Start deepeval for one family from its own working directory."""
    return subprocess.Popen(
        deepeval_cmd(deepeval_args),
        env=family_env(family, model, results_root),
        cwd=family_workdir(family, project),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the RAG benchmark; extra arguments go to deepeval."
    )
    parser.add_argument(
        "-f",
        "--family",
        choices=FAMILIES,
        default="all",
        help="model family to run; 'all' runs the families in parallel (default: %(default)s)",
    )
    parser.add_argument(
        "-m",
        "--model",
        help="one model of the family, e.g. claude-opus-5-5 (needs -f)",
    )
    args, deepeval_args = parser.parse_known_args(argv)
    if args.model and args.family == "all":
        parser.error("--model needs a family: pass -f openai, claude or gemini")

    project = Path.cwd()
    # absolute, because each family's process runs from another directory
    results_root = (project / os.environ.get("DEEPEVAL_RESULTS_FOLDER", str(RESULTS_DIR))).resolve()
    if args.family != "all":
        proc = run_family(args.family, args.model, deepeval_args, project, results_root)
        return proc.wait()

    # Index once here. Parallel children that all found the store empty would each index it,
    # paying the embeddings three times and writing to the same Chroma store at once.
    build_vector_store()

    procs = {
        family: run_family(family, None, deepeval_args, project, results_root)
        for family in PARALLEL_FAMILIES
    }
    codes = {family: proc.wait() for family, proc in procs.items()}
    for family, code in codes.items():
        print(f"{family}: exit code {code}, reports in {results_root / family}")
    return max(codes.values())


def cli() -> None:
    """Entry point for the ``rag-benchmark`` command."""
    sys.exit(main(sys.argv[1:]))


if __name__ == "__main__":
    cli()
