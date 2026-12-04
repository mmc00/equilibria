"""The PreToolUse hook that blocks a Pyomo run of a slow dataset (ADR-0014):
JSON in, exit code out."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HOOK = ROOT / "scripts" / "dev" / "claude_hooks" / "block_slow_pyomo_run.py"
ALLOW = "EQUILIBRIA_ALLOW_LARGE_PYOMO"


def _run(payload: object, **env: str) -> subprocess.CompletedProcess[str]:
    full = {k: v for k, v in os.environ.items() if k != ALLOW}
    full.update(env)
    stdin = payload if isinstance(payload, str) else json.dumps(payload)
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=stdin,
        capture_output=True,
        text=True,
        env=full,
        check=False,
    )


def _bash(command: str) -> dict[str, object]:
    return {
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": command},
    }


BLOCKED = [
    "uv run python scripts/gtap/phase_times.py gtap7_20x41",
    "uv run python scripts/gtap/perf_budget_20x41.py",
    "/opt/homebrew/envs/eq-mumps/bin/python scripts/gtap/perf_budget_20x41.py",
    "cd /work/x && EQUILIBRIA_GTAP_SOLVE_NLP=1 uv run python run.py --dataset gtap6_20x41",
    "caffeinate -i uv run python scripts/gtap/phase_times.py gtap7_20x41",
    "timeout 900 python -m pytest -k 20x41",
    "git status; python3 seed_and_solve.py gtap7_20x41",
    "uv run python - <<'EOF'\nfrom equilibria.gtap import run\nrun('gtap7_20x41')\nEOF",
]

ALLOWED = [
    # family (JAX) runs are never blocked
    "uv run pytest tests/family/test_family_e2e_gate.py -k 20x41",
    "EQUILIBRIA_FAMILY_PYTHON=/opt/py scripts/dev/pre_push_family.sh gtap7_20x41",
    'uv run python -c "GTAP(backend=\\"family\\")" gtap7_20x41',
    "uv run python run.py --backend jax gtap7_20x41",
    # the allow key
    "EQUILIBRIA_ALLOW_LARGE_PYOMO=1 uv run python scripts/gtap/perf_budget_20x41.py",
    "export EQUILIBRIA_ALLOW_LARGE_PYOMO=1; uv run python scripts/gtap/phase_times.py gtap7_20x41",
    # small datasets
    "uv run python scripts/gtap/phase_times.py gtap7_10x7",
    "uv run pytest tests/templates/gtap -k 3x3",
    # 15x10 is left to the runtime cap (its MCP runs take under 3 minutes)
    "uv run pytest tests/templates/gtap/test_gtap7_mcp_parity.py -k 15x10",
    # the name, but no run
    "ls data/gtap7/gtap7_20x41",
    "grep -rn 20x41 tests",
    'git commit -m "fix(gtap): faster 20x41 build"',
    'echo "python run gtap7_20x41"',
    "cat scripts/gtap/perf_budget_20x41.py",
    # other numbers that contain the pattern
    "uv run python run.py --size 120x410",
]


@pytest.mark.parametrize("command", BLOCKED)
def test_blocks_a_pyomo_run_of_a_slow_dataset(command: str) -> None:
    r = _run(_bash(command))
    assert r.returncode == 2, r.stderr
    assert "JAX" in r.stderr and 'backend="family"' in r.stderr
    assert f"{ALLOW}=1" in r.stderr


@pytest.mark.parametrize("command", ALLOWED)
def test_allows(command: str) -> None:
    r = _run(_bash(command))
    assert r.returncode == 0, r.stderr


def test_the_allow_key_in_the_environment_allows() -> None:
    r = _run(_bash(BLOCKED[0]), **{ALLOW: "1"})
    assert r.returncode == 0


def test_other_tools_are_ignored() -> None:
    r = _run({"tool_name": "Write", "tool_input": {"command": BLOCKED[0]}})
    assert r.returncode == 0


@pytest.mark.parametrize("payload", ["", "not json", "[]", '{"tool_name": "Bash"}'])
def test_malformed_input_never_blocks(payload: str) -> None:
    assert _run(payload).returncode == 0


def test_the_list_is_the_runtime_caps() -> None:
    from equilibria.core.time_cap import SLOW_PYOMO_DATASETS

    assert SLOW_PYOMO_DATASETS == ("20x41",)
    text = HOOK.read_text(encoding="utf-8")
    assert "SLOW_PYOMO_DATASETS" in text and "20x41" not in text.split('"""', 2)[2]
