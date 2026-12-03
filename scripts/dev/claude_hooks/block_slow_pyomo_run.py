"""Claude Code PreToolUse hook: block a Pyomo run of a known-slow dataset.

Wired in `.claude/settings.json` on the Bash matcher. Claude Code invokes this
script BEFORE every Bash tool call, passing the pending call as JSON on stdin:

    {"hook_event_name": "PreToolUse", "tool_name": "Bash",
     "tool_input": {"command": "uv run python scripts/gtap/phase_times.py gtap7_20x41"}}

Contract (Claude Code hook exit codes):
    exit 0 -> allow the tool call
    exit 2 -> BLOCK the tool call; stderr is fed back to Claude

The runtime cap (`src/equilibria/core/time_cap.py`, ADR-0014) stops any Pyomo run
past 3 minutes; this hook stops one before it starts, so not even those minutes
are lost. It blocks a command that, at command position (start of the line or
after ; & | ` ( ), runs Python (`python`, `pytest`, `uv run`, a script) and names
a dataset of `SLOW_PYOMO_DATASETS` (read from `time_cap.py`, the one list), unless
that command is a family (JAX) run (it names `family` or `jax`) or carries the
allow key `EQUILIBRIA_ALLOW_LARGE_PYOMO=1`. Text inside an `echo`, a `grep` or a
commit message is not a run. It never blocks on its own bug (malformed input,
`time_cap.py` missing: exit 0).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TIME_CAP = REPO / "src" / "equilibria" / "core" / "time_cap.py"

# A segment starts at the line start or after a shell separator.
SEPARATORS = re.compile(r"\n|;|&&|\|\||\||&|`|\$\(|\(|\)")
# Leading words that only wrap the real command.
WRAPPERS = {"env", "nohup", "caffeinate", "time", "timeout", "nice", "exec", "command"}
# `timeout 600 python ...`, `caffeinate -i python ...`: skip their arguments.
WRAPPERS_WITH_ARGS = {"timeout", "caffeinate", "nice"}
# What runs Python code (the basename of the command word).
PYTHON_RUNNERS = re.compile(r"^(?:python[0-9.]*|pytest|py\.test|ipython|jupyter)$")
FAMILY = re.compile(r"(?<![a-z])(?:family|jax)(?![a-z])", re.IGNORECASE)
ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def load_time_cap():
    """``time_cap.py`` loaded by path (stdlib only), or ``None``."""
    spec = importlib.util.spec_from_file_location("_equilibria_time_cap", TIME_CAP)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # a dataclass looks its module up there
    spec.loader.exec_module(module)
    return module


def _words(segment: str) -> list[str]:
    return [w.strip("'\"") for w in segment.split()]


def runs_python(segment: str) -> bool:
    """The segment's command (after env assignments and wrappers) runs Python:
    ``python``/``pytest``, ``uv run``, ``make``, or a ``.py`` script."""
    words = _words(segment)
    i = 0
    while i < len(words):
        w = words[i]
        if ASSIGNMENT.match(w):
            i += 1
            continue
        if w in WRAPPERS:
            i += 1
            if w in WRAPPERS_WITH_ARGS:
                while i < len(words) and (
                    words[i].startswith("-")
                    or re.fullmatch(r"[0-9.]+[smhd]?", words[i])
                ):
                    i += 1
            continue
        break
    if i >= len(words):
        return False
    cmd = words[i]
    base = cmd.rsplit("/", 1)[-1]
    if PYTHON_RUNNERS.match(base) or base.endswith(".py"):
        return True
    if base == "uv" and i + 1 < len(words) and words[i + 1] == "run":
        return True
    return base == "make"


def slow_dataset(segment: str, slow: tuple[str, ...]) -> str | None:
    for name in slow:
        if re.search(rf"(?<![0-9]){re.escape(name)}(?![0-9])", segment):
            return name
    return None


def verdict(
    command: str, slow: tuple[str, ...], allow_env: str, env_allows: bool
) -> str | None:
    """The reason to block ``command``, or ``None`` to allow it."""
    if env_allows:
        return None
    if re.search(rf"(?<![A-Za-z0-9_]){re.escape(allow_env)}=['\"]?1\b", command):
        return None
    starts = [0] + [m.end() for m in SEPARATORS.finditer(command)]
    ends = [m.start() for m in SEPARATORS.finditer(command)] + [len(command)]
    for start, end in zip(starts, ends, strict=True):
        segment = command[start:end]
        if not runs_python(segment):
            continue
        # `python - <<EOF ... EOF`: the script is the heredoc that follows
        text = command[start:] if "<<" in segment else segment
        name = slow_dataset(text, slow)
        if name is None or FAMILY.search(text):
            continue
        return f"`{segment.strip()}` runs the slow dataset {name} on Pyomo"
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        if payload.get("tool_name") != "Bash":
            return 0
        command = (payload.get("tool_input") or {}).get("command", "")
        if not isinstance(command, str) or not command:
            return 0
        tc = load_time_cap()
        if tc is None:
            return 0
        reason = verdict(
            command,
            tuple(tc.SLOW_PYOMO_DATASETS),
            tc.ALLOW_ENV,
            os.environ.get(tc.ALLOW_ENV, "").strip() == "1",
        )
    except Exception:
        return 0  # never block on our own bug
    if reason is None:
        return 0
    print(
        f"BLOCKED: {reason}. A Pyomo run may take at most "
        f"{tc.PYOMO_MAX_MINUTES:g} minutes (ADR-0014), and this dataset takes "
        "longer. Debug on a small dataset on Pyomo; measure a large one on JAX: "
        'backend="family" (see .agents/skills/port-to-jax/SKILL.md). For an '
        f"exception Marlon approved, prefix the command with {tc.ALLOW_ENV}=1.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
