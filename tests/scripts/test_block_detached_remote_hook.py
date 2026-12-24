"""The PreToolUse hook that blocks a run left detached on a remote machine: JSON in,
exit code out."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HOOK = ROOT / "scripts" / "dev" / "claude_hooks" / "block_detached_remote_run.py"

DETACHED = [
    "ssh host 'cd run && nohup python run.py > run.log 2>&1 < /dev/null &\nsleep 9'",
    "ssh -o BatchMode=yes host 'python run.py > run.log 2>&1 &'",
    "$VM 'nohup systemd-run --user --scope -q python run.py &'",
    "/work/vm.sh 'python run.py > run.log 2>&1 &\nsleep 20; head run.log'",
    'ssh host "setsid python run.py"',
    "caffeinate -i ssh host 'nohup python run.py &'",
    "ssh host bash -s <<'EOF'\nnohup python run.py &\nEOF",
    "ssh host 'tmux new-session -d -s solve python run.py'",
    "ssh host 'systemd-run --user python run.py'",
]

SELF_MATCHING = [
    "ssh host 'pgrep -af run.py'",
    "for k in 1 2; do R=$($VM 'pgrep -f \"python run.py\" && echo RUN'); done",
]

ALLOWED = [
    # in the foreground of the ssh command
    "ssh host 'cd run && python run.py > run.log 2>&1 < /dev/null; echo $?'",
    "$VM 'systemd-run --user --scope -q -p MemoryMax=14G python run.py > run.log 2>&1'",
    "ssh host 'pgrep -f \"[p]ython run.py\"'",
    # nothing remote, or detached only on this side
    "nohup uv run python run.py &",
    "ssh a 'uptime' & ssh b 'uptime' & wait",
    "git archive HEAD | gzip | $VM 'tar -xzf - -C copy'",
    "git push origin main",
    # text, not a command
    "git commit -m 'a run over ssh with nohup dies'",
    "git commit -F - <<'EOF'\na run over\nssh host with nohup dies\nEOF\ngit status",
    "grep -rn 'ssh host nohup' docs",
    # the allow key
    "REMOTE_DETACH_OK=1 ssh host 'nohup python run.py &'",
]


def _run(stdin: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )


def _bash(command: str) -> str:
    return json.dumps({"tool_name": "Bash", "tool_input": {"command": command}})


@pytest.mark.parametrize("command", DETACHED)
def test_a_detached_remote_run_is_blocked(command):
    done = _run(_bash(command))
    assert done.returncode == 2
    assert "run_in_background" in done.stderr


@pytest.mark.parametrize("command", SELF_MATCHING)
def test_a_wait_that_finds_itself_is_blocked(command):
    done = _run(_bash(command))
    assert done.returncode == 2
    assert "[p]ython" in done.stderr


@pytest.mark.parametrize("command", ALLOWED)
def test_other_commands_pass(command):
    assert _run(_bash(command)).returncode == 0


@pytest.mark.parametrize("stdin", ["", "not json", "[]", '{"tool_name": "Bash"}'])
def test_a_malformed_call_passes(stdin):
    assert _run(stdin).returncode == 0


def test_the_hook_is_wired():
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text())
    commands = [
        hook["command"]
        for entry in settings["hooks"]["PreToolUse"]
        if entry["matcher"] == "Bash"
        for hook in entry["hooks"]
    ]
    assert any(HOOK.name in command for command in commands)
