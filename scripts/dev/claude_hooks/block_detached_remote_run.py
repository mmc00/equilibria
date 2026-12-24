"""Claude Code PreToolUse hook: block a run left detached on a machine reached by ssh.

Wired in `.claude/settings.json` on the Bash matcher. Same contract as
`block_slow_pyomo_run.py`: the pending call comes as JSON on stdin, exit 0 allows it,
exit 2 blocks it and stderr goes back to Claude.

Where systemd has no lingering (`loginctl show-user $USER -p Linger`), it stops every
process of the user when the last ssh session closes, `nohup` or not. A long solve then
dies with no error and an empty log. The usual way to wait for it hides that:
`ssh host 'pgrep -f "python run.py"'` matches the shell that carries the pattern, so it
answers "still running" for ever. The hook blocks both, when the command goes through
`ssh`, or through a variable or a `*.sh` wrapper given a quoted command.

`REMOTE_DETACH_OK=1` in the command allows it, for a machine that has lingering. The hook
never blocks on its own bug.
"""

from __future__ import annotations

import json
import re
import sys

ALLOW = "REMOTE_DETACH_OK=1"
REMOTE = re.compile(
    r"""(?:^|[;|&(`]|\b(?:do|then|else)\s)\s*   # command position
        (?:(?:\w+=\S*|caffeinate|timeout|nice|time|env|exec|nohup|-\w+|\d+)\s+)*
        (?:ssh\s+(?=\S)                         # ssh host ...
         | (?:"?\$\{?\w+\}?"?|[^\s'"]+\.sh)\s+(?=['"]))  # $VM '...', vm.sh '...'""",
    re.MULTILINE | re.VERBOSE,
)
# A heredoc is text (a commit message, a file) unless its line hands it to ssh.
HEREDOC = re.compile(
    r"""^(?P<line>.*<<-?\s*(?P<q>['"]?)(?P<tag>\w+)(?P=q).*)\n(?:.*\n)*?\s*(?P=tag)$""",
    re.MULTILINE,
)
DETACHED = re.compile(
    r"""\b(?:nohup|setsid|disown)\b
      | \btmux\s+new(?:-session)?\b[^\n;|]*\s-\w*d
      | \bscreen\s+-\w*d\w*m
      | \bsystemd-run\b(?=[^\n;|]*--user)(?![^\n;|]*--scope)
      | (?<![&>])&\s*(?:['"]|\n\s*(?:sleep|echo|pgrep)\b)  # `run &` ends the command""",
    re.VERBOSE,
)
# `pgrep -f "[p]ython run.py"` cannot match itself, so a leading bracket is fine.
SELF_MATCH = re.compile(r"""\bp(?:grep|kill)\s+(?:-\w+\s+)*-\w*f\w*\s+(?!\\?["']?\[)""")

DETACHED_MESSAGE = f"""BLOCKED: this leaves a process detached on a remote machine. Without
lingering, systemd stops it when the ssh session closes, nohup or not, and it dies with no
error. Keep the run in the foreground of the ssh command and call Bash with
run_in_background: true: the notification then comes when the run really ends. If the
machine has Linger=yes (loginctl show-user $USER -p Linger), put {ALLOW} in front."""
SELF_MATCH_MESSAGE = """BLOCKED: `pgrep -f NAME` sent over ssh matches the shell that carries
it, so it always finds a process. Put the first letter in brackets:
pgrep -f "[p]ython run.py"."""


def problem(command: str) -> str | None:
    """The message that blocks ``command``, or ``None`` to allow it."""
    command = HEREDOC.sub(
        lambda m: m[0] if REMOTE.search(m["line"]) else m["line"], command
    )
    start = REMOTE.search(command)
    if start is None or ALLOW in command:
        return None
    remote = command[start.start() :]
    if DETACHED.search(remote):
        return DETACHED_MESSAGE
    if SELF_MATCH.search(remote):
        return SELF_MATCH_MESSAGE
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        if payload.get("tool_name") != "Bash":
            return 0
        message = problem(payload["tool_input"]["command"])
    except Exception:
        return 0  # never block on our own bug
    if message is None:
        return 0
    print(message, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
