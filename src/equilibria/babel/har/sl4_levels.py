"""Convention of the LEVELS ``.har`` of a GEMPACK solution (``sl4levels_*.har``).

``data/gtap7/gempack/tools/export_sl4_levels.py`` writes it and
:func:`equilibria.compare.from_har` reads it. This is the ONLY definition of the
convention:

* LEVA (post-simulation): header = the numeric ``sl4dump`` id (``"0052"``),
  ``long_name`` copied from ``sl4dump`` (``"qo # output of activity ... #"``).
* LEVB (pre-simulation): header ``"B"`` + the last 3 digits of that id
  (``"B052"``) and ``long_name`` = ``LEVB_PREFIX`` + the ``sl4dump`` one.
* A variable with NO level in the SL4 (sentinel ``NO_LEVEL`` in both columns) has
  neither LEVA nor LEVB: its name goes, one per element, in the character header
  ``NO_LEVEL_HEADER`` (always written, empty if there is none).
* A ``.har`` with no ``B***`` and no ``NOLV`` is a LEVA-only fixture from before
  #127, which may hold the 1e10 sentinel as if it were a level.
* A % CHANGES ``.har`` (``sl4dump_*.har``, sltoht's HAR output) has the
  ``PERCENT_CHANGE_HEADERS`` headers; a levels one has none (measured on the
  fixtures: all 73 ``sl4dump_*`` have them, none of the 7 ``sl4levels_*``).

:func:`equilibria.babel.har.sl4.read_sl4_levels` reads the same levels straight from
the ``.sl4``, without sltoht.
"""

from __future__ import annotations

import re

from equilibria.babel.har.wire import LONG_NAME_WIDTH

NO_LEVEL = 1.0e10  # GEMPACK sentinel: "this variable has no level"
NO_LEVEL_HEADER = "NOLV"
NO_LEVEL_LONG_NAME = "variables with NO level in the SL4 (sentinel 1e10): no LEVA/LEVB"
LEVB_PREFIX = "LEVB "
PERCENT_CHANGE_HEADERS = ("XXCR", "XXCD", "XXCP", "XXTD", "XXTT")
_LEVA_ID_RE = re.compile(r"^0\d{3}$")
_LEVB_ID_RE = re.compile(r"^B\d{3}$")


def is_leva_header(hid: str) -> bool:
    return bool(_LEVA_ID_RE.match(hid))


def is_levb_header(hid: str) -> bool:
    return bool(_LEVB_ID_RE.match(hid))


def levb_header(hid: str) -> str:
    """LEVB header of the LEVA header ``hid``: "B" + id[1:] ("0052" -> "B052")."""
    if not is_leva_header(hid):
        raise ValueError(
            f"sl4dump header {hid!r} is not a numeric id 0000-0999; "
            f"cannot derive its LEVB header 'B'+id[1:]"
        )
    return "B" + hid[1:]


def levb_long_name(long_name: str) -> str:
    """LEVB ``long_name``: ``LEVB_PREFIX`` + the LEVA one, cut at the HAR limit of 70
    bytes (without trailing blanks, as the reader does)."""
    return (LEVB_PREFIX + long_name)[:LONG_NAME_WIDTH].rstrip()


def variable_name(long_name: str) -> str:
    """Variable name in a LEVA ``long_name`` (``"qo # output ... #"`` -> ``"qo"``)."""
    return (long_name or "").split("#", 1)[0].strip()
