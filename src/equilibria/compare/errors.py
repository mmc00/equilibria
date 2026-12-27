"""Errors of :mod:`equilibria.compare`: one family.

:class:`CompareError` is the base (a ``ValueError``); :class:`MappingError` is the one
for a map that is incomplete or contradicts itself.
"""

from __future__ import annotations


class CompareError(ValueError):
    """A source, a map or a call to ``compare`` cannot be used as it is."""


class MappingError(CompareError):
    """The map is incomplete or contradicts itself."""
