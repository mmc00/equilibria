"""The shared TABLO reader: a ``Variable`` qualifier written with spaces,
``(all, r, REG)`` as gtap6's TABLO declares cgdslack, gives the domain."""

from __future__ import annotations

from pathlib import Path

from equilibria.babel.gempack.cmf import tablo_domains


def test_all_qualifier_with_spaces(tmp_path: Path) -> None:
    tab = tmp_path / "model.tab"
    tab.write_text(
        "Variable (all, r, REG)\n    cgdslack(r) # slack #;\n"
        "Variable (change) (all,i,TRAD)(all, r ,REG) del(i,r);\n"
        "Variable rorg # global rate #;\n"
    )
    assert tablo_domains(tab) == {
        "cgdslack": ("REG",),
        "del": ("TRAD", "REG"),
        "rorg": (),
    }
