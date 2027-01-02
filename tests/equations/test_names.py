"""The same formulas with the names of GAMS and GEMPACK (MAR-329).

The oracles are the originals: every GEMPACK name has to be declared in the TABLO file and
every GAMS name in the ``.gms`` of a recorded run.
"""

import re
from itertools import product

import pytest

from equilibria.equations import EquationError, show
from equilibria.equations.latex import to_latex
from equilibria.equations.models import gtap7
from equilibria.equations.names import Translation
from equilibria.equations.tree import Formula, Index, Op, Ref, evaluate, refs
from equilibria.sources import dataset_dir

TAB = dataset_dir("gtap7_3x3").parent / "gempack_rungtap375/gtapv7.tab"
GMS = dataset_dir("gtap7_3x3") / "gams_mcp_gtap_ifsub0_fbep-header/model.gms"


def printed(names):
    """Every formula of every case, translated: (code formula, translation, missing)."""
    t = Translation.load("gtap7", names)
    for what, case in product((*gtap7.BLOCKS, "eq_xaa_activity"), gtap7.CASES):
        for name, formula in gtap7.describe(what, case).items():
            yield name, case, formula, *t.translate(formula)


def of(equation, names, case="ordinary"):
    f = gtap7.describe("production", case)[equation]
    return to_latex(Translation.load("gtap7", names).translate(f)[0])


def names_in(formula):
    return {r.name for r in refs(formula.lhs) + refs(formula.rhs)}


@pytest.mark.parametrize("names", ["gams", "gempack"])
def test_every_name_of_the_block_is_in_the_map(names):
    known = Translation.load("gtap7", names).rows
    used = set().union(*(names_in(f) for _, _, f, *_ in printed(names)))
    assert used - {"w", "w1", "w2", "c"} <= set(known)


@pytest.mark.parametrize(("names", "source"), [("gempack", TAB), ("gams", GMS)])
def test_every_translated_name_is_declared_in_the_original(names, source):
    text = source.read_text(encoding="latin-1").lower()
    for _, _, formula, new, _ in printed(names):
        for name in names_in(new) - names_in(formula):
            scalar = rf"\b{name.lower()}\s+#"
            assert re.search(rf"\b{name.lower()}\s*\(|{scalar}", text), name


def test_value_added_in_gempack_names():
    assert of("eq_va", "gempack") == (
        r"\mathit{QVA}_{r,a} = \mathit{ava\_param}_{r,a}\, \mathit{QO}_{r,a}\, "
        r"\left(\frac{\mathit{PO}_{r,a}}{\mathit{PVA}_{r,a}}\right)"
        r"^{\mathit{ESUBT}_{r,a}}\, "
        r"\left(\mathit{AO}_{r,a}\, \mathit{AVA}_{r,a}\right)"
        r"^{\mathit{ESUBT}_{r,a} - 1}"
    )


def test_value_added_in_gams_names():
    assert of("eq_va", "gams").startswith(
        r"\mathit{va}_{r,a} = \mathit{ava}_{r,a}\, \mathit{xp}_{r,a}"
    )


def test_supply_elasticities_are_expressions():
    assert r"^{1 - \mathit{ETRAQ}_{r,a}}" in of("eq_po", "gempack")
    assert of("eq_peq", "gempack").endswith(r"^{\frac{1}{\mathit{ESUBQ}_{r,i}}}")


def test_the_tax_is_a_power():
    assert of("eq_pp_rai", "gempack") == (
        r"\mathit{PCA}_{r,a,i} = \mathit{TO}_{r,a,i}\, \mathit{PS}_{r,a,i}"
    )
    lone = Formula(Ref("px", ()), Ref("prdtx_rai", (Index("r", None, "r"),)))
    new, _ = Translation.load("gtap7", "gempack").translate(lone)
    assert to_latex(new) == r"\mathit{PO} = \mathit{TO}_{r} - 1"


def test_translation_keeps_the_value():
    t = Translation.load("gtap7", "gempack")
    value = {"omegas": 2.0, "sigmas": 4.0, "prdtx_rai": 0.1, "kappaf": 0.1}
    value["kappaf_activity"] = 0.1
    value |= dict.fromkeys(("imptx", "exptx", "rtxs"), 0.1)
    original = {"ETRAQ": -2.0, "ESUBQ": 0.25, "TO": 1.1, "TMS": 1.1, "TXS": 1.1}

    def back(formula):
        """The names of ``formula`` by their GEMPACK ones: QPA is xc, and xaa of hhd."""
        rows = {n: t.rows[n] for n in names_in(formula) if n in t.rows}
        return {
            new: code
            for code, r in rows.items()
            for new in (r.target, *r.by_label.values())
            if new and new not in original
        }

    def number(name):
        return value.get(name, 0.3 + sum(map(ord, name)) % 17 / 10)

    letters = [*"raifm", "aa", "rp", "cap", "res"]
    cell, sets = dict.fromkeys(letters, "one"), dict.fromkeys(letters, ["one"])
    for equation, case, formula, new, _ in printed("gempack"):
        known = back(formula)

        def look(name, _labels, known=known):
            return original.get(name, number(known.get(name, name)))

        for old, side in ((formula.lhs, new.lhs), (formula.rhs, new.rhs)):
            before = evaluate(old, cell, lambda n, _k: number(n), sets)
            assert evaluate(side, cell, look, sets) == pytest.approx(before, 1e-12), (
                equation,
                case,
            )


def test_a_name_that_holds_only_for_an_activity():
    t = Translation.load("gtap7", "gempack")
    activity = Ref("pa", (Index("i", None, "i"), Index("aa", None, "a")))
    household = Ref("pa", (Index("i", None, "i"), Index("aa", "other")))
    assert t.translate(Formula(activity, activity))[0].lhs == Ref("PFA", activity.index)
    new, missing = t.translate(Formula(household, household))
    assert new.lhs == household
    assert missing == ["pa"]


def test_untranslated_names_are_listed():
    by_name = {e.name: e for e in show("gtap7:production", names="gempack").equations}
    assert by_name["eq_va"].untranslated == ["ava_param"]
    assert by_name["eq_va"].latex == of("eq_va", "gempack")
    assert r"\mathit{PINT}" in by_name["eq_pndeq"].cases[gtap7.CASES["unit"]]
    assert show("gtap7:production").equations[0].untranslated == []


def test_an_unknown_names_value_lists_the_valid_ones():
    with pytest.raises(EquationError, match="code, gams, gempack"):
        show("gtap7:production", names="tablo")


def test_a_double_negative_is_written_as_a_sum():
    t = Translation.load("gtap7", "gempack")
    f = Formula(Ref("px", ()), Op("sub", (Ref("px", ()), Ref("omegas", ()))))
    assert to_latex(t.translate(f)[0]).endswith(r"\mathit{PO} + \mathit{ETRAQ}")


def test_gams_names_every_part_of_the_block():
    assert of("eq_pp_rai", "gams") == (
        r"\mathit{pp}_{r,a,i} = \left(1 + \mathit{prdtx}_{r,a,i}\right)\, "
        r"\mathit{p}_{r,a,i}"
    )
    missing = {n for *_, names in printed("gams") for n in names}
    sums = {f"mf{k}_{s}" for k in "rw" for s in ("bs", "sb", "ss")}
    assert missing == sums | {
        "mqfactr_bb", "mqfactw_bb", "pf0", "xf0", "aft0", "vkb",
        "dintx_tgt", "mintx_tgt",
        # one name for two: xa is xaa, xc, xg and xi, and xd is xda and its sum
        "xaa", "xc", "xg", "xi", "xd", "xda", "xscale",
    }  # fmt: skip


def test_no_formula_says_that_a_name_is_itself():
    """Two names of the code with one GEMPACK name would print ``PDS = PDS``."""
    for names in ("gams", "gempack"):
        for name, _, old, new, _ in printed(names):
            assert len(names_in(old)) == len(names_in(new)), name


def test_every_equation_says_what_it_is():
    for block in gtap7.BLOCKS:
        assert all(e.description for e in show(f"gtap7:{block}").equations)
    (xseq,) = show("gtap7:eq_xseq").equations
    assert xseq.original == "TABLO E_pds, GAMS xseq"


def test_the_demands_inside_the_nests_have_their_gempack_names():
    for equation, name in (("eq_xfeq", "QFE"), ("eq_xaa_activity", "QFA")):
        (shown,) = show(f"gtap7:{equation}", names="gempack").equations
        assert shown.latex.startswith(rf"\mathit{{{name}}}_")
