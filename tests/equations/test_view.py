"""The equations in a notebook, HTML, .tex and PDF (MAR-329)."""

import re
import shutil

import pytest

from equilibria.equations import EquationError, EquationsView, ShownEquation, show
from equilibria.equations.models import gtap7

BLOCK = "gtap7:production"
ODD = EquationsView(
    "odd",
    [
        ShownEquation(
            "eq_x_y",
            r"\mathit{x}_{\text{R\_D\&M <1>}} = 100\%",
            description="50% of <R&D> in a_b",
            original="E_x",
        )
    ],
)


def test_str_has_the_ten_names_and_formulas():
    view = show(BLOCK)
    text = str(view)
    assert len(view.equations) == 10
    for e in view.equations:
        assert e.name in text
        assert e.latex in text


def test_every_equation_has_a_description_and_its_original_name():
    by_name = {e.name: e for e in show(BLOCK).equations}
    assert by_name["eq_va"].original == "TABLO E_qva, GAMS vaeq"
    assert by_name["eq_va"].description == (
        "Sector demands for primary factor composite"
    )
    assert all(e.description and e.original for e in by_name.values())


def test_html_escapes_labels(tmp_path):
    html = ODD.to_html(tmp_path / "odd.html").read_text(encoding="utf-8")
    assert "50% of &lt;R&amp;D&gt; in a_b" in html
    assert r"\text{R\_D\&amp;M &lt;1&gt;}" in html
    assert "<1>" not in html


def test_the_page_pins_katex_and_the_notebook_has_no_script(tmp_path):
    page = show(BLOCK).to_html(tmp_path / "p.html").read_text(encoding="utf-8")
    urls = re.findall(r'(?:src|href)="([^"]+)"', page)
    assert urls
    assert all(
        re.match(r"https://cdnjs\.cloudflare\.com/ajax/libs/KaTeX/\d+\.\d+\.\d+/", u)
        for u in urls
    )
    assert "<script" not in show(BLOCK)._repr_html_()
    assert page.count("$$") == 2 * 10


def test_the_other_cases_are_named_and_printed_only_on_request():
    short, full = show(BLOCK), show(BLOCK, cases="all")
    other = {e.name: e for e in short.equations}["eq_xs"].cases["infinite elasticity"]
    assert "infinite elasticity" in str(short)
    assert "elasticity equal to 1" in str(short)
    assert other not in str(short)
    assert other in str(full)
    assert other in full._repr_html_().replace("&amp;", "&")
    with pytest.raises(EquationError, match="ordinary, all"):
        show(BLOCK, cases="some")


def test_notes_and_untranslated_names_are_printed():
    text = str(show(BLOCK, names="gempack", cases="all"))
    assert "no name there: ava_param" in text
    assert "w is the share parameter" in text


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="needs pdflatex")
@pytest.mark.parametrize("names", ["code", "gempack"])
def test_the_pdf_is_written(tmp_path, names):
    path = show(BLOCK, names=names, cases="all").to_pdf(tmp_path / "production.pdf")
    assert path.read_bytes().startswith(b"%PDF")
    assert [p.name for p in tmp_path.iterdir()] == ["production.pdf"]


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="needs pdflatex")
def test_the_tex_of_odd_labels_compiles(tmp_path):
    assert ODD.to_pdf(tmp_path / "odd.pdf").exists()


def test_tex_file(tmp_path):
    text = ODD.to_latex(tmp_path / "odd.tex").read_text(encoding="utf-8")
    assert text.startswith(r"\documentclass")
    assert r"50\% of <R\&D> in a\_b" in text


def test_pdf_without_latex_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(EquationError, match=r"pdflatex.*to_latex"):
        ODD.to_pdf(tmp_path / "odd.pdf")


def test_only_what_is_printed_is_explained():
    short, full = (
        {e.name: e for e in show(BLOCK, names="gempack", cases=c).equations}
        for c in ("ordinary", "all")
    )
    assert short["eq_pndeq"].notes == []
    assert "w is the share" in full["eq_pndeq"].notes[0]
    assert short["eq_pndeq"].untranslated == ["p_io"]
    assert full["eq_pndeq"].untranslated == ["p_io", "io_param"]


def test_the_text_reads_well():
    text = str(show(BLOCK, cases="all"))
    assert text.startswith("GTAP v7: production")
    assert "Sector demands for primary factor composite" in text
    assert "With technology shifters in the data:" in text
