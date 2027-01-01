"""What ``show`` gives back: the equations of a block, in a notebook, HTML, .tex or PDF."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from html import escape as html_escape
from pathlib import Path

from equilibria.equations.latex import escape
from equilibria.equations.tree import EquationError

_KATEX = "https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9"
STYLE = """
.equations{max-width:62rem;margin:0 auto;padding:0 1rem;font:16px/1.5 system-ui,sans-serif}
.equations h3{margin:1.6rem 0 0;font-size:1.05rem}
.equations code{color:#555;font-weight:normal}
.equations p{margin:.2rem 0;color:#555}
.equations .formula{overflow-x:auto;padding:.3rem 0}
"""
_TEX = r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,graphicx}
\usepackage[margin=2cm]{geometry}
\setlength{\parindent}{0pt}
\newsavebox{\formulabox}
%% a formula wider than the page is made smaller
\newcommand{\formula}[1]{\par\medskip\sbox{\formulabox}{$\displaystyle #1$}%%
\ifdim\wd\formulabox>\linewidth\resizebox{\linewidth}{!}{\usebox{\formulabox}}%%
\else\centerline{\usebox{\formulabox}}\fi\par\medskip}
%(letters)s
\begin{document}
\section*{%(title)s}
%(body)s
\end{document}
"""


# Greek, in the order of Unicode; the letters LaTeX does not have are Latin ones
_SMALL = [
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "o",
    "pi",
    "rho",
    "varsigma",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "chi",
    "psi",
    "omega",
]
_CAPITAL = [
    "A",
    "B",
    "Gamma",
    "Delta",
    "E",
    "Z",
    "H",
    "Theta",
    "I",
    "K",
    "Lambda",
    "M",
    "N",
    "Xi",
    "O",
    "Pi",
    "P",
    "-",
    "Sigma",
    "T",
    "Upsilon",
    "Phi",
    "X",
    "Psi",
    "Omega",
]


def _letters() -> str:
    """The letters pdflatex does not read, for the names and the sentences that have them.
    Other programs read them, and do not have the command."""
    lines = [r"\DeclareUnicodeCharacter{00B7}{\ensuremath{\cdot}}"]
    for first, names in ((0x3B1, _SMALL), (0x391, _CAPITAL)):
        for n, name in enumerate(names):
            if name != "-":
                command = rf"\{name}" if len(name) > 1 else rf"\mathrm{{{name}}}"
                lines.append(
                    rf"\DeclareUnicodeCharacter{{{first + n:04X}}}"
                    rf"{{\ensuremath{{{command}}}}}"
                )
    return "\n".join([r"\ifdefined\DeclareUnicodeCharacter", *lines, r"\fi"])


@dataclass(frozen=True)
class Page:
    """What a notebook shows and writes itself to a file: a title and its content."""

    title: str

    def _repr_html_(self) -> str:
        raise NotImplementedError

    def _body(self) -> list[str]:
        """The content of the ``.tex`` document, by lines."""
        raise NotImplementedError

    def to_html(self, path: str | Path) -> Path:
        """A page of its own. It loads KaTeX from cdnjs; with no connection it shows the
        LaTeX of each formula."""
        page = (
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width">\n'
            f"<title>{html_escape(self.title)}</title>\n"
            f'<link rel="stylesheet" href="{_KATEX}/katex.min.css">\n'
            f'<script defer src="{_KATEX}/katex.min.js"></script>\n'
            f'<script defer src="{_KATEX}/contrib/auto-render.min.js" '
            'onload="renderMathInElement(document.body)"></script>\n'
            f"</head><body>\n{self._repr_html_()}\n</body></html>\n"
        )
        return _write(path, page)

    def _tex(self) -> str:
        body = "\n".join(self._body())
        return _TEX % {
            "title": escape(self.title),
            "body": body,
            "letters": _letters(),
        }

    def to_latex(self, path: str | Path) -> Path:
        """A ``.tex`` document that compiles on its own."""
        return _write(path, self._tex())

    def to_pdf(self, path: str | Path) -> Path:
        """The PDF, made by the ``pdflatex`` of the computer."""
        program = shutil.which("pdflatex")
        if program is None:
            raise EquationError(
                "to_pdf needs pdflatex, and it is not installed; to_latex writes the "
                ".tex file, which any LaTeX compiles"
            )
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "equations.tex"
            source.write_text(self._tex(), encoding="utf-8")
            command = [program, "-no-shell-escape", "-halt-on-error"]
            command += ["-interaction=nonstopmode", source.name]
            run = subprocess.run(
                command, cwd=folder, capture_output=True, text=True, errors="replace"
            )
            if run.returncode != 0:
                raise EquationError(f"pdflatex failed:\n{run.stdout[-1500:]}")
            out = Path(path)
            shutil.copyfile(source.with_suffix(".pdf"), out)
        return out


@dataclass(frozen=True)
class ShownEquation:
    """One equation. ``cases`` maps the condition of each other form to its LaTeX."""

    name: str
    latex: str
    cases: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    untranslated: list[str] = field(default_factory=list)
    description: str = ""
    original: str = ""


@dataclass(frozen=True)
class EquationsView(Page):
    """The equations of a block. It shows itself in a notebook; ``to_html``, ``to_latex``
    and ``to_pdf`` write a file and return its path."""

    equations: list[ShownEquation]
    all_cases: bool = False

    def _lines(self, e: ShownEquation) -> Iterator[tuple[str, str]]:
        """What is printed of an equation: ``("formula", latex)`` and ``("text", ...)``."""
        yield "formula", e.latex
        if self.all_cases:
            for condition, latex in e.cases.items():
                yield "text", f"With {condition}:"
                yield "formula", latex
        elif e.cases:
            yield "text", f"It has another form with: {', '.join(e.cases)}."
        for note in e.notes:
            yield "text", f"Note: {note}."
        if e.untranslated:
            yield "text", f"With no name there: {', '.join(e.untranslated)}."

    def __str__(self) -> str:
        out = [self.title]
        for e in self.equations:
            original = f" ({e.original})" if e.original else ""
            out += ["", f"{e.name}: {e.description}{original}"]
            out += [f"  {text}" for _, text in self._lines(e)]
        return "\n".join(out)

    def _repr_html_(self) -> str:
        """The formulas between ``$$``, which a notebook renders by itself."""
        out = [f"<style>{STYLE}</style>", '<div class="equations">']
        out.append(f"<h2>{html_escape(self.title)}</h2>")
        for e in self.equations:
            out.append(f"<h3>{html_escape(e.description or e.name)}</h3>")
            names = html_escape(", ".join(x for x in (e.name, e.original) if x))
            out.append(f"<p><code>{names}</code></p>")
            for kind, text in self._lines(e):
                safe = html_escape(text)
                out.append(
                    f'<div class="formula">$${safe}$$</div>'
                    if kind == "formula"
                    else f"<p>{safe}</p>"
                )
        return "\n".join([*out, "</div>"])

    def _body(self) -> list[str]:
        out = []
        for e in self.equations:
            names = ", ".join(x for x in (e.name, e.original) if x)
            out.append(rf"\subsection*{{{escape(e.description or e.name)}}}")
            out.append(rf"\texttt{{\small {escape(names)}}}")
            for kind, text in self._lines(e):
                out.append(
                    rf"\formula{{{text}}}"
                    if kind == "formula"
                    else rf"{{\small {escape(text)}}}\par"
                )
        return out


def _write(path: str | Path, text: str) -> Path:
    out = Path(path)
    out.write_text(text, encoding="utf-8")
    return out
