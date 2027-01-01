"""What ``compare`` gives back: two models side by side."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from html import escape as html_escape

from equilibria.equations.latex import escape
from equilibria.equations.view import STYLE, Page, ShownEquation

_STYLE = (
    STYLE
    + """.equations .pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,30rem),1fr));gap:0 2rem}
.equations .pair>div{min-width:0}
.equations.compared{max-width:80rem}
.equations .symbols .katex-display,.equations .symbols mjx-container{margin:0!important}
.equations .symbols{overflow-x:auto}
.equations table{border-collapse:collapse;margin:.6rem 0}
.equations td,.equations th{text-align:left;padding:.2rem 1rem .2rem 0;vertical-align:top}
.equations .differs{margin:.2rem 0 1rem;padding-left:1.2rem}
"""
)


@dataclass(frozen=True)
class Pair:
    """Two equations that say the same thing, and what differs between them."""

    role: str
    left: ShownEquation
    right: ShownEquation
    differences: list[str]


@dataclass(frozen=True)
class Alone:
    """An equation with no pair. ``partner`` says where the other model has it, if it does."""

    equation: ShownEquation
    partner: str | None = None


@dataclass(frozen=True)
class ComparisonView(Page):
    """Two models side by side. It shows itself in a notebook; ``to_html``, ``to_latex`` and
    ``to_pdf`` write a file and return its path.

    ``symbols`` has, for each common symbol, its LaTeX, what it is, and its names in each
    model."""

    left: str
    right: str
    pairs: list[Pair]
    only_left: list[Alone]
    only_right: list[Alone]
    symbols: list[tuple[str, str, dict[str, str]]] = field(default_factory=list)

    def _alone(self) -> Iterator[tuple[str, list[Alone]]]:
        for model, equations in (
            (self.left, self.only_left),
            (self.right, self.only_right),
        ):
            if equations:
                yield model, equations

    def _noted(self) -> Iterator[tuple[Pair, list[str]]]:
        """Each pair with its notes. A note is said once, in the first pair that needs it."""
        said: set[str] = set()
        for p in self.pairs:
            every = _notes(self.left, p.left) + _notes(self.right, p.right)
            new = [n for n in every if n not in said]
            said.update(new)
            yield p, list(dict.fromkeys(new))

    def __str__(self) -> str:
        out = [self.title]
        if self.symbols:
            out += ["", "Symbols"]
            for symbol, says, names in self.symbols:
                in_each = "; ".join(f"{m}: {n}" for m, n in names.items() if n)
                out.append(f"  {symbol}  {says} ({in_each})")
        for p, notes in self._noted():
            out += ["", f"{_first_up(p.role)}: {p.left.name} and {p.right.name}"]
            out.append(f"  {self.left}: {p.left.latex}")
            out.append(f"  {self.right}: {p.right.latex}")
            out += [f"  - {d}" for d in p.differences]
            out += [f"  Note: {n}." for n in notes]
        for model, equations in self._alone():
            title = f"Only in {model}"
            out += ["", title]
            for a in equations:
                out.append(f"  {a.equation.name}: {a.equation.latex}")
                out += [f"    Note: {n}." for n in _notes(model, a.equation)]
                if a.partner:
                    out.append(f"    Its partner is {a.partner}.")
        return "\n".join(out)

    def _repr_html_(self) -> str:
        """The formulas between ``$$``, which a notebook renders by itself."""
        out = [f"<style>{_STYLE}</style>", '<div class="equations compared">']
        out.append(f"<h2>{html_escape(self.title)}</h2>")
        if self.symbols:
            heads = "".join(
                f"<th>{html_escape(h)}</th>" for h in ("", "", self.left, self.right)
            )
            out.append(f'<div class="symbols"><table><tr>{heads}</tr>')
            for symbol, says, names in self.symbols:
                cells = [f"$${html_escape(symbol)}$$", html_escape(says)]
                cells += [f"<code>{html_escape(n)}</code>" for n in names.values()]
                out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            out.append("</table></div>")
        for p, notes in self._noted():
            out.append(f"<h3>{html_escape(_first_up(p.role))}</h3>")
            columns = _column(self.left, p.left) + _column(self.right, p.right)
            out.append(f'<div class="pair">{columns}</div>')
            items = "".join(f"<li>{html_escape(d)}</li>" for d in p.differences)
            out.append(f'<ul class="differs">{items}</ul>')
            out += [f"<p>Note: {html_escape(n)}.</p>" for n in notes]
        for model, equations in self._alone():
            title = f"Only in {model}"
            out.append(f"<h3>{html_escape(title)}</h3>")
            for a in equations:
                names = html_escape(f"{a.equation.name}: {a.equation.description}")
                out.append(f"<p><code>{names}</code></p>")
                out.append(_formula(a.equation.latex))
                out += [
                    f"<p>Note: {html_escape(n)}.</p>" for n in _notes(model, a.equation)
                ]
                if a.partner:
                    out.append(f"<p>Its partner is {html_escape(a.partner)}.</p>")
        return "\n".join([*out, "</div>"])

    def _body(self) -> list[str]:
        out = []
        if self.symbols:
            widths = r"lp{.3\linewidth}p{.28\linewidth}p{.2\linewidth}"
            out.append(rf"{{\small\begin{{tabular}}{{{widths}}}")
            out.append(rf"& & {escape(self.left)} & {escape(self.right)}\\")
            for symbol, says, names in self.symbols:
                cells = [f"${symbol}$", escape(says)]
                cells += [rf"\texttt{{{escape(n)}}}" for n in names.values()]
                out.append(" & ".join(cells) + r"\\")
            out.append(r"\end{tabular}}")
        for p, notes in self._noted():
            out.append(rf"\subsection*{{{escape(_first_up(p.role))}}}")
            for model, e in ((self.left, p.left), (self.right, p.right)):
                out.append(rf"{escape(model)}: \texttt{{{escape(e.name)}}}")
                out.append(rf"\formula{{{e.latex}}}")
            out.append(r"\begin{itemize}")
            out += [rf"\item {escape(d)}" for d in p.differences]
            out.append(r"\end{itemize}")
            out += [rf"{{\small Note: {escape(n)}.}}\par" for n in notes]
        for model, equations in self._alone():
            title = f"Only in {model}"
            out.append(rf"\subsection*{{{escape(title)}}}")
            for a in equations:
                out.append(rf"\texttt{{{escape(a.equation.name)}}}")
                out.append(rf"\formula{{{a.equation.latex}}}")
                notes = (escape(n) for n in _notes(model, a.equation))
                out += [rf"{{\small Note: {n}.}}\par" for n in notes]
                if a.partner:
                    out.append(rf"{{\small Its partner is {escape(a.partner)}.}}\par")
        return out


def _notes(model: str, e: ShownEquation) -> list[str]:
    """The notes of an equation, and when it has another form."""
    if not e.cases:
        return e.notes
    forms = ", ".join(e.cases)
    return [*e.notes, f"{e.name} of {model} has another form with: {forms}"]


def _formula(latex: str) -> str:
    return f'<div class="formula">$${html_escape(latex)}$$</div>'


def _column(model: str, e: ShownEquation) -> str:
    names = html_escape(f"{model}: {e.name}")
    return f"<div><p><code>{names}</code></p>{_formula(e.latex)}</div>"


def _first_up(text: str) -> str:
    return text[:1].upper() + text[1:]
