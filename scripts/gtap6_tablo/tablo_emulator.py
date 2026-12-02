"""GTAP 6.2's linearised TABLO, solved step by step as GEMSIM does (an emulator).

The reverse cross-injection of ``gempack-to-blocks`` step 8: an independent
solution of ``gtap.tab`` that shares no code with the levels blocks. It reads
the TABLO file itself (a small interpreter of the statements gtap.tab uses:
Set, Read, Formula, ``Formula (initial)``, Update, ``Update (change)``,
Equation, with ``sum``, ``loge`` and conditional quantifiers) and solves the
**uncondensed** system: all 210 equations and 243 variables, the 9 variables
``gtap.sti`` omits held exogenous at 0. The 53 substitutions of the
condensation are exact eliminations of a linear system, so they do not change
the solution.

The run is an ODE in the shock parameter t in [0, 1]. The state is the log of
every percent variable's level (``(change)`` and ``(linear,change)`` variables:
their accumulated change) and the updated data: a product ``Update`` (``V =
p*q``) is ``d ln V = (p + q)/100``, a ``(change)`` Update is ``dV = expr``. At
every evaluation the Formulas are recomputed from the current data, the
equations are built as a sparse matrix in the percent changes, and the
closure's endogenous columns are solved for the shock's rate (a percent shock
``s`` is the log rate ``100 ln(1 + s/100)``). It is integrated with Gragg's
modified midpoint, GEMSIM's own method, and extrapolated in 1/N^2 from three
step counts (default 4-6-8; confirm with 8-12-16).

Starts: ``--start har`` from the dataset's ``basedata.har`` (as GEMSIM), or
``--start check`` from the template's solved ``check`` period (the data our
levels solution starts from). Zero divided by zero is 0, as GEMSIM did on
gtap6_10x7 (its console: "ZERO DIVIDED BY ZERO ... default value 0"), and is
counted; a non-zero divided by zero raises.

    uv run python scripts/gtap6_tablo/tablo_emulator.py gtap6_3x3/tariff_unemp
    uv run python scripts/gtap6_tablo/tablo_emulator.py gtap6_3x3/tariff_unemp --start check --ours

prints the emulator against GEMSIM's ``sl4dump.har`` (and, with ``--ours``,
against the template's Richardson K = 2/4 result): the worst cell per kind.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from equilibria.babel.gempack.cmf import tablo_statements
from equilibria.babel.har.reader import read_har
from equilibria.sources import dataset_dir

# gtap.sti: omitted variables (exogenous at 0, absent from sl4dump.har)
OMITTED: tuple[str, ...] = (
    "atall",
    "avaall",
    "tf",
    "tfd",
    "tfm",
    "tgd",
    "tgm",
    "tpd",
    "tpm",
)
FILES: dict[str, str] = {"gtapsets": "sets.har", "gtapdata": "basedata.har",
                         "gtapparm": "default.prm"}  # fmt: skip

# ---------------------------------------------------------------- parsing

_TOKEN = re.compile(
    r"\s*(?:(\d+\.\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|\d+(?:[eE][-+]?\d+)?)"
    r"|([A-Za-z_][A-Za-z0-9_@]*)|(\"[^\"]*\")|(<>|>=|<=|[-+*/^()\[\]{},:=<>]))"
)
_OPEN = {"(": ")", "[": "]", "{": "}"}

Node = tuple[Any, ...]


def tokens(text: str) -> list[str]:
    out, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise SyntaxError(f"cannot read {text[pos : pos + 30]!r}")
        out.append(next(g for g in m.groups() if g is not None))
        pos = m.end()
    return out


class Parser:
    """Recursive descent over one statement's tokens. Nodes are tuples:
    ``num``, ``ref`` (name, args), ``neg``, ``bin`` (op, a, b), ``sum`` (index,
    set, condition, body), ``func`` (name, arg), ``cmp`` (op, a, b)."""

    def __init__(self, toks: list[str]) -> None:
        self.t, self.i = toks, 0

    def peek(self, k: int = 0) -> str | None:
        j = self.i + k
        return self.t[j] if j < len(self.t) else None

    def take(self, want: str | None = None) -> str:
        tok = self.peek()
        if tok is None or (want is not None and tok.lower() != want.lower()):
            raise SyntaxError(f"expected {want!r}, got {tok!r} in {' '.join(self.t)}")
        self.i += 1
        return tok

    def quantifiers(self) -> list[tuple[str, str, Node | None]]:
        """``(all,i,SET[: cond])`` repeated."""
        out = []
        while self.peek() == "(" and (self.peek(1) or "").lower() == "all":
            self.take("(")
            self.take("all")
            self.take(",")
            idx = self.take().lower()
            self.take(",")
            st = self.take().lower()
            cond = None
            if self.peek() == ":":
                self.take(":")
                cond = self.condition()
            self.take(")")
            out.append((idx, st, cond))
        return out

    def condition(self) -> Node:
        a = self.expr()
        op = self.take()
        if op not in ("<>", "=", ">", "<", ">=", "<="):
            raise SyntaxError(f"bad relation {op!r}")
        return ("cmp", op, a, self.expr())

    def expr(self) -> Node:
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            node = ("bin", op, node, self.term())
        return node

    def term(self) -> Node:
        node = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()
            node = ("bin", op, node, self.unary())
        return node

    def unary(self) -> Node:
        if self.peek() == "-":
            self.take()
            return ("neg", self.unary())
        if self.peek() == "+":
            self.take()
            return self.unary()
        return self.power()

    def power(self) -> Node:
        node = self.atom()
        if self.peek() == "^":
            self.take()
            node = ("bin", "^", node, self.unary())
        return node

    def atom(self) -> Node:
        tok = self.take()
        if tok in _OPEN:
            node = self.expr()
            self.take(_OPEN[tok])
            return node
        if re.match(r"^[\d.]", tok):
            return ("num", float(tok))
        low = tok.lower()
        if low == "sum" and self.peek() == "(":
            self.take("(")
            idx = self.take().lower()
            self.take(",")
            st = self.take().lower()
            cond = None
            if self.peek() == ":":
                self.take(":")
                cond = self.condition()
            self.take(",")
            body = self.expr()
            self.take(")")
            return ("sum", idx, st, cond, body)
        if low == "loge" and self.peek() == "(":
            self.take("(")
            arg = self.expr()
            self.take(")")
            return ("func", "loge", arg)
        args: list[tuple[str, str]] = []
        if self.peek() == "(":
            self.take("(")
            while True:
                a = self.take()
                args.append(
                    ("elem", a.strip('"')) if a.startswith('"') else ("idx", a.lower())
                )
                if self.peek() == ",":
                    self.take(",")
                    continue
                self.take(")")
                break
        return ("ref", low, tuple(args))


# ---------------------------------------------------------------- the model


@dataclass
class Statement:
    kind: str  # formula, formula_initial, update, update_change, equation
    name: str  # LHS coefficient / equation name
    quant: list[tuple[str, str, Node | None]]
    lhs: Node
    rhs: Node
    text: str


@dataclass
class Tablo:
    """The declarations and the ordered executable statements of a TABLO file."""

    sets: dict[str, list[str]] = field(default_factory=dict)
    coef_dom: dict[str, tuple[str, ...]] = field(default_factory=dict)
    var_dom: dict[str, tuple[str, ...]] = field(default_factory=dict)
    var_kind: dict[str, str] = field(default_factory=dict)  # pct, chg, lin
    var_case: dict[str, str] = field(default_factory=dict)
    reads: list[tuple[str, str, str]] = field(
        default_factory=list
    )  # coef, file, header
    stmts: list[Statement] = field(default_factory=list)
    set_defs: list[tuple[str, str]] = field(default_factory=list)


def _declared(
    text: str,
) -> tuple[list[str], list[tuple[str, str, Node | None]], str, list[str]]:
    """``Variable|Coefficient (qual)...(all,i,S)... NAME(i,...)``."""
    p = Parser(tokens(text))
    p.take()
    quals: list[str] = []
    while p.peek() == "(" and (p.peek(1) or "").lower() != "all":
        p.take("(")
        q = []
        while p.peek() != ")":
            q.append(p.take())
        p.take(")")
        quals.append("".join(q).lower())
    quant = p.quantifiers()
    name = p.take()
    return quals, quant, name, [q[1] for q in quant]


def read_tablo(path: Path) -> Tablo:
    tab = Tablo()
    text = path.read_text(encoding="latin-1").replace("\r", "")
    for st in tablo_statements(text):
        head = st.split()[0].lower()
        if head == "set":
            name = st.split()[1].lower()
            tab.set_defs.append((name, st))
        elif head == "coefficient":
            _, _, name, doms = _declared(st)
            tab.coef_dom[name.lower()] = tuple(doms)
        elif head == "variable":
            quals, _, name, doms = _declared(st)
            low = name.lower()
            tab.var_dom[low] = tuple(doms)
            tab.var_case[low] = name
            tab.var_kind[low] = ("lin" if "linear,change" in quals
                                 else "chg" if "change" in quals else "pct")  # fmt: skip
        elif head == "read":
            m = re.match(
                r'read\s+(\w+)\s+from\s+file\s+(\w+)\s+header\s+"(\w+)"', st, re.I
            )
            if not m:
                raise SyntaxError(st)
            tab.reads.append((m.group(1).lower(), m.group(2).lower(), m.group(3)))
        elif head in ("formula", "update", "equation"):
            p = Parser(tokens(st))
            p.take()
            kind = head
            name = ""
            if head == "equation":
                name = p.take()
            while p.peek() == "(" and (p.peek(1) or "").lower() in (
                "initial",
                "change",
            ):
                p.take("(")
                kind += "_" + p.take().lower()
                p.take(")")
            quant = p.quantifiers()
            lhs = p.expr()
            p.take("=")
            rhs = p.expr()
            if p.peek() is not None:
                raise SyntaxError(f"trailing tokens in {st}")
            if head != "equation":
                name = lhs[1]
            tab.stmts.append(Statement(kind, name, quant, lhs, rhs, st))
    return tab


# ---------------------------------------------------------------- evaluation


class Zero(Exception):
    pass


@dataclass
class Env:
    """The run-time values: sets, coefficient arrays, variable columns."""

    tab: Tablo
    sets: dict[str, list[str]]
    pos: dict[str, dict[str, int]]
    coef: dict[str, np.ndarray]
    var_off: dict[str, int]
    var_shape: dict[str, tuple[int, ...]]
    nvar: int
    zero_by_zero: int = 0

    def index_of(
        self, doms: tuple[str, ...], args: tuple, env: Mapping[str, str]
    ) -> tuple:
        out = []
        for d, (kind, a) in zip(doms, args, strict=True):
            el = env[a] if kind == "idx" else a.lower()
            out.append(self.pos[d][el])
        return tuple(out)


def _has_var(node: Node, tab: Tablo) -> bool:
    k = node[0]
    if k == "ref":
        return node[1] in tab.var_dom
    if k == "num":
        return False
    if k == "neg":
        return _has_var(node[1], tab)
    if k == "bin":
        return _has_var(node[2], tab) or _has_var(node[3], tab)
    if k == "sum":
        return _has_var(node[4], tab)
    if k == "func":
        return _has_var(node[2], tab)
    raise ValueError(k)


def compile_c(node: Node, E: Env) -> Callable[[dict], float]:
    """A coefficient expression as ``f(env) -> float``."""
    k = node[0]
    if k == "num":
        v = node[1]
        return lambda env: v
    if k == "ref":
        name, args = node[1], node[2]
        if name not in E.coef:
            raise KeyError(f"coefficient {name} used before it has a value")
        doms = E.tab.coef_dom[name]
        if not args:
            return lambda env: float(E.coef[name])
        pos = [E.pos[d] for d in doms]
        if all(a[0] == "idx" for a in args):
            ids = [a[1] for a in args]
            if len(ids) == 1:
                p0, i0 = pos[0], ids[0]
                return lambda env: E.coef[name][p0[env[i0]]]
            if len(ids) == 2:
                (p0, p1), (i0, i1) = pos, ids
                return lambda env: E.coef[name][p0[env[i0]], p1[env[i1]]]
            if len(ids) == 3:
                (p0, p1, p2), (i0, i1, i2) = pos, ids
                return lambda env: E.coef[name][p0[env[i0]], p1[env[i1]], p2[env[i2]]]
        return lambda env: E.coef[name][E.index_of(doms, args, env)]
    if k == "neg":
        f = compile_c(node[1], E)
        return lambda env: -f(env)
    if k == "bin":
        op, a, b = node[1], compile_c(node[2], E), compile_c(node[3], E)
        if op == "+":
            return lambda env: a(env) + b(env)
        if op == "-":
            return lambda env: a(env) - b(env)
        if op == "*":
            return lambda env: a(env) * b(env)
        if op == "^":
            return lambda env: a(env) ** b(env)
        if op == "/":

            def div(env: dict) -> float:
                num, den = a(env), b(env)
                if den == 0.0:
                    if num == 0.0:
                        E.zero_by_zero += 1
                        return 0.0
                    raise Zero(f"{num}/0 in {node}")
                return num / den

            return div
    if k == "sum":
        idx, st, cond, body = node[1], node[2], node[3], compile_c(node[4], E)
        c = compile_cond(cond, E) if cond is not None else None

        def total(env: dict) -> float:
            acc = 0.0
            saved = env.get(idx)
            for el in E.sets[st]:
                env[idx] = el
                if c is None or c(env):
                    acc += body(env)
            if saved is None:
                env.pop(idx, None)
            else:
                env[idx] = saved
            return acc

        return total
    if k == "func":
        f = compile_c(node[2], E)
        return lambda env: math.log(f(env))
    raise ValueError(node)


def compile_cond(node: Node, E: Env) -> Callable[[dict], bool]:
    op, a, b = node[1], compile_c(node[2], E), compile_c(node[3], E)
    ops = {"<>": lambda x, y: x != y, "=": lambda x, y: x == y, ">": lambda x, y: x > y,
           "<": lambda x, y: x < y, ">=": lambda x, y: x >= y, "<=": lambda x, y: x <= y}  # fmt: skip
    f = ops[op]
    return lambda env: f(a(env), b(env))


Lin = dict  # {column: coefficient}; key -1 is the constant


def compile_l(node: Node, E: Env) -> Callable[[dict, Lin, float], None]:
    """A linear expression as ``f(env, acc, scale)``: adds ``scale * expr``
    into ``acc`` (column -> coefficient)."""
    if not _has_var(node, E.tab):
        cval = compile_c(node, E)

        def const(env: dict, acc: Lin, s: float) -> None:
            acc[-1] = acc.get(-1, 0.0) + s * cval(env)

        return const
    k = node[0]
    if k == "ref":
        name, args = node[1], node[2]
        doms, off, shape = E.tab.var_dom[name], E.var_off[name], E.var_shape[name]
        if not args:

            def scalar(env: dict, acc: Lin, s: float) -> None:
                acc[off] = acc.get(off, 0.0) + s

            return scalar
        pos = [E.pos[d] for d in doms]
        strides = [int(np.prod(shape[j + 1 :])) for j in range(len(shape))]

        def ref(env: dict, acc: Lin, s: float) -> None:
            col = off
            for (kind, a), p, st in zip(args, pos, strides, strict=True):
                col += p[env[a] if kind == "idx" else a.lower()] * st
            acc[col] = acc.get(col, 0.0) + s

        return ref
    if k == "neg":
        f = compile_l(node[1], E)
        return lambda env, acc, s: f(env, acc, -s)
    if k == "bin":
        op = node[1]
        if op in ("+", "-"):
            a, b = compile_l(node[2], E), compile_l(node[3], E)
            sign = 1.0 if op == "+" else -1.0

            def add(env: dict, acc: Lin, s: float) -> None:
                a(env, acc, s)
                b(env, acc, sign * s)

            return add
        if op == "*":
            if _has_var(node[2], E.tab) and _has_var(node[3], E.tab):
                raise ValueError(f"product of two variables: {node}")
            if _has_var(node[2], E.tab):
                lf, cf = compile_l(node[2], E), compile_c(node[3], E)
            else:
                lf, cf = compile_l(node[3], E), compile_c(node[2], E)
            return lambda env, acc, s: lf(env, acc, s * cf(env))
        if op == "/":
            lf, cf = compile_l(node[2], E), compile_c(node[3], E)
            return lambda env, acc, s: lf(env, acc, s / cf(env))
    if k == "sum":
        idx, st, cond, body = node[1], node[2], node[3], compile_l(node[4], E)
        c = compile_cond(cond, E) if cond is not None else None

        def total(env: dict, acc: Lin, s: float) -> None:
            saved = env.get(idx)
            for el in E.sets[st]:
                env[idx] = el
                if c is None or c(env):
                    body(env, acc, s)
            if saved is None:
                env.pop(idx, None)
            else:
                env[idx] = saved

        return total
    raise ValueError(f"not linear: {node}")


def envs(quant: list[tuple[str, str, Node | None]], E: Env,
         conds: list[Callable[[dict], bool] | None]) -> Iterator[dict]:  # fmt: skip
    def rec(k: int, env: dict) -> Iterator[dict]:
        if k == len(quant):
            yield dict(env)
            return
        idx, st, _ = quant[k]
        for el in E.sets[st]:
            env[idx] = el
            ck = conds[k]
            if ck is None or ck(env):
                yield from rec(k + 1, env)
        env.pop(idx, None)

    yield from rec(0, {})


def product_vars(node: Node) -> list[Node]:
    """The variable refs of a product Update ``p*q`` (or ``0.0``: none)."""
    if node[0] == "num":
        if node[1] != 0.0:
            raise ValueError(f"product update by a constant {node}")
        return []
    if node[0] == "ref":
        return [node]
    if node[0] == "bin" and node[1] == "*":
        return product_vars(node[2]) + product_vars(node[3])
    raise ValueError(f"not a product update: {node}")


# ---------------------------------------------------------------- the emulator


def _names(h: Any) -> list[str]:
    return [str(x).strip() for x in np.asarray(h.array).ravel()]


class Emulator:
    """GTAP 6.2's TABLO for one dataset and one run's closure and shocks."""

    def __init__(self, tab: Tablo, folder: Path, exogenous: set[tuple[str, tuple]],
                 shocks: Mapping[str, Mapping[tuple, float]],
                 data: Mapping[str, np.ndarray] | None = None) -> None:  # fmt: skip
        self.tab = tab
        har = {k: read_har(folder / f) for k, f in FILES.items()}
        sets: dict[str, list[str]] = {}
        coef: dict[str, np.ndarray] = {}
        pos: dict[str, dict[str, int]] = {}
        reads = {c: (f, h) for c, f, h in tab.reads}
        E = Env(tab, sets, pos, coef, {}, {}, 0)
        self.E = E

        def read(name: str) -> None:
            f, h = reads[name]
            arr = np.asarray(har[f][h].array, dtype=np.float64)
            shape = tuple(len(sets[d]) for d in tab.coef_dom[name])
            coef[name] = (
                arr.reshape(shape) if shape else np.asarray(float(arr.ravel()[0]))
            )

        for name, st in tab.set_defs:
            m = re.search(
                r'read\s+elements\s+from\s+file\s+(\w+)\s+header\s+"(\w+)"', st, re.I
            )
            if m:
                sets[name] = _names(har[m.group(1).lower()][m.group(2)])
            elif m2 := re.match(
                r"set\s+\w+\s*=\s*(\w+)\s*(-|union)\s*(\w+)$", st, re.I
            ):
                a, op, b = (
                    sets[m2.group(1).lower()],
                    m2.group(2).lower(),
                    sets[m2.group(3).lower()],
                )
                sets[name] = (a + [e for e in b if e not in a] if op == "union"
                              else [e for e in a if e.lower() not in {x.lower() for x in b}])  # fmt: skip
            elif m3 := re.match(r"set\s+\w+\s*=\s*(\(all.*\))$", st, re.I):
                p = Parser(tokens(m3.group(1)))
                ((idx, base, cond),) = p.quantifiers()
                for c in tab.coef_dom:  # the condition reads a parameter
                    if c in reads and c not in coef and c in m3.group(1).lower():
                        read(c)
                pos[base] = {e.lower(): k for k, e in enumerate(sets[base])}
                ck = compile_cond(cond, E) if cond is not None else None
                sets[name] = [
                    e for e in sets[base] if ck is None or ck({idx: e.lower()})
                ]
            elif m4 := re.match(r"set\s+\w+\s*\(([^)]*)\)$", st, re.I):
                want = [x.strip().lower() for x in m4.group(1).split(",")]
                sets[name] = want
            else:
                raise SyntaxError(st)
            pos[name] = {e.lower(): k for k, e in enumerate(sets[name])}
        # elements are compared in lower case throughout
        for name in sets:
            sets[name] = [e.lower() for e in sets[name]]
        self.labels = {name: list(pos[name]) for name in sets}
        for name in reads:
            read(name)
        if data is not None:  # another start (our solved check data)
            for name, arr in data.items():
                if coef[name].shape != np.shape(arr):
                    raise ValueError(
                        f"{name}: data {np.shape(arr)}, TABLO {coef[name].shape}"
                    )
                coef[name] = np.asarray(arr, dtype=np.float64).copy()
        for name, dom in tab.coef_dom.items():
            if name not in coef:
                coef[name] = np.zeros(tuple(len(sets[d]) for d in dom))
        # variables
        off = 0
        for name, dom in tab.var_dom.items():
            shape = tuple(len(sets[d]) for d in dom)
            E.var_off[name], E.var_shape[name] = off, shape
            off += int(np.prod(shape)) if shape else 1
        E.nvar = off
        # closure
        exo = np.zeros(E.nvar, dtype=bool)
        for v in OMITTED:
            n = int(np.prod(E.var_shape[v])) if E.var_shape[v] else 1
            exo[E.var_off[v] : E.var_off[v] + n] = True
        for v, idx in exogenous:
            exo[self.col(v, idx)] = True
        self.exo = exo
        rate = np.zeros(E.nvar)
        for v, cells in shocks.items():
            kind = tab.var_kind[v.lower()]
            for idx, val in cells.items():
                c = self.col(v, idx)
                if not exo[c]:
                    raise ValueError(f"shock on endogenous {v}{idx}")
                rate[c] = 100.0 * math.log1p(val / 100.0) if kind == "pct" else val
        self.rate = rate
        # statements
        self.formulas: list[tuple[Statement, Callable, tuple, list]] = []
        self.initial: list[tuple[Statement, Callable, tuple, list]] = []
        self.equations: list[tuple[Statement, Callable, list]] = []
        self.updates: list[tuple[Statement, Any, list]] = []
        for s in tab.stmts:
            conds = [
                compile_cond(c, E) if c is not None else None for _, _, c in s.quant
            ]
            if s.kind in ("formula", "formula_initial"):
                lhs = s.lhs
                target = (lhs[1], lhs[2])
                item = (s, compile_c(s.rhs, E), target, conds)
                self.initial.append(item)  # the first pass runs every Formula
                if s.kind == "formula":
                    self.formulas.append(item)
            elif s.kind == "equation":
                lhs = ("bin", "-", s.lhs, s.rhs)
                self.equations.append((s, compile_l(lhs, E), conds))
            elif s.kind == "update":
                refs = product_vars(s.rhs)
                self.updates.append((s, [compile_l(r, E) for r in refs], conds))
            elif s.kind == "update_change":
                self.updates.append((s, compile_l(s.rhs, E), conds))
            else:
                raise ValueError(s.kind)
        # every Formula in order at the start data; (initial) ones only here
        for s, f, target, conds in self.initial:
            self._assign(s, f, target, conds)
        self.updated = sorted({s.name for s, _, _ in self.updates})
        self.coef0 = {n: coef[n].copy() for n in self.updated}
        self.row_names: list[tuple[str, tuple]] = []
        self.matrix(collect_names=True)
        n_endo = int((~self.exo).sum())
        if n_endo != len(self.row_names):
            raise ValueError(f"{len(self.row_names)} rows, {n_endo} endogenous columns")

    # -- helpers
    def col(self, var: str, idx: tuple) -> int:
        v = var.lower()
        doms = self.tab.var_dom[v]
        c = self.E.var_off[v]
        stride = 1
        for d, e in reversed(list(zip(doms, idx, strict=True))):
            c += self.E.pos[d][e.lower()] * stride
            stride *= len(self.E.sets[d])
        return c

    def _assign(self, s: Statement, f: Callable, target: tuple, conds: list) -> None:
        name, args = target
        arr = self.E.coef[name]
        doms = self.tab.coef_dom[name]
        for env in envs(s.quant, self.E, conds):
            val = f(env)
            if not args:
                self.E.coef[name] = np.asarray(val)
                arr = self.E.coef[name]
            else:
                arr[self.E.index_of(doms, args, env)] = val

    def formulas_at(self) -> None:
        for s, f, target, conds in self.formulas:
            self._assign(s, f, target, conds)

    def matrix(self, collect_names: bool = False) -> sp.csr_matrix:
        rows, cols, vals = [], [], []
        r = 0
        for s, f, conds in self.equations:
            for env in envs(s.quant, self.E, conds):
                acc: Lin = {}
                f(env, acc, 1.0)
                if abs(acc.pop(-1, 0.0)) > 0.0:
                    raise ValueError(f"equation {s.name}{env}: a constant term")
                for c, v in acc.items():
                    rows.append(r)
                    cols.append(c)
                    vals.append(v)
                if collect_names:
                    self.row_names.append((s.name, tuple(env.values())))
                r += 1
        return sp.csr_matrix((vals, (rows, cols)), shape=(r, self.E.nvar))

    # -- the ODE
    @property
    def nstate(self) -> int:
        return self.E.nvar + sum(self.coef0[n].size for n in self.updated)

    def set_data(self, y: np.ndarray) -> None:
        k = self.E.nvar
        for n in self.updated:
            sz = self.coef0[n].size
            part = y[k : k + sz].reshape(self.coef0[n].shape)
            if self._is_change(n):
                self.E.coef[n] = part.copy()
            else:
                self.E.coef[n] = self.coef0[n] * np.exp(part)
            k += sz

    def _is_change(self, n: str) -> bool:
        kinds = {s.kind for s, _, _ in self.updates if s.name == n}
        if len(kinds) != 1:
            raise ValueError(f"{n}: mixed update kinds {kinds}")
        return kinds == {"update_change"}

    def y0(self) -> np.ndarray:
        y = np.zeros(self.nstate)
        k = self.E.nvar
        for n in self.updated:
            sz = self.coef0[n].size
            if self._is_change(n):
                y[k : k + sz] = self.coef0[n].ravel()
            k += sz
        return y

    def solve_x(self) -> np.ndarray:
        """The percent changes per unit t at the current data."""
        self.formulas_at()
        A = self.matrix()
        endo = ~self.exo
        rhs = -(A[:, self.exo] @ self.rate[self.exo])
        lu = splu(sp.csc_matrix(A[:, endo]))
        x = self.rate.copy()
        x[endo] = lu.solve(rhs)
        self.last_residual = float(np.abs(A @ x).max())
        return x

    def rhs(self, y: np.ndarray) -> np.ndarray:
        self.set_data(y)
        x = self.solve_x()
        dy = np.zeros_like(y)
        kinds = self.tab.var_kind
        for name, off in self.E.var_off.items():
            n = int(np.prod(self.E.var_shape[name])) if self.E.var_shape[name] else 1
            dy[off : off + n] = x[off : off + n] / (
                100.0 if kinds[name] == "pct" else 1.0
            )
        k = self.E.nvar
        for n in self.updated:
            sz = self.coef0[n].size
            block = np.zeros(self.coef0[n].shape)
            doms = self.tab.coef_dom[n]
            for s, fs, conds in self.updates:
                if s.name != n:
                    continue
                for env in envs(s.quant, self.E, conds):
                    cell = self.E.index_of(doms, s.lhs[2], env) if s.lhs[2] else ()
                    if s.kind == "update_change":
                        acc: Lin = {}
                        fs(env, acc, 1.0)
                        acc.pop(-1, None)
                        block[cell] = sum(v * x[c] for c, v in acc.items())
                    else:
                        tot = 0.0
                        for f in fs:
                            acc = {}
                            f(env, acc, 1.0)
                            tot += sum(v * x[c] for c, v in acc.items())
                        block[cell] = tot / 100.0
            dy[k : k + sz] = block.ravel()
            k += sz
        return dy

    def gragg(self, n: int) -> np.ndarray:
        """Gragg's modified midpoint over t in [0, 1] in ``n`` (even) steps."""
        h = 1.0 / n
        z0 = self.y0()
        z1 = z0 + h * self.rhs(z0)
        for _ in range(1, n):
            z0, z1 = z1, z0 + 2.0 * h * self.rhs(z1)
        return 0.5 * (z0 + z1 + h * self.rhs(z1))

    def run(self, counts: tuple[int, ...] = (4, 6, 8)) -> np.ndarray:
        """Gragg at each step count, extrapolated to 0 in (1/n)^2 (Neville)."""
        ys = [self.gragg(n) for n in counts]
        hs = [(1.0 / n) ** 2 for n in counts]
        table = list(ys)
        m = len(table)
        for j in range(1, m):
            for i in range(m - 1, j - 1, -1):
                table[i] = table[i] + (table[i] - table[i - 1]) * hs[i] / (
                    hs[i - j] - hs[i]
                )
        return table[-1]

    # -- results
    def results(self, y: np.ndarray) -> dict[str, np.ndarray]:
        """GEMPACK's reports: percent changes ``100 (e^y - 1)``, changes."""
        out = {}
        for name, off in self.E.var_off.items():
            shape = self.E.var_shape[name]
            n = int(np.prod(shape)) if shape else 1
            v = y[off : off + n].reshape(shape)
            out[name] = (
                100.0 * np.expm1(v) if self.tab.var_kind[name] == "pct" else v.copy()
            )
        return out

    def data_at(self, y: np.ndarray) -> dict[str, np.ndarray]:
        self.set_data(y)
        return {n: self.E.coef[n].copy() for n in self.updated}


# ---------------------------------------------------------------- runs


def model_tab() -> Path:
    from equilibria.templates.gtap6.data import tablo

    return tablo()


def check_data(dataset: str, experiment: str) -> tuple[dict[str, np.ndarray], Any]:
    """The 24 value coefficients at our solved ``check`` period (HAR units),
    and the solved exercise (K = 2; only its check period is read)."""
    from equilibria.templates.gtap6.parity import path_states
    from equilibria.templates.gtap6.template import run_exercise

    ex = run_exercise(dataset, experiment, steps=2)
    cal = ex.template.calibration()
    s0 = path_states(ex.model, cal)[0]
    names = {"SAVE": "save", "VDGA": "vdga", "VDGM": "vdgm", "VIGA": "viga", "VIGM": "vigm",
             "VDPA": "vdpa", "VDPM": "vdpm", "VIPA": "vipa", "VIPM": "vipm", "EVOA": "evoa",
             "EVFA": "evfa", "VDFA": "vdfa", "VIFA": "vifa", "VFM": "vfm", "VIFM": "vifm",
             "VDFM": "vdfm", "VDEP": "vdep", "VIMS": "vims", "VIWS": "viws", "VXWD": "vxwd",
             "VXMD": "vxmd", "VST": "vst", "VKB": "vkb", "VTMFSD": "vtmfsd"}  # fmt: skip
    return {
        k.lower(): np.asarray(getattr(s0, v), dtype=float) for k, v in names.items()
    }, ex


def emulator_for(dataset: str, experiment: str, start: str = "har",
                 data: Mapping[str, np.ndarray] | None = None) -> Emulator:  # fmt: skip
    from equilibria.templates.gtap6.cmf import load_run

    run = load_run(dataset, experiment)
    tab = read_tablo(model_tab())
    if start == "check" and data is None:
        data, _ = check_data(dataset, experiment)
    return Emulator(tab, dataset_dir(dataset), set(run.exogenous), run.shocks, data)


@dataclass
class Worst:
    value: float = 0.0
    cell: str = ""

    def offer(self, v: float, cell: str) -> None:
        if math.isnan(v):
            raise ValueError(f"{cell}: NaN gap")
        if abs(v) > abs(self.value) or not self.cell:
            self.value, self.cell = v, cell


def compare(
    a: Mapping[str, np.ndarray],
    b: Mapping[str, tuple[list, np.ndarray]],
    kinds: Mapping[str, str],
    dead: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Worst]:
    """Worst gap ``a - b`` per kind over every cell of ``b`` (``{TABLO name:
    (sets, array)}``), dead cells skipped: ``pct`` in percentage points,
    ``chg`` and ``lin`` absolute, and ``chg_rel``/``lin_rel`` relative to the
    variable's largest reference cell."""
    out = {k: Worst() for k in ("pct", "chg", "lin", "chg_rel", "lin_rel")}
    for name, (sets, ref) in b.items():
        low = name.lower()
        kind = kinds[low]
        mine = np.broadcast_to(np.asarray(a[low]), ref.shape)
        mask = (dead or {}).get(name, np.zeros(ref.shape, bool))
        scale = float(np.abs(ref).max()) if ref.size else 0.0
        for idx in np.ndindex(ref.shape):
            if mask[idx]:
                continue
            label = (
                name
                + "("
                + ",".join(sets[k][i] for k, i in enumerate(idx) if k < len(sets))
                + ")"
            )
            gap = float(mine[idx]) - float(ref[idx])
            out[kind].offer(gap, label)
            if kind != "pct":
                out[kind + "_rel"].offer(gap / scale if scale else 0.0, label)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run", help="dataset/experiment, e.g. gtap6_3x3/tariff_unemp")
    ap.add_argument("--start", choices=("har", "check"), default="har")
    ap.add_argument("--steps", default="4,6,8", help="Gragg step counts")
    ap.add_argument(
        "--ours", action="store_true", help="also compare the template (K = 2/4)"
    )
    ap.add_argument("--json", type=Path, help="write the worst gaps here")
    args = ap.parse_args()
    from equilibria.templates.gtap6.data import load_gtap6
    from equilibria.templates.gtap6.parity import dead_cells, read_reference

    dataset, experiment = args.run.split("/")
    t0 = time.time()
    em = emulator_for(dataset, experiment, args.start)
    y = em.run(tuple(int(s) for s in args.steps.split(",")))
    res = em.results(y)
    ref = read_reference(dataset, experiment)
    dead = dead_cells(load_gtap6(dataset))
    kinds = em.tab.var_kind
    report: dict[str, Any] = {"run": args.run, "start": args.start, "steps": args.steps,
                              "zero_by_zero": em.E.zero_by_zero, "seconds": time.time() - t0}  # fmt: skip
    report["gemsim"] = {
        k: (w.value, w.cell) for k, w in compare(res, ref, kinds, dead).items()
    }
    if args.ours:
        from equilibria.templates.gtap6.parity import path_states
        from equilibria.templates.gtap6.reports import percent, results, richardson
        from equilibria.templates.gtap6.template import run_exercise

        rs = []
        for k in (2, 4):
            ex = run_exercise(dataset, experiment, steps=k)
            rs.append(results(path_states(ex.model, ex.template.calibration()),
                              ex.template.calibration()))  # fmt: skip
        ours = richardson(*rs)
        mine = {
            n.lower(): percent(kind, np.asarray(raw, float))
            for n, (kind, raw) in ours.items()
        }
        report["ours"] = {k: (w.value, w.cell)
                          for k, w in compare(mine, ref, kinds, dead).items()}  # fmt: skip
        as_ref = {n: (ref[n][0], res[n.lower()]) for n in ref}
        report["ours_vs_emulator"] = {k: (w.value, w.cell)
                                      for k, w in compare(mine, as_ref, kinds, dead).items()}  # fmt: skip
    print(json.dumps(report, indent=1))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
