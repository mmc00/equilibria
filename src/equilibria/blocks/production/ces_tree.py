"""A nested CES whose tree is read from a share table (ADR-0013).

One block writes every level of the tree. Which child sits under which parent
is the share table ``alpha(child, parent, owner)``: a non-zero share is an edge.
Each parent has its elasticity ``sigma(parent, owner)``, and two flags,
``additive(parent)`` (the volume-preserving CES) and ``top(parent)`` (the top
nest, whose own shifter also scales its children). The rows and their instances
are MANAGE-WB's (``data/manage/gams/inc/model.inc``):

- ``e_<prefix><quantity>(child, owner)`` (``e_xfac``, :1253), for every child
  with a share: the sum, over its parents, of
  ``alpha·q(parent)·(λ(child)·λ(top parent))^e·(P(parent)/p(child))^σ``, with
  ``e = σ - 1``, or ``-σ`` under an additive parent, and the price factor 1 when
  ``σ = 0`` (Leontief). ``P(parent)`` is the parent's price, or its exhaustion
  price under an additive parent.
- ``e_<prefix><price>(parent, owner)`` (``e_pxfac``, :1307), for every parent
  with a child: the dual price,
  ``P(parent)·λ(top) = (Σ alpha·λ(child)^e·p(child)^(1-σ))^(1/(1-σ))`` (with
  ``-σ`` for ``1-σ`` under an additive parent), or ``Σ alpha·p(child)/λ(child)``
  when ``σ = 0``, or ``Π (p(child)/λ(child))^alpha`` when ``σ = 1`` (the
  Cobb-Douglas limit of the CES dual, which exists only when the parent's
  shares sum to 1; checked at build). MANAGE has no ``σ = 1`` parent; SIMPLE
  (``templates/horridge_simple``) has them in its data.
- ``e_<prefix><index_price>(parent, owner)`` (``e_pxfacInd``, :1361), for every
  additive parent: ``p(parent) = Σ alpha·p(child)^(1-σ)·λ(child)^(-σ) ·
  P(parent)^σ``.

Leaves of another family (MANAGE's demand tree, ``e_xak``, ``e_pxak``,
``e_xaoa``, ``model.inc:2303-2352``): with ``leaf_set`` and its shares
``leaf_alpha(leaf, parent, owner)``, a leaf is the cell ``leaf_quantity(leaf,
owner)`` of a variable another block declares, priced at ``leaf_coef(leaf)·
leaf_price(leaf, owner)``. Its demand row is ``e_<prefix><leaf_quantity>
<owner_set>`` (``e_xaoa``), over (leaf, owner), the sum over its parents as for a
node. The shifter of a leaf edge is its own field, ``leaf_shifter(leaf, parent,
owner)`` (``lambdaOa``); ``shifter`` stays the per-node one. The leaf row is
named by ``leaf_row`` (default ``e_<prefix><leaf_quantity><owner_set>``). A name
cannot be both a node and a leaf.

``owner_first`` indexes every array and variable the block declares by the
owner first, as GAMS's ``xak(oa,kNest)``, ``p_afk(oa,kNest,kNest1)``:
``alpha(owner, child, parent)``, ``sigma(owner, parent)``,
``leaf_alpha(owner, leaf, parent)``, the shifter ``(owner, leaf, parent)``, and
the rows of the nodes ``(owner, node)``. The leaf rows keep the leaf family's
``(leaf, owner)``.

With ``share_shifter`` and ``shifted_parents(parent, owner)`` (0/1), the share of an
edge under a flagged parent is ``alpha(child, parent, owner)·share_shifter(child,
owner)``, where the shifter is a fixed variable: shares that change from year to year
(MANAGE's old capital, ``iterloop.inc:215-255``). Each child has at most one flagged
parent.

The variable names are fields, so one class serves several trees in the same
model. Each row is written as GAMS writes it (``lhs = rhs``), so its residual is
GAMS's. GAMS's vintage index, the twist shifter (``fpParTc`` empty) and the
non-competitive mark-up are not written: a dataset that needs them needs its own
reference (the MANAGE calibration checks they are absent).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LEVEL_FLOOR, LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.core.variables import Variable


class CESTree(LevelBlock):
    """A CES tree over ``node_set`` x ``owner_set`` read from ``alpha``."""

    name: str = Field(default="CESTree")
    # names of the variables
    quantity: str
    price: str
    index_price: str | None = None
    shifter: str | None = None
    # sets: every node (children and parents), the owners (activities); the
    # parents, a subset of the nodes (default: the nodes themselves)
    node_set: str
    owner_set: str
    parent_set: str | None = None
    # names of the parameters
    alpha: str
    sigma: str
    # 0/1 over the parents (None: no parent is)
    additive: str | None = None
    top: str | None = None
    # leaves of another variable family (the demand tree): all five or none
    leaf_set: str | None = None
    leaf_alpha: str | None = None
    leaf_quantity: str | None = None
    leaf_price: str | None = None
    leaf_coef: str | None = None
    # shifter of each leaf edge (leaf, parent, owner), None: no shifter
    leaf_shifter: str | None = None
    # name of the leaf demand row (default e_<prefix><leaf_quantity><owner_set>)
    leaf_row: str | None = None
    # shares that move over the years: a fixed variable (node, owner) that multiplies
    # the share of each edge under a parent flagged in this 0/1 array (parent, owner)
    share_shifter: str | None = None
    shifted_parents: str | None = None
    owner_first: bool = False
    prefix: str = ""
    # lower bound of every variable it declares (a model whose columns are
    # free, as MANAGE's, passes -inf)
    lower: float = LEVEL_FLOOR

    def model_post_init(self, __context: Any) -> None:
        leaves = {
            "leaf_set": self.leaf_set,
            "leaf_alpha": self.leaf_alpha,
            "leaf_quantity": self.leaf_quantity,
            "leaf_price": self.leaf_price,
            "leaf_coef": self.leaf_coef,
        }
        given = [k for k, v in leaves.items() if v is not None]
        if given and len(given) != len(leaves):
            missing = [k for k in leaves if k not in given]
            raise ValueError(
                f"CESTree {self.name}: leaves need {', '.join(leaves)}; "
                f"{', '.join(missing)} missing"
            )
        sets = list(self._sets())
        if self.leaf_set is not None:
            sets.append(self.leaf_set)
            assert self.leaf_quantity is not None and self.leaf_price is not None
            self.uses = [self.leaf_quantity, self.leaf_price]
        self.required_sets = list(dict.fromkeys(sets))

    def _sets(self) -> tuple[str, str, str]:
        return (self.node_set, self.parent_set or self.node_set, self.owner_set)

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        node_set, parent_set, owner_set = self._sets()
        nodes = set_manager.get(node_set).elements
        parents = set_manager.get(parent_set).elements
        owners = set_manager.get(owner_set).elements
        stray = sorted(set(parents) - set(nodes))
        if stray:
            raise ValueError(f"CESTree {self.name}: parents {stray} are not nodes")
        nn, npar, no = len(nodes), len(parents), len(owners)
        first = self.owner_first

        def dims(*inner: str) -> tuple[str, ...]:
            """GAMS's order of a block array: the owner first or last."""
            return (owner_set, *inner) if first else (*inner, owner_set)

        def inner(arr: np.ndarray) -> np.ndarray:
            """A block array with the owner moved last."""
            return np.moveaxis(arr, 0, -1) if first else arr

        def flags(name: str | None) -> np.ndarray:
            return np.zeros(npar, dtype=bool) if name is None else self.value(name) != 0

        alpha = inner(self.value(self.alpha))
        sigma = inner(self.value(self.sigma))
        additive, top = flags(self.additive), flags(self.top)
        if alpha.shape != (nn, npar, no) or sigma.shape != (npar, no):
            raise ValueError(
                f"CESTree {self.name}: {self.alpha} is {alpha.shape} and "
                f"{self.sigma} {sigma.shape} (owner last), the sets give "
                f"{(nn, npar, no)}"
            )
        if additive.any() and self.index_price is None:
            raise ValueError(
                f"CESTree {self.name}: additive parents need an index_price"
            )
        has_leaves = self.leaf_set is not None
        leaves: tuple[str, ...] = ()
        leaf_alpha = np.zeros((0, npar, no))
        if has_leaves:
            assert self.leaf_set is not None and self.leaf_alpha is not None
            leaves = tuple(set_manager.get(self.leaf_set).elements)
            leaf_alpha = inner(self.value(self.leaf_alpha))
            if leaf_alpha.shape != (len(leaves), npar, no):
                raise ValueError(
                    f"CESTree {self.name}: {self.leaf_alpha} is {leaf_alpha.shape} "
                    f"(owner last), the sets give {(len(leaves), npar, no)}"
                )
            if self.shifter is not None and top.any():
                raise NotImplementedError(
                    f"CESTree {self.name} (prefix {self.prefix!r}): a top shifter "
                    "in a tree with leaves is not written for the leaf edges"
                )
            both = sorted(set(leaves) & set(nodes))
            if both:
                raise ValueError(
                    f"CESTree {self.name}: {both} are in both {self.leaf_set} "
                    f"and {node_set}; a name is a leaf or a node"
                )

        # the tree: a non-zero share is an edge (model.inc:1256, 1320, 2306, 2340)
        children: dict[tuple[str, str], list[str]] = {}
        parents_of: dict[tuple[str, str], list[str]] = {}
        for ic, ip, io in zip(*np.nonzero(alpha), strict=True):
            c, p, o = nodes[ic], parents[ip], owners[io]
            children.setdefault((p, o), []).append(c)
            parents_of.setdefault((c, o), []).append(p)
        leaf_kids: dict[tuple[str, str], list[str]] = {}
        leaf_parents: dict[tuple[str, str], list[str]] = {}
        for ig, ip, io in zip(*np.nonzero(leaf_alpha), strict=True):
            g, p, o = leaves[ig], parents[ip], owners[io]
            leaf_kids.setdefault((p, o), []).append(g)
            leaf_parents.setdefault((g, o), []).append(p)
        sig = {(p, o): float(sigma[ip, io]) for ip, p in enumerate(parents)
               for io, o in enumerate(owners)}  # fmt: skip
        is_add = {p: bool(additive[i]) for i, p in enumerate(parents)}
        # a Cobb-Douglas parent's dual price is the CES limit only when its
        # shares (node and leaf) sum to 1
        for ip, p in enumerate(parents):
            for io, o in enumerate(owners):
                if sigma[ip, io] != 1 or additive[ip]:
                    continue
                tot = alpha[:, ip, io].sum() + leaf_alpha[:, ip, io].sum()
                if tot > 0 and abs(tot - 1) > 1e-9:
                    raise ValueError(
                        f"CESTree {self.name}: sigma({p},{o}) = 1 needs shares "
                        f"that sum to 1, they sum to {tot}"
                    )
        moving: set[tuple[str, str]] = set()
        if self.share_shifter is not None:
            if first or has_leaves or self.shifted_parents is None:
                raise NotImplementedError(
                    f"CESTree {self.name}: share_shifter needs shifted_parents, in a "
                    "tree with no leaves and the owner last"
                )
            flagged = self.value(self.shifted_parents) != 0
            moving = {
                (parents[i], owners[j])
                for i, j in zip(*np.nonzero(flagged), strict=True)
            }
            twice = [
                k
                for k, ps in parents_of.items()
                if sum((p, k[1]) in moving for p in ps) > 1
            ]
            if twice:
                raise ValueError(
                    f"CESTree {self.name}: {twice[0]} has two parents whose shares move"
                )
            if any(sig[k] == 1 for k in moving):
                raise NotImplementedError(
                    f"CESTree {self.name}: shares that move need sigma other than 1"
                )
        is_top = {p: bool(top[i]) for i, p in enumerate(parents)}

        def key(n: str, o: str) -> tuple[str, str]:
            return (o, n) if first else (n, o)

        def key3(c: str, p: str, o: str) -> tuple[str, str, str]:
            return (o, c, p) if first else (c, p, o)

        self.param(parameters, self.alpha, dims(node_set, parent_set))
        self.param(parameters, self.sigma, dims(parent_set))
        cells = dims(node_set), (no, nn) if first else (nn, no)
        self.var(variables, self.quantity, *cells, lower=self.lower)
        self.var(variables, self.price, *cells, lower=self.lower)
        if self.index_price is not None:
            self.var(
                variables, self.index_price, dims(parent_set),
                (no, npar) if first else (npar, no), lower=self.lower,
            )  # fmt: skip
        if has_leaves:
            assert self.leaf_set is not None and self.leaf_alpha is not None
            assert self.leaf_coef is not None
            self.param(parameters, self.leaf_alpha, dims(self.leaf_set, parent_set))
            self.param(parameters, self.leaf_coef, (self.leaf_set,))
        if self.shifter is not None:
            self.var(variables, self.shifter, *cells, lower=self.lower)
        if self.share_shifter is not None:
            start = np.ones((nn, no))
            variables[self.share_shifter] = Variable(
                name=self.share_shifter, value=start, domains=cells[0],
                domain="Reals", lower=start.copy(), upper=start.copy(),
            )  # fmt: skip
        if self.leaf_shifter is not None:
            assert self.leaf_set is not None
            edge = (len(leaves), npar)
            self.var(
                variables, self.leaf_shifter, dims(self.leaf_set, parent_set),
                (no, *edge) if first else (*edge, no), lower=self.lower,
            )  # fmt: skip

        def lam(m: Any, n: str, o: str) -> Any:
            """A node's shifter (1 when it has none)."""
            if self.shifter is None:
                return 1.0
            return getattr(m, self.shifter)[key(n, o)]

        def lam_leaf(m: Any, g: str, p: str, o: str) -> Any:
            if self.leaf_shifter is None:
                return 1.0
            return getattr(m, self.leaf_shifter)[key3(g, p, o)]

        def leaf_price(m: Any, g: str, o: str) -> Any:
            assert self.leaf_coef is not None and self.leaf_price is not None
            return getattr(m, self.leaf_coef)[g] * getattr(m, self.leaf_price)[g, o]

        def parent_price(m: Any, p: str, o: str) -> Any:
            name = self.index_price if is_add[p] else self.price
            assert name is not None
            return getattr(m, name)[key(p, o)]

        def shift_power(m: Any, p: str, o: str) -> Any:
            s = getattr(m, self.sigma)[key(p, o)]
            return -s if is_add[p] else s - 1

        def demand_terms(m: Any, c: str, o: str, ps: list[str], p_child: Any, shift):  # noqa: ANN001, ANN202
            """Σ over the parents ``ps`` of child ``c``'s demand; ``shift(p)`` is
            the child's shifter under parent ``p``, None when it has none."""
            q, s = getattr(m, self.quantity), getattr(m, self.sigma)
            terms = []
            for p in ps:
                term = share(m, c, p, o) * q[key(p, o)]
                lam_c = shift(p)
                if lam_c is not None:
                    term = term * lam_c ** shift_power(m, p, o)
                if sig[(p, o)] != 0:  # [1 + {(P/p)**σ - 1} $ σ]
                    term = term * (parent_price(m, p, o) / p_child) ** s[key(p, o)]
                terms.append(term)
            return sum(terms)

        leaf_of: set[str] = set(leaves)

        def share(m: Any, c: str, p: str, o: str) -> Any:
            name = self.leaf_alpha if c in leaf_of else self.alpha
            assert name is not None
            given = getattr(m, name)[key3(c, p, o)]
            if (p, o) in moving:
                assert self.share_shifter is not None
                return given * getattr(m, self.share_shifter)[key(c, o)]
            return given

        def demand(m: Any, idx: tuple[str, ...]) -> Any:
            c, o = (idx[1], idx[0]) if first else idx
            if (c, o) not in parents_of:
                return None
            pr = getattr(m, self.price)[key(c, o)]

            def shift(p: str) -> Any:
                if self.shifter is None:
                    return None
                return lam(m, c, o) * (lam(m, p, o) if is_top[p] else 1.0)

            rhs = demand_terms(m, c, o, parents_of[(c, o)], pr, shift)
            return getattr(m, self.quantity)[key(c, o)] == rhs

        def leaf_demand(m: Any, idx: tuple[str, ...]) -> Any:
            g, o = idx
            if (g, o) not in leaf_parents:
                return None

            def shift(p: str) -> Any:
                return None if self.leaf_shifter is None else lam_leaf(m, g, p, o)

            rhs = demand_terms(
                m, g, o, leaf_parents[(g, o)], leaf_price(m, g, o), shift
            )
            assert self.leaf_quantity is not None
            return getattr(m, self.leaf_quantity)[g, o] == rhs

        def kids_of(m: Any, p: str, o: str) -> list[tuple[str, Any, Any]]:
            """(child, price, shifter) of every child of parent ``p``."""
            pr = getattr(m, self.price)
            out = [(c, pr[key(c, o)], lam(m, c, o)) for c in children.get((p, o), [])]
            out += [
                (g, leaf_price(m, g, o), lam_leaf(m, g, p, o))
                for g in leaf_kids.get((p, o), [])
            ]
            return out

        shifted = self.shifter is not None or self.leaf_shifter is not None

        def has_kids(p: str, o: str) -> bool:
            return (p, o) in children or (p, o) in leaf_kids

        def dual_price(m: Any, idx: tuple[str, ...]) -> Any:
            p, o = (idx[1], idx[0]) if first else idx
            if not has_kids(p, o):
                return None
            s = getattr(m, self.sigma)[key(p, o)]
            lhs = parent_price(m, p, o) * (lam(m, p, o) if is_top[p] else 1.0)
            kids = kids_of(m, p, o)
            if sig[(p, o)] == 0:  # Leontief, model.inc:1342-1355, 2326-2330
                return lhs == sum(share(m, c, p, o) * pc / lc for c, pc, lc in kids)
            if sig[(p, o)] == 1 and not is_add[p]:  # Cobb-Douglas
                rhs = 1.0
                for c, pc, lc in kids:
                    rhs = rhs * (pc / lc) ** share(m, c, p, o)
                return lhs == rhs
            power = -s if is_add[p] else 1 - s
            terms = []
            for c, pc, lc in kids:
                term = share(m, c, p, o) * pc**power
                if shifted:
                    term = term * lc ** shift_power(m, p, o)
                terms.append(term)
            return lhs == sum(terms) ** (1 / power)

        def exhaustion_price(m: Any, idx: tuple[str, ...]) -> Any:
            p, o = (idx[1], idx[0]) if first else idx
            if not is_add[p] or not has_kids(p, o):
                return None
            s = getattr(m, self.sigma)[key(p, o)]
            terms = []
            for c, pc, lc in kids_of(m, p, o):
                term = share(m, c, p, o) * pc ** (1 - s)
                if shifted:
                    term = term * lc ** (-s)
                terms.append(term)
            pr = getattr(m, self.price)[key(p, o)]
            return pr == sum(terms) * parent_price(m, p, o) ** s

        e = f"e_{self.prefix}"
        rows = [
            eq(f"{e}{self.quantity}", dims(node_set), demand),
            eq(f"{e}{self.price}", dims(parent_set), dual_price),
        ]
        live = set(children) | set(leaf_kids)
        if self.index_price is not None and any(is_add[p] for p, _ in live):
            rows.append(
                eq(f"{e}{self.index_price}", dims(parent_set), exhaustion_price)
            )
        if has_leaves:
            assert self.leaf_set is not None and self.leaf_quantity is not None
            rows.append(
                eq(
                    self.leaf_row or f"{e}{self.leaf_quantity}{owner_set}",
                    (self.leaf_set, owner_set),
                    leaf_demand,
                )
            )
        return rows
