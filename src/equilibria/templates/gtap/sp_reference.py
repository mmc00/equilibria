"""The single-period reference model of a GTAP period (``SPSnapshot``) and its cache.

The Pyomo period model reads its fixings and bounds from a single-period model
built with the period's closure. Moved here from the old Pyomo multiperiod driver
and its period recipe (PR 4 of gtap-on-core), unchanged.
"""

from __future__ import annotations

import logging
import weakref
from typing import Any

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# the single-period reference model whose fixing and bounds replicate_reference copies
# ---------------------------------------------------------------------------
def sp_ref_reusable(prev_closure, closure) -> bool:
    """True when a reference model built for ``prev_closure`` also serves ``closure``.

    The reference replication (``replicate_reference``) reads a COMPLETE single-period
    model built only to be inspected and discarded — 3.4M vars on 20x41.  In gtap
    mode the check period passes the same ``base_closure`` as the base period, so
    that second build is byte-identical to the first: verified by hashing every
    (name, index, value, lb, ub) of the built model, where base and check give the
    same digest and only shock (shocked params) differs.  MEASURED: the three
    reference builds cost 1.74 min of a 7.46 min 20x41 wall.

    The reuse is CONDITIONAL on purpose.  Under altertax the check period uses
    ``alt_closure``, which differs in name, capital_mobility, fix_taxes and
    fix_technology; reusing there would replicate the wrong fixing pattern and
    change the solution WITHOUT raising — the failure mode this codebase keeps
    meeting.  So the predicate compares the whole config and refuses on any
    difference, rather than special-casing the fields that look relevant today.
    """
    if prev_closure is None or closure is None:
        return False
    if prev_closure is closure:
        return True
    dump = getattr(prev_closure, "model_dump", None)
    other = getattr(closure, "model_dump", None)
    if dump is None or other is None:
        return False
    return dump() == other()


def _drop_duplicate_fisher_aggregates(sp) -> int:
    """Remove the duplicate Fisher aggregates from the blocks SP.

    They are EXACT duplicates of the `mq_factr_*`/`mq_factw_*` that the
    cross-period version declares: same sum, same width, same period.  The
    multi-period machinery already deletes them (`gtap_model_multiperiod`
    `build_equations_fisher`, with the full diagnosis), but the SP that this
    module asks for never goes through there.

    Without this the system is OVERDETERMINED and
    `_closure_patches.deactivate_zero_unique_var_eqs` squares it by deactivating
    a REAL equation: measured `eq_xseq[USA,VegFruit]` in check and shock (the
    physical balance xs == xds + xet), with the MCP gate of gtap7_15x10 pure
    ifSUB=1 at 87.00% against a floor of 99%.

    The Var is deleted as well as the equation: removing the row and leaving the
    column leaves an ORPHAN, which alters the system the same as the row.  And it
    is deleted instead of fixed because they are DEFINED sums: a stale value
    leaves a residual in the Fisher rows (that is why
    `refresh_fisher_aggregates` exists).  Since nothing consumes them, the right
    thing is that they disappear.
    """
    # The names are IMPORTED from where they are declared (blocks/gtap/closure.py)
    # instead of being copied: the list lived duplicated in five files, so adding
    # a seventh aggregate meant remembering all of them.  The import goes INSIDE
    # the function because this module has no `equilibria` imports at top level:
    # they are all deferred, so as not to bring back the cycle that already bit in
    # __init__.py.
    from equilibria.blocks.gtap.closure import FISHER_AUX_EQS, FISHER_AUX_VARS

    n = 0
    faltan = []
    for name in (*FISHER_AUX_EQS, *FISHER_AUX_VARS):
        comp = getattr(sp, name, None)
        if comp is None:
            faltan.append(name)
            continue
        sp.del_component(comp)
        n += 1
    if faltan:
        # A name that no longer appears is NOT benign: if the aggregate is still
        # alive under another name, the system is overdetermined again and
        # `deactivate_zero_unique_var_eqs` squares it by sacrificing a REAL
        # equation (measured `eq_xseq[USA,VegFruit]`, the physical balance
        # xs==xds+xet, with the MCP gate of gtap7_15x10 at 87.00%).  The symptom
        # shows up far from here, so it raises on the spot.
        raise RuntimeError(
            "_drop_duplicate_fisher_aggregates did not find these components in "
            f"the blocks SP: {faltan}. If they were renamed, update "
            "FISHER_AUX_EQS/FISHER_AUX_VARS in blocks/gtap/closure.py; if "
            "they are no longer emitted, remove the "
            "entry. Letting it pass brings back the overdetermination."
        )
    return n


def build_sp_reference(sets, params, closure, residual_region, model=None):
    """The single-period model from which `.fixed` / `lb` / `ub` are read.

    F3: this was `GTAPModelEquations(...).build_model()` (the MONOLITH) in
    three places (base, check, shock).  In 20x41 that is 3.4M cells built to
    read three attributes, and while it happens the monolith is a RUNTIME
    dependency.

    Blocks produce the same fixing.  Measured (altertax closure, after d9e6d49),
    monolith SP vs `build_block_single_period`:

        gtap7_3x3    1,330 common cells, different `.fixed` = 0
        gtap7_10x7  20,145 common cells, different `.fixed` = 0

    The cells that exist ONLY in the monolith (470 and 5,063) are the 30 dead
    shifters (dtxshft, afeall, lambdaf, ...), which appear in no equation:
    there is nothing to replicate, and blocks do not declare them.

    `EQUILIBRIA_GTAP_REF_MODEL=monolith` goes back to the old path.

    The cut was blocked by two things, both now fixed:

    - 33 duplicate Fisher rows that survived only on this route
      (`_drop_duplicate_fisher_aggregates`, cf2c1b0).
    - The 9 ifSUB report vars were frozen at "their current value", which made
      the init difference between the two routes PERMANENT (measured `pwmg` at
      0.001 (monolith) vs 1.0 (blocks), factor 1000, and the MCP gate of
      gtap7_15x10 pure ifSUB=1 at 87%). Now they are recomputed from their macro
      (f654f63).
    """
    import os

    # The source HAS to match the class that built `model`: a monolith model with
    # a blocks SP leaves the fixing misaligned (measured in gtap7_3x3 pure
    # ifSUB=1: codes {base:1, check:0, shock:0}, and
    # test_ifsub_primary_block_consistent at frac_agree 0.00%). A model built by
    # hand with the monolith is caught here instead of in each caller.
    # The monolith has to be ASKED for: either the model declares itself
    # "monolith" (GTAPMultiPeriodModel does so in build_sets), or it is forced
    # through the environment.
    #
    # Before, a model WITHOUT a marker fell to the monolith, which was the
    # conservative choice while the two classes coexisted without declaring
    # themselves.  Now both declare, so the implicit default only served for a new
    # model to inherit the monolith by oversight: the opposite of what F3 aims
    # for.  No marker => BLOCKS.
    # Both values are VALIDATED.  Before, only `== "monolith"` was compared, so
    # anything else (including a typo like "monolit", or the "blocks" that a test
    # believed asked for blocks) fell to the default in silence.  Measured:
    # putting "BASURA_XYZ" in the env var still let the test pass.
    _VALIDOS = ("monolith", "blocks")

    _src = getattr(model, "_sp_source", None)
    if _src is not None and _src not in _VALIDOS:
        raise ValueError(
            f"_sp_source={_src!r} not recognized (expected one of {_VALIDOS}). "
            "An unknown value used to fall back to blocks in silence."
        )

    _env = os.environ.get("EQUILIBRIA_GTAP_REF_MODEL")
    if _env is not None and _env not in _VALIDOS:
        raise ValueError(
            f"EQUILIBRIA_GTAP_REF_MODEL={_env!r} not recognized (expected one of "
            f"{_VALIDOS})."
        )

    # The monolith must be asked for; the env var overrides the model's marker.
    _pide_monolito = _env == "monolith" or (_env is None and _src == "monolith")
    if _pide_monolito:
        from equilibria.blocks.gtap.overwrite import require_blocks
        from equilibria.templates.gtap import GTAPModelEquations

        require_blocks("build_sp_reference (monolith)")

        return GTAPModelEquations(
            sets, params, closure, residual_region=residual_region
        ).build_model()

    from equilibria.templates.gtap.gtap_block_model import build_block_single_period

    sp = build_block_single_period(params, sets, closure, residual_region)
    _drop_duplicate_fisher_aggregates(sp)
    return sp


class SPSnapshot:
    """What the reference replication (``replicate_reference``) reads from a
    reference, without the model: per variable, the fixed cells with their value and
    the bounded cells with ``(lb, ub)``.

    The reference model (3.4M vars in 20x41) is only built to read this from it;
    keeping the snapshot instead of the model lets it be freed as soon as it is built
    and lets it be reused between runs (see ``SPReferenceCache.cached``)."""

    __slots__ = ("fixed", "bounds")

    def __init__(self, fixed: dict, bounds: dict) -> None:
        # name -> (indexed?, [(index, value)]) / [(index, lb, ub)]
        self.fixed = fixed
        self.bounds = bounds


def sp_snapshot(sp_model) -> SPSnapshot:
    """The snapshot of ``sp_model`` that the two replicas consume."""
    from pyomo.environ import Var

    fixed: dict = {}
    bounds: dict = {}
    for sp_v in sp_model.component_objects(Var, active=True):
        indexed = sp_v.is_indexed()
        fx, bd = [], []
        for sp_idx in sp_v.index_set():
            sp_vd = sp_v[sp_idx]
            if sp_vd.fixed:
                fx.append(
                    (sp_idx, float(sp_vd.value) if sp_vd.value is not None else 0.0)
                )
            if sp_vd.lb is not None or sp_vd.ub is not None:
                bd.append((sp_idx, sp_vd.lb, sp_vd.ub))
        fixed[sp_v.name] = (indexed, fx)
        bounds[sp_v.name] = (indexed, bd)
    return SPSnapshot(fixed, bounds)


# Snapshot of the reference model shared between the runs that receive the same
# ``params`` object: id(params) -> (weak ref to params, key, SPSnapshot).  By id
# and not as a weak key because ``GTAPParameters`` is not hashable (dataclass with
# equality); the weak ref confirms that the id still belongs to that object and a
# finalizer deletes the entry when ``params`` dies.  Kept outside the attributes of
# ``params`` and of ``m``: the model cache serializes them, and its key digests all
# the attributes of ``params``.
_SHARED_SP_REF: dict[int, tuple[weakref.ref, str, Any]] = {}


def _shared_get(params, key: str):
    entry = _SHARED_SP_REF.get(id(params))
    if entry is None or entry[0]() is not params or entry[1] != key:
        return None
    return entry[2]


def _shared_put(params, key: str, snap) -> None:
    pid = id(params)
    if pid not in _SHARED_SP_REF:
        weakref.finalize(params, _SHARED_SP_REF.pop, pid, None)
    _SHARED_SP_REF[pid] = (weakref.ref(params), key, snap)


class SPReferenceCache:
    """The reference models (``SPSnapshot``) of one run: the base's is kept and
    reused while the closure does not change (the gtap check uses the same one), and
    shared with other runs on the same ``params`` object. Moved from the old Pyomo
    period recipe's preparer (PR 4 of gtap-on-core), with the same key and the same
    sharing."""

    def __init__(self, *, residual_region: str) -> None:
        self.residual_region = residual_region
        self._sp_ref = None
        self._sp_ref_closure = None

    def build(self, m, params, closure):
        """Snapshot (``SPSnapshot``) of the one-period model with ``closure``; the
        Pyomo model is released as soon as it is read."""
        return sp_snapshot(
            build_sp_reference(
                params.sets, params, closure, self.residual_region, model=m
            )
        )

    def cached(self, m, params, closure, period: str):
        """Snapshot of the one-period model with ``closure``.  The base's is kept
        and reused while the closure does not change (the gtap check uses the same
        one); one built for another closure is used and discarded.

        Also shared between runs on the SAME ``params`` object: the base
        calibration (on another ``m``) and the run each make their own cache, and
        built the same model twice (~46 s each on 20x41; identical, measured)."""
        if self._sp_ref is not None and sp_ref_reusable(self._sp_ref_closure, closure):
            _log.info(
                "%s period: reusing the base reference model (identical closure)",
                period,
            )
            return self._sp_ref
        key = self._shared_key(m, params, closure)
        snap = _shared_get(params, key) if key is not None else None
        if snap is not None:
            _log.info(
                "%s period: reusing the reference model of a previous run (same key)",
                period,
            )
        else:
            snap = self.build(m, params, closure)
            if key is not None:
                _shared_put(params, key, snap)
        if self._sp_ref is None:
            self._sp_ref, self._sp_ref_closure = snap, closure
        return snap

    def _shared_key(self, m, params, closure) -> str | None:
        """Key by CONTENT of everything that goes into the reference model (params,
        closure, residual region, model source and code), or ``None`` if it cannot
        be shared.

        From ``m``, ``build_sp_reference`` only reads the source (``_sp_source``,
        which ``EQUILIBRIA_GTAP_REF_MODEL`` overrides).  With an active
        ``@overwrite`` hook it is not shared: it changes the model and is not in the
        key (same as the model cache)."""
        import os

        from equilibria.blocks.gtap.fingerprint import fingerprint
        from equilibria.blocks.gtap.overwrite import overwrite

        if overwrite.unkeyed_active():
            return None
        return fingerprint(
            "sp_ref",
            params=params,
            closure=closure,
            residual_region=self.residual_region,
            sp_source=getattr(m, "_sp_source", None),
            ref_model_env=os.environ.get("EQUILIBRIA_GTAP_REF_MODEL"),
        )
