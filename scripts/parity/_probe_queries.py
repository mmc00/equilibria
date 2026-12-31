"""Read-only queries of the probe: levels of a point, residuals of a Pyomo model."""

from __future__ import annotations

from pyomo.environ import Constraint, value


def _idx_key(idx):
    if idx is None:
        return (None,)
    if isinstance(idx, tuple):
        return idx
    return (idx,)


def query_show(levels, var_names, region=None, index_filter=None):
    """[{var, idx, value}] of the named variables of ``{var: {idx: level}}``,
    optionally only the cells whose index holds ``region`` and ``index_filter``."""
    wanted = {str(k) for k in (region, index_filter) if k is not None}
    return [
        {"var": name, "idx": idx, "value": level}
        for name in var_names
        for idx, level in levels.get(name, {}).items()
        if wanted <= {str(k) for k in idx}
    ]


def query_residuals(model, top_n=15, family=None, period=None):
    """Return [{eq, idx, resid}] = |body - target|, sorted desc. With ``period``,
    only that period's active rows of a multi-period model (period last in the
    index), ``idx`` without the period."""
    rows = []
    for c in model.component_objects(Constraint, active=True):
        if family is not None and c.local_name != family:
            continue
        for idx in c:
            con = c[idx]
            if period is not None:
                if isinstance(idx, tuple):
                    if not idx or idx[-1] != period:
                        continue
                    idx = idx[:-1]
                elif idx == period:
                    idx = ()
                else:
                    continue
                if not con.active:
                    continue
            try:
                body = value(con.body)
                lo = con.lower
                up = con.upper
                tgt = (
                    value(lo)
                    if lo is not None
                    else (value(up) if up is not None else 0.0)
                )
                rows.append({"eq": c.local_name, "idx": idx, "resid": abs(body - tgt)})
            except Exception:
                pass
    rows.sort(key=lambda r: r["resid"], reverse=True)
    return rows[:top_n]
