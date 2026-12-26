"""GTAP Parameters (Standard GTAP 7)

This module defines all GTAP model parameters following the GTAP Standard 7 implementation.
Reference: GTAP 7 standard sources (EQUILIBRIA_CGE_BABEL_DIR), standard_gtap_7/model.gms

Parameters include:
- Elasticities (substitution, transformation)
- Benchmark SAM values
- Tax rates
- Share parameters (from calibration)
- Technical change parameters
"""

from __future__ import annotations

import contextlib
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, ClassVar

from equilibria.babel.gdx.gdxdump import (
    read_parameter_with_gdxdump,
    read_variable_levels_with_gdxdump,
)
from equilibria.babel.gdx.reader import read_gdx, read_parameter_values

# Definidas en blocks/gtap/agents.py (la capa baja que tambien las usa) y
# re-exportadas aqui, que es donde las buscan los consumidores existentes.
# Antes vivian aqui y obligaban a blocks/gtap/_derived_params.py a importar
# hacia arriba, blocks -> templates.
from equilibria.blocks.gtap._cd import UnitSigma, check_unit_sigma
from equilibria.blocks.gtap.agents import (  # noqa: F401
    GTAP_FINAL_DEMAND_AGENTS,
    GTAP_GOVERNMENT_AGENT,
    GTAP_HOUSEHOLD_AGENT,
    GTAP_INVESTMENT_AGENT,
    GTAP_MARGIN_AGENT,
)
from equilibria.blocks.gtap.factor_wedge import (  # noqa: F401  (re-export)
    VaSubsidyBasis,
    check_basis,
    factor_wedge_rates,
    pf_bench,
    pfa_bench,
)
from equilibria.templates.gtap.gtap_equilibrium import GTAPEquilibriumSnapshot
from equilibria.templates.gtap.gtap_sets import GTAPSets
from equilibria.templates.gtap.gtap_std7_mapping import (
    get_benchmark_parameter_name,
    get_elasticity_parameter_name,
    get_tax_parameter_name,
    reorder_parameter_keys,
)


def activity_output_flag(benchmark: Any, activities: Any) -> set[tuple[str, str]]:
    """xFlag(r, a): the (region, activity) cells with output, ``sum_i makb > 0``
    (the GDX ``vom``, cal.gms). Keyed by activity: ``vom_i`` and the HAR ``VOSB`` are
    by commodity and never stand in for it (with activity names other than the
    commodity names nothing would match and every xp / va / nd would be fixed). With
    no make flow, the entries of ``vom`` whose second key is an activity."""
    vom: dict[tuple[str, str], float] = {}
    for (r, a, _i), val in (getattr(benchmark, "makb", {}) or {}).items():
        if val is not None and abs(float(val)) > 1e-12:
            vom[(r, a)] = vom.get((r, a), 0.0) + float(val)
    if not vom:
        acts = set(activities or [])
        vom = {
            k: float(x)
            for k, x in (getattr(benchmark, "vom", {}) or {}).items()
            if x is not None and k[1] in acts
        }
    return {k for k, x in vom.items() if x > 0}


def _vosb_by_activity(
    vosb: dict[tuple[str, str], float], makb: dict[tuple[str, str, str], float]
) -> dict[tuple[str, str], float]:
    """``VOSB(r, i)`` under the key of the one activity making ``i``, when the make
    flows pair activities and commodities one to one; otherwise nothing (a commodity
    total is not an activity's output, and ``vom`` then stays empty as for the HAR
    datasets without ``VOSB``)."""
    pairs = {(a, i) for (_r, a, i), v in makb.items() if v and abs(float(v)) > 1e-12}
    by_comm: dict[str, set[str]] = defaultdict(set)
    by_act: dict[str, set[str]] = defaultdict(set)
    for a, i in pairs:
        by_comm[i].add(a)
        by_act[a].add(i)
    if any(len(x) != 1 for x in (*by_comm.values(), *by_act.values())):
        return {}
    return {
        (r, next(iter(by_comm[i]))): v for (r, i), v in vosb.items() if i in by_comm
    }


@dataclass
class GTAPElasticities:
    """Elasticity parameters for GTAP model.

    Key elasticities:
    - esubva: CES elasticity between value-added and intermediate demand
    - esubt: CES elasticity between primary factors and intermediates (top production nest)
    - esubd: CES elasticity between domestic and imported goods (top Armington)
    - esubm: CES elasticity across import sources (bottom Armington)
    - etrae: CET elasticity for factor mobility across sectors
    - omegax: CET elasticity between domestic sales and exports
    - omegaw: CET elasticity across export destinations
    """

    # Production elasticities
    esubva: dict[tuple[str, str], float] = field(default_factory=dict)  # (r, a)
    esubt: dict[tuple[str, str], float] = field(default_factory=dict)  # (r, a)
    esubd: dict[tuple[str, str], float] = field(default_factory=dict)  # (r, i)

    # Trade elasticities - Armington
    esubm: dict[tuple[str, str], float] = field(default_factory=dict)  # (r, i)

    # Trade elasticities - CET
    omegax: dict[tuple[str, str], float] = field(default_factory=dict)  # (r, i)
    omegaw: dict[tuple[str, str], float] = field(default_factory=dict)  # (r, i)
    omegas: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, a) - activity transformation
    sigmas: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, i) - commodity aggregation
    etraq: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, a) - source for omegas
    esubq: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, i) - source for sigmas

    # Factor mobility elasticities
    etrae: dict[str, float] = field(default_factory=dict)  # f
    omegaf: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, f) CET factor mobility
    etaff: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) sector-specific supply

    # Demand elasticities
    esubg: dict[str, float] = field(default_factory=dict)  # r (government)
    esubi: dict[str, float] = field(default_factory=dict)  # r (investment)
    rorflex: dict[str, float] = field(
        default_factory=dict
    )  # r (foreign capital flexibility, GAMS rorFlex)
    esubc: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, h) consumption
    incpar: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, i) CDE expansion parameter
    subpar: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, i) CDE substitution parameter

    # Transport margins
    sigmam: dict[str, float] = field(default_factory=dict)  # m

    # Nested CES elasticities for the ND/VA blocks
    sigmap: dict[tuple[str, str], float] = field(default_factory=dict)
    sigmand: dict[tuple[str, str], float] = field(default_factory=dict)
    sigmav: dict[tuple[str, str], float] = field(default_factory=dict)
    # {nest: {cell: value before the guard}} of the production cells the #192 guard
    # moved from 1 to 1.01 at load (closure-blind); unit_sigma="gempack" puts them
    # back (GTAPParameters.set_unit_sigma).
    _unit_guarded: dict[str, dict[tuple[str, str], float]] = field(
        default_factory=dict, repr=False
    )

    def load_from_gdx(self, gdx_path: Path, sets: GTAPSets) -> None:
        """Load elasticities from GDX file using GTAP Standard 7 native parameter names.

        Raises ``ValueError`` if one is missing or wrong (``gtap_data_checks``)."""
        from equilibria.templates.gtap.gtap_data_checks import check_elasticities_gdx

        gdx_data = read_gdx(gdx_path)
        check_elasticities_gdx(gdx_data, sets, gdx_path)

        # Load production elasticities (GTAP Std 7 already uses ESUBVA, ESUBD uppercase)
        self._load_parameter(
            gdx_data, gdx_path, "esubva", self.esubva, (sets.r, sets.a)
        )
        self._load_parameter(gdx_data, gdx_path, "esubt", self.esubt, (sets.r, sets.a))
        self._load_parameter(gdx_data, gdx_path, "esubd", self.esubd, (sets.r, sets.i))

        # Load trade elasticities
        self._load_parameter(gdx_data, gdx_path, "esubm", self.esubm, (sets.r, sets.i))
        self._load_parameter(
            gdx_data, gdx_path, "omegax", self.omegax, (sets.r, sets.i)
        )
        self._load_parameter(
            gdx_data, gdx_path, "omegaw", self.omegaw, (sets.r, sets.i)
        )
        self._load_parameter(
            gdx_data, gdx_path, "omegas", self.omegas, (sets.r, sets.a)
        )
        self._load_parameter(
            gdx_data, gdx_path, "sigmas", self.sigmas, (sets.r, sets.i)
        )
        self._load_parameter(gdx_data, gdx_path, "etraq", self.etraq, (sets.r, sets.a))
        self._load_parameter(gdx_data, gdx_path, "esubq", self.esubq, (sets.r, sets.i))

        # Load factor mobility
        self._load_parameter(gdx_data, gdx_path, "etrae", self.etrae, (sets.f,))
        self._load_parameter(
            gdx_data, gdx_path, "omegaf", self.omegaf, (sets.r, sets.f)
        )
        self._load_parameter(
            gdx_data, gdx_path, "etaff", self.etaff, (sets.r, sets.f, sets.a)
        )

        # Load demand elasticities
        self._load_parameter(gdx_data, gdx_path, "esubg", self.esubg, (sets.r,))
        self._load_parameter(gdx_data, gdx_path, "esubi", self.esubi, (sets.r,))
        self._load_parameter(
            gdx_data, gdx_path, "incpar", self.incpar, (sets.r, sets.i)
        )
        self._load_parameter(
            gdx_data, gdx_path, "subpar", self.subpar, (sets.r, sets.i)
        )

        # Nested CES elasticities
        self._load_parameter(
            gdx_data, gdx_path, "sigmap", self.sigmap, (sets.r, sets.a)
        )
        self._load_parameter(
            gdx_data, gdx_path, "sigmand", self.sigmand, (sets.r, sets.a)
        )
        self._load_parameter(
            gdx_data, gdx_path, "sigmav", self.sigmav, (sets.r, sets.a)
        )

        # Populate nested CES elasticities from the production elasticities
        self.initialize_nested_elasticities(sets)

    def override_omegas_sigmas_from_gdx(self, gdx_path: Path, sets: GTAPSets) -> None:
        """Override only make-aggregation elasticities from a calibration GDX.

        This is used to mirror GAMS COMP-calibrated values for:
        - omegas(r,a): activity transformation elasticity
        - sigmas(r,i): commodity aggregation elasticity
        """
        gdx_data = read_gdx(gdx_path)

        override_omegas: dict[tuple[str, str], float] = {}
        override_sigmas: dict[tuple[str, str], float] = {}
        self._load_parameter(
            gdx_data, gdx_path, "omegas", override_omegas, (sets.r, sets.a)
        )
        self._load_parameter(
            gdx_data, gdx_path, "sigmas", override_sigmas, (sets.r, sets.i)
        )

        if override_omegas:
            self.omegas.update(override_omegas)
        if override_sigmas:
            self.sigmas.update(override_sigmas)

    def _load_parameter(
        self,
        gdx_data: dict,
        gdx_path: Path,
        name: str,
        target: dict,
        index_sets: tuple[Sequence[str], ...] = (),
    ) -> None:
        """Load a single elasticity parameter using GTAP Standard 7 native names.

        Args:
            gdx_data: GDX data dictionary
            gdx_path: Path to GDX file for gdxdump fallback
            name: Internal parameter name (lowercase like 'esubva', 'esubd')
            target: Target dictionary to populate
            index_sets: Tuple of index sets for key validation
        """
        # Convert internal name to GTAP Std 7 name
        gtap_name = get_elasticity_parameter_name(name)

        values: dict[tuple[str, ...], float] = {}
        with contextlib.suppress(KeyError, ValueError):
            values = read_parameter_values(gdx_data, gtap_name)

        if not values:
            values = read_parameter_with_gdxdump(gdx_path, gtap_name)

        # Reorder keys if needed
        if values:
            values = reorder_parameter_keys(gtap_name, values)

        if values:
            normalized_sets = tuple(set(index) for index in index_sets)
            for raw_key, raw_value in values.items():
                if raw_value is None:
                    continue
                try:
                    numeric = float(raw_value)
                except (TypeError, ValueError):
                    continue
                key_tuple = (
                    tuple(raw_key)
                    if isinstance(raw_key, tuple)
                    else (raw_key,)
                    if raw_key
                    else ()
                )
                normalized_key = self._align_key(key_tuple, index_sets, normalized_sets)
                target[normalized_key] = numeric

    def _align_key(
        self,
        key_tuple: tuple[str, ...],
        index_sets: tuple[Sequence[str], ...],
        normalized_sets: tuple[set, ...],
    ) -> tuple[str, ...]:
        if not index_sets or len(key_tuple) != len(index_sets):
            return key_tuple
        aligned: list[str] = []
        used_indices: set[int] = set()
        for set_idx, desired in enumerate(normalized_sets):
            found = None
            for element_idx, element in enumerate(key_tuple):
                if element_idx in used_indices:
                    continue
                if element in desired:
                    found = element
                    used_indices.add(element_idx)
                    break
            if found is None:
                return key_tuple
            aligned.append(found)
        return tuple(aligned)

    def _broadcast_index_tuples(
        self,
        labels: tuple[str, ...],
        expected_dim: int,
        membership_sets: list[set],
        index_sets: tuple[list[str], ...],
    ) -> list[tuple[str, ...]]:
        if expected_dim == 2 and len(labels) == 1:
            label = labels[0]
            if label in membership_sets[1]:
                return [(region, label) for region in index_sets[0]]
            if label in membership_sets[0]:
                return [(label, other) for other in index_sets[1]]
        return []

    def calibrate_from_comp_gdx(self, comp_gdx: Path, sets: GTAPSets) -> None:
        """Estimate sigm* elasticities using the COMP GDX time series."""
        va_series = self._series_from_gdx(comp_gdx, "va", (0, 1))
        nd_series = self._series_from_gdx(comp_gdx, "nd", (0, 1))
        pva_series = self._series_from_gdx(comp_gdx, "pva", (0, 1))
        pnd_series = self._series_from_gdx(comp_gdx, "pnd", (0, 1))

        self._calibrate_sigmap(va_series, nd_series, pnd_series, pva_series)

        xa_raw = read_variable_levels_with_gdxdump(comp_gdx, "xa")
        pa_raw = read_variable_levels_with_gdxdump(comp_gdx, "pa")
        xa_series = self._aggregate_series(xa_raw, (0, 2))
        price_pa = self._weighted_average(pa_raw, xa_raw, (0, 2))
        self._calibrate_sigmand(nd_series, xa_series, pnd_series, price_pa)

        xf_raw = read_variable_levels_with_gdxdump(comp_gdx, "xf")
        pf_raw = read_variable_levels_with_gdxdump(comp_gdx, "pf")
        total_xf = self._aggregate_series(xf_raw, (0, 2))
        share_xf = self._factor_share_series(xf_raw, total_xf)
        price_ratio_pf = self._pf_over_pva(pf_raw, pva_series)
        self._calibrate_sigmav(share_xf, price_ratio_pf)

    def _calibrate_sigmap(self, va_series, nd_series, pnd_series, pva_series) -> None:
        for key, va_data in va_series.items():
            nd_data = nd_series.get(key)
            if not nd_data:
                continue
            price_data = self._price_ratio(
                pnd_series.get(key, {}), pva_series.get(key, {})
            )
            share_series = self._ratios(va_data, nd_data)
            sigma = self._estimate_sigma_from_series(share_series, price_data)
            if sigma is not None:
                self.sigmap[key] = sigma

    def _calibrate_sigmand(self, nd_series, xa_series, pnd_series, pa_series) -> None:
        for key, nd_data in nd_series.items():
            xa_data = xa_series.get(key)
            if not xa_data:
                continue
            share_series = self._ratios(nd_data, xa_data)
            price_data = self._price_ratio(
                pnd_series.get(key, {}), pa_series.get(key, {})
            )
            sigma = self._estimate_sigma_from_series(share_series, price_data)
            if sigma is not None:
                self.sigmand[key] = sigma

    def _calibrate_sigmav(self, share_xf, price_ratio_pf) -> None:
        factor_sigmas: dict[tuple[str, str], list[float]] = defaultdict(list)
        for (r, f, a), share_series in share_xf.items():
            price_series = price_ratio_pf.get((r, f, a))
            if not price_series:
                continue
            sigma = self._estimate_sigma_from_series(share_series, price_series)
            if sigma is not None:
                factor_sigmas[(r, a)].append(sigma)

        for key, values in factor_sigmas.items():
            if values:
                self.sigmav[key] = median(values)

    def _series_from_gdx(
        self, gdx_path: Path, var_name: str, prefix_indices: tuple[int, ...]
    ) -> dict[tuple[str, ...], dict[str, float]]:
        raw = read_variable_levels_with_gdxdump(gdx_path, var_name)
        series: dict[tuple[str, ...], dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for key, value in raw.items():
            prefix = tuple(key[idx] for idx in prefix_indices)
            time_label = key[-1]
            series[prefix][time_label] += value
        return series

    def _aggregate_series(
        self, raw_data: dict, prefix_indices: tuple[int, ...]
    ) -> dict[tuple[str, ...], dict[str, float]]:
        result: dict[tuple[str, ...], dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for key, value in raw_data.items():
            prefix = tuple(key[idx] for idx in prefix_indices)
            time_label = key[-1]
            result[prefix][time_label] += value
        return result

    def _weighted_average(
        self, price_data: dict, weight_data: dict, prefix_indices: tuple[int, ...]
    ) -> dict[tuple[str, ...], dict[str, float]]:
        numerators: dict[tuple[str, ...], dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        denominators: dict[tuple[str, ...], dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for key, price in price_data.items():
            prefix = tuple(key[idx] for idx in prefix_indices)
            time_label = key[-1]
            weight = weight_data.get(key)
            if weight is None:
                continue
            numerators[prefix][time_label] += price * weight
            denominators[prefix][time_label] += weight
        averages: dict[tuple[str, ...], dict[str, float]] = defaultdict(dict)
        for prefix, times in numerators.items():
            for time_label, num in times.items():
                denom = denominators[prefix].get(time_label, 0.0)
                if denom > 0:
                    averages[prefix][time_label] = num / denom
        return averages

    def _factor_share_series(
        self, xf_raw: dict, totals: dict[tuple[str, ...], dict[str, float]]
    ) -> dict[tuple[str, str, str], dict[str, float]]:
        shares: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
        for key, value in xf_raw.items():
            r, f, a, time_label = key
            total = totals.get((r, a), {}).get(time_label, 0.0)
            if total > 0:
                shares[(r, f, a)][time_label] = value / total
        return shares

    def _pf_over_pva(
        self, pf_raw: dict, pva_series: dict[tuple[str, ...], dict[str, float]]
    ) -> dict[tuple[str, str, str], dict[str, float]]:
        ratios: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
        for key, pf_value in pf_raw.items():
            r, f, a, time_label = key
            pva_value = pva_series.get((r, a), {}).get(time_label)
            if pva_value and pva_value > 0:
                ratios[(r, f, a)][time_label] = pf_value / pva_value
        return ratios

    def _ratios(
        self, num_series: dict[str, float], denom_series: dict[str, float]
    ) -> dict[str, float]:
        ratios: dict[str, float] = {}
        for time_label, num in num_series.items():
            denom = denom_series.get(time_label)
            if denom and denom > 0:
                ratios[time_label] = num / denom
        return ratios

    def _price_ratio(
        self, numerator: dict[str, float], denominator: dict[str, float]
    ) -> dict[str, float]:
        ratio: dict[str, float] = {}
        for time_label, num in numerator.items():
            denom = denominator.get(time_label)
            if denom and denom > 0:
                ratio[time_label] = num / denom
        return ratio

    def _estimate_sigma_from_series(
        self, share_series: dict[str, float], price_series: dict[str, float]
    ) -> float | None:
        time_order = {"base": 1, "t0": 1, "check": 2, "shock": 3}
        common_times = sorted(
            set(share_series.keys()) & set(price_series.keys()),
            key=lambda label: time_order.get(label, float("inf")),
        )
        sigmas: list[float] = []
        for i in range(len(common_times) - 1):
            t1 = common_times[i]
            t2 = common_times[i + 1]
            share1 = share_series[t1]
            share2 = share_series[t2]
            price1 = price_series[t1]
            price2 = price_series[t2]
            if (
                share1 <= 0
                or share2 <= 0
                or price1 <= 0
                or price2 <= 0
                or price1 == price2
            ):
                continue
            try:
                sigmas.append(math.log(share2 / share1) / math.log(price2 / price1))
            except (ValueError, ZeroDivisionError):
                continue
        if not sigmas:
            return None
        return median(sigmas)

    def load_from_har(self, default_path: Path, sets: GTAPSets) -> None:
        """Load elasticities from a GEMPACK default.prm file."""
        from equilibria.babel.har import read_har
        from equilibria.templates.gtap.gtap_data_checks import check_elasticities
        from equilibria.templates.gtap.gtap_parameters import GTAPBenchmarkValues

        har = read_har(default_path)
        check_elasticities(har, sets, default_path)

        def _h(
            header: str,
            set_order: list,
            reorder: tuple | None,
            *,
            keep_zeros: bool = False,
        ) -> dict:
            # keep_zeros va por header, NO para todos. Prenderlo aca adentro lo
            # aplicaba a los 12 y cambiaba el significado de "clave ausente" para
            # los otros 11: ESBT/ESBQ/ESBI son todo ceros en nus333, asi que
            # pasaban de ausentes a presentes-en-0.0, y los consumidores no usan
            # el mismo default (path_capi.py:425 y calibration_compare.py:250
            # ponen 1.0; gtap_model_equations.py:1640 pone 0.0) => 1.0 -> 0.0 en
            # dos call sites. Medido. Solo SUBP necesita conservar el cero.
            return GTAPBenchmarkValues._har_to_dict(
                har, header, sets, set_order, reorder, scale=1.0, keep_zeros=keep_zeros
            )

        r10 = (1, 0)

        self.esubd.update(_h("ESBD", ["COMM", "REG"], r10))
        self.esubm.update(_h("ESBM", ["COMM", "REG"], r10))
        self.esubva.update(_h("ESBV", ["ACTS", "REG"], r10))
        self.esubt.update(_h("ESBT", ["ACTS", "REG"], r10))
        self.etraq.update(_h("ETRQ", ["ACTS", "REG"], r10))
        self.esubq.update(_h("ESBQ", ["COMM", "REG"], r10))
        self.incpar.update(_h("INCP", ["COMM", "REG"], r10))
        # En un .prm un cero de SUBPAR es un valor con significado, no ausencia de
        # dato: SUBPAR=0 es Cobb-Douglas (Burfisher 3e nota 5, pag. 126 — "all
        # substitution parameters as zero"). Descartarlo dejaba subpar VACIO y el
        # modelo caia al default 1.0, o sea el caso "Cobb-Douglas" corria con
        # bh=1.0. INCP no lo necesita: no tiene un solo cero en ningun dataset.
        self.subpar.update(_h("SUBP", ["COMM", "REG"], r10, keep_zeros=True))
        if "SUBP" not in har:
            # Sin el header, subpar queda vacio y cada bh cae al default 1.0, que
            # es CDE — indistinguible de un .prm que pida SUBPAR=1 a proposito.
            # Un dataset Cobb-Douglas de verdad correria CDE en silencio, que es
            # exactamente el bug que keep_zeros arregla un nivel mas abajo.
            import warnings

            warnings.warn(
                f"{default_path.name} no trae el header SUBP: subpar queda vacio y "
                "bh cae al default 1.0 (CDE) para todas las celdas. Si el dataset "
                "era Cobb-Douglas (SUBPAR=0), va a correr la forma funcional "
                "equivocada sin avisar de nuevo.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.esubg.update(_h("ESBG", ["REG"], None))
        self.esubi.update(_h("ESBI", ["REG"], None))
        self.rorflex.update(_h("RFLX", ["REG"], None))
        self.sigmam.update(_h("ESBS", ["MARG"], None))

        # ETRE: (ENDW, REG) in HAR, but etrae is keyed only by factor (f).
        # Values may be 0.0 (mobile factor) — load including zeros.
        if "ETRE" in har:
            etre_arr = har["ETRE"].array  # (ENDW, REG)
            for if_, f in enumerate(sets.f):
                vals = [float(etre_arr[if_, ir]) for ir in range(len(sets.r))]
                self.etrae[f] = sum(vals) / len(vals) if vals else 0.0

        self.initialize_nested_elasticities(sets)

    def guard_unit_production_elasticities(self) -> None:
        """sigmap, sigmand and sigmav equal to 1 become 1.01 (cal.gms, #192).

        At exactly 1 the power-form price equations pxeq, pndeq and pvaeq reduce to
        1 = 1 and stop pinning px, pnd and pva. cal.gms treats sigmag, sigmai and
        sigmamg the same way.
        """
        for name in ("sigmap", "sigmand", "sigmav"):
            nest = getattr(self, name)
            for key, value in nest.items():
                if value == 1.0:
                    nest[key] = 1.01
                    self._guard_record().setdefault(name, {})[key] = value

    def restore_unit_production_elasticities(self) -> int:
        """Undo the guard above (``unit_sigma="gempack"``): every cell it moved to 1.01
        and that still holds 1.01 goes back to 1. Returns the number restored; the
        record is cleared."""
        restored = 0
        record = self._guard_record()
        for name, cells in record.items():
            nest = getattr(self, name)
            for key, value in cells.items():
                if nest.get(key) == 1.01:
                    nest[key] = value
                    restored += 1
        record.clear()
        return restored

    def keep_unit_production_guard(self) -> None:
        """Make the guard's 1.01 deliberate (the stand-in of an A/B run): a later
        ``set_unit_sigma("gempack")`` no longer restores those cells."""
        self._guard_record().clear()

    def _guard_record(self) -> dict[str, dict[tuple[str, str], float]]:
        # an object unpickled from before the field existed has no attribute
        return self.__dict__.setdefault("_unit_guarded", {})

    @staticmethod
    def require_non_unit_production_sigma(
        nest: str, r: str, a: str, sigma: float
    ) -> None:
        """Refuse a production nest at sigma = 1: its price equation would read
        1 = 1 and stop pinning its price (#192). The guard above prevents it."""
        if abs(1.0 - sigma) < 1e-8:
            raise ValueError(
                f"{nest}[{r},{a}] = {sigma}: production nests at sigma = 1 leave "
                "their price free (#192); call guard_unit_production_elasticities()"
            )

    def initialize_nested_elasticities(self, sets: GTAPSets) -> None:
        """Ensure sigmap, sigmand and sigmav cover every (region, activity)."""
        default_value = 1.0
        for r in sets.r:
            for a in sets.a:
                # GAMS cal.gms:
                #   sigmap  <- esubt(a,r) by default
                #   sigmand <- sigmap by default
                #   sigmav  <- esubva(a,r) by default
                sigmap_default = float(self.esubt.get((r, a), 0.0))
                sigmap_value = self.sigmap.get((r, a), sigmap_default)
                self.sigmap[(r, a)] = sigmap_value
                self.sigmand[(r, a)] = self.sigmand.get((r, a), sigmap_value)
                self.sigmav[(r, a)] = self.sigmav.get(
                    (r, a), self.esubva.get((r, a), default_value)
                )
        self.guard_unit_production_elasticities()

        # Populate GTAP equation-level elasticities used in model.gms blocks.
        # If not explicitly present in GDX, map from available calibrated elasticities.
        for r in sets.r:
            for a in sets.a:
                if (r, a) in self.omegas:
                    continue
                # GAMS getData.gms: omegas(r,a) = -etraq(a,r)
                etraq_val = self.etraq.get((r, a))
                if etraq_val is not None:
                    self.omegas[(r, a)] = -float(etraq_val)
                    continue
                self.omegas[(r, a)] = self.sigmap.get((r, a), default_value)
        for r in sets.r:
            for i in sets.i:
                if (r, i) not in self.sigmas:
                    # GAMS getData.gms:
                    # sigmas(r,i) = inf$(esubq(i,r)=0) + (1/esubq(i,r))$(esubq(i,r)<>0)
                    esubq_val = float(self.esubq.get((r, i), 0.0) or 0.0)
                    if abs(esubq_val) <= 1e-12:
                        self.sigmas[(r, i)] = float("inf")
                    else:
                        self.sigmas[(r, i)] = 1.0 / esubq_val
                    # Fallback to legacy mapping only if derivative mapping produced NaN.
                    if math.isnan(self.sigmas[(r, i)]):
                        self.sigmas[(r, i)] = self.esubd.get((r, i), 2.0)
                self.omegax[(r, i)] = self.omegax.get((r, i), float("inf"))
                self.omegaw[(r, i)] = self.omegaw.get((r, i), float("inf"))


@dataclass
class GTAPCalibratedShares:
    """GAMS-style calibrated share parameters.

    These parameters are calibrated from benchmark SAM data to ensure
    the benchmark is an exact solution of the CES/CET equations.

    Following GAMS cal.gms lines 724-730:
    - and: ND bundle share parameter (calibrated with sigmap)
    - ava: VA bundle share parameter (calibrated with sigmap)
    - io: Input-output coefficients wrt ND (calibrated with sigmand)
    - af: Factor shares wrt VA (calibrated with sigmav)
    - gx: CET share parameter for commodity supply (calibrated with omegas)
    """

    # Production shares (GAMS: and, ava)
    and_param: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, a) - ND bundle share
    ava_param: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, a) - VA bundle share

    # IO coefficients (GAMS: io)
    io_param: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, a) - IO coefficient

    # Factor shares (GAMS: af)
    af_param: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - Factor share

    # Make shares (GAMS: gx)
    gx_param: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, a, i) - CET output share

    # Recalibrated price inits for non-standard elasticities (e.g. altertax CD).
    # Empty dict → model falls back to initialize=1.0 (correct for standard GTAP).
    # Populated by apply_altertax_elasticities so that pva/pnd initialise at the
    # CD-consistent value: pva = prod_f(pfa_bench)^af, pnd = prod_i(pa_bench)^io.
    pva_bench: dict[tuple[str, str], float] = field(default_factory=dict)  # (r, a)
    pnd_bench: dict[tuple[str, str], float] = field(default_factory=dict)  # (r, a)

    def calibrate_from_benchmark(
        self,
        benchmark: GTAPBenchmarkValues,
        elasticities: GTAPElasticities,
        sets: GTAPSets,
        taxes: GTAPTaxRates | None = None,
        va_subsidy_basis: VaSubsidyBasis = "gams",
    ) -> None:
        """Calibrate all share parameters from benchmark data.

        This follows GAMS cal.gms calibration logic (lines 724-730).
        All prices are assumed = 1.0 in benchmark (GAMS convention).
        ``va_subsidy_basis`` picks the factor-subsidy sign (see
        :func:`factor_wedge_rates`).
        """
        # All benchmark prices are normalized to 1.0 except the pre-tax make
        # price, which uses the output tax wedge when available so the GTAP
        # make equations start from the same tax-adjusted normalization as GAMS.
        px = pnd = pva = pa = 1.0

        def _pf_bench(r: str, f: str, a: str) -> float:
            return pf_bench(taxes, r, f, a)

        def _pfa_bench(r: str, f: str, a: str) -> float:
            # pfa = pf*(1+fctts+fcttx) (GAMS cal.gms:23902). Two factor wedges:
            #
            # fcttx (factor TAX) sources from taxes.rtf (HAR RTIN, factor-keyed).
            #
            # fctts (factor SUBSIDY) = -inScale*fbep/(pf*xf) (cal.gms:162). At the
            # benchmark xf = evfb/pf, so pf*xf = evfb and this reduces to
            # fctts = -fbep/evfb (both already inScale-scaled by the loader).
            # fbep (HAR FBEP, "Gross factor-based subsidy payments") is genuinely
            # large and nonzero for subsidized factors — Land/Capital/labor of
            # agricultural sectors (162 cells in gtap7_15x10 on GTAP 10A, ~177 on
            # the GTAP 11 data: EU/US farm & land subsidies). Previously
            # hardcoded to 0 here (mirroring getData.gms's
            # own `fbep=0` default, which carries a GAMS source comment "FIX THIS
            # — inconsistency in FBEP/FTRV handling"); that zeroed fctts and
            # understated pfa→va→xp→gx for ag factors, producing the
            # eq_po/eq_nd/eq_va/eq_xfeq residuals (~0.1-0.24 at the GAMS seed)
            # that made PATH/IPOPT diverge on gtap7_15x10 (GTAP 11). Verified on
            # the GTAP 11 15x10: -fbep/evfb reproduced GAMS's fctts
            # (EU_28,Land,OtherCrops=0.510902) exactly.
            # Con gtap7_gempack, fctts = +fbep/evfb (la cuna de los datos).
            # One definition (blocks/gtap/factor_wedge.pfa_bench): the exact CD
            # price dual of the VA nest takes its constant from the same price.
            return pfa_bench(benchmark, taxes, r, f, a, va_subsidy_basis)

        # Calculate intermediate values needed for calibration
        nd_values = {}  # ND bundle values
        va_values = {}  # VA bundle values
        xp_values = {}  # Production values
        xa_values = {}  # Armington demand values
        xf_values = {}  # Factor demand values

        # Calculate ND, VA, XP from benchmark
        for r in sets.r:
            for a in sets.a:
                # Value added (sum of factor payments)
                # Match GAMS initialization (cal.gms): xf=EVFB/pf, pfa=pf*(1+fcttx),
                # va=sum(pfa*xf)/pva => at pva=pf=1: va contribution=EVFB*(1+fcttx).
                # fcttx sources from taxes.rtf (HAR RTIN, factor-keyed) — CONVERT-verified
                # (comp.gms regenerated fresh from today's code, matching the fresh GDX's
                # own generation): GAMS's real xpeq(EU_28,Services) coefficient is
                # 1.0546777000957692, matching this formula to 8-9 sig figs (vs 1.1699 for
                # fcttx=0). A PRIOR CONVERT check on the STALE committed comp.gms (never
                # regenerated after 2f41b31's CDE-elasticity fix) wrongly showed fcttx=0 —
                # that .gms didn't correspond to the fresh GDX's generation at all, so the
                # comparison was apples-to-oranges. Always regenerate comp.gms fresh before
                # trusting CONVERT against a regenerated fixture.
                # va = sum_f(pfa*xf) = sum_f evfb*(1+fctts+fcttx) at benchmark
                # (pf*xf=evfb, pfa=pf*(1+fctts+fcttx)). MUST include fctts (factor
                # subsidy = -fbep/evfb) — it is large for ag Land/Capital/labor
                # and dropping it understated va→xp→gx (gx≈1 instead of 0.724 for
                # EU_28,OtherCrops on the GTAP 11 15x10), the root of gtap7_15x10's
                # ag-sector eq_po/eq_nd/eq_va residuals there. Same fbep/evfb term
                # as _pfa_bench.
                va_val = 0.0
                for f in sets.f:
                    evfb_val = float(
                        benchmark.evfb.get((r, f, a), benchmark.vfm.get((r, f, a), 0.0))
                        or 0.0
                    )
                    if evfb_val <= 0.0:
                        continue
                    # fctts = -fbep/evfb con gams, +fbep/evfb con gtap7_gempack
                    # (subsidy), fcttx = ftrv/evfb (tax) —
                    # the two faithful factor-wedge sources (HAR FBEP/FTRV),
                    # NOT rtf=evfp/evfb-1 (which conflates them into a wrong net).
                    fcttx, fctts = factor_wedge_rates(
                        benchmark, r, f, a, va_subsidy_basis
                    )
                    va_val += evfb_val * (1.0 + fctts + fcttx)
                if va_val > 0:
                    va_values[(r, a)] = va_val

                # Intermediate demand bundle at purchaser prices (GAMS-consistent):
                # nd = sum_i pa*xa, where pa*xa corresponds to vdfp + vmfp in benchmark values.
                nd_val = sum(
                    benchmark.vdfp.get((r, i, a), 0.0)
                    + benchmark.vmfp.get((r, i, a), 0.0)
                    for i in sets.i
                )
                if nd_val <= 0.0:
                    nd_val = sum(
                        benchmark.vdfm.get((r, i, a), 0.0)
                        + benchmark.vifm.get((r, i, a), 0.0)
                        for i in sets.i
                    )
                if nd_val <= 0.0:
                    nd_val = 0.0
                if nd_val > 0:
                    nd_values[(r, a)] = nd_val

                # Production value at purchaser prices (GAMS xp identity):
                # xp = sum_i(pdp*xd + pmp*xm) + sum_f(pfa*xf) = nd + va when prices are 1 at benchmark.
                xp_cost_val = nd_val + va_val

                # Fallbacks for sparse/missing cost blocks.
                xp_val = xp_cost_val
                if xp_val <= 0.0:
                    xp_val = benchmark.vom.get((r, a), 0.0)
                if xp_val <= 0.0:
                    outputs = sets.activity_commodities.get(a, [sets.a_to_i.get(a, a)])
                    xp_val = sum(benchmark.makb.get((r, a, i), 0.0) for i in outputs)

                if xp_val > 0:
                    xp_values[(r, a)] = xp_val

        # Calibrate AND and AVA (GAMS cal.gms lines 724-725)
        for r in sets.r:
            for a in sets.a:
                xp_val = xp_values.get((r, a), 0.0)
                if xp_val <= 0:
                    continue

                sigmap = elasticities.sigmap.get((r, a), 1.0)

                # and(r,a,t) = (nd.l/xp.l)*(pnd/px)**sigmap
                nd_val = nd_values.get((r, a), 0.0)
                if nd_val > 0:
                    price_ratio = pnd / px  # = 1.0
                    self.and_param[(r, a)] = (nd_val / xp_val) * (price_ratio**sigmap)

                # ava(r,a,t) = (va.l/xp.l)*(pva/px)**sigmap
                va_val = va_values.get((r, a), 0.0)
                if va_val > 0:
                    price_ratio = pva / px  # = 1.0
                    self.ava_param[(r, a)] = (va_val / xp_val) * (price_ratio**sigmap)

        # Calculate XA (Armington demand) for IO calibration
        for r in sets.r:
            for a in sets.a:
                for i in sets.i:
                    # Use purchaser-value intermediate demand for io calibration.
                    # This keeps xa and nd on the same valuation basis in the
                    # GAMS-style io identity.
                    domestic = benchmark.vdfp.get((r, i, a), 0.0)
                    imported = benchmark.vmfp.get((r, i, a), 0.0)
                    xa_val = domestic + imported
                    if xa_val > 0:
                        xa_values[(r, i, a)] = xa_val

        # Calibrate IO coefficients (GAMS cal.gms line 726)
        for r in sets.r:
            for a in sets.a:
                nd_val = nd_values.get((r, a), 0.0)
                if nd_val <= 0:
                    continue

                sigmand = elasticities.sigmand.get((r, a), 1.0)

                for i in sets.i:
                    xa_val = xa_values.get((r, i, a), 0.0)
                    if xa_val <= 0:
                        continue

                    # io(r,i,a,t) = (xa.l/nd.l)*(pa/pnd)**sigmand
                    # With purchaser-valued xa and nd and benchmark-normalized
                    # price indices, the price term is 1 at calibration point.
                    price_ratio = pa / pnd
                    self.io_param[(r, i, a)] = (xa_val / nd_val) * (
                        price_ratio**sigmand
                    )

        # Calculate XF (factor demand) values
        for r in sets.r:
            for f in sets.f:
                for a in sets.a:
                    vfm_val = float(
                        benchmark.evfb.get((r, f, a), benchmark.vfm.get((r, f, a), 0.0))
                        or 0.0
                    )
                    pf_val = _pf_bench(r, f, a)
                    xf_val = vfm_val / pf_val
                    if xf_val > 0:
                        xf_values[(r, f, a)] = xf_val

        # Calibrate AF (factor shares) (GAMS cal.gms line 727)
        for r in sets.r:
            for a in sets.a:
                va_val = va_values.get((r, a), 0.0)
                if va_val <= 0:
                    continue

                sigmav = elasticities.sigmav.get((r, a), 1.0)

                for f in sets.f:
                    xf_val = xf_values.get((r, f, a), 0.0)
                    if xf_val <= 0:
                        continue

                    # GAMS calibration uses the tax-inclusive factor price term
                    # in xfeq: af = (xf/va) * (M_PFA/pva)**sigmav.
                    # Here M_PFA maps to pfa = pf*(1+rtf), with pf from kappaf.
                    pfa_term = _pfa_bench(r, f, a)
                    price_ratio = pfa_term / max(pva, 1e-12)
                    self.af_param[(r, f, a)] = (xf_val / va_val) * (price_ratio**sigmav)

        # Calibrate GX (make shares) (GAMS cal.gms lines 729-731)
        for r in sets.r:
            for a in sets.a:
                xp_val = xp_values.get((r, a), 0.0)
                if xp_val <= 0:
                    continue

                # Get GAMS activity transformation elasticity omegas(r,a)
                omegas = elasticities.omegas.get((r, a), 1.0)
                output_tax = 0.0
                if taxes is not None:
                    output_tax = float(taxes.rto.get((r, a), 0.0) or 0.0)
                p = 1.0 / max(1.0 + output_tax, 1e-12)

                outputs = sets.activity_commodities.get(a, [sets.a_to_i.get(a, a)])
                for i in outputs:
                    x_val = benchmark.makb.get((r, a, i), 0.0)
                    if x_val <= 0:
                        continue

                    # GAMS cal.gms (lines 19391-19392): prdtx.l = makb/maks - 1 per
                    # commodity; p.l = ps/(1+prdtx) = 1/(1+prdtx).  Use this
                    # commodity-specific price so gx matches the GAMS calibration exactly.
                    # Fallback to activity-level rto when maks is unavailable.
                    maks_val = benchmark.maks.get((r, a, i), 0.0)
                    if maks_val > 0:
                        prdtx_i = x_val / maks_val - 1.0
                        p_rai_i = 1.0 / max(1.0 + prdtx_i, 1e-12)
                    else:
                        p_rai_i = p  # fallback: activity-level rto

                    if omegas != float("inf"):
                        # gx(r,a,i,t) = (x.l/xp.l)*(px/p.l)**omegas
                        price_ratio = px / max(p_rai_i, 1e-12)
                        self.gx_param[(r, a, i)] = (x_val / xp_val) * (
                            price_ratio**omegas
                        )
                    else:
                        # Perfect transformation: gx = value share
                        self.gx_param[(r, a, i)] = (p_rai_i * x_val) / (px * xp_val)


@dataclass
class GTAPBenchmarkValues:
    """Benchmark SAM values from GTAP data.

    These are the base year values used for calibration.
    """

    # Production and supply
    vom: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, a) - Output at market prices
    vom_i: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, i) - Output by commodity
    makb: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, a, i) - Make/output pairs (value)
    maks: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, a, i) - Make/output pairs (value) (alternative)

    # Factor payments
    vfm: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - Factor payments
    vfb: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, f) - Factor income
    evfb: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - Factor payments at basic prices
    evos: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - Factor remuneration net of direct tax
    fbep: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - Gross factor-based subsidy payments (HAR FBEP); GAMS fctts = -inScale*fbep/(pf*xf)
    ftrv: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - Gross factor employment tax revenue (HAR FTRV); GAMS fcttx = inScale*ftrv/(pf*xf) = ftrv/evfb
    ftrv_har: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - the FTRV header alone (ftrv above falls back to EVFP - EVFB); the gempack basis's tax
    vmfp: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, a) - Imported factors at purchaser prices?
    vmfb: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, a) - Factor payments imported

    # Intermediate demand
    vdfm: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, a) - Domestic intermediate
    vifm: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, a) - Imported intermediate
    vdfp: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, a) - Domestic intermediate at purchaser
    vdfb: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, a) - Domestic intermediate at basic
    vmpp: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, a) - ?
    vmpb: dict[tuple[str, str, str], float] = field(default_factory=dict)
    vdpp: dict[tuple[str, str, str], float] = field(default_factory=dict)
    vdpb: dict[tuple[str, str, str], float] = field(default_factory=dict)
    vdgp: dict[tuple[str, str], float] = field(default_factory=dict)
    vdgb: dict[tuple[str, str], float] = field(default_factory=dict)
    vmgp: dict[tuple[str, str], float] = field(default_factory=dict)
    vmgb: dict[tuple[str, str], float] = field(default_factory=dict)
    vdip: dict[tuple[str, str], float] = field(default_factory=dict)
    vdib: dict[tuple[str, str], float] = field(default_factory=dict)
    vmip: dict[tuple[str, str], float] = field(default_factory=dict)
    vmib: dict[tuple[str, str], float] = field(default_factory=dict)

    # Final demand - Private consumption
    vpm: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, i) - Private consumption

    # Final demand - Government
    vgm: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, i) - Government consumption

    # Final demand - Investment
    vim: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, i) - Investment demand

    # Trade flows
    vxmd: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, rp) - Exports (fob)
    vswd: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, rp) - Exports (fob, by source)
    vtwr: dict[tuple[str, str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, rp, m) - Transport margins
    vxsb: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, rp) - Exports at basic prices
    vfob: dict[tuple[str, str, str], float] = field(default_factory=dict)
    vcif: dict[tuple[str, str, str], float] = field(default_factory=dict)
    vmsb: dict[tuple[str, str, str], float] = field(default_factory=dict)
    vst: dict[tuple[str, str], float] = field(default_factory=dict)

    # Trade at market prices
    viws: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, rp) - Imports (cif)
    vims: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, rp) - Imports ( tariff)

    # Savings, depreciation, and population
    save: dict[str, float] = field(default_factory=dict)  # r - Net saving
    vdep: dict[str, float] = field(default_factory=dict)  # r - Capital depreciation
    vkb: dict[str, float] = field(default_factory=dict)  # r - Capital stock
    pop: dict[str, float] = field(default_factory=dict)  # r - Population

    # Income and savings
    yp: dict[str, float] = field(default_factory=dict)  # r - Private income
    yg: dict[str, float] = field(default_factory=dict)  # r - Government income

    def _resolve_final_demand_split(
        self,
        total_flow: float,
        domestic_flow: float,
        import_flow: float,
    ) -> tuple[float, float, float]:
        """Return consistent total, domestic and import benchmark final-demand flows.

        Some GTAP extracts expose Armington totals directly in `vpm`/`vgm`/`vim`
        while others appear to store only the domestic component there and leave
        imports in `vmpp`/`vmgp`/`vmip`. When explicit domestic+import flows imply
        a materially larger total than `vpm`/`vgm`/`vim`, trust the explicit split
        and reconstruct the Armington total from its parts.
        """
        total = max(total_flow, 0.0)
        domestic = max(domestic_flow, 0.0)
        imported = max(import_flow, 0.0)

        explicit_total = domestic + imported

        # Some benchmark extracts store total Armington demand while the explicit
        # domestic split is missing. Reconstruct domestic as total minus imports.
        if domestic <= 0.0 and total > 0.0 and imported > 0.0:
            domestic = max(total - imported, 0.0)
            explicit_total = domestic + imported

        if explicit_total > 0.0:
            # Some benchmark extracts label the domestic component as the total.
            # If the explicit domestic/import split materially exceeds that value,
            # treat the split as authoritative.
            if total <= 0.0 or total < explicit_total * (1.0 - 1e-6):
                total = explicit_total

        if domestic <= 0.0 and total > 0.0:
            domestic = max(total - imported, 0.0)

        if imported <= 0.0 and total > 0.0 and domestic > 0.0:
            imported = max(total - domestic, 0.0)

        if total <= 0.0:
            total = domestic + imported

        return total, domestic, imported

    def get_private_demand(
        self, region: str, commodity: str
    ) -> tuple[float, float, float]:
        return self._resolve_final_demand_split(
            self.vpm.get((region, commodity), 0.0),
            self.vdpp.get((region, commodity), 0.0),
            self.vmpp.get((region, commodity), 0.0),
        )

    def get_government_demand(
        self, region: str, commodity: str
    ) -> tuple[float, float, float]:
        return self._resolve_final_demand_split(
            self.vgm.get((region, commodity), 0.0),
            self.vdgp.get((region, commodity), 0.0),
            self.vmgp.get((region, commodity), 0.0),
        )

    def get_investment_demand(
        self, region: str, commodity: str
    ) -> tuple[float, float, float]:
        return self._resolve_final_demand_split(
            self.vim.get((region, commodity), 0.0),
            self.vdip.get((region, commodity), 0.0),
            self.vmip.get((region, commodity), 0.0),
        )

    def base_investment(self, region: str, commodities: Any) -> float:
        """Inversion base yi[r] = Σ_i max(demanda de inversion resuelta, 1e-8).

        Es el get_benchmark_yi del monolito (Σ_i get_vim_init): la demanda RESUELTA
        (_resolve_final_demand_split de vim/vdip/vmip), no la matriz vim cruda. La
        usan la semilla de yi (bloque Income) y residual_region="auto".
        """
        return sum(
            max(self.get_investment_demand(region, i)[0], 1e-8) for i in commodities
        )

    def load_from_gdx(self, gdx_path: Path, sets: GTAPSets) -> None:
        """Load benchmark values from GDX file using GTAP Standard 7 native parameter names.

        Raises ``ValueError`` if a flow is missing or the flows do not balance
        (``gtap_data_checks``)."""
        from equilibria.templates.gtap.gtap_data_checks import check_basedata_gdx

        gdx_data = read_gdx(gdx_path)
        check_basedata_gdx(gdx_data, sets, gdx_path)

        # Production - using GTAP Std 7 names
        self._load_param(gdx_data, "vom", self.vom, 2, gdx_path)  # → VOSB
        self._load_param(gdx_data, "makb", self.makb, 3, gdx_path)  # → MAKB
        self._load_param(gdx_data, "maks", self.maks, 3, gdx_path)  # → MAKS (if exists)

        # Factors - using GTAP Std 7 names
        self._load_param(gdx_data, "vfm", self.vfm, 3, gdx_path)  # → EVFP
        self._load_param(gdx_data, "evfb", self.evfb, 3, gdx_path)  # → EVFB
        self._load_param(gdx_data, "evos", self.evos, 3, gdx_path)  # → EVOS

        # Intermediate demand - using GTAP Std 7 names
        self._load_param(gdx_data, "vdfm", self.vdfm, 3, gdx_path)  # → VDFP
        self._load_param(gdx_data, "vifm", self.vifm, 3, gdx_path)  # → VIFP

        # Final demand - using GTAP Std 7 names
        self._load_param(gdx_data, "vpm", self.vpm, 2, gdx_path)  # → VDPP
        self._load_param(gdx_data, "vgm", self.vgm, 2, gdx_path)  # → VDGP
        self._load_param(gdx_data, "vim", self.vim, 2, gdx_path)  # → VDIP

        # Trade flows - using GTAP Std 7 names
        self._load_param(gdx_data, "vxmd", self.vxmd, 3, gdx_path)  # → VXMD
        self._load_param(gdx_data, "viws", self.viws, 3, gdx_path)  # → VIWS
        self._load_param(gdx_data, "vims", self.vims, 3, gdx_path)  # → VIMS
        self._load_param(gdx_data, "vtwr", self.vtwr, 4, gdx_path)  # → VTWR

        # Additional SAM tables - GTAP Std 7 already uses uppercase
        additional = [
            ("MAKB", self.makb, 3),
            ("VDFB", self.vdfb, 3),
            ("VDFP", self.vdfp, 3),
            ("VMFB", self.vmfb, 3),
            ("VMFP", self.vmfp, 3),
            ("VDPB", self.vdpb, 2),
            ("VDPP", self.vdpp, 2),
            ("VDGB", self.vdgb, 2),
            ("VDGP", self.vdgp, 2),
            ("VMGB", self.vmgb, 2),
            ("VMGP", self.vmgp, 2),
            ("VDIB", self.vdib, 2),
            ("VDIP", self.vdip, 2),
            ("VMIB", self.vmib, 2),
            ("VMIP", self.vmip, 2),
            ("VMPB", self.vmpb, 2),
            ("VMPP", self.vmpp, 2),
            ("VFOB", self.vfob, 3),
            ("VCIF", self.vcif, 3),
            ("VMSB", self.vmsb, 3),
            ("VST", self.vst, 2),
            ("VXSB", self.vxsb, 3),
            ("SAVE", self.save, 1),
            ("VDEP", self.vdep, 1),
            ("VKB", self.vkb, 1),
            ("POP", self.pop, 1),
        ]
        for name, target, ndim in additional:
            self._load_param(gdx_data, name, target, ndim, gdx_path)

        # Align benchmark values with GAMS inScale usage (cal.gms).
        in_scale = 1e-6

        def _scale_dict(values: dict) -> None:
            for key, val in list(values.items()):
                values[key] = float(val) * in_scale

        monetary_attrs = [
            "vom",
            "makb",
            "maks",
            "vfm",
            "vfb",
            "evfb",
            "evos",
            "vmfp",
            "vmfb",
            "vdfm",
            "vifm",
            "vdfp",
            "vdfb",
            "vmpp",
            "vmpb",
            "vdpp",
            "vdpb",
            "vdgp",
            "vdgb",
            "vmgp",
            "vmgb",
            "vdip",
            "vdib",
            "vmip",
            "vmib",
            "vpm",
            "vgm",
            "vim",
            "vxmd",
            "vswd",
            "vtwr",
            "vxsb",
            "vfob",
            "vcif",
            "vmsb",
            "vst",
            "viws",
            "vims",
            "save",
            "vdep",
            "vkb",
            "yp",
            "yg",
        ]

        for attr in monetary_attrs:
            values = getattr(self, attr, None)
            if isinstance(values, dict) and values:
                _scale_dict(values)

        # Aggregate factor benchmark values by (region, factor) for xft scaling.
        if self.evfb:
            self.vfb.clear()
            for (region, factor, _activity), value in self.evfb.items():
                key = (region, factor)
                self.vfb[key] = self.vfb.get(key, 0.0) + float(value)

        # If household domestic purchases are missing, reconstruct from totals.
        for key, total in self.vpm.items():
            if total <= 0.0:
                continue
            imported = self.vmpp.get(key, 0.0)
            domestic = self.vdpp.get(key, 0.0)
            if domestic <= 0.0 and imported > 0.0:
                self.vdpp[key] = max(total - imported, 0.0)
            if self.vdpp.get(key, 0.0) > 0.0 and self.vdpb.get(key, 0.0) <= 0.0:
                self.vdpb[key] = self.vdpp[key]
            if imported > 0.0 and self.vmpb.get(key, 0.0) <= 0.0:
                self.vmpb[key] = imported

        self._derive_output_totals(sets)
        self._derive_intermediate_totals(sets)
        self._derive_final_demand_totals(sets)
        self._derive_trade_aggregates(sets)

    def _load_param(
        self, gdx_data: dict, name: str, target: dict, ndim: int, gdx_path: Path
    ) -> None:
        """Helper to load a parameter using GTAP Standard 7 native names.

        Args:
            gdx_data: GDX data dictionary
            name: Internal parameter name (e.g., 'vom', 'vfm') or GTAP Std 7 name (e.g., 'VOSB')
            target: Target dictionary to populate
            ndim: Expected number of dimensions
            gdx_path: Path to GDX file for gdxdump fallback
        """
        # Convert internal name to GTAP Std 7 name (if not already uppercase)
        gtap_name = get_benchmark_parameter_name(name) if name.islower() else name

        # Special handling for 'vom' - calculate from MAKB
        if name == "vom" and gtap_name == "MAKB":
            makb_values = read_parameter_values(gdx_data, "MAKB")
            if makb_values:
                # MAKB has structure (commodity, activity, region)
                # vom(region, activity) = SUM_commodity MAKB(commodity, activity, region)
                makb_reordered = reorder_parameter_keys(
                    "MAKB", makb_values
                )  # → (r, a, i)
                for (r, a, i), val in makb_reordered.items():
                    key = (r, a)
                    target[key] = target.get(key, 0.0) + val
            return

        def _normalize_keys(vals: dict, dim: int) -> dict:
            """Flatten 1D singleton-tuple keys to plain strings."""
            if dim != 1:
                return vals
            result = {}
            for k, v in vals.items():
                key = k[0] if isinstance(k, tuple) and len(k) == 1 else k
                result[key] = v
            return result

        try:
            values = read_parameter_values(gdx_data, gtap_name)
            if not values:
                # Fallback to gdxdump if pure Python reader fails
                values = read_parameter_with_gdxdump(gdx_path, gtap_name)
            if values:
                # Reorder keys if needed
                values = reorder_parameter_keys(gtap_name, values)
                target.update(_normalize_keys(values, ndim))
        except (KeyError, ValueError):
            values = read_parameter_with_gdxdump(gdx_path, gtap_name)
            if values:
                # Reorder keys if needed
                values = reorder_parameter_keys(gtap_name, values)
                target.update(_normalize_keys(values, ndim))

    def _derive_output_totals(self, sets: GTAPSets) -> None:
        """Derived output totals (e.g., vom_i) from make/output pairs."""
        for (region, activity, commodity), value in self.makb.items():
            if value <= 0:
                continue
            key = (region, commodity)
            self.vom_i[key] = self.vom_i.get(key, 0.0) + value

    def _derive_intermediate_totals(self, sets: GTAPSets) -> None:
        """Placeholder for intermediate demand aggregators (no-op for now)."""
        return

    def _derive_final_demand_totals(self, sets: GTAPSets) -> None:
        """Placeholder for final demand aggregates (no-op for now)."""
        return

    def _derive_trade_aggregates(self, sets: GTAPSets) -> None:
        """Placeholder for trade aggregates (no-op for now)."""
        return

    @staticmethod
    def _har_to_dict(
        har_data: dict,
        header: str,
        sets: GTAPSets,
        set_order: list[str],
        reorder: tuple[int, ...] | None,
        scale: float = 1.0,
        keep_zeros: bool = False,
    ) -> dict:
        """Convert a HAR header array to a Python dict with internal key order.

        Args:
            har_data: Output of read_har().
            header: Header name (e.g. 'VDPP').
            sets: GTAPSets (for element lists).
            set_order: GEMPACK dimension names in HAR order, e.g. ['COMM','REG'].
            reorder: Index permutation from HAR order to internal key order, or None.
            scale: Scalar multiplier (use 1e-6 for monetary values).
            keep_zeros: conservar las celdas con valor 0.0. Para valores
                MONETARIOS un cero es ausencia de flujo y descartarlo ahorra
                memoria, que es el default. Para ELASTICIDADES un cero es un
                valor con significado —SUBPAR=0 es Cobb-Douglas— y descartarlo
                hace que el modelo caiga a un default distinto sin avisar.
        """
        import itertools

        # HAR headers are conventionally case-insensitive 4-char codes, but
        # different GEMPACK export tools capitalize them differently —
        # basedata.har ships pure-uppercase (VDFB, VDPP...) while
        # baserate.har ships mixed-case (rTFD, rTMS, rTIN...). A plain `in`
        # check against a caller-supplied uppercase name (e.g. "RTFD")
        # silently misses the mixed-case key and returns {} — which is how
        # rtfd/rtfi/rtf/rtms/rtxs went unnoticed as always-empty for any
        # dataset shipping a baserate.har (confirmed: gtap7_15x10 has real,
        # sizeable RTFD/FTRV data that this made invisible, producing a
        # false-zero ytax('ft') stream vs GAMS's genuinely non-zero one).
        if header in har_data:
            resolved = header
        else:
            match = next((k for k in har_data if k.upper() == header.upper()), None)
            if match is None:
                return {}
            resolved = match
        arr = har_data[resolved].array
        _SET_MAP: dict = {
            "REG": sets.r,
            "COMM": sets.i,
            "ACTS": sets.a,
            "ENDW": sets.f,
            "MARG": sets.marg,
        }
        dim_elements = [_SET_MAP.get(sn, []) for sn in set_order]
        result: dict = {}
        for indices in itertools.product(*[range(len(e)) for e in dim_elements]):
            val = float(arr[indices]) * scale
            if val == 0.0 and not keep_zeros:
                continue
            raw_key = tuple(dim_elements[d][i] for d, i in enumerate(indices))
            if reorder is not None:
                key: object = tuple(raw_key[i] for i in reorder)
            else:
                key = raw_key[0] if len(raw_key) == 1 else raw_key
            result[key] = val
        return result

    def load_from_har(self, basedata_path: Path, sets: GTAPSets) -> None:
        """Load benchmark values from a GEMPACK basedata.har file.

        Raises ``ValueError`` if a header is missing or the flows do not balance
        (``gtap_data_checks``)."""
        from equilibria.babel.har import read_har
        from equilibria.templates.gtap.gtap_data_checks import check_basedata

        har = read_har(basedata_path)
        check_basedata(har, sets, basedata_path)
        S = 1e-6  # inScale (same as load_from_gdx)

        def _h(
            header: str, set_order: list, reorder: tuple | None, scale: float = S
        ) -> dict:
            return self._har_to_dict(har, header, sets, set_order, reorder, scale)

        r10 = (1, 0)  # (COMM/ACTS, REG) → (r, i/a)
        r201 = (2, 0, 1)  # (X, Y, REG) → (r, X, Y)
        r210 = (2, 1, 0)  # (COMM, ACTS, REG) → (r, a, i)
        r102 = (1, 0, 2)  # (COMM, REG, REG) → (r, i, rp)

        # 2D (COMM, REG) → (r, i)
        self.vdpp.update(_h("VDPP", ["COMM", "REG"], r10))
        self.vmpp.update(_h("VMPP", ["COMM", "REG"], r10))
        self.vdpb.update(_h("VDPB", ["COMM", "REG"], r10))
        self.vmpb.update(_h("VMPB", ["COMM", "REG"], r10))
        self.vdgp.update(_h("VDGP", ["COMM", "REG"], r10))
        self.vmgp.update(_h("VMGP", ["COMM", "REG"], r10))
        self.vdgb.update(_h("VDGB", ["COMM", "REG"], r10))
        self.vmgb.update(_h("VMGB", ["COMM", "REG"], r10))
        self.vdip.update(_h("VDIP", ["COMM", "REG"], r10))
        self.vmip.update(_h("VMIP", ["COMM", "REG"], r10))
        self.vdib.update(_h("VDIB", ["COMM", "REG"], r10))
        self.vmib.update(_h("VMIB", ["COMM", "REG"], r10))

        # Derive vim = vdip + vmip (total investment demand, used for invwgt calibration)
        self.vim.clear()
        for k in set(self.vdip) | set(self.vmip):
            self.vim[k] = self.vdip.get(k, 0.0) + self.vmip.get(k, 0.0)
        self.vst.update(_h("VST", ["MARG", "REG"], r10))  # MARG×REG in HAR

        vosb = _h("VOSB", ["COMM", "REG"], r10)  # (COMM, REG) → (r, i): by commodity

        # 3D intermediate (COMM, ACTS, REG) → (r, i, a)
        self.vdfp.update(_h("VDFP", ["COMM", "ACTS", "REG"], r201))
        self.vmfp.update(_h("VMFP", ["COMM", "ACTS", "REG"], r201))
        self.vdfb.update(_h("VDFB", ["COMM", "ACTS", "REG"], r201))
        self.vmfb.update(_h("VMFB", ["COMM", "ACTS", "REG"], r201))

        # 3D make matrix (COMM, ACTS, REG) → (r, a, i)
        self.makb.update(_h("MAKB", ["COMM", "ACTS", "REG"], r210))
        self.maks.update(_h("MAKS", ["COMM", "ACTS", "REG"], r210))
        # vom is (r, a): VOSB enters it only through a one-to-one make structure
        self.vom.update(_vosb_by_activity(vosb, self.makb))

        # 3D factors (ENDW, ACTS, REG) → (r, f, a)
        self.vfm.update(_h("EVFP", ["ENDW", "ACTS", "REG"], r201))
        self.evfb.update(_h("EVFB", ["ENDW", "ACTS", "REG"], r201))
        self.evos.update(_h("EVOS", ["ENDW", "ACTS", "REG"], r201))
        # Gross factor-based subsidy payments (real, nonzero for ag Land/Capital/
        # labor). GAMS's getData.gms hardcodes fbep=0 (with a "FIX THIS —
        # inconsistency in FBEP/FTRV handling" comment), but the reference data
        # carries the true subsidy in the FBEP header; the calibration then sets
        # fctts = -inScale*fbep/(pf*xf) (cal.gms:162), so dropping fbep zeroes
        # fctts and understates pfa/va/xp for subsidized (agricultural) factors.
        self.fbep.update(_h("FBEP", ["ENDW", "ACTS", "REG"], r201))
        # Gross factor employment tax revenue. GAMS fcttx = inScale*ftrv/(pf*xf)
        # = ftrv/evfb at benchmark. This is the FAITHFUL fcttx source — the
        # previously-used rtf=evfp/evfb-1 conflates the tax (ftrv) and subsidy
        # (fbep) into one net wedge, giving the wrong sign/magnitude whenever
        # fbep!=0 (e.g. EU_28,Land,OtherCrops: rtf=-0.485 vs true fcttx=+0.026).
        #
        # GAMS's ORDER (getData.gms): (1) ftrv = evfp - evfb  [line 916/7330],
        # then (2) the raw FTRV header OVERWRITES it [injected data, line 1094+].
        # So the header WINS where it has a value, and evfp-evfb is the fallback
        # where the header is 0/absent. For most datasets the header carries ftrv
        # (3x3 EU_28,UnSkLab=69759 ≠ evfp-evfb=46687, header wins). But some cells
        # have a ZERO header (10x7 IND,Land,Rice) where GAMS keeps evfp-evfb=−13.18;
        # reading only the header there drops ftrv → fcttx=0 vs GAMS −0.0011 →
        # ytax(ft) wrong sign. Replicate GAMS's order: evfp-evfb base, header override.
        for _k in set(self.vfm) | set(self.evfb):
            _v = float(self.vfm.get(_k, 0.0) or 0.0) - float(
                self.evfb.get(_k, 0.0) or 0.0
            )
            if _v != 0.0:
                self.ftrv[_k] = _v
        self.ftrv_har.update(_h("FTRV", ["ENDW", "ACTS", "REG"], r201))
        self.ftrv.update(self.ftrv_har)

        # 3D trade (COMM, REG, REG) → (r, i, rp)
        self.vxsb.update(_h("VXSB", ["COMM", "REG", "REG"], r102))
        self.vfob.update(_h("VFOB", ["COMM", "REG", "REG"], r102))
        self.vcif.update(_h("VCIF", ["COMM", "REG", "REG"], r102))
        self.vmsb.update(_h("VMSB", ["COMM", "REG", "REG"], r102))

        # 4D transport (MARG, COMM, REG, REG) → (r, i, rp, m)
        self.vtwr.update(_h("VTWR", ["MARG", "COMM", "REG", "REG"], (2, 1, 3, 0)))

        # 1D (REG) → plain string key
        self.save.update(_h("SAVE", ["REG"], None))
        self.vdep.update(_h("VDEP", ["REG"], None))
        self.vkb.update(_h("VKB", ["REG"], None))
        self.pop.update(_h("POP", ["REG"], None, scale=1.0))  # millions, not monetary

        # Aggregate vfb from evfb: (r, f) = sum_a evfb(r, f, a)
        if self.evfb:
            self.vfb.clear()
            for (region, factor, _activity), value in self.evfb.items():
                key2 = (region, factor)
                self.vfb[key2] = self.vfb.get(key2, 0.0) + float(value)

        self._derive_output_totals(sets)

    def get_trade_totals(
        self, sets: GTAPSets, region: str, commodity: str
    ) -> tuple[float, float, float, float, float]:
        """Return benchmark trade totals for standard aggregates.

        The simplified Python CET block only represents a top-level split between
        domestic sales and aggregate exports. To keep that block benchmark-feasible,
        we anchor domestic sales to absorbed domestic use and aggregate exports to
        the observed bilateral export flows. The top-level supply quantity then
        follows from that same split so the CET nest starts from an internally
        consistent benchmark.
        """
        _, private_domestic, private_import = self.get_private_demand(region, commodity)
        _, government_domestic, government_import = self.get_government_demand(
            region, commodity
        )
        _, investment_domestic, investment_import = self.get_investment_demand(
            region, commodity
        )

        domestic_use = (
            sum(self.vdfb.get((region, commodity, a), 0.0) for a in sets.a)
            + private_domestic
            + government_domestic
            + investment_domestic
        )
        xmt = sum(self.vifm.get((region, commodity, a), 0.0) for a in sets.a)
        xmt += private_import + government_import + investment_import
        # GAMS calibrates the export CET on VXSB (exports at basic prices),
        # not on VXMD (exports at market/fob prices). VXSB is the quantity
        # that appears in xet.l after the cal.gms benchmark normalization.
        xd = max(domestic_use, 0.0)
        xs = max(
            sum(
                self.makb.get((region, activity, commodity), 0.0) for activity in sets.a
            ),
            0.0,
        )
        if xs <= 0.0:
            xs = max(self.vom_i.get((region, commodity), 0.0), 0.0)
        if xs <= 0.0:
            xs = max(xd, 0.0)
        # GAMS overwrites the first xet seed with the residual CET identity:
        # xet = (ps * xs - pd * xds) / pet
        # At benchmark prices this collapses to xs - xd, which is the
        # quantity that must be used to calibrate the top-level CET shares.
        xet = max(xs - xd, 0.0)
        xa = xd + xmt
        return xs, xd, xet, xmt, xa


@dataclass
class GTAPTaxRates:
    """Tax rates for GTAP model.

    All tax rates are expressed as fractions (e.g., 0.05 = 5% tax).
    """

    # Output taxes
    rto: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, a) - Output tax rate

    # Factor taxes
    rtf: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - Factor tax rate
    rtfd: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - Factor tax on domestic
    rtfi: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - Factor tax on imports

    # Consumption taxes
    rtpd: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, a) - Domestic consumption tax
    rtpi: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, a) - Import consumption tax
    rtgd: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, i) - Government domestic tax
    rtgi: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, i) - Government import tax

    # Trade taxes
    rtxs: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, rp) - Export subsidy (negative = tax)
    rtms: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, rp) - Import tariff
    imptx: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, rp) - Import tax rate (ad-valorem)

    # Direct taxes
    kappaf: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, f) - Income tax rate
    kappaf_activity: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - Activity-level wedges

    # Agent-specific consumption taxes (GAMS dintx0, mintx0)
    # These are calculated from benchmark data as (purchaser_price - basic_price) / (basic_price * quantity)
    dintx0: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, aa) - Domestic consumption tax by agent
    mintx0: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, aa) - Import consumption tax by agent

    def load_from_gdx(self, gdx_path: Path, sets: GTAPSets) -> None:
        """Load tax rates from GDX file."""
        gdx_data = read_gdx(gdx_path)

        self._load_param(gdx_data, "rto", self.rto, 2, gdx_path)
        self._load_param(gdx_data, "rtf", self.rtf, 3, gdx_path)
        self._load_param(gdx_data, "rtfd", self.rtfd, 3, gdx_path)
        self._load_param(gdx_data, "rtfi", self.rtfi, 3, gdx_path)
        self._load_param(gdx_data, "rtpd", self.rtpd, 3, gdx_path)
        self._load_param(gdx_data, "rtpi", self.rtpi, 3, gdx_path)
        self._load_param(gdx_data, "rtgd", self.rtgd, 2, gdx_path)
        self._load_param(gdx_data, "rtgi", self.rtgi, 2, gdx_path)
        self._load_param(gdx_data, "rtxs", self.rtxs, 3, gdx_path)
        self._load_param(gdx_data, "rtms", self.rtms, 3, gdx_path)

        # Align tax revenue flows with GAMS inScale usage before rate derivation.
        in_scale = 1e-6

        def _scale_dict(values: dict) -> None:
            for key, val in list(values.items()):
                values[key] = float(val) * in_scale

        for attr in (
            "rto",
            "rtf",
            "rtfd",
            "rtpd",
            "rtpi",
            "rtgd",
            "rtgi",
            "rtxs",
            "rtms",
        ):
            values = getattr(self, attr, None)
            if isinstance(values, dict) and values:
                _scale_dict(values)
        # Normalize import tax rates to ad-valorem form used in equations.
        if self.rtms:
            self.imptx = {k: float(v) / 1000.0 for k, v in self.rtms.items()}

    def _load_param(
        self, gdx_data: dict, name: str, target: dict, ndim: int, gdx_path: Path
    ) -> None:
        """Helper to load a tax parameter using GTAP Standard 7 native names.

        Args:
            gdx_data: GDX data dictionary
            name: Internal tax parameter name (e.g., 'rto', 'rtf')
            target: Target dictionary to populate
            ndim: Expected number of dimensions
            gdx_path: Path to GDX file for gdxdump fallback
        """
        # Convert internal name to GTAP Std 7 name
        gtap_name = get_tax_parameter_name(name)

        try:
            values = read_parameter_values(gdx_data, gtap_name)
            if values:
                # Reorder keys if needed
                values = reorder_parameter_keys(gtap_name, values)
                target.update(values)
        except (KeyError, ValueError):
            values = read_parameter_with_gdxdump(gdx_path, gtap_name)
            if values:
                # Reorder keys if needed
                values = reorder_parameter_keys(gtap_name, values)
                target.update(values)

    def derive_agent_consumption_taxes(
        self, benchmark: GTAPBenchmarkValues, sets: GTAPSets
    ) -> None:
        """Derive agent-level consumption tax rates (GAMS dintx0, mintx0).

        These taxes are calculated from benchmark data as:
            dintx = (purchaser_price - basic_price) / basic_price = (vdfp - vdfb) / vdfb
            mintx = (purchaser_price - basic_price) / basic_price = (vmfp - vmfb) / vmfb

        For activities (firms):
            dintx(r,i,a) = (vdfp - vdfb) / (pd * xd) where pd=1, xd=vdfb
            mintx(r,i,a) = (vmfp - vmfb) / (pmt * xm) where pmt=1, xm=vmfb

        For final demand agents (gov, priv, inv):
            Similar logic using vdgp/vdgb, vdpp/vdpb, vdip/vdib
        """
        # Activity-level taxes (firms)
        for r in sets.r:
            for i in sets.i:
                for a in sets.a:
                    # Domestic tax on intermediate demand
                    vdfp_val = benchmark.vdfp.get((r, i, a), 0.0)
                    vdfb_val = benchmark.vdfb.get((r, i, a), 0.0)
                    if vdfb_val > 0.0:
                        dintx_rate = (vdfp_val - vdfb_val) / vdfb_val
                        if abs(dintx_rate) > 1e-10:
                            self.dintx0[(r, i, a)] = dintx_rate

                    # Import tax on intermediate demand
                    vmfp_val = benchmark.vmfp.get((r, i, a), 0.0)
                    vmfb_val = benchmark.vmfb.get((r, i, a), 0.0)
                    if vmfb_val > 0.0:
                        mintx_rate = (vmfp_val - vmfb_val) / vmfb_val
                        if abs(mintx_rate) > 1e-10:
                            self.mintx0[(r, i, a)] = mintx_rate

        # Private household consumption taxes
        for r in sets.r:
            for i in sets.i:
                vdpp_val = (
                    benchmark.vdpp.get((r, i), 0.0)
                    if hasattr(benchmark, "vdpp")
                    else 0.0
                )
                vdpb_val = (
                    benchmark.vdpb.get((r, i), 0.0)
                    if hasattr(benchmark, "vdpb")
                    else 0.0
                )
                vmpp_val = (
                    benchmark.vmpp.get((r, i), 0.0)
                    if hasattr(benchmark, "vmpp")
                    else 0.0
                )
                vmpb_val = (
                    benchmark.vmpb.get((r, i), 0.0)
                    if hasattr(benchmark, "vmpb")
                    else 0.0
                )

                if vdpb_val > 0.0:
                    dintx_rate = (vdpp_val - vdpb_val) / vdpb_val
                    if abs(dintx_rate) > 1e-10:
                        self.dintx0[(r, i, "hhd")] = dintx_rate

                if vmpb_val > 0.0:
                    mintx_rate = (vmpp_val - vmpb_val) / vmpb_val
                    if abs(mintx_rate) > 1e-10:
                        self.mintx0[(r, i, "hhd")] = mintx_rate

        # Government consumption taxes
        for r in sets.r:
            for i in sets.i:
                vdgp_val = (
                    benchmark.vdgp.get((r, i), 0.0)
                    if hasattr(benchmark, "vdgp")
                    else 0.0
                )
                vdgb_val = (
                    benchmark.vdgb.get((r, i), 0.0)
                    if hasattr(benchmark, "vdgb")
                    else 0.0
                )
                vmgp_val = (
                    benchmark.vmgp.get((r, i), 0.0)
                    if hasattr(benchmark, "vmgp")
                    else 0.0
                )
                vmgb_val = (
                    benchmark.vmgb.get((r, i), 0.0)
                    if hasattr(benchmark, "vmgb")
                    else 0.0
                )

                if vdgb_val > 0.0:
                    dintx_rate = (vdgp_val - vdgb_val) / vdgb_val
                    if abs(dintx_rate) > 1e-10:
                        self.dintx0[(r, i, "gov")] = dintx_rate

                if vmgb_val > 0.0:
                    mintx_rate = (vmgp_val - vmgb_val) / vmgb_val
                    if abs(mintx_rate) > 1e-10:
                        self.mintx0[(r, i, "gov")] = mintx_rate

        # Investment consumption taxes
        for r in sets.r:
            for i in sets.i:
                vdip_val = (
                    benchmark.vdip.get((r, i), 0.0)
                    if hasattr(benchmark, "vdip")
                    else 0.0
                )
                vdib_val = (
                    benchmark.vdib.get((r, i), 0.0)
                    if hasattr(benchmark, "vdib")
                    else 0.0
                )
                vmip_val = (
                    benchmark.vmip.get((r, i), 0.0)
                    if hasattr(benchmark, "vmip")
                    else 0.0
                )
                vmib_val = (
                    benchmark.vmib.get((r, i), 0.0)
                    if hasattr(benchmark, "vmib")
                    else 0.0
                )

                if vdib_val > 0.0:
                    dintx_rate = (vdip_val - vdib_val) / vdib_val
                    if abs(dintx_rate) > 1e-10:
                        self.dintx0[(r, i, "inv")] = dintx_rate

                if vmib_val > 0.0:
                    mintx_rate = (vmip_val - vmib_val) / vmib_val
                    if abs(mintx_rate) > 1e-10:
                        self.mintx0[(r, i, "inv")] = mintx_rate

    def derive_trade_route_wedges(
        self, benchmark: GTAPBenchmarkValues, sets: GTAPSets
    ) -> None:
        """Derive trade route wedges (stub)."""
        return

    def load_from_har(
        self,
        baserate_path: Path,
        sets: GTAPSets,
        benchmark: GTAPBenchmarkValues,
    ) -> None:
        """Load tax rates from a GEMPACK baserate.har file and derive benchmark rates."""
        from equilibria.babel.har import read_har
        from equilibria.templates.gtap.gtap_parameters import GTAPBenchmarkValues

        har = read_har(baserate_path)

        def _h(
            header: str, set_order: list, reorder: tuple | None, scale: float = 1.0
        ) -> dict:
            return GTAPBenchmarkValues._har_to_dict(
                har, header, sets, set_order, reorder, scale
            )

        r201 = (2, 0, 1)  # (X, Y, REG) → (r, X, Y)
        r102 = (1, 0, 2)  # (COMM, REG, REG) → (r, i, rp)

        # Load raw factor tax revenues — used by derive_from_benchmark to compute rtf.
        # HAR values are in percent; set scale=0.01 to convert to fractions.
        self.rtfd.update(_h("RTFD", ["COMM", "ACTS", "REG"], r201, scale=0.01))
        self.rtfi.update(_h("RTFM", ["COMM", "ACTS", "REG"], r201, scale=0.01))
        self.rtf.update(_h("RTIN", ["ENDW", "ACTS", "REG"], r201, scale=0.01))

        # Load bilateral trade tax rates (percent → fraction).
        self.rtms.update(_h("RTMS", ["COMM", "REG", "REG"], r102, scale=0.01))
        self.rtxs.update(_h("RTXS", ["COMM", "REG", "REG"], r102, scale=0.01))

        # Derive all remaining rates from benchmark SAM flows.
        self.derive_from_benchmark(benchmark, sets)

    def derive_from_benchmark(
        self, benchmark: GTAPBenchmarkValues, sets: GTAPSets
    ) -> None:
        """Derive ad-valorem tax rates from benchmark SAM flows (GAMS-style)."""
        raw_fbep = dict(self.rtf)
        raw_ftrv = dict(self.rtfd)

        rto_rates: dict[tuple[str, str], float] = {}
        for r in sets.r:
            for a in sets.a:
                outputs = sets.activity_commodities.get(a, [])
                if not outputs:
                    outputs = list(sets.i)
                weighted = 0.0
                denom = 0.0
                for i in outputs:
                    makb = float(benchmark.makb.get((r, a, i), 0.0))
                    maks = float(benchmark.maks.get((r, a, i), 0.0))
                    if makb <= 0.0 or maks <= 0.0:
                        continue
                    rate = (makb / maks) - 1.0
                    weighted += rate * makb
                    denom += makb
                if denom > 0.0:
                    rto_rates[(r, a)] = weighted / denom
        if rto_rates:
            self.rto = rto_rates

        rtf_rates: dict[tuple[str, str, str], float] = {}
        for (r, f, a), vfm in benchmark.vfm.items():
            evfb = float(benchmark.evfb.get((r, f, a), 0.0) or 0.0)
            if evfb <= 0.0:
                continue
            vfm_val = float(vfm)
            if vfm_val <= 0.0:
                # Fall back to FBEP/FTRV revenue formula (GDX-style revenue values)
                fbep = float(raw_fbep.get((r, f, a), 0.0))
                ftrv = float(raw_ftrv.get((r, f, a), 0.0))
                rate = (ftrv + fbep) / evfb
            else:
                # GAMS-consistent: rtf = EVFP/EVFB - 1 (scale-independent ratio)
                rate = vfm_val / evfb - 1.0
            if abs(rate) > 1e-10:
                rtf_rates[(r, f, a)] = rate
        if rtf_rates:
            self.rtf = rtf_rates

        # GAMS cal.gms:
        #   kappaf = (EVFB - EVOS) / EVFB   when EVFB > 0
        kappaf_activity_rates: dict[tuple[str, str, str], float] = {}
        kappaf_aggregate_num: dict[tuple[str, str], float] = defaultdict(float)
        kappaf_aggregate_den: dict[tuple[str, str], float] = defaultdict(float)
        for (r, f, a), evfb in benchmark.evfb.items():
            evfb_val = float(evfb)
            if evfb_val <= 0.0:
                continue
            evos_val = float(benchmark.evos.get((r, f, a), 0.0))
            rate = (evfb_val - evos_val) / evfb_val
            if abs(rate) > 1e-12:
                kappaf_activity_rates[(r, f, a)] = rate
            kappaf_aggregate_num[(r, f)] += evfb_val - evos_val
            kappaf_aggregate_den[(r, f)] += evfb_val
        if kappaf_activity_rates:
            self.kappaf_activity = kappaf_activity_rates
        kappaf_rates: dict[tuple[str, str], float] = {}
        for key, den in kappaf_aggregate_den.items():
            if den <= 0.0:
                continue
            rate = kappaf_aggregate_num[key] / den
            if abs(rate) > 1e-12:
                kappaf_rates[key] = rate
        if kappaf_rates:
            self.kappaf = kappaf_rates

        rtpd_rates: dict[tuple[str, str, str], float] = {}
        rtpi_rates: dict[tuple[str, str, str], float] = {}
        for r in sets.r:
            for i in sets.i:
                for a in sets.a:
                    vdfb = float(benchmark.vdfb.get((r, i, a), 0.0))
                    if vdfb > 0.0:
                        vdfp = float(benchmark.vdfp.get((r, i, a), 0.0))
                        rtpd_rates[(r, i, a)] = (vdfp - vdfb) / vdfb
                    vmfb = float(benchmark.vmfb.get((r, i, a), 0.0))
                    if vmfb > 0.0:
                        vmfp = float(benchmark.vmfp.get((r, i, a), 0.0))
                        rtpi_rates[(r, i, a)] = (vmfp - vmfb) / vmfb
        if rtpd_rates:
            self.rtpd = rtpd_rates
        if rtpi_rates:
            self.rtpi = rtpi_rates

        rtgd_rates: dict[tuple[str, str], float] = {}
        rtgi_rates: dict[tuple[str, str], float] = {}
        for r in sets.r:
            for i in sets.i:
                vdgb = float(benchmark.vdgb.get((r, i), 0.0))
                if vdgb > 0.0:
                    vdgp = float(benchmark.vdgp.get((r, i), 0.0))
                    rtgd_rates[(r, i)] = (vdgp - vdgb) / vdgb
                vmgb = float(benchmark.vmgb.get((r, i), 0.0))
                if vmgb > 0.0:
                    vmgp = float(benchmark.vmgp.get((r, i), 0.0))
                    rtgi_rates[(r, i)] = (vmgp - vmgb) / vmgb
        if rtgd_rates:
            self.rtgd = rtgd_rates
        if rtgi_rates:
            self.rtgi = rtgi_rates

        rtxs_rates: dict[tuple[str, str, str], float] = {}
        for (r, i, rp), vxsb in benchmark.vxsb.items():
            if vxsb <= 0.0:
                continue
            vfob = float(benchmark.vfob.get((r, i, rp), 0.0))
            rtxs_rates[(r, i, rp)] = (vfob - vxsb) / float(vxsb)
        if rtxs_rates:
            self.rtxs = rtxs_rates

        imptx_rates: dict[tuple[str, str, str], float] = {}
        for (r, i, rp), vcif in benchmark.vcif.items():
            if vcif <= 0.0:
                continue
            vmsb = float(benchmark.vmsb.get((r, i, rp), 0.0))
            imptx_rates[(r, i, rp)] = (vmsb - vcif) / float(vcif)
        if imptx_rates:
            self.imptx = imptx_rates

        # Derive agent-specific consumption taxes (GAMS dintx0, mintx0)
        self.derive_agent_consumption_taxes(benchmark, sets)


@dataclass
class GTAPNormalizedParameters:
    """Snapshot of normalized shares derived from the benchmark."""

    value_added_share: dict[tuple[str, str], float] = field(default_factory=dict)
    intermediate_share: dict[tuple[str, str], float] = field(default_factory=dict)
    output_share: dict[tuple[str, str, str], float] = field(default_factory=dict)
    commodity_share: dict[tuple[str, str, str], float] = field(default_factory=dict)
    factor_supply_share: dict[tuple[str, str, str], float] = field(default_factory=dict)
    factor_value_share: dict[tuple[str, str, str], float] = field(default_factory=dict)
    armington_domestic: dict[tuple[str, str, str], float] = field(default_factory=dict)
    armington_import: dict[tuple[str, str, str], float] = field(default_factory=dict)
    armington_national: dict[tuple[str, str, str], float] = field(default_factory=dict)
    import_source_share: dict[tuple[str, str, str], float] = field(default_factory=dict)
    export_destination_share: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )
    domestic_supply_share: dict[tuple[str, str], float] = field(default_factory=dict)
    export_supply_share: dict[tuple[str, str], float] = field(default_factory=dict)

    def update_from_shares(self, share_params: GTAPShareParameters) -> None:
        self.value_added_share = share_params.p_va.copy()
        self.intermediate_share = share_params.p_nd.copy()
        self.output_share = share_params.p_gx.copy()
        self.commodity_share = share_params.p_ax.copy()
        self.factor_supply_share = share_params.p_gf.copy()
        self.factor_value_share = share_params.p_af.copy()
        self.armington_domestic = share_params.p_alphad.copy()
        self.armington_import = share_params.p_alpham.copy()
        self.armington_national = share_params.p_alphan.copy()
        self.import_source_share = share_params.p_amw.copy()
        self.export_destination_share = share_params.p_gw.copy()
        self.domestic_supply_share = share_params.p_gd.copy()
        self.export_supply_share = share_params.p_ge.copy()


@dataclass
class GTAPShareParameters:
    """Share parameters from calibration.

    These are derived from the benchmark SAM and elasticities.
    """

    normalized: GTAPNormalizedParameters = field(
        default_factory=GTAPNormalizedParameters, init=False
    )

    # Production shares
    p_gx: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, a, i) - CET share for output allocation
    p_ax: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, a, i) - CES share for commodity production
    p_va: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, a) - Value-added share
    p_nd: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, a) - Intermediate-share complement
    p_io: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, a) - Intermediate demand share inside nd

    # Armington shares
    p_alphad: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, aa) - Domestic share
    p_alpham: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, aa) - Import share (top nest)
    p_alphan: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, aa) - National share

    # Bilateral trade shares
    p_amw: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, rp) - Import share by source
    p_gw: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, i, rp) - Export share by destination
    p_gd: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, i) - Domestic CET share
    p_ge: dict[tuple[str, str], float] = field(
        default_factory=dict
    )  # (r, i) - Export CET share

    # Factor shares
    p_gf: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - Factor supply share
    p_af: dict[tuple[str, str, str], float] = field(
        default_factory=dict
    )  # (r, f, a) - Factor share inside value added

    # Demand shares
    p_axg: dict[str, float] = field(default_factory=dict)  # r - Government CES shifter
    p_axi: dict[str, float] = field(default_factory=dict)  # r - Investment CES shifter

    def calibrate(
        self,
        benchmark: GTAPBenchmarkValues,
        elasticities: GTAPElasticities,
        sets: GTAPSets,
        taxes: GTAPTaxRates | None = None,
    ) -> None:
        """Calibrate all share parameters from benchmark data."""
        self._calibrate_production_shares(benchmark, sets)
        self._calibrate_armington_shares(benchmark, sets)
        self._calibrate_trade_shares(benchmark, elasticities, sets)
        self._calibrate_factor_shares(benchmark, sets, taxes)
        self.normalized.update_from_shares(self)

    def _calibrate_production_shares(
        self, benchmark: GTAPBenchmarkValues, sets: GTAPSets
    ) -> None:
        """Calibrate production share parameters and VA/ND ratios."""
        for r in sets.r:
            for a in sets.a:
                outputs = sets.activity_commodities.get(a, [])
                if not outputs and a in sets.a_to_i:
                    outputs = [sets.a_to_i[a]]
                if not outputs:
                    continue

                total_output = sum(benchmark.makb.get((r, a, i), 0.0) for i in outputs)
                if total_output <= 0:
                    total_output = benchmark.vom.get((r, a), 0.0)
                if total_output <= 0:
                    continue

                for i in outputs:
                    value = benchmark.makb.get((r, a, i), 0.0)
                    share = value / total_output if value > 0 else 1.0 / len(outputs)
                    self.p_gx[(r, a, i)] = share

                total_va = sum(
                    benchmark.evfb.get((r, f, a), benchmark.vfm.get((r, f, a), 0.0))
                    for f in sets.f
                )
                if total_va > 0:
                    self.p_va[(r, a)] = min(total_va / total_output, 1.0)
                    for f in sets.f:
                        value = benchmark.evfb.get(
                            (r, f, a), benchmark.vfm.get((r, f, a), 0.0)
                        )
                        self.p_af[(r, f, a)] = value / total_va if value > 0 else 0.0
                else:
                    self.p_va[(r, a)] = 0.0
                    for f in sets.f:
                        self.p_af[(r, f, a)] = 0.0

                self.p_nd[(r, a)] = max(0.0, 1.0 - self.p_va.get((r, a), 0.0))

                total_intermediate = 0.0
                intermediate_by_commodity: dict[str, float] = {}
                for i in sets.i:
                    value = benchmark.vdfm.get((r, i, a), 0.0) + benchmark.vifm.get(
                        (r, i, a), 0.0
                    )
                    if value <= 0.0:
                        continue
                    intermediate_by_commodity[i] = value
                    total_intermediate += value

                if total_intermediate > 0.0:
                    for i, value in intermediate_by_commodity.items():
                        self.p_io[(r, i, a)] = value / total_intermediate
                else:
                    for i in sets.i:
                        self.p_io[(r, i, a)] = 0.0

        for r in sets.r:
            for i in sets.i:
                activities = sets.commodity_activities.get(i, [])
                if not activities and i in sets.i_to_a:
                    activities = [sets.i_to_a[i]]
                if not activities:
                    continue

                total_output = sum(
                    benchmark.makb.get((r, a, i), 0.0) for a in activities
                )
                if total_output <= 0.0:
                    positive = [
                        a for a in activities if benchmark.vom.get((r, a), 0.0) > 0.0
                    ]
                    if len(positive) == 1:
                        self.p_ax[(r, positive[0], i)] = 1.0
                    continue

                for a in activities:
                    value = benchmark.makb.get((r, a, i), 0.0)
                    self.p_ax[(r, a, i)] = value / total_output if value > 0.0 else 0.0

    def _calibrate_armington_shares(
        self, benchmark: GTAPBenchmarkValues, sets: GTAPSets
    ) -> None:
        """Calibrate Armington share parameters."""
        for r in sets.r:
            for i in sets.i:
                _, xd, _, xmt, xa = benchmark.get_trade_totals(sets, r, i)
                if xa <= 0:
                    self.p_alphad[(r, i)] = 1.0
                    self.p_alpham[(r, i)] = 0.0
                    continue
                self.p_alphad[(r, i)] = xd / xa
                self.p_alpham[(r, i)] = xmt / xa

    def _calibrate_trade_shares(
        self,
        benchmark: GTAPBenchmarkValues,
        elasticities: GTAPElasticities,
        sets: GTAPSets,
    ) -> None:
        """Calibrate bilateral trade share parameters."""
        for r in sets.r:
            for i in sets.i:
                xs = sum(benchmark.makb.get((r, a, i), 0.0) for a in sets.a)
                if xs <= 0.0:
                    xs = benchmark.vom_i.get((r, i), 0.0)
                # GAMS calibrates export-side nests over xwFlag support and
                # does not enforce rp != r at equation-domain level.
                xet = sum(
                    float(benchmark.vxsb.get((r, i, rp), 0.0) or 0.0) for rp in sets.r
                )
                xds = max(xs - xet, 0.0)
                if xs > 0:
                    self.p_gd[(r, i)] = xds / xs
                    self.p_ge[(r, i)] = xet / xs
                else:
                    self.p_gd[(r, i)] = 1.0
                    self.p_ge[(r, i)] = 0.0

        for r in sets.r:
            for i in sets.i:
                # Keep bilateral source support consistent with GAMS xwFlag.
                xmt = sum(
                    float(benchmark.vmsb.get((rp, i, r), 0.0) or 0.0) for rp in sets.r
                )
                if xmt <= 0:
                    continue
                sigmaw = elasticities.esubm.get((r, i), 5.0)
                for rp in sets.r:
                    # GAMS calibration uses xw.l initialized from VXSB/pe.
                    benchmark_xw = float(benchmark.vxsb.get((rp, i, r), 0.0) or 0.0)
                    if benchmark_xw <= 0.0:
                        continue
                    xw = benchmark_xw
                    vcif = float(benchmark.vcif.get((rp, i, r), 0.0) or 0.0)
                    pmcif = (vcif / xw) if (vcif > 0.0 and xw > 0.0) else 1.0
                    vmsb = float(benchmark.vmsb.get((rp, i, r), 0.0) or 0.0)
                    imptx = (
                        ((vmsb - vcif) / max(pmcif * xw, 1e-12)) if vmsb > 0.0 else 0.0
                    )
                    pm = max((1.0 + imptx) * pmcif, 1e-8)
                    self.p_amw[(r, i, rp)] = (xw / xmt) * (pm**sigmaw)

        for r in sets.r:
            for i in sets.i:
                xet = sum(
                    float(benchmark.vxsb.get((r, i, rp), 0.0) or 0.0) for rp in sets.r
                )
                if xet <= 0.0:
                    continue
                for rp in sets.r:
                    xw = float(benchmark.vxsb.get((r, i, rp), 0.0) or 0.0)
                    if xw > 0.0:
                        self.p_gw[(r, i, rp)] = xw / xet

    def _calibrate_factor_shares(
        self,
        benchmark: GTAPBenchmarkValues,
        sets: GTAPSets,
        taxes: GTAPTaxRates | None = None,
    ) -> None:
        """Calibrate factor share parameters.

        GAMS gf (comp.gms:3545) is a CET supply share over factor QUANTITIES:
        gf = xf/xft, with xf = EVFB/pf = EVFB*(1-kappaf) at benchmark (pf=1/(1-kappaf)).
        Using raw EVFB (the buyer-price payment) instead of xf biases gf whenever
        kappaf varies by activity (e.g. gtap7_3x3: gf 0.1846 vs GAMS 0.1805). Weight
        by xf = EVFB*(1-kappaf) to match GAMS.

        fnm (sector-specific, neither mf nor sf) factors are the ONE exception:
        GAMS's cal.gms computes gf(r,fnm,a,t) = xf.l*(pabs.l/pfy.l)**etaff — an
        ABSOLUTE level (pabs=pfy=1 at benchmark, so the price ratio is a no-op
        there), never normalized to sum to 1 across activities like the mf/sf
        branches. This p_gf is the ONLY source check/shock periods use for gf_share
        (gtap_model_equations.py's _use_p_gf_directly path trusts it as-is), so
        normalizing fnm here — even though the base-period build later overrides it
        correctly — silently corrupts every check/shock solve. Confirmed against a
        real GAMS run of gtap7_3x3: normalizing NatRes made gf 0.295/0.705 (sum=1)
        vs GAMS's actual 0.0079/0.0188 (bare xf level, sum≈0.027).
        """

        def _kappa(r, f, a):
            if taxes is None:
                return 0.0
            k = float(taxes.kappaf_activity.get((r, f, a), 0.0) or 0.0)
            if k == 0.0:
                k = float(taxes.kappaf.get((r, f), 0.0) or 0.0)
            return k

        fnm_factors = {f for f in sets.f if f not in sets.mf and f not in sets.sf}

        for r in sets.r:
            for f in sets.f:
                xf_by_a = {}
                for a in sets.a:
                    evfb = float(
                        benchmark.evfb.get((r, f, a), benchmark.vfm.get((r, f, a), 0.0))
                        or 0.0
                    )
                    if evfb <= 0.0:
                        continue
                    xf_by_a[a] = evfb * (1.0 - _kappa(r, f, a))
                if f in fnm_factors:
                    for a, xf in xf_by_a.items():
                        self.p_gf[(r, f, a)] = xf
                    continue
                total_xf = sum(xf_by_a.values())
                if total_xf > 0:
                    for a, xf in xf_by_a.items():
                        self.p_gf[(r, f, a)] = xf / total_xf

    def apply_equilibrium_snapshot(
        self, snapshot: GTAPEquilibriumSnapshot, sets: GTAPSets
    ) -> None:
        """Update share parameters using an equilibrium CSV snapshot."""
        xp = snapshot.get("xp")
        va = snapshot.get("va")
        x = snapshot.get("x")
        xw = snapshot.get("xw")
        xf = snapshot.get("xf")
        pf = snapshot.get("pf")

        def iter_ra(data):
            for key, value in data.items():
                if len(key) < 2:
                    continue
                yield key[0], key[1], value

        def iter_rai(data):
            for key, value in data.items():
                if len(key) < 3:
                    continue
                yield key[0], key[1], key[2], value

        def iter_raf(data):
            for key, value in data.items():
                if len(key) < 3:
                    continue
                yield key[0], key[1], key[2], value

        for r, a, xp_val in iter_ra(xp):
            if r not in sets.r or a not in sets.a or xp_val <= 0:
                continue
            va_val = va.get((r, a), 0.0)
            share = max(0.0, min(1.0, va_val / xp_val))
            self.p_va[(r, a)] = share
            self.p_nd[(r, a)] = max(0.0, 1.0 - share)

        for r, a, i, value in iter_rai(x):
            if (
                r not in sets.r
                or a not in sets.a
                or i not in sets.activity_commodities.get(a, [i]) + [i]
            ):
                continue
            xp_val = xp.get((r, a), 0.0)
            share = value / xp_val if xp_val > 0 else 0.0
            self.p_gx[(r, a, i)] = share

        for r in sets.r:
            for i in sets.i:
                activities = sets.commodity_activities.get(i, [])
                if not activities and i in sets.i_to_a:
                    activities = [sets.i_to_a[i]]
                if not activities:
                    continue

                total = sum(x.get((r, a, i), 0.0) for a in activities)
                if total <= 0.0:
                    positive = [a for a in activities if xp.get((r, a), 0.0) > 0.0]
                    if len(positive) == 1:
                        self.p_ax[(r, positive[0], i)] = 1.0
                    continue

                for a in activities:
                    value = x.get((r, a, i), 0.0)
                    self.p_ax[(r, a, i)] = value / total if value > 0.0 else 0.0

        factor_totals: dict[tuple[str, str], float] = defaultdict(float)
        for r, a, f, xf_val in iter_raf(xf):
            if r not in sets.r or a not in sets.a or f not in sets.f:
                continue
            factor_totals[(r, f)] += xf_val

        for r, a, f, xf_val in iter_raf(xf):
            if r not in sets.r or a not in sets.a or f not in sets.f:
                continue
            total = factor_totals.get((r, f), 0.0)
            share_supply = xf_val / total if total > 0 else 0.0
            self.p_gf[(r, f, a)] = share_supply

        activity_payments: dict[tuple[str, str], float] = defaultdict(float)
        factor_payments: dict[tuple[str, str, str], float] = {}
        for r, a, f, xf_val in iter_raf(xf):
            if r not in sets.r or a not in sets.a or f not in sets.f:
                continue
            key = (r, a, f)
            price = pf.get(key, None)
            if price is None:
                continue
            payment = xf_val * price
            factor_payments[key] = payment
            activity_payments[(r, a)] += payment

        for (r, a, f), payment in factor_payments.items():
            total = activity_payments.get((r, a), 0.0)
            share_value = payment / total if total > 0 else 0.0
            self.p_af[(r, f, a)] = share_value

        import_totals: dict[tuple[str, str], float] = defaultdict(float)
        for exporter, commodity, importer, flow in iter_rai(xw):
            if (
                exporter not in sets.r
                or importer not in sets.r
                or commodity not in sets.i
            ):
                continue
            import_totals[(importer, commodity)] += flow

        for exporter, commodity, importer, flow in iter_rai(xw):
            if (
                exporter not in sets.r
                or importer not in sets.r
                or commodity not in sets.i
            ):
                continue
            total = import_totals.get((importer, commodity), 0.0)
            share = flow / total if total > 0 else 0.0
            self.p_amw[(importer, commodity, exporter)] = share

        self.normalized.update_from_shares(self)


@dataclass
class GTAPShiftParameters:
    """Variables that act as multipliers/technology shifters."""

    axp: dict[tuple[str, str], float] = field(default_factory=dict)
    lambdand: dict[tuple[str, str], float] = field(default_factory=dict)
    lambdava: dict[tuple[str, str], float] = field(default_factory=dict)
    lambdaio: dict[tuple[str, str, str], float] = field(default_factory=dict)
    lambdaf: dict[tuple[str, str, str], float] = field(default_factory=dict)

    def load_from_gdx(self, gdx_path: Path) -> None:
        """Load technology shifters from the GDX."""
        self.axp = self._collapse(read_variable_levels_with_gdxdump(gdx_path, "axp"))
        self.lambdand = self._collapse(
            read_variable_levels_with_gdxdump(gdx_path, "lambdand")
        )
        self.lambdava = self._collapse(
            read_variable_levels_with_gdxdump(gdx_path, "lambdava")
        )
        self.lambdaio = self._collapse_io(
            read_variable_levels_with_gdxdump(gdx_path, "lambdaio")
        )
        self.lambdaf = self._collapse_factor(
            read_variable_levels_with_gdxdump(gdx_path, "lambdaf")
        )

    def _collapse(
        self, raw: dict[tuple[str, ...], float]
    ) -> dict[tuple[str, str], float]:
        grouped: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        for key, value in raw.items():
            if len(key) < 2:
                continue
            region, activity = key[0], key[1]
            time = key[2] if len(key) > 2 else ""
            grouped[(region, activity)][time] = value

        result: dict[tuple[str, str], float] = {}
        for node, time_map in grouped.items():
            for preferred in ("base", "t0"):
                if preferred in time_map:
                    result[node] = time_map[preferred]
                    break
            else:
                result[node] = next(iter(time_map.values()))
        return result

    def _collapse_factor(
        self, raw: dict[tuple[str, ...], float]
    ) -> dict[tuple[str, str, str], float]:
        grouped: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
        for key, value in raw.items():
            if len(key) < 3:
                continue
            region, factor, activity = key[0], key[1], key[2]
            time = key[3] if len(key) > 3 else ""
            grouped[(region, factor, activity)][time] = value

        result: dict[tuple[str, str, str], float] = {}
        for node, time_map in grouped.items():
            for preferred in ("base", "t0"):
                if preferred in time_map:
                    result[node] = time_map[preferred]
                    break
            else:
                result[node] = next(iter(time_map.values()))
        return result

    def _collapse_io(
        self, raw: dict[tuple[str, ...], float]
    ) -> dict[tuple[str, str, str], float]:
        grouped: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
        for key, value in raw.items():
            if len(key) < 3:
                continue
            region, commodity, activity = key[0], key[1], key[2]
            time = key[3] if len(key) > 3 else ""
            grouped[(region, commodity, activity)][time] = value

        result: dict[tuple[str, str, str], float] = {}
        for node, time_map in grouped.items():
            for preferred in ("base", "t0"):
                if preferred in time_map:
                    result[node] = time_map[preferred]
                    break
            else:
                result[node] = next(iter(time_map.values()))
        return result


@dataclass
class GAMSCalibrationDump:
    """Container for calibration/benchmark symbols exported from a GAMS dump GDX.

    The dump is used as a parity reference and optional override source. Symbol keys
    are normalized to lowercase and any trailing time dimension
    (`base`, `t0`, `check`, `shock`) is collapsed to a single benchmark slice.
    """

    source_gdx: Path
    derived_params: dict[str, dict[tuple[str, ...], float]] = field(
        default_factory=dict
    )
    benchmark_levels: dict[str, dict[tuple[str, ...], float]] = field(
        default_factory=dict
    )

    DEFAULT_DERIVED_SYMBOLS: ClassVar[tuple[str, ...]] = (
        "and",
        "ava",
        "io",
        "af",
        "gx",
        "gf",
        "gw",
        "ge",
        "gd",
        "amw",
        "alphaa",
        "alphad",
        "alpham",
        "alphan",
        "tmarg",
        "chipm",
        "chipd",
        "kappaf",
        "omegaf",
        "etaff",
        "esubt",
        "esubc",
        "esubm",
        "esubva",
        "sigmas",
        "omegaw",
        "axp",
        "aft",
        "aa",
        "lambdam",
        "lambdamg",
        "mtax",
        "etax",
    )

    DEFAULT_LEVEL_SYMBOLS: ClassVar[tuple[str, ...]] = (
        "xf",
        "xft",
        "xc",
        "xa",
        "xaa",
        "xda",
        "xma",
        "xm",
        "xd",
        "xmt",
        "xw",
        "xe",
        "xet",
        "xp",
        "va",
        "nd",
        "pf",
        "pfa",
        "pfy",
        "pft",
        "pa",
        "pd",
        "pm",
        "pe",
        "pet",
        "px",
        "pva",
        "pnd",
        "ps",
        "pmcif",
        "pefob",
        "pwmg",
        "ptmg",
        "yi",
        "yc",
        "yg",
        "kstock",
        "arent",
        "ytax",
        "etax",
        "mtax",
        "dintx",
        "mintx",
    )

    _TIME_LABELS: ClassVar[tuple[str, ...]] = ("base", "t0", "check", "shock")

    @classmethod
    def from_gdx(
        cls,
        path: Path,
        *,
        derived_symbols: Sequence[str] | None = None,
        level_symbols: Sequence[str] | None = None,
    ) -> GAMSCalibrationDump:
        gdx_path = Path(path).expanduser().resolve()
        if not gdx_path.exists():
            raise FileNotFoundError(f"GAMS calibration dump not found: {gdx_path}")

        gdx_data = read_gdx(gdx_path)
        derived: dict[str, dict[tuple[str, ...], float]] = {}
        levels: dict[str, dict[tuple[str, ...], float]] = {}

        for symbol in tuple(derived_symbols or cls.DEFAULT_DERIVED_SYMBOLS):
            values = cls._read_parameter_symbol(gdx_data, gdx_path, symbol)
            if values:
                derived[symbol.lower()] = cls._collapse_time_dimension(values)

        for symbol in tuple(level_symbols or cls.DEFAULT_LEVEL_SYMBOLS):
            values = read_variable_levels_with_gdxdump(gdx_path, symbol)
            if values:
                levels[symbol.lower()] = cls._collapse_time_dimension(values)

        return cls(source_gdx=gdx_path, derived_params=derived, benchmark_levels=levels)

    def get_derived(self, name: str) -> dict[tuple[str, ...], float]:
        return self.derived_params.get(str(name).lower(), {})

    def get_levels(self, name: str) -> dict[tuple[str, ...], float]:
        return self.benchmark_levels.get(str(name).lower(), {})

    @classmethod
    def _read_parameter_symbol(
        cls,
        gdx_data: dict[str, Any],
        gdx_path: Path,
        symbol: str,
    ) -> dict[tuple[str, ...], float]:
        candidates = [symbol, symbol.upper()]
        parsed: dict[tuple[str, ...], float] = {}
        matched_name = symbol

        for candidate in candidates:
            try:
                parsed = read_parameter_values(gdx_data, candidate)
            except (KeyError, ValueError):
                parsed = {}
            if parsed:
                matched_name = candidate
                break

        if not parsed:
            parsed = read_parameter_with_gdxdump(gdx_path, symbol)
            matched_name = symbol.upper()

        if not parsed:
            return {}

        try:
            parsed = reorder_parameter_keys(matched_name.upper(), parsed)
        except Exception:
            # Some dump symbols are not in the GTAP reorder map.
            pass

        normalized: dict[tuple[str, ...], float] = {}
        for key, value in parsed.items():
            key_tuple = tuple(key) if isinstance(key, tuple) else (str(key),)
            try:
                normalized[key_tuple] = float(value)
            except (TypeError, ValueError):
                continue
        return normalized

    @classmethod
    def _collapse_time_dimension(
        cls,
        values: dict[tuple[str, ...], float],
    ) -> dict[tuple[str, ...], float]:
        """Collapse trailing time dimension when present.

        If a key ends with a known time label, values are grouped by the prefix and
        a preferred label is selected in order: base, t0, check, shock.
        """
        grouped: dict[tuple[str, ...], dict[str, float]] = defaultdict(dict)

        for raw_key, raw_value in values.items():
            key = tuple(raw_key) if isinstance(raw_key, tuple) else (str(raw_key),)
            if key and str(key[-1]).lower() in cls._TIME_LABELS:
                core = tuple(str(part) for part in key[:-1])
                time_label = str(key[-1]).lower()
            else:
                core = tuple(str(part) for part in key)
                time_label = ""

            grouped[core][time_label] = float(raw_value)

        collapsed: dict[tuple[str, ...], float] = {}
        for core_key, by_time in grouped.items():
            selected: float | None = None
            for preferred in cls._TIME_LABELS:
                if preferred in by_time:
                    selected = by_time[preferred]
                    break
            if selected is None:
                selected = next(iter(by_time.values()))
            collapsed[core_key] = float(selected)
        return collapsed


@dataclass
class GTAPParameters:
    """Complete GTAP parameters container.

    This combines all parameter types for the GTAP model.
    """

    sets: GTAPSets = field(default_factory=GTAPSets)
    elasticities: GTAPElasticities = field(default_factory=GTAPElasticities)
    benchmark: GTAPBenchmarkValues = field(default_factory=GTAPBenchmarkValues)
    taxes: GTAPTaxRates = field(default_factory=GTAPTaxRates)
    shares: GTAPShareParameters = field(default_factory=GTAPShareParameters)
    calibrated: GTAPCalibratedShares = field(
        default_factory=GTAPCalibratedShares
    )  # GAMS-style calibrated shares
    shifts: GTAPShiftParameters = field(default_factory=GTAPShiftParameters)
    # Signo del subsidio a los factores del cierre (build_block_model lo fija) y
    # el signo con que se calibro de verdad (set_va_subsidy_basis los compara)
    va_subsidy_basis: VaSubsidyBasis = "gams"
    _calibrated_basis: VaSubsidyBasis = field(default="gams", repr=False)
    # CES nests at sigma = 1 of the closure (set_unit_sigma): "gams" = the 1.01
    # guards (#192), "gempack" = exact Cobb-Douglas (blocks/gtap/_cd.py)
    unit_sigma: UnitSigma = "gams"

    def load_from_gdx(
        self,
        gdx_path: Path,
        elasticity_gdx: Path | None = None,
        elasticity_override_gdx: Path | None = None,
    ) -> None:
        """Load all parameters from GDX file(s).

        Args:
            gdx_path: Path to GTAP GDX file with benchmark data (e.g., basedata-9x10.gdx)
            elasticity_gdx: Optional separate GDX file with elasticities (e.g., default-9x10.gdx)
            elasticity_override_gdx: Optional GDX used to override only omegas/sigmas
                after loading the base elasticity set (typically COMP.gdx).
        """
        from equilibria.templates.gtap.gtap_data_checks import check_sets

        # Persist source path for components that need to read raw symbols (e.g. EVFB/EVOS for kappaf init).
        self._source_gdx_path = gdx_path
        # First load sets
        self.sets.load_from_gdx(gdx_path)
        check_sets(self.sets, gdx_path)

        # Load elasticities from separate file if provided, otherwise from main file
        if elasticity_gdx is None:
            candidate = gdx_path.with_name("default-9x10.gdx")
            elast_file = candidate if candidate.exists() else gdx_path
        else:
            elast_file = elasticity_gdx
        self.elasticities.load_from_gdx(elast_file, self.sets)
        if elasticity_override_gdx is not None:
            self.elasticities.override_omegas_sigmas_from_gdx(
                elasticity_override_gdx, self.sets
            )
        self.elasticities.initialize_nested_elasticities(self.sets)  # Ensure coverage

        # Load benchmark and taxes from main file
        self.benchmark.load_from_gdx(gdx_path, self.sets)
        self.taxes.load_from_gdx(gdx_path, self.sets)
        self.taxes.derive_from_benchmark(self.benchmark, self.sets)
        self.shifts.load_from_gdx(gdx_path)

        # Calibrate share parameters (simple shares)
        self.shares.calibrate(self.benchmark, self.elasticities, self.sets, self.taxes)

        # Calibrate GAMS-style shares (and, ava, io, af, gx) from benchmark
        self._calibrate()

    def load_from_har(
        self,
        basedata_path: Path,
        sets_path: Path,
        default_path: Path,
        baserate_path: Path | None = None,
        filter_config=None,
    ) -> None:
        """Load all parameters from GEMPACK HAR/PRM files.

        Args:
            basedata_path: Path to basedata.har (benchmark monetary flows).
            sets_path: Path to sets.har (REG, COMM, ACTS, ENDW, MARG).
            default_path: Path to default.prm (elasticities).
            baserate_path: Optional baserate.har with explicit tax rate
                headers (RTMS, RTFD, RTFM, RTIN, RTXS). Required by the
                GTAPv7/GEMPACK pipeline (e.g. NUS333). Standard 7 GAMS
                aggregations (e.g. 9x10) ship only the 3 core HAR files
                and derive every tax rate from basedata wedges
                (`imptx = (VMSB-VCIF)/VCIF`, etc.); pass ``None`` (or omit)
                in that case.
        """
        from equilibria.templates.gtap.gtap_data_checks import check_sets

        self.sets.load_from_har(sets_path, default_path=default_path)
        check_sets(self.sets, sets_path)
        self.elasticities.load_from_har(default_path, self.sets)
        self.benchmark.load_from_har(basedata_path, self.sets)
        self.sets.set_output_pairs_from_make(self.benchmark.makb)
        if filter_config is not None:
            # Opt-in SAM filtering (CGEBox-style): remove small flows + re-balance
            # BEFORE calibration, so taxes/shares/calibrated all use the filtered SAM.
            from equilibria.templates.gtap.gtap_sam_filter import filter_sam

            self.benchmark = filter_sam(
                self.benchmark,
                self.sets,
                self.elasticities,
                self.taxes,
                filter_config,
                solver_name="ipopt",
            )
        if baserate_path is not None:
            self.taxes.load_from_har(baserate_path, self.sets, self.benchmark)
        else:
            self.taxes.derive_from_benchmark(self.benchmark, self.sets)
        self.shares.calibrate(self.benchmark, self.elasticities, self.sets, self.taxes)
        self._calibrate()

    def set_va_subsidy_basis(self, basis: VaSubsidyBasis) -> None:
        """Fija el signo del subsidio a los factores y recalibra si hace falta.

        La calibracion corre al cargar, antes de saber el cierre; el cierre
        gtap7_gempack la rehace con la cuna de los datos (ver
        :func:`factor_wedge_rates`). Se compara contra el signo con que se calibro
        de verdad (``_calibrated_basis``), no contra el atributo.
        """
        self.va_subsidy_basis = check_basis(basis)
        if self._calibrated_basis != basis:
            self._calibrate()

    def set_unit_sigma(self, mode: UnitSigma) -> None:
        """Stamp the closure's ``unit_sigma`` and, under ``"gempack"``, undo the load's
        #192 guard of the production nests (the load runs before the closure is known,
        as for ``set_va_subsidy_basis``) and recalibrate the shares at sigma = 1.

        ``"gams"`` changes no elasticity: a nest left at exactly 1 then refuses to build
        (#192), as before the switch existed."""
        self.unit_sigma = check_unit_sigma(mode)
        if (
            mode == "gempack"
            and self.elasticities.restore_unit_production_elasticities()
        ):
            self.shares.calibrate(
                self.benchmark, self.elasticities, self.sets, self.taxes
            )
            self._calibrate()

    def _calibrate(self) -> None:
        """Calibra (and, ava, io, af, gx) con el signo actual y lo anota."""
        self.calibrated.calibrate_from_benchmark(
            self.benchmark,
            self.elasticities,
            self.sets,
            self.taxes,
            va_subsidy_basis=self.va_subsidy_basis,
        )
        self._calibrated_basis = self.va_subsidy_basis

    def apply_equilibrium_snapshot(self, snapshot: GTAPEquilibriumSnapshot) -> None:
        """Override share parameters using an equilibrium CSV snapshot."""
        self.shares.apply_equilibrium_snapshot(snapshot, self.sets)

    def validate(self) -> tuple[bool, list[str]]:
        """Validate all parameters."""
        errors = []

        # Validate sets
        sets_valid, sets_errors = self.sets.validate()
        errors.extend(sets_errors)

        # Validate elasticities are within reasonable bounds
        for key, value in self.elasticities.esubva.items():
            if value < 0:
                errors.append(f"esubva{key} = {value} < 0")

        for key, value in self.elasticities.esubm.items():
            if value < 0:
                errors.append(f"esubm{key} = {value} < 0")

        return len(errors) == 0, errors

    def get_info(self) -> dict[str, Any]:
        """Get summary information."""
        is_valid, errors = self.validate()
        return {
            "sets": self.sets.get_info(),
            "valid": is_valid,
            "errors": errors,
            "n_elasticities": len(self.elasticities.esubva)
            + len(self.elasticities.esubm),
            "n_benchmark_values": len(self.benchmark.vom) + len(self.benchmark.vfm),
            "n_tax_rates": len(self.taxes.rto) + len(self.taxes.rtms),
            "n_share_params": len(self.shares.p_gx) + len(self.shares.p_alpham),
        }
