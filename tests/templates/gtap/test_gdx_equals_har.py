"""A GTAP v7 base gives the same parameters from GDX as from HAR (MAR-379).

9x10 is not enough: only one activity uses its land, and its elasticities are the
defaults, so 10x7 (land and natural resources in three activities) is written as GDX in
the names of standard_gtap_7, and once more with elasticities that are nobody's default.
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import pytest

from equilibria.babel.gdx.symbols import Parameter, Set
from equilibria.babel.gdx.writer import write_gdx
from equilibria.babel.har.reader import read_har
from equilibria.sources import dataset_dir
from equilibria.templates.gtap.gtap_data_checks import (
    ELASTICITIES,
    FLOWS,
    GDX_NAMES,
    OPTIONAL_ELASTICITIES,
    OPTIONAL_FLOWS,
)
from equilibria.templates.gtap.gtap_parameters import GTAPParameters
from equilibria.templates.gtap.gtap_sets import GTAPSets

SETS = ("REG", "COMM", "ACTS", "ENDW", "MARG")
MOBILITY = {"ENDWM": "ENDM", "ENDWS": "ENDS", "ENDWF": "ENDF"}
#: Filled from GDX only: older names of flows compared here under their GTAP v7 name, and
#: the tax revenues of the file, which the rates of the model do not come from.
GDX_ONLY = {
    "benchmark": {"vom", "vdfm", "vifm", "vpm", "vgm", "vxmd", "viws", "vims"},
    "taxes": {"rtfd", "rtms"},
}


def _from_har(folder: Path) -> GTAPParameters:
    params = GTAPParameters()
    params.load_from_har(
        folder / "basedata.har", folder / "sets.har", folder / "default.prm"
    )
    return params


def _write_gdx(folder: Path, out: Path, sets_file: bool) -> Path:
    """The HAR files of ``folder`` as the GDX files of standard_gtap_7."""
    sets, flows, elasticities = (
        read_har(folder / name) for name in ("sets.har", "basedata.har", "default.prm")
    )

    def subset(name: str, header: str) -> Set:
        labels = [[str(e).strip()] for e in sets[header].array]
        return Set(name=name, dimensions=1, elements=labels)

    def parameters(har: dict, names: dict[str, str]) -> list:
        labels = {s: [str(e).strip() for e in sets[s].array] for s in SETS}
        out = []
        for header, spec in names.items():
            if header not in har:
                continue
            axes = [labels[s] for s in spec.split()]
            array = har[header].array
            records = [
                ([axis[k] for axis, k in zip(axes, at, strict=True)], float(array[at]))
                for at in zip(*array.nonzero(), strict=True)
            ]
            name = GDX_NAMES.get(header, header)
            out.append(Parameter(name=name, dimensions=len(axes), records=records))
        return out

    main: list = [subset(s, s) for s in SETS]
    write_gdx(
        out / "basedata.gdx", main + parameters(flows, {**FLOWS, **OPTIONAL_FLOWS})
    )
    specs = {**ELASTICITIES, **OPTIONAL_ELASTICITIES}
    write_gdx(out / "default-9x10.gdx", main + parameters(elasticities, specs))
    if sets_file:
        mobility: list = [subset(name, header) for name, header in MOBILITY.items()]
        write_gdx(out / "sets.gdx", main + mobility)
    return out / "basedata.gdx"


def _assert_same(gdx: GTAPParameters, har: GTAPParameters) -> None:
    for field in dataclasses.fields(GTAPSets):
        if field.name not in {"aggregation_name", "source_gdx"}:
            assert getattr(gdx.sets, field.name) == getattr(har.sets, field.name), (
                field.name
            )
    for part in ("elasticities", "benchmark", "taxes"):
        for name, want in vars(getattr(har, part)).items():
            got = getattr(getattr(gdx, part), name)
            if name in GDX_ONLY.get(part, ()) or not isinstance(want, dict):
                continue
            if name.startswith("_"):
                assert got == want, f"{part}.{name}"
                continue
            # a zero is written by one format and left out by the other
            got, want = ({k: v for k, v in d.items() if v} for d in (got, want))
            assert got == pytest.approx(want, rel=1e-6, abs=1e-9), f"{part}.{name}"


def test_the_9x10_base_is_the_same_from_the_two_formats() -> None:
    gdx = GTAPParameters()
    gdx.load_from_gdx(dataset_dir("9x10") / "basedata-9x10.gdx")
    _assert_same(gdx, _from_har(dataset_dir("9x10")))


@pytest.mark.parametrize("sets_file", [True, False], ids=["sets", "no-sets"])
def test_a_base_with_land_in_several_activities_is_the_same(
    tmp_path: Path, sets_file: bool
) -> None:
    """Without a file of sets, the kind of a factor comes from its name."""
    folder = dataset_dir("gtap7_10x7")
    gdx = GTAPParameters()
    gdx.load_from_gdx(_write_gdx(folder, tmp_path, sets_file))
    har = _from_har(folder)
    assert (har.sets.sf, "NatRes" in har.sets.mf) == (["Land"], False)
    _assert_same(gdx, har)


def test_elasticities_other_than_the_defaults_are_read(tmp_path: Path) -> None:
    """ESUBG, RORFLEX and ESUBS used to be left out for 1, 10 and 1, and a SUBPAR of
    zero (Cobb-Douglas) for 1."""
    from equilibria.babel.har.writer import write_har

    folder = tmp_path / "har"
    shutil.copytree(
        dataset_dir("gtap7_10x7"), folder, ignore=shutil.ignore_patterns("g*", "e*")
    )
    prm = read_har(folder / "default.prm")
    for header, value in (("ESBG", 0.5), ("RFLX", 3.0), ("ESBS", 0.2)):
        prm[header].array[...] = value
    prm["SUBP"].array[0] = 0.0
    write_har(folder / "default.prm", prm)
    gdx = GTAPParameters()
    gdx.load_from_gdx(_write_gdx(folder, tmp_path, True))
    har, got = _from_har(folder), gdx.elasticities
    assert set(got.esubg.values()) == {0.5}
    assert set(got.rorflex.values()) == {3.0}
    assert list(got.sigmam.values()) == pytest.approx([0.2] * len(har.sets.marg))
    assert got.subpar == pytest.approx(har.elasticities.subpar)
    assert 0.0 in got.subpar.values()
    _assert_same(gdx, har)
