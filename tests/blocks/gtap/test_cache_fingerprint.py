"""Tests for the one cache key shared by the model cache and the seed cache.

Both caches used to build their own key by hand, so a stale-cache fix landed in
one and not the other (b15f9b9 / b5b191e).  The contract pinned here: ANY change
to the benchmark data, the closure, the flags or the code folders changes the
key, and a key that cannot cover all of that is ``None`` (= skip the cache).
"""

from types import SimpleNamespace

import pytest

from equilibria.blocks.gtap import fingerprint
from equilibria.sources import dataset_dir


class _Closure:
    def __init__(self, **kw):
        self._d = {"name": "base", "if_sub": True, "va_subsidy_basis": "gtap", **kw}

    def model_dump(self):
        return dict(self._d)


def _params(**over):
    bm = {
        "evfb": {("USA", "Land", "Food"): 1.0},
        "vfm": {("USA", "Land", "Food"): 2.0},
        "vkb": {"USA": 3.0},
        "vdfb": {("USA", "Food"): 4.0},
        "vmfb": {("USA", "Food"): 5.0},
        "vst": {("USA", "Food"): 6.0},
    }
    tx = {
        "rtf": {("USA", "Land", "Food"): 0.1},
        "kappaf_activity": {("USA", "Land", "Food"): 0.2},
    }
    for k, v in over.items():
        (bm if k in bm else tx)[k] = v
    return SimpleNamespace(
        benchmark=SimpleNamespace(**bm),
        taxes=SimpleNamespace(**tx),
        elasticities=SimpleNamespace(esubva={("USA", "SER"): 1.26}),
        shifts=SimpleNamespace(lambdava={}),
    )


def _fp(params=None, closure=None, namespace="model", **flags):
    return fingerprint.fingerprint(
        namespace,
        params=params or _params(),
        closure=closure or _Closure(),
        residual_region="ROW",
        **flags,
    )


def test_same_inputs_same_key():
    assert _fp() == _fp()


@pytest.mark.parametrize(
    "group", ["evfb", "vfm", "vkb", "vdfb", "vmfb", "vst", "rtf", "kappaf_activity"]
)
def test_every_benchmark_group_moves_the_key(group):
    """vdfb/vmfb/vst were missing from the seed key."""
    assert _fp(_params(**{group: {("X",): 9.9}})) != _fp()


@pytest.mark.parametrize(
    "group,attr",
    [
        ("taxes", "rtms"),  # two runs differing only in tariffs shared a model
        ("taxes", "rtxs"),
        ("benchmark", "vom"),
        ("benchmark", "makb"),
        ("shares", "p_va"),
        ("calibrated", "and_param"),
    ],
)
def test_any_params_array_moves_the_key(group, attr):
    """Every array on params counts, not a hand-picked list of 8."""
    p = _params()
    if getattr(p, group, None) is None:
        setattr(p, group, SimpleNamespace())
    setattr(getattr(p, group), attr, {("USA",): 0.5})
    assert _fp(p) != _fp()


def test_nested_objects_and_sets_are_covered():
    p = _params()
    p.shares = SimpleNamespace(normalized=SimpleNamespace(value_added_share={"x": 1.0}))
    q = _params()
    q.shares = SimpleNamespace(normalized=SimpleNamespace(value_added_share={"x": 2.0}))
    assert _fp(p) != _fp(q)
    p.sets = SimpleNamespace(r=["USA", "EU"], i_to_a={"Food": "Food"})
    q2 = _params()
    q2.shares = p.shares
    q2.sets = SimpleNamespace(r=["USA", "ROW"], i_to_a={"Food": "Food"})
    assert _fp(p) != _fp(q2), "string data outside the numeric groups is covered"


def test_flags_written_onto_params_are_covered():
    """build_block_model writes va_subsidy_basis / _capflex_risk onto params."""
    p = _params()
    p.va_subsidy_basis = "gams"
    q = _params()
    q.va_subsidy_basis = "gempack"
    assert _fp(p) != _fp(q)


def test_elasticities_and_shifts_move_the_key():
    p = _params()
    p.shifts.lambdava[("USA", "SER")] = 1.10
    assert _fp(p) != _fp()
    q = _params()
    q.elasticities.esubva[("USA", "SER")] = 1.0
    assert _fp(q) != _fp()


def test_every_closure_field_moves_the_key():
    """The seed key kept 5 hand-picked fields and missed va_subsidy_basis."""
    assert _fp(closure=_Closure(va_subsidy_basis="other")) != _fp()
    assert _fp(closure=_Closure(new_field=1)) != _fp()


def test_residual_region_flags_and_namespace_move_the_key():
    assert _fp(base_calibrated=True) != _fp(base_calibrated=False)
    assert _fp(namespace="seed") != _fp(namespace="model")
    k = fingerprint.fingerprint(
        "model", params=_params(), closure=_Closure(), residual_region="EU"
    )
    assert k != _fp()


def test_key_starts_with_namespace():
    assert _fp(namespace="seed2").startswith("seed2-")


def test_uncoverable_inputs_give_none():
    assert _fp(closure=object()) is None, "closure without model_dump"
    assert (
        fingerprint.fingerprint(
            "model",
            params=SimpleNamespace(benchmark=None, taxes=None),
            closure=_Closure(),
            residual_region="ROW",
        )
        is None
    )
    assert _fp(_params(evfb={("USA",): object()})) is None, "unreadable value"
    assert _fp(_params(evfb={("USA",): "x"})) is None, "string in a numeric group"
    empty = _params()
    for name in vars(empty.benchmark):
        setattr(empty.benchmark, name, {})
    assert _fp(empty) is None, "an all-empty benchmark covers no data"
    weird = _params()
    weird.extra = object()  # default repr carries a memory address
    assert _fp(weird) is None


def test_code_folders_cover_build_and_solve():
    """The seed comes out of a full settle solve, so solver code shapes it too."""
    for rel in ("blocks/gtap", "templates/gtap", "solver", "backends", "core"):
        assert rel in fingerprint.CODE_FOLDERS
    # Imported by the build from outside those folders (PR #101 review).
    for rel in ("contracts", "babel/gdx"):
        assert rel in fingerprint.CODE_FOLDERS
    assert "model.py" in fingerprint.CODE_FILES


def test_any_py_file_in_the_code_folders_moves_the_key(monkeypatch, tmp_path):
    root = tmp_path / "equilibria"
    files = [
        "blocks/gtap/floors.py",  # missing from the old hand list
        "templates/gtap/recipe.py",
        "templates/gtap/altertax/outer_loop.py",  # nested folder
        "solver/path_capi.py",
        "backends/pyomo_backend.py",
        "core/variables.py",
        "blocks/base.py",
        "model.py",
        "contracts/base.py",
    ]
    for rel in files:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("original\n")
    monkeypatch.setattr(fingerprint, "_package_root", lambda: root)

    for rel in files:
        before = _fp()
        (root / rel).write_text("edited\n")
        assert _fp() != before, f"{rel} does not affect the key"
        (root / rel).write_text("original\n")

    before = _fp()
    new = root / "solver" / "new_module.py"
    new.write_text("x = 1\n")
    assert _fp() != before, "a new module in a code folder must move the key"


def test_non_python_files_do_not_move_the_key(monkeypatch, tmp_path):
    root = tmp_path / "equilibria"
    (root / "solver").mkdir(parents=True)
    (root / "solver" / "path_capi.py").write_text("x\n")
    monkeypatch.setattr(fingerprint, "_package_root", lambda: root)
    before = _fp()
    (root / "solver" / "__pycache__").mkdir()
    (root / "solver" / "__pycache__" / "path_capi.cpython-312.pyc").write_bytes(b"\0")
    assert _fp() == before


def test_real_tree_has_every_code_path():
    root = fingerprint._package_root()
    paths = fingerprint.CODE_FOLDERS + fingerprint.CODE_FILES
    missing = [rel for rel in paths if not (root / rel).exists()]
    assert not missing, f"CODE_FOLDERS lists absent paths: {missing}"


# ── Paths count by content; what cannot be encoded deterministically → no key ──


def test_a_path_on_params_counts_by_file_content(tmp_path):
    """load_from_gdx stores its source path on params: the same data loaded from
    another location must share the key (PR #101 review)."""
    a = tmp_path / "a" / "basedata.gdx"
    b = tmp_path / "b" / "basedata.gdx"
    c = tmp_path / "c" / "basedata.gdx"
    for f, content in ((a, b"same"), (b, b"same"), (c, b"other")):
        f.parent.mkdir()
        f.write_bytes(content)

    def with_source(path):
        p = _params()
        p._source_gdx_path = path
        return p

    assert _fp(with_source(a)) == _fp(with_source(b))
    assert _fp(with_source(a)) != _fp(with_source(c))
    assert _fp(with_source(tmp_path / "missing.gdx")) is None


_GDX_9x10 = dataset_dir("9x10") / "basedata-9x10.gdx"


@pytest.mark.skipif(not _GDX_9x10.exists(), reason="basedata-9x10.gdx not present")
def test_a_real_gdx_loaded_from_two_places_shares_the_key(tmp_path):
    """Copy the whole data folder: load_from_gdx also reads sibling files
    (default-9x10.gdx), so a lone copy of basedata is genuinely other data."""
    import shutil

    from equilibria.templates.gtap.gtap_parameters import GTAPParameters

    copy_dir = tmp_path / "data"
    shutil.copytree(_GDX_9x10.parent, copy_dir)
    a = GTAPParameters()
    a.load_from_gdx(_GDX_9x10)
    b = GTAPParameters()
    b.load_from_gdx(copy_dir / _GDX_9x10.name)
    assert _fp(a) is not None
    assert _fp(a) == _fp(b)


def test_enums_are_covered_by_value():
    import enum

    class Mode(enum.Enum):
        A = "a"
        B = "b"

    p, q = _params(), _params()
    p.mode, q.mode = Mode.A, Mode.B
    assert _fp(p) is not None
    assert _fp(p) != _fp(q)


@pytest.mark.parametrize(
    "value",
    [
        lambda x: x,  # every function used to hash alike
        object,  # a class
        {object(), object()},  # set ordered by memory address
        {object(): 1.0},  # dict key with a memory-address repr
    ],
)
def test_values_without_a_deterministic_encoding_give_none(value):
    p = _params()
    p.extra = value
    assert _fp(p) is None


def test_a_pandas_series_keeps_its_index():
    pd = pytest.importorskip("pandas")
    p, q = _params(), _params()
    p.extra = pd.Series([1.0, 2.0], index=["USA", "EU"])
    q.extra = pd.Series([1.0, 2.0], index=["USA", "ROW"])
    assert _fp(p) != _fp(q)


def test_closure_is_walked_like_params():
    """A set-valued closure field must not change the key across processes."""
    assert _fp(closure=_Closure(fixed=frozenset({"a", "b"}))) == _fp(
        closure=_Closure(fixed=frozenset({"b", "a"}))
    )
    assert _fp(closure=_Closure(fixed=object())) is None


# A seed settled under one numeric stack must not be served to another: on
# 20x41 a seed written under Pyomo 6.9.5 / SciPy 1.17.1 was reused under
# Pyomo 6.10.1 / SciPy 1.18.0 (same data, closure and code) and the shock died
# on xaa[IND,Rice,gov,base] = -5.6e-7; with the cache off the same env matched
# Table 1 exactly.


@pytest.mark.parametrize("dist", ["pyomo", "numpy", "scipy", "pandas"])
def test_a_numeric_dependency_version_moves_the_key(monkeypatch, dist):
    import importlib.metadata as md

    real = md.version
    before = _fp()
    monkeypatch.setattr(
        md, "version", lambda name: "0.0.0-other" if name == dist else real(name)
    )
    assert _fp() != before, f"{dist} version does not affect the key"


def test_python_version_moves_the_key(monkeypatch):
    import sys

    before = _fp()
    monkeypatch.setattr(sys, "version", "3.99.0 (other build)")
    assert _fp() != before


def test_a_missing_dependency_still_gives_a_key(monkeypatch):
    """pymumps is optional: absent is a state to key on, not a reason to skip."""
    import importlib.metadata as md

    real = md.version

    def version(name):
        if name == "pymumps":
            raise md.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(md, "version", version)
    key = _fp()
    assert key is not None
    assert key == _fp()


def _digest(obj, numeric=True):
    import hashlib

    h = hashlib.sha256()
    fingerprint._feed(h, obj, numeric, fast=True)
    return h.hexdigest()


def test_a_dict_of_numbers_keeps_the_rules_of_the_cell_walk():
    """The numbers of a dict are encoded as one array: 1 and 1.0 alike, rounded to 10
    decimals, key order irrelevant, any key or value change moves the digest."""
    base = {("a", "x"): 1.0, ("b", "y"): 2.5, ("c", "z"): -3}
    assert _digest(base) == _digest({("c", "z"): -3.0, ("a", "x"): 1, ("b", "y"): 2.5})
    assert _digest(base) == _digest({**base, ("b", "y"): 2.5 + 1e-12})
    assert _digest(base) != _digest({**base, ("b", "y"): 2.5 + 1e-9})
    assert _digest(base) != _digest({("a", "x"): 1.0, ("b", "w"): 2.5, ("c", "z"): -3})
    assert _digest(base) != _digest({("a", "x"): 1.0, ("b", "y"): 2.5})
    # a value moved to another key is another dict
    assert _digest({"a": 1.0, "b": 2.0}) != _digest({"a": 2.0, "b": 1.0})


def test_a_dict_of_numbers_is_not_walked_cell_by_cell(monkeypatch):
    big = {(f"r{i}", f"c{j}"): float(i * 100 + j) for i in range(30) for j in range(30)}
    calls = []
    real = fingerprint._feed

    def spy(h, obj, numeric, depth=0, *, fast=False):
        calls.append(type(obj))
        return real(h, obj, numeric, depth, fast=fast)

    monkeypatch.setattr(fingerprint, "_feed", spy)
    fingerprint._feed(fingerprint.hashlib.sha256(), big, True, fast=True)
    assert len(calls) < 10


def test_the_default_encoding_walks_cell_by_cell():
    """The frozen snapshot photos hash params with ``_feed``'s default encoding."""
    import hashlib

    a, b = hashlib.sha256(), hashlib.sha256()
    fingerprint._feed(a, {"x": 1.0}, True)
    b.update(b"{" + repr("x").encode() + b":" + b"n" + repr(1.0).encode() + b"}")
    assert a.hexdigest() == b.hexdigest()


def test_bools_and_strings_in_a_dict_still_take_the_cell_walk():
    assert _digest({"a": True}) != _digest({"a": 1})
    with pytest.raises(fingerprint._Uncoverable):
        _digest({"a": 1.0, "b": "text"}, numeric=True)


def test_huge_numbers_keep_moving_the_digest():
    assert _digest({"a": 1e300}) != _digest({"a": 2e300})
