"""The model print of the saved Pyomo photos: code split into Pyomo-only and shared."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

from equilibria.blocks.gtap import fingerprint as fp

ROOT = fp._package_root()


def _data(tmp_path, text="vom"):
    f = tmp_path / "basedata.har"
    f.write_text(text)
    return [f]


def _closure(**extra):
    return SimpleNamespace(model_dump=lambda: {"if_sub": True, **extra})


def _module(path: Path) -> str:
    rel = path.relative_to(ROOT.parent).with_suffix("")
    return ".".join(rel.parts).removesuffix(".__init__")


def test_pyomo_only_and_shared_partition_the_code_files():
    pyomo = set(fp.pyomo_only_files())
    shared = set(fp.shared_files())
    assert pyomo and shared
    assert not pyomo & shared
    family = set((ROOT / "family").rglob("*.py"))
    assert pyomo | shared == set(fp._code_files(ROOT)) | family


def test_code_digest_matches_the_cache_key_digest():
    # the caches' fingerprint() must not change: same hashing over the same files
    assert fp.code_digest(fp._code_files(ROOT)) == fp._code_digest()


def test_a_photo_sees_the_code_and_not_the_text(tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "_package_root", lambda: tmp_path)
    f = tmp_path / "m.py"

    def digest(code: str) -> str:
        f.write_text(code, encoding="utf-8")
        return fp.photo_code_digest([f])

    code = """def f(x, n):
    'doc'
    if x < 0.5:  # comment
        raise ValueError(f"{n}: bad {x}")
    log.warning("low %s", x)
    return x.find("pf") + 1
"""
    was = digest(code)
    for a, b in (
        ("'doc'", "'other'"),
        ("# comment", "# other"),
        ('f"{n}: bad {x}"', 'f"wrong {x} in {n}"'),
        ('"low %s"', '"small %s"'),
    ):
        assert digest(code.replace(a, b)) == was, a
    for a, b in (
        ("x < 0.5", "x < 0.6"),
        ("x < 0.5", "x <= 0.5"),
        ('"pf"', '"pft"'),
        ("+ 1", "+ 2"),
        ("ValueError", "KeyError"),
        ("def f(x, n)", "def f(x, n=1)"),
    ):
        assert digest(code.replace(a, b)) != was, (a, b)


def test_model_print_ignores_env_in_equality(tmp_path):
    a = fp.model_print(
        data_files=_data(tmp_path),
        closure=_closure(),
        residual_region="ROW",
        linsolve="mumps",
    )
    b = fp.model_print(
        data_files=_data(tmp_path),
        closure=_closure(),
        residual_region="ROW",
        linsolve="direct",
    )
    assert a is not None and b is not None
    assert a.env["linsolve"] == "mumps" and b.env["linsolve"] == "direct"
    assert a == b
    assert fp.ModelPrint.from_dict(a.to_dict()) == a


def test_model_print_sees_data_and_closure(tmp_path):
    a = fp.model_print(
        data_files=_data(tmp_path),
        closure=_closure(),
        residual_region="ROW",
        linsolve="mumps",
    )
    other_closure = fp.model_print(
        data_files=_data(tmp_path),
        closure=_closure(savf="capFlex"),
        residual_region="ROW",
        linsolve="mumps",
    )
    other_region = fp.model_print(
        data_files=_data(tmp_path),
        closure=_closure(),
        residual_region="USA",
        linsolve="mumps",
    )
    assert a is not None
    assert other_closure is not None
    assert other_region is not None
    assert a.closure != other_closure.closure
    assert a.closure != other_region.closure
    assert a.data == other_closure.data
    (tmp_path / "other").mkdir()
    other_data = fp.model_print(
        data_files=_data(tmp_path / "other", "vom2"),
        closure=_closure(),
        residual_region="ROW",
        linsolve="mumps",
    )
    assert other_data is not None
    assert other_data.data != a.data


def test_no_family_module_imports_pyomo_only_files():
    pyomo = {_module(p) for p in fp.pyomo_only_files()}
    sources = [
        *(ROOT / "family").rglob("*.py"),
        ROOT / "backends" / "family_backend.py",
    ]
    hits = []
    for src in sources:
        for node in ast.walk(ast.parse(src.read_text())):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            hits += [(src.name, n) for n in names if n in pyomo]
    assert hits == []


def test_an_empty_later_field_keeps_the_closure_print() -> None:
    """fixed_real_wage came after the committed photos: left empty it must not change
    the print of a closure (the frozen photos would all go stale), set it must."""
    import hashlib

    from equilibria.blocks.gtap.fingerprint import _closure_digest, _feed
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig

    c = GTAPClosureConfig.gtap_default()
    before = c.model_dump()
    del before["fixed_real_wage"]
    h = hashlib.sha256()
    _feed(h, before, numeric=False)
    assert _closure_digest(c) == h.hexdigest()[:24]
    u = GTAPClosureConfig.gtap_default(fixed_real_wage={"LABOR": ("USA",)})
    assert _closure_digest(u) != _closure_digest(c)
