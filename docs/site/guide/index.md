---
orphan: true
---

# User guide map

The documentation is organized in five areas — this page is the map.

**Start here** — [Installation](installation.md), then the
[architecture overview](architecture.md) for how the framework fits
together. The [comparison with other CGE tools](comparison.md) says when to use
another one.

**Templates** — the [templates overview](templates.md) lists every model
template and its parity status; then per-template guides:
[GTAP quickstart](gtap_quickstart.md), [GTAP 6.2 quickstart](gtap6_quickstart.md),
[GTAPCOUR quickstart](gtapcour_quickstart.md),
[MANAGE-WB quickstart](manage_quickstart.md),
[PEP quickstart](pep_quickstart.md),
[welfare decomposition](welfare_decomposition.md),
[the equations of a model](equations.md).

**Data & solvers** — [the SAM of each model](sam_accounts.md),
[a SAM from GTAP](sam_from_gtap.md),
[MIP → SAM](mip_to_sam.md) balancing,
[HAR I/O](har_io.md), and the [PATH C API](path_capi.md) solver wrapper.

**Validation & parity** — [benchmarks](benchmarks.md) and the coverage
matrices, one page per (model × reference): GTAP 7 —
[against GAMS](gtap7_coverage_matrix.md) ·
[against GEMPACK](gtap7_coverage_matrix_gempack.md) ·
[equation correspondence](gtap7_corong_correspondence.md) ·
[linearization study](gtap7_gempack_linearization_study.md); PEP-1-1
[coverage](pep_coverage_matrix.md); GTAP 6.2
[against GEMSIM](gtap6_parity_matrix.md); GTAPCOUR
[against GEMPACK](gtapcour_parity_matrix.md); MANAGE-WB
[against GAMS](manage_parity_matrix.md).

**Reference** — the [names that do not change](stable_names.md), the [API reference](../api/index.md) and the
[changelog](../changelog.md).

The {doc}`example gallery <../gallery/index>` complements these chapters
with short, runnable scripts re-executed on every documentation build.
