<div align="center">

<img src="https://raw.githubusercontent.com/mmc00/equilibria/main/docs/assets/logo.svg" alt="equilibria logo" width="120"/>

# equilibria

**A Python framework for Computable General Equilibrium modeling**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Documentation](https://img.shields.io/badge/docs-sphinx-blue.svg)](https://equilibria.readthedocs.io/)
[![DOI](https://zenodo.org/badge/1143895755.svg)](https://doi.org/10.5281/zenodo.23675339)
[![Coverage](https://codecov.io/gh/mmc00/equilibria/branch/main/graph/badge.svg)](https://codecov.io/gh/mmc00/equilibria)
[![Sponsor](https://img.shields.io/github/sponsors/mmc00?label=Sponsor&logo=GitHub)](https://github.com/sponsors/mmc00)

*Build CGE models from modular blocks — like LEGO for economists — and check them against GAMS and GEMPACK.*

**Created by [Marlon Molina](https://github.com/mmc00)**

[Installation](#installation) •
[Quick Start](#quick-start) •
[Documentation](https://equilibria.readthedocs.io/) •
[Roadmap](https://github.com/mmc00/equilibria/blob/main/docs/roadmap.md) •
[Contributing](#contributing)

</div>

---

## Why equilibria?

CGE models are usually written in GAMS or GEMPACK. **equilibria** brings them
to Python without giving up the reference implementations: every template is
checked against them cell by cell.

| | |
|---|---|
| 🧱 **Models built from blocks** | A model is a stack of blocks, each declaring its parameters, variables and equations. GTAP Standard 7 is eight of them. |
| ✅ **Checked against the originals** | GAMS and GEMPACK are the source of truth. Parity gates compare every solved cell, same engine on both sides. |
| 🔁 **One model, two solve forms** | The same model solves as an MCP (PATH, through its C API) or as an NLP (IPOPT), like GAMS's `ifMCP`. |
| 🌐 **Native data I/O** | A pure-Python reader and writer for GEMPACK HAR files, a GDX reader, and SAM tools (audit, balancing, MIP → SAM). |

Templates today: **GTAP Standard 7** (multi-period, both `ifSUB` modes),
**GTAP 6.2**, **GTAPCOUR** (GTAP 6.1 with Cournot oligopoly), **MANAGE-WB**
(the World Bank's model, Ghana), **PEP-1-1 v2.1** (`pep_pyomo`) and a didactic
**simple open economy**.

---

## Installation

```bash
pip install "equilibria[path]"
```

The release on PyPI is `1.0.0`. [These names](https://equilibria.readthedocs.io/en/latest/guide/stable_names.html)
do not change in any 1.x version.

The `path` extra installs [`path-capi-python`](https://pypi.org/project/path-capi-python/),
which MCP solves use. The PATH solver itself is not on PyPI; get it from its authors:

1. Download the PATH libraries for your platform from
   <https://pages.cs.wisc.edu/~ferris/path/julia/> (macOS arm64:
   `libpath50.silicon.dylib` and `liblusol.silicon.dylib`; Linux: `.so`;
   Windows: `.dll`) and point to them:
   ```bash
   export PATH_CAPI_LIBPATH=/absolute/path/to/libpath50.silicon.dylib
   export PATH_CAPI_LIBLUSOL=/absolute/path/to/liblusol.silicon.dylib
   ```
2. Without a license PATH stops at 300 variables, which is smaller than the
   quickstart model. The PATH authors publish a free evaluation license in
   <https://pages.cs.wisc.edu/~ferris/path/julia/LICENSE>; set it as
   `PATH_LICENSE_STRING`.

NLP solves use IPOPT through the `ipopt` extra (`cyipopt`), which needs an Ipopt
installation on the system.

To check what is installed and what is missing, run:

```bash
equilibria doctor
```

It lists PATH, its license and the solver packages, each with how to get it,
and exits with 1 when something an MCP solve needs is missing.

Other extras: `family` (JAX, for `backend="family"`: the same models as JAX arrays,
with no Pyomo model), `excel`, `viz` (matplotlib, plotly), `poi` (PyOptInterface),
`modelcache` (cloudpickle), `docs`, `all`. The `family` backend needs MUMPS for
large datasets, which comes from conda-forge, not pip (`conda install -c
conda-forge pymumps`; see the installation guide, Windows included).

To work on equilibria itself, install from source:

```bash
git clone https://github.com/mmc00/equilibria.git
cd equilibria
pip install -e ".[pyomo,path,ipopt,excel]"
```

See [Solving with PATH](https://equilibria.readthedocs.io/en/latest/guide/path_capi.html)
for where equilibria looks for the PATH libraries.

---

## Quick Start

### GTAP: a tariff shock

```python
from equilibria.gtap import (
    GTAP, ClosureConfig, Exercise, gtap_static, load, regional_ev, results, shock,
)

params = load("nus333")  # ships in the package
closure = ClosureConfig.gtap_default()
# +10% on the power of ROW's tariff on US manufactures, as in a GEMPACK .EXP
ex = Exercise(
    GTAP(params, closure, residual_region="ROW"),
    gtap_static("gtap", solve_check=True),
    shock=shock({"tms": {("MFG", "USA", "ROW"): 10.0}}, params, closure),
)
run = ex.run()

print(run["shock"]["code"])         # optimal
print(regional_ev(ex.model.pyomo))  # {'USA': -0.1243..., 'ROW': 0.1059...}
print(results(ex))                  # welfare, real GDP and trade by region
```

The exercise solves `check → shock` in one go, as GAMS's `loop(tsim)`; the base
is not solved, its levels are the benchmark.
The full walk-through, including the comparison against GAMS, is the
[GTAP quickstart](https://equilibria.readthedocs.io/en/latest/guide/gtap_quickstart.html).

### PEP: the reference shock

```python
import copy
from pathlib import Path

from pyomo.environ import value

import equilibria.templates
from equilibria.templates.pep_calibration_unified import PEPModelCalibrator
from equilibria.templates.pep_pyomo.pep_pyomo_equations import build_pep_model
from equilibria.templates.pep_pyomo.pep_pyomo_scenarios import apply_sim1_export_tax_cut
from equilibria.templates.pep_pyomo.pep_pyomo_solver import solve_pep

data = Path(equilibria.templates.__file__).parent / "reference" / "pep2" / "data"
state = PEPModelCalibrator(
    sam_file=data / "SAM-V2_0.gdx", val_par_file=data / "VAL_PAR.xlsx"
).calibrate()

# SIM1 of the GAMS reference: export tax rates × 0.75, solved as an MCP
shocked = apply_sim1_export_tax_cut(copy.deepcopy(state), factor=0.75)
m = build_pep_model(shocked, variant="base", form="mcp")
print(solve_pep(m).code, round(value(m.GDP_BP), 1))  # 1 46748.2 (GAMS: 46748.2)
```

See the [PEP quickstart](https://equilibria.readthedocs.io/en/latest/guide/pep_quickstart.html).

### Data: read and write GEMPACK HAR files

```python
import numpy as np

from equilibria.babel.har import HarWriter, read_har

data = read_har("data/gtap7/gtap7_3x3/basedata.har")  # dict[name -> HeaderArray]
vdpp = data["VDPP"]
print(vdpp.long_name, vdpp.array.shape, vdpp.set_names)

with HarWriter("synthetic.har") as w:
    w.add_set("REG", ["USA", "ROW"])
    w.add_set("COMM", ["AGR", "MFG"])
    w.add_array("VDPP", np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                set_names=["COMM", "REG"], long_name="domestic private purchases")
```

More in [HAR file I/O](https://equilibria.readthedocs.io/en/latest/guide/har_io.html)
and [MIP → SAM](https://equilibria.readthedocs.io/en/latest/guide/mip_to_sam.html).

---

## How it is built

A model is a stack of blocks, written for one period and copied once per
period; a shock is one instrument cell that differs in the `shock` period;
the driver follows a recipe and holds no model logic. The
[architecture overview](https://equilibria.readthedocs.io/en/latest/guide/architecture.html)
explains it with pictures, and each rule is an Architecture Decision Record
in [`docs/adr/`](https://github.com/mmc00/equilibria/tree/main/docs/adr/).

## Status

What matches what, measured: the
[GTAP coverage matrix against GAMS](https://equilibria.readthedocs.io/en/latest/guide/gtap7_coverage_matrix.html),
the [one against GEMPACK](https://equilibria.readthedocs.io/en/latest/guide/gtap7_coverage_matrix_gempack.html),
and the [PEP coverage matrix](https://equilibria.readthedocs.io/en/latest/guide/pep_coverage_matrix.html).
What comes next: [docs/roadmap.md](https://github.com/mmc00/equilibria/blob/main/docs/roadmap.md).

## Examples

`examples/cge/` walks through the framework step by step, from sets and
parameters to a model on the Pyomo backend:

```bash
python examples/cge/example_01_basic_setup.py
```

---

## Citation

If you use **equilibria** in your research, please cite it. GitHub's
"Cite this repository" button reads [`CITATION.cff`](https://github.com/mmc00/equilibria/blob/main/CITATION.cff); the
archived releases are on Zenodo:

```bibtex
@software{equilibria,
  author = {Molina, Marlon},
  title  = {equilibria: A Python Framework for CGE Modeling},
  year   = {2026},
  doi    = {10.5281/zenodo.23675339},
  url    = {https://github.com/mmc00/equilibria}
}
```

---

## Getting help and reporting problems

Questions, bugs and wrong numbers go to
[GitHub Issues](https://github.com/mmc00/equilibria/issues). For a bug, include the
equilibria version (`python -c "import equilibria; print(equilibria.__version__)"`),
the output of `equilibria doctor`, and the smallest code that reproduces it. For a
number that differs from GAMS or GEMPACK, say which model, dataset, closure and
shock, and which cell.

---

## Contributing

We welcome contributions! See [CONTRIBUTING.md](https://github.com/mmc00/equilibria/blob/main/CONTRIBUTING.md) for guidelines.
Everyone taking part follows the [Code of Conduct](https://github.com/mmc00/equilibria/blob/main/CODE_OF_CONDUCT.md).

### Dev quickstart

```bash
uv sync --dev
uv tool install prek && prek install   # pre-commit hooks (ruff + ty + hygiene)
prek run --all-files
```

Hooks are fast hygiene only (format / lint / type, no solver). Use `prek`, not
`pre-commit` — same config, faster runner. See [CONTRIBUTING.md](https://github.com/mmc00/equilibria/blob/main/CONTRIBUTING.md)
for the `ty` ratchet and the separate parity gates.

---

## Support equilibria

equilibria is free, open-source software maintained by one person. If it is
useful to you or your team, you can support its development through
[GitHub Sponsors](https://github.com/sponsors/mmc00). Sponsorship helps keep it
maintained, documented and easy to install, add new models, publish the
validation against GAMS and GEMPACK openly, and pay for the computing time that
large models need.

The software is free; the data are not always: GTAP models need a GTAP Data Base
license from the [Center for Global Trade Analysis](https://www.gtap.agecon.purdue.edu/).

---

## License

MIT License - see [LICENSE](https://github.com/mmc00/equilibria/blob/main/LICENSE) for details.

---

## Acknowledgments

**equilibria** builds on the shoulders of giants:

- [PEP Network](https://www.pep-net.org/) - Standard CGE methodology
- [GTAP](https://www.gtap.agecon.purdue.edu/) - Global trade analysis
- [IFPRI](https://www.ifpri.org/) - CGE modeling resources
- [Pyomo](https://www.pyomo.org/) - Optimization modeling
- The broader CGE modeling community

---

<div align="center">

**[Documentation](https://equilibria.readthedocs.io/)** •
**[GitHub](https://github.com/mmc00/equilibria)**

*Created by [Marlon Molina](https://github.com/mmc00) • Made with ❤️ for economists who code*

</div>
