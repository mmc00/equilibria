# Installation

`equilibria` requires Python 3.10 or newer.

## From PyPI (when published)

```bash
pip install equilibria
```

## From source

```bash
git clone https://github.com/mmc00/equilibria.git
cd equilibria
pip install -e ".[pyomo,ipopt,excel]"
```

## Optional extras

| Extra | Pulls in | Use when |
|-------|----------|----------|
| `pyomo` | Pyomo + a backend solver wiring | Solving full CGE models |
| `ipopt` | `cyipopt` | NLP solves with IPOPT |
| `excel` | `openpyxl`, `xlrd` | Reading SAM/MIP from Excel |
| `viz`  | `matplotlib`, `plotly` | Plotting results |
| `poi` | `pyoptinterface` | The PyOptInterface backend |
| `modelcache` | `cloudpickle` | Caching built GTAP models on disk |
| `family` | `jax` | `backend="family"`: the models as JAX arrays, no Pyomo (needs MUMPS, below) |
| `docs` | Sphinx + MyST + sphinx-gallery | Building these docs |

## PATH for MCP solves

GTAP and PEP solve their MCP form with PATH through
[`path-capi-python`](https://github.com/mmc00/path-capi-python), a separate
project that equilibria imports but does not vendor. {doc}`path_capi` explains
how to install it and where equilibria looks for the wrapper and for the PATH
libraries. NLP solves (IPOPT) do not need it.

## MUMPS for the JAX backend

`backend="family"` solves with Newton steps, and each step factors a sparse
Jacobian. MUMPS (through PyMUMPS) does that factorization; without it the
models fall back to scipy's direct LU. That is fine for the small bases, but on
a large one (GTAP 7 20x41, a GTAPCOUR base with many goods and regions) the LU
fill takes many times MUMPS's time, and a run may not finish its first step.

`pip` and `uv` cannot install MUMPS; conda-forge has it for Linux, macOS and
Windows:

```bash
conda install -c conda-forge pymumps
```

On Windows, take conda-forge's MUMPS built with Intel Fortran (`ifx`), not the
default `flang` build: on one GTAP 7 20x41 Jacobian the `flang` build took 20 s
to analyse and factor and 4.1 s to refactor, the `ifx` build 4.7 s and 1.4 s, as
fast as MUMPS on a Mac; the BLAS (OpenBLAS or MKL) changed nothing. One
environment that has run the GTAP 7 20x41 base on JAX:

```powershell
conda create -y -p C:\eq\env_ifx -c conda-forge python=3.12 "mumps-seq=5.8.2=ifx*" pymumps mpi4py
conda install -y -p C:\eq\env_ifx -c conda-forge intel-fortran-rt
$env:PATH = "C:\eq\env_ifx;C:\eq\env_ifx\Library\bin;C:\eq\env_ifx\Scripts;$env:PATH"
python -m pip install "equilibria[family]"
```

Which solver a run uses:

- GTAP 6.2 and GTAPCOUR take MUMPS whenever `import mumps` works, else the
  direct LU.
- GTAP 7's JAX road reads `EQUILIBRIA_GTAP_TR_LINSOLVE`: `mumps`, or `direct`
  when the variable is unset ({doc}`jax_backend`).

`equilibria doctor` says whether PyMUMPS is installed. To check a run instead of the
installation, call `equilibria.doctor.diagnose(ex)` ({doc}`gtap_quickstart`).

## Logging

`equilibria` follows the standard library convention: every module uses
`logging.getLogger(__name__)`, and the top-level `equilibria` logger has a
`NullHandler` attached so logs are silent by default.

For scripts and notebooks, opt in with:

```python
import equilibria
equilibria.setup_logging(level="INFO")
```
