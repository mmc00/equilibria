# data/

Everything equilibria reads or is compared against that is not code lives here
(ADR-0010): input datasets, the reference models that produce results (GAMS
`.gms`), the results of those models (GAMS `.nl`/GDX, GEMPACK HAR/SL4), and the
small files the readers are tested with. `src/` holds code, `tests/` holds
tests; neither holds data.

> Migration in progress (`specs/data/changes/one-data-folder/`). Until each
> phase lands, its files are still in their old place,
> `src/equilibria/templates/reference/`. The input datasets moved in
> phase 1; the GAMS model and the GAMS results that run locally in phase 2a;
> the GAMS results that need NEOS, both FBEP variants, nus333 and 9x10 in
> phase 2b; the reader, solver and snapshot fixtures in phase 4
> (`gdx_tests/specimens/`, `solver_tests/`, `sam_tests/`, and the `equilibria_*`
> and `gams_burfisher_levels` folders next to their dataset). Phase 3b moved
> the GEMPACK results and what is computed from them, and removed
> `tests/fixtures/` and `runs/`.

## Layout

One dataset is one folder, named exactly as the code names it. Its results sit
next to it, one folder per tool and variant.

```
data/
  gtap7/
    gams_jgea/                the official JGEA supplementary files, untouched
    gams/                     the GAMS GTAP v7 model that runs (derived_from gams_jgea)
    gempack/tools/            the scripts that drive GEMPACK; every GEMPACK result hashes gempack/
    gempack_rungtap375/       RunGTAP 3.75's gtapv7.tab 7.0 and .sti, unchanged (the source of its gtapv7.exe)
    gempack_rungtap375_levels/  that TAB patched for six more levels (derived_from gempack_rungtap375)
    gtap7_3x3/
      basedata.har sets.har default.prm ...   + source.yaml (kind: data)
      gams_nl_altertax_ifsub0_fbep-zero/     .nl per phase + source.yaml (kind: result)
      gams_nlp_gtap_ifsub1_fbep-header/      GDX
      gams_mcp_gtap_ifsub1_fbep-header/      GDX
      gempack_tm10_s8-16-32_capflex/         updated.har, sl4dump.har, run.cmf
      gempack_altertax-rungtap_tms-rate10_s8-16-32/   RunGTAP's AlterTax button
      gempack_altertax-gams_tms-rate10_s8-16-32/      the same with GAMS altertax's parameters
      sltoht_tm10_s8-16-32_capflex/          step 2: solution.sl4, sl4levels.har
      gemsim_levels6_tm10_s8-16-32_capflex/  step 4: six more levels
    gtap7_10x7/ ...
    nus333/
      gempack_burfisher/<exp>/               Burfisher's book experiments (gtapuv7.exe)
      sltoht_burfisher/<exp>/                their sl4dump (+ levels for tbl45a, me9c, gtapv7)
      gemsim_burfisher_gragg/<exp>/          the same with Gragg 2-4-6
      sltoht_burfisher_gragg/<exp>/          their sl4dump and levels
      gempack_tm<k>_s8-16-32_dpsaveswap/     tm 1-10 with the retired swap closure
    9x10/ ...
  gtap7_rungtap_burfisher/    tools that record nus333 and 9x10 with RunGTAP's own programs on a Windows VM, no GEMPACK licence (kind: model)
  horridge_simple/            Horridge's SIMPLE (kind: model) and its gemsim_<experiment>/ results
  gtap6/
    gempack_purdue62/         Purdue GTAP 6.2 gtap.tab, decomp.tab, init.cmf, unchanged (kind: model)
    gtap6_3x3/ ...            + gemsim_<shock>_<closure>/ results
  gtap6_rungtap/              tools and .cmf files that record GTAP 6.2 with RunGTAP's CORRSENS gtap.exe on a Windows VM (kind: model)
  gtapcour/
    gempack_rungtap375_irtsprof/  RunGTAP 3.75's GTAPCOUR (Cournot, IRTS, entry/exit): gtapcour.tab, .sti, 12 .exp, unchanged (kind: model)
    gtapcour_28x3/            Morocco-EU 28x3 data (HAR + default.prm) + gempack_<experiment>/ results
  gtapcour_shocks/            tools and .cmf files that record GTAPCOUR with GEMSIM, 17 experiments (kind: model)
  gtapcour_rungtap/           tools that record the same jobs with RunGTAP's gtapcour.exe on a Windows VM (kind: model)
  gtapcour_steps/             tools that record the five FTA jobs at Gragg 40-80-120 with the same program, into gempack_<experiment>_gragg40/ (kind: model)
  gtapcour_steps_fine/        the same five jobs at Gragg 80-160-240 and 160-320-480, into gempack_<experiment>_gragg80/ and _gragg160/ (kind: model)
  gtaptp14/
    gempack_rungtap375_tp14/  RunGTAP 3.75's GTAPTP14 (Francois, imperfect competition and scale economies): gtaptp14.tab, .sti, .exp, .shf, .shk, unchanged (kind: model)
    gtaptp14_3x2/             Japan-ROW 3x2 data (HAR + default.prm) + gempack_<experiment>/ results
  gtaptp14_shocks/            tools and .cmf files that record GTAPTP14 with GEMSIM, 2 shocks x Gragg and Euler (kind: model)
  gtaptp14_rungtap/           tools that record the same jobs with RunGTAP's GTAPTP14.exe on a Windows VM (kind: model)
  pep/
    gams/                     PEP-1-1 v2.1 solved as an MCP, base and export-tax cut, and the script that runs it (kind: model)
    pep2/                     its SAM and parameters + gams_mcp_<experiment>/ results
  gdx_tests/                  GDX format specimens for the reader tests (specimens/: one folder per generator)
  solver_tests/               solver output files (.sol) for the backend tests
  sam_tests/                  input-output tables for the sam_tools tests
```

## source.yaml

Every folder of results, every dataset folder and every model folder has one.
It is written by a script, never by hand:

```bash
python scripts/dev/write_source.py --folder data/gtap7/gtap7_3x3/gams_ifsub0 \
    --kind result --model gtap7 --dataset gtap7_3x3 --tool gams --tool-version 53.1.0 \
    --variant ifsub=0 --variant closure=capFix \
    --model-file data/gtap7/gams/comp.gms --data-dir data/gtap7/gtap7_3x3 \
    -- gams comp.gms --ifsub=0
```

The script runs the command in the folder, times it, and records the command,
the tool and solver, the exit code, the sha256 of every input and output, and
the machine it ran on (OS, CPU, cores, RAM; never host or user names). If the
command fails, nothing is written. Input data and models, which are not
generated, are recorded with `--no-run` and their `--source` (and `--license`).

`tests/data/test_data_tree.py` fails when a file has no `source.yaml`, when an
input changed after a result was generated, when an output was edited, or when
a record is still `pending`.

## Datasets present

| Folder | What |
|---|---|
| `gtap7/gtap7_{3x3,3x4,5x5,10x7,15x10,20x41}/` | GTAP v7 aggregations (HAR + `v7_consolidated.gdx`) |
| `gtap7/gtap7_3x3_esubc/` | `gtap7_3x3` with invented ESUBT and ESUBC, different from each other, for the tests: in the other v7 bases the two are equal |
| `gtap6/gtap6_{3x3,3x4,5x5,10x7,15x10,20x41}/` | GTAP v6 aggregations (HAR) |
| `gtap7/nus333/` | Burfisher's NUS333 package: HAR data and the book's experiments (`.exp`, `.shk`, `.prm`) |
| `gtap7/9x10/` | GTAP Standard 7 GAMS distribution, HAR inputs |
| `manage/gha_gtap9/` | MANAGE-WB Ghana bridge files (from GTAP 9 through `gtapSamV6.gms`); see MANAGE results below |

`nus333` and `9x10` also ship inside the wheel (`load_bundled("gtap", name)`).
Code finds a dataset by name:

```python
from equilibria.sources import dataset_dir

har = dataset_dir("gtap7_3x3") / "basedata.har"
```

To add a dataset: copy its files into `data/<model>/<name>/` and record it with
`write_source.py --kind data --no-run --model <model> --dataset <name> --source
"<where it comes from>" --license "<terms>"`.

## GAMS results

`data/gtap7/gams/` is the model that runs; `source.yaml` there lists every file
that differs from `gams_jgea/` with what changed and why. Each result folder is
`gams_<form>_<mode>_ifsub<k>_fbep-<variant>`:

| Part | Values |
|---|---|
| `form` | `nl` (CONVERT `.nl` of each phase), `nlp` (IPOPT solve), `mcp` (PATH solve) |
| `mode` | `gtap`: the pure model (`comp.gms`), base then the tariff shock; `altertax`: `comp_altertax.gms`, whose `check` step uses the altertax CD elasticities before the shock |
| `ifsub<k>` | GAMS `ifSUB`: `0` keeps the substituted equations explicit, `1` substitutes them |
| `fbep-<variant>` | how the factor subsidies enter (#187): `zero` is the official `getData.gms` (`fbep = 0`, `ftrv = evfp - evfb`); `header` injects the HAR's FTRV and FBEP headers after it, FBEP with its sign flipped (the HAR stores the subsidy negative, `cal.gms` takes `fctts = -fbep/evfb`), and `FTRV = 0` where a cell is subsidised with no factor tax. The MCP references used the injection since #24, but with the HAR's sign: those old files carried the subsidy as a tax |

Every result exists in both variants, so a test names the one it compares
against (below). `nus333` has no FBEP header; its one result is `fbep-zero`.

What is recorded:

| Dataset | Results |
|---|---|
| `gtap7_3x3`, `gtap7_5x5`, `gtap7_10x7` | `nl` altertax, `nlp` and `mcp` in both modes, ifSUB 0 and 1 |
| `gtap7_3x3_esubc` | `mcp` gtap ifSUB=1, `fbep-header` |
| `gtap7_3x4` | altertax only: `nl`, `nlp`, `mcp`, ifSUB 0 and 1 |
| `gtap7_15x10` | `nl` altertax; `mcp` in both modes, ifSUB 0 and 1 |
| `gtap7_20x41` | `nlp` gtap ifSUB=1 only, solved with CONOPT on NEOS (below) |
| `9x10` | `mcp` gtap ifSUB=1 (`comp.gms`); `fbep-zero` replaces the old `COMP.csv` |
| `nus333` | `mcp` gtap ifSUB=0, `fbep-zero` (the book's model, `comp_nus333.gms`) |

`gtap7_5x5` has no `nlp` altertax ifSUB=0: with the altertax elasticities at
1 the CES price equations become `1 = 1` and the `check` step has no unique
solution (#192).

`data/gtap7/gams/tools/regenerate_gams.py` regenerates them from `data/gtap7/gams/`, one
job per folder through `write_source.py`; a folder that already has a
`source.yaml` is skipped, so a stopped run resumes.

Local or NEOS: CONVERT and IPOPT have no size limit with the local license, so
every `nl` and `nlp` result is local, except `gtap7_20x41`. PATH stops at 1000
rows, so the local `mcp` results are `gtap7_3x3` ifSUB=1 and `nus333` (under
the limit); the other MCP results, and `gtap7_20x41`, run on NEOS
(`regen_gams_reference.py --where neos`). A NEOS result records
`run.machine.os: "NEOS server"` with the other machine fields empty, and a
`neos:` block with what is needed to replicate it:

```yaml
neos:
  job: 24345626                 # NEOS job number
  submitted_utc: '2026-11-02T17:06:31+00:00'
  finished_utc: '2026-11-02T17:07:03+00:00'
  category: cp                  # NEOS queue: category, solver, input method
  solver: PATH
  input_method: GAMS
  options: ''
  sent_sha256: 34c5...          # sha256 of the exact model.gms sent
```

`tool_version` is the GAMS version NEOS reports in the returned `.lst`, not the
local one. The job password and the e-mail address are never written. A job
that fails, or comes back with a model status other than 1 or 2, records
nothing.

`gtap7_20x41`: PATH does not solve it on NEOS (time limit, or a stall in the
CHE consumer block), so its results are NLP solves with CONOPT
(`--nlp-solver conopt`). They go through the same NEOS queue, so `neos.solver`
says `PATH` while `solver.name` says CONOPT. `SUBPAR` of CHE sits at the GTAP
floor (1e-6), which puts `zcons(CHE)` near 1e-10, below the solvers'
tolerances; these runs scale `zcons` and `zconseq` by their calibrated level
(`--scale-zcons`), and `notes` says so.

## MANAGE results

`data/manage/gams_wb/` holds the World Bank MANAGE-WB files the Ghana run reads,
untouched (github.com/worldbank/MANAGE-WB at 4de012a, MIT with the World Bank
IGO Rider). `data/manage/gams/` is the model that runs on macOS without the GUI
or GDXXRW (derived_from `gams_wb`; `source.yaml` lists every change with its
commit on the local branch `mac-one-year`); `run_gha_one_year.sh` runs it.
`gha_gtap9/` is the Ghana dataset: the bridge files that branch's
`gtapSamV6.gms` makes from `dat/gtapData9.gdx`, derived from the GTAP 9 Data Base
(Aguiar, Narayanan and McDougall 2016, Journal of Global Economic Analysis 1(1)).
Its results are one solved year, the task Baseline with `none.inc`: base year
2014, 2015 solved, dynamics, damages and links off. A folder is
`gams_mcp_baseline_y<year>_<mcp_solver>`:

| `mcp_solver` | Where |
|---|---|
| `nlpec-ipopt` | local, NLPEC with IPOPT (PATH and CONOPT4 exceed the local license at 9,452 rows); also keeps the CONVERT scalar model at the start and at the solution and the NEOS file |
| `path` | NEOS, PATH on that NEOS file (job 25276438, collected, not resubmitted) |

```python
reference("gha_gtap9", "gams", form="mcp", task="baseline", year=2015,
          mcp_solver="nlpec-ipopt")
reference("gha_gtap9", "gams", form="mcp", task="baseline", year=2015,
          mcp_solver="path")
```

## GEMPACK results

Made on the Windows machine (`scripts/windows/README.md`): the matrix by
`gempack/tools/regenerate_gempack.py` (phase 3a-1), the rest by
`gempack/tools/regenerate_paper.py` (phase 3a-2). A folder is named
`<tool>_<variant>`, and `tool` is the program that made its primary output:

| tool | program | release on that machine |
|---|---|---|
| `gempack` | RunGTAP's compiled `gtapv7.exe` / `gtapuv7.exe` | 12.1.003 |
| `gemsim` | GEMSIM on a TAB `tablo` compiled (the levels TABs, Horridge's SIMPLE) | 11.3.004 |
| `sltoht` | `sltoht` on a solution, and `export_sl4_levels.py` for its levels | 11.3.004 |

- **`tool_version` is the release of the program that made the primary output.**
  The 66 matrix records (`gtap7_*/gempack_tm*_cap*`) say 12.1.003, the release
  of `gtapv7.exe`, but their `sl4dump.har` was made by `sltoht` 11.3.004; their
  `sltoht_console.txt` shows it. They are not re-recorded (maintainer,
  2026-11-03). From phase 3a-2 on, a record lists every other program it ran
  under `external`, with its path, sha256 and release.
- **`external`** records files that are never put in the repository: RunGTAP's
  `.exe`, the `C:\GP` programs, and what `tablo` compiles (`.gss`, `.gst`).
  `check_tree()` does not read it.
- **`notes`** says when Windows did not start a program and the job retried it.
- **`nus333` and `9x10`** (`tool_version: rungtap-3.75`): RunGTAP 3.75's own programs
  on a Windows VM, no GEMPACK licence (`gtap7_rungtap_burfisher/`, MAR-326). Their
  `gemsim` records keep the tool name of the first runs; `vm.txt` names the program.
- **Variant keys**: `shock` (percent), `steps` (`"8-16-32"`), `closure`
  (`capFlex`, `capFix`, or `dpsaveSwap`, the retired `swap dpsave = del_tbalry`
  of `runs/`), `experiment` and `method` (`book` or `gragg`) for Burfisher's
  exercises. The 20x41 `dpsaveSwap` folder adds `outcome: abort`: GEMPACK stops
  there, and that stop is the result.
- **Not recorded**: ME4A and ME4B with Gragg 2-4-6 (GEMSIM: "Accuracy too
  low"), and `levels.txt`, the `sltoht` text the levels are parsed from (60 MB
  for 20x41; `sltoht` rebuilds it from `solution.sl4`).

```python
reference("gtap7_3x3", "gempack", shock=10, steps="8-16-32", closure="capFlex")
reference("nus333", "gemsim", experiment="me9c", method="gragg")
reference("gtap7_20x41", "gemsim", shock=10, steps="8-16-32", closure="capFix",
          tab="gtapv7_levels")
```

### Altertax

`gempack/tools/regenerate_altertax.py` makes two references per dataset, both
solved with RunGTAP's altertax closure and Gragg 8-16-32. By default it covers
the datasets with a GAMS altertax reference (`gtap7_{3x3,3x4,5x5,10x7,15x10}`);
`gtap7_20x41`, `9x10` and `nus333` have none to compare against and were made
with `--datasets 9x10 gtap7_20x41 nus333`. `nus333` uses the condensed
`gtapv7.exe` here, not the `gtapuv7.exe` of the book's RunGTAP version.

| `parameters` | What it is |
|---|---|
| `rungtap` | The file RunGTAP's Tools..AlterTax uses (`altparv7.exe`): Cobb-Douglas throughout, ESBD = ESBM = 1, all factors mobile, the CDE turned off |
| `gams` | `default.prm` with the values of `comp_altertax.gms`: ESBV, ESBT, ESBC = 1, ESBD = ESBM = 0.95, ETRE = -1, all factors sluggish |

- **Shock**: `tms-rate10`, the tariff rate times 1.1 on every flow (`imptx * 1.1`
  in the GAMS altertax model, `rate% 10` in RunGTAP). It is not `tm = uniform 10`.
- **Investment differs from GAMS in both**: `gtapv7.tab` has no ESUBI, so it is
  Leontief where GAMS altertax is Cobb-Douglas.
- `parameters.prm` and `tms_rate10.shk` are kept next to the results, with
  `summary.har` (GTAPSUM) and `volume.har` (GTAPVOL), which the matrix records
  do not keep.

```python
reference("gtap7_3x3", "gempack", mode="altertax", parameters="gams")
```

## Using a reference in a test

Ask for it by what it is, never by path:

```python
from equilibria.sources import reference

folder = reference("gtap7_3x3", "gams", form="nl", mode="altertax", ifsub=0,
                   fbep="zero")
```

`find_reference()` takes the same arguments and returns `None` instead of
raising, for a test that skips when the result is not there.

It raises when no folder matches (say, the result exists only for `ifsub=1`) or
when more than one does (leave out `fbep` and both variants match: the test has
to say which).

## Rules

- No new folders or files at the repository root; `scripts/dev/check_layout.py`
  rejects them in pre-commit and CI.
- File and folder names are lowercase English. Names that come from an upstream
  source keep theirs, listed with the reason in `check_layout.py`.
- Commit messages are English (`scripts/dev/check_commit_msg.py`).
