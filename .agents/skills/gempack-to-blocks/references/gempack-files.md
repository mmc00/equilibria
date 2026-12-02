# GEMPACK reference files and Command-file forms

Worked example: `data/horridge_simple/` (the model folder: `simple.tab`, `simdata.har`, the
`.cmf` files) and its `gemsim_<experiment>/` result folders; readers in
`src/equilibria/templates/horridge_simple/data.py`, `cmf.py` and `parity.py`.

## The folders

- A GEMPACK model folder is `kind: model` in its `source.yaml` (TABLO, HAR and Command files
  together), so `equilibria.sources.dataset_dir` (kind `data` only) does not find it. Look up
  the kind-model folder whose `model` is the dataset name (`data.model_folder`).
- Each recorded run is a `kind: result` folder found with
  `equilibria.sources.reference(dataset, "gemsim", experiment=...)`, never by path. A new run
  is recorded with `scripts/dev/write_source.py`, under its own experiment name.

## The files of a result folder, and which one to trust

List the headers of every file before choosing (step 1).

| File | Holds | Use |
|---|---|---|
| `run.cmf` | the closure and the shocks of the run | the source of truth for the run: read it, never retype it |
| `sl4dump.har` (from `sltoht`) | one header per variable (`0001`...; `coeff_name` = the variable), the cumulative result of every cell, including partly exogenous variables | **the reference for the variables**; percent changes (a `(change)` variable: the ordinary change) |
| `solution.sl4` | the same results, packed | not the reference: `read_sl4_changes` cannot place partly exogenous variables ("not decoded"), and a linear TABLO has no levels (`read_sl4_levels` raises `KeyError`) |
| `updated.har` | the post-shock data (values `p*x`) | an independent check of price times quantity |
| `gemsim_console.txt` | the method (Gragg 4-6-8), and "N results are judged accurate to K figures" | GEMSIM's own accuracy: the floor for any gap (`parity.gemsim_accuracy`) |

Rebuild a reference level as `check * (1 + x/100)` on our own solved `check` period
(`(change)`: `check + x`), not on the raw data: on float32 HAR files the raw data is
unbalanced by about 1e-4 and the `check` solve absorbs it.

`sl4dump.har` is float32 (about 7 digits) and GEMSIM is accurate to 5 or 6 figures (3 on
some large runs): expect gaps near 1e-6 relative, not 1e-9.

## Command-file forms

| Form | Meaning |
|---|---|
| `Exogenous afac ffac fqexp;` | every cell of each listed variable is exogenous |
| `Exogenous xfac("capital", IND);` | the named cells; `Rest endogenous;` ends the list |
| `swap xfac("capital",IND) = ffac("capital",IND);` | the left side becomes exogenous, the right side endogenous, cell by cell. Before the swap the left must be endogenous and the right exogenous; anything else is an error |
| `shock afac("Labor", "srv") = -10;` | one cell, a GEMPACK percentage: the level becomes `prior * (1 + pct/100)` |
| `shock afac("Labor", IND) = uniform -2;` | a set name as an argument: every element of the set |
| `shock pfimp = uniform 10;` | no arguments: every cell |
| one value for several cells without `uniform`, a cell shocked twice, a shock on an endogenous cell | errors, as GEMSIM |
| `"srv"`, `Srv`, `"capital"`, `Capital` | names are case-insensitive: match elements without case |
| `! ...` | a comment to the end of the line (TABLO: `! ... !`) |

Take every variable's domain from the TABLO's `Variable` statements
(`cmf.tablo_domains`), not from a typed table. Reject a closure the template does not know,
so a new Command file cannot run silently under the wrong fixed set.

A closure test types the expected cells by hand from the Command file
(`tests/templates/horridge_simple/test_cmf.py`: `FIXCAP`, `MOBCAP`); comparing "the cells
the reader says" with themselves is circular and hid a backwards swap once.

## Shock kinds

| Kind | Level from a GEMPACK value |
|---|---|
| percent | `prior * (1 + pct/100)` |
| reciprocal (the block's shifter is 1/instrument) | keep the TABLO instrument as a variable, tie it with a link row (`LAM * AFAC = 1`), shock the instrument as a percent |
| change (`(change)` variable) | `prior + value` |
| post-solve variable (no levels row) | not a shock: raise |
