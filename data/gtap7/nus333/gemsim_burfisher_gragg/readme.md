# Burfisher's exercises with Gragg and the levels of six more variables

The same exercises as `../gempack_burfisher/`, rerun with two changes:

- **Gragg 2-4-6 in every exercise**, also in the six the book solves with
  one-step Johansen (TBL45A/B/C, TBL64, ME4A/B). A model in levels need not match
  a one-step linear extrapolation; with Gragg it is comparable.
- **Levels of `rore`, `y`, `pinv`, `qinv`, `pva` and `pe`** in
  `sltoht_burfisher_gragg/<exp>/sl4levels.har`: `pre * (1 + pct / 100)`, with `pre`
  from the data.

They run on RunGTAP 3.75's own `gtapuv7.exe` (`gtapv7.exe` for GTAPV7), which needs
no GEMPACK licence (`data/gtap7_rungtap_burfisher/tools/`, MAR-326). The folder and
the tool keep the name of the first runs, made with GEMSIM on a TAB patched to report
those six levels. The two agree: 4e-6 relative in the updated data, 3e-6 in the
levels; `EV` and the welfare decomposition differ by rounding (at most
1e-6 of the largest value).

Each `<exp>/` folder is one record (its `source.yaml` says how and where it
ran). `sltoht_burfisher_gragg/<exp>/` holds the `sltoht` export of the same
solution: `sl4levels.har` (pre and post levels) and `sl4dump.har` (% changes).

| File | What it is |
|---|---|
| `solution.sl4` | the solution; its levels are read from `sl4levels.har` |
| `updated.har` | the updated data; post `VDFB` comes from here |
| `run.cmf` | the command file that ran, with the method and the steps |
| `gemsim_console.txt` | the console of the program |
| `vm.txt` | the Windows VM and the program that solved it, with its sha256 |

`me8` and `tbl813` run their `-dir.exp` (as in `../gempack_burfisher/`).

**ME4A and ME4B have no folder** (D1, phase 3b). Gragg does not converge on the
book's shock and GEMPACK stops with "Accuracy too low"; the book's Johansen
solutions in `../gempack_burfisher/` are their oracle.

Read with `scripts/gtap/compare_burfisher_gempack.py --gempack-dir gragg`, or
`reference("nus333", "gemsim", experiment=<exp>, method="gragg")`.
