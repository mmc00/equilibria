# templates/gtapcour context

Vocabulary lives in `docs/glossary.md`, not here.

## Dangerous files

- `data/gtapcour/gtapcour_shocks/` and `data/gtapcour/gtapcour_rungtap/`: the
  recorded results hash their tools folder. A file added there makes the 34
  records stale; new tools go in their own folder.
- `src/equilibria/blocks/competition/`: shared; a change must keep every user's
  rows-at-base test.

## Commands

```bash
uv run pytest tests/templates/gtapcour -q -m "not slow"
# the 17 parity runs (about 21 minutes, 2.3 GiB); they need MUMPS
PYTHONPATH=src EQUILIBRIA_REQUIRE_SOLVERS=1 /opt/homebrew/envs/eq-mumps/bin/python \
    -m pytest tests/templates/gtapcour/test_gtapcour_parity.py -q
# the family (JAX) tests with the slow runs (about 11 minutes, 1.8 GiB)
EQUILIBRIA_RUN_SLOW=1 PYTHONPATH=src:. EQUILIBRIA_REQUIRE_SOLVERS=1 \
    /opt/homebrew/envs/eq-mumps/bin/python -m pytest -o addopts= \
    tests/family/test_gtapcour_family.py tests/family/test_gtapcour_gempack_parity.py -q
```

## Risks

- Morocco's oligopolies are not at zero profits: 8 of 15 have losses
  (PROFITSHR < 0, AC_MARKUP < 1), so no profit level is bounded at 0.
- Morocco's apparent output tax in the data is the markup, not a tax: TO on
  oligopoly cells is `AC_MARKUP0 VOA/VOM`, not `VOA/VOM`.
- The O_SCALE and UPD_CVRATIO levels rows are exact only with OSCALE and
  MKUPSLACK at base and ESUBT = 0 on oligopoly sectors: shocks to them raise.
- GEMSIM and the RunGTAP executable differ by up to 3.9e-5 (qfm, DTBAL) and
  5.4e-4 (welfare decomposition): GEMSIM is the reference.
- The sl4dump header order differs from gtap6's: map by name, never by position.
- GEMPACK against itself moves big cells by up to 2.3e-4 points (GEMSIM and
  the RunGTAP executable, 20-40-60 and 40-80-120): that is why percent cells
  are judged as levels (1e-5), not by gtap6's 1e-4 points.
- Sums along the shock path (qxw, qiw, the CNT decomposition) carry our step
  error; qiw(sgp,MOR) in the FTA runs is the one Pyomo exception; on JAX the
  FTA runs walk 16/32 steps with no exception.
