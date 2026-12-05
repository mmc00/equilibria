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
