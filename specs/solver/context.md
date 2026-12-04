# Solver context

Vocabulary lives in `docs/glossary.md`, not here.

## Dangerous files

- `src/equilibria/solver/path_capi.py`: the PATH C API and NLP-square solve of
  GTAP on Pyomo (3,300 lines, moved verbatim from a script); many env switches
  pick the route (PATH, IPOPT, `newton_tr`, PTC, GAMS, NEOS).
- `src/equilibria/solver/newton_tr.py`: the Newton trust-region solver shared by
  the Pyomo and the family (JAX) routes; a change moves both.
- `src/equilibria/core/time_cap.py` (blocks area, read by every solver): the
  Pyomo time cap, ADR-0014. Stdlib only; the Claude Code hook loads it by path.

## Commands

```bash
uv run pytest tests/core/test_time_cap.py tests/scripts/test_block_slow_pyomo_hook.py -q
uv run pytest tests/solver -q
```

## Risks

- A solver fallback written as `except Exception` must not swallow
  `PyomoTimeCapExceeded` (a `BaseException` for that reason).
- A Python check cannot interrupt one C call (a MUMPS factorization, a PyNumero
  build): the solvers' own time limits are what stop a long solve.
