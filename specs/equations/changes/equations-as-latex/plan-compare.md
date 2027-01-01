# Compare Two Models (step 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `equations.compare("gtap7:production", "manage:production")` puts the two productions side by side, equation by equation, with common symbols and what differs.

**Architecture:** MANAGE gets a model module like the one of GTAP v7: a small sample, `describe` and `check`. Roles, read from one file per model, say which equation, variable and parameter plays which part. The comparison pairs by role, writes both formulas with the role symbols, and finds the differences from the two trees and from their solution at random levels.

**Tech Stack:** Python 3.10+, numpy, pyyaml, pytest. No new dependency.

**Spec:** `specs/equations/changes/equations-as-latex/design.md`, point 7 (roles), point 8 (differences), step 2 of the order of work.

## Global Constraints

- Repo text, names, comments and commits in English; commits `type(area): ...`, ending with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.
- No file under `src/equilibria/blocks/`, `src/equilibria/templates/` or `src/equilibria/family/` changes: no number can move and the GTAP gates stay valid.
- Tolerance of the check: 1e-9 relative. Never loosen it.
- An equation that cannot be described raises `EquationError` with its name. Nothing is left out silently.
- The result of `show("gtap7:production")` does not change.
- New test files go by hand into `.github/test_files_python.txt` and `.github/test_durations.json` (Mac seconds x 1.44).

## Facts measured before this plan (at `2610cce0`)

- The step 1 describer already reads `eq_xfeq` and `eq_xaa_activity`, and the demands of `CESTree`. The price rows of `CESTree` fail: their sum covers the children of one parent, not the whole set.
- Bundled trees (`gha_gtap9`, `cri_gtap9`): 119 nodes, 19 parents, 61 activities; 3 additive parents, 1 top parent; elasticities 0 and others, no 1; a child has up to 2 parents, so one demand can add terms of two different cases.
- MANAGE's production has 10 equations: 3 of the tree and 7 of `ManageProduction`. Each activity is in one group `aagr`.

## Decisions

- **Limited sums.** `Bound` gets `where: str | None`, the name of the array whose non-zero cells the sum covers. The fold accepts a partial sum only if its labels are exactly those cells, and the note below the formula says it.
- **Conditional names.** The shifter of a parent enters only for the top nest, and each `chixFac*` only for its inputs. The formula prints them, a note gives the condition, and the check puts the neutral value (1 or 0) where the condition does not hold.
- **Cases of a tree belong to the parent.** For a demand, the check adds, over the cases, the formula of each case limited to the parents in that case.
- **The sample of a tree is synthetic:** two parents and two children, each child under both parents, every parent a top one. It needs no dataset.
- **`CESTree` objects** are described from their field names on that same sample. A tree with leaves raises `EquationError`: MANAGE's demand tree is step 4.
- **Nodes in symbols.** GTAP writes the nest in the name (`va`), MANAGE in an index. With common symbols `va[r,a]` is `Q[va,r,a]`.

## Files

| File | Holds |
|---|---|
| `src/equilibria/equations/tree.py`, `fold.py`, `latex.py` | limited sums; index letters of more than one character |
| `src/equilibria/equations/models/ces_tree.py` | sample, cases, `describe` and `check` of any `CESTree` |
| `src/equilibria/equations/models/manage.py` | MANAGE's production: the tree and its 7 other rows |
| `src/equilibria/equations/models/gtap7.py` | single equations; the case of elasticity 0 |
| `src/equilibria/equations/roles.py`, `roles/{symbols,gtap7,manage}.yaml` | roles and symbols |
| `src/equilibria/equations/side_by_side.py` | pairs and differences |
| `src/equilibria/equations/view.py` | `ComparisonView`: notebook, HTML, `.tex`, PDF |
| `tests/equations/test_{ces_tree,manage_production,roles,compare}.py` | tests |

## Review Focus

1. **A demand whose two parents are in different cases** (`ener` and `nd` in Ghana): the check covers it. Task 2.
2. **`compare` with the sides swapped**: the same pairs and the differences with the models swapped. Task 5.
3. **A list that names an equation twice** (`["gtap7:production", "gtap7:eq_va"]`): one row, not two. Task 5.
4. **A side with a typo, or two blocks with nothing in common**: an error that lists the valid names; a result with only the "only in" part. Task 5.
5. **"Same equation" said of two equations that are not**: a changed formula never gets that line. Task 5.

---

### Task 1: Single equations of GTAP v7

**Files:** Modify `models/gtap7.py`, `__init__.py`; Test `tests/equations/test_gtap7_production.py`, `test_check_catches.py`

**Interfaces — Produces:** `gtap7.EQUATIONS: dict[str, type]` with `eq_xfeq` (`FactorBlock`) and `eq_xaa_activity` (`ArmingtonBilateralBlock`) and the 10 of production; `describe(what, case, closure)` and `check(what, params, closure)` take a block or an equation; case `"zero"`: `"elasticity equal to 0"`.

- [ ] Tests, failing first: `show("gtap7:eq_va").equations` has one item equal to the one in `show("gtap7:production")`; `check("eq_xfeq", ...)` and `check("eq_xaa_activity", ...)` are below 1e-9 on `sample(case)` for every case, on `nus333` and on `9x10`; `show("gtap7:eq_xaa_activity").equations[0].cases` has `"elasticity equal to 0"`; `show("gtap7:eq_nope")` raises an error with `gtap7:eq_xfeq` in the text; the text of `show("gtap7:production")` is the one of before (kept in the test as a hash of the ten LaTeX strings).
- [ ] Implement; run `tests/equations`; commit `feat(equations): show one equation of a block`.

### Task 2: Any CES tree

**Files:** Modify `tree.py`, `fold.py`, `latex.py`; Create `models/ces_tree.py`; Test `test_ces_tree.py`, `test_fold.py`, `test_latex.py`

**Interfaces — Produces:** `Bound(letter, set, where=None)`; `generalize(formula, cell, sets, limits=None, members=None)` with `limits: Mapping[str, str]` (set to array) and `members(where, set, cell) -> Sequence[str]`; `evaluate(tree, cell, look, sets, members=None)`; `ces_tree.CASES` (`ordinary`, `zero`, `unit`, `additive`, `additive_zero`); `ces_tree.describe(tree: CESTree, case) -> dict[str, Formula]`; `ces_tree.check(tree: CESTree, model, levels) -> dict[str, float]`.

- [ ] Tests, failing first: a partial sum with the wrong cells raises `EquationError`; the ordinary formula of `e_xfac` is `xfac[c,a] = Σ_p α[c,p,a]·xfac[p,a]·(λ[c,a]·λ[p,a])^(σ[p,a]-1)·(P[p,a]/P[c,a])^σ[p,a]`; the check is below 1e-9 on each case and on a tree with one child under an additive parent and a Leontief one; every one-place change of each formula makes the check fail (reuse `changed` of `test_check_catches.py`); a tree with leaves raises `EquationError`.
- [ ] Implement; run `tests/equations`; commit `feat(equations): the formulas of a CES tree`.

### Task 3: The production of MANAGE

**Files:** Create `models/manage.py`; Modify `__init__.py`; Test `test_manage_production.py`

**Interfaces — Consumes:** Task 2. **Produces:** `manage.TITLE = "MANAGE"`, `BLOCKS`, `EQUATIONS`, `CASES`, `cases`, `notes`, `describe`, `check` with the signatures of `gtap7`.

- [ ] Tests, failing first: `show("manage:production")` has the 10 names of `PRODUCTION_FAMILIES` in order; the check is below 1e-9 in every cell of `gha_gtap9` and `cri_gtap9`; every one-place change fails it; the notes of `e_lambdaxfac` say when each factor enters; `names="gams"` gives the code's names, since they are GAMS's; `names="gempack"` raises an error that says MANAGE has no GEMPACK original.
- [ ] Implement; run `tests/equations`; commit `feat(equations): the production of MANAGE`.

### Task 4: Roles

**Files:** Create `roles.py`, `roles/*.yaml`; Modify `pyproject.toml` if the packaged test asks for it; Test `test_roles.py`, `test_packaged.py`

**Interfaces — Produces:** `Roles.load(model)`, `Roles.of_tree(tree: CESTree)`; `roles.equation(name) -> EquationRole(role, solves)`; `roles.symbolize(formula) -> Formula`; `roles.elsewhere: dict[str, str]` (role to `"manage:make"`).

- [ ] Tests, failing first: every variable, parameter and equation of the covered blocks, in every case, has a role; every name in a role file is in the model; the symbol of `va` is `Q` with node `va`, of `xfac` is `Q`; two roles never share a symbol; the wheel holds the files.
- [ ] Implement; run `tests/equations`; commit `feat(equations): the role of each name`.

### Task 5: `compare`

**Files:** Create `side_by_side.py`; Modify `view.py`, `__init__.py`; Test `test_compare.py`

**Interfaces — Consumes:** Tasks 1 to 4. **Produces:** `compare(left, right, *, names="symbols") -> ComparisonView`; `ComparisonView(title, left, right, pairs, only_left, only_right)`; `Pair(role, left: ShownEquation, right: ShownEquation, differences: list[str])`; `Alone(equation: ShownEquation, partner: str | None)`.

Phrases, all of them: `index r only in GTAP v7`; `sum over fpPar only in MANAGE`; `λ is a parameter in GTAP v7 and a variable in MANAGE`; `term ... only in ...`; `another functional form`; `same equation, solved for another term`; `no difference`.

- [ ] Tests, failing first: the pairs of the design's list call are `eq_nd`, `eq_va`, `eq_xfeq`, `eq_xaa_activity` with `e_xfac`; `eq_pxeq`, `eq_pndeq`, `eq_pvaeq` with `e_pxfac`; `eq_pp_rai` with `e_pp`; the three price pairs say "same equation, solved for another term", and a copy with one operation changed does not; `eq_x`, `eq_po`, `eq_peq` and `eq_xs` are only in GTAP v7 and name `manage:make`; the five points of Review Focus.
- [ ] Implement; run `tests/equations`; commit `feat(equations): two models side by side`.

### Task 6: Documentation

**Files:** Modify `docs/site/guide/equations.md`, `docs/site/api/equations.md`, `CHANGELOG.md`, `specs/equations/changes/equations-as-latex/specs/specs.md`, the CI lists.

- [ ] A section "Two models side by side" with one real pair; the CI lists; build the docs with `-W`; run `tests/docs` and `tests/equations`; commit `docs(equations): how to compare two models`.
