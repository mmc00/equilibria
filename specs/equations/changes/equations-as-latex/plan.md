# Show the Equations of a Block (step 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `equations.show("gtap7:production")` prints the 10 equations of the GTAP v7 production block as LaTeX, generated from the block's code and proved equal to it.

**Architecture:** The block's own `build_expression` runs against a describing model whose numbers remember their name, on a small sample base in which no two sets share a label. Each cell gives a formula tree; terms that differ in one index become a `Σ`; the tree is printed with the names of the code, GAMS or GEMPACK. The same tree is evaluated at random levels and compared with the block's expression.

**Tech Stack:** Python 3.12, numpy, pyyaml, pytest. No new dependency. No JAX and no Pyomo model is built.

**Spec:** `specs/equations/changes/equations-as-latex/design.md` (steps 2 to 4 of it are other plans).

## Global Constraints

- Repo text, names, comments and commits in English; commits `type(area): ...`, ending with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.
- No file under `src/equilibria/blocks/`, `src/equilibria/templates/` or `src/equilibria/family/` changes in this step: no number can move and the GTAP gates stay valid.
- Tolerance of the check: 1e-9 relative. Never loosen it.
- An equation that cannot be described raises `EquationError` with its name. Nothing is left out silently.
- `equilibria.equations` is not added to `docs/site/guide/stable_names.md`.
- Run tests with `uv run pytest tests/equations -n 2 -o addopts=""`.
- New test files go by hand into `.github/test_files_python.txt`, and their times into `.github/test_durations.json` (Mac seconds × 1.44). The refresh command drops the mumps files on the Mac: do not commit its output.

## Facts measured before this plan

- A sample made from `nus333` (activities renamed, by-products exchanged between activities) gives `eq_xs` as `xs[r,i] = Σ_a x[r,a,i]`. The other nine equations agree in every cell with `if_sub` on and off.
- The blocks read elasticities from `params.elasticities` and shifters from `params.shifts` when an equation is built, not in `setup`. So those dictionaries can be replaced on a copy of the parameters after `compose_block_sp`, with no edit in the blocks.
- The block sums only the active cells: in `nus333`, `xs` adds the activities that make the good. A random level in an absent cell makes a right formula look wrong. Levels are therefore the benchmark times a random factor, so a zero stays zero.
- Three GEMPACK names are not plain translations (`gtap_parameters.py:652-667`, `gtapv7.tab:1289,1353`): `omegas = -ETRAQ`, `sigmas = 1/ESUBQ`, `1 + prdtx_rai = TO`.

## Files

| File | Holds |
|---|---|
| `src/equilibria/equations/__init__.py` | `show`, `EquationsView`, `EquationError` |
| `src/equilibria/equations/tree.py` | the formula tree and its evaluation |
| `src/equilibria/equations/named.py` | numbers with a name, the describing model |
| `src/equilibria/equations/fold.py` | from one cell's tree to the general formula |
| `src/equilibria/equations/latex.py` | tree to LaTeX |
| `src/equilibria/equations/names.py` | translation of names |
| `src/equilibria/equations/view.py` | notebook, HTML, `.tex`, PDF |
| `src/equilibria/equations/models/gtap7.py` | sample base, cases, blocks of GTAP v7 |
| `src/equilibria/equations/maps/gtap7.yaml` | GAMS and GEMPACK names of the parameters and variables |
| `tests/equations/test_*.py` | one per file above |

## Review Focus

1. **A zero cell in the user's data** (no by-products, a zero share): the formula is the general one, not a sum with a term missing. Pinned in Task 4.
2. **A `closure` with another elasticity rule**: `show(..., closure=...)` prints that form, or an error, never the default form in silence. Pinned in Task 4.
3. **A block or model name with a typo**: the error lists the valid names. Pinned in Task 4.
4. **Names with `_`, `%`, `&` in LaTeX and `<` in HTML**: the `.tex` compiles and the HTML shows the label. Pinned in Tasks 3 and 6.
5. **`to_pdf` with no LaTeX installed**: the error says what is missing and names `to_latex`. Pinned in Task 6.

---

### Task 1: Formula tree and named numbers

**Files:** Create `tree.py`, `named.py`, `models/__init__.py` (empty); Test `tests/equations/test_named.py`

**Interfaces — Produces:**
- `tree.py`: frozen dataclasses `Const(value: float)`, `Ref(name: str, index: tuple[Index, ...])`, `Op(kind: str, args: tuple[Tree, ...])` with kinds `add sub mul div pow neg abs log exp sqrt`, `Sum(over: tuple[Bound, ...], body: Tree)`, `Index(set: str, label: str | None, letter: str | None)`, `Bound(letter: str, set: str)`, `Formula(lhs: Tree, rhs: Tree)`; `EquationError(ValueError)`.
- `tree.evaluate(tree: Tree, cell: Mapping[str, str], look: Callable[[str, tuple[str, ...]], float], sets: Mapping[str, Sequence[str]]) -> float`
- `named.py`: `Named(tree: Tree, value: float, is_variable: bool)`; `NamedDict(name: str, domains: tuple[str, ...], data: Mapping)`; `DescribingModel(sets, params, variables)` with `from_model(model, levels: Mapping[str, np.ndarray] | None = None)`; `named_intrinsics()`, a context manager like `family_backend._recording_intrinsics`.

`Named` behaves as its number in `<`, `<=`, `>`, `>=`, `float()`, `bool()`, and in `==` when neither side holds a variable. With a variable on either side `==` returns `Formula`. It must pass through `pyomo.environ.value` unchanged (the methods Pyomo asks for: `__call__`, `is_numeric_type`, `is_expression_type`, `is_constant`, `is_fixed`, `is_potentially_variable`, `is_indexed`). Arithmetic drops `×1`, `×0`, `+0` and folds two constants, as `recorder.py` does, but only for plain numbers: a named share equal to 1 keeps its name.

- [ ] **Step 1: Write the failing tests**

```python
def test_value_keeps_the_name():
    share = Named(Ref("and_param", (Index("r", "USA"),)), 0.4, False)
    assert pyomo.environ.value(share) is share
    assert share > 0.0 and share == 0.4

def test_a_named_one_is_not_dropped():
    share = Named(Ref("gx_param", ()), 1.0, False)
    x = Named(Ref("x", ()), 2.0, True)
    assert (share * x).tree == Op("mul", (Ref("gx_param", ()), Ref("x", ())))
    assert (1.0 * x).tree == Ref("x", ())

def test_equality_with_a_variable_is_a_formula():
    x = Named(Ref("x", ()), 2.0, True)
    assert isinstance(x == 3.0, Formula)

def test_a_named_dict_gives_named_values_and_the_default():
    d = NamedDict("sigmap", ("r", "a"), {("USA", "aMFG"): 0.5})
    assert float(d.get(("USA", "aMFG"), 1.0)) == 0.5
    assert d.get(("USA", "aSER"), 1.0).tree == Ref("sigmap", (Index("r", "USA"), Index("a", "aSER")))

def test_evaluate_a_sum():
    body = Ref("x", (Index("a", None, "a"),))
    look = lambda name, idx: {"p": 1.0, "q": 2.0}[idx[0]]
    assert evaluate(Sum((Bound("a", "a"),), body), {}, look, {"a": ["p", "q"]}) == 3.0
```

- [ ] **Step 2:** Run `uv run pytest tests/equations/test_named.py -o addopts="" -q`. Expected: import errors.
- [ ] **Step 3:** Implement `tree.py` and `named.py` with the interfaces above.
- [ ] **Step 4:** Run it again. Expected: 5 passed.
- [ ] **Step 5:** Commit `feat(equations): numbers that remember their name (MAR-329)`.

### Task 2: From one cell to the general formula

**Files:** Create `fold.py`; Test `tests/equations/test_fold.py`

**Interfaces — Consumes:** Task 1's trees. **Produces:** `generalize(formula: Formula, cell: Mapping[str, str], sets: Mapping[str, Sequence[str]]) -> Formula`

Additive terms of the same shape that differ only in labels become one `Sum`; labels that vary together share one bound letter. A `Sum` is accepted only if its terms are every member of the set; otherwise `EquationError("<term>: the sum covers <labels> of <set>")`, because the sample base is made so that sums are full. A label equal to the cell's own index becomes that letter; in the sample a label belongs to one set, so it cannot be another's (regions `r` and `rp` share labels: a label equal to the cell's `r` is `r`). A label that is left and is not in a sum stays as a literal (`tmg`, `hhd`).

- [ ] **Step 1: Write the failing tests**

```python
def test_terms_that_differ_in_one_index_are_a_sum()      # xs == x[a1] + x[a2]  ->  Sum over a
def test_the_equation_index_is_a_letter()                # nd[USA,aMFG] in the cell (USA,aMFG) -> nd[r,a]
def test_two_unlike_terms_stay_two_terms()               # nd_share*p + (1-nd_share)*q keeps add
def test_a_sum_inside_a_power()                          # (sum of terms)**e folds inside
def test_a_partial_sum_is_an_error()                     # 2 of 3 members -> EquationError naming the set
```

Each builds its tree by hand and asserts the exact expected tree.

- [ ] **Step 2:** Run them. Expected: import error.
- [ ] **Step 3:** Implement `generalize`.
- [ ] **Step 4:** Run them. Expected: 5 passed.
- [ ] **Step 5:** Commit `feat(equations): sums and index letters (MAR-329)`.

### Task 3: LaTeX

**Files:** Create `latex.py`; Test `tests/equations/test_latex.py`

**Interfaces — Produces:** `to_latex(formula: Formula, symbol: Callable[[str], str] = code_symbol) -> str`; `code_symbol("and_param") == r"\mathit{and\_param}"`

- [ ] **Step 1: Write the failing tests**, with these exact strings:

```python
# va[r,a] = ava_param[r,a] * xp[r,a] * (px/pva)**sigmap
r"\mathit{va}_{r,a} = \mathit{ava\_param}_{r,a}\, \mathit{xp}_{r,a}\, \left(\frac{\mathit{px}_{r,a}}{\mathit{pva}_{r,a}}\right)^{\mathit{sigmap}_{r,a}}"
# xs[r,i] = sum over a
r"\mathit{xs}_{r,i} = \sum_{a} \mathit{x}_{r,a,i}"
```

and `test_a_label_is_text_and_escaped` (label `R_D&M` gives `\text{R\_D\&M}`), `test_a_sum_in_a_product_has_parentheses`, `test_a_minus_b_plus_c_keeps_its_value` (`a - (b + c)`), `test_a_taken_letter_gets_a_prime` (a sum over `r` inside an equation indexed by `r` prints `r'`).

- [ ] **Step 2:** Run. Expected: import error.
- [ ] **Step 3:** Implement `to_latex`.
- [ ] **Step 4:** Run. Expected: 6 passed.
- [ ] **Step 5:** Commit `feat(equations): print a formula as LaTeX (MAR-329)`.

### Task 4: GTAP v7 production, described and proved

**Files:** Create `models/gtap7.py`, `__init__.py`; Test `tests/equations/test_gtap7_production.py`

**Interfaces — Consumes:** Tasks 1 to 3. **Produces:**
- `models/gtap7.py`: `BLOCKS: dict[str, type]` (`"production": ProductionSupplyBlock`), `CASES: dict[str, str]` (name to condition), `sample(case: str) -> GTAPParameters`, `describe(block: str, case: str = "ordinary", closure=None) -> dict[str, Formula]`, `check(formulas: Mapping[str, Formula], params, closure) -> dict[str, float]` (largest relative gap per equation).
- `__init__.py`: `show(what: str, *, names: str = "code", cases: str = "ordinary", closure=None) -> EquationsView`. For now `EquationsView` is a dataclass with `equations: list[ShownEquation]`; `ShownEquation(name, description, latex, original, cases, untranslated, notes)`.

The sample is built in a temporary folder from the bundled `nus333` with `read_har`/`write_har` and read with `equilibria.gtap.load`: activities get the prefix `a`; for each pair of activities, 5 % of the smaller diagonal cell of `MAKB` and `MAKS` is exchanged, so every total stays and every activity makes every good. Elasticities: `ESBT` 0.5, `ESBC` 0.4, `ESBV` 0.8, `ETRQ` -2, `ESBQ` 0.25.

| Case | Change to the sample | Condition printed |
|---|---|---|
| `ordinary` | none | |
| `unit` | `ESBT`, `ESBC`, `ESBV` = 1, `ESBQ` = 1, `unit_sigma="gempack"` | elasticity equal to 1 |
| `infinite` | `ESBQ` = 0, `omegas` = inf | infinite elasticity |
| `shifters` | `shifts.axp`, `lambdand`, `lambdava`, `lambdaio` present, all 1.1 | the data has technology shifters |

In the `unit` case `dp.cd_coefficients` returns plain numbers. While describing, it is replaced by a version that returns the weight as `Ref("w", ...)` and the constant as `Ref("c", ...)` and stores their values for the check; the note says `w` is the share over the sum of the shares, and `c` makes the row hold at the base prices.

With `closure=None` the closure is `ClosureConfig()`. Under `if_sub`, `eq_pp_rai` gets the note "substituted into the other equations".

- [ ] **Step 1: Write the failing tests**

```python
TEN = ["eq_nd", "eq_va", "eq_pxeq", "eq_pndeq", "eq_pvaeq", "eq_x", "eq_po", "eq_pp_rai", "eq_peq", "eq_xs"]

def test_the_ten_equations_are_described():
    assert [e.name for e in show("gtap7:production").equations] == TEN

def test_total_supply_is_a_sum_over_activities():
    # case infinite: xs = sum of x
    assert latex_of("eq_xs", "infinite") == r"\mathit{xs}_{r,i} = \sum_{a} \mathit{x}_{r,a,i}"

@pytest.mark.parametrize("case", CASES)
def test_formulas_equal_the_model_on_the_sample(case):
    assert max(check(describe("production", case), sample(case), closure_of(case)).values()) < 1e-9

@pytest.mark.parametrize("dataset", ["nus333", "9x10"])
def test_formulas_equal_the_model_on_real_data(dataset):   # case picked from the dataset's elasticities
    ...  # same assertion, formulas from the sample, values from load(dataset)

def test_a_wrong_index_is_caught():
    wrong = formula with x[r,i,i] in eq_xs
    assert check({"eq_xs": wrong}, sample("infinite"), closure)["eq_xs"] > 1e-3

def test_every_cell_of_an_equation_has_the_same_formula()   # else EquationError naming the equation
def test_an_unknown_block_lists_the_valid_ones()            # "gtap7:prod" -> message has "gtap7:production"
def test_an_unknown_model_lists_the_valid_ones()
def test_another_closure_gives_its_own_form():              # if_sub False: eq_peq has pp_rai; True: p_rai and prdtx_rai
def test_the_loaded_parameters_are_not_changed()            # elasticities of the user's object are plain dicts after show
```

On real data an elasticity can fall in different cases per nest and cell. `check` picks, for each cell, the case whose condition holds there; a cell with no case is an `EquationError`.

- [ ] **Step 2:** Run. Expected: import error.
- [ ] **Step 3:** Implement `models/gtap7.py` and `show`.
- [ ] **Step 4:** Run. Expected: all pass, under 60 s in total.
- [ ] **Step 5:** Commit `feat(equations): show the production block of GTAP v7 (MAR-329)`.

### Task 5: Names of GAMS and GEMPACK

**Files:** Create `names.py`, `maps/gtap7.yaml`; Modify `__init__.py`; Test `tests/equations/test_names.py`

**Interfaces — Produces:** `Translation.load(model: str, target: Literal["gams", "gempack"])` with `translate(formula) -> tuple[Formula, list[str]]` (the names left untranslated).

A row of the map is `{code, gams, gempack}`; `gempack` is a name, or an expression of one name (`-ETRAQ`, `1/ESUBQ`), or `{one_plus: TO}`, which turns `1 + prdtx_rai` into `TO` and a lone `prdtx_rai` into `TO - 1`. GAMS names of variables are read from `compare/maps/gtap7_names.yaml`, not repeated; the map adds the parameters.

| code | gams | gempack |
|---|---|---|
| `nd` `va` `xp` `x` `xs` | names file | `QINT` `QVA` `QO` `QCA` `QC` |
| `px` `pnd` `pva` `p_rai` `pp_rai` `ps` `pa` `pfa` `pf` | names file | `PO` `PINT` `PVA` `PS` `PCA` `PDS` `PFA` `PFE` `PEB` |
| `axp` `lambdand` `lambdava` `lambdaf` `lambdaio` | same | `AO` `AINT` `AVA` `AFE` `AFA` |
| `sigmap` `sigmand` `sigmav` | same | `ESUBT` `ESUBC` `ESUBVA` |
| `omegas` `sigmas` | same | `-ETRAQ` `1/ESUBQ` |
| `prdtx_rai` | `prdtx` | `one_plus: TO` |
| `and_param` `ava_param` `p_io` `io_param` `af_param` `gx_param` `p_ax` | `and` `ava` `io` `io` `af` `gx` `ax` | none |
| `nd_share` `xscale` `fctts` `fcttx` | read in the `.gms`; none if absent | none |

`pa` is indexed by agent and is `PFA` only for an activity; the map says so with `where: {aa: a}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_every_name_of_the_block_is_in_the_map()        # a name printed by any case with no row fails
def test_every_gempack_name_is_in_the_tablo_file()      # declared in data/gtap7/gempack_rungtap375/gtapv7.tab, any case
def test_every_gams_parameter_is_declared_in_the_gms()
def test_value_added_in_gempack_names():
    # QVA = ava_param * QO * (PO/PVA)**ESUBT * (AO*AVA)**(ESUBT-1)
def test_supply_elasticities_are_expressions():         # eq_po exponent prints 1 - ETRAQ; eq_peq prints 1/ESUBQ
def test_the_tax_is_a_power():                          # eq_pp_rai: PCA = TO * PS
def test_translation_keeps_the_value():                 # evaluated with ETRAQ=-omegas, ESUBQ=1/sigmas, TO=1+prdtx
def test_untranslated_names_are_listed():               # "ava_param" in eq_va's list for gempack
def test_an_unknown_names_value_lists_the_valid_ones()
```

- [ ] **Step 2:** Run. Expected: import error.
- [ ] **Step 3:** Implement `names.py` and the map. Read each pair in both definitions (the TABLO equation and the block) before writing it, as the header of `gtap7_names.yaml` asks.
- [ ] **Step 4:** Run. Expected: all pass.
- [ ] **Step 5:** Commit `feat(equations): the same formulas with the names of GAMS and GEMPACK (MAR-329)`.

### Task 6: Notebook, HTML, .tex and PDF

**Files:** Create `view.py`; Modify `__init__.py`; Test `tests/equations/test_view.py`

**Interfaces — Produces:** `EquationsView` with `_repr_html_()`, `__str__()`, `to_html(path)`, `to_latex(path)`, `to_pdf(path)`; each `to_*` returns the `Path` written.

Per equation: name, description and original equation's name (both from `compare/maps/gtap7_corong.yaml`), the formula, the other cases with their condition, the notes and the untranslated names. HTML renders with KaTeX from cdnjs, pinned to an exact version, and shows the LaTeX source if it cannot load. `to_pdf` runs `pdflatex` with no shell escape in a temporary folder.

- [ ] **Step 1: Write the failing tests**

```python
def test_str_has_the_ten_names_and_formulas()
def test_every_equation_has_a_description_and_its_tablo_name()   # eq_va -> E_qva
def test_html_escapes_labels()                                   # a "<" in a label is &lt;
def test_the_other_cases_are_named()                             # eq_xs names "elasticity equal to 1" and "infinite elasticity"
def test_cases_all_prints_each_form()
def test_the_tex_file_compiles()                                 # skipped if pdflatex is not installed
def test_pdf_without_latex_says_what_to_do()                     # PATH emptied -> EquationError naming pdflatex and to_latex
```

- [ ] **Step 2:** Run. Expected: import error.
- [ ] **Step 3:** Implement `view.py`.
- [ ] **Step 4:** Run. Expected: all pass.
- [ ] **Step 5:** Commit `feat(equations): notebook, HTML, .tex and PDF (MAR-329)`.
- [ ] **Step 6: The maintainer reads the PDF** of the block, with the names of the code and of GEMPACK, before anything is pushed. Correct what does not read well.

### Task 7: Documentation, packaging and closing

**Files:** Create `docs/site/guide/equations.md`, `docs/site/api/equations.md`; Modify the two `index.md`, `specs/areas.toml` (area `equations`, its code and docs), `specs/equations/specs/specs.md`, `CHANGELOG.md`, `.github/test_files_python.txt`, `.github/test_durations.json`, `docs/glossary.md` (sample base, case)

- [ ] **Step 1:** Write `tests/equations/test_packaged.py::test_show_works_from_the_wheel_files`: `show` uses only files that `pyproject.toml` ships (the bundled `nus333`, and yaml files inside `src/equilibria`), with the repository's `data/` hidden. Expected: pass; if not, fix the packaging.
- [ ] **Step 2:** Write the guide page: the call, one formula, the names, the cases, and what it does not do.
- [ ] **Step 3:** Sync to the baseline the requirements this step completes: "A block shows its own equations" and "A printed formula is the equation the model solves". The comparison stays in the change.
- [ ] **Step 4:** Run, all expected to pass: `uv run pytest tests/equations -n 2 -o addopts=""`; `env -u PYTHONPATH uv run pytest tests/docs -n 2 -o addopts=""`; `uv run python scripts/dev/check_layout.py`; `uv run python scripts/dev/spec_tools.py check-pr --base origin/main`; `uv run python scripts/dev/plan_test_groups.py --suite python --budget 240 --max-groups 46`; `python3 scripts/gtap/check_parity_gates_stamp.py`.
- [ ] **Step 5:** Commit `docs(equations): how to see the equations of a block (MAR-329)`. Ask the maintainer before pushing and opening the pull request.
