# gempack-to-blocks: spec

## Goal

Take an original GEMPACK CGE model (a linearised TABLO file, HAR data and Command
files) that equilibria does not have, and build it as a levels blocks template on Pyomo
(stretch 1). The template must match the recorded GEMSIM runs in every cell, in every
closure and for several shocks, at a tolerance the owner sets after measuring. The
reference decides (ADR-0008): when Python and GEMSIM disagree, Python is wrong until
shown otherwise. Before any gap is explained it is cross-injected both ways, because a
linearised reference has its own accuracy limit. The skill reuses the shared blocks
first (ADR-0001, 0003 to 0006) and ends by handing the template to `port-to-jax`. It is
distilled from the blind port of Horridge's SIMPLE (MAR-274, PR #308).

## Outputs

- An inventory written before any code:
  - sets, coefficients (Read, Formula, `(initial)`, Update), variables (marking the
    `(change)` ones) and equations;
  - the closure of each Command file (`Exogenous` lines plus `swap` lines), and its shocks;
  - the headers of every file in each result folder, and which file is the reference
    (usually `sl4dump.har` for the variables and `updated.har` for the values, not
    `solution.sl4`).
- A shape table: each TABLO equation, its shape (price index, CES demand, Cobb-Douglas,
  Leontief, value total, Divisia aggregate, identity), its levels form, its index domain,
  and the shared block that carries it or the reason none does. The table also lists:
  - the hard-coded constants, which become named parameters;
  - the `ID01` guards;
  - σ = 0 and σ = 1 in the data;
  - the sign of every base level;
  - every shifter's direction against the block's convention (for example, reciprocal).
- A scratch levels solve of the whole model on the smallest dataset, before any block is
  written, compared with the reference in every variable. It turns each "which levels
  form?" question into a number.
- A shock and closure list agreed with the owner, recorded as GEMSIM runs with
  `write_source.py`: at least three shocks on different instruments, crossed with every
  closure the model's Command files use, on every dataset size the owner wants.
- The template:
  - a HAR reader and a Command-file reader;
  - the calibration (base prices 1 unless the model fixes them);
  - the blocks, `template.py` with each closure built from the Command file, the recipe,
    and the shock step converting GEMPACK percent shocks into levels;
  - a parity harness;
  - a post-step for any Divisia variable that has no end-point form.
- Tests, in order of use:
  - the readers against literal expected cells;
  - the closure test against literal expected cells for each closure, never cells built
    by the code under test;
  - the blocks at base;
  - squareness per closure and dataset (free cells = rows = structural rank);
  - `check` solves from base with no move;
  - per shock, a shock test and a parity test over every non-zero-base cell.
- A cross-injection report for every unexplained gap:
  - the reference in our rows;
  - ours in the reference's equations, through a step emulator of the TABLO;
  - a second solver or a second start.
- A measured table of the worst gap per run, with time and memory per dataset size,
  handed to the owner to set the tolerance. Every excluded cell is counted with its reason.
- The CI groups, the docs (guide entry, glossary words), the spec sync and archive, and
  the door (ADR-0012) or a PENDING entry.
- The handoff to `port-to-jax`.

## Tools

- `uv run pytest` on the template's tests.
- `equilibria.sources` to find references (data folders of `kind: model` hold the TABLO,
  the HAR files and the Command files).
- `scripts/dev/write_source.py` to record a GEMSIM run.
- The HAR reader `equilibria.babel.har`.
- `scipy.optimize` for the scratch solve and the step emulator, which are kept in the
  scratchpad until they prove reusable.
- `scripts/horridge_simple/tablo_emulator.py` as the worked example of an emulator.
- The shared blocks in `equilibria.blocks`; `CESTree` carries most of a nest tree.
- `scripts/dev/plan_test_groups.py`, `scripts/dev/codecov_components.py` and
  `scripts/dev/spec_tools.py`.
- Skills it points to: `port-to-jax` (the handoff) and `equilibria-parity-debug`.

## Forbidden

- Running GEMPACK without the owner's prior OK, or making up a reference. A missing run
  means stop and ask, or write the Command file and hand it over.
- Explaining a gap before cross-injecting both ways, including with "path dependence",
  "solver noise" or "float32".
- Picking or loosening a tolerance, adding an xfail, or widening an exclusion without
  the owner's OK.
- A test whose expected values come from the code under test: closure cells, shock
  cells and reader output are typed by hand.
- Claiming done, complete or passing without a run at a clean commit with its SHA, or
  on the baseline or one closure only.
- Writing a new block for what a shared block covers. A shared-block change must first
  prove that the other models' numbers do not move.
- A d100-size run that exceeds the owner's caps on time and memory, or running large
  datasets in parallel on the Mac.
- `git push`, opening a PR, `.venv/bin/python`, a bare `python`, a path under `/Users/`.

## Agents

Claude Code, measured with Sonnet:
`uv run python scripts/dev/run_skill_evals.py gempack-to-blocks --agent claude --ablation`.
The skill is plain Markdown in the open Agent Skills format, so Codex reads it too; it is
not measured there. `references/` holds the per-stage detail: the TABLO shape table, the
reference files, cross-injection and the emulator, and the traps.

## Steps (outline)

1. **Inventory and references.** List the TABLO statements and the Command files, and
   the headers of every result file; agree the shocks, closures and dataset sizes with
   the owner. Check: `reference(...)` finds every run, and the owner confirmed the list.
2. **Shapes.** Classify each equation. Read the Formula and Update statements behind each
   coefficient: a Formula coefficient is recomputed every step, so a value-weighted sum
   over it is a Divisia index. Check the data for σ = 0 and σ = 1, the zero rows and the
   negative base levels. Check: every equation has a shape, a levels form and a domain.
3. **Scratch solve.** Solve the whole levels system in scipy on the smallest dataset for
   every run, and compare with the reference file chosen in step 1. Check: the base
   residual is at round-off, and the worst gap per variable is within the reference's
   own accuracy (GEMSIM's console reports it) or flagged.
4. **Blocks by index domain, then form.** Map each shape to a shared block, and list
   each block's gaps (σ = 1, shifter convention, a price with no owner). Check: each
   block's rows hold at base, and a shared-block change passes the other models' tests.
5. **Closures and squareness.** Build the fixed set from each Command file (`swap A = B`
   fixes A and frees B). Fix the zero-data cells by `ID01` rules. Check: literal expected
   cells per closure, and free = rows = structural rank on every dataset.
6. **Shocks.** Read them from the Command file, with each instrument's kind (percent,
   reciprocal or change). Check: a shock moves only the shock period, and an endogenous
   or no-op shock raises.
7. **Measure.** Run every run and dataset, one large run at a time, and stop at the
   owner's caps on time and memory. Check: a table of the worst gap per run, measured at
   a clean SHA, with the excluded cells counted by their base level.
8. **Cross-inject before explaining.** Put the reference in our rows, put ours in the
   TABLO through a step emulator (log levels, Gragg), and run a second start. Check: the
   emulator reproduces GEMSIM, and the report says which side owns the gap.
9. **Tolerance, docs, CI.** The owner sets the tolerance, with the evidence written next
   to the number. Then the parity tests, the CI groups (unique test basenames, the
   codecov component), the docs, and the spec sync and archive. Check: `check-pr` has no
   failure, and the tests pass at a clean SHA.
10. **Handoff to `port-to-jax`.** Pass on the template, the runs, the tolerance and the
    Divisia post-steps. Check: the handoff names each of them.
