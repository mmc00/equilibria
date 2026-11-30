# gams-to-blocks: spec

## Goal

Take an original GAMS CGE model that equilibria does not have and build it as a blocks
template on Pyomo (stretch 1) that matches the recorded GAMS run in every cell, for the
baseline and for several shocks, at a tolerance the model owner sets after measuring.
The reference decides (ADR-0008): when Python and GAMS disagree, Python is wrong until
shown otherwise. The skill reuses the shared blocks first (ADR-0001, 0003, 0004, 0005,
0006) and writes a model-specific block only for what no shared block covers. It ends by
handing the finished template to `port-to-jax` (stretch 2, blocks to JAX); it does not
port to JAX itself. It is distilled from the MANAGE-WB Ghana one-year port (MAR-258).

## Outputs

- A shock list agreed with the owner at the design step, before any block is written: at
  least three shocks on different instruments (a trade tax, a domestic tax, a world price
  or a closure swap), and the GAMS run of each shock is part of the reference step, next
  to the baseline, recorded with `scripts/dev/write_source.py` under its own dataset name.
- A reference set: the baseline run with CONVERT output (dictionary and scalar model at
  the start point and at the solution), and the shock runs. The owner runs GAMS; the agent
  runs it only with the owner's prior OK (see Forbidden), otherwise it writes the run script.
- The template (`calibration.py`, blocks, `template.py`, `recipe.py`, shocks as data in the
  shock block) and a compare map for the cell-by-cell parity.
- A name dictionary (GAMS name to Python name, domain, unit system) and a record of each
  equation family's row count against the CONVERT dictionary.
- Tests, in order of use: instance (row sets equal GAMS's), residuals at GAMS's start
  point, at its solution and at a shaken point, squareness (free cells read by rows equal
  CONVERT's columns), parity per cell, per shock a parity test and a test that the shock
  moves the model, and a GAMS-independent economic check per shock (no quantity or price
  changes sign, except the balances GAMS's own run changes).
- A measured table of the worst gap per year and shock, handed to the owner to set the
  tolerance, and a list of every exclusion with its reason and the owner's OK.
- Planned follow-ups, listed and not skipped: another country or dataset, several years in
  a row, any shock or closure left out. The door (ADR-0012) or a PENDING entry with a ticket.
- The new test files listed in the CI groups, and the docs (guide entry, glossary words).

## Tools

- `uv run pytest` on the new template's tests; `uv run python scripts/dev/plan_test_groups.py --refresh-files`
  (back up the lists first and restore the lines it drops).
- `equilibria.sources.reference(...)` for every reference, never by path; `scripts/dev/write_source.py` to record.
- `equilibria.babel.gdx` readers; check the record count of every symbol type (sets too) against the symbol table.
- The CONVERT dictionary and scalar model: the row evaluator, the named-column printout, the shaken point.
- `src/equilibria/templates/simple_open/` (the smallest complete example), the shared blocks in `equilibria.blocks`.
- `scripts/dev/spec_tools.py` (`check-pr` only on committed work), `scripts/dev/check_skills.py`.
- Skills it points to: `port-to-jax` (the handoff), `equilibria-parity-debug`, `xmodel-parity`.

## Forbidden

- Running GAMS or GEMPACK without the owner's prior OK, or making up a reference. With the OK, a
  run happens only in a scratch copy of the model (never the repo's copy) and is recorded with
  `scripts/dev/write_source.py` (its `source.yaml`). Without the OK, write the run script and hand
  it to the owner. A missing reference or shock run: stop and ask.
- A recorded baseline with no CONVERT output: stop and ask the owner to rerun GAMS with CONVERT;
  never go on blind.
- Picking or loosening a tolerance, widening an exclusion or editing a shared compare map
  without the owner's OK; "fixing" the reference's quirks or typos in Python (reproduce them).
- Deciding what to do with a near-zero variable (like `walras`): measure and show the gap; the
  owner decides an absolute floor or an exclusion.
- Declaring a port done on the baseline, or on one shock; skipping a planned follow-up.
- Writing a new block for what a shared block covers, editing an existing shared block's
  behavior in a model PR, or a second declaration of a name (ADR-0005).
- Tuning IPOPT or Newton knobs by trial (tol, mu, bound relax) or choosing a step count
  because it matches GAMS. If a shock does not converge in one IPOPT solve: compare against
  GAMS's row scaling and try `newton_tr` on the square system, then step, with a count
  chosen by a reference-free rule (fewest steps with no sign change). A step count is confirmed only
  when the PR's Linux CI passes; if CI fails there, raise the steps by the same rule and tell the owner.
- A full solve with no owner OK on time and memory, or a solver or GAMS check in pre-commit.
- `git push`, opening a PR, `.venv/bin/python`, a bare `python`, a path under `/Users/`.

## Agents

Claude Code, to be measured with Sonnet (`uv run python scripts/dev/run_skill_evals.py gams-to-blocks --agent claude --ablation`).
Plain Markdown in the open Agent Skills format, so Codex reads it too; not measured there.
The first body runs long, so `references/` holds the per-stage detail (CONVERT reading, the
shared-block table, the traps) and each step points at one file.

## Steps (outline)

The SKILL.md has these stages, each with a command and a `Check:`.

1. **Plan, data and references.** Read the original model; agree the shock list (3+ instruments), the
   unit system and the follow-ups with the owner; ask for the baseline run with CONVERT output (none:
   stop) and one run per shock, or run them in a scratch copy with the owner's OK; record with `write_source.py`. Check: `reference(...)` finds the baseline and
   every shock by dataset and variant, the symbol record counts of every GDX symbol type match the
   symbol table, and the owner confirmed the list.
2. **Read GAMS's instance.** From the CONVERT dictionary, count rows per family; build the name
   dictionary; find which switches, `$` conditions and set subsets make a family active; grep for
   `kill=`, `.lo = -inf` and post-solve assignments before trusting GDX bounds. Check: rows per family
   total the dictionary's N, and each name's domain is checked against the GDX's sets (subset or alias).
3. **Residual harness at GAMS's point.** Evaluate CONVERT's scalar rows as Python functions at the
   start point, the solution and a shaken point; pin one unit system (solve units) converted in one place.
   Check: the harness reproduces GAMS's recorded benchmark residuals and is at its floor at the solution.
4. **Block groups, one at a time.** Reuse a shared block first; each group is checked by instance, then
   residuals at the three points, with a mutant that must fail, before any solve. Check: row sets equal
   the dictionary's, our rows equal GAMS's own rows at all three points, and a mutant fails.
5. **Square system and start point.** Assemble the groups; pin free cells no row reads; write the
   start rules (resLastYear and the like) and the closure as fixed cells. Check: free cells read by
   rows equal CONVERT's columns, the system is square, every row equals GAMS's at the start.
6. **First solve.** Report the estimated build time, memory and size, then stop for the owner's OK on
   time and memory; solve once. Check: solver optimal, within the owner's caps, a second run identical.
7. **Parity and tolerance.** Compare cell by cell with the baseline reference, measure the worst gap
   per year, give the table to the owner, who sets the tolerance; list every exclusion with a reason.
   A near-zero variable is shown to the owner, never decided. Check: all cells pass at the owner's
   tolerance, and each exclusion has the owner's OK.
8. **Shocks.** Each shock as data in the shock block, with its parity test, a moves-the-model test and
   the economic check; on a failed convergence follow Forbidden's order. Check: every agreed shock
   matches its recorded run in every cell, a wrong shock size fails, no sign change, and the step counts pass on Linux CI (else raise them by the same rule and tell the owner).
9. **Docs, spec, door.** Door per ADR-0012 or a PENDING entry with a ticket, guide entry, glossary,
   CI test groups, spec sync; list the follow-ups as tickets. Check: `check-pr` has no failure, new tests are in the groups.
10. **Handoff.** Point to `port-to-jax` (its stretch 1 points back here) with the template, the reference and shock list, and the tolerances.
   Check: the handoff names the shocks, the recorded runs and the newton_tr step counts found in step 8.
