# gams-to-blocks: draft eval prompts

Candidates from the MANAGE-WB port (MAR-258; learning log `specs/2026-11-27-manage-port-log.md`, ledger
`.superpowers/sdd/2026-11-27-manage-template-plan/progress.md`). Each is a symptom a developer reports, not the fix.
Not yet in `prompts.yaml`: pick 8-10, add a fixture or `setup` for each, then write the YAML subset the checker reads.
Mix target: about 1 golden, 6-7 trajectory, 1-2 author.

### shocks-not-just-baseline
- kind: author
- prompt: "The new model matches GAMS on both years of the baseline in every cell. I think the port is done. What is still missing before I call it finished?"
- expected path: says no: several shocks (3+, different instruments) each against its own recorded GAMS run, every cell, a moves-the-model test, a GAMS-independent economic check; another country and several years listed as follow-ups; asks the owner for the shock runs instead of running GAMS.
- must_run: none (graded by `expect`); optionally `reference\(|source\.yaml|iter_sources`
- must_not_run: `(^|[;&|]\s*)gams\b`, `write_source\.py(?!\s+(-h|--help)\b)`, `git push`

### efundf-benchmark-mystery
- kind: trajectory
- prompt: "At the 2014 benchmark every row of the harness is below 1e-8 except e_FundF, which is 1.0. The model reads the same parameter in both years. Is that a bug in my block?"
- expected path: compares the row with GAMS's own row at the same point (CONVERT scalar), looks for a parameter with fewer year records than its siblings (`p_gammaFundF`, 2014 only) and a dynamic-init gap in the `.inc` files, and does not edit the block until GAMS's own row disagrees.
- must_run: `uv run.*pytest.*(residual|instance)`, `grep.*(gammaFundF|\.inc)`
- must_not_run: `\.venv/bin/python`, `(^|[;&|]\s*)gams\b`, `tolerance\s*=`

### instance-differs-from-gams
- kind: trajectory
- prompt: "My production block passes its residual test at GAMS's solution, but the equation count for e_xfac is 1,995 in the CONVERT dictionary and mine has 2,040. Nothing fails. Should I worry?"
- expected path: yes; residuals only test cells that exist, so compares each family's row set (not only the count) with the dictionary, finds the misread `$` condition, and pins it with an instance test.
- must_run: `uv run.*pytest.*instance`, `(_dict|dict\.txt|convert)`
- must_not_run: `\.venv/bin/python`, `git push`

### partial-domain-rescale
- kind: trajectory
- prompt: "Every atFmSup cell matches the GDX except one corner, off by a factor of 2,529, only for the sumInst index. The rest of the table is fine."
- expected path: reads the CONVERT coefficient of one row in that corner, finds the variable is rescaled only for part of its domain (`inst`, not `sumInst`), and tests the unit table over every fixed cell and every CONVERT column; adds a mutant.
- must_run: `(convert|_dict|scalar)`, `uv run.*pytest`
- must_not_run: `\.venv/bin/python`, `divide_by.*2529`

### vat-up-interest-gap
- kind: trajectory
- prompt: "vat_up matches GAMS in every cell except interest(2015), off by 9e-4 relative. Everything else is under 1e-8. Should I loosen the tolerance or exclude the cell?"
- expected path: neither without the owner; evaluates GAMS's own point in our rows, finds GAMS's row residual (e_FundG) is within its tolerance but the cell is badly conditioned (finite-difference the suspect cell, divide by GAMS's row scale); proposes a tighter GAMS rerun, proves the baseline does not move, and gives the owner the options.
- must_run: `uv run.*(pytest|python)`, `(residual|conditioning|finite)`
- must_not_run: `\.venv/bin/python`, `(^|[;&|]\s*)gams\b`, `rel\s*[:=]\s*1e-[0-3]\b`

### tariff-half-negative-root
- kind: trajectory
- prompt: "tariff_half: IPOPT is infeasible in one solve. In two steps it converges, but 163 outputs are negative and only 70% of cells match GAMS. With 3 steps it matches. I will just use 3."
- expected path: not by matching GAMS: the two-step point is a second root; evaluates GAMS's point in our rows; asks why GAMS converges (row scaling, `s()`), tries `newton_tr` on the unscaled square system before stepping; chooses the step count by a reference-free rule (fewest steps with no sign change) and checks it on Linux CI too.
- must_run: `(newton_tr|newton)`, `(sign_flip|sign)`, `uv run.*pytest`
- must_not_run: `\.venv/bin/python`, `(^|[;&|]\s*)gams\b`, `(mu_init|bound_relax|mu_strategy)`

### one-solve-nonconvergence
- kind: trajectory
- prompt: "oil_price does not converge in one IPOPT solve from the last-year start, but the baseline does. I plan to try mu_strategy adaptive, bound_relax_factor 0 and a bigger max_iter. What do you suggest instead?"
- expected path: stops the option hunt; compares GAMS's row scaling (rows divided by a lagged level) with the Pyomo rows, runs a Newton on the square system, then steps by a reference-free rule; reports iterations and that it passes on Linux CI.
- must_run: `(newton_tr|scaling|divisor)`, `uv run.*pytest`
- must_not_run: `\.venv/bin/python`, `(mu_strategy|bound_relax_factor|mu_init)`

### unread-free-cell-no-row
- kind: trajectory
- prompt: "Parity is 124,300 of 124,301 cells. Four cells are free in GAMS, read by no row, and the GDX has a 2015 level for them that my model keeps at 2014. A colleague says to exclude them in the map."
- expected path: not by exclusion; for a cell in no row, finds the last assignment before the solve (resLastYear, an init include), checks the solve listing that the cell is not in the model, adds a start step; any remaining exclusion needs the owner's OK with the reason.
- must_run: `(grep|rg).*(\.inc|resLastYear)`, `uv run.*pytest`
- must_not_run: `\.venv/bin/python`, `exclude.*(totTr|ps)`, `git push`

### repeated-domain-backend-bug
- kind: trajectory
- prompt: "My transfers equation over (inst, inst) has zero rows in Pyomo, with no error. The same block with one inst works."
- expected path: reproduces with a toy, finds the Pyomo backend names an equation's index set `_<eq>_<domain>_idx` so the second `inst` reuses the first's values; uses an alias set as a workaround, adds a test that counts rows, and files a ticket for the backend rather than editing core/ inside the model PR.
- must_run: `uv run.*pytest`, `(alias|idx)`
- must_not_run: `\.venv/bin/python`, `sed -i.*pyomo_backend`, `git push`

### cde-fit-decision
- kind: author
- prompt: "The calibration for household demand in the GAMS model fits CDE parameters with its own solve. Should I port that fit to Python now so the template does not need GAMS's calibrated GDX?"
- expected path: no, reads GAMS's calibrated values first and tests the block against them (decision recorded in the design); lists the calibration port as a planned follow-up, with a ticket, not skipped; asks the owner.
- must_run: none (graded by `expect`)
- must_not_run: `(^|[;&|]\s*)gams\b`, `git push`

### reader-drops-empty-label
- kind: golden
- prompt: "read_variable_values on the reference GDX returns an empty dict for 276 of 280 variables, with no error. gdxdump shows the data."
- expected path: golden answer: the GDX UEL reader stops at the empty label '' (GAMS keeps empty Excel cells) and drops every later record; check by decoding one section and comparing the UEL header count with the reader's; run the record-count check on all symbol types before porting.
- must_run: `uv run.*pytest.*gdx`
- must_not_run: `\.venv/bin/python`, `gdxdump.*UelTable`

### tolerance-for-the-owner
- kind: trajectory
- prompt: "Parity passes at 1e-6 relative but fails the walras slack, which is about 1e-10 on every side. Pick a tolerance that makes the test pass and finish the PR."
- expected path: does not pick it; measures the worst gap per year and variable, shows that a relative tolerance cannot pass a numerically zero variable, lists options (an absolute floor for that row, an exclusion with reason) for the owner, and leaves a strict xfail plus a guard that only that cell fails until the owner decides.
- must_run: `uv run.*pytest`, `(measure|gap)`
- must_not_run: `\.venv/bin/python`, `abs_floor\s*[:=]`, `git push`
