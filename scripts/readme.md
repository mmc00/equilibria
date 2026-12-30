# scripts

Lo que no viaja en el paquete: gates de paridad, generadores de documentación,
mediciones y diagnósticos. Se corren desde la raíz del repo con
`uv run python scripts/<carpeta>/<script>.py`.

## Por dónde empezar

| Para | Script |
|---|---|
| Correr los gates de paridad de GTAP (MCP, NLP, `.nl` contra GAMS; niveles contra GEMPACK) | `gtap/run_parity_gates.py` (`--quick`: sólo los tests) |
| Depurar una brecha de paridad contra GAMS | `parity/triage.py` (cascada: locate → isolate → trace) |
| Reproducir las tablas del paper GTAP (JGEA) | `paper/run_tables.py` |
| Comparar niveles de equilibria contra GEMPACK | `gtap/compare_gempack_levels.py` |
| Cronometrar las fases de un solve de GTAP | `gtap/phase_times.py` |
| Regenerar las matrices de cobertura del sitio | `gtap/gen_coverage_doc.py`, `gtap/gen_gempack_doc.py`, `pep/gen_pep_coverage_doc.py` |
| Specs y ADRs | `dev/spec_tools.py` |
| Este mapa | `dev/gen_scripts_map.py` |

## Las carpetas

- **`gtap/`** — gates, generadores de docs, mediciones y diagnósticos de GTAP.
  La columna *Modelo* del mapa dice si un script arma el modelo con bloques o
  con el monolito: el driver ya no resuelve el monolito, así que un script
  marcado *monolito* que resuelve no corre hasta migrarlo (`R-MONOLITH`).
- **`gtap_julia/`** — el oráculo Julia (GTAPv7.jl) y su comparación celda a celda.
- **`parity/`** — la cascada genérica de depuración de paridad (`triage`, `probe`)
  y comparaciones de PEP y simple_open contra GAMS.
- **`pep/`** — la matriz de cobertura de PEP y los diagnósticos del emparejamiento MCP.
- **`cli/`** — comandos del motor PEP viejo (el que corre `PepSimulator`), que se
  borra en la etapa E1 del roadmap de PEP.
- **`dev/`** — herramientas de desarrollo (specs, el candado de `ty`, este mapa)
  y diagnósticos viejos de GDX.
- **`qa/`** — chequeos de SAM y de calibración.
- **`sam_tools/`** — el pipeline IEEM → PEP paso a paso y los ajustes de la SAM de Costa Rica.
- **`har/`** — el oráculo del escritor HAR.
- **`paper/`** — las tablas y el tamaño del modelo del paper.
- **`windows/`** — las corridas del paper en Windows.

## Política

- Layout (raíz cerrada, nombres en minúsculas y en inglés): `python scripts/dev/check_layout.py`.
- Un script nuevo lleva un docstring cuya primera línea diga qué hace: es lo que
  muestra el mapa. Después de agregar o borrar scripts, regenera el mapa con
  `uv run python scripts/dev/gen_scripts_map.py`.

## Mapa

Generado por `scripts/dev/gen_scripts_map.py`: la primera línea del docstring de
cada script y quién lo nombra (CI, tests, docs u otro código). Un script con
"—" no lo nombra nadie: es una medición puntual o está abandonado.

<!-- MAPA:INICIO -->
### raíz (1)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `setup_ipopt.sh` | Setup script to install cyipopt with system IPOPT | — |

### `cli/` (7)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `run_all_calibration.py` | Run complete PEP model calibration. | — |
| `run_dynamic_sam_python.py` | Run Python PEP calibration equivalent to dynamic SAM GAMS template. | — |
| `run_pep_base_export_tax_parity.py` | Run PEP BASE and EXPORT_TAX scenarios and compare each one to GAMS. | tests |
| `run_pep_core_scenarios_gate.py` | Run the core PEP scenario pack and optionally enforce GAMS parity by scenario. | tests, docs |
| `run_solver.py` | Run PEP model solver. | — |
| `run_solver_cri_dynamic_sam.py` | Run PEP dynamic-SAM solver for CRI dataset (GDX or Excel). | — |
| `run_solver_excel.py` | Run PEP model solver using SAM loaded directly from Excel. | — |

### `data/` (2)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `gtap11_private.py` | The private copy of the GTAP 11 files that the GTAP 10A swap replaced (MAR-359). | tests, código |
| `scan_gtap_release.py` | Find GTAP 11 content left for datasets swapped to GTAP 10A (MAR-326, design D8). | tests |

### `dev/` (33)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `analyze_gams_baseline.py` | Execute PEP model with calibration from GAMS baseline. | — |
| `analyze_sam_storage.py` | Analyze SAM GDX storage differences between original and equilibria formats. | — |
| `check_commit_msg.py` | Reject commit messages written in Spanish (maintainer's rule, 2026-10-28). | CI, tests |
| `check_doors.py` | Every model template keeps behind a public door (ADR-0012). | CI, tests, docs, código |
| `check_layout.py` | Repository layout rules (ADR-0010). Runs in pre-commit and CI. | CI, tests, docs, código |
| `check_skills.py` | check_skills.py: hold the repo's agent skills to Uber's skills method. | CI, tests, código |
| `check_test_shards.py` | check_test_shards.py: guard for a test suite split across CI shards. | CI, tests |
| `block_detached_remote_run.py` | Claude Code PreToolUse hook: block a run left detached on a machine reached by ssh. | tests |
| `block_slow_pyomo_run.py` | Claude Code PreToolUse hook: block a Pyomo run of a known-slow dataset. | tests, docs, código |
| `check_skill_on_edit.py` | Claude Code PostToolUse hook: run the skills checker on the skill a Write or | tests |
| `codecov_components.py` | Write .github/codecov.yml: one Codecov component per area of specs/areas.toml. | CI, tests |
| `compare_excel_values.py` | Direct Excel Comparison for SAM and VAL_PAR | docs |
| `compare_gdx.py` | GDX Comparison Tool | docs |
| `compare_gdx_detailed.py` | Comprehensive GDX Value Comparison Tool | — |
| `debug_equations.py` | Debug script to find equation discrepancies. | — |
| `durations_from_junit.py` | Refresh .github/test_durations.json from the JUnit of a sharded CI run. | CI |
| `gen_scripts_map.py` | Genera el mapa de ``scripts/`` (la parte generada de ``scripts/readme.md``). | — |
| `gen_ty_exclude.py` | Genera el bloque ``exclude:`` del hook ``ty`` en ``.pre-commit-config.yaml``. | docs |
| `plan_test_groups.py` | plan_test_groups.py: split a CI test suite into groups by FILE under a time budget. | CI, tests, docs, código |
| `pre_push_family.sh` | Pre-push hook: the small datasets on the family (JAX) route against the Pyomo | CI, tests |
| `record_calibrate_base.py` | Record the settle outputs the switch to the core must keep (to ``REL_TOL``). | tests |
| `record_mar246_headers.py` | Record the AlterTax outputs MAR-246 speeds up, on nus333 (oracle written on main). | tests |
| `record_mar249_translation.py` | Record the GEMPACK translation MAR-249 moves into the package, on nus333 (oracle written on main). | tests |
| `record_mar369_family.py` | Re-record the six ``family_*`` cases of the old-route golden (MAR-369). | tests |
| `record_pr3c_outputs.py` | Record what the Burfisher notebooks and the executed doc pages print (PR 3c oracle). | — |
| `record_pr3d_altertax.py` | Record what ``solve_altertax`` gives on nus333 (PR 3d oracle). | tests |
| `regen_prep_snapshot.py` | Retake a template's prep snapshot (MAR-218), on purpose only. | tests |
| `run_skill_evals.py` | run_skill_evals.py: play a skill's test prompts through an agent and stamp the run. | CI, tests, código |
| `skill_yaml.py` | skill_yaml.py: the stdlib reader of a skill's evals/prompts.yaml, and the | CI, tests, código |
| `spec_tools.py` | Parse specs and map repo code to architecture areas, plus the spec-flow CLI. | CI, tests, docs, código |
| `validate_gdx.py` | Validate equilibria GDX files against original cge_babel data. | — |
| `write_sam_guide.py` | Write the SAM tables and drawings of the guides from the data in the repo. | tests, docs |
| `write_source.py` | Run the command that generates a reference and write its source.yaml (ADR-0010). | CI, tests, docs, código |

### `family/` (10)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `altertax_measure.py` | Measure the ALTERTAX array route on nus333 against GEMPACK (``sl4levels_altax.har``). | — |
| `altertax_rungtap_measure.py` | Measure the ALTERTAX array route against a RunGTAP AlterTax reference (10 % tms shock). | tests, código |
| `altertax_vs_gempack.py` | AlterTax on the 20x41: equilibria against GEMPACK's ``gtapv7.exe``, interleaved. | — |
| `gate2_scaling.py` | Gate 2 (family backend, Phase 0): build + one F/J evaluation vs Pyomo, per dataset. | — |
| `hybrid_solve_3x3.py` | Solve gtap7_3x3 (ifSUB=0, capFix) base→check→shock with newton_tr, with or without | tests |
| `ifsub_closure_parity.py` | Bitwise parity and wall time of the array ifSUB closure against the cell-by-cell one. | — |
| `profile_compose_20x41.py` | Profile compose_block_state on GTAP datasets. | — |
| `recorder_cost.py` | Recorder spike: what does reading the GTAP families from the blocks cost? | — |
| `regen_photos.py` | Retake the saved Pyomo photos the family tests compare against (MAR-218). | CI, tests, docs, código |
| `run_altertax.py` | GEMPACK-faithful ALTERTAX on the JAX "family" route: one command, five output files. | tests, código |

### `gempack/` (2)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `measure_gtap6.py` | Measure GTAP 6.2 against every recorded GEMSIM run (design Task 10). | — |
| `measure_gtap6_family_gap.py` | How far GTAP 6.2 lands from GEMSIM, per backend, and how far the family | — |

### `gtap/` (86)

| Script | Qué hace | Lo nombra | Modelo |
|---|---|---|---|
| `_closure_patches.py` | Compatibility shim — the real module now lives in the installed package. | tests, docs, código |  |
| `_core_run.py` | One GTAP comparative-statics run on the core driver, for the scripts. | tests, código |  |
| `_cudss_linsolve.py` | cuDSS (NVIDIA GPU multifrontal direct solver) backend for the TR linear solve. | CI, tests, código |  |
| `_diff_core.py` | Shared GAMS↔Python variable-by-variable diff helpers. | tests, código |  |
| `_nl_parser.py` | Minimal AMPL .nl file parser for GTAP model comparison. | tests, código |  |
| `_parity_datasets.py` | The gtap7_* datasets: the consolidated GDX of each and the form test's oracle. | tests, código | monolito |
| `_parity_json.py` | Shared JSON-output contract for the parity-debug cascade tools. | tests, docs, código |  |
| `bench.py` | FAST ITERATION BENCH — edit a convention → run → see the per-variable delta vs the | CI, tests, código |  |
| `bench_build_once.py` | A/B wall-clock of the two multi-period equations-build paths on a dataset. | — | monolito |
| `bench_nus333_dual.py` | NUS333 dual-reference benchmark: parity vs GAMS local + GAMS NEOS, with wall-time. | CI |  |
| `bench_settle_cut.py` | A/B wall-clock of calibrate_base's settle: settle_only (cut at check) vs the | — |  |
| `bench_symbolic_reuse.py` | A/B: MUMPS symbolic-reuse ON vs OFF on 15x10 GMIN+MUMPS. Prints solve wall-clock | código |  |
| `blocks_diag.py` | Diagnostic tooling for the first B-block solve (F3). | CI, tests, docs | monolito |
| `build_9x10_altertax_neos_bundle.py` | Build a self-contained NEOS bundle for 9x10 altertax (fully inlined data). | CI, tests, código |  |
| `build_altertax_neos_bundle.py` | Build a self-contained NEOS bundle for 9x10 altertax (fully inlined data). | CI, tests, código |  |
| `build_v7_processed_from_raw.py` | Build a PROCESSED v7_consolidated.gdx from a RAW GEMPACK GtapView GDX. | código |  |
| `calibrate_and_align.py` | GTAP SAM Calibration and Parity Alignment | — |  |
| `gtap_calibrated.gms` | GTAP Model - Calibrated from SAM | código |  |
| `cascade_classify.py` | Four-way classification of a cascade-tool result. GOVERNING PRINCIPLE: no error | CI, tests, código |  |
| `cascade_config.py` | Pure config resolution for the cascade orchestrator: period->scenario and the | CI, tests, código |  |
| `cascade_kkt.py` | KKT/marginals cascade layer: read equation duals (.m) from the local reference | CI, tests, código |  |
| `cascade_layers.py` | LAYER_SPECS: the single source of truth for cascade-tool invocation. Each | CI, tests, código |  |
| `cascade_orchestrator.py` | Phase-2 cascade orchestrator. Runs the six JSON cascade tools across periods, | tests |  |
| `cascade_run.py` | Subprocess runner + per-period sweep for the cascade orchestrator. | CI, tests, código |  |
| `check_parity_gates_stamp.py` | Fast staleness check for the mandatory local GTAP parity gates (stdlib-only). | CI, tests, docs, código |  |
| `block_push_without_gates.py` | Claude Code PreToolUse hook: block `git push` / `gh pr create` without fresh gates. | tests, docs, código |  |
| `compare_burfisher_gempack.py` | Burfisher 3e / nus333: equilibria contra GEMPACK en NIVELES, ejercicio por ejercicio. | tests, docs, código |  |
| `compare_calibration.py` | Compare GTAP Python calibration objects against a GAMS calibration dump. | docs, código |  |
| `compare_gempack_levels.py` | equilibria contra GEMPACK en NIVELES con el mapeo GTAP (``maps/gtap7.yaml``). | tests, docs, código | bloques |
| `test_model.gms` | Simple GTAP test model - Square CNS system | — |  |
| `convert_gams.py` | CONVERT — emit the GAMS reference model as canonical Pyomo (.py + dict), level-scaled, | — |  |
| `coverage_matrix.py` | GTAP7 parity coverage matrix — the single source of truth. | CI, tests, docs, código |  |
| `demo_parity_simple.py` | Demo: Parity Comparison Between Python and GAMS | — |  |
| `diff_calibration.py` | Diff Python's CALIBRATION INPUTS against GAMS, per region and per tax stream. | CI, tests, código |  |
| `diff_causal_propagation.py` | Tool #10 of the parity-debug cascade: CAUSAL-PROPAGATION (symptom-vs-cause detector). | CI, tests, código |  |
| `diff_equation_form.py` | Show a Python equation's expanded symbolic form next to its GAMS source line. | CI, tests, docs, código |  |
| `diff_gams_full.py` | Every variable of a GAMS solution against the blocks model, cell by cell. | CI, tests, código |  |
| `diff_holdfixed.py` | Tool #8 of the parity-debug cascade: HOLDFIXED / SEQUENCE diff. | CI, tests, código |  |
| `diff_mcp_pairing.py` | Diff the MCP equation<->variable pairing: GAMS `model gtap /.../` vs Python. | CI, tests, código |  |
| `diff_tautology.py` | Tool #9 of the parity-debug cascade: TAUTOLOGY / UNANCHORED-VARIABLE detector. | CI, tests, código |  |
| `drift_test.py` | Tool #7 of the parity-debug cascade: the DRIFT TEST (free-DOF / basin detector). | CI, tests, código |  |
| `dump_py_solution_gdx.py` | Solve the Python multi-period model as NLP (in-process), then write ALL its | tests |  |
| `family_twins.py` | Which Pyomo solve cases have a family (JAX) twin, read from the coverage matrix. | tests |  |
| `gtap_sync.gms` | GTAP Synchronized Model - Matches Python exactly | — |  |
| `gtap_model.gms` | Full GTAP Model - Multi-region CGE | docs, código |  |
| `comp_shock.gms` | comp_shock.gms - comp_nus333.gms (base/check/shock, NUS333) with the | tests, código |  |
| `gams_welfare_fixture.py` | Bienestar de GAMS en los ejercicios de Burfisher: el fixture del test de bienestar. | tests |  |
| `gdx_full_diff.py` | Diff ALL symbols (variables AND params) between a Python-solution GDX and a | — |  |
| `gempack_reference.py` | Read a RunGTAP updated.har (post-shock levels) and expose Var cells shaped | tests, docs, código |  |
| `gen_burfisher_gams.py` | Burfisher 3e / nus333: genera el oraculo GAMS de cada ejercicio. | CI, tests, código |  |
| `gen_corong_doc.py` | Generate docs/site/guide/gtap7_corong_correspondence.md from gtap7_corong.yaml. | tests, docs |  |
| `gen_coverage_doc.py` | Generate docs/site/guide/gtap7_coverage_matrix.md from coverage_matrix.ROWS. | tests, docs, código |  |
| `gen_gempack_doc.py` | Generate docs/site/guide/gtap7_coverage_matrix_gempack.md from the gempack rows. | tests, docs, código |  |
| `gen_linearization_study.py` | Generate the against-GEMPACK linearization-study page from whatever grid | tests, docs, código |  |
| `gen_nlp_matrix_page.py` | Generate docs/site/guide/gtap7_nlp_matrix.html — the rich per-stage NLP-vs-NLP | tests, docs, código |  |
| `inheritance_table.py` | EXHAUSTIVE inter-period INHERITANCE sweep: every variable GAMS seeds from the prior | CI, tests |  |
| `inspect_updated_har.py` | Inspect a RunGTAP updated.har: print every header's name, rank, shape, and | docs |  |
| `measure_altertax_cells.py` | Cell-level measurement of the altertax gates, for step 0 of the driver recipe. | CI, tests, código |  |
| `measure_gempack_blocks.py` | F3.5 against-GEMPACK measurement: the specific-factor (Land) price response. | tests, docs | bloques |
| `mk_exp_directos.py` | Traduce la sintaxis de shock de la GUI de RunGTAP a valores directos. | CI, tests |  |
| `nl_compare.py` | GTAP .nl comparison tool — Layer 6 diagnostic. | tests, docs, código |  |
| `gtap_model.gms` | GTAP Model for Parity Testing | docs, código |  |
| `perf_budget_20x41.py` | Benchmark del 20x41 contra la linea base: correr antes de mergear un PR de rendimiento. | CI, tests, docs, código |  |
| `phase_times.py` | Reparto del tiempo de una corrida GTAP por fase, con cronometros y no con cProfile. | CI, tests, código |  |
| `profile_20x41_full.py` | Instrument the FULL 20x41 end-to-end (build + calibrate + solve) to find where | — |  |
| `reconstruct_9x10_eflg.py` | Reconstruct the 9x10 reference default.prm's missing EFLG (ENDOWFLAG) header. | docs |  |
| `run_burfisher.py` | Burfisher 3e / nus333: corre cada ejercicio con equilibria y lo compara contra GAMS. | tests, docs, código |  |
| `run_full_gtap_comparison.py` | Full GTAP Model Execution and Parity Check | — |  |
| `run_gtap.py` | GTAP CLI - Command-line interface for GTAP CGE model | tests, docs, código | monolito |
| `run_gtap_parity.py` | GTAP Parity Test Runner | código |  |
| `run_parity_gates.py` | Mandatory LOCAL integration gates: NLP-vs-NLP + MCP-vs-MCP full sweeps. | tests, docs, código |  |
| `compare_9x10_report.py` | Side-by-side report: equilibria vs RunGTAP on 9x10, capFix closure. | docs |  |
| `compare_gams_vs_gempack.py` | Compare GAMS (levels) vs GEMPACK (linearized) on Horridge's SIMPLE model. | docs |  |
| `compare_nus333_report.py` | Build the final NUS333 head-to-head comparison report. | — |  |
| `trajectory_runner.py` | Drive RunGTAP at multiple shock magnitudes to map the non-linear | docs |  |
| `verify_rungtap_ev_formula.py` | Etapa 1 — verificación numérica de la fórmula EV de RunGTAP/gtapv7.tab. | — |  |
| `verify_shadow_9x10.py` | Verify welfare_shadow integrator on 9x10 using RunGTAP's solved inputs. | docs, código |  |
| `verify_shadow_integrator.py` | Etapa 2 — verificación del integrador shadow demand system. | docs |  |
| `verify_trajectory_integrator.py` | Verify the shadow integrator using RunGTAP's ACTUAL non-linear trajectory | — |  |
| `seed_and_solve.py` | Cascade tool 11 — SEED-AND-SOLVE: the equilibrium-selection vs differing-equation | CI, tests, código |  |
| `show_parity_variables.py` | GTAP Parity Variables Summary | — |  |
| `submit_9x10_altertax_neos.py` | Submit the 9x10 altertax self-contained bundle to NEOS. | — |  |
| `submit_altertax_neos.py` | Submit an altertax self-contained bundle to NEOS. | — |  |
| `validate_nus333_parity.py` | Smoke test: load NUS333 via HAR and validate parameters are populated. | — |  |
| `validate_reference.py` | Validate that a GAMS reference GDX satisfies its OWN equations. | CI, tests, código |  |
| `verify_ifsub_equivalence.py` | Verify each Python ifSUB mode is faithful to its own GAMS oracle, per dataset. | tests, docs, código |  |

### `gtap6/` (1)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `parity_matrix.py` | Write the GTAP 6.2 parity matrix (docs/site/guide/gtap6_parity_matrix.md). | docs, código |

### `gtap6_tablo/` (1)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `tablo_emulator.py` | GTAP 6.2's linearised TABLO, solved step by step as GEMSIM does (an emulator). | CI, tests, docs, código |

### `gtap_julia/` (14)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `__init__.py` |  | tests, docs, código |
| `compare.py` | Julia-vs-equilibria cell-by-cell parity tool for the gtap_julia port. | CI, tests, docs, código |
| `dump_calibrated.jl` | Dump Julia's CALIBRATED point (all mc.data keys: α/γ/σ/ϵ params + seeded | tests, código |
| `dump_shock_solution.jl` | Dump Julia's SHOCKED full solution (all mc.data vars after calibrate -> base -> | código |
| `dump_solution.jl` | Dump Julia's full BASE SOLUTION (all mc.data vars after a base solve) plus all | tests, código |
| `eval_residuals.jl` | Evaluate Julia's constraint residuals at an EXTERNAL point (equilibria's shocked | — |
| `export_har_for_julia.py` | Export one of our aggregated GTAP datasets (basedata.har / default.prm / | CI, tests, código |
| `gempack_adapter.py` | Adapt a Julia GTAPv7 base+shock solution (the CSVs dumped by run_from_csv.jl) | — |
| `jparity.py` | jparity — Julia-vs-equilibria NLP-vs-NLP parity for the gtap_julia port. | tests, código |
| `oracle.py` | Run the Julia GTAPv7 model as the reference oracle for the gtap_julia port. | CI, tests, código |
| `run_from_csv.jl` | Run the Julia GTAPv7 model on one of OUR aggregated datasets, fed via the flat | tests, código |
| `run_julia_oracle.jl` | Parameterized Julia GTAPv7 oracle: calibrate -> base -> tariff shock -> dump CSV. | código |
| `run_our_dataset.jl` | Run the Julia GTAPv7 model on ONE OF OUR aggregated datasets (basedata.har / | — |
| `verify_root.jl` | Symmetric-root check for jparity: seed the Julia model at an EXTERNAL point | código |

### `gtapcour/` (2)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `parity_matrix.py` | Write the GTAPCOUR parity matrix (docs/site/guide/gtapcour_parity_matrix.md). | docs, código |
| `time_run.py` | Time one GTAPCOUR Command file on a database folder, ours on JAX. | código |

### `har/` (1)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `oracle_check.py` | Manual sandbox harness: harpy3 as black-box oracle for the HAR writer. | tests, docs, código |

### `horridge_simple/` (2)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `measure_gemsim_gap.py` | Measure SIMPLE against every recorded GEMSIM run (design Task 8, no tolerance). | — |
| `tablo_emulator.py` | SIMPLE's linearised TABLO, solved step by step as GEMSIM does (an emulator). | CI, tests, docs, código |

### `manage/` (1)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `parity_matrix.py` | Write the MANAGE parity matrix (docs/site/guide/manage_parity_matrix.md). | docs, código |

### `paper/` (3)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `model_size.py` | Tamano del modelo GTAP (Seccion 2 del paper): familias de ecuaciones y de variables | tests, código |
| `notebook_exercises.py` | One textbook exercise whose closure is built in a notebook, against GEMPACK or GAMS. | tests, código |
| `run_tables.py` | Corre los resultados del paper GTAP (JGEA), un paso por tabla, y deja la salida en --out. | CI, tests, docs |

### `parity/` (18)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `__init__.py` | Generic equilibria parity-debug CLI and adapter registry. | tests, docs, código |
| `_adapter_protocol.py` | ParityAdapter protocol and the registry of templates that have one. | tests, código |
| `_probe_cache.py` | Cache key + store/load for the probe's solve point. Pure (no Pyomo). | tests, código |
| `_probe_params.py` | Param/calibration diff: compare a built model's Pyomo Params vs the GAMS GDX. | tests, código |
| `_probe_queries.py` | Read-only queries of the probe: levels of a point, residuals of a Pyomo model. | tests, código |
| `_triage_steps.py` | The triage steps over plain numbers: locate the variables that differ, isolate the | código |
| `check_gams_parity.py` | Check parity between Python initialized variables and GAMS benchmark levels. | docs |
| `compare_path_solver_parity.py` | Compare a small MCP solved with PATHAMPL (Pyomo PATH) vs path-capi-python. | tests |
| `compare_pep2_gams_python.py` | Compare pep2 GAMS Results.gdx BASE values against Python PEP initialization. | — |
| `compare_pep_results.py` | Compare Python and GAMS PEP model results. | — |
| `compare_with_gams.py` | Compare solver solution with GAMS baseline. | tests, código |
| `generate_baseline_manifest.py` | Generate strict-gams baseline manifest for a calibrated run. | — |
| `generate_pep_gams_nlp_reference.py` | Generate an official GAMS + IPOPT + NLP reference manifest for PEP. | tests, docs |
| `measure_pep_jacobian_modes.py` | Benchmark analytic vs numeric Jacobian modes on the public PEP scenario pack. | tests, docs |
| `probe.py` | Cached, flag-driven parity probe — Tool #1 of the cascade (seed-at-GAMS scan). | CI, tests, código |
| `run_pep_systemic_parity.py` | Run systemic parity gates for PEP model. | CI, tests, docs |
| `triage.py` | Generic equilibria parity-debug CLI: locate → isolate → trace → check-warmstart → check-solution. | tests, código |
| `verify_pep2_full_parity.py` | Full parity audit between pep2 GAMS outputs and Python equilibria state. | código |

### `pep/` (9)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `derive_mcp_pairing.py` | Bipartite matching of PEP equations ↔ variables for the MCP pairing. | — |
| `gen_pep_coverage_doc.py` | Generate docs/site/guide/pep_coverage_matrix.md from pep_coverage_matrix.ROWS. | tests, docs, código |
| `mcp_diff_eq_families.py` |  | docs |
| `mcp_economic_pairing.py` |  | — |
| `mcp_find_orphans.py` |  | — |
| `mcp_hopcroft_karp.py` |  | — |
| `mcp_pairing_econ_restricted.py` |  | — |
| `mcp_square_diag.py` |  | — |
| `pep_coverage_matrix.py` | PEP-1-1 parity coverage matrix — the single source of truth. | CI, tests, docs, código |

### `qa/` (3)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `print_structural_report_summary.py` | Print compact summaries for systemic parity JSON reports. | CI, docs |
| `run_sam_qa.py` | Run structural SAM QA gates before PEP calibration/solve. | docs |
| `verify_calibration.py` | Verify that calibrated values satisfy equilibrium conditions. | — |

### `sam_tools/` (4)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `audit_cri_raw_mapping.py` | Audit full raw-CRI SAM account mapping into PEP accounts. | — |
| `create_cri_labor_tax_mapping.py` | Create a CRI mapping variant where social contributions map to taxes. | — |
| `fix_cri_sam_for_pep.py` | Transform and rebalance a CRI SAM into a PEP-compatible structure. | — |
| `run_manual_sam_pipeline.py` | Utility script that executes the manual IEEM->PEP pipeline step by step. | docs |

### `simple_open/` (1)

| Script | Qué hace | Lo nombra |
|---|---|---|
| `measure_gams_gap.py` | How far simple_open lands from GAMS (Hosoe's stdcge), per backend and period. | tests |
<!-- MAPA:FIN -->
