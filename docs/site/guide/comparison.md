# equilibria and other CGE tools

This page helps you choose. It compares `equilibria` with the tools people use for GTAP
and similar models. For some jobs another tool is the better choice, and the last section says
which. Licences and versions were checked in December 2026.

## What equilibria is for

`equilibria` is not the first open GTAP, the fastest, or the first CGE package in Python. We
built it because we found no project that put several published CGE models in one Python package,
without a commercial licence, and compared each one with its original.

The goals have an order:

1. **Fidelity first.** A model must give the results of the program it reproduces.
2. **Speed, step by step.** Once a model is right, we make it faster without changing its
   results. The first big step was solving the GTAP models with compiled arrays in
   [JAX](jax_backend.md) and not only through Pyomo. Later releases cut compilation time and
   memory.

## The tools side by side

| Tool | Runs in | Code licence | Solves without a commercial licence? | Models |
|---|---|---|---|---|
| [GEMPACK and RunGTAP](https://www.copsmodels.com/gempack.htm) | GEMPACK | Proprietary | Small models only (RunGTAP: up to 9 traded commodities and 9 regions) | Any TABLO model; home of GTAP 7 |
| [GTAP 7 in GAMS](https://doi.org/10.21642/JGEA.030101AF) | GAMS | Published with the article | No, needs GAMS | GTAP 7 |
| [GTAPinGAMS](https://doi.org/10.21642/JGEA.010201AF) | GAMS, MPSGE | Published with the article | No, needs GAMS | Multiregional and small open economy models on GTAP data |
| [CGEBox](https://doi.org/10.21642/JGEA.030203AF) | GAMS, with a graphical interface | Open source | No, needs GAMS | GTAP 7 core and many modules (GTAP-AGR, GTAP-E, GTAP-AEZ, Melitz) |
| [tabloToR](https://github.com/mivanic/tabloToR) | R | None stated | Yes | Models written in TABLO |
| [GTAP 7 in Julia](https://github.com/mivanic/GlobalTradeAnalysisProjectModelV7.jl) | Julia | MIT | Yes | GTAP 7 |
| [gtap-fast-solver](https://github.com/AlexiKravchenko/gtap-fast-solver) | Julia, on Windows | MIT | Yes | GTAP 7 and edited versions of its TABLO file |
| [JCGE](https://github.com/equicirco) | Julia | Apache 2.0 | Yes ¹ | Textbook and classic models, and a compact GTAP 7 |
| [MPSGE.jl](https://github.com/julia-mpsge/MPSGE.jl) | Julia | MIT | Small models ¹ | A language to write models |
| [cge_modeling](https://github.com/jessegrabowski/cge_modeling) | Python | MIT | Yes | Teaching models of one country |
| [cgemod](https://pypi.org/project/cgemod/) | Python | MIT | Yes | One single-country model with equations you can edit |
| **equilibria** | Python | MIT | Yes ¹ | GTAP 7, GTAP 6.2, GTAP with imperfect competition, MANAGE, PEP-1-1 and more: see the [templates](templates.md) |

¹ The PATH solver needs its own licence key beyond 300 variables. JCGE can use Ipopt and
`equilibria` its Newton route, which have no such limit; MPSGE.jl solves with PATH.

## How each GTAP 7 is checked

| Tool | Evidence its authors give |
|---|---|
| GEMPACK and RunGTAP | The reference version of the model |
| GTAP 7 in GAMS | A published list that pairs its variables and equations with those of GEMPACK |
| GTAP 7 in Julia | Three scenarios on 15 regions and 6 commodities, compared with GEMPACK |
| gtap-fast-solver | A finer solution of the same model, the demand equations in levels, and GEMPACK |
| equilibria | [One row for each GEMPACK equation](gtap7_corong_correspondence.md), and result comparisons with [GEMPACK](gtap7_coverage_matrix_gempack.md) and [GAMS](gtap7_coverage_matrix.md) |

`equilibria doctor` also runs checks that need no other program: that the starting data are an
equilibrium, that every equation and Walras's law hold after the change, and that raising the
reference price moves prices and no quantity.

## When to use something else

- **You need the full GTAP database, at its most detailed, on Windows:** gtap-fast-solver is made
  for that and solves it in minutes.
- **You already have TABLO files:** GEMPACK runs them directly, and so does tabloToR for some
  models. `equilibria` does not translate them.
- **You need agriculture, energy or land-use modules on top of GTAP and have GAMS:** CGEBox has
  them ready.
- **You want to write a model of your own in Julia:** look at JCGE or MPSGE.jl.
- **You want to learn by building a one-country model in Python:** cge_modeling comes with a series
  of lessons.

## Is something wrong here?

If you maintain one of these tools and a line is wrong or out of date, please
[open an issue](https://github.com/mmc00/equilibria/issues) and we will correct it.
