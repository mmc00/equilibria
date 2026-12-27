---
status: accepted
date: 2026-12-26
---

# A short list of names does not change after 1.0.0

`docs/site/guide/stable_names.md` lists the names that code can rely on: the modules of the
models (`equilibria.gtap`, `gtap6`, `gtapcour`, `manage`), the SAM and its balancing methods,
the bundled data, `read_gdx`, `equilibria.compare` and the two commands. They stay in every
1.x version. The page is the list, and `tests/core/test_door_contract.py` reads it: a name
that is on the page and not in the code fails, and so does a new name in a model's module that
is not on the page.

Everything else can change, even when it is imported without an underscore: the blocks, the
JAX backend, the solvers and `equilibria.templates`. A promise for them would stop the work
that is left there.

The names were made regular first, because later is too late. An acronym in a class name is
in capitals (PEP 8), so the templates are `GTAP`, `GTAP6`, `GTAPCOUR` and `MANAGE`, with
`GTAP6Results` and the like, and `run_mip_to_sam` is `mip_to_sam`. The old names left with no
alias, as in ADR-0016.

PEP, simple_open and SIMPLE have no module of their own (ADR-0012) and are not in the list.
Adding one breaks nobody, so it can come in a 1.x version.

## Considered Options

- **Every name without an underscore is public.** Rejected: there are hundreds, and most were
  never meant for users.
- **Wait for the module of PEP.** Rejected: it does not need to hold 1.0.0.
- **The list in a Python file, and the page made from it.** Rejected: the page is what users
  read, and a test can read it too.
