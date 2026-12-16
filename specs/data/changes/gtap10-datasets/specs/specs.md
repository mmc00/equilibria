## ADDED Requirements

### Requirement: GTAP datasets are redistributable
Source: MAR-326

Every GTAP dataset under `data/` must come from a GTAP release that may be
redistributed, and its `source.yaml` must name the release, the reference year,
the aggregation tool and mapping, and the citation of the database.

### Requirement: GEMPACK references need no GEMPACK licence
Source: MAR-326

Every GEMPACK reference result of a `gtap6_*` or `gtap7_*` dataset must be
reproducible with the programs that ship with RunGTAP 3.75 (no GEMPACK
licence), and its `source.yaml` must record the program and its sha256.
