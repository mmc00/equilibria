## MODIFIED Requirements

### Requirement: A model without the ShockBlock is rejected
Source: change tariff-to-shock-block, change retire-the-monolith, ADR-0001

The `GTAP` template must raise `ValueError` before any build or solve when asked
for a builder that is not one of the block builders (such as `builder="monolith"`,
the single-file model deleted in MAR-402): without the ShockBlock there is nowhere
to write the shock, the default tariff included
(`tests/templates/gtap/test_gtap_recipe.py::test_bad_builder`).
