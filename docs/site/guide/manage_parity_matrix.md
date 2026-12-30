# MANAGE parity matrix

<!-- The tables between the markers are generated: do not edit them by hand.
     Regenerate: PYTHONPATH=src:. python scripts/manage/parity_matrix.py [--years] -->

Every recorded GAMS run of MANAGE-WB for Ghana (`gha_gtap9`), run through
{py:func}`equilibria.manage.replicate` and compared with GAMS cell by cell, every
year: every variable of the model through `equilibria.compare` with the
`manage` map (within 1e-6 relative, with an absolute floor of 1e-8).

## 2015 only

The runs:
GAMS's task Baseline and the five shock files of `data/manage/gha_gtap9_shocks`
(GAMS solved them with NLPEC and IPOPT).

How to read a row: *cells within* counts the cells inside the tolerance over the
cells compared; the worst gap is the largest relative gap of the run; *sign
changes* counts the free quantities and prices whose 2014 level changes sign in
2015 (0: no second root); *steps* is the number of equal steps the shock is
applied in ({doc}`manage_quickstart`, Step 4).

<!-- matrix:begin -->
| Run | Steps | Cells within, 2014 | Cells within, 2015 | Worst gap (relative) | Sign changes | Status | Minutes |
|---|---|---|---|---|---|---|---|
| baseline | 1 | 162973/162973 | 165978/165978 | 8.1e-08 `dCarbon(f-AEZ5,Otherland)` (2015) | 0 | within | 0.40 |
| tariff_half | 3 | 162973/162973 | 165978/165978 | 8.1e-08 `dCarbon(f-AEZ5,Otherland)` (2015) | 0 | within | 0.41 |
| vat_up | 1 | 162973/162973 | 165978/165978 | 7.9e-08 `dCarbon(f-AEZ5,Otherland)` (2015) | 0 | within | 0.40 |
| oil_price | 3 | 162973/162973 | 165978/165978 | 8.2e-08 `dCarbon(f-AEZ5,Otherland)` (2015) | 0 | within | 0.44 |
| agri_labour | 1 | 162973/162973 | 165978/165978 | 8.1e-08 `dCarbon(f-AEZ5,Otherland)` (2015) | 0 | within | 0.39 |
| gov_spending | 1 | 162973/162973 | 165978/165978 | 8.1e-08 `dCarbon(f-AEZ5,Otherland)` (2015) | 0 | within | 0.38 |
<!-- matrix:end -->

## Every year to 2030

These runs go on JAX (`replicate(name, backend="family")`): GAMS's baseline of
`data/manage/gha_gtap9_years`, and the three runs of `data/manage/gha_gtap9_policy_years`,
with real GDP free. `vat_up_2016` and `agri_labour_2016` start the shock in 2016 and keep it;
`ghg_target_10` is an emission target.

<!-- years:begin -->
| Run | Years | Cells within | Over the tolerance | Sign changes |
|---|---|---|---|---|
| baseline_2030 | 2014 to 2030 | 2818604/2818605 | `interest` (2017), 1.2e-05 | 0 |
| vat_up_2016 | 2014 to 2030 | 2818605/2818605 | none | 0 |
| agri_labour_2016 | 2014 to 2030 | 2818605/2818605 | none | 0 |
| ghg_target_10 | 2014 to 2030 | 2879931/2879932 | `interest` (2017), 1.9e-05 | 0 |
<!-- years:end -->

`interest` in 2017 is the first year with no public borrowing. GAMS's own row is loose there: the
rate is almost 0 and the row reads its fourth power.
