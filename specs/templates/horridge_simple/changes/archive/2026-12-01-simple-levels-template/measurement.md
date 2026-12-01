# SIMPLE against GEMSIM: measured gaps (design Task 8)

Measured at `0e67b27e` by `scripts/horridge_simple/measure_gemsim_gap.py --all`.
Tolerance (maintainer, design Decision 11): 1e-4 points and 1e-6 relative per
cell, updated values 2e-6 relative (`parity.TOL_*`); **pass** applies it.

Per run, over every cell of the 25 mapped TABLO variables:

- **points**: our percent change minus GEMSIM's (`sl4dump.har`), in
  percentage points (`delB`: in its own units), worst cell;
- **rel**: our shock level minus the reference level `check*(1+x/100)`,
  over the reference level, worst cell;
- **values**: `updated.har` USE and FACT against the HAR value times our
  `(P*Q)(shock)/(P*Q)(check)`, relative, worst cell;
- **excluded**: cells with a zero base level (ID01 cells), not compared;
- **GEMSIM**: its console's accuracy summary for the linearised
  variables, `n@k` = n results judged accurate to k figures;
- **xgdp**: ours (Tornqvist chain over 32 solves, design Decision 1),
  GEMSIM's, and the gap in points (also inside **points**).

| dataset | experiment | points | worst cell | rel | worst cell | values | worst cell | compared / excluded | GEMSIM | xgdp ours | xgdp GEMSIM | xgdp gap | pass | wall s | RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| horridge_simple | fixcap | -2.32e-06 | `xexp(srv)` | -2.01e-08 | `xexp(srv)` | -6.58e-07 | `USE(agr,dom,min)` | 224 / 42 | 1@5, 215@6 | 1.6297181 | 1.6297177 | 3.58e-07 | yes | 3.4 | 121 |
| horridge_simple | fqexp_fixcap | -4.65e-07 | `pfac(Capital,agr)` | 2.14e-08 | `delb` | -4.83e-07 | `USE(agr,imp,mnf)` | 224 / 42 | 4@5, 211@6 | 0.0000000 | 0.0000000 | 1.73e-09 | yes | 3.3 | 121 |
| horridge_simple | fqexp_mobcap | -6.95e-07 | `x(mnf,imp,agr)` | 5.88e-08 | `delb` | -6.13e-07 | `USE(min,imp,mnf)` | 224 / 42 | 18@5, 210@6 | 0.0000000 | -0.0000000 | 3.86e-08 | yes | 3.4 | 117 |
| horridge_simple | ftot_fixcap | 1.27e-06 | `x(mnf,dom,Gov)` | 3.77e-08 | `delb` | 7.21e-07 | `USE(rsd,dom,srv)` | 224 / 42 | 1@4, 4@5, 211@6 | -0.0000000 | 0.0000000 | -2.21e-10 | yes | 3.6 | 117 |
| horridge_simple | ftot_mobcap | -1.43e-06 | `wtot(Gov)` | -1.36e-08 | `wtot(Gov)` | -4.89e-07 | `USE(agr,dom,Gov)` | 224 / 42 | 3@5, 226@6 | -0.0000000 | -0.0000000 | -8.84e-10 | yes | 3.5 | 117 |
| horridge_simple | mobcap | -4.13e-06 | `xexp(srv)` | -3.37e-08 | `xexp(srv)` | 6.77e-07 | `USE(srv,dom,Inv)` | 224 / 42 | 5@5, 224@6 | 1.6358580 | 1.6358573 | 6.23e-07 | yes | 3.5 | 118 |
| horridge_simple | pfimp_fixcap | -2.49e-06 | `x(mnf,imp,agr)` | 1.86e-07 | `delb` | 5.00e-07 | `USE(min,dom,Hou)` | 224 / 42 | 2@4, 9@5, 204@6 | 0.0000000 | -0.0000000 | 1.64e-08 | yes | 3.3 | 118 |
| horridge_simple | pfimp_mobcap | 2.36e-06 | `x(mnf,imp,Inv)` | 6.93e-08 | `delb` | 6.29e-07 | `USE(mnf,imp,mnf)` | 224 / 42 | 29@5, 199@6 | 0.0000000 | 0.0000000 | 2.93e-08 | yes | 3.3 | 117 |
| horridge_simple | prod_fixcap | -2.32e-06 | `xexp(srv)` | -2.01e-08 | `xexp(srv)` | -6.58e-07 | `USE(agr,dom,min)` | 224 / 42 | 1@5, 215@6 | 1.6297181 | 1.6297177 | 3.58e-07 | yes | 3.3 | 119 |
| horridge_simple | prod_mobcap | -4.13e-06 | `xexp(srv)` | -3.37e-08 | `xexp(srv)` | 6.77e-07 | `USE(srv,dom,Inv)` | 224 / 42 | 5@5, 224@6 | 1.6358580 | 1.6358573 | 6.23e-07 | yes | 3.3 | 117 |
| horridge_simple | tariff10 | 3.56e-06 | `x(mnf,imp,Gov)` | -5.53e-08 | `delb` | -4.83e-07 | `USE(srv,dom,mnf)` | 224 / 42 | 1@5, 216@6 | 0.0000000 | -0.0000000 | 4.24e-09 | yes | 3.3 | 118 |
| horridge_simple_d050 | fqexp_fixcap | -2.10e-06 | `pfac(Capital,S40)` | -2.06e-08 | `pfac(Capital,S40)` | -7.38e-07 | `USE(S45,dom,S33)` | 6533 / 4938 | 3@4, 776@5, 9158@6 | 0.0000000 | 0.0000000 | 3.57e-10 | yes | 16.3 | 355 |
| horridge_simple_d050 | fqexp_mobcap | -2.72e-06 | `xexp(S3)` | -2.51e-08 | `xexp(S3)` | 7.05e-07 | `USE(S14,imp,S3)` | 6533 / 4938 | 1@3, 7@4, 767@5, 10388@6 | 0.0000000 | 0.0000000 | 5.42e-10 | yes | 14.1 | 354 |
| horridge_simple_d050 | ftot_fixcap | 4.66e-05 | `xexp(S25)` | 5.00e-07 | `xexp(S25)` | -1.09e-06 | `USE(S1,imp,S29)` | 6533 / 4938 | 1@3, 14@4, 4932@5, 5097@6 | -0.0000000 | 0.0000000 | -4.38e-09 | yes | 16.4 | 355 |
| horridge_simple_d050 | ftot_mobcap | 1.49e-06 | `x(S7,imp,S29)` | 1.44e-08 | `x(S7,imp,S29)` | 8.01e-07 | `USE(S11,imp,Hou)` | 6533 / 4938 | 106@4, 1363@5, 9695@6 | 0.0000000 | -0.0000000 | 1.06e-09 | yes | 14.4 | 356 |
| horridge_simple_d050 | pfimp_fixcap | 1.95e-06 | `x(S2,imp,S7)` | 2.30e-08 | `x(S2,imp,S7)` | 6.56e-07 | `USE(S9,dom,S13)` | 6533 / 4938 | 1@3, 16@4, 816@5, 9220@6 | 0.0000000 | -0.0000000 | 1.05e-10 | yes | 16.3 | 356 |
| horridge_simple_d050 | pfimp_mobcap | -3.29e-06 | `x(S2,imp,S2)` | -3.87e-08 | `x(S2,imp,S2)` | 6.47e-07 | `USE(S13,imp,S1)` | 6533 / 4938 | 1@3, 4@4, 920@5, 10238@6 | 0.0000000 | 0.0000000 | 6.85e-11 | yes | 13.3 | 368 |
| horridge_simple_d050 | prod_fixcap | 2.72e-06 | `xexp(S42)` | 2.68e-08 | `xexp(S42)` | -6.50e-07 | `USE(S29,dom,S45)` | 6533 / 4938 | 29@4, 829@5, 9186@6 | 1.3337058 | 1.3337053 | 4.45e-07 | yes | 16.1 | 345 |
| horridge_simple_d050 | prod_mobcap | 3.89e-06 | `xexp(S1)` | 3.74e-08 | `xexp(S1)` | -7.11e-07 | `USE(S41,imp,S44)` | 6533 / 4938 | 4@3, 63@4, 796@5, 10301@6 | 1.3355533 | 1.3355531 | 2.11e-07 | yes | 13.9 | 358 |
| horridge_simple_d100 | fqexp_fixcap | -8.24e-07 | `pfac_f(S64)` | -8.29e-09 | `pfac_f(S64)` | -1.03e-06 | `USE(S30,imp,S32)` | 23831 / 19090 | 4@3, 85@4, 2211@5, 35571@6 | 0.0000000 | 0.0000000 | 4.55e-11 | yes | 70.1 | 1042 |
| horridge_simple_d100 | fqexp_mobcap | -6.47e-07 | `xexp(S3)` | -5.85e-09 | `xexp(S3)` | -9.61e-07 | `USE(S65,dom,S83)` | 23831 / 19090 | 4@3, 40@4, 9135@5, 33134@6 | 0.0000000 | 0.0000000 | 3.84e-11 | yes | 69.5 | 1099 |
| horridge_simple_d100 | ftot_fixcap | 8.30e-06 | `pfac(Capital,S68)` | 9.27e-08 | `pfac(Capital,S68)` | 9.34e-07 | `USE(S15,dom,S36)` | 23831 / 19090 | 213@3, 10@4, 2473@5, 35178@6 | 0.0000000 | 0.0000000 | 2.64e-10 | yes | 69.8 | 1008 |
| horridge_simple_d100 | ftot_mobcap | 5.63e-06 | `xexp(S26)` | 5.19e-08 | `xexp(S26)` | -1.13e-06 | `USE(S44,dom,S64)` | 23831 / 19090 | 215@4, 8293@5, 33806@6 | -0.0000000 | 0.0000000 | -1.20e-09 | yes | 72.3 | 1081 |
| horridge_simple_d100 | pfimp_fixcap | 2.95e-06 | `x(S2,imp,S20)` | 3.49e-08 | `x(S2,imp,S20)` | 9.20e-07 | `USE(S71,dom,S91)` | 23831 / 19090 | 18@4, 2860@5, 35015@6 | 0.0000000 | 0.0000000 | 1.46e-10 | yes | 71.3 | 1035 |
| horridge_simple_d100 | pfimp_mobcap | 4.31e-06 | `x(S2,imp,S44)` | 5.13e-08 | `x(S2,imp,S44)` | -7.45e-07 | `USE(S95,dom,S58)` | 23831 / 19090 | 4@3, 414@4, 3085@5, 38810@6 | 0.0000000 | 0.0000000 | 1.13e-10 | yes | 67.0 | 1085 |
| horridge_simple_d100 | prod_fixcap | -1.19e-05 | `pfac_f(S61)` | -1.03e-07 | `pfac_f(S61)` | 7.70e-07 | `USE(S71,dom,S11)` | 23831 / 19090 | 1@3, 11@4, 241@5, 37621@6 | 1.5345600 | 1.5345597 | 2.49e-07 | yes | 71.1 | 1075 |
| horridge_simple_d100 | prod_mobcap | 2.63e-06 | `pfac_f(S72)` | 2.51e-08 | `pfac_f(S72)` | -8.58e-07 | `USE(S41,imp,S48)` | 23831 / 19090 | 66@4, 1239@5, 41009@6 | 1.5369854 | 1.5369852 | 2.38e-07 | yes | 70.6 | 1044 |

## Next worst variables per run (points)

- horridge_simple/fixcap: `ffac(Capital,srv)` -1.24e-06; `pcomp(srv,min)` 1.11e-06; `pfac_f(srv)` 1.01e-06
- horridge_simple/fqexp_fixcap: `x(agr,dom,mnf)` -3.90e-07; `xfac(Labor,agr)` -3.00e-07; `ffac(Capital,min)` 2.99e-07
- horridge_simple/fqexp_mobcap: `xfac(Labor,min)` 6.39e-07; `xexp(min)` 5.99e-07; `xdem(agr,imp)` -5.58e-07
- horridge_simple/ftot_fixcap: `xcomp(agr,Gov)` 8.51e-07; `ffac(Capital,min)` 5.17e-07; `xdem(srv,imp)` -3.20e-07
- horridge_simple/ftot_mobcap: `x(srv,imp,Gov)` -1.43e-06; `xcomp(mnf,Gov)` 1.17e-06; `xtot(Gov)` -7.77e-07
- horridge_simple/mobcap: `x(srv,dom,Gov)` -1.43e-06; `pcomp(srv,srv)` 9.14e-07; `xfac(Capital,srv)` -6.36e-07
- horridge_simple/pfimp_fixcap: `ffac(Capital,mnf)` -1.66e-06; `xexp(srv)` 1.58e-06; `pfac(Capital,mnf)` -1.55e-06
- horridge_simple/pfimp_mobcap: `xexp(srv)` 1.62e-06; `pcomp(mnf,mnf)` 1.49e-06; `xdem(mnf,imp)` -8.87e-07
- horridge_simple/prod_fixcap: `ffac(Capital,srv)` -1.24e-06; `pcomp(srv,min)` 1.11e-06; `pfac_f(srv)` 1.01e-06
- horridge_simple/prod_mobcap: `x(srv,dom,Gov)` -1.43e-06; `pcomp(srv,srv)` 9.14e-07; `xfac(Capital,srv)` -6.36e-07
- horridge_simple/tariff10: `xexp(mnf)` 2.87e-06; `ffac_i(Labor)` 1.06e-06; `pcomp(mnf,srv)` 1.05e-06
- horridge_simple_d050/fqexp_fixcap: `pfac_f(S40)` -1.74e-06; `xexp(S3)` 1.52e-06; `ffac(Capital,S40)` -1.36e-06
- horridge_simple_d050/fqexp_mobcap: `x(S6,imp,S27)` -4.70e-07; `xfac(Labor,S3)` 4.57e-07; `pfac_f(S45)` -2.74e-07
- horridge_simple_d050/ftot_fixcap: `pfac_f(S30)` -4.23e-05; `ffac(Capital,S29)` -3.02e-05; `pfac(Capital,S21)` -1.87e-05
- horridge_simple_d050/ftot_mobcap: `xexp(S17)` 1.32e-06; `xcomp(S11,S7)` 8.35e-07; `z(S7)` 8.35e-07
- horridge_simple_d050/pfimp_fixcap: `xexp(S50)` -1.77e-06; `pfac(Capital,S40)` 1.74e-06; `pfac_f(S40)` 1.74e-06
- horridge_simple_d050/pfimp_mobcap: `xdem(S2,imp)` 5.61e-07; `xexp(S4)` -5.07e-07; `pfac_f(S26)` 2.27e-07
- horridge_simple_d050/prod_fixcap: `pfac(Capital,S21)` -2.45e-06; `ffac(Capital,S35)` 2.31e-06; `pfac_f(S33)` -1.78e-06
- horridge_simple_d050/prod_mobcap: `x(S7,imp,S25)` 2.23e-06; `wgdpinc` 1.96e-06; `wtot(Hou)` 1.96e-06
- horridge_simple_d100/fqexp_fixcap: `pfac(Capital,S64)` -8.24e-07; `xexp(S3)` -7.03e-07; `ffac(Capital,S64)` -6.70e-07
- horridge_simple_d100/fqexp_mobcap: `x(S4,imp,S49)` -2.53e-07; `pfac_f(S16)` -1.58e-07; `xfac(Labor,S3)` -1.56e-07
- horridge_simple_d100/ftot_fixcap: `pfac_f(S68)` 8.30e-06; `ffac(Capital,S69)` 8.20e-06; `xexp(S2)` -3.56e-06
- horridge_simple_d100/ftot_mobcap: `x(S12,imp,S50)` -2.40e-06; `pfac_f(S22)` -1.69e-06; `xcomp(S51,Inv)` -1.18e-06
- horridge_simple_d100/pfimp_fixcap: `xdem(S2,imp)` 9.27e-07; `ffac(Capital,S2)` -6.65e-07; `pfac(Capital,S61)` -6.35e-07
- horridge_simple_d100/pfimp_mobcap: `xdem(S2,imp)` -2.45e-06; `pcomp(S2,S47)` -1.91e-06; `xexp(S8)` 3.90e-07
- horridge_simple_d100/prod_fixcap: `pfac(Capital,S61)` -1.19e-05; `ffac(Capital,S71)` -8.63e-06; `xexp(S8)` 2.39e-06
- horridge_simple_d100/prod_mobcap: `ffac_i(Capital)` 2.11e-06; `xexp(S4)` -2.03e-06; `pfac(Capital,S1)` 1.67e-06

## Solver status

- horridge_simple/fixcap: base not solved, check optimal, shock optimal
- horridge_simple/fqexp_fixcap: base not solved, check optimal, shock optimal
- horridge_simple/fqexp_mobcap: base not solved, check optimal, shock optimal
- horridge_simple/ftot_fixcap: base not solved, check optimal, shock optimal
- horridge_simple/ftot_mobcap: base not solved, check optimal, shock optimal
- horridge_simple/mobcap: base not solved, check optimal, shock optimal
- horridge_simple/pfimp_fixcap: base not solved, check optimal, shock optimal
- horridge_simple/pfimp_mobcap: base not solved, check optimal, shock optimal
- horridge_simple/prod_fixcap: base not solved, check optimal, shock optimal
- horridge_simple/prod_mobcap: base not solved, check optimal, shock optimal
- horridge_simple/tariff10: base not solved, check optimal, shock optimal
- horridge_simple_d050/fqexp_fixcap: base not solved, check optimal, shock optimal
- horridge_simple_d050/fqexp_mobcap: base not solved, check optimal, shock optimal
- horridge_simple_d050/ftot_fixcap: base not solved, check optimal, shock optimal
- horridge_simple_d050/ftot_mobcap: base not solved, check optimal, shock optimal
- horridge_simple_d050/pfimp_fixcap: base not solved, check optimal, shock optimal
- horridge_simple_d050/pfimp_mobcap: base not solved, check optimal, shock optimal
- horridge_simple_d050/prod_fixcap: base not solved, check optimal, shock optimal
- horridge_simple_d050/prod_mobcap: base not solved, check optimal, shock optimal
- horridge_simple_d100/fqexp_fixcap: base not solved, check optimal, shock optimal
- horridge_simple_d100/fqexp_mobcap: base not solved, check optimal, shock optimal
- horridge_simple_d100/ftot_fixcap: base not solved, check optimal, shock optimal
- horridge_simple_d100/ftot_mobcap: base not solved, check optimal, shock optimal
- horridge_simple_d100/pfimp_fixcap: base not solved, check optimal, shock optimal
- horridge_simple_d100/pfimp_mobcap: base not solved, check optimal, shock optimal
- horridge_simple_d100/prod_fixcap: base not solved, check optimal, shock optimal
- horridge_simple_d100/prod_mobcap: base not solved, check optimal, shock optimal
