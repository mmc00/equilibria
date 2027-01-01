#!/usr/bin/env bash
# What MANAGE-WB gives for the checks of manage.build_country.
#
#   run_build.sh country     <REGION> <last-year> <out-dir>   <REGION>_BaU.gdx
#   run_build.sh inventories <REGION> <out-dir>               <REGION>_inventories.gdx
#
# `country` is ../cri_gtap9/run_country.sh, data and baseline. `inventories` is the baseline
# of 2015 after two corrections of inc/cal/iniEmis.inc, in a temporary copy:
#   - the emissions of methane, nitrous oxide and fluorinated gases are in tonnes of the gas and
#     are used as tonnes of CO2 equivalent: converted here, with the factors of GTAP's file. With
#     no conversion the solve that shares out the national inventory is infeasible in GHA and CRI;
#   - the emissions of an activity with no output are cleared under a name ("emiXp0") that
#     is not the one they have ("emiXP").
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
REG=$2
case $1 in
country)
  OUT=$(mkdir -p "$4" && cd "$4" && pwd)
  "$HERE/../cri_gtap9/run_country.sh" data "$REG" "$T/bridge"
  BRIDGE_DIR="$T/bridge" "$HERE/../cri_gtap9/run_country.sh" baseline "$REG" "$3" "$T/out"
  cp "$T/out/${REG}_BaU.gdx" "$OUT/"
  ;;
inventories)
  OUT=$(mkdir -p "$3" && cd "$3" && pwd)
  mkdir "$T/data" "$T/data/cri_gtap9" "$T/bridge"
  cp -R "$HERE/../gams" "$HERE/../gha_gtap9_years" "$HERE/../gha_gtap9_policy_years" "$T/data/"
  cp "$HERE/../cri_gtap9/run_country.sh" "$T/data/cri_gtap9/"
  cp "$HERE"/../*/"BaseBridge_${REG}_GTAP_9.xlsx" "$T/bridge/"
  EMIS="$T/data/gams/inc/cal/iniEmis.inc"
  cat > "$T/units.inc" <<'EOF'
        set toCo2(em) / CH4, N2O /;
        parameter warm(em) / CH4 21, N2O 310 /, warmF(aGtap) / crp 3457.9, nfm 7400.1, ele 1734.8, ely 23900 /;
        nc_trad_ceq(toCo2,cGtap,aGtap,regGtap) = nc_trad_ceq(toCo2,cGtap,aGtap,regGtap)*warm(toCo2);
        nc_endw_ceq(toCo2,endwGtap,aGtap,regGtap) = nc_endw_ceq(toCo2,endwGtap,aGtap,regGtap)*warm(toCo2);
        nc_hh_ceq(toCo2,cGtap,regGtap) = nc_hh_ceq(toCo2,cGtap,regGtap)*warm(toCo2);
        nc_qo_ceq(toCo2,aGtap,regGtap) = nc_qo_ceq(toCo2,aGtap,regGtap)*warm(toCo2);
        nc_qo_ceq("f-gas",aGtap,regGtap) = nc_qo_ceq("f-gas",aGtap,regGtap)*warmF(aGtap);
EOF
  sed -i '' -e "/nc_qo_ceq(fgases,aGtap,regGtap) = 0;/r $T/units.inc" -e 's/"emiXp0"/"emiXP"/' "$EMIS"
  [ "$(diff "$EMIS" "$HERE/../gams/inc/cal/iniEmis.inc" | grep -c '^<')" = 8 ]
  BRIDGE_DIR="$T/bridge" "$T/data/cri_gtap9/run_country.sh" baseline "$REG" 2015 "$T/out"
  cp "$T/out/${REG}_BaU.gdx" "$OUT/${REG}_inventories.gdx"
  ;;
*)
  sed -n '2,5p' "$0"
  exit 2
  ;;
esac
