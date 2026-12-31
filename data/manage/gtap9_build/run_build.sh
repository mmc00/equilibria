#!/usr/bin/env bash
# What MANAGE-WB gives for the checks of manage.build_country.
#
#   run_build.sh country     <REGION> <last-year> <out-dir>   <REGION>_BaU.gdx
#   run_build.sh inventories <REGION> <out-dir>               <REGION>_inventories.gdx
#
# `country` is ../cri_gtap9/run_country.sh, data and baseline. `inventories` is the baseline
# of 2015 after two corrections of inc/cal/iniEmis.inc, in a temporary copy:
#   - the solve that shares out the national inventory of emissions is infeasible in GHA and
#     CRI, because no share may be over 1000 times its first guess: 1e9 here;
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
  sed -i '' -E '/v_ghgInvAlloc.up/s/\*1000/*1e9/; s/"emiXp0"/"emiXP"/' "$EMIS"
  [ "$(diff "$EMIS" "$HERE/../gams/inc/cal/iniEmis.inc" | grep -c '^<')" = 2 ]
  BRIDGE_DIR="$T/bridge" "$T/data/cri_gtap9/run_country.sh" baseline "$REG" 2015 "$T/out"
  cp "$T/out/${REG}_BaU.gdx" "$OUT/${REG}_inventories.gdx"
  ;;
*)
  sed -n '2,5p' "$0"
  exit 2
  ;;
esac
