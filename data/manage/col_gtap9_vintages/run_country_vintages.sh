#!/usr/bin/env bash
# Run MANAGE-WB for one region of GTAP 9 with old and new capital (task Baseline).
#
#   run_country_vintages.sh <REGION> <last-year> <out-dir>   <REGION>_BaU.gdx
#
# It is ../cri_gtap9/run_country.sh, data and baseline, with the switches and the tolerance of
# ../gha_gtap9_vintages/run_vintages.sh, set in a temporary copy: `vintages` and
# `updateOldVintage` on, IPOPT at 1e-9. Nothing in manage/gams changes. `data` needs LibreOffice.
set -euo pipefail

REG=$1
LASTYEAR=$2
OUT=$(mkdir -p "$3" && cd "$3" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
mkdir "$T/data" "$T/data/cri_gtap9" "$T/bridge"
cp -R "$HERE/../gams" "$HERE/../gha_gtap9_years" "$HERE/../gha_gtap9_policy_years" "$T/data/"
cp "$HERE/../cri_gtap9/run_country.sh" "$T/data/cri_gtap9/"
GUI="$T/data/gams/mac/gui_baseline_one_year.gms"
perl -pi -e 's/^(\$setglobal (vintages|updateOldVintage)) off/$1 on/' "$GUI"
[ "$(grep -cE '^\$setglobal (vintages|updateOldVintage) on' "$GUI")" = 2 ] || { echo "vintages not set"; exit 1; }
perl -pi -e 's/(constr_viol_tol|tol) 1e-10/$1 1e-9/g' "$T"/data/gha_gtap9_*years/*.sh

"$T/data/cri_gtap9/run_country.sh" data "$REG" "$T/bridge"
BRIDGE_DIR="$T/bridge" "$T/data/cri_gtap9/run_country.sh" baseline "$REG" "$LASTYEAR" "$OUT"
