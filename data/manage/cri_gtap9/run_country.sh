#!/usr/bin/env bash
# Run MANAGE-WB for one region of GTAP 9 (task Baseline, no shock) from 2015 to a last year.
#
#   run_country.sh data     <REGION> <out-dir>               the bridge file and the SAM
#   run_country.sh baseline <REGION> <last-year> <out-dir>   <REGION>_BaU.gdx
#   run_country.sh policy   <REGION> <last-year> <out-dir> <baseline.gdx> <shock>
#
# <REGION> is GTAP's code (CRI is Costa Rica). `data` is steps 1 and 2 of
# manage/gams/run_gha_one_year.sh (gtapSamV6.gms, then mac/fix_bridge.py) and needs
# LibreOffice. `baseline` is gha_gtap9_years/run_years.sh and `policy` is
# gha_gtap9_policy_years/run_simulation.sh, on the bridge file next to this script, or in
# the folder BRIDGE_DIR. Upstream's settings and those runners name Ghana (GHA); the name is
# changed in a temporary copy, and nothing in manage/gams changes.
set -euo pipefail

TASK=$1
REG=$2
HERE=$(cd "$(dirname "$0")" && pwd)
GAMS_SYSDIR=${GAMS_SYSDIR:-/Library/Frameworks/GAMS.framework/Versions/53/Resources}
export PATH="$GAMS_SYSDIR:$PATH"
PY="$GAMS_SYSDIR/GMSPython/bin/python3"

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cp -R "$HERE/../gams" "$T/gams"
cp -R "$HERE/../gha_gtap9_years" "$T/gha_gtap9_years"
mkdir "$T/gha_gtap9" "$T/gha_gtap9_policy_years"
cp "$HERE"/../gha_gtap9_policy_years/*.inc "$HERE"/../gha_gtap9_policy_years/*.sh "$T/gha_gtap9_policy_years/"
sed -i '' "s/GHA/$REG/g" "$T"/gams/mac/*.gms "$T"/gams/mac/*.py "$T"/gha_gtap9*/*.sh
BRIDGE="BaseBridge_${REG}_GTAP_9"

case $TASK in
data)
  OUT=$(mkdir -p "$3" && cd "$3" && pwd)
  cd "$T/gams"
  mkdir -p mac/run/opt "reg/$REG" sav res gui
  cp opt/* mac/run/opt/
  cp mac/opt/* mac/run/opt/
  cp mac/gui_prepare_gtap_sam.gms fromGuiToRun.gms
  gams gtapSamV6.gms reslim=600 optdir="$T/gams/mac/run/opt" lo=3 o="$T/sam.lst" > "$T/sam.log" 2>&1 \
    || { tail -20 "$T/sam.log"; exit 1; }
  "$PY" mac/fix_bridge.py "reg/$REG/$BRIDGE.xlsx"
  cp "reg/$REG/$BRIDGE.xlsx" "reg/$REG/SAM_${REG}_GTAP.xlsx" "$OUT/"
  ;;
baseline)
  OUT=$(mkdir -p "$4" && cd "$4" && pwd)
  cp "${BRIDGE_DIR:-$HERE}/$BRIDGE.xlsx" "$T/gha_gtap9/"
  "$T/gha_gtap9_years/run_years.sh" "$3" "$OUT"
  # the log without the licence's owner, address and codes, nor the user's folder
  perl -ni -e 's{/Users/[^/]+/}{~/}g; print unless /Licensee:|\S+@\S+\.\w+|gamslice|^\s+[0-9a-f]{4,}(-[0-9a-f]{4,})+\s*$|node:\d+/' "$OUT/run.log"
  ;;
policy)
  OUT=$(mkdir -p "$4" && cd "$4" && pwd)
  cp "${BRIDGE_DIR:-$HERE}/$BRIDGE.xlsx" "$T/gha_gtap9/"
  BAU="$T/gha_gtap9_years/gams_mcp_baseline_y2030_nlpec-ipopt"
  mkdir -p "$BAU"
  cp "$5" "$BAU/${REG}_BaU.gdx"
  "$T/gha_gtap9_policy_years/run_simulation.sh" "$6" "$3" "$OUT"
  ;;
*)
  sed -n '2,7p' "$0"
  exit 2
  ;;
esac
