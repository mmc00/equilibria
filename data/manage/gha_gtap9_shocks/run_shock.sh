#!/usr/bin/env bash
# Run MANAGE-WB Ghana (task Baseline, one solved year) with one shock file.
#
#   run_shock.sh <shock> <out-dir>
#
# Step 5 of manage/gams/run_gha_one_year.sh with the shock file <shock>.inc
# (this folder, or upstream's inc/shockFiles/) in place of none.inc: base year
# 2014 calibrated, 2015 solved with NLPEC + IPOPT (mac/opt/nlpec.opt), from the
# recorded bridge file. The benchmark and balanced growth checks are not run
# (the baseline step reads nothing they write). The model is copied to a
# temporary folder; nothing in manage/gams changes. <out-dir> gets
# GHA_BaU.gdx, the run's log, the solve summary of its listing and the time;
# with CONVERT=1 also CONVERT's dictionary of the 2015 instance (gha2015_dict.txt).
set -euo pipefail

SHOCK=$1
OUT=$(mkdir -p "$2" && cd "$2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL="$HERE/../gams"
BRIDGE="$HERE/../gha_gtap9/BaseBridge_GHA_GTAP_9.xlsx"

GAMS_SYSDIR=${GAMS_SYSDIR:-/Library/Frameworks/GAMS.framework/Versions/53/Resources}
export PATH="$GAMS_SYSDIR:$PATH"
PY="$GAMS_SYSDIR/GMSPython/bin/python3"

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cp -R "$MODEL/." "$T"
cd "$T"
mkdir -p mac/run/logs mac/run/opt reg/GHA/sim sav res gui
cp opt/* mac/run/opt/
cp mac/opt/* mac/run/opt/
cp "$BRIDGE" reg/GHA/BaseBridge_GHA_GTAP_9.xlsx
cp inc/shockFiles/*.inc reg/GHA/sim/
[ -f "$HERE/$SHOCK.inc" ] && cp "$HERE/$SHOCK.inc" reg/GHA/sim/
[ -f "reg/GHA/sim/$SHOCK.inc" ] || { echo "no shock file $SHOCK.inc"; exit 1; }

BASEYEAR=$("$PY" - <<'PYEOF'
import openpyxl
ws = openpyxl.load_workbook("reg/GHA/BaseBridge_GHA_GTAP_9.xlsx", data_only=True)["sets"]
col = [c for c in range(1, ws.max_column + 1) if ws.cell(5, c).value == "BaseYear"][0]
print(int(ws.cell(6, col).value))
PYEOF
)
LASTYEAR=$((BASEYEAR + 1))

{ sed -e "s/@LASTYEAR@/$LASTYEAR/" -e "s/@SOLVETYPE@/MCP/" -e "s/@MCPSOLVER@/NLPEC/" \
      -e 's/^\$setglobal benchmarkCheck on/$setglobal benchmarkCheck off/' \
      -e "s/^\\\$setglobal shk_file none/\$setglobal shk_file $SHOCK/" \
      mac/gui_baseline_one_year.gms
  cat mac/gui_meta_items.gms
  [ -n "${CONVERT:-}" ] && echo '$setglobal convertMCP on'; true; } > fromGuiToRun.gms
mkdir -p mac/run/neos
grep -q "^\$setglobal shk_file $SHOCK\$" fromGuiToRun.gms || { echo "shk_file not set"; exit 1; }

rc=0
/usr/bin/time -l gams run.gms reslim=600 optdir="$T/mac/run/opt" lo=3 \
    o="$T/mac/run/logs/run.lst" > "$OUT/run.log" 2> "$OUT/time.txt" || rc=$?
grep -E "SOLVE SUMMARY|SOLVER STATUS|MODEL STATUS|^ *MODEL |EXECUTION TIME|\*\*\*\* " \
    "$T/mac/run/logs/run.lst" > "$OUT/solve_summary.txt" || true
[ $rc -eq 0 ] || { tail -30 "$OUT/run.log"; exit $rc; }
cp res/GHA/GHA_BaU.gdx "$OUT/"
[ -n "${CONVERT:-}" ] && cp mac/run/neos/gha2015_dict.txt "$OUT/"; true
