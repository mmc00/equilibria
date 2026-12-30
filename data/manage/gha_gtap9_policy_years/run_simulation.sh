#!/usr/bin/env bash
# Run MANAGE-WB Ghana, task Simulation (GDP free), over several years.
#
#   run_simulation.sh <shock> <last-year> <out-dir>
#
# The run starts from the recorded baseline (gha_gtap9_years): GAMS reads its
# sets, parameters and every variable, keeps the labour productivity the
# baseline found (chixFacL fixed) and lets real GDP move (e_rgdpmp.rgdpmp,
# inc/model_def.inc). <shock>.inc comes from this folder or upstream's
# inc/shockFiles/. NLPEC + IPOPT at tol = constr_viol_tol = 1e-10, as in the
# baseline. The model is copied to a temporary folder; nothing in manage/gams
# changes. <out-dir> gets GHA_<shock>.gdx, the log, the solve summary, the time.
set -euo pipefail

SHOCK=$1
LASTYEAR=$2
OUT=$(mkdir -p "$3" && cd "$3" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL="$HERE/../gams"
BAU="$HERE/../gha_gtap9_years/gams_mcp_baseline_y2030_nlpec-ipopt/GHA_BaU.gdx"
BRIDGE="$HERE/../gha_gtap9/BaseBridge_GHA_GTAP_9.xlsx"

GAMS_SYSDIR=${GAMS_SYSDIR:-/Library/Frameworks/GAMS.framework/Versions/53/Resources}
export PATH="$GAMS_SYSDIR:$PATH"

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cp -R "$MODEL/." "$T"
cd "$T"
mkdir -p mac/run/logs mac/run/opt reg/GHA/sim sav res/GHA gui
cp opt/* mac/run/opt/
cp mac/opt/* mac/run/opt/
echo 'subsolveropt=1' >> mac/run/opt/nlpec.opt
printf 'tol 1e-10\nconstr_viol_tol 1e-10\n' > mac/run/opt/ipopt.opt
cp "$BRIDGE" reg/GHA/BaseBridge_GHA_GTAP_9.xlsx
cp "$BAU" res/GHA/GHA_BaU.gdx
# the simulation branch joins a folder and a file with a Windows backslash
perl -pi -e 's{%\\%}{%/%}g' inc/opt.inc
cp inc/shockFiles/*.inc reg/GHA/sim/
[ -f "$HERE/$SHOCK.inc" ] && cp "$HERE/$SHOCK.inc" reg/GHA/sim/
[ -f "reg/GHA/sim/$SHOCK.inc" ] || { echo "no shock file $SHOCK.inc"; exit 1; }

{ sed -e "s/@LASTYEAR@/$LASTYEAR/" -e "s/@SOLVETYPE@/MCP/" -e "s/@MCPSOLVER@/NLPEC/" \
      -e 's/^\$setglobal benchmarkCheck on/$setglobal benchmarkCheck off/' \
      -e 's/^\$setglobal task Baseline/$setglobal task Simulation/' \
      -e 's/^\$setglobal outputGDX off/$setglobal outputGDX on/' \
      -e "s/^\\\$setglobal shk_file none/\$setglobal shk_file $SHOCK/" \
      mac/gui_baseline_one_year.gms
  echo '$setglobal bauFile GHA_BaU'
  # each year starts from last year's result, the GUI's other choice: from the
  # baseline's values the first attempt of a large shock fails in most years
  echo '$setglobal startPoint LastYear'
  cat mac/gui_meta_items.gms; } > fromGuiToRun.gms
grep -q "^\$setglobal shk_file $SHOCK\$" fromGuiToRun.gms || { echo "shk_file not set"; exit 1; }

rc=0
/usr/bin/time -l gams run.gms reslim=600 optdir="$T/mac/run/opt" lo=3 \
    o="$T/mac/run/logs/run.lst" > "$OUT/run.log" 2> "$OUT/time.txt" || rc=$?
# the log without the licence's owner, address and codes, nor the user's folder
perl -ni -e 's{/Users/[^/]+/}{~/}g; print unless /Licensee:|\S+@\S+\.\w+|gamslice|^\s+[0-9a-f]{4,}(-[0-9a-f]{4,})+\s*$|node:\d+/' "$OUT/run.log"
grep -E "SOLVE SUMMARY|SOLVER STATUS|MODEL STATUS|^ *MODEL |EXECUTION TIME|\*\*\*\* " \
    "$T/mac/run/logs/run.lst" > "$OUT/solve_summary.txt" || true
[ $rc -eq 0 ] || { [ -n "${KEEP_LST:-}" ] && cp "$T/mac/run/logs/run.lst" "$OUT/"; tail -30 "$OUT/run.log"; exit $rc; }
cp "res/GHA/GHA_$SHOCK.gdx" mac/run/opt/nlpec.opt mac/run/opt/ipopt.opt "$OUT/"
