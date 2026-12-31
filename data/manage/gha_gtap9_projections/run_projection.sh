#!/usr/bin/env bash
# Run MANAGE-WB Ghana (task Baseline, no shock) with other projections of GDP and population.
#
#   run_projection.sh <projection> <last-year> <out-dir>
#
# gha_gtap9_years/run_years.sh with one change: <projection>.inc, from this folder, is
# read in inc/Base.inc right after the UN population, so it replaces p_GDPProj and
# p_popAge0 before anything is calibrated from them. The model is copied to a temporary
# folder; nothing in manage/gams changes. <out-dir> gets GHA_BaU.gdx, the log, the solve
# summary and the time.
set -euo pipefail

PROJECTION=$1
LASTYEAR=$2
OUT=$(mkdir -p "$3" && cd "$3" && pwd)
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
echo 'subsolveropt=1' >> mac/run/opt/nlpec.opt
printf 'tol 1e-10\nconstr_viol_tol 1e-10\n' > mac/run/opt/ipopt.opt
cp "$BRIDGE" reg/GHA/BaseBridge_GHA_GTAP_9.xlsx
cp inc/shockFiles/*.inc reg/GHA/sim/
cp "$HERE/$PROJECTION.inc" inc/ownProjection.inc
perl -pi -e "s{^(\s*option kill=unPop;.*)\$}{\$1\n  \\\$\\\$include 'inc/ownProjection.inc'}" inc/Base.inc
grep -q "ownProjection" inc/Base.inc || { echo "the projection was not included"; exit 1; }

{ sed -e "s/@LASTYEAR@/$LASTYEAR/" -e "s/@SOLVETYPE@/MCP/" -e "s/@MCPSOLVER@/NLPEC/" \
      -e 's/^\$setglobal benchmarkCheck on/$setglobal benchmarkCheck off/' \
      mac/gui_baseline_one_year.gms
  cat mac/gui_meta_items.gms; } > fromGuiToRun.gms

rc=0
/usr/bin/time -l gams run.gms reslim=600 optdir="$T/mac/run/opt" lo=3 \
    o="$T/mac/run/logs/run.lst" > "$OUT/run.log" 2> "$OUT/time.txt" || rc=$?
# the log without the licence's owner, address and codes, nor the user's folder
perl -ni -e 's{/Users/[^/]+/}{~/}g; print unless /Licensee:|\S+@\S+\.\w+|gamslice|^\s+[0-9a-f]{4,}(-[0-9a-f]{4,})+\s*$|node:\d+/' "$OUT/run.log"
grep -E "SOLVE SUMMARY|SOLVER STATUS|MODEL STATUS|^ *MODEL |EXECUTION TIME|\*\*\*\* " \
    "$T/mac/run/logs/run.lst" > "$OUT/solve_summary.txt" || true
[ $rc -eq 0 ] || { [ -n "${KEEP_LST:-}" ] && cp "$T/mac/run/logs/run.lst" "$OUT/"; tail -30 "$OUT/run.log"; exit $rc; }
cp res/GHA/GHA_BaU.gdx mac/run/opt/nlpec.opt mac/run/opt/ipopt.opt "$OUT/"
