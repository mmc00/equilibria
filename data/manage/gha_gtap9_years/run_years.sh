#!/usr/bin/env bash
# Run MANAGE-WB Ghana (task Baseline, no shock) from 2015 to a last year.
#
#   run_years.sh <last-year> <out-dir>
#
# Step 5 of manage/gams/run_gha_one_year.sh with a later last year: base year
# 2014 calibrated, every year from 2015 to <last-year> solved in turn with NLPEC
# + IPOPT (mac/opt/nlpec.opt), from the recorded bridge file and shock file
# none.inc, with IPOPT at tol = constr_viol_tol = 1e-10 (NLPEC subsolveropt=1,
# ipopt.opt). From 2017 the government runs a surplus and stops borrowing, and
# the interest rate enters the model only through terms of size 1e-8: at IPOPT's
# default 1e-8 interest(2017) is loose by 3e-3. 1e-11 does not converge. The
# benchmark and balanced growth checks are not run. The model is copied to a
# temporary folder; nothing in manage/gams changes. <out-dir> gets GHA_BaU.gdx,
# the run's log, the solve summary of its listing and the time.
set -euo pipefail

LASTYEAR=$1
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
echo 'subsolveropt=1' >> mac/run/opt/nlpec.opt
printf 'tol 1e-10\nconstr_viol_tol 1e-10\n' > mac/run/opt/ipopt.opt
cp "$BRIDGE" reg/GHA/BaseBridge_GHA_GTAP_9.xlsx
cp inc/shockFiles/*.inc reg/GHA/sim/

{ sed -e "s/@LASTYEAR@/$LASTYEAR/" -e "s/@SOLVETYPE@/MCP/" -e "s/@MCPSOLVER@/NLPEC/" \
      -e 's/^\$setglobal benchmarkCheck on/$setglobal benchmarkCheck off/' \
      mac/gui_baseline_one_year.gms
  cat mac/gui_meta_items.gms; } > fromGuiToRun.gms

rc=0
/usr/bin/time -l gams run.gms reslim=600 optdir="$T/mac/run/opt" lo=3 \
    o="$T/mac/run/logs/run.lst" > "$OUT/run.log" 2> "$OUT/time.txt" || rc=$?
grep -E "SOLVE SUMMARY|SOLVER STATUS|MODEL STATUS|^ *MODEL |EXECUTION TIME|\*\*\*\* " \
    "$T/mac/run/logs/run.lst" > "$OUT/solve_summary.txt" || true
[ $rc -eq 0 ] || { tail -30 "$OUT/run.log"; exit $rc; }
cp res/GHA/GHA_BaU.gdx mac/run/opt/nlpec.opt mac/run/opt/ipopt.opt "$OUT/"
