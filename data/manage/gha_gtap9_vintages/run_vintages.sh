#!/usr/bin/env bash
# Run MANAGE-WB Ghana with old and new capital (`vintages on`), 2015 to a last year.
#
#   run_vintages.sh baseline <last-year> <out-dir>                  GHA_BaU.gdx
#   run_vintages.sh policy   <last-year> <out-dir> <baseline.gdx> <shock>
#
# `baseline` is gha_gtap9_years/run_years.sh and `policy` is
# gha_gtap9_policy_years/run_simulation.sh, with three changes made in a temporary copy
# (nothing in manage/gams changes):
#
# - `vintages on`: the capital of last year stays in its activity, and only the new
#   capital moves (model.inc, e_trentKaps to e_rrat);
# - `updateOldVintage on`: last year's new capital joins the old one each year
#   (iterloop.inc:215-255). Upstream's own note calls the other choice "not correct"
#   (inical.inc:124-131);
# - IPOPT at tol = constr_viol_tol = 1e-9, not 1e-10: in an activity that shrinks the
#   new capital is zero, and NLPEC's rows stop at 1.2e-10 there. At 1e-8 every output
#   is the same to 2e-9.
#
# 2015 takes several attempts in GAMS; each later year solves at the first one.
set -euo pipefail

TASK=$1
LASTYEAR=$2
OUT=$(mkdir -p "$3" && cd "$3" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cp -R "$HERE/../gams" "$T/gams"
cp -R "$HERE/../gha_gtap9" "$T/gha_gtap9"
mkdir "$T/gha_gtap9_years" "$T/gha_gtap9_policy_years"
cp "$HERE"/../gha_gtap9_years/*.sh "$T/gha_gtap9_years/"
cp "$HERE"/../gha_gtap9_policy_years/*.inc "$HERE"/../gha_gtap9_policy_years/*.sh "$T/gha_gtap9_policy_years/"
GUI="$T/gams/mac/gui_baseline_one_year.gms"
perl -pi -e 's/^(\$setglobal (vintages|updateOldVintage)) off/$1 on/' "$GUI"
[ "$(grep -cE '^\$setglobal (vintages|updateOldVintage) on' "$GUI")" = 2 ] || { echo "vintages not set"; exit 1; }
perl -pi -e 's/(constr_viol_tol|tol) 1e-10/$1 1e-9/g' "$T"/gha_gtap9_*years/*.sh

case $TASK in
baseline)
  "$T/gha_gtap9_years/run_years.sh" "$LASTYEAR" "$OUT"
  # the log without the licence's owner, address and codes, nor the user's folder
  perl -ni -e 's{/Users/[^/]+/}{~/}g; print unless /Licensee:|\S+@\S+\.\w+|gamslice|^\s+[0-9a-f]{4,}(-[0-9a-f]{4,})+\s*$|node:\d+/' "$OUT/run.log"
  ;;
policy)
  BAU="$T/gha_gtap9_years/gams_mcp_baseline_y2030_nlpec-ipopt"
  mkdir -p "$BAU"
  cp "$4" "$BAU/GHA_BaU.gdx"
  # 2015, before the shock, starts from the baseline's solution, which is its own: from
  # 2014's levels GAMS does not solve it with two capitals. The later years start from
  # last year's, as in run_simulation.sh, and each solves at the first attempt.
  python3 - "$T/gams/inc/solve/iterloop.inc" <<'EOF'
import sys

path = sys.argv[1]
text = open(path, encoding="latin-1").read()
line = """        $$ifi not "%startPoint%"=="Baseline" $$include 'inc/solve/resLastYear.inc'\n"""
assert text.count(line) == 1, "iterloop.inc: the start from last year is not there once"
new = "        if (years(tt) gt 2015,\n" + line + "        );\n"
open(path, "w", encoding="latin-1").write(text.replace(line, new))
EOF
  "$T/gha_gtap9_policy_years/run_simulation.sh" "$5" "$LASTYEAR" "$OUT"
  ;;
*)
  sed -n '2,6p' "$0"
  exit 2
  ;;
esac
