#!/usr/bin/env bash
# MANAGE-WB's SAM of one region of GTAP 9, before and after it is balanced.
#
#   run_sam_stages.sh <REGION> <out-dir>     <REGION>_pre.gdx, <REGION>_post.gdx (samFin)
#
# <REGION> is GTAP's code (COL is Colombia). It runs manage/gams/gtapSamV6.gms in a
# temporary copy that writes the two tables and stops after the balancing. IPOPT solves the
# balancing with its default tolerance; in some regions it stops short of the optimum.
# Nothing in manage/gams changes.
set -euo pipefail

REG=$1
OUT=$(mkdir -p "$2" && cd "$2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
GAMS_SYSDIR=${GAMS_SYSDIR:-/Library/Frameworks/GAMS.framework/Versions/53/Resources}
export PATH="$GAMS_SYSDIR:$PATH"

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cp -R "$HERE/../gams" "$T/gams"
cd "$T/gams"
sed -i '' "s/GHA/$REG/g" mac/*.gms
mkdir -p mac/run/opt "reg/$REG" sav res gui
cp opt/* mac/opt/* mac/run/opt/
cp mac/gui_prepare_gtap_sam.gms fromGuiToRun.gms
python3 - <<'P'
text = open("gtapSamV6.gms").read()
before = "*    HDP balancing rountine to remove small infeasibilities"
after = "* Construct MACRO SAM"
assert text.count(before) == 1 and text.count(after) == 1
i = text.rindex("* ----", 0, text.index(before))
j = text.rindex("*----", 0, text.index(after))
stages = text[:i] + "  execute_unload 'pre.gdx', samFin;\n" + text[i:j]
open("stages.gms", "w").write(stages + "  execute_unload 'post.gdx', samFin;\n")
P
gams stages.gms reslim=600 optdir="$T/gams/mac/run/opt" lo=3 o="$T/run.lst" > "$T/run.log" 2>&1 \
  || { tail -20 "$T/run.log"; exit 1; }
cp pre.gdx "$OUT/${REG}_pre.gdx"
cp post.gdx "$OUT/${REG}_post.gdx"
