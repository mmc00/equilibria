#!/usr/bin/env bash
# The SAM of one region of GTAP 9 as MANAGE-WB first writes it, before its own changes.
#
#   run_raw_sam.sh <REGION> <out-dir>     <REGION>_raw_sam.gdx (parameter samFin)
#
# <REGION> is GTAP's code (CRI is Costa Rica). It runs manage/gams/gtapSamV6.gms in a
# temporary copy, stopped just before the program moves half of the capital income to the
# enterprises. By then the program has already dropped the smallest cells and moved up to
# 1 % of the factor costs of an activity to capital where it has almost none. No model is
# solved. Nothing in manage/gams changes.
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
mkdir -p "reg/$REG" sav res gui
cp mac/gui_prepare_gtap_sam.gms fromGuiToRun.gms
STOP='^\* --- move 50% of hhld capital earnings'
[ "$(grep -c "$STOP" gtapSamV6.gms)" = 1 ] || { echo "the place to stop is not there"; exit 1; }
sed "/$STOP/,\$d" gtapSamV6.gms > raw.gms
printf "  execute_unload 'raw.gdx', samFin;\n" >> raw.gms
gams raw.gms lo=3 o="$T/raw.lst" > "$T/raw.log" 2>&1 || { tail -20 "$T/raw.log"; grep -A3 '\*\*\*\*' "$T/raw.lst" | head -40; exit 1; }
cp raw.gdx "$OUT/${REG}_raw_sam.gdx"
