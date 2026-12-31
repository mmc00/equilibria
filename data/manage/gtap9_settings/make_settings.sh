#!/usr/bin/env bash
# The settings of MANAGE that are the same for every country, and the demand parameters.
#
#   make_settings.sh <out-dir>     settings.gdx, cde.csv
#
# settings.gdx is manage/gams/dat/BridgeFile_GTAP_9_template.xlsx read as the program reads
# a bridge file. Two sheets its layout names are not in the workbook (they are added empty),
# and hohPar!D16 has a stray text. Needs GAMS and LibreOffice.
set -euo pipefail

OUT=$(mkdir -p "$1" && cd "$1" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
GAMS_SYSDIR=${GAMS_SYSDIR:-/Library/Frameworks/GAMS.framework/Versions/53/Resources}
export PATH="$GAMS_SYSDIR:$PATH"
PY="$GAMS_SYSDIR/GMSPython/bin/python3"

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cp -R "$HERE/../gams/mac" "$T/"
"$PY" - "$HERE/../gams/dat/BridgeFile_GTAP_9_template.xlsx" "$T/t.xlsx" "$T/mac" <<'P'
import sys

import openpyxl

sys.path.insert(0, sys.argv[3])
import gdxxrw

book = openpyxl.load_workbook(sys.argv[1])
there = {name.lower() for name in book.sheetnames}
for name in ("powerMix", "nutrients"):
    if name.lower() not in there:
        book.create_sheet(name)
book["hohPar"]["D16"].value = None
book.save(sys.argv[2])
gdxxrw.recalc(sys.argv[2])
P
cd "$T"
"$PY" mac/gdxxrw.py i=t.xlsx o=t.gdx dSetText=Yes index=Layout!B4 MaxDupeErrors=100
cp t.gdx "$OUT/settings.gdx"
"$PY" "$HERE/cde_table.py" "$HERE/../gams/gtapSamV6.gms" "$OUT/cde.csv"
