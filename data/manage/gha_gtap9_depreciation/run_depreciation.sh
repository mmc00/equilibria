#!/usr/bin/env bash
# Run MANAGE-WB Ghana (task Baseline, no shock) with another depreciation rate.
#
#   run_depreciation.sh <file> <last-year> <out-dir>
#
# gha_gtap9_projections/run_projection.sh, unchanged, in a temporary folder. rate_6.inc is
# read where that script reads a projection (inc/Base.inc, before the calibration);
# rate_path.inc, which fixes deprA by year, right after inc/cal/inical.inc fixes it.
set -euo pipefail

FILE=$1
OUT=$(mkdir -p "$3" && cd "$3" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$(cd "$HERE/.." && pwd)
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
mkdir -p "$W/gha_gtap9_projections"
cp -R "$DATA/gams" "$DATA/gha_gtap9" "$W/"
cp "$DATA/gha_gtap9_projections/run_projection.sh" "$W/gha_gtap9_projections/"
if grep -q "deprA.fx" "$HERE/$FILE.inc"; then
  cp "$HERE/$FILE.inc" "$W/gams/inc/cal/ownDepreciation.inc"
  echo "* nothing: see inc/cal/ownDepreciation.inc" > "$W/gha_gtap9_projections/$FILE.inc"
  INICAL="$W/gams/inc/cal/inical.inc"
  perl -pi -e 's{^(\s*deprA\.fx\(a,ttCal\) \$ \(actPar.*)$}{$1\n     \$\$include '"'inc/cal/ownDepreciation.inc'"'}' "$INICAL"
  grep -q "ownDepreciation" "$INICAL" || { echo "the rate was not included"; exit 1; }
else
  cp "$HERE/$FILE.inc" "$W/gha_gtap9_projections/"
fi
"$W/gha_gtap9_projections/run_projection.sh" "$FILE" "$2" "$OUT"
