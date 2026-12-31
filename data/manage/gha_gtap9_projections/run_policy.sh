#!/usr/bin/env bash
# Run a policy (task Simulation, GDP free) on a baseline with other projections.
#
#   run_policy.sh <baseline.gdx> <shock> <last-year> <out-dir>
#
# gha_gtap9_policy_years/run_simulation.sh, unchanged, in a temporary folder where the
# recorded baseline is <baseline.gdx>, the GHA_BaU.gdx run_projection.sh left.
set -euo pipefail

BAU=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
OUT=$(mkdir -p "$4" && cd "$4" && pwd)
DATA=$(cd "$(dirname "$0")/.." && pwd)
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
RUN="$W/gha_gtap9_years/gams_mcp_baseline_y2030_nlpec-ipopt"
mkdir -p "$RUN" "$W/gha_gtap9_policy_years"
cp "$BAU" "$RUN/GHA_BaU.gdx"
cp -R "$DATA/gams" "$DATA/gha_gtap9" "$W/"
cp "$DATA"/gha_gtap9_policy_years/*.inc "$DATA"/gha_gtap9_policy_years/run_simulation.sh "$W/gha_gtap9_policy_years/"
"$W/gha_gtap9_policy_years/run_simulation.sh" "$2" "$3" "$OUT"
