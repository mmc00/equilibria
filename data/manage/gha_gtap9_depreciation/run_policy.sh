#!/usr/bin/env bash
# Run a policy (task Simulation, GDP free) on a baseline with another depreciation rate.
#
#   run_policy.sh <baseline.gdx> <shock> <last-year> <out-dir>
#
# gha_gtap9_policy_years/run_simulation.sh, unchanged, in a temporary folder where the
# recorded baseline is <baseline.gdx>. Two changes to how GAMS solves, none to the model or
# the shock, since at 6 % the usual way ends at other solutions of the same rows:
#
# - 2015 goes without IPOPT's row scaling. With it GAMS ends 2015 with electronics shut
#   down and real GDP 0.36 % under the baseline's, a year before the shock.
# - 2016 is solved first with no shock and then with the VAT in <steps> steps (STEPS, 20).
#   In one jump it ends at a point with negative output of electronics.
#
# Only for a shock that moves tVatD0 in 2016 (vat_up_2016).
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
python3 - "$W/gams/run.gms" "${STEPS:-20}" <<'EOF'
import sys

path, steps = sys.argv[1:]
text = open(path, encoding="latin-1").read()


def before(line, new):
    global text
    assert text.count(line) == 1, f"run.gms: {line.strip()} is not there once"
    text = text.replace(line, new + line)


before("  loop(tt $ ((years(tt) le %lastSimYear%)", f"""  set vatStep / s0*s{steps} /;
  parameter p_vatFull(*,*), p_vatLast(*,*), p_vatD0Full, p_vatD0Last, p_vatStep(*,*);
""")
line = "           cge_%modelVariant%.optFile = %optfile% ;\n"
before(line, """           if ( sameas(tt,"2015"),
              execute 'cp mac/run/opt/ipopt.opt mac/run/opt/ipopt.scaled';
              execute 'echo nlp_scaling_method none >> mac/run/opt/ipopt.opt';
           else
              execute 'cp mac/run/opt/ipopt.scaled mac/run/opt/ipopt.opt';
           );
""")
solve = "              solve cge_%modelVariant%  using mcp ;\n*             --- on demand, write the solution"
before(solve, f"""              if ( sameas(tt,"2016") and (iter.pos eq 1),
                 p_vatFull(i,n) = tVat.l(i,n,"2016");
                 p_vatLast(i,n) = tVat.l(i,n,"2015");
                 p_vatD0Full     = tVatD0.l("2016");
                 p_vatD0Last     = tVatD0.l("2015");
                 loop(vatStep $ (ord(vatStep) lt card(vatStep)),
                    tVatD0.fx("2016") = p_vatD0Last
                       + (ord(vatStep)-1)/{steps}*(p_vatD0Full - p_vatD0Last);
                    tVat.fx(i,n,"2016") $ (tVat.range(i,n,"2016") eq 0) = p_vatLast(i,n)
                       + (ord(vatStep)-1)/{steps}*(p_vatFull(i,n) - p_vatLast(i,n));
                    solve cge_%modelVariant%  using mcp ;
                    p_vatStep(vatStep,"modelstat") = cge_%modelVariant%.modelstat;
                    p_vatStep(vatStep,"suminfes")  = cge_%modelVariant%.suminfes;
                    p_vatStep(vatStep,"xs c-ele")  = xs.l("c-ele","2016");
                    display p_vatStep;
                 );
                 tVatD0.fx("2016") = p_vatD0Full;
                 tVat.fx(i,n,"2016") $ (tVat.range(i,n,"2016") eq 0) = p_vatFull(i,n);
              );
""")
open(path, "w", encoding="latin-1").write(text)
EOF
"$W/gha_gtap9_policy_years/run_simulation.sh" "$2" "$3" "$OUT"
