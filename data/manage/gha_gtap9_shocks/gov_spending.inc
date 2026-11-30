********************************************************************************
$ontext

   MANAGE-WB project, Ghana one-year tests (equilibria)

   GAMS file : gov_spending.inc

   @purpose  : Government consumption up 10 % in real terms: its real share of GDP fixed 10 % above last year's (e_rshrGDP then gives xfd(gov); e_rshrGDPGov drops out, rshrGDP.range = 0)
   @author   : equilibria (in the style of inc/shockFiles/none.inc)
   @date     : 29.11.26
   @since    :
   @refDoc   :
   @seeAlso  : inc/solve/iterloop.inc (fixTaxesLambda), inc/model.inc
   @calledBy : run.gms

$offtext
********************************************************************************

  $$iftheni.decl "%1"=="decl"

     $$iftheni.baseline "%task%"=="Baseline"

        $$setglobal modelVariant "test"

        Model cge_%modelVariant%
        /
           cge_
        /

     $$endif.baseline

  $$else.decl

*
*    --- the real GDP share of government consumption, fixed 10 % higher
*
     rshrGDP.fx(gov,ts(t)) = 1.1 * rshrGDP.l(gov,t-1);

  $$endif.decl
  $$if not errorfree $abort Compilation error after file: %system.fn%
  if ( execerror, abort "Run-Time error in file: %system.fn%, line: %system.incline%");
