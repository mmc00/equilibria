********************************************************************************
$ontext

   MANAGE-WB project, Ghana one-year tests (equilibria)

   GAMS file : oil_price.inc

   @purpose  : World price of oil up 30 %: the world import and export prices of c-oil (pwmROW, pweROW, read by e_pwm and e_pwe)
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
*    --- oil 30 % dearer on the world market, imports and exports
*
     pwmROW.fx(iImp,ts(t)) $ sameas(iImp,"c-oil") = 1.3 * pwmROW.l(iImp,t-1);
     pweROW.fx(iExp,ts(t)) $ sameas(iExp,"c-oil") = 1.3 * pweROW.l(iExp,t-1);

  $$endif.decl
  $$if not errorfree $abort Compilation error after file: %system.fn%
  if ( execerror, abort "Run-Time error in file: %system.fn%, line: %system.incline%");
