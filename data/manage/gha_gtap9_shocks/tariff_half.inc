********************************************************************************
$ontext

   MANAGE-WB project, Ghana one-year tests (equilibria)

   GAMS file : tariff_half.inc

   @purpose  : Import tariffs down 50 % on every imported good: the multiplicative shifter tImpM0 (fixTaxesLambda then fixes tImp = (tImp0 + tImpD0 + tImpD1) * tImpM0 * tImpM1)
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
*    --- halve the general multiplier of the import tax (model.inc e_tImp)
*
     tImpM0.fx(ts(t)) = 0.5 * tImpM0.l(t-1);

  $$endif.decl
  $$if not errorfree $abort Compilation error after file: %system.fn%
  if ( execerror, abort "Run-Time error in file: %system.fn%, line: %system.incline%");
