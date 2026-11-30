********************************************************************************
$ontext

   MANAGE-WB project, Ghana one-year tests (equilibria)

   GAMS file : vat_up.inc

   @purpose  : VAT up 2 points on every good and agent: the additive shifter tVatD0 (fixTaxesLambda fixes tVat of the produced goods; the free tVat of the other goods follow through e_tVat)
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
*    --- add 2 percentage points to the general additive VAT shifter (model.inc e_tVat)
*
     tVatD0.fx(ts(t)) = tVatD0.l(t-1) + 0.02;

  $$endif.decl
  $$if not errorfree $abort Compilation error after file: %system.fn%
  if ( execerror, abort "Run-Time error in file: %system.fn%, line: %system.incline%");
