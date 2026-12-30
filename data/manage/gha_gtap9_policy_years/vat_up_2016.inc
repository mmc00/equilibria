********************************************************************************
$ontext

   MANAGE-WB project, Ghana policy runs (equilibria)

   GAMS file : vat_up_2016.inc

   @purpose  : VAT rate up 2 percentage points from 2016 on (tVatD0, the shifter common to every good)
   @author   : equilibria (in the style of inc/shockFiles/none.inc)
   @date     : 29.12.26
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
*    --- 2 points on every VAT rate, from 2016 on
*
     tVatD0.fx(ts(t)) $ (years(t) ge 2016) = tVatD0.l(t0) + 0.02;

  $$endif.decl
  $$if not errorfree $abort Compilation error after file: %system.fn%
  if ( execerror, abort "Run-Time error in file: %system.fn%, line: %system.incline%");
