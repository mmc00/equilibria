********************************************************************************
$ontext

   MANAGE-WB project, Ghana one-year tests (equilibria)

   GAMS file : agri_labour.inc

   @purpose  : Labour productivity up 2 % in agriculture: the sector-group shifter chixFacAgr(agri, labour) of e_lambdaXfac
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
*    --- every labour type 2 % more productive in the activities of the group agri
*
     chixFacAgr.fx("agri",l,ts(t)) = 1.02 * chixFacAgr.l("agri",l,t-1);

  $$endif.decl
  $$if not errorfree $abort Compilation error after file: %system.fn%
  if ( execerror, abort "Run-Time error in file: %system.fn%, line: %system.incline%");
