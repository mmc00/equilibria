********************************************************************************
$ontext

   MANAGE-WB project, Ghana policy runs (equilibria)

   GAMS file : agri_labour_2016.inc

   @purpose  : Labour 2 % more productive in agriculture from 2016 on (chixFacAgr(agri, labour))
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
*    --- every labour type 2 % more productive in the group agri, from 2016 on
*
     chixFacAgr.fx("agri",l,ts(t)) $ (years(t) ge 2016) = 1.02 * chixFacAgr.l("agri",l,t0);

  $$endif.decl
  $$if not errorfree $abort Compilation error after file: %system.fn%
  if ( execerror, abort "Run-Time error in file: %system.fn%, line: %system.incline%");
