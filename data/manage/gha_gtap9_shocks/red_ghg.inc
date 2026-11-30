********************************************************************************
$ontext

   MANAGE-WB project

   GAMS file : RED_GHG.INC

   @purpose  : upstream's inc/shockFiles/redGhg.inc for one solved year
               (equilibria, 29.11.26): GHG emissions fixed %redGHG% (default
               0.1) below last year's, the emission tax shifter tEmiD0 free.
               The only change is the target line: upstream's
               p_ghgs(t)*(1 - %redGHG%*t.pos/(card(t)-2)) divides by zero
               when t holds two years (card(t) = 2), and p_ghgs, stored in the
               declaration part, is not a solved level in a Baseline task.
   @author   :
   @date     : 14.08.23
   @since    :
   @refDoc   :
   @seeAlso  : inc/shockFiles/redGhg.inc
   @calledBy :

$offtext
********************************************************************************
$iftheni.decl "%1"=="decl"

*
*  --- Change pairing of model such that emiGHG can define tEmi
*

   model cge_redGHG
   /
      cge_
    -  e_emighg
       e_emighg
   /
   ;

   $$setglobal modelVariant redGHG

*
*  --- store GHG emissions from baseline
*
   parameter p_ghgs(t);
   p_ghgs(t) = emiGHG.l("GHGs",t);



$else.decl

   $$ifi not setglobal redGHG $setglobal redGHG 0.1


   emiGHG.fx("GHGs",ts(t)) = emiGHG.l("GHGs",t-1) * (1 - %redGHG%);
   tEmiD0.lo(ts(t)) = -inf;
   tEmiD0.up(ts(t)) = +inf;
   tEmiD0.l(%tt%)   = tEmiD0.l(%tt1%);
   tEmiD0.l(ts(t)) $ (Not tEmiD0.l(t-1)) = 0.01;

   tEmi.l(emiFlag(em,aa),ts(t)) $ (not tEmi.l(em,aa,t))
     = (tEmi0.l(em,aa,t) + (tEmiD0.l(t) + tEmiD1.l(em,t) + tEmiD2.l(aa,t)))
                             * tEmiM0.l(t) * tEmiM1.l(em,t) * tEmiM2.l(aa,t);

   rtEmi.l(emiFlag(em,aa),ts(t)) $ (not rtEmi.l(em,aa,t)) = tEmi.l(em,aa,t)/pgdpmp.l(t);

   ygEmi.l(aa,ts(t)) $ (not ygEmi.l(aa,t))
    = sum((em,emSrc) $ (emiFlag(em,aa) $ p_rhoEmi(em,emSrc,aa)),
                                tEmi.l(em,aa,t)*emical.l(t)*chiEmi.l(em,emSrc,aa,t)*p_rhoEmi(em,emSrc,aa)*p_phiEmi(em,emSrc,aa)*xa.l(emSrc,aa,t));

   ygEmiXP.l(a,ts(t)) $ (not ygEmiXP.l(a,t))
    = sum(emiFlag(em,a) $ p_rhoEmiXP(em,a),tEmi.l(em,a,t)*p_phiEmiXP(em,a,t)*chiEmiXP.l(em,a,t)*p_rhoEmiXP(em,a)*xp.l(a,t));

   yg.l("Emi",ts(t))   $ (not yg.l("Emi",t))   = sum(aa,ygEmi.l(aa,t));
   yg.l("EmiXP",ts(t)) $ (not yg.l("EmiXp",t)) = sum(a,ygEmiXP.l(a,t));


$endif.decl
$if not errorfree $abort Compilation error after file: %system.fn%
if ( execerror, abort "Run-Time error in file: %system.fn%, line: %system.incline%");
