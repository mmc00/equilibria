* -------------------------------------------------------------------------
*
*  Standard model diagnostics
*
*  Model preamble -- user options
*
* -------------------------------------------------------------------------

$setGlobal simType   CompStat
$setGlobal simName   COMP_ALTERTAX
$setGlobal baseName  9x10
$setGlobal inDir     .
$setGlobal outDir    .
$setGlobal utility   cde
$setGlobal savfFlag  capFix
$setGlobal ifCal       0
$setGlobal ifSUB       1
$if not setGlobal ifCSV $setGlobal ifCSV 1
$if not setGlobal ifCSVAppend $setGlobal ifCSVAppend 0

set
   t        "Time frame"   / base, check, shock /
   t0(t)    "Base year"    / base /
   ts(t)    "Time flag"
;
alias(t,tsim) ;

Parameter
   years(t)
   gap(t)
   FirstYear
;

years(t) = ord(t) ;
gap(t)   = 1 ;
loop(t0,
   FirstYear = years(t0) ;
) ;

ts(t) = no ;

scalar
   ifSUB       "Set to 1 to reduce model size"         / %ifSUB% /
   ifCal       "Set to 1 to calibrate dynamically"     / %ifCal% /
   $$iftheni "%simType%" == "CompStat"
      ifDyn       "Set to 1 to for a dynamic scenario"    / 0 /
   $$else
      ifDyn       "Set to 1 to for a dynamic scenario"    / 1 /
   $$endif
   ifDebug     "Set to 1 to debug calibration"         / 0 /
   inScale     "Scale for input data"                  / 1e-6 /
   xpScale     "Scale factor for output"               / 1 /
   ifCSV       "Flag for CSV file"                     / %ifCSV% /
   ifCSVAppend "Flag to append to existing CSV file"   / %ifCSVAppend% /
   ifMCP       "Set to 1 to solve using MCP"           / 0 /
;

*  CSV results go to this file

file
   csv      / "COMP.csv" /
   screen   / con /
;

if(ifCSV,
   if(ifCSVAppend,
      csv.ap = 1 ;
      put csv ;
   else
      csv.ap = 0 ;
      put csv ;
      put "Variable,Region,Sector,Qualifier,Year,Value" / ;
   ) ;
   csv.pc=5 ;
   csv.nd=9 ;
) ;

*  This file is optional--sometimes useful to debug model

file debug / "COMPDBG.csv" / ;
if(ifDebug,
   put debug ;
   put "Var,Region,Sector,Qual,Year,Value" / ;
   debug.pc=5 ;
   debug.nd=9 ;
) ;

* -------------------------------------------------------------------------
*
*  Retrieve GTAP sets, data and parameters
*
* -------------------------------------------------------------------------
* --------------------------------------------------------------------------------------------------
*
*     Read in the GTAP SETS
*
* --------------------------------------------------------------------------------------------------


* === Inlined SETS from in.gdx ===

Set acts '' /
   a_Rice,
   a_Crops,
   a_Livestock,
   a_FoodProc,
   a_Energy,
   a_Textiles,
   a_Chem,
   a_Manuf,
   a_ForestFish,
   a_Svces
/;

Set comm '' /
   c_Rice,
   c_Crops,
   c_Livestock,
   c_FoodProc,
   c_Energy,
   c_Textiles,
   c_Chem,
   c_Manuf,
   c_ForestFish,
   c_Svces
/;

Set reg '' /
   USA,
   EU_28,
   CHN,
   JPN,
   IND,
   SSA,
   ROW
/;

Set endw '' /
   Land,
   UnSkLab,
   SkLab,
   Capital,
   NatRes
/;

Set marg '' /
   c_Svces
/;

Set endwm '' /
   UnSkLab,
   SkLab,
   Capital
/;

Set endwf '' /
   NatRes
/;

Set endws '' /
   Land
/;

* [getData set decl stripped] sets
* [getData set decl stripped]    acts           "Activities"
* [getData set decl stripped]    comm           "Commodities"
* [getData set decl stripped]    marg(comm)     "Margin commodities"
* [getData set decl stripped]    reg            "Regions"
* [getData set decl stripped]    endw           "Endowments"
* [getData set decl stripped]    endwf(endw)    "Fixed factors"
* [getData set decl stripped]    endwm(endw)    "Mobile factors"
* [getData set decl stripped]    endws(endw)    "Sluggish factors"
* [getData set decl stripped] ;
* [stripped for NEOS inline] $gdxin "%inDir%/%BaseName%Sets.gdx"
* [stripped for NEOS inline] $load acts, comm, marg, reg, endw, endwf, endwm, endws
* [stripped for NEOS inline] $gdxin

*  CREATE THE SAM SETS

set stdlab "Standard SAM labels" /
   TRD               "Trade account"
   hhd               "Household"
   gov               "Government"
   inv               "Investment"
   deprY             "Depreciation"
   tmg               "Trade margins"
   itax              "Indirect tax"
   ptax              "Production tax"
   mtax              "Import tax"
   etax              "Export tax"
   vtax              "Taxes on factors of production"
   vsub              "Subsidies on factors of production"
   dtax              "Direct taxation"
   ctax              "Carbon tax"
   bop               "Balance of payments account"
   tot               "Total for row/column sums"
/ ;

set findem(stdlab) "Final demand accounts" /
   hhd               "Household"
   gov               "Government"
   inv               "Investment"
   tmg               "Trade margins"
/ ;

set is "SAM accounts for aggregated SAM" /

*  User-defined activities

   set.acts

*  User-defined commodities

   set.comm

*  User-defined factors

   set.endw

*  Standard SAM accounts

   set.stdlab

*  User-defined regions

   set.reg

/ ;

alias(is, js) ;

set aa(is) "Armington agents" /

   set.acts

   set.findem

/ ;

set a(aa) "Activities" /

   set.acts

/ ;

set i(is) "Commodities" /

   set.comm

/ ;
alias(i, j) ;

set r(is) "Regions" /

   set.reg

/ ;

alias(r,s) ; alias(r,d) ; alias(r,rp) ;

set fp(is)  "Factors of production" /

   set.endw

/ ;

set fnm(fp) "Non-mobile factors" ;
loop((fp,endwf)$sameas(fp,endwf),
   fnm(fp) = yes ;
) ;

set fm(fp) "Mobile factors" ;
fm(fp)$(not fnm(fp)) = yes ;


set fd(aa) "Domestic final demand agents" /

   set.findem

/ ;

set h(fd) "Households" /
   hhd               "Household"
/ ;

set gov(fd) "Government" /
   gov               "Government"
/ ;

set inv(fd) "Investment" /
   inv               "Investment"
/ ;

set fdc(fd) "Final demand accounts with CES expenditure function" /
   gov               "Government"
   inv               "Investment"
/ ;

set tmg(fd) "Domestic supply of trade margins services" /
   tmg               "Trade margins"
/ ;

alias(i0,i) ; alias(a0,a) ; alias(i,j) ; alias(j0,i0) ;

sets
   mapa0(a,a0)
   mapi0(i,i0)
;

*  No aggregation needed for this version of the model--so map a0 to a and i0 to i

mapa0(a,a) = yes ;
mapi0(i,i) = yes ;

* --------------------------------------------------------------------------------------------------
*
*     Read in the GTAP database
*
* --------------------------------------------------------------------------------------------------

parameters
   VDFB(i0, a0, r)      "Firm purchases of domestic goods at basic prices"
   VDFP(i0, a0, r)      "Firm purchases of domestic goods at purchaser prices"
   VMFB(i0, a0, r)      "Firm purchases of imported goods at basic prices"
   VMFP(i0, a0, r)      "Firm purchases of domestic goods at purchaser prices"
   VDPB(i0, r)          "Private purchases of domestic goods at basic prices"
   VDPP(i0, r)          "Private purchases of domestic goods at purchaser prices"
   VMPB(i0, r)          "Private purchases of imported goods at basic prices"
   VMPP(i0, r)          "Private purchases of domestic goods at purchaser prices"
   VDGB(i0, r)          "Government purchases of domestic goods at basic prices"
   VDGP(i0, r)          "Government purchases of domestic goods at purchaser prices"
   VMGB(i0, r)          "Government purchases of imported goods at basic prices"
   VMGP(i0, r)          "Government purchases of domestic goods at purchaser prices"
   VDIB(i0, r)          "Investment purchases of domestic goods at basic prices"
   VDIP(i0, r)          "Investment purchases of domestic goods at purchaser prices"
   VMIB(i0, r)          "Investment purchases of imported goods at basic prices"
   VMIP(i0, r)          "Investment purchases of domestic goods at purchaser prices"

   EVFB(fp, a0, r)      "Primary factor purchases at basic prices"
   EVFP(fp, a0, r)      "Primary factor purchases at purchaser prices"
   EVOS(fp, a0, r)      "Factor remuneration after income tax"

   VXSB(i0, r, rp)      "Exports at basic prices"
   VFOB(i0, r, rp)      "Exports at FOB prices"
   VCIF(i0, r, rp)      "Import at CIF prices"
   VMSB(i0, r, rp)      "Imports at basic prices"

   VST(i0, r)           "Exports of trade and transport services"
   VTWR(i0, j0, r, rp)  "Margins by margin commodity"

   SAVE(r)              "Net saving, by region"
   VDEP(r)              "Capital depreciation"
   VKB(r)               "Capital stock"
   POP0(r)              "Population"

   MAKS(i0,a0,r)        "Make matrix at supply prices"
   MAKB(i0,a0,r)        "Make matrix at basic prices (incl taxes)"
   PTAX(i0,a0,r)        "Output taxes"

   fbep(fp, a0, r)      "Factor subsidies"
   ftrv(fp, a0, r)      "Tax on factor use"
   tvom(a0,r)           "Value of output"
   check(a0,r)          "Check"
;

* Load the GTAP data at compile time so NEOS remote execution does not need
* access to the local GDX files during the execution phase.
* [stripped for NEOS inline] $gdxin "%inDir%/%BaseName%Dat.gdx"
* [stripped for NEOS inline] $load vdfb vdfp vmfb vmfp
* [stripped for NEOS inline] $load vdpb vdpp vmpb vmpp
* [stripped for NEOS inline] $load vdgb vdgp vmgb vmgp
* [stripped for NEOS inline] $load vdib vdip vmib vmip
* [stripped for NEOS inline] $load evfb evfp evos
* [stripped for NEOS inline] $load vxsb vfob vcif vmsb
* [stripped for NEOS inline] $load vst vtwr
* [stripped for NEOS inline] $load save vdep vkb pop0=pop
* [stripped for NEOS inline] $load maks makb
* [stripped for NEOS inline] $gdxin

*  !!!! MAY WANT TO FIX THIS AT SOME STAGE--THERE IS INCONSISTENCY IN THE
*        HANDLING OF FBEP and FTRV

fbep(fp,a0,r) = 0 ;

* === Inlined PARAMETER data from in.gdx ===
$onImplicitAssign
* vdfb data (700 cells)
vdfb('c_Rice','a_Rice','USA') = 292.2885132 ;
vdfb('c_Rice','a_Rice','EU_28') = 567.3878784 ;
vdfb('c_Rice','a_Rice','CHN') = 76866.23438 ;
vdfb('c_Rice','a_Rice','JPN') = 14505.13965 ;
vdfb('c_Rice','a_Rice','IND') = 37692.11719 ;
vdfb('c_Rice','a_Rice','SSA') = 5252.109863 ;
vdfb('c_Rice','a_Rice','ROW') = 107726.8516 ;
vdfb('c_Rice','a_Crops','USA') = 76.68978882 ;
vdfb('c_Rice','a_Crops','EU_28') = 126.6454086 ;
vdfb('c_Rice','a_Crops','CHN') = 75.52577209 ;
vdfb('c_Rice','a_Crops','JPN') = 66.01173401 ;
vdfb('c_Rice','a_Crops','IND') = 3170.621582 ;
vdfb('c_Rice','a_Crops','SSA') = 25.16933441 ;
vdfb('c_Rice','a_Crops','ROW') = 1338.369019 ;
vdfb('c_Rice','a_Livestock','USA') = 342.7880859 ;
vdfb('c_Rice','a_Livestock','EU_28') = 36.36815262 ;
vdfb('c_Rice','a_Livestock','CHN') = 4458.755371 ;
vdfb('c_Rice','a_Livestock','JPN') = 162.9648285 ;
vdfb('c_Rice','a_Livestock','IND') = 964.6907959 ;
vdfb('c_Rice','a_Livestock','SSA') = 175.9086304 ;
vdfb('c_Rice','a_Livestock','ROW') = 6143.978027 ;
vdfb('c_Rice','a_FoodProc','USA') = 1805.21814 ;
vdfb('c_Rice','a_FoodProc','EU_28') = 336.1180115 ;
vdfb('c_Rice','a_FoodProc','CHN') = 49814.79688 ;
vdfb('c_Rice','a_FoodProc','JPN') = 3719.629883 ;
vdfb('c_Rice','a_FoodProc','IND') = 4003.263916 ;
vdfb('c_Rice','a_FoodProc','SSA') = 827.3120117 ;
vdfb('c_Rice','a_FoodProc','ROW') = 12066.60645 ;
vdfb('c_Rice','a_Energy','USA') = 0.4455732107 ;
vdfb('c_Rice','a_Energy','EU_28') = 0.8747429848 ;
vdfb('c_Rice','a_Energy','CHN') = 7.554928303 ;
vdfb('c_Rice','a_Energy','JPN') = 0.0297960639 ;
vdfb('c_Rice','a_Energy','IND') = 1.879052281 ;
vdfb('c_Rice','a_Energy','SSA') = 2.875500441 ;
vdfb('c_Rice','a_Energy','ROW') = 36.84682083 ;
vdfb('c_Rice','a_Textiles','USA') = 1.670624733 ;
vdfb('c_Rice','a_Textiles','EU_28') = 1.720892906 ;
vdfb('c_Rice','a_Textiles','CHN') = 828.5215454 ;
vdfb('c_Rice','a_Textiles','JPN') = 0.1342478693 ;
vdfb('c_Rice','a_Textiles','IND') = 1.77904284 ;
vdfb('c_Rice','a_Textiles','SSA') = 5.455565453 ;
vdfb('c_Rice','a_Textiles','ROW') = 1253.429077 ;
vdfb('c_Rice','a_Chem','USA') = 63.55884552 ;
vdfb('c_Rice','a_Chem','EU_28') = 5.597220421 ;
vdfb('c_Rice','a_Chem','CHN') = 5394.633301 ;
vdfb('c_Rice','a_Chem','JPN') = 12.6708746 ;
vdfb('c_Rice','a_Chem','IND') = 19.02449226 ;
vdfb('c_Rice','a_Chem','SSA') = 4.496202469 ;
vdfb('c_Rice','a_Chem','ROW') = 280.2645264 ;
vdfb('c_Rice','a_Manuf','USA') = 2.773168564 ;
vdfb('c_Rice','a_Manuf','EU_28') = 3.153908968 ;
vdfb('c_Rice','a_Manuf','CHN') = 2606.232178 ;
vdfb('c_Rice','a_Manuf','JPN') = 46.35593033 ;
vdfb('c_Rice','a_Manuf','IND') = 7.164240837 ;
vdfb('c_Rice','a_Manuf','SSA') = 11.68311119 ;
vdfb('c_Rice','a_Manuf','ROW') = 1003.295654 ;
vdfb('c_Rice','a_ForestFish','USA') = 3.157551765 ;
vdfb('c_Rice','a_ForestFish','EU_28') = 2.285855532 ;
vdfb('c_Rice','a_ForestFish','CHN') = 2706.348633 ;
vdfb('c_Rice','a_ForestFish','JPN') = 19.96076202 ;
vdfb('c_Rice','a_ForestFish','IND') = 0.5822063684 ;
vdfb('c_Rice','a_ForestFish','SSA') = 1.405894041 ;
vdfb('c_Rice','a_ForestFish','ROW') = 672.2296753 ;
vdfb('c_Rice','a_Svces','USA') = 366.9463501 ;
vdfb('c_Rice','a_Svces','EU_28') = 520.7178345 ;
vdfb('c_Rice','a_Svces','CHN') = 12814.48535 ;
vdfb('c_Rice','a_Svces','JPN') = 3741.307373 ;
vdfb('c_Rice','a_Svces','IND') = 2583.319336 ;
vdfb('c_Rice','a_Svces','SSA') = 271.2368469 ;
vdfb('c_Rice','a_Svces','ROW') = 13513.25098 ;
vdfb('c_Crops','a_Rice','USA') = 300.8160095 ;
vdfb('c_Crops','a_Rice','EU_28') = 8.727253914 ;
vdfb('c_Crops','a_Rice','CHN') = 675.5143433 ;
vdfb('c_Crops','a_Rice','JPN') = 10.65442181 ;
vdfb('c_Crops','a_Rice','IND') = 289.4609985 ;
vdfb('c_Crops','a_Rice','SSA') = 338.9735413 ;
vdfb('c_Crops','a_Rice','ROW') = 2455.237793 ;
vdfb('c_Crops','a_Crops','USA') = 2639.919678 ;
vdfb('c_Crops','a_Crops','EU_28') = 7127.531738 ;
vdfb('c_Crops','a_Crops','CHN') = 31299.55273 ;
vdfb('c_Crops','a_Crops','JPN') = 237.3291016 ;
vdfb('c_Crops','a_Crops','IND') = 3973.536621 ;
vdfb('c_Crops','a_Crops','SSA') = 11823.8916 ;
vdfb('c_Crops','a_Crops','ROW') = 56528.11719 ;
vdfb('c_Crops','a_Livestock','USA') = 25995.57812 ;
vdfb('c_Crops','a_Livestock','EU_28') = 11561.44043 ;
vdfb('c_Crops','a_Livestock','CHN') = 14550.08691 ;
vdfb('c_Crops','a_Livestock','JPN') = 806.9467163 ;
vdfb('c_Crops','a_Livestock','IND') = 13293.49805 ;
vdfb('c_Crops','a_Livestock','SSA') = 2279.341309 ;
vdfb('c_Crops','a_Livestock','ROW') = 46696.90625 ;
vdfb('c_Crops','a_FoodProc','USA') = 39531.48438 ;
vdfb('c_Crops','a_FoodProc','EU_28') = 39528.34766 ;
vdfb('c_Crops','a_FoodProc','CHN') = 143458.0312 ;
vdfb('c_Crops','a_FoodProc','JPN') = 3700.231689 ;
vdfb('c_Crops','a_FoodProc','IND') = 50480.96875 ;
vdfb('c_Crops','a_FoodProc','SSA') = 20295.30078 ;
vdfb('c_Crops','a_FoodProc','ROW') = 215203.5312 ;
vdfb('c_Crops','a_Energy','USA') = 7.170541763 ;
vdfb('c_Crops','a_Energy','EU_28') = 85.43943024 ;
vdfb('c_Crops','a_Energy','CHN') = 19.55747604 ;
vdfb('c_Crops','a_Energy','JPN') = 0.2172787338 ;
vdfb('c_Crops','a_Energy','IND') = 142.1192017 ;
vdfb('c_Crops','a_Energy','SSA') = 40.93271637 ;
vdfb('c_Crops','a_Energy','ROW') = 282.1653748 ;
vdfb('c_Crops','a_Textiles','USA') = 1359.349365 ;
vdfb('c_Crops','a_Textiles','EU_28') = 958.0917358 ;
vdfb('c_Crops','a_Textiles','CHN') = 20660.04688 ;
vdfb('c_Crops','a_Textiles','JPN') = 143.4247742 ;
vdfb('c_Crops','a_Textiles','IND') = 6775.747559 ;
vdfb('c_Crops','a_Textiles','SSA') = 2414.768066 ;
vdfb('c_Crops','a_Textiles','ROW') = 21774.28906 ;
vdfb('c_Crops','a_Chem','USA') = 1003.066406 ;
vdfb('c_Crops','a_Chem','EU_28') = 995.5765381 ;
vdfb('c_Crops','a_Chem','CHN') = 12434.48828 ;
vdfb('c_Crops','a_Chem','JPN') = 1393.635986 ;
vdfb('c_Crops','a_Chem','IND') = 2502.582031 ;
vdfb('c_Crops','a_Chem','SSA') = 628.6625977 ;
vdfb('c_Crops','a_Chem','ROW') = 9474.463867 ;
vdfb('c_Crops','a_Manuf','USA') = 63.8192215 ;
vdfb('c_Crops','a_Manuf','EU_28') = 209.9949799 ;
vdfb('c_Crops','a_Manuf','CHN') = 6541.430664 ;
vdfb('c_Crops','a_Manuf','JPN') = 35.54380035 ;
vdfb('c_Crops','a_Manuf','IND') = 301.0493469 ;
vdfb('c_Crops','a_Manuf','SSA') = 1970.80957 ;
vdfb('c_Crops','a_Manuf','ROW') = 2981.287354 ;
vdfb('c_Crops','a_ForestFish','USA') = 77.7889328 ;
vdfb('c_Crops','a_ForestFish','EU_28') = 288.4638062 ;
vdfb('c_Crops','a_ForestFish','CHN') = 1739.680298 ;
vdfb('c_Crops','a_ForestFish','JPN') = 0.4907241166 ;
vdfb('c_Crops','a_ForestFish','IND') = 9.728019714 ;
vdfb('c_Crops','a_ForestFish','SSA') = 127.9205627 ;
vdfb('c_Crops','a_ForestFish','ROW') = 2731.20459 ;
vdfb('c_Crops','a_Svces','USA') = 11882.17676 ;
vdfb('c_Crops','a_Svces','EU_28') = 7198.723633 ;
vdfb('c_Crops','a_Svces','CHN') = 18298.08984 ;
vdfb('c_Crops','a_Svces','JPN') = 2611.242676 ;
vdfb('c_Crops','a_Svces','IND') = 11297.08496 ;
vdfb('c_Crops','a_Svces','SSA') = 3093.57666 ;
vdfb('c_Crops','a_Svces','ROW') = 31391.62891 ;
vdfb('c_Livestock','a_Rice','USA') = 4.728960037 ;
vdfb('c_Livestock','a_Rice','EU_28') = 13.36960411 ;
vdfb('c_Livestock','a_Rice','CHN') = 5199.505371 ;
vdfb('c_Livestock','a_Rice','JPN') = 70.94426727 ;
vdfb('c_Livestock','a_Rice','IND') = 3340.032227 ;
vdfb('c_Livestock','a_Rice','SSA') = 199.9566193 ;
vdfb('c_Livestock','a_Rice','ROW') = 2268.892334 ;
vdfb('c_Livestock','a_Crops','USA') = 79.86090088 ;
vdfb('c_Livestock','a_Crops','EU_28') = 1029.756714 ;
vdfb('c_Livestock','a_Crops','CHN') = 129.1933441 ;
vdfb('c_Livestock','a_Crops','JPN') = 104.6061325 ;
vdfb('c_Livestock','a_Crops','IND') = 4637.63916 ;
vdfb('c_Livestock','a_Crops','SSA') = 197.9149933 ;
vdfb('c_Livestock','a_Crops','ROW') = 9879.623047 ;
vdfb('c_Livestock','a_Livestock','USA') = 6773.240723 ;
vdfb('c_Livestock','a_Livestock','EU_28') = 2443.734619 ;
vdfb('c_Livestock','a_Livestock','CHN') = 29926.14844 ;
vdfb('c_Livestock','a_Livestock','JPN') = 611.7484741 ;
vdfb('c_Livestock','a_Livestock','IND') = 231.3699951 ;
vdfb('c_Livestock','a_Livestock','SSA') = 1502.355591 ;
vdfb('c_Livestock','a_Livestock','ROW') = 49149.38281 ;
vdfb('c_Livestock','a_FoodProc','USA') = 137061.625 ;
vdfb('c_Livestock','a_FoodProc','EU_28') = 116913.5312 ;
vdfb('c_Livestock','a_FoodProc','CHN') = 119278.6328 ;
vdfb('c_Livestock','a_FoodProc','JPN') = 17200.31836 ;
vdfb('c_Livestock','a_FoodProc','IND') = 7360.515137 ;
vdfb('c_Livestock','a_FoodProc','SSA') = 27136 ;
vdfb('c_Livestock','a_FoodProc','ROW') = 275305.0938 ;
vdfb('c_Livestock','a_Energy','USA') = 0.7113274932 ;
vdfb('c_Livestock','a_Energy','EU_28') = 45.47330475 ;
vdfb('c_Livestock','a_Energy','CHN') = 0.5928348303 ;
vdfb('c_Livestock','a_Energy','JPN') = 0.2756047547 ;
vdfb('c_Livestock','a_Energy','IND') = 16.83882141 ;
vdfb('c_Livestock','a_Energy','SSA') = 0.3135378659 ;
vdfb('c_Livestock','a_Energy','ROW') = 132.5853729 ;
vdfb('c_Livestock','a_Textiles','USA') = 1313.348755 ;
vdfb('c_Livestock','a_Textiles','EU_28') = 286.6959839 ;
vdfb('c_Livestock','a_Textiles','CHN') = 20738.64258 ;
vdfb('c_Livestock','a_Textiles','JPN') = 14.97669983 ;
vdfb('c_Livestock','a_Textiles','IND') = 1996.465942 ;
vdfb('c_Livestock','a_Textiles','SSA') = 461.8130493 ;
vdfb('c_Livestock','a_Textiles','ROW') = 7501.43457 ;
vdfb('c_Livestock','a_Chem','USA') = 290.2884827 ;
vdfb('c_Livestock','a_Chem','EU_28') = 956.3598022 ;
vdfb('c_Livestock','a_Chem','CHN') = 21243.28125 ;
vdfb('c_Livestock','a_Chem','JPN') = 18.2219944 ;
vdfb('c_Livestock','a_Chem','IND') = 528.1022339 ;
vdfb('c_Livestock','a_Chem','SSA') = 92.13002014 ;
vdfb('c_Livestock','a_Chem','ROW') = 1771.656372 ;
vdfb('c_Livestock','a_Manuf','USA') = 31.29459381 ;
vdfb('c_Livestock','a_Manuf','EU_28') = 109.0655899 ;
vdfb('c_Livestock','a_Manuf','CHN') = 2787.245361 ;
vdfb('c_Livestock','a_Manuf','JPN') = 1.678846836 ;
vdfb('c_Livestock','a_Manuf','IND') = 104.0341721 ;
vdfb('c_Livestock','a_Manuf','SSA') = 100.8599319 ;
vdfb('c_Livestock','a_Manuf','ROW') = 2401.63501 ;
vdfb('c_Livestock','a_ForestFish','USA') = 252.353363 ;
vdfb('c_Livestock','a_ForestFish','EU_28') = 93.16812134 ;
vdfb('c_Livestock','a_ForestFish','CHN') = 146.2929077 ;
vdfb('c_Livestock','a_ForestFish','JPN') = 0.404030323 ;
vdfb('c_Livestock','a_ForestFish','IND') = 0.6762771606 ;
vdfb('c_Livestock','a_ForestFish','SSA') = 108.3445129 ;
vdfb('c_Livestock','a_ForestFish','ROW') = 564.539917 ;
vdfb('c_Livestock','a_Svces','USA') = 8172.75 ;
vdfb('c_Livestock','a_Svces','EU_28') = 5109.161133 ;
vdfb('c_Livestock','a_Svces','CHN') = 17576.52539 ;
vdfb('c_Livestock','a_Svces','JPN') = 1677.990112 ;
vdfb('c_Livestock','a_Svces','IND') = 8828.472656 ;
vdfb('c_Livestock','a_Svces','SSA') = 1893.961548 ;
vdfb('c_Livestock','a_Svces','ROW') = 24762.09375 ;
vdfb('c_FoodProc','a_Rice','USA') = 5.854002476 ;
vdfb('c_FoodProc','a_Rice','EU_28') = 24.10736084 ;
vdfb('c_FoodProc','a_Rice','CHN') = 1365.322021 ;
vdfb('c_FoodProc','a_Rice','JPN') = 2.258795261 ;
vdfb('c_FoodProc','a_Rice','IND') = 83.47133636 ;
vdfb('c_FoodProc','a_Rice','SSA') = 210.1673431 ;
vdfb('c_FoodProc','a_Rice','ROW') = 843.4428711 ;
vdfb('c_FoodProc','a_Crops','USA') = 2.976708889 ;
vdfb('c_FoodProc','a_Crops','EU_28') = 2191.626465 ;
vdfb('c_FoodProc','a_Crops','CHN') = 743.0042114 ;
vdfb('c_FoodProc','a_Crops','JPN') = 25.43164635 ;
vdfb('c_FoodProc','a_Crops','IND') = 108.0931931 ;
vdfb('c_FoodProc','a_Crops','SSA') = 1567.016479 ;
vdfb('c_FoodProc','a_Crops','ROW') = 4915.469238 ;
vdfb('c_FoodProc','a_Livestock','USA') = 43382.89453 ;
vdfb('c_FoodProc','a_Livestock','EU_28') = 33100.36719 ;
vdfb('c_FoodProc','a_Livestock','CHN') = 107221.6172 ;
vdfb('c_FoodProc','a_Livestock','JPN') = 7924.395996 ;
vdfb('c_FoodProc','a_Livestock','IND') = 1555.651123 ;
vdfb('c_FoodProc','a_Livestock','SSA') = 4226.769531 ;
vdfb('c_FoodProc','a_Livestock','ROW') = 72610.05469 ;
vdfb('c_FoodProc','a_FoodProc','USA') = 138389.9219 ;
vdfb('c_FoodProc','a_FoodProc','EU_28') = 238437.875 ;
vdfb('c_FoodProc','a_FoodProc','CHN') = 351970.2812 ;
vdfb('c_FoodProc','a_FoodProc','JPN') = 45215.12891 ;
vdfb('c_FoodProc','a_FoodProc','IND') = 21756.36914 ;
vdfb('c_FoodProc','a_FoodProc','SSA') = 27906.18555 ;
vdfb('c_FoodProc','a_FoodProc','ROW') = 360027.6562 ;
vdfb('c_FoodProc','a_Energy','USA') = 100.2252579 ;
vdfb('c_FoodProc','a_Energy','EU_28') = 739.2960205 ;
vdfb('c_FoodProc','a_Energy','CHN') = 3803.926514 ;
vdfb('c_FoodProc','a_Energy','JPN') = 2.578596115 ;
vdfb('c_FoodProc','a_Energy','IND') = 140.703064 ;
vdfb('c_FoodProc','a_Energy','SSA') = 43.86336136 ;
vdfb('c_FoodProc','a_Energy','ROW') = 1301.822144 ;
vdfb('c_FoodProc','a_Textiles','USA') = 1243.205078 ;
vdfb('c_FoodProc','a_Textiles','EU_28') = 2895.451416 ;
vdfb('c_FoodProc','a_Textiles','CHN') = 24867.34766 ;
vdfb('c_FoodProc','a_Textiles','JPN') = 134.5896606 ;
vdfb('c_FoodProc','a_Textiles','IND') = 182.0792236 ;
vdfb('c_FoodProc','a_Textiles','SSA') = 1093.017578 ;
vdfb('c_FoodProc','a_Textiles','ROW') = 7401.285645 ;
vdfb('c_FoodProc','a_Chem','USA') = 2910.55542 ;
vdfb('c_FoodProc','a_Chem','EU_28') = 13697.2373 ;
vdfb('c_FoodProc','a_Chem','CHN') = 49899.06641 ;
vdfb('c_FoodProc','a_Chem','JPN') = 1192.718506 ;
vdfb('c_FoodProc','a_Chem','IND') = 1805.918823 ;
vdfb('c_FoodProc','a_Chem','SSA') = 939.4396973 ;
vdfb('c_FoodProc','a_Chem','ROW') = 11701.79102 ;
vdfb('c_FoodProc','a_Manuf','USA') = 1531.356567 ;
vdfb('c_FoodProc','a_Manuf','EU_28') = 4123.101074 ;
vdfb('c_FoodProc','a_Manuf','CHN') = 33056.41797 ;
vdfb('c_FoodProc','a_Manuf','JPN') = 242.3697815 ;
vdfb('c_FoodProc','a_Manuf','IND') = 495.5348206 ;
vdfb('c_FoodProc','a_Manuf','SSA') = 901.9443359 ;
vdfb('c_FoodProc','a_Manuf','ROW') = 8764.493164 ;
vdfb('c_FoodProc','a_ForestFish','USA') = 926.4651489 ;
vdfb('c_FoodProc','a_ForestFish','EU_28') = 588.0108032 ;
vdfb('c_FoodProc','a_ForestFish','CHN') = 24817.25781 ;
vdfb('c_FoodProc','a_ForestFish','JPN') = 1014.611877 ;
vdfb('c_FoodProc','a_ForestFish','IND') = 55.58045197 ;
vdfb('c_FoodProc','a_ForestFish','SSA') = 353.0644531 ;
vdfb('c_FoodProc','a_ForestFish','ROW') = 8676.916016 ;
vdfb('c_FoodProc','a_Svces','USA') = 192517.4375 ;
vdfb('c_FoodProc','a_Svces','EU_28') = 195043.375 ;
vdfb('c_FoodProc','a_Svces','CHN') = 203744.75 ;
vdfb('c_FoodProc','a_Svces','JPN') = 48686.96484 ;
vdfb('c_FoodProc','a_Svces','IND') = 11460.51367 ;
vdfb('c_FoodProc','a_Svces','SSA') = 16255.74512 ;
vdfb('c_FoodProc','a_Svces','ROW') = 250107.0625 ;
vdfb('c_Energy','a_Rice','USA') = 310.0693359 ;
vdfb('c_Energy','a_Rice','EU_28') = 130.9814301 ;
vdfb('c_Energy','a_Rice','CHN') = 6050.533691 ;
vdfb('c_Energy','a_Rice','JPN') = 424.9840698 ;
vdfb('c_Energy','a_Rice','IND') = 7833.310547 ;
vdfb('c_Energy','a_Rice','SSA') = 25.2025032 ;
vdfb('c_Energy','a_Rice','ROW') = 3314.763672 ;
vdfb('c_Energy','a_Crops','USA') = 7978.555664 ;
vdfb('c_Energy','a_Crops','EU_28') = 10321.45801 ;
vdfb('c_Energy','a_Crops','CHN') = 10135.62402 ;
vdfb('c_Energy','a_Crops','JPN') = 639.6268311 ;
vdfb('c_Energy','a_Crops','IND') = 31814.89258 ;
vdfb('c_Energy','a_Crops','SSA') = 908.8668213 ;
vdfb('c_Energy','a_Crops','ROW') = 29865.2832 ;
vdfb('c_Energy','a_Livestock','USA') = 5322.669922 ;
vdfb('c_Energy','a_Livestock','EU_28') = 3529.270752 ;
vdfb('c_Energy','a_Livestock','CHN') = 2633.306885 ;
vdfb('c_Energy','a_Livestock','JPN') = 361.0883789 ;
vdfb('c_Energy','a_Livestock','IND') = 1130.660767 ;
vdfb('c_Energy','a_Livestock','SSA') = 647.5852661 ;
vdfb('c_Energy','a_Livestock','ROW') = 15409.29395 ;
vdfb('c_Energy','a_FoodProc','USA') = 13815.87695 ;
vdfb('c_Energy','a_FoodProc','EU_28') = 22811.71484 ;
vdfb('c_Energy','a_FoodProc','CHN') = 12144.07031 ;
vdfb('c_Energy','a_FoodProc','JPN') = 6894.222168 ;
vdfb('c_Energy','a_FoodProc','IND') = 5174.195312 ;
vdfb('c_Energy','a_FoodProc','SSA') = 1214.869629 ;
vdfb('c_Energy','a_FoodProc','ROW') = 37112.58203 ;
vdfb('c_Energy','a_Energy','USA') = 501829.9375 ;
vdfb('c_Energy','a_Energy','EU_28') = 209299.1562 ;
vdfb('c_Energy','a_Energy','CHN') = 510010.4688 ;
vdfb('c_Energy','a_Energy','JPN') = 79580.99219 ;
vdfb('c_Energy','a_Energy','IND') = 126928.5469 ;
vdfb('c_Energy','a_Energy','SSA') = 30808.73438 ;
vdfb('c_Energy','a_Energy','ROW') = 1290283 ;
vdfb('c_Energy','a_Textiles','USA') = 2977.297119 ;
vdfb('c_Energy','a_Textiles','EU_28') = 4810.757324 ;
vdfb('c_Energy','a_Textiles','CHN') = 21585.61914 ;
vdfb('c_Energy','a_Textiles','JPN') = 1755.322632 ;
vdfb('c_Energy','a_Textiles','IND') = 9920.833984 ;
vdfb('c_Energy','a_Textiles','SSA') = 463.6639709 ;
vdfb('c_Energy','a_Textiles','ROW') = 15875.49805 ;
vdfb('c_Energy','a_Chem','USA') = 61399.74219 ;
vdfb('c_Energy','a_Chem','EU_28') = 84256.14844 ;
vdfb('c_Energy','a_Chem','CHN') = 143153.2656 ;
vdfb('c_Energy','a_Chem','JPN') = 52388.81641 ;
vdfb('c_Energy','a_Chem','IND') = 33765.33594 ;
vdfb('c_Energy','a_Chem','SSA') = 4381.820312 ;
vdfb('c_Energy','a_Chem','ROW') = 252195.9219 ;
vdfb('c_Energy','a_Manuf','USA') = 79729.59375 ;
vdfb('c_Energy','a_Manuf','EU_28') = 113463.8672 ;
vdfb('c_Energy','a_Manuf','CHN') = 318664.6875 ;
vdfb('c_Energy','a_Manuf','JPN') = 59104.04297 ;
vdfb('c_Energy','a_Manuf','IND') = 77224.71875 ;
vdfb('c_Energy','a_Manuf','SSA') = 16327.9502 ;
vdfb('c_Energy','a_Manuf','ROW') = 312810 ;
vdfb('c_Energy','a_ForestFish','USA') = 1194.813721 ;
vdfb('c_Energy','a_ForestFish','EU_28') = 3289.570557 ;
vdfb('c_Energy','a_ForestFish','CHN') = 5852.246094 ;
vdfb('c_Energy','a_ForestFish','JPN') = 1616.042114 ;
vdfb('c_Energy','a_ForestFish','IND') = 3962.734375 ;
vdfb('c_Energy','a_ForestFish','SSA') = 411.0801086 ;
vdfb('c_Energy','a_ForestFish','ROW') = 12161.21289 ;
vdfb('c_Energy','a_Svces','USA') = 452420.2188 ;
vdfb('c_Energy','a_Svces','EU_28') = 350163.2812 ;
vdfb('c_Energy','a_Svces','CHN') = 218726.6719 ;
vdfb('c_Energy','a_Svces','JPN') = 155776.5312 ;
vdfb('c_Energy','a_Svces','IND') = 103612.3828 ;
vdfb('c_Energy','a_Svces','SSA') = 25745.52734 ;
vdfb('c_Energy','a_Svces','ROW') = 648652.3125 ;
vdfb('c_Textiles','a_Rice','USA') = 53.43867111 ;
vdfb('c_Textiles','a_Rice','EU_28') = 8.831037521 ;
vdfb('c_Textiles','a_Rice','CHN') = 723.3353882 ;
vdfb('c_Textiles','a_Rice','JPN') = 29.81669426 ;
vdfb('c_Textiles','a_Rice','IND') = 316.8033752 ;
vdfb('c_Textiles','a_Rice','SSA') = 28.38224411 ;
vdfb('c_Textiles','a_Rice','ROW') = 221.3174133 ;
vdfb('c_Textiles','a_Crops','USA') = 842.7904053 ;
vdfb('c_Textiles','a_Crops','EU_28') = 309.727478 ;
vdfb('c_Textiles','a_Crops','CHN') = 9.483551025 ;
vdfb('c_Textiles','a_Crops','JPN') = 23.17709541 ;
vdfb('c_Textiles','a_Crops','IND') = 204.6724548 ;
vdfb('c_Textiles','a_Crops','SSA') = 930.4001465 ;
vdfb('c_Textiles','a_Crops','ROW') = 921.1367798 ;
vdfb('c_Textiles','a_Livestock','USA') = 333.8825989 ;
vdfb('c_Textiles','a_Livestock','EU_28') = 127.9321289 ;
vdfb('c_Textiles','a_Livestock','CHN') = 47.29778671 ;
vdfb('c_Textiles','a_Livestock','JPN') = 7.092543602 ;
vdfb('c_Textiles','a_Livestock','IND') = 587.4588623 ;
vdfb('c_Textiles','a_Livestock','SSA') = 215.6893463 ;
vdfb('c_Textiles','a_Livestock','ROW') = 822.413208 ;
vdfb('c_Textiles','a_FoodProc','USA') = 349.4089355 ;
vdfb('c_Textiles','a_FoodProc','EU_28') = 2067.343994 ;
vdfb('c_Textiles','a_FoodProc','CHN') = 2509.023193 ;
vdfb('c_Textiles','a_FoodProc','JPN') = 136.9400635 ;
vdfb('c_Textiles','a_FoodProc','IND') = 450.1760559 ;
vdfb('c_Textiles','a_FoodProc','SSA') = 274.9142151 ;
vdfb('c_Textiles','a_FoodProc','ROW') = 4095.760986 ;
vdfb('c_Textiles','a_Energy','USA') = 327.3066711 ;
vdfb('c_Textiles','a_Energy','EU_28') = 296.9715271 ;
vdfb('c_Textiles','a_Energy','CHN') = 1683.032104 ;
vdfb('c_Textiles','a_Energy','JPN') = 23.38340187 ;
vdfb('c_Textiles','a_Energy','IND') = 547.6710205 ;
vdfb('c_Textiles','a_Energy','SSA') = 831.9213867 ;
vdfb('c_Textiles','a_Energy','ROW') = 1897.579712 ;
vdfb('c_Textiles','a_Textiles','USA') = 84646.08594 ;
vdfb('c_Textiles','a_Textiles','EU_28') = 61314.24219 ;
vdfb('c_Textiles','a_Textiles','CHN') = 616551.3125 ;
vdfb('c_Textiles','a_Textiles','JPN') = 5913.094238 ;
vdfb('c_Textiles','a_Textiles','IND') = 37171.39062 ;
vdfb('c_Textiles','a_Textiles','SSA') = 5990.550781 ;
vdfb('c_Textiles','a_Textiles','ROW') = 176545.3438 ;
vdfb('c_Textiles','a_Chem','USA') = 5674.077637 ;
vdfb('c_Textiles','a_Chem','EU_28') = 5789.758789 ;
vdfb('c_Textiles','a_Chem','CHN') = 32511.49805 ;
vdfb('c_Textiles','a_Chem','JPN') = 518.1053467 ;
vdfb('c_Textiles','a_Chem','IND') = 2012.095215 ;
vdfb('c_Textiles','a_Chem','SSA') = 256.2044067 ;
vdfb('c_Textiles','a_Chem','ROW') = 8694.675781 ;
vdfb('c_Textiles','a_Manuf','USA') = 26001.17969 ;
vdfb('c_Textiles','a_Manuf','EU_28') = 17110.51758 ;
vdfb('c_Textiles','a_Manuf','CHN') = 70307.05469 ;
vdfb('c_Textiles','a_Manuf','JPN') = 2177.339355 ;
vdfb('c_Textiles','a_Manuf','IND') = 2667.728516 ;
vdfb('c_Textiles','a_Manuf','SSA') = 1880.280029 ;
vdfb('c_Textiles','a_Manuf','ROW') = 24119.7832 ;
vdfb('c_Textiles','a_ForestFish','USA') = 90.95812225 ;
vdfb('c_Textiles','a_ForestFish','EU_28') = 282.2761841 ;
vdfb('c_Textiles','a_ForestFish','CHN') = 84.31984711 ;
vdfb('c_Textiles','a_ForestFish','JPN') = 144.9447174 ;
vdfb('c_Textiles','a_ForestFish','IND') = 832.4395752 ;
vdfb('c_Textiles','a_ForestFish','SSA') = 320.9941711 ;
vdfb('c_Textiles','a_ForestFish','ROW') = 668.1965332 ;
vdfb('c_Textiles','a_Svces','USA') = 25298.25195 ;
vdfb('c_Textiles','a_Svces','EU_28') = 24017.05859 ;
vdfb('c_Textiles','a_Svces','CHN') = 75424.03125 ;
vdfb('c_Textiles','a_Svces','JPN') = 6133.576172 ;
vdfb('c_Textiles','a_Svces','IND') = 7399.290527 ;
vdfb('c_Textiles','a_Svces','SSA') = 5337.228027 ;
vdfb('c_Textiles','a_Svces','ROW') = 63031.22266 ;
vdfb('c_Chem','a_Rice','USA') = 473.9227295 ;
vdfb('c_Chem','a_Rice','EU_28') = 99.90959167 ;
vdfb('c_Chem','a_Rice','CHN') = 16640.17188 ;
vdfb('c_Chem','a_Rice','JPN') = 1225.10083 ;
vdfb('c_Chem','a_Rice','IND') = 2779.797607 ;
vdfb('c_Chem','a_Rice','SSA') = 109.350914 ;
vdfb('c_Chem','a_Rice','ROW') = 6531.661133 ;
vdfb('c_Chem','a_Crops','USA') = 13677.5957 ;
vdfb('c_Chem','a_Crops','EU_28') = 7320.460449 ;
vdfb('c_Chem','a_Crops','CHN') = 41171.52344 ;
vdfb('c_Chem','a_Crops','JPN') = 1712.472656 ;
vdfb('c_Chem','a_Crops','IND') = 4906.899414 ;
vdfb('c_Chem','a_Crops','SSA') = 2520.20752 ;
vdfb('c_Chem','a_Crops','ROW') = 43593.10547 ;
vdfb('c_Chem','a_Livestock','USA') = 2833.046631 ;
vdfb('c_Chem','a_Livestock','EU_28') = 1169.455688 ;
vdfb('c_Chem','a_Livestock','CHN') = 4338.897461 ;
vdfb('c_Chem','a_Livestock','JPN') = 368.7757263 ;
vdfb('c_Chem','a_Livestock','IND') = 142.2179565 ;
vdfb('c_Chem','a_Livestock','SSA') = 652.4050293 ;
vdfb('c_Chem','a_Livestock','ROW') = 9420.03125 ;
vdfb('c_Chem','a_FoodProc','USA') = 27378.12109 ;
vdfb('c_Chem','a_FoodProc','EU_28') = 21052.95508 ;
vdfb('c_Chem','a_FoodProc','CHN') = 28683.25977 ;
vdfb('c_Chem','a_FoodProc','JPN') = 8213.138672 ;
vdfb('c_Chem','a_FoodProc','IND') = 3327.746826 ;
vdfb('c_Chem','a_FoodProc','SSA') = 2261.928223 ;
vdfb('c_Chem','a_FoodProc','ROW') = 42447.93359 ;
vdfb('c_Chem','a_Energy','USA') = 10335.39746 ;
vdfb('c_Chem','a_Energy','EU_28') = 9434.246094 ;
vdfb('c_Chem','a_Energy','CHN') = 16061.34668 ;
vdfb('c_Chem','a_Energy','JPN') = 632.3620605 ;
vdfb('c_Chem','a_Energy','IND') = 6646.091797 ;
vdfb('c_Chem','a_Energy','SSA') = 2915.929932 ;
vdfb('c_Chem','a_Energy','ROW') = 26230.10938 ;
vdfb('c_Chem','a_Textiles','USA') = 29137.46875 ;
vdfb('c_Chem','a_Textiles','EU_28') = 16127.73633 ;
vdfb('c_Chem','a_Textiles','CHN') = 111253.2578 ;
vdfb('c_Chem','a_Textiles','JPN') = 3810.212891 ;
vdfb('c_Chem','a_Textiles','IND') = 8425.166992 ;
vdfb('c_Chem','a_Textiles','SSA') = 1556.999023 ;
vdfb('c_Chem','a_Textiles','ROW') = 32612.43945 ;
vdfb('c_Chem','a_Chem','USA') = 219150.4844 ;
vdfb('c_Chem','a_Chem','EU_28') = 182805.1562 ;
vdfb('c_Chem','a_Chem','CHN') = 887818.5625 ;
vdfb('c_Chem','a_Chem','JPN') = 120629.3203 ;
vdfb('c_Chem','a_Chem','IND') = 35473.95312 ;
vdfb('c_Chem','a_Chem','SSA') = 14551.61621 ;
vdfb('c_Chem','a_Chem','ROW') = 366633.5 ;
vdfb('c_Chem','a_Manuf','USA') = 177251.4062 ;
vdfb('c_Chem','a_Manuf','EU_28') = 139240.8594 ;
vdfb('c_Chem','a_Manuf','CHN') = 484261.9062 ;
vdfb('c_Chem','a_Manuf','JPN') = 65819.70312 ;
vdfb('c_Chem','a_Manuf','IND') = 17454.39062 ;
vdfb('c_Chem','a_Manuf','SSA') = 10376.07324 ;
vdfb('c_Chem','a_Manuf','ROW') = 209154.1406 ;
vdfb('c_Chem','a_ForestFish','USA') = 282.7877808 ;
vdfb('c_Chem','a_ForestFish','EU_28') = 633.8687134 ;
vdfb('c_Chem','a_ForestFish','CHN') = 4725.79834 ;
vdfb('c_Chem','a_ForestFish','JPN') = 412.7898254 ;
vdfb('c_Chem','a_ForestFish','IND') = 171.9178009 ;
vdfb('c_Chem','a_ForestFish','SSA') = 523.0706787 ;
vdfb('c_Chem','a_ForestFish','ROW') = 3887.556641 ;
vdfb('c_Chem','a_Svces','USA') = 212686.5938 ;
vdfb('c_Chem','a_Svces','EU_28') = 154612.2031 ;
vdfb('c_Chem','a_Svces','CHN') = 338004.6875 ;
vdfb('c_Chem','a_Svces','JPN') = 93428.875 ;
vdfb('c_Chem','a_Svces','IND') = 23701.12695 ;
vdfb('c_Chem','a_Svces','SSA') = 13317.04883 ;
vdfb('c_Chem','a_Svces','ROW') = 278544.0938 ;
vdfb('c_Manuf','a_Rice','USA') = 129.4553833 ;
vdfb('c_Manuf','a_Rice','EU_28') = 147.4501801 ;
vdfb('c_Manuf','a_Rice','CHN') = 6388.868164 ;
vdfb('c_Manuf','a_Rice','JPN') = 257.0978394 ;
vdfb('c_Manuf','a_Rice','IND') = 182.7481232 ;
vdfb('c_Manuf','a_Rice','SSA') = 90.15290833 ;
vdfb('c_Manuf','a_Rice','ROW') = 2002.179932 ;
vdfb('c_Manuf','a_Crops','USA') = 7301.956543 ;
vdfb('c_Manuf','a_Crops','EU_28') = 8639.506836 ;
vdfb('c_Manuf','a_Crops','CHN') = 2850.993896 ;
vdfb('c_Manuf','a_Crops','JPN') = 752.4216309 ;
vdfb('c_Manuf','a_Crops','IND') = 367.2746582 ;
vdfb('c_Manuf','a_Crops','SSA') = 2414.954346 ;
vdfb('c_Manuf','a_Crops','ROW') = 11075.1582 ;
vdfb('c_Manuf','a_Livestock','USA') = 2402.068359 ;
vdfb('c_Manuf','a_Livestock','EU_28') = 2163.125977 ;
vdfb('c_Manuf','a_Livestock','CHN') = 1683.873291 ;
vdfb('c_Manuf','a_Livestock','JPN') = 184.3467255 ;
vdfb('c_Manuf','a_Livestock','IND') = 81.83042145 ;
vdfb('c_Manuf','a_Livestock','SSA') = 505.2962646 ;
vdfb('c_Manuf','a_Livestock','ROW') = 5218.727051 ;
vdfb('c_Manuf','a_FoodProc','USA') = 66666.50781 ;
vdfb('c_Manuf','a_FoodProc','EU_28') = 55330.42188 ;
vdfb('c_Manuf','a_FoodProc','CHN') = 35832.19531 ;
vdfb('c_Manuf','a_FoodProc','JPN') = 11810.25781 ;
vdfb('c_Manuf','a_FoodProc','IND') = 3838.557861 ;
vdfb('c_Manuf','a_FoodProc','SSA') = 4583.263184 ;
vdfb('c_Manuf','a_FoodProc','ROW') = 70040.72656 ;
vdfb('c_Manuf','a_Energy','USA') = 23605.36719 ;
vdfb('c_Manuf','a_Energy','EU_28') = 34703.37109 ;
vdfb('c_Manuf','a_Energy','CHN') = 94827.00781 ;
vdfb('c_Manuf','a_Energy','JPN') = 1386.308594 ;
vdfb('c_Manuf','a_Energy','IND') = 13787.64062 ;
vdfb('c_Manuf','a_Energy','SSA') = 9804.966797 ;
vdfb('c_Manuf','a_Energy','ROW') = 129970.1484 ;
vdfb('c_Manuf','a_Textiles','USA') = 4806.580078 ;
vdfb('c_Manuf','a_Textiles','EU_28') = 13847.22852 ;
vdfb('c_Manuf','a_Textiles','CHN') = 24605.54492 ;
vdfb('c_Manuf','a_Textiles','JPN') = 689.3771973 ;
vdfb('c_Manuf','a_Textiles','IND') = 3342.520996 ;
vdfb('c_Manuf','a_Textiles','SSA') = 1629.775146 ;
vdfb('c_Manuf','a_Textiles','ROW') = 19070.80078 ;
vdfb('c_Manuf','a_Chem','USA') = 48779.45703 ;
vdfb('c_Manuf','a_Chem','EU_28') = 56110.68359 ;
vdfb('c_Manuf','a_Chem','CHN') = 110778.4062 ;
vdfb('c_Manuf','a_Chem','JPN') = 10849.25684 ;
vdfb('c_Manuf','a_Chem','IND') = 4462.647461 ;
vdfb('c_Manuf','a_Chem','SSA') = 2930.823975 ;
vdfb('c_Manuf','a_Chem','ROW') = 65672.94531 ;
vdfb('c_Manuf','a_Manuf','USA') = 1396362.125 ;
vdfb('c_Manuf','a_Manuf','EU_28') = 1329845 ;
vdfb('c_Manuf','a_Manuf','CHN') = 4410127.5 ;
vdfb('c_Manuf','a_Manuf','JPN') = 854354.875 ;
vdfb('c_Manuf','a_Manuf','IND') = 210240.3125 ;
vdfb('c_Manuf','a_Manuf','SSA') = 65764.6875 ;
vdfb('c_Manuf','a_Manuf','ROW') = 1747222.75 ;
vdfb('c_Manuf','a_ForestFish','USA') = 634.7861328 ;
vdfb('c_Manuf','a_ForestFish','EU_28') = 3429.848389 ;
vdfb('c_Manuf','a_ForestFish','CHN') = 5381.526855 ;
vdfb('c_Manuf','a_ForestFish','JPN') = 738.2850342 ;
vdfb('c_Manuf','a_ForestFish','IND') = 618.2758179 ;
vdfb('c_Manuf','a_ForestFish','SSA') = 973.3521729 ;
vdfb('c_Manuf','a_ForestFish','ROW') = 6693.142578 ;
vdfb('c_Manuf','a_Svces','USA') = 1053511.75 ;
vdfb('c_Manuf','a_Svces','EU_28') = 846127.0625 ;
vdfb('c_Manuf','a_Svces','CHN') = 1791282.25 ;
vdfb('c_Manuf','a_Svces','JPN') = 261310.6719 ;
vdfb('c_Manuf','a_Svces','IND') = 149663.6875 ;
vdfb('c_Manuf','a_Svces','SSA') = 69491.85938 ;
vdfb('c_Manuf','a_Svces','ROW') = 1365004 ;
vdfb('c_ForestFish','a_Rice','USA') = 0.3103349209 ;
vdfb('c_ForestFish','a_Rice','EU_28') = 10.80623055 ;
vdfb('c_ForestFish','a_Rice','CHN') = 24420.82227 ;
vdfb('c_ForestFish','a_Rice','JPN') = 1.95341742 ;
vdfb('c_ForestFish','a_Rice','IND') = 9.110060692 ;
vdfb('c_ForestFish','a_Rice','SSA') = 11.16265297 ;
vdfb('c_ForestFish','a_Rice','ROW') = 2128.899902 ;
vdfb('c_ForestFish','a_Crops','USA') = 2.255875587 ;
vdfb('c_ForestFish','a_Crops','EU_28') = 115.5032806 ;
vdfb('c_ForestFish','a_Crops','CHN') = 8.418801308 ;
vdfb('c_ForestFish','a_Crops','JPN') = 4.344643593 ;
vdfb('c_ForestFish','a_Crops','IND') = 18.17139626 ;
vdfb('c_ForestFish','a_Crops','SSA') = 471.0707092 ;
vdfb('c_ForestFish','a_Crops','ROW') = 1557.477295 ;
vdfb('c_ForestFish','a_Livestock','USA') = 26.8825531 ;
vdfb('c_ForestFish','a_Livestock','EU_28') = 101.96698 ;
vdfb('c_ForestFish','a_Livestock','CHN') = 111.0707016 ;
vdfb('c_ForestFish','a_Livestock','JPN') = 2.63446331 ;
vdfb('c_ForestFish','a_Livestock','IND') = 36.57608414 ;
vdfb('c_ForestFish','a_Livestock','SSA') = 476.977417 ;
vdfb('c_ForestFish','a_Livestock','ROW') = 2371.709961 ;
vdfb('c_ForestFish','a_FoodProc','USA') = 2530.135254 ;
vdfb('c_ForestFish','a_FoodProc','EU_28') = 4640.369629 ;
vdfb('c_ForestFish','a_FoodProc','CHN') = 35060.54688 ;
vdfb('c_ForestFish','a_FoodProc','JPN') = 7120.054688 ;
vdfb('c_ForestFish','a_FoodProc','IND') = 4597.536621 ;
vdfb('c_ForestFish','a_FoodProc','SSA') = 8890.208008 ;
vdfb('c_ForestFish','a_FoodProc','ROW') = 39067.98047 ;
vdfb('c_ForestFish','a_Energy','USA') = 25.4498539 ;
vdfb('c_ForestFish','a_Energy','EU_28') = 628.3071899 ;
vdfb('c_ForestFish','a_Energy','CHN') = 239.221344 ;
vdfb('c_ForestFish','a_Energy','JPN') = 1.080402255 ;
vdfb('c_ForestFish','a_Energy','IND') = 92.56628418 ;
vdfb('c_ForestFish','a_Energy','SSA') = 36.51715851 ;
vdfb('c_ForestFish','a_Energy','ROW') = 935.1795654 ;
vdfb('c_ForestFish','a_Textiles','USA') = 329.8198547 ;
vdfb('c_ForestFish','a_Textiles','EU_28') = 487.2909851 ;
vdfb('c_ForestFish','a_Textiles','CHN') = 989.1212158 ;
vdfb('c_ForestFish','a_Textiles','JPN') = 9.096567154 ;
vdfb('c_ForestFish','a_Textiles','IND') = 55.51906204 ;
vdfb('c_ForestFish','a_Textiles','SSA') = 145.3574524 ;
vdfb('c_ForestFish','a_Textiles','ROW') = 1299.250366 ;
vdfb('c_ForestFish','a_Chem','USA') = 248.2173004 ;
vdfb('c_ForestFish','a_Chem','EU_28') = 696.1509399 ;
vdfb('c_ForestFish','a_Chem','CHN') = 16601.12891 ;
vdfb('c_ForestFish','a_Chem','JPN') = 56.536129 ;
vdfb('c_ForestFish','a_Chem','IND') = 476.046936 ;
vdfb('c_ForestFish','a_Chem','SSA') = 351.1672974 ;
vdfb('c_ForestFish','a_Chem','ROW') = 2862.020264 ;
vdfb('c_ForestFish','a_Manuf','USA') = 20384.33984 ;
vdfb('c_ForestFish','a_Manuf','EU_28') = 23638.5625 ;
vdfb('c_ForestFish','a_Manuf','CHN') = 36153.41406 ;
vdfb('c_ForestFish','a_Manuf','JPN') = 2951.6875 ;
vdfb('c_ForestFish','a_Manuf','IND') = 8729.511719 ;
vdfb('c_ForestFish','a_Manuf','SSA') = 4460.51416 ;
vdfb('c_ForestFish','a_Manuf','ROW') = 50676.39453 ;
vdfb('c_ForestFish','a_ForestFish','USA') = 833.4505005 ;
vdfb('c_ForestFish','a_ForestFish','EU_28') = 10116.2168 ;
vdfb('c_ForestFish','a_ForestFish','CHN') = 12007.5459 ;
vdfb('c_ForestFish','a_ForestFish','JPN') = 991.6668091 ;
vdfb('c_ForestFish','a_ForestFish','IND') = 962.9075317 ;
vdfb('c_ForestFish','a_ForestFish','SSA') = 520.6682129 ;
vdfb('c_ForestFish','a_ForestFish','ROW') = 21619.57031 ;
vdfb('c_ForestFish','a_Svces','USA') = 2923.148438 ;
vdfb('c_ForestFish','a_Svces','EU_28') = 8025.897461 ;
vdfb('c_ForestFish','a_Svces','CHN') = 38925.55078 ;
vdfb('c_ForestFish','a_Svces','JPN') = 3165.393555 ;
vdfb('c_ForestFish','a_Svces','IND') = 10758.3916 ;
vdfb('c_ForestFish','a_Svces','SSA') = 4567.024902 ;
vdfb('c_ForestFish','a_Svces','ROW') = 29708.15234 ;
vdfb('c_Svces','a_Rice','USA') = 2006.36084 ;
vdfb('c_Svces','a_Rice','EU_28') = 1190.273438 ;
vdfb('c_Svces','a_Rice','CHN') = 43063.55859 ;
vdfb('c_Svces','a_Rice','JPN') = 6070.340332 ;
vdfb('c_Svces','a_Rice','IND') = 6847.987793 ;
vdfb('c_Svces','a_Rice','SSA') = 2300.647705 ;
vdfb('c_Svces','a_Rice','ROW') = 23546.65039 ;
vdfb('c_Svces','a_Crops','USA') = 49918.50391 ;
vdfb('c_Svces','a_Crops','EU_28') = 37114.28516 ;
vdfb('c_Svces','a_Crops','CHN') = 15859.54492 ;
vdfb('c_Svces','a_Crops','JPN') = 3678.799561 ;
vdfb('c_Svces','a_Crops','IND') = 8650.042969 ;
vdfb('c_Svces','a_Crops','SSA') = 25605.25391 ;
vdfb('c_Svces','a_Crops','ROW') = 83489.23438 ;
vdfb('c_Svces','a_Livestock','USA') = 46412.22656 ;
vdfb('c_Svces','a_Livestock','EU_28') = 17841.26172 ;
vdfb('c_Svces','a_Livestock','CHN') = 18919.71289 ;
vdfb('c_Svces','a_Livestock','JPN') = 5392.284668 ;
vdfb('c_Svces','a_Livestock','IND') = 11958.78516 ;
vdfb('c_Svces','a_Livestock','SSA') = 5442.01709 ;
vdfb('c_Svces','a_Livestock','ROW') = 54192.41797 ;
vdfb('c_Svces','a_FoodProc','USA') = 200828.7812 ;
vdfb('c_Svces','a_FoodProc','EU_28') = 325746 ;
vdfb('c_Svces','a_FoodProc','CHN') = 173563.5 ;
vdfb('c_Svces','a_FoodProc','JPN') = 54343.33594 ;
vdfb('c_Svces','a_FoodProc','IND') = 47598.86328 ;
vdfb('c_Svces','a_FoodProc','SSA') = 54182.98047 ;
vdfb('c_Svces','a_FoodProc','ROW') = 378875.7188 ;
vdfb('c_Svces','a_Energy','USA') = 233655.2969 ;
vdfb('c_Svces','a_Energy','EU_28') = 140294.7344 ;
vdfb('c_Svces','a_Energy','CHN') = 144137.5 ;
vdfb('c_Svces','a_Energy','JPN') = 71626.47656 ;
vdfb('c_Svces','a_Energy','IND') = 55008.75 ;
vdfb('c_Svces','a_Energy','SSA') = 34993.18359 ;
vdfb('c_Svces','a_Energy','ROW') = 464112.5938 ;
vdfb('c_Svces','a_Textiles','USA') = 56692.55078 ;
vdfb('c_Svces','a_Textiles','EU_28') = 89219.875 ;
vdfb('c_Svces','a_Textiles','CHN') = 166683.375 ;
vdfb('c_Svces','a_Textiles','JPN') = 7351.480469 ;
vdfb('c_Svces','a_Textiles','IND') = 43133.67188 ;
vdfb('c_Svces','a_Textiles','SSA') = 17649.99219 ;
vdfb('c_Svces','a_Textiles','ROW') = 122702.7656 ;
vdfb('c_Svces','a_Chem','USA') = 234508.4375 ;
vdfb('c_Svces','a_Chem','EU_28') = 283047.4375 ;
vdfb('c_Svces','a_Chem','CHN') = 269158.4688 ;
vdfb('c_Svces','a_Chem','JPN') = 82129.63281 ;
vdfb('c_Svces','a_Chem','IND') = 23410.61523 ;
vdfb('c_Svces','a_Chem','SSA') = 24243.94727 ;
vdfb('c_Svces','a_Chem','ROW') = 256399.9062 ;
vdfb('c_Svces','a_Manuf','USA') = 962668.9375 ;
vdfb('c_Svces','a_Manuf','EU_28') = 1138083.875 ;
vdfb('c_Svces','a_Manuf','CHN') = 1170782.75 ;
vdfb('c_Svces','a_Manuf','JPN') = 353197.6562 ;
vdfb('c_Svces','a_Manuf','IND') = 114309.4219 ;
vdfb('c_Svces','a_Manuf','SSA') = 95549.85156 ;
vdfb('c_Svces','a_Manuf','ROW') = 1076334 ;
vdfb('c_Svces','a_ForestFish','USA') = 12423.1377 ;
vdfb('c_Svces','a_ForestFish','EU_28') = 10908.16504 ;
vdfb('c_Svces','a_ForestFish','CHN') = 22381.59766 ;
vdfb('c_Svces','a_ForestFish','JPN') = 2615.595947 ;
vdfb('c_Svces','a_ForestFish','IND') = 3889.699951 ;
vdfb('c_Svces','a_ForestFish','SSA') = 8101.661133 ;
vdfb('c_Svces','a_ForestFish','ROW') = 33165.23438 ;
vdfb('c_Svces','a_Svces','USA') = 5598527.5 ;
vdfb('c_Svces','a_Svces','EU_28') = 7073943 ;
vdfb('c_Svces','a_Svces','CHN') = 2479411.75 ;
vdfb('c_Svces','a_Svces','JPN') = 1480931.75 ;
vdfb('c_Svces','a_Svces','IND') = 342274.0938 ;
vdfb('c_Svces','a_Svces','SSA') = 304258.0625 ;
vdfb('c_Svces','a_Svces','ROW') = 5825014.5 ;

* vdfp data (700 cells)
vdfp('c_Rice','a_Rice','USA') = 291.9767456 ;
vdfp('c_Rice','a_Rice','EU_28') = 558.6672363 ;
vdfp('c_Rice','a_Rice','CHN') = 77196.22656 ;
vdfp('c_Rice','a_Rice','JPN') = 14504.44629 ;
vdfp('c_Rice','a_Rice','IND') = 34313.68359 ;
vdfp('c_Rice','a_Rice','SSA') = 5253.839844 ;
vdfp('c_Rice','a_Rice','ROW') = 108225.7266 ;
vdfp('c_Rice','a_Crops','USA') = 73.77417755 ;
vdfp('c_Rice','a_Crops','EU_28') = 122.0181961 ;
vdfp('c_Rice','a_Crops','CHN') = 74.25598145 ;
vdfp('c_Rice','a_Crops','JPN') = 65.49721527 ;
vdfp('c_Rice','a_Crops','IND') = 2133.759277 ;
vdfp('c_Rice','a_Crops','SSA') = 25.62119293 ;
vdfp('c_Rice','a_Crops','ROW') = 1307.203125 ;
vdfp('c_Rice','a_Livestock','USA') = 335.1593933 ;
vdfp('c_Rice','a_Livestock','EU_28') = 34.50609589 ;
vdfp('c_Rice','a_Livestock','CHN') = 4393.645996 ;
vdfp('c_Rice','a_Livestock','JPN') = 161.7759247 ;
vdfp('c_Rice','a_Livestock','IND') = 905.0135498 ;
vdfp('c_Rice','a_Livestock','SSA') = 176.1978302 ;
vdfp('c_Rice','a_Livestock','ROW') = 6131.459473 ;
vdfp('c_Rice','a_FoodProc','USA') = 1809.901855 ;
vdfp('c_Rice','a_FoodProc','EU_28') = 335.100769 ;
vdfp('c_Rice','a_FoodProc','CHN') = 50616.48047 ;
vdfp('c_Rice','a_FoodProc','JPN') = 3719.629883 ;
vdfp('c_Rice','a_FoodProc','IND') = 3680.602051 ;
vdfp('c_Rice','a_FoodProc','SSA') = 831.7310791 ;
vdfp('c_Rice','a_FoodProc','ROW') = 12184.11328 ;
vdfp('c_Rice','a_Energy','USA') = 0.4455732107 ;
vdfp('c_Rice','a_Energy','EU_28') = 0.8793963194 ;
vdfp('c_Rice','a_Energy','CHN') = 7.554928303 ;
vdfp('c_Rice','a_Energy','JPN') = 0.0297960639 ;
vdfp('c_Rice','a_Energy','IND') = 1.879052281 ;
vdfp('c_Rice','a_Energy','SSA') = 2.855426788 ;
vdfp('c_Rice','a_Energy','ROW') = 37.30500031 ;
vdfp('c_Rice','a_Textiles','USA') = 1.670624733 ;
vdfp('c_Rice','a_Textiles','EU_28') = 1.711101055 ;
vdfp('c_Rice','a_Textiles','CHN') = 828.5215454 ;
vdfp('c_Rice','a_Textiles','JPN') = 0.1342478693 ;
vdfp('c_Rice','a_Textiles','IND') = 1.77904284 ;
vdfp('c_Rice','a_Textiles','SSA') = 5.670104504 ;
vdfp('c_Rice','a_Textiles','ROW') = 1256.159302 ;
vdfp('c_Rice','a_Chem','USA') = 63.56127548 ;
vdfp('c_Rice','a_Chem','EU_28') = 5.548582554 ;
vdfp('c_Rice','a_Chem','CHN') = 5403.250977 ;
vdfp('c_Rice','a_Chem','JPN') = 12.6708746 ;
vdfp('c_Rice','a_Chem','IND') = 18.16340828 ;
vdfp('c_Rice','a_Chem','SSA') = 4.686095238 ;
vdfp('c_Rice','a_Chem','ROW') = 281.4645996 ;
vdfp('c_Rice','a_Manuf','USA') = 2.773168564 ;
vdfp('c_Rice','a_Manuf','EU_28') = 3.153923512 ;
vdfp('c_Rice','a_Manuf','CHN') = 2606.232178 ;
vdfp('c_Rice','a_Manuf','JPN') = 46.35593033 ;
vdfp('c_Rice','a_Manuf','IND') = 7.164240837 ;
vdfp('c_Rice','a_Manuf','SSA') = 11.80586338 ;
vdfp('c_Rice','a_Manuf','ROW') = 1015.463745 ;
vdfp('c_Rice','a_ForestFish','USA') = 3.157551765 ;
vdfp('c_Rice','a_ForestFish','EU_28') = 2.300931454 ;
vdfp('c_Rice','a_ForestFish','CHN') = 2776.867676 ;
vdfp('c_Rice','a_ForestFish','JPN') = 19.96076202 ;
vdfp('c_Rice','a_ForestFish','IND') = 0.5822063684 ;
vdfp('c_Rice','a_ForestFish','SSA') = 1.422363877 ;
vdfp('c_Rice','a_ForestFish','ROW') = 674.2215576 ;
vdfp('c_Rice','a_Svces','USA') = 367.6573792 ;
vdfp('c_Rice','a_Svces','EU_28') = 526.064209 ;
vdfp('c_Rice','a_Svces','CHN') = 12902.05664 ;
vdfp('c_Rice','a_Svces','JPN') = 3741.307373 ;
vdfp('c_Rice','a_Svces','IND') = 2375.261963 ;
vdfp('c_Rice','a_Svces','SSA') = 275.3614197 ;
vdfp('c_Rice','a_Svces','ROW') = 13773.12305 ;
vdfp('c_Crops','a_Rice','USA') = 300.4851074 ;
vdfp('c_Crops','a_Rice','EU_28') = 8.63582325 ;
vdfp('c_Crops','a_Rice','CHN') = 675.3374634 ;
vdfp('c_Crops','a_Rice','JPN') = 10.65442181 ;
vdfp('c_Crops','a_Rice','IND') = 246.4373779 ;
vdfp('c_Crops','a_Rice','SSA') = 333.6904907 ;
vdfp('c_Crops','a_Rice','ROW') = 2396.63208 ;
vdfp('c_Crops','a_Crops','USA') = 2547.160889 ;
vdfp('c_Crops','a_Crops','EU_28') = 6906.77002 ;
vdfp('c_Crops','a_Crops','CHN') = 30817.20898 ;
vdfp('c_Crops','a_Crops','JPN') = 235.5108643 ;
vdfp('c_Crops','a_Crops','IND') = 2556.558105 ;
vdfp('c_Crops','a_Crops','SSA') = 11998.25098 ;
vdfp('c_Crops','a_Crops','ROW') = 55710.69141 ;
vdfp('c_Crops','a_Livestock','USA') = 25267.85156 ;
vdfp('c_Crops','a_Livestock','EU_28') = 11152.39551 ;
vdfp('c_Crops','a_Livestock','CHN') = 14339.11914 ;
vdfp('c_Crops','a_Livestock','JPN') = 801.1124878 ;
vdfp('c_Crops','a_Livestock','IND') = 12472.66602 ;
vdfp('c_Crops','a_Livestock','SSA') = 2260.359375 ;
vdfp('c_Crops','a_Livestock','ROW') = 46104.76562 ;
vdfp('c_Crops','a_FoodProc','USA') = 39593.10547 ;
vdfp('c_Crops','a_FoodProc','EU_28') = 38882.69922 ;
vdfp('c_Crops','a_FoodProc','CHN') = 143458.0312 ;
vdfp('c_Crops','a_FoodProc','JPN') = 3700.231689 ;
vdfp('c_Crops','a_FoodProc','IND') = 45603.40625 ;
vdfp('c_Crops','a_FoodProc','SSA') = 20513.24023 ;
vdfp('c_Crops','a_FoodProc','ROW') = 217364.9844 ;
vdfp('c_Crops','a_Energy','USA') = 7.170541763 ;
vdfp('c_Crops','a_Energy','EU_28') = 85.40763092 ;
vdfp('c_Crops','a_Energy','CHN') = 19.55747604 ;
vdfp('c_Crops','a_Energy','JPN') = 0.2172787338 ;
vdfp('c_Crops','a_Energy','IND') = 129.8418274 ;
vdfp('c_Crops','a_Energy','SSA') = 40.51412964 ;
vdfp('c_Crops','a_Energy','ROW') = 283.5348816 ;
vdfp('c_Crops','a_Textiles','USA') = 1361.234253 ;
vdfp('c_Crops','a_Textiles','EU_28') = 940.9467773 ;
vdfp('c_Crops','a_Textiles','CHN') = 20660.04688 ;
vdfp('c_Crops','a_Textiles','JPN') = 143.4247742 ;
vdfp('c_Crops','a_Textiles','IND') = 5606.455078 ;
vdfp('c_Crops','a_Textiles','SSA') = 2420.348145 ;
vdfp('c_Crops','a_Textiles','ROW') = 21803.77344 ;
vdfp('c_Crops','a_Chem','USA') = 1007.869202 ;
vdfp('c_Crops','a_Chem','EU_28') = 960.1329346 ;
vdfp('c_Crops','a_Chem','CHN') = 12434.48926 ;
vdfp('c_Crops','a_Chem','JPN') = 1393.635986 ;
vdfp('c_Crops','a_Chem','IND') = 2412.509766 ;
vdfp('c_Crops','a_Chem','SSA') = 626.201416 ;
vdfp('c_Crops','a_Chem','ROW') = 9727.52832 ;
vdfp('c_Crops','a_Manuf','USA') = 63.84934235 ;
vdfp('c_Crops','a_Manuf','EU_28') = 206.7278595 ;
vdfp('c_Crops','a_Manuf','CHN') = 6541.430176 ;
vdfp('c_Crops','a_Manuf','JPN') = 35.54380035 ;
vdfp('c_Crops','a_Manuf','IND') = 281.7954407 ;
vdfp('c_Crops','a_Manuf','SSA') = 1977.143799 ;
vdfp('c_Crops','a_Manuf','ROW') = 3015.918213 ;
vdfp('c_Crops','a_ForestFish','USA') = 77.92873383 ;
vdfp('c_Crops','a_ForestFish','EU_28') = 285.1023865 ;
vdfp('c_Crops','a_ForestFish','CHN') = 1739.680298 ;
vdfp('c_Crops','a_ForestFish','JPN') = 0.4907241166 ;
vdfp('c_Crops','a_ForestFish','IND') = 8.630234718 ;
vdfp('c_Crops','a_ForestFish','SSA') = 127.9792252 ;
vdfp('c_Crops','a_ForestFish','ROW') = 2747.17749 ;
vdfp('c_Crops','a_Svces','USA') = 11943.15723 ;
vdfp('c_Crops','a_Svces','EU_28') = 7203.857422 ;
vdfp('c_Crops','a_Svces','CHN') = 18298.08789 ;
vdfp('c_Crops','a_Svces','JPN') = 2611.242676 ;
vdfp('c_Crops','a_Svces','IND') = 10180.91113 ;
vdfp('c_Crops','a_Svces','SSA') = 3094.908936 ;
vdfp('c_Crops','a_Svces','ROW') = 31850.77539 ;
vdfp('c_Livestock','a_Rice','USA') = 4.728960037 ;
vdfp('c_Livestock','a_Rice','EU_28') = 13.18079281 ;
vdfp('c_Livestock','a_Rice','CHN') = 5198.823242 ;
vdfp('c_Livestock','a_Rice','JPN') = 70.48983002 ;
vdfp('c_Livestock','a_Rice','IND') = 2386.465088 ;
vdfp('c_Livestock','a_Rice','SSA') = 199.9690247 ;
vdfp('c_Livestock','a_Rice','ROW') = 2256.912598 ;
vdfp('c_Livestock','a_Crops','USA') = 77.18527985 ;
vdfp('c_Livestock','a_Crops','EU_28') = 1005.910095 ;
vdfp('c_Livestock','a_Crops','CHN') = 126.7454987 ;
vdfp('c_Livestock','a_Crops','JPN') = 103.8208694 ;
vdfp('c_Livestock','a_Crops','IND') = 3044.580566 ;
vdfp('c_Livestock','a_Crops','SSA') = 197.9541473 ;
vdfp('c_Livestock','a_Crops','ROW') = 9809.498047 ;
vdfp('c_Livestock','a_Livestock','USA') = 6590.328613 ;
vdfp('c_Livestock','a_Livestock','EU_28') = 2361.129883 ;
vdfp('c_Livestock','a_Livestock','CHN') = 29498.43164 ;
vdfp('c_Livestock','a_Livestock','JPN') = 607.2851562 ;
vdfp('c_Livestock','a_Livestock','IND') = 217.2377319 ;
vdfp('c_Livestock','a_Livestock','SSA') = 1515.715698 ;
vdfp('c_Livestock','a_Livestock','ROW') = 48689.33594 ;
vdfp('c_Livestock','a_FoodProc','USA') = 137083.0938 ;
vdfp('c_Livestock','a_FoodProc','EU_28') = 114779.7422 ;
vdfp('c_Livestock','a_FoodProc','CHN') = 119395.7344 ;
vdfp('c_Livestock','a_FoodProc','JPN') = 17200.31836 ;
vdfp('c_Livestock','a_FoodProc','IND') = 7387.532715 ;
vdfp('c_Livestock','a_FoodProc','SSA') = 27313.99219 ;
vdfp('c_Livestock','a_FoodProc','ROW') = 279689.1562 ;
vdfp('c_Livestock','a_Energy','USA') = 0.7113274932 ;
vdfp('c_Livestock','a_Energy','EU_28') = 46.07660675 ;
vdfp('c_Livestock','a_Energy','CHN') = 0.5928348303 ;
vdfp('c_Livestock','a_Energy','JPN') = 0.2756047547 ;
vdfp('c_Livestock','a_Energy','IND') = 16.88536453 ;
vdfp('c_Livestock','a_Energy','SSA') = 0.3094652295 ;
vdfp('c_Livestock','a_Energy','ROW') = 134.0157776 ;
vdfp('c_Livestock','a_Textiles','USA') = 1313.371338 ;
vdfp('c_Livestock','a_Textiles','EU_28') = 278.2556458 ;
vdfp('c_Livestock','a_Textiles','CHN') = 20738.64258 ;
vdfp('c_Livestock','a_Textiles','JPN') = 14.97669983 ;
vdfp('c_Livestock','a_Textiles','IND') = 2009.535034 ;
vdfp('c_Livestock','a_Textiles','SSA') = 463.3104248 ;
vdfp('c_Livestock','a_Textiles','ROW') = 7555.920898 ;
vdfp('c_Livestock','a_Chem','USA') = 290.3247681 ;
vdfp('c_Livestock','a_Chem','EU_28') = 930.7895508 ;
vdfp('c_Livestock','a_Chem','CHN') = 21243.71289 ;
vdfp('c_Livestock','a_Chem','JPN') = 18.2219944 ;
vdfp('c_Livestock','a_Chem','IND') = 531.569519 ;
vdfp('c_Livestock','a_Chem','SSA') = 94.03898621 ;
vdfp('c_Livestock','a_Chem','ROW') = 1787.521729 ;
vdfp('c_Livestock','a_Manuf','USA') = 31.29631424 ;
vdfp('c_Livestock','a_Manuf','EU_28') = 107.8577652 ;
vdfp('c_Livestock','a_Manuf','CHN') = 2787.245361 ;
vdfp('c_Livestock','a_Manuf','JPN') = 1.678846836 ;
vdfp('c_Livestock','a_Manuf','IND') = 104.5395889 ;
vdfp('c_Livestock','a_Manuf','SSA') = 101.3314362 ;
vdfp('c_Livestock','a_Manuf','ROW') = 2410.558838 ;
vdfp('c_Livestock','a_ForestFish','USA') = 252.353363 ;
vdfp('c_Livestock','a_ForestFish','EU_28') = 91.62290192 ;
vdfp('c_Livestock','a_ForestFish','CHN') = 146.2929077 ;
vdfp('c_Livestock','a_ForestFish','JPN') = 0.404030323 ;
vdfp('c_Livestock','a_ForestFish','IND') = 0.6762771606 ;
vdfp('c_Livestock','a_ForestFish','SSA') = 109.3180313 ;
vdfp('c_Livestock','a_ForestFish','ROW') = 574.4119873 ;
vdfp('c_Livestock','a_Svces','USA') = 8182.489746 ;
vdfp('c_Livestock','a_Svces','EU_28') = 5049.265137 ;
vdfp('c_Livestock','a_Svces','CHN') = 17587.24219 ;
vdfp('c_Livestock','a_Svces','JPN') = 1677.990112 ;
vdfp('c_Livestock','a_Svces','IND') = 8855.395508 ;
vdfp('c_Livestock','a_Svces','SSA') = 1887.838989 ;
vdfp('c_Livestock','a_Svces','ROW') = 25074.99414 ;
vdfp('c_FoodProc','a_Rice','USA') = 5.855419159 ;
vdfp('c_FoodProc','a_Rice','EU_28') = 24.09263802 ;
vdfp('c_FoodProc','a_Rice','CHN') = 1527.635376 ;
vdfp('c_FoodProc','a_Rice','JPN') = 2.258795261 ;
vdfp('c_FoodProc','a_Rice','IND') = 75.95453644 ;
vdfp('c_FoodProc','a_Rice','SSA') = 210.3212433 ;
vdfp('c_FoodProc','a_Rice','ROW') = 861.881897 ;
vdfp('c_FoodProc','a_Crops','USA') = 2.976708889 ;
vdfp('c_FoodProc','a_Crops','EU_28') = 2126.822021 ;
vdfp('c_FoodProc','a_Crops','CHN') = 727.882019 ;
vdfp('c_FoodProc','a_Crops','JPN') = 25.2454567 ;
vdfp('c_FoodProc','a_Crops','IND') = 71.61791229 ;
vdfp('c_FoodProc','a_Crops','SSA') = 1640.257568 ;
vdfp('c_FoodProc','a_Crops','ROW') = 4879.937988 ;
vdfp('c_FoodProc','a_Livestock','USA') = 42437.25 ;
vdfp('c_FoodProc','a_Livestock','EU_28') = 32036.45898 ;
vdfp('c_FoodProc','a_Livestock','CHN') = 105661.5156 ;
vdfp('c_FoodProc','a_Livestock','JPN') = 7865.005859 ;
vdfp('c_FoodProc','a_Livestock','IND') = 1459.845947 ;
vdfp('c_FoodProc','a_Livestock','SSA') = 4257.250488 ;
vdfp('c_FoodProc','a_Livestock','ROW') = 71524.04688 ;
vdfp('c_FoodProc','a_FoodProc','USA') = 139186.6875 ;
vdfp('c_FoodProc','a_FoodProc','EU_28') = 241736.0625 ;
vdfp('c_FoodProc','a_FoodProc','CHN') = 363598.7188 ;
vdfp('c_FoodProc','a_FoodProc','JPN') = 45215.12891 ;
vdfp('c_FoodProc','a_FoodProc','IND') = 22185.61914 ;
vdfp('c_FoodProc','a_FoodProc','SSA') = 29149.42773 ;
vdfp('c_FoodProc','a_FoodProc','ROW') = 373474.2188 ;
vdfp('c_FoodProc','a_Energy','USA') = 100.2252579 ;
vdfp('c_FoodProc','a_Energy','EU_28') = 752.6043701 ;
vdfp('c_FoodProc','a_Energy','CHN') = 4924.937988 ;
vdfp('c_FoodProc','a_Energy','JPN') = 2.578596115 ;
vdfp('c_FoodProc','a_Energy','IND') = 142.2817535 ;
vdfp('c_FoodProc','a_Energy','SSA') = 45.52203369 ;
vdfp('c_FoodProc','a_Energy','ROW') = 1329.054932 ;
vdfp('c_FoodProc','a_Textiles','USA') = 1244.536621 ;
vdfp('c_FoodProc','a_Textiles','EU_28') = 2937.820801 ;
vdfp('c_FoodProc','a_Textiles','CHN') = 26146.36328 ;
vdfp('c_FoodProc','a_Textiles','JPN') = 134.5896606 ;
vdfp('c_FoodProc','a_Textiles','IND') = 179.6141815 ;
vdfp('c_FoodProc','a_Textiles','SSA') = 1146.28772 ;
vdfp('c_FoodProc','a_Textiles','ROW') = 7634.030273 ;
vdfp('c_FoodProc','a_Chem','USA') = 2910.882324 ;
vdfp('c_FoodProc','a_Chem','EU_28') = 14116.31836 ;
vdfp('c_FoodProc','a_Chem','CHN') = 53087.89844 ;
vdfp('c_FoodProc','a_Chem','JPN') = 1192.718506 ;
vdfp('c_FoodProc','a_Chem','IND') = 1812.251221 ;
vdfp('c_FoodProc','a_Chem','SSA') = 979.8378296 ;
vdfp('c_FoodProc','a_Chem','ROW') = 12003.6543 ;
vdfp('c_FoodProc','a_Manuf','USA') = 1534.208496 ;
vdfp('c_FoodProc','a_Manuf','EU_28') = 4283.874023 ;
vdfp('c_FoodProc','a_Manuf','CHN') = 41779.94531 ;
vdfp('c_FoodProc','a_Manuf','JPN') = 242.3697815 ;
vdfp('c_FoodProc','a_Manuf','IND') = 489.8995667 ;
vdfp('c_FoodProc','a_Manuf','SSA') = 941.5319214 ;
vdfp('c_FoodProc','a_Manuf','ROW') = 8863.961914 ;
vdfp('c_FoodProc','a_ForestFish','USA') = 927.6185303 ;
vdfp('c_FoodProc','a_ForestFish','EU_28') = 605.6602783 ;
vdfp('c_FoodProc','a_ForestFish','CHN') = 25680.73242 ;
vdfp('c_FoodProc','a_ForestFish','JPN') = 1014.611877 ;
vdfp('c_FoodProc','a_ForestFish','IND') = 54.5558815 ;
vdfp('c_FoodProc','a_ForestFish','SSA') = 355.8729858 ;
vdfp('c_FoodProc','a_ForestFish','ROW') = 8836.612305 ;
vdfp('c_FoodProc','a_Svces','USA') = 204377.5 ;
vdfp('c_FoodProc','a_Svces','EU_28') = 213650.5 ;
vdfp('c_FoodProc','a_Svces','CHN') = 214839.7812 ;
vdfp('c_FoodProc','a_Svces','JPN') = 48686.96484 ;
vdfp('c_FoodProc','a_Svces','IND') = 11649.47559 ;
vdfp('c_FoodProc','a_Svces','SSA') = 17048.24414 ;
vdfp('c_FoodProc','a_Svces','ROW') = 268345.3125 ;
vdfp('c_Energy','a_Rice','USA') = 353.0296936 ;
vdfp('c_Energy','a_Rice','EU_28') = 183.8198242 ;
vdfp('c_Energy','a_Rice','CHN') = 6444.441895 ;
vdfp('c_Energy','a_Rice','JPN') = 491.5973511 ;
vdfp('c_Energy','a_Rice','IND') = 7303.482422 ;
vdfp('c_Energy','a_Rice','SSA') = 25.75276947 ;
vdfp('c_Energy','a_Rice','ROW') = 3619.202881 ;
vdfp('c_Energy','a_Crops','USA') = 9267.352539 ;
vdfp('c_Energy','a_Crops','EU_28') = 14295.26074 ;
vdfp('c_Energy','a_Crops','CHN') = 10943.30957 ;
vdfp('c_Energy','a_Crops','JPN') = 770.4037476 ;
vdfp('c_Energy','a_Crops','IND') = 30664.12891 ;
vdfp('c_Energy','a_Crops','SSA') = 1020.46637 ;
vdfp('c_Energy','a_Crops','ROW') = 34712.32422 ;
vdfp('c_Energy','a_Livestock','USA') = 5963.826172 ;
vdfp('c_Energy','a_Livestock','EU_28') = 5023.534668 ;
vdfp('c_Energy','a_Livestock','CHN') = 2857.460205 ;
vdfp('c_Energy','a_Livestock','JPN') = 404.676239 ;
vdfp('c_Energy','a_Livestock','IND') = 1071.641479 ;
vdfp('c_Energy','a_Livestock','SSA') = 719.368042 ;
vdfp('c_Energy','a_Livestock','ROW') = 17583.09766 ;
vdfp('c_Energy','a_FoodProc','USA') = 14320.63965 ;
vdfp('c_Energy','a_FoodProc','EU_28') = 28831.70703 ;
vdfp('c_Energy','a_FoodProc','CHN') = 12788.4834 ;
vdfp('c_Energy','a_FoodProc','JPN') = 7764.084473 ;
vdfp('c_Energy','a_FoodProc','IND') = 4773.746582 ;
vdfp('c_Energy','a_FoodProc','SSA') = 1258.829712 ;
vdfp('c_Energy','a_FoodProc','ROW') = 40363.21094 ;
vdfp('c_Energy','a_Energy','USA') = 504419.6875 ;
vdfp('c_Energy','a_Energy','EU_28') = 214474.7344 ;
vdfp('c_Energy','a_Energy','CHN') = 525769.0625 ;
vdfp('c_Energy','a_Energy','JPN') = 79980.14062 ;
vdfp('c_Energy','a_Energy','IND') = 129041.0391 ;
vdfp('c_Energy','a_Energy','SSA') = 31562.98828 ;
vdfp('c_Energy','a_Energy','ROW') = 1321885.875 ;
vdfp('c_Energy','a_Textiles','USA') = 3102.69458 ;
vdfp('c_Energy','a_Textiles','EU_28') = 6116.127441 ;
vdfp('c_Energy','a_Textiles','CHN') = 22501.43945 ;
vdfp('c_Energy','a_Textiles','JPN') = 2057.049316 ;
vdfp('c_Energy','a_Textiles','IND') = 9175.125 ;
vdfp('c_Energy','a_Textiles','SSA') = 480.2578735 ;
vdfp('c_Energy','a_Textiles','ROW') = 17172.73828 ;
vdfp('c_Energy','a_Chem','USA') = 69033.25781 ;
vdfp('c_Energy','a_Chem','EU_28') = 122714.1016 ;
vdfp('c_Energy','a_Chem','CHN') = 153984.2812 ;
vdfp('c_Energy','a_Chem','JPN') = 63438.75781 ;
vdfp('c_Energy','a_Chem','IND') = 36592.73438 ;
vdfp('c_Energy','a_Chem','SSA') = 4583.121094 ;
vdfp('c_Energy','a_Chem','ROW') = 279623.6562 ;
vdfp('c_Energy','a_Manuf','USA') = 83820.74219 ;
vdfp('c_Energy','a_Manuf','EU_28') = 149337.6094 ;
vdfp('c_Energy','a_Manuf','CHN') = 336896.2188 ;
vdfp('c_Energy','a_Manuf','JPN') = 66148.10156 ;
vdfp('c_Energy','a_Manuf','IND') = 77708.14844 ;
vdfp('c_Energy','a_Manuf','SSA') = 17064.19922 ;
vdfp('c_Energy','a_Manuf','ROW') = 339566.1562 ;
vdfp('c_Energy','a_ForestFish','USA') = 1403.310791 ;
vdfp('c_Energy','a_ForestFish','EU_28') = 4670.887695 ;
vdfp('c_Energy','a_ForestFish','CHN') = 6395.487793 ;
vdfp('c_Energy','a_ForestFish','JPN') = 1993.432983 ;
vdfp('c_Energy','a_ForestFish','IND') = 4488.111328 ;
vdfp('c_Energy','a_ForestFish','SSA') = 463.3373718 ;
vdfp('c_Energy','a_ForestFish','ROW') = 13846.86816 ;
vdfp('c_Energy','a_Svces','USA') = 506446.875 ;
vdfp('c_Energy','a_Svces','EU_28') = 507086.4375 ;
vdfp('c_Energy','a_Svces','CHN') = 237557.1562 ;
vdfp('c_Energy','a_Svces','JPN') = 180125.25 ;
vdfp('c_Energy','a_Svces','IND') = 115977.0469 ;
vdfp('c_Energy','a_Svces','SSA') = 29151.63086 ;
vdfp('c_Energy','a_Svces','ROW') = 721774 ;
vdfp('c_Textiles','a_Rice','USA') = 53.23397446 ;
vdfp('c_Textiles','a_Rice','EU_28') = 8.763072014 ;
vdfp('c_Textiles','a_Rice','CHN') = 739.0741577 ;
vdfp('c_Textiles','a_Rice','JPN') = 29.63299942 ;
vdfp('c_Textiles','a_Rice','IND') = 316.2385864 ;
vdfp('c_Textiles','a_Rice','SSA') = 28.54238701 ;
vdfp('c_Textiles','a_Rice','ROW') = 222.1033325 ;
vdfp('c_Textiles','a_Crops','USA') = 812.8236084 ;
vdfp('c_Textiles','a_Crops','EU_28') = 294.1358948 ;
vdfp('c_Textiles','a_Crops','CHN') = 9.483551025 ;
vdfp('c_Textiles','a_Crops','JPN') = 23.01506042 ;
vdfp('c_Textiles','a_Crops','IND') = 134.8885651 ;
vdfp('c_Textiles','a_Crops','SSA') = 974.5093384 ;
vdfp('c_Textiles','a_Crops','ROW') = 901.2302246 ;
vdfp('c_Textiles','a_Livestock','USA') = 326.1453552 ;
vdfp('c_Textiles','a_Livestock','EU_28') = 121.3486557 ;
vdfp('c_Textiles','a_Livestock','CHN') = 47.00490189 ;
vdfp('c_Textiles','a_Livestock','JPN') = 7.04925251 ;
vdfp('c_Textiles','a_Livestock','IND') = 551.3904419 ;
vdfp('c_Textiles','a_Livestock','SSA') = 219.6482391 ;
vdfp('c_Textiles','a_Livestock','ROW') = 816.2485962 ;
vdfp('c_Textiles','a_FoodProc','USA') = 349.5896606 ;
vdfp('c_Textiles','a_FoodProc','EU_28') = 2074.998535 ;
vdfp('c_Textiles','a_FoodProc','CHN') = 2560.100342 ;
vdfp('c_Textiles','a_FoodProc','JPN') = 136.9400635 ;
vdfp('c_Textiles','a_FoodProc','IND') = 466.7164001 ;
vdfp('c_Textiles','a_FoodProc','SSA') = 283.9591064 ;
vdfp('c_Textiles','a_FoodProc','ROW') = 4228.61084 ;
vdfp('c_Textiles','a_Energy','USA') = 327.3681946 ;
vdfp('c_Textiles','a_Energy','EU_28') = 299.4358521 ;
vdfp('c_Textiles','a_Energy','CHN') = 1708.621338 ;
vdfp('c_Textiles','a_Energy','JPN') = 23.38340187 ;
vdfp('c_Textiles','a_Energy','IND') = 552.0762939 ;
vdfp('c_Textiles','a_Energy','SSA') = 838.3178711 ;
vdfp('c_Textiles','a_Energy','ROW') = 1927.271484 ;
vdfp('c_Textiles','a_Textiles','USA') = 84711.25 ;
vdfp('c_Textiles','a_Textiles','EU_28') = 61489.91016 ;
vdfp('c_Textiles','a_Textiles','CHN') = 632720.125 ;
vdfp('c_Textiles','a_Textiles','JPN') = 5913.094238 ;
vdfp('c_Textiles','a_Textiles','IND') = 37159.21484 ;
vdfp('c_Textiles','a_Textiles','SSA') = 6203.404297 ;
vdfp('c_Textiles','a_Textiles','ROW') = 180206.7812 ;
vdfp('c_Textiles','a_Chem','USA') = 5677.414062 ;
vdfp('c_Textiles','a_Chem','EU_28') = 5825.177734 ;
vdfp('c_Textiles','a_Chem','CHN') = 33359.25391 ;
vdfp('c_Textiles','a_Chem','JPN') = 518.1053467 ;
vdfp('c_Textiles','a_Chem','IND') = 2045.388306 ;
vdfp('c_Textiles','a_Chem','SSA') = 264.3187561 ;
vdfp('c_Textiles','a_Chem','ROW') = 8837.977539 ;
vdfp('c_Textiles','a_Manuf','USA') = 26040.49414 ;
vdfp('c_Textiles','a_Manuf','EU_28') = 17190.62695 ;
vdfp('c_Textiles','a_Manuf','CHN') = 71935.24219 ;
vdfp('c_Textiles','a_Manuf','JPN') = 2177.339355 ;
vdfp('c_Textiles','a_Manuf','IND') = 2714.104492 ;
vdfp('c_Textiles','a_Manuf','SSA') = 1937.488647 ;
vdfp('c_Textiles','a_Manuf','ROW') = 24553.68555 ;
vdfp('c_Textiles','a_ForestFish','USA') = 91.03568268 ;
vdfp('c_Textiles','a_ForestFish','EU_28') = 288.4981995 ;
vdfp('c_Textiles','a_ForestFish','CHN') = 85.61949921 ;
vdfp('c_Textiles','a_ForestFish','JPN') = 144.9447174 ;
vdfp('c_Textiles','a_ForestFish','IND') = 860.7775269 ;
vdfp('c_Textiles','a_ForestFish','SSA') = 338.682312 ;
vdfp('c_Textiles','a_ForestFish','ROW') = 683.0545654 ;
vdfp('c_Textiles','a_Svces','USA') = 25505.72852 ;
vdfp('c_Textiles','a_Svces','EU_28') = 25215.74023 ;
vdfp('c_Textiles','a_Svces','CHN') = 76770.53906 ;
vdfp('c_Textiles','a_Svces','JPN') = 6133.576172 ;
vdfp('c_Textiles','a_Svces','IND') = 7594.446289 ;
vdfp('c_Textiles','a_Svces','SSA') = 5459.09375 ;
vdfp('c_Textiles','a_Svces','ROW') = 64943.10547 ;
vdfp('c_Chem','a_Rice','USA') = 470.9299011 ;
vdfp('c_Chem','a_Rice','EU_28') = 94.82017517 ;
vdfp('c_Chem','a_Rice','CHN') = 16718.55273 ;
vdfp('c_Chem','a_Rice','JPN') = 1216.24353 ;
vdfp('c_Chem','a_Rice','IND') = 1723.010986 ;
vdfp('c_Chem','a_Rice','SSA') = 113.6552582 ;
vdfp('c_Chem','a_Rice','ROW') = 6243.459473 ;
vdfp('c_Chem','a_Crops','USA') = 13197.35059 ;
vdfp('c_Chem','a_Crops','EU_28') = 6980.415039 ;
vdfp('c_Chem','a_Crops','CHN') = 40312.18359 ;
vdfp('c_Chem','a_Crops','JPN') = 1699.61438 ;
vdfp('c_Chem','a_Crops','IND') = 3178.534424 ;
vdfp('c_Chem','a_Crops','SSA') = 2616.317139 ;
vdfp('c_Chem','a_Crops','ROW') = 42289.39062 ;
vdfp('c_Chem','a_Livestock','USA') = 2769.432861 ;
vdfp('c_Chem','a_Livestock','EU_28') = 1127.432983 ;
vdfp('c_Chem','a_Livestock','CHN') = 4278.408203 ;
vdfp('c_Chem','a_Livestock','JPN') = 366.0115051 ;
vdfp('c_Chem','a_Livestock','IND') = 133.6361237 ;
vdfp('c_Chem','a_Livestock','SSA') = 651.0556641 ;
vdfp('c_Chem','a_Livestock','ROW') = 9279.40332 ;
vdfp('c_Chem','a_FoodProc','USA') = 27764.45898 ;
vdfp('c_Chem','a_FoodProc','EU_28') = 21111.61914 ;
vdfp('c_Chem','a_FoodProc','CHN') = 29597.9082 ;
vdfp('c_Chem','a_FoodProc','JPN') = 8213.138672 ;
vdfp('c_Chem','a_FoodProc','IND') = 3417.535156 ;
vdfp('c_Chem','a_FoodProc','SSA') = 2332.827148 ;
vdfp('c_Chem','a_FoodProc','ROW') = 43656.72266 ;
vdfp('c_Chem','a_Energy','USA') = 10405.60254 ;
vdfp('c_Chem','a_Energy','EU_28') = 9455.518555 ;
vdfp('c_Chem','a_Energy','CHN') = 16513.09961 ;
vdfp('c_Chem','a_Energy','JPN') = 632.3620605 ;
vdfp('c_Chem','a_Energy','IND') = 5923.756348 ;
vdfp('c_Chem','a_Energy','SSA') = 2957.365723 ;
vdfp('c_Chem','a_Energy','ROW') = 26733.36133 ;
vdfp('c_Chem','a_Textiles','USA') = 29205.50391 ;
vdfp('c_Chem','a_Textiles','EU_28') = 16156.46387 ;
vdfp('c_Chem','a_Textiles','CHN') = 114046.6094 ;
vdfp('c_Chem','a_Textiles','JPN') = 3810.212891 ;
vdfp('c_Chem','a_Textiles','IND') = 8811.620117 ;
vdfp('c_Chem','a_Textiles','SSA') = 1600.020752 ;
vdfp('c_Chem','a_Textiles','ROW') = 33160.00781 ;
vdfp('c_Chem','a_Chem','USA') = 220777.6875 ;
vdfp('c_Chem','a_Chem','EU_28') = 183290.5312 ;
vdfp('c_Chem','a_Chem','CHN') = 915599.75 ;
vdfp('c_Chem','a_Chem','JPN') = 120629.3203 ;
vdfp('c_Chem','a_Chem','IND') = 35456.72266 ;
vdfp('c_Chem','a_Chem','SSA') = 14831.87793 ;
vdfp('c_Chem','a_Chem','ROW') = 371828.0625 ;
vdfp('c_Chem','a_Manuf','USA') = 178559.5 ;
vdfp('c_Chem','a_Manuf','EU_28') = 139565.9688 ;
vdfp('c_Chem','a_Manuf','CHN') = 498885 ;
vdfp('c_Chem','a_Manuf','JPN') = 65819.70312 ;
vdfp('c_Chem','a_Manuf','IND') = 18361.76172 ;
vdfp('c_Chem','a_Manuf','SSA') = 10597.56055 ;
vdfp('c_Chem','a_Manuf','ROW') = 213204.7656 ;
vdfp('c_Chem','a_ForestFish','USA') = 286.2006531 ;
vdfp('c_Chem','a_ForestFish','EU_28') = 640.3862305 ;
vdfp('c_Chem','a_ForestFish','CHN') = 4835.018555 ;
vdfp('c_Chem','a_ForestFish','JPN') = 412.7898254 ;
vdfp('c_Chem','a_ForestFish','IND') = 176.9410248 ;
vdfp('c_Chem','a_ForestFish','SSA') = 537.8584595 ;
vdfp('c_Chem','a_ForestFish','ROW') = 4017.335205 ;
vdfp('c_Chem','a_Svces','USA') = 216321.3438 ;
vdfp('c_Chem','a_Svces','EU_28') = 160545.7656 ;
vdfp('c_Chem','a_Svces','CHN') = 348294.5 ;
vdfp('c_Chem','a_Svces','JPN') = 93428.875 ;
vdfp('c_Chem','a_Svces','IND') = 25386.91992 ;
vdfp('c_Chem','a_Svces','SSA') = 13704.08203 ;
vdfp('c_Chem','a_Svces','ROW') = 289543.4375 ;
vdfp('c_Manuf','a_Rice','USA') = 127.1264496 ;
vdfp('c_Manuf','a_Rice','EU_28') = 145.410965 ;
vdfp('c_Manuf','a_Rice','CHN') = 6596.419922 ;
vdfp('c_Manuf','a_Rice','JPN') = 256.4635925 ;
vdfp('c_Manuf','a_Rice','IND') = 186.5535736 ;
vdfp('c_Manuf','a_Rice','SSA') = 91.07010651 ;
vdfp('c_Manuf','a_Rice','ROW') = 2051.972412 ;
vdfp('c_Manuf','a_Crops','USA') = 7047.352051 ;
vdfp('c_Manuf','a_Crops','EU_28') = 8377.69043 ;
vdfp('c_Manuf','a_Crops','CHN') = 2795.493164 ;
vdfp('c_Manuf','a_Crops','JPN') = 746.8086548 ;
vdfp('c_Manuf','a_Crops','IND') = 264.2715454 ;
vdfp('c_Manuf','a_Crops','SSA') = 2518.604004 ;
vdfp('c_Manuf','a_Crops','ROW') = 10857.35156 ;
vdfp('c_Manuf','a_Livestock','USA') = 2350.235352 ;
vdfp('c_Manuf','a_Livestock','EU_28') = 2087.739502 ;
vdfp('c_Manuf','a_Livestock','CHN') = 1666.355347 ;
vdfp('c_Manuf','a_Livestock','JPN') = 183.0531769 ;
vdfp('c_Manuf','a_Livestock','IND') = 79.43357086 ;
vdfp('c_Manuf','a_Livestock','SSA') = 511.454895 ;
vdfp('c_Manuf','a_Livestock','ROW') = 5180.70166 ;
vdfp('c_Manuf','a_FoodProc','USA') = 66889.21094 ;
vdfp('c_Manuf','a_FoodProc','EU_28') = 55495.31641 ;
vdfp('c_Manuf','a_FoodProc','CHN') = 37181.57031 ;
vdfp('c_Manuf','a_FoodProc','JPN') = 11810.25781 ;
vdfp('c_Manuf','a_FoodProc','IND') = 4107.379883 ;
vdfp('c_Manuf','a_FoodProc','SSA') = 4753.721191 ;
vdfp('c_Manuf','a_FoodProc','ROW') = 72045.07812 ;
vdfp('c_Manuf','a_Energy','USA') = 23795.06055 ;
vdfp('c_Manuf','a_Energy','EU_28') = 34630.22656 ;
vdfp('c_Manuf','a_Energy','CHN') = 97795.95312 ;
vdfp('c_Manuf','a_Energy','JPN') = 1386.308594 ;
vdfp('c_Manuf','a_Energy','IND') = 14327.13477 ;
vdfp('c_Manuf','a_Energy','SSA') = 9976.963867 ;
vdfp('c_Manuf','a_Energy','ROW') = 131871.7031 ;
vdfp('c_Manuf','a_Textiles','USA') = 4819.125977 ;
vdfp('c_Manuf','a_Textiles','EU_28') = 13881.62012 ;
vdfp('c_Manuf','a_Textiles','CHN') = 25459.40625 ;
vdfp('c_Manuf','a_Textiles','JPN') = 689.3771973 ;
vdfp('c_Manuf','a_Textiles','IND') = 3532.114502 ;
vdfp('c_Manuf','a_Textiles','SSA') = 1686.696533 ;
vdfp('c_Manuf','a_Textiles','ROW') = 19461.97656 ;
vdfp('c_Manuf','a_Chem','USA') = 49022.58594 ;
vdfp('c_Manuf','a_Chem','EU_28') = 56253.45312 ;
vdfp('c_Manuf','a_Chem','CHN') = 116714.9609 ;
vdfp('c_Manuf','a_Chem','JPN') = 10849.25684 ;
vdfp('c_Manuf','a_Chem','IND') = 4734.575195 ;
vdfp('c_Manuf','a_Chem','SSA') = 3007.947021 ;
vdfp('c_Manuf','a_Chem','ROW') = 67454.42969 ;
vdfp('c_Manuf','a_Manuf','USA') = 1401831.5 ;
vdfp('c_Manuf','a_Manuf','EU_28') = 1332427.75 ;
vdfp('c_Manuf','a_Manuf','CHN') = 4568914.5 ;
vdfp('c_Manuf','a_Manuf','JPN') = 854354.875 ;
vdfp('c_Manuf','a_Manuf','IND') = 223860.2969 ;
vdfp('c_Manuf','a_Manuf','SSA') = 67380.46875 ;
vdfp('c_Manuf','a_Manuf','ROW') = 1774730.625 ;
vdfp('c_Manuf','a_ForestFish','USA') = 642.3496094 ;
vdfp('c_Manuf','a_ForestFish','EU_28') = 3464.17041 ;
vdfp('c_Manuf','a_ForestFish','CHN') = 5546.855469 ;
vdfp('c_Manuf','a_ForestFish','JPN') = 738.2850342 ;
vdfp('c_Manuf','a_ForestFish','IND') = 638.4221802 ;
vdfp('c_Manuf','a_ForestFish','SSA') = 1029.400269 ;
vdfp('c_Manuf','a_ForestFish','ROW') = 6835.525879 ;
vdfp('c_Manuf','a_Svces','USA') = 1068594.75 ;
vdfp('c_Manuf','a_Svces','EU_28') = 874673.875 ;
vdfp('c_Manuf','a_Svces','CHN') = 1858115 ;
vdfp('c_Manuf','a_Svces','JPN') = 261310.6719 ;
vdfp('c_Manuf','a_Svces','IND') = 158959.6562 ;
vdfp('c_Manuf','a_Svces','SSA') = 72140.23438 ;
vdfp('c_Manuf','a_Svces','ROW') = 1404814.75 ;
vdfp('c_ForestFish','a_Rice','USA') = 0.3103349209 ;
vdfp('c_ForestFish','a_Rice','EU_28') = 10.82135487 ;
vdfp('c_ForestFish','a_Rice','CHN') = 24420.79492 ;
vdfp('c_ForestFish','a_Rice','JPN') = 1.949203014 ;
vdfp('c_ForestFish','a_Rice','IND') = 8.699989319 ;
vdfp('c_ForestFish','a_Rice','SSA') = 11.2020359 ;
vdfp('c_ForestFish','a_Rice','ROW') = 2125.937012 ;
vdfp('c_ForestFish','a_Crops','USA') = 2.255875587 ;
vdfp('c_ForestFish','a_Crops','EU_28') = 113.385231 ;
vdfp('c_ForestFish','a_Crops','CHN') = 8.418801308 ;
vdfp('c_ForestFish','a_Crops','JPN') = 4.312431812 ;
vdfp('c_ForestFish','a_Crops','IND') = 11.79383659 ;
vdfp('c_ForestFish','a_Crops','SSA') = 480.9224854 ;
vdfp('c_ForestFish','a_Crops','ROW') = 1526.386597 ;
vdfp('c_ForestFish','a_Livestock','USA') = 26.20952606 ;
vdfp('c_ForestFish','a_Livestock','EU_28') = 98.97850037 ;
vdfp('c_ForestFish','a_Livestock','CHN') = 110.1026459 ;
vdfp('c_ForestFish','a_Livestock','JPN') = 2.618325949 ;
vdfp('c_ForestFish','a_Livestock','IND') = 34.35539627 ;
vdfp('c_ForestFish','a_Livestock','SSA') = 477.8670044 ;
vdfp('c_ForestFish','a_Livestock','ROW') = 2361.775879 ;
vdfp('c_ForestFish','a_FoodProc','USA') = 2531.806885 ;
vdfp('c_ForestFish','a_FoodProc','EU_28') = 4643.773926 ;
vdfp('c_ForestFish','a_FoodProc','CHN') = 35060.52344 ;
vdfp('c_ForestFish','a_FoodProc','JPN') = 7120.054688 ;
vdfp('c_ForestFish','a_FoodProc','IND') = 4549.143066 ;
vdfp('c_ForestFish','a_FoodProc','SSA') = 8895.65625 ;
vdfp('c_ForestFish','a_FoodProc','ROW') = 39427.78516 ;
vdfp('c_ForestFish','a_Energy','USA') = 25.4498539 ;
vdfp('c_ForestFish','a_Energy','EU_28') = 625.8279419 ;
vdfp('c_ForestFish','a_Energy','CHN') = 239.221344 ;
vdfp('c_ForestFish','a_Energy','JPN') = 1.080402255 ;
vdfp('c_ForestFish','a_Energy','IND') = 92.5610199 ;
vdfp('c_ForestFish','a_Energy','SSA') = 36.75048065 ;
vdfp('c_ForestFish','a_Energy','ROW') = 956.2910156 ;
vdfp('c_ForestFish','a_Textiles','USA') = 329.8198547 ;
vdfp('c_ForestFish','a_Textiles','EU_28') = 486.0288696 ;
vdfp('c_ForestFish','a_Textiles','CHN') = 989.1212158 ;
vdfp('c_ForestFish','a_Textiles','JPN') = 9.096567154 ;
vdfp('c_ForestFish','a_Textiles','IND') = 55.51528168 ;
vdfp('c_ForestFish','a_Textiles','SSA') = 145.3144073 ;
vdfp('c_ForestFish','a_Textiles','ROW') = 1316.501587 ;
vdfp('c_ForestFish','a_Chem','USA') = 248.2371979 ;
vdfp('c_ForestFish','a_Chem','EU_28') = 689.7095337 ;
vdfp('c_ForestFish','a_Chem','CHN') = 16601.12891 ;
vdfp('c_ForestFish','a_Chem','JPN') = 56.536129 ;
vdfp('c_ForestFish','a_Chem','IND') = 474.8140259 ;
vdfp('c_ForestFish','a_Chem','SSA') = 351.5367432 ;
vdfp('c_ForestFish','a_Chem','ROW') = 2918.012451 ;
vdfp('c_ForestFish','a_Manuf','USA') = 20384.35938 ;
vdfp('c_ForestFish','a_Manuf','EU_28') = 23482.69531 ;
vdfp('c_ForestFish','a_Manuf','CHN') = 36153.41406 ;
vdfp('c_ForestFish','a_Manuf','JPN') = 2951.6875 ;
vdfp('c_ForestFish','a_Manuf','IND') = 8724.554688 ;
vdfp('c_ForestFish','a_Manuf','SSA') = 4488.122559 ;
vdfp('c_ForestFish','a_Manuf','ROW') = 51714.00391 ;
vdfp('c_ForestFish','a_ForestFish','USA') = 833.4505005 ;
vdfp('c_ForestFish','a_ForestFish','EU_28') = 10048.31836 ;
vdfp('c_ForestFish','a_ForestFish','CHN') = 12007.54688 ;
vdfp('c_ForestFish','a_ForestFish','JPN') = 991.6668091 ;
vdfp('c_ForestFish','a_ForestFish','IND') = 955.7098999 ;
vdfp('c_ForestFish','a_ForestFish','SSA') = 522.9523315 ;
vdfp('c_ForestFish','a_ForestFish','ROW') = 21740.23047 ;
vdfp('c_ForestFish','a_Svces','USA') = 2929.407959 ;
vdfp('c_ForestFish','a_Svces','EU_28') = 8051.699219 ;
vdfp('c_ForestFish','a_Svces','CHN') = 38925.55078 ;
vdfp('c_ForestFish','a_Svces','JPN') = 3165.393555 ;
vdfp('c_ForestFish','a_Svces','IND') = 10757.75879 ;
vdfp('c_ForestFish','a_Svces','SSA') = 4590.460449 ;
vdfp('c_ForestFish','a_Svces','ROW') = 30927.36523 ;
vdfp('c_Svces','a_Rice','USA') = 1985.278442 ;
vdfp('c_Svces','a_Rice','EU_28') = 1181.209595 ;
vdfp('c_Svces','a_Rice','CHN') = 46357.01172 ;
vdfp('c_Svces','a_Rice','JPN') = 6045.348145 ;
vdfp('c_Svces','a_Rice','IND') = 6460.596191 ;
vdfp('c_Svces','a_Rice','SSA') = 2315.151367 ;
vdfp('c_Svces','a_Rice','ROW') = 23590.9375 ;
vdfp('c_Svces','a_Crops','USA') = 48167.8125 ;
vdfp('c_Svces','a_Crops','EU_28') = 35880.91016 ;
vdfp('c_Svces','a_Crops','CHN') = 15530.91602 ;
vdfp('c_Svces','a_Crops','JPN') = 3651.091064 ;
vdfp('c_Svces','a_Crops','IND') = 5646.030273 ;
vdfp('c_Svces','a_Crops','SSA') = 25849.67969 ;
vdfp('c_Svces','a_Crops','ROW') = 82621.97656 ;
vdfp('c_Svces','a_Livestock','USA') = 45267 ;
vdfp('c_Svces','a_Livestock','EU_28') = 17305.04688 ;
vdfp('c_Svces','a_Livestock','CHN') = 18656.23633 ;
vdfp('c_Svces','a_Livestock','JPN') = 5352.004395 ;
vdfp('c_Svces','a_Livestock','IND') = 11222.57227 ;
vdfp('c_Svces','a_Livestock','SSA') = 5459.63623 ;
vdfp('c_Svces','a_Livestock','ROW') = 53682.44922 ;
vdfp('c_Svces','a_FoodProc','USA') = 201982.5156 ;
vdfp('c_Svces','a_FoodProc','EU_28') = 326606.5938 ;
vdfp('c_Svces','a_FoodProc','CHN') = 190068.3438 ;
vdfp('c_Svces','a_FoodProc','JPN') = 54343.33594 ;
vdfp('c_Svces','a_FoodProc','IND') = 48032.33984 ;
vdfp('c_Svces','a_FoodProc','SSA') = 54727.82422 ;
vdfp('c_Svces','a_FoodProc','ROW') = 383562.6875 ;
vdfp('c_Svces','a_Energy','USA') = 234648.5938 ;
vdfp('c_Svces','a_Energy','EU_28') = 140957.4688 ;
vdfp('c_Svces','a_Energy','CHN') = 152498.6406 ;
vdfp('c_Svces','a_Energy','JPN') = 71626.47656 ;
vdfp('c_Svces','a_Energy','IND') = 55813.05078 ;
vdfp('c_Svces','a_Energy','SSA') = 35449.23047 ;
vdfp('c_Svces','a_Energy','ROW') = 468509.8438 ;
vdfp('c_Svces','a_Textiles','USA') = 57165.75 ;
vdfp('c_Svces','a_Textiles','EU_28') = 89715.17969 ;
vdfp('c_Svces','a_Textiles','CHN') = 181720.8594 ;
vdfp('c_Svces','a_Textiles','JPN') = 7351.480469 ;
vdfp('c_Svces','a_Textiles','IND') = 43632.10156 ;
vdfp('c_Svces','a_Textiles','SSA') = 17837.30273 ;
vdfp('c_Svces','a_Textiles','ROW') = 123922.1875 ;
vdfp('c_Svces','a_Chem','USA') = 235885.5781 ;
vdfp('c_Svces','a_Chem','EU_28') = 284276.4375 ;
vdfp('c_Svces','a_Chem','CHN') = 287237.2188 ;
vdfp('c_Svces','a_Chem','JPN') = 82129.63281 ;
vdfp('c_Svces','a_Chem','IND') = 23669.80273 ;
vdfp('c_Svces','a_Chem','SSA') = 24620.55859 ;
vdfp('c_Svces','a_Chem','ROW') = 259796.2188 ;
vdfp('c_Svces','a_Manuf','USA') = 968906 ;
vdfp('c_Svces','a_Manuf','EU_28') = 1142998.125 ;
vdfp('c_Svces','a_Manuf','CHN') = 1245610.625 ;
vdfp('c_Svces','a_Manuf','JPN') = 353197.6562 ;
vdfp('c_Svces','a_Manuf','IND') = 115942.1484 ;
vdfp('c_Svces','a_Manuf','SSA') = 96819.26562 ;
vdfp('c_Svces','a_Manuf','ROW') = 1087689 ;
vdfp('c_Svces','a_ForestFish','USA') = 12463.06445 ;
vdfp('c_Svces','a_ForestFish','EU_28') = 11055.06543 ;
vdfp('c_Svces','a_ForestFish','CHN') = 23370.08398 ;
vdfp('c_Svces','a_ForestFish','JPN') = 2615.595947 ;
vdfp('c_Svces','a_ForestFish','IND') = 3951.845459 ;
vdfp('c_Svces','a_ForestFish','SSA') = 8187.211914 ;
vdfp('c_Svces','a_ForestFish','ROW') = 33466.39453 ;
vdfp('c_Svces','a_Svces','USA') = 5659876.5 ;
vdfp('c_Svces','a_Svces','EU_28') = 7286490.5 ;
vdfp('c_Svces','a_Svces','CHN') = 2602381.75 ;
vdfp('c_Svces','a_Svces','JPN') = 1480931.75 ;
vdfp('c_Svces','a_Svces','IND') = 348012.5625 ;
vdfp('c_Svces','a_Svces','SSA') = 309793.875 ;
vdfp('c_Svces','a_Svces','ROW') = 5953603 ;

* vmfb data (700 cells)
vmfb('c_Rice','a_Rice','USA') = 0.7065551281 ;
vmfb('c_Rice','a_Rice','EU_28') = 51.93041229 ;
vmfb('c_Rice','a_Rice','CHN') = 96.86380768 ;
vmfb('c_Rice','a_Rice','JPN') = 8.35175705 ;
vmfb('c_Rice','a_Rice','IND') = 4.703956127 ;
vmfb('c_Rice','a_Rice','SSA') = 101.5043106 ;
vmfb('c_Rice','a_Rice','ROW') = 1025.801514 ;
vmfb('c_Rice','a_Crops','USA') = 0.6375008225 ;
vmfb('c_Rice','a_Crops','EU_28') = 84.34290314 ;
vmfb('c_Rice','a_Crops','CHN') = 0.7203772664 ;
vmfb('c_Rice','a_Crops','JPN') = 0.02912904508 ;
vmfb('c_Rice','a_Crops','IND') = 0.06653100252 ;
vmfb('c_Rice','a_Crops','SSA') = 42.92181015 ;
vmfb('c_Rice','a_Crops','ROW') = 135.7897034 ;
vmfb('c_Rice','a_Livestock','USA') = 1.871814728 ;
vmfb('c_Rice','a_Livestock','EU_28') = 12.0132246 ;
vmfb('c_Rice','a_Livestock','CHN') = 1.677995443 ;
vmfb('c_Rice','a_Livestock','JPN') = 0.2410074919 ;
vmfb('c_Rice','a_Livestock','IND') = 0.0701385662 ;
vmfb('c_Rice','a_Livestock','SSA') = 22.62582779 ;
vmfb('c_Rice','a_Livestock','ROW') = 242.5592041 ;
vmfb('c_Rice','a_FoodProc','USA') = 90.19876862 ;
vmfb('c_Rice','a_FoodProc','EU_28') = 837.4942627 ;
vmfb('c_Rice','a_FoodProc','CHN') = 1198.812744 ;
vmfb('c_Rice','a_FoodProc','JPN') = 197.4685822 ;
vmfb('c_Rice','a_FoodProc','IND') = 4.29333353 ;
vmfb('c_Rice','a_FoodProc','SSA') = 766.2108765 ;
vmfb('c_Rice','a_FoodProc','ROW') = 4878.994629 ;
vmfb('c_Rice','a_Energy','USA') = 0.291282177 ;
vmfb('c_Rice','a_Energy','EU_28') = 1.015022874 ;
vmfb('c_Rice','a_Energy','CHN') = 0.3523548245 ;
vmfb('c_Rice','a_Energy','JPN') = 0.03978069872 ;
vmfb('c_Rice','a_Energy','IND') = 0.04016080126 ;
vmfb('c_Rice','a_Energy','SSA') = 0.152259782 ;
vmfb('c_Rice','a_Energy','ROW') = 6.660881519 ;
vmfb('c_Rice','a_Textiles','USA') = 0.1362916529 ;
vmfb('c_Rice','a_Textiles','EU_28') = 2.478445292 ;
vmfb('c_Rice','a_Textiles','CHN') = 2.632054567 ;
vmfb('c_Rice','a_Textiles','JPN') = 0.0164283216 ;
vmfb('c_Rice','a_Textiles','IND') = 0.03808928654 ;
vmfb('c_Rice','a_Textiles','SSA') = 11.18295383 ;
vmfb('c_Rice','a_Textiles','ROW') = 26.61741066 ;
vmfb('c_Rice','a_Chem','USA') = 1.467320681 ;
vmfb('c_Rice','a_Chem','EU_28') = 10.12351894 ;
vmfb('c_Rice','a_Chem','CHN') = 5.856801987 ;
vmfb('c_Rice','a_Chem','JPN') = 0.3991107345 ;
vmfb('c_Rice','a_Chem','IND') = 0.05980644003 ;
vmfb('c_Rice','a_Chem','SSA') = 11.51327896 ;
vmfb('c_Rice','a_Chem','ROW') = 35.2133255 ;
vmfb('c_Rice','a_Manuf','USA') = 1.66549623 ;
vmfb('c_Rice','a_Manuf','EU_28') = 14.88912106 ;
vmfb('c_Rice','a_Manuf','CHN') = 3.321375847 ;
vmfb('c_Rice','a_Manuf','JPN') = 0.4888082445 ;
vmfb('c_Rice','a_Manuf','IND') = 0.1136368215 ;
vmfb('c_Rice','a_Manuf','SSA') = 14.30087185 ;
vmfb('c_Rice','a_Manuf','ROW') = 28.12342644 ;
vmfb('c_Rice','a_ForestFish','USA') = 0.05360938609 ;
vmfb('c_Rice','a_ForestFish','EU_28') = 3.00360465 ;
vmfb('c_Rice','a_ForestFish','CHN') = 3.379757404 ;
vmfb('c_Rice','a_ForestFish','JPN') = 0.5454756021 ;
vmfb('c_Rice','a_ForestFish','IND') = 0.06360900402 ;
vmfb('c_Rice','a_ForestFish','SSA') = 2.904783964 ;
vmfb('c_Rice','a_ForestFish','ROW') = 27.53483582 ;
vmfb('c_Rice','a_Svces','USA') = 174.4405823 ;
vmfb('c_Rice','a_Svces','EU_28') = 744.6898193 ;
vmfb('c_Rice','a_Svces','CHN') = 48.63424301 ;
vmfb('c_Rice','a_Svces','JPN') = 194.5940552 ;
vmfb('c_Rice','a_Svces','IND') = 1.489245415 ;
vmfb('c_Rice','a_Svces','SSA') = 314.9437256 ;
vmfb('c_Rice','a_Svces','ROW') = 1322.830078 ;
vmfb('c_Crops','a_Rice','USA') = 61.83341217 ;
vmfb('c_Crops','a_Rice','EU_28') = 31.65031815 ;
vmfb('c_Crops','a_Rice','CHN') = 3310.939209 ;
vmfb('c_Crops','a_Rice','JPN') = 326.677887 ;
vmfb('c_Crops','a_Rice','IND') = 34.30237579 ;
vmfb('c_Crops','a_Rice','SSA') = 41.44207382 ;
vmfb('c_Crops','a_Rice','ROW') = 2319.330566 ;
vmfb('c_Crops','a_Crops','USA') = 595.6654663 ;
vmfb('c_Crops','a_Crops','EU_28') = 3380.287598 ;
vmfb('c_Crops','a_Crops','CHN') = 1254.016602 ;
vmfb('c_Crops','a_Crops','JPN') = 238.8739624 ;
vmfb('c_Crops','a_Crops','IND') = 370.5353088 ;
vmfb('c_Crops','a_Crops','SSA') = 431.4542847 ;
vmfb('c_Crops','a_Crops','ROW') = 5823.453613 ;
vmfb('c_Crops','a_Livestock','USA') = 892.1418457 ;
vmfb('c_Crops','a_Livestock','EU_28') = 4209.875488 ;
vmfb('c_Crops','a_Livestock','CHN') = 1558.538208 ;
vmfb('c_Crops','a_Livestock','JPN') = 691.8878784 ;
vmfb('c_Crops','a_Livestock','IND') = 349.290863 ;
vmfb('c_Crops','a_Livestock','SSA') = 526.3597412 ;
vmfb('c_Crops','a_Livestock','ROW') = 13661.31348 ;
vmfb('c_Crops','a_FoodProc','USA') = 13351.69434 ;
vmfb('c_Crops','a_FoodProc','EU_28') = 61616.32031 ;
vmfb('c_Crops','a_FoodProc','CHN') = 23406.10938 ;
vmfb('c_Crops','a_FoodProc','JPN') = 12933.75098 ;
vmfb('c_Crops','a_FoodProc','IND') = 2293.483643 ;
vmfb('c_Crops','a_FoodProc','SSA') = 4178.125977 ;
vmfb('c_Crops','a_FoodProc','ROW') = 87938.03906 ;
vmfb('c_Crops','a_Energy','USA') = 1.868916273 ;
vmfb('c_Crops','a_Energy','EU_28') = 82.84674835 ;
vmfb('c_Crops','a_Energy','CHN') = 1.856083393 ;
vmfb('c_Crops','a_Energy','JPN') = 0.06100222841 ;
vmfb('c_Crops','a_Energy','IND') = 3.147494793 ;
vmfb('c_Crops','a_Energy','SSA') = 2.54507947 ;
vmfb('c_Crops','a_Energy','ROW') = 72.93787384 ;
vmfb('c_Crops','a_Textiles','USA') = 131.0349274 ;
vmfb('c_Crops','a_Textiles','EU_28') = 498.4631348 ;
vmfb('c_Crops','a_Textiles','CHN') = 4689.189941 ;
vmfb('c_Crops','a_Textiles','JPN') = 130.3010406 ;
vmfb('c_Crops','a_Textiles','IND') = 558.1345825 ;
vmfb('c_Crops','a_Textiles','SSA') = 158.4281464 ;
vmfb('c_Crops','a_Textiles','ROW') = 7732.374512 ;
vmfb('c_Crops','a_Chem','USA') = 296.6684265 ;
vmfb('c_Crops','a_Chem','EU_28') = 2380.588867 ;
vmfb('c_Crops','a_Chem','CHN') = 1213.495117 ;
vmfb('c_Crops','a_Chem','JPN') = 1036.020386 ;
vmfb('c_Crops','a_Chem','IND') = 363.3244629 ;
vmfb('c_Crops','a_Chem','SSA') = 43.50226593 ;
vmfb('c_Crops','a_Chem','ROW') = 2812.344238 ;
vmfb('c_Crops','a_Manuf','USA') = 69.23796082 ;
vmfb('c_Crops','a_Manuf','EU_28') = 518.3276978 ;
vmfb('c_Crops','a_Manuf','CHN') = 628.487854 ;
vmfb('c_Crops','a_Manuf','JPN') = 27.02305794 ;
vmfb('c_Crops','a_Manuf','IND') = 28.85575104 ;
vmfb('c_Crops','a_Manuf','SSA') = 77.3711853 ;
vmfb('c_Crops','a_Manuf','ROW') = 834.68396 ;
vmfb('c_Crops','a_ForestFish','USA') = 24.87868118 ;
vmfb('c_Crops','a_ForestFish','EU_28') = 286.1177979 ;
vmfb('c_Crops','a_ForestFish','CHN') = 168.1428528 ;
vmfb('c_Crops','a_ForestFish','JPN') = 0.1466569602 ;
vmfb('c_Crops','a_ForestFish','IND') = 0.3978478014 ;
vmfb('c_Crops','a_ForestFish','SSA') = 30.43253136 ;
vmfb('c_Crops','a_ForestFish','ROW') = 301.8516541 ;
vmfb('c_Crops','a_Svces','USA') = 5333.749512 ;
vmfb('c_Crops','a_Svces','EU_28') = 9682.068359 ;
vmfb('c_Crops','a_Svces','CHN') = 1779.725586 ;
vmfb('c_Crops','a_Svces','JPN') = 1406.642822 ;
vmfb('c_Crops','a_Svces','IND') = 583.0018921 ;
vmfb('c_Crops','a_Svces','SSA') = 296.4896545 ;
vmfb('c_Crops','a_Svces','ROW') = 13054.44629 ;
vmfb('c_Livestock','a_Rice','USA') = 0.3313351274 ;
vmfb('c_Livestock','a_Rice','EU_28') = 19.95624542 ;
vmfb('c_Livestock','a_Rice','CHN') = 183.5842285 ;
vmfb('c_Livestock','a_Rice','JPN') = 2.778519869 ;
vmfb('c_Livestock','a_Rice','IND') = 31.77343941 ;
vmfb('c_Livestock','a_Rice','SSA') = 1.471567869 ;
vmfb('c_Livestock','a_Rice','ROW') = 73.94584656 ;
vmfb('c_Livestock','a_Crops','USA') = 7.041669369 ;
vmfb('c_Livestock','a_Crops','EU_28') = 705.1654053 ;
vmfb('c_Livestock','a_Crops','CHN') = 10.53478336 ;
vmfb('c_Livestock','a_Crops','JPN') = 2.19929719 ;
vmfb('c_Livestock','a_Crops','IND') = 77.37080383 ;
vmfb('c_Livestock','a_Crops','SSA') = 7.700590611 ;
vmfb('c_Livestock','a_Crops','ROW') = 160.6942291 ;
vmfb('c_Livestock','a_Livestock','USA') = 504.3702698 ;
vmfb('c_Livestock','a_Livestock','EU_28') = 177.9130707 ;
vmfb('c_Livestock','a_Livestock','CHN') = 873.6660156 ;
vmfb('c_Livestock','a_Livestock','JPN') = 29.01396942 ;
vmfb('c_Livestock','a_Livestock','IND') = 1.845086098 ;
vmfb('c_Livestock','a_Livestock','SSA') = 61.7460022 ;
vmfb('c_Livestock','a_Livestock','ROW') = 1369.815308 ;
vmfb('c_Livestock','a_FoodProc','USA') = 3565.382324 ;
vmfb('c_Livestock','a_FoodProc','EU_28') = 17673.64258 ;
vmfb('c_Livestock','a_FoodProc','CHN') = 3474.951416 ;
vmfb('c_Livestock','a_FoodProc','JPN') = 764.2854614 ;
vmfb('c_Livestock','a_FoodProc','IND') = 69.19087219 ;
vmfb('c_Livestock','a_FoodProc','SSA') = 400.9207458 ;
vmfb('c_Livestock','a_FoodProc','ROW') = 5892.241699 ;
vmfb('c_Livestock','a_Energy','USA') = 0.03263419122 ;
vmfb('c_Livestock','a_Energy','EU_28') = 15.05238438 ;
vmfb('c_Livestock','a_Energy','CHN') = 0.009749593213 ;
vmfb('c_Livestock','a_Energy','JPN') = 0.004304021131 ;
vmfb('c_Livestock','a_Energy','IND') = 0.9688591957 ;
vmfb('c_Livestock','a_Energy','SSA') = 0.656052351 ;
vmfb('c_Livestock','a_Energy','ROW') = 7.325214386 ;
vmfb('c_Livestock','a_Textiles','USA') = 503.4614868 ;
vmfb('c_Livestock','a_Textiles','EU_28') = 768.2754517 ;
vmfb('c_Livestock','a_Textiles','CHN') = 1813.217407 ;
vmfb('c_Livestock','a_Textiles','JPN') = 53.68619156 ;
vmfb('c_Livestock','a_Textiles','IND') = 165.4656219 ;
vmfb('c_Livestock','a_Textiles','SSA') = 100.3769226 ;
vmfb('c_Livestock','a_Textiles','ROW') = 2638.905518 ;
vmfb('c_Livestock','a_Chem','USA') = 56.00442886 ;
vmfb('c_Livestock','a_Chem','EU_28') = 1680.663086 ;
vmfb('c_Livestock','a_Chem','CHN') = 743.8668213 ;
vmfb('c_Livestock','a_Chem','JPN') = 4.649847507 ;
vmfb('c_Livestock','a_Chem','IND') = 70.53300476 ;
vmfb('c_Livestock','a_Chem','SSA') = 1.582032442 ;
vmfb('c_Livestock','a_Chem','ROW') = 271.7141418 ;
vmfb('c_Livestock','a_Manuf','USA') = 6.02353096 ;
vmfb('c_Livestock','a_Manuf','EU_28') = 50.40641022 ;
vmfb('c_Livestock','a_Manuf','CHN') = 93.64353943 ;
vmfb('c_Livestock','a_Manuf','JPN') = 3.50043273 ;
vmfb('c_Livestock','a_Manuf','IND') = 7.777341366 ;
vmfb('c_Livestock','a_Manuf','SSA') = 8.485945702 ;
vmfb('c_Livestock','a_Manuf','ROW') = 73.49268341 ;
vmfb('c_Livestock','a_ForestFish','USA') = 55.67956161 ;
vmfb('c_Livestock','a_ForestFish','EU_28') = 24.05260086 ;
vmfb('c_Livestock','a_ForestFish','CHN') = 7.160652161 ;
vmfb('c_Livestock','a_ForestFish','JPN') = 1.672553778 ;
vmfb('c_Livestock','a_ForestFish','IND') = 0.5842096806 ;
vmfb('c_Livestock','a_ForestFish','SSA') = 6.828686237 ;
vmfb('c_Livestock','a_ForestFish','ROW') = 121.470253 ;
vmfb('c_Livestock','a_Svces','USA') = 168.9556122 ;
vmfb('c_Livestock','a_Svces','EU_28') = 1702.651611 ;
vmfb('c_Livestock','a_Svces','CHN') = 559.2602539 ;
vmfb('c_Livestock','a_Svces','JPN') = 186.6516876 ;
vmfb('c_Livestock','a_Svces','IND') = 113.1579208 ;
vmfb('c_Livestock','a_Svces','SSA') = 120.4555664 ;
vmfb('c_Livestock','a_Svces','ROW') = 2435.917236 ;
vmfb('c_FoodProc','a_Rice','USA') = 1.565760136 ;
vmfb('c_FoodProc','a_Rice','EU_28') = 20.79820633 ;
vmfb('c_FoodProc','a_Rice','CHN') = 1250.459717 ;
vmfb('c_FoodProc','a_Rice','JPN') = 0.375479728 ;
vmfb('c_FoodProc','a_Rice','IND') = 4.201227665 ;
vmfb('c_FoodProc','a_Rice','SSA') = 23.96135521 ;
vmfb('c_FoodProc','a_Rice','ROW') = 547.5618286 ;
vmfb('c_FoodProc','a_Crops','USA') = 1.338483334 ;
vmfb('c_FoodProc','a_Crops','EU_28') = 822.3752441 ;
vmfb('c_FoodProc','a_Crops','CHN') = 6.193701267 ;
vmfb('c_FoodProc','a_Crops','JPN') = 10.69597816 ;
vmfb('c_FoodProc','a_Crops','IND') = 34.25473022 ;
vmfb('c_FoodProc','a_Crops','SSA') = 257.4931641 ;
vmfb('c_FoodProc','a_Crops','ROW') = 1740.187378 ;
vmfb('c_FoodProc','a_Livestock','USA') = 990.8588867 ;
vmfb('c_FoodProc','a_Livestock','EU_28') = 6954.958008 ;
vmfb('c_FoodProc','a_Livestock','CHN') = 1018.806152 ;
vmfb('c_FoodProc','a_Livestock','JPN') = 1262.268433 ;
vmfb('c_FoodProc','a_Livestock','IND') = 790.5405884 ;
vmfb('c_FoodProc','a_Livestock','SSA') = 469.6268616 ;
vmfb('c_FoodProc','a_Livestock','ROW') = 10098.5625 ;
vmfb('c_FoodProc','a_FoodProc','USA') = 21951.17578 ;
vmfb('c_FoodProc','a_FoodProc','EU_28') = 103471.4531 ;
vmfb('c_FoodProc','a_FoodProc','CHN') = 19420.27344 ;
vmfb('c_FoodProc','a_FoodProc','JPN') = 10384.79199 ;
vmfb('c_FoodProc','a_FoodProc','IND') = 4776.187988 ;
vmfb('c_FoodProc','a_FoodProc','SSA') = 5280.547852 ;
vmfb('c_FoodProc','a_FoodProc','ROW') = 85606.38281 ;
vmfb('c_FoodProc','a_Energy','USA') = 179.7837982 ;
vmfb('c_FoodProc','a_Energy','EU_28') = 330.4482422 ;
vmfb('c_FoodProc','a_Energy','CHN') = 82.57077026 ;
vmfb('c_FoodProc','a_Energy','JPN') = 0.6239403486 ;
vmfb('c_FoodProc','a_Energy','IND') = 13.29701519 ;
vmfb('c_FoodProc','a_Energy','SSA') = 10.25143909 ;
vmfb('c_FoodProc','a_Energy','ROW') = 207.2782288 ;
vmfb('c_FoodProc','a_Textiles','USA') = 132.4722443 ;
vmfb('c_FoodProc','a_Textiles','EU_28') = 2161.294189 ;
vmfb('c_FoodProc','a_Textiles','CHN') = 1050.846191 ;
vmfb('c_FoodProc','a_Textiles','JPN') = 122.0382004 ;
vmfb('c_FoodProc','a_Textiles','IND') = 5.404849529 ;
vmfb('c_FoodProc','a_Textiles','SSA') = 171.2855225 ;
vmfb('c_FoodProc','a_Textiles','ROW') = 2462.201416 ;
vmfb('c_FoodProc','a_Chem','USA') = 2172.630371 ;
vmfb('c_FoodProc','a_Chem','EU_28') = 13794.10449 ;
vmfb('c_FoodProc','a_Chem','CHN') = 2644.37207 ;
vmfb('c_FoodProc','a_Chem','JPN') = 380.15271 ;
vmfb('c_FoodProc','a_Chem','IND') = 144.3075104 ;
vmfb('c_FoodProc','a_Chem','SSA') = 308.0511169 ;
vmfb('c_FoodProc','a_Chem','ROW') = 3268.340088 ;
vmfb('c_FoodProc','a_Manuf','USA') = 326.2923889 ;
vmfb('c_FoodProc','a_Manuf','EU_28') = 1842.490967 ;
vmfb('c_FoodProc','a_Manuf','CHN') = 697.9867554 ;
vmfb('c_FoodProc','a_Manuf','JPN') = 72.69212341 ;
vmfb('c_FoodProc','a_Manuf','IND') = 21.85410309 ;
vmfb('c_FoodProc','a_Manuf','SSA') = 252.4618378 ;
vmfb('c_FoodProc','a_Manuf','ROW') = 1304.102051 ;
vmfb('c_FoodProc','a_ForestFish','USA') = 21.67704773 ;
vmfb('c_FoodProc','a_ForestFish','EU_28') = 290.7601318 ;
vmfb('c_FoodProc','a_ForestFish','CHN') = 142.1463776 ;
vmfb('c_FoodProc','a_ForestFish','JPN') = 155.3264771 ;
vmfb('c_FoodProc','a_ForestFish','IND') = 3.334246159 ;
vmfb('c_FoodProc','a_ForestFish','SSA') = 52.82287216 ;
vmfb('c_FoodProc','a_ForestFish','ROW') = 1314.473022 ;
vmfb('c_FoodProc','a_Svces','USA') = 15561.50879 ;
vmfb('c_FoodProc','a_Svces','EU_28') = 58026.23047 ;
vmfb('c_FoodProc','a_Svces','CHN') = 9670.125 ;
vmfb('c_FoodProc','a_Svces','JPN') = 11742.50781 ;
vmfb('c_FoodProc','a_Svces','IND') = 1030.055786 ;
vmfb('c_FoodProc','a_Svces','SSA') = 3500.069092 ;
vmfb('c_FoodProc','a_Svces','ROW') = 50242.1875 ;
vmfb('c_Energy','a_Rice','USA') = 18.32256508 ;
vmfb('c_Energy','a_Rice','EU_28') = 37.66583252 ;
vmfb('c_Energy','a_Rice','CHN') = 192.7877197 ;
vmfb('c_Energy','a_Rice','JPN') = 29.94375038 ;
vmfb('c_Energy','a_Rice','IND') = 108.6287231 ;
vmfb('c_Energy','a_Rice','SSA') = 15.77925682 ;
vmfb('c_Energy','a_Rice','ROW') = 499.3099976 ;
vmfb('c_Energy','a_Crops','USA') = 588.5562134 ;
vmfb('c_Energy','a_Crops','EU_28') = 2288.711426 ;
vmfb('c_Energy','a_Crops','CHN') = 461.1062317 ;
vmfb('c_Energy','a_Crops','JPN') = 68.88411713 ;
vmfb('c_Energy','a_Crops','IND') = 339.2537231 ;
vmfb('c_Energy','a_Crops','SSA') = 433.7507019 ;
vmfb('c_Energy','a_Crops','ROW') = 5837.991211 ;
vmfb('c_Energy','a_Livestock','USA') = 249.869751 ;
vmfb('c_Energy','a_Livestock','EU_28') = 684.1090088 ;
vmfb('c_Energy','a_Livestock','CHN') = 169.0654602 ;
vmfb('c_Energy','a_Livestock','JPN') = 11.80400276 ;
vmfb('c_Energy','a_Livestock','IND') = 48.63850021 ;
vmfb('c_Energy','a_Livestock','SSA') = 136.1577911 ;
vmfb('c_Energy','a_Livestock','ROW') = 1392.268677 ;
vmfb('c_Energy','a_FoodProc','USA') = 185.0027924 ;
vmfb('c_Energy','a_FoodProc','EU_28') = 6916.439453 ;
vmfb('c_Energy','a_FoodProc','CHN') = 484.6437988 ;
vmfb('c_Energy','a_FoodProc','JPN') = 1955.795532 ;
vmfb('c_Energy','a_FoodProc','IND') = 98.52458954 ;
vmfb('c_Energy','a_FoodProc','SSA') = 328.7005615 ;
vmfb('c_Energy','a_FoodProc','ROW') = 4448.704102 ;
vmfb('c_Energy','a_Energy','USA') = 272951.1562 ;
vmfb('c_Energy','a_Energy','EU_28') = 499649.5625 ;
vmfb('c_Energy','a_Energy','CHN') = 254478.2344 ;
vmfb('c_Energy','a_Energy','JPN') = 203121.2188 ;
vmfb('c_Energy','a_Energy','IND') = 155567.5938 ;
vmfb('c_Energy','a_Energy','SSA') = 24589.99414 ;
vmfb('c_Energy','a_Energy','ROW') = 573705.3125 ;
vmfb('c_Energy','a_Textiles','USA') = 50.10705948 ;
vmfb('c_Energy','a_Textiles','EU_28') = 1339.927612 ;
vmfb('c_Energy','a_Textiles','CHN') = 302.3904419 ;
vmfb('c_Energy','a_Textiles','JPN') = 538.541748 ;
vmfb('c_Energy','a_Textiles','IND') = 151.2874146 ;
vmfb('c_Energy','a_Textiles','SSA') = 104.3859177 ;
vmfb('c_Energy','a_Textiles','ROW') = 2196.113037 ;
vmfb('c_Energy','a_Chem','USA') = 19683.8125 ;
vmfb('c_Energy','a_Chem','EU_28') = 40114.79297 ;
vmfb('c_Energy','a_Chem','CHN') = 9476.020508 ;
vmfb('c_Energy','a_Chem','JPN') = 8437.296875 ;
vmfb('c_Energy','a_Chem','IND') = 6956.361328 ;
vmfb('c_Energy','a_Chem','SSA') = 1542.174927 ;
vmfb('c_Energy','a_Chem','ROW') = 56008.58203 ;
vmfb('c_Energy','a_Manuf','USA') = 1959.271973 ;
vmfb('c_Energy','a_Manuf','EU_28') = 33160.33984 ;
vmfb('c_Energy','a_Manuf','CHN') = 9979.984375 ;
vmfb('c_Energy','a_Manuf','JPN') = 8743.94043 ;
vmfb('c_Energy','a_Manuf','IND') = 7091.711914 ;
vmfb('c_Energy','a_Manuf','SSA') = 3880.157715 ;
vmfb('c_Energy','a_Manuf','ROW') = 40227.64844 ;
vmfb('c_Energy','a_ForestFish','USA') = 46.14966965 ;
vmfb('c_Energy','a_ForestFish','EU_28') = 1127.616455 ;
vmfb('c_Energy','a_ForestFish','CHN') = 370.9499207 ;
vmfb('c_Energy','a_ForestFish','JPN') = 211.4723511 ;
vmfb('c_Energy','a_ForestFish','IND') = 155.7019958 ;
vmfb('c_Energy','a_ForestFish','SSA') = 388.6561279 ;
vmfb('c_Energy','a_ForestFish','ROW') = 4424.075684 ;
vmfb('c_Energy','a_Svces','USA') = 34608.71094 ;
vmfb('c_Energy','a_Svces','EU_28') = 149566.0156 ;
vmfb('c_Energy','a_Svces','CHN') = 11545.47168 ;
vmfb('c_Energy','a_Svces','JPN') = 13739.17676 ;
vmfb('c_Energy','a_Svces','IND') = 4192.196289 ;
vmfb('c_Energy','a_Svces','SSA') = 22644.55469 ;
vmfb('c_Energy','a_Svces','ROW') = 196674.4062 ;
vmfb('c_Textiles','a_Rice','USA') = 20.2947979 ;
vmfb('c_Textiles','a_Rice','EU_28') = 4.915767193 ;
vmfb('c_Textiles','a_Rice','CHN') = 25.59267807 ;
vmfb('c_Textiles','a_Rice','JPN') = 46.03440475 ;
vmfb('c_Textiles','a_Rice','IND') = 19.20326233 ;
vmfb('c_Textiles','a_Rice','SSA') = 21.17428207 ;
vmfb('c_Textiles','a_Rice','ROW') = 88.09979248 ;
vmfb('c_Textiles','a_Crops','USA') = 208.9684906 ;
vmfb('c_Textiles','a_Crops','EU_28') = 465.2839661 ;
vmfb('c_Textiles','a_Crops','CHN') = 1.422719836 ;
vmfb('c_Textiles','a_Crops','JPN') = 43.18918991 ;
vmfb('c_Textiles','a_Crops','IND') = 10.91589069 ;
vmfb('c_Textiles','a_Crops','SSA') = 925.4595337 ;
vmfb('c_Textiles','a_Crops','ROW') = 1003.811707 ;
vmfb('c_Textiles','a_Livestock','USA') = 153.9068756 ;
vmfb('c_Textiles','a_Livestock','EU_28') = 148.6693878 ;
vmfb('c_Textiles','a_Livestock','CHN') = 4.126822948 ;
vmfb('c_Textiles','a_Livestock','JPN') = 11.42145824 ;
vmfb('c_Textiles','a_Livestock','IND') = 10.1493969 ;
vmfb('c_Textiles','a_Livestock','SSA') = 86.00486755 ;
vmfb('c_Textiles','a_Livestock','ROW') = 338.4919128 ;
vmfb('c_Textiles','a_FoodProc','USA') = 62.75631714 ;
vmfb('c_Textiles','a_FoodProc','EU_28') = 1500.906372 ;
vmfb('c_Textiles','a_FoodProc','CHN') = 134.8187256 ;
vmfb('c_Textiles','a_FoodProc','JPN') = 229.3548126 ;
vmfb('c_Textiles','a_FoodProc','IND') = 33.11436844 ;
vmfb('c_Textiles','a_FoodProc','SSA') = 279.6612854 ;
vmfb('c_Textiles','a_FoodProc','ROW') = 1880.789429 ;
vmfb('c_Textiles','a_Energy','USA') = 80.228302 ;
vmfb('c_Textiles','a_Energy','EU_28') = 414.3217773 ;
vmfb('c_Textiles','a_Energy','CHN') = 91.45427704 ;
vmfb('c_Textiles','a_Energy','JPN') = 47.52655411 ;
vmfb('c_Textiles','a_Energy','IND') = 17.35821915 ;
vmfb('c_Textiles','a_Energy','SSA') = 223.7957611 ;
vmfb('c_Textiles','a_Energy','ROW') = 1096.541626 ;
vmfb('c_Textiles','a_Textiles','USA') = 14978.4873 ;
vmfb('c_Textiles','a_Textiles','EU_28') = 75321.53906 ;
vmfb('c_Textiles','a_Textiles','CHN') = 24360.63281 ;
vmfb('c_Textiles','a_Textiles','JPN') = 6578.581543 ;
vmfb('c_Textiles','a_Textiles','IND') = 2834.123535 ;
vmfb('c_Textiles','a_Textiles','SSA') = 4102.339844 ;
vmfb('c_Textiles','a_Textiles','ROW') = 108530.4375 ;
vmfb('c_Textiles','a_Chem','USA') = 1175.653198 ;
vmfb('c_Textiles','a_Chem','EU_28') = 10291.66016 ;
vmfb('c_Textiles','a_Chem','CHN') = 1420.924194 ;
vmfb('c_Textiles','a_Chem','JPN') = 615.8768311 ;
vmfb('c_Textiles','a_Chem','IND') = 153.1033478 ;
vmfb('c_Textiles','a_Chem','SSA') = 146.9069366 ;
vmfb('c_Textiles','a_Chem','ROW') = 4597.234863 ;
vmfb('c_Textiles','a_Manuf','USA') = 6945.96582 ;
vmfb('c_Textiles','a_Manuf','EU_28') = 19785.10352 ;
vmfb('c_Textiles','a_Manuf','CHN') = 3883.867188 ;
vmfb('c_Textiles','a_Manuf','JPN') = 3283.089355 ;
vmfb('c_Textiles','a_Manuf','IND') = 248.3383789 ;
vmfb('c_Textiles','a_Manuf','SSA') = 1112.406128 ;
vmfb('c_Textiles','a_Manuf','ROW') = 15067.15527 ;
vmfb('c_Textiles','a_ForestFish','USA') = 68.21272278 ;
vmfb('c_Textiles','a_ForestFish','EU_28') = 394.3790894 ;
vmfb('c_Textiles','a_ForestFish','CHN') = 11.2386322 ;
vmfb('c_Textiles','a_ForestFish','JPN') = 180.6854401 ;
vmfb('c_Textiles','a_ForestFish','IND') = 58.6492424 ;
vmfb('c_Textiles','a_ForestFish','SSA') = 258.2377014 ;
vmfb('c_Textiles','a_ForestFish','ROW') = 627.9511108 ;
vmfb('c_Textiles','a_Svces','USA') = 7790.779297 ;
vmfb('c_Textiles','a_Svces','EU_28') = 31213.09375 ;
vmfb('c_Textiles','a_Svces','CHN') = 4468.146484 ;
vmfb('c_Textiles','a_Svces','JPN') = 10582.12598 ;
vmfb('c_Textiles','a_Svces','IND') = 466.8959045 ;
vmfb('c_Textiles','a_Svces','SSA') = 3504.59668 ;
vmfb('c_Textiles','a_Svces','ROW') = 29657.08203 ;
vmfb('c_Chem','a_Rice','USA') = 336.2562561 ;
vmfb('c_Chem','a_Rice','EU_28') = 78.51139832 ;
vmfb('c_Chem','a_Rice','CHN') = 874.1792603 ;
vmfb('c_Chem','a_Rice','JPN') = 337.0006409 ;
vmfb('c_Chem','a_Rice','IND') = 1452.717773 ;
vmfb('c_Chem','a_Rice','SSA') = 482.5109253 ;
vmfb('c_Chem','a_Rice','ROW') = 5471.063477 ;
vmfb('c_Chem','a_Crops','USA') = 3499.203369 ;
vmfb('c_Chem','a_Crops','EU_28') = 8561.431641 ;
vmfb('c_Chem','a_Crops','CHN') = 1808.457886 ;
vmfb('c_Chem','a_Crops','JPN') = 435.8072815 ;
vmfb('c_Chem','a_Crops','IND') = 2769.437256 ;
vmfb('c_Chem','a_Crops','SSA') = 5955.157227 ;
vmfb('c_Chem','a_Crops','ROW') = 25949.76562 ;
vmfb('c_Chem','a_Livestock','USA') = 977.9501343 ;
vmfb('c_Chem','a_Livestock','EU_28') = 2962.922119 ;
vmfb('c_Chem','a_Livestock','CHN') = 307.2036438 ;
vmfb('c_Chem','a_Livestock','JPN') = 97.19165802 ;
vmfb('c_Chem','a_Livestock','IND') = 23.8188324 ;
vmfb('c_Chem','a_Livestock','SSA') = 495.3201904 ;
vmfb('c_Chem','a_Livestock','ROW') = 6393.376465 ;
vmfb('c_Chem','a_FoodProc','USA') = 5918.024902 ;
vmfb('c_Chem','a_FoodProc','EU_28') = 25676.94141 ;
vmfb('c_Chem','a_FoodProc','CHN') = 3020.668213 ;
vmfb('c_Chem','a_FoodProc','JPN') = 1509.854858 ;
vmfb('c_Chem','a_FoodProc','IND') = 1512.082642 ;
vmfb('c_Chem','a_FoodProc','SSA') = 1778.941528 ;
vmfb('c_Chem','a_FoodProc','ROW') = 27190.25977 ;
vmfb('c_Chem','a_Energy','USA') = 3361.495117 ;
vmfb('c_Chem','a_Energy','EU_28') = 10652.88477 ;
vmfb('c_Chem','a_Energy','CHN') = 2189.808105 ;
vmfb('c_Chem','a_Energy','JPN') = 277.4888306 ;
vmfb('c_Chem','a_Energy','IND') = 4291.701172 ;
vmfb('c_Chem','a_Energy','SSA') = 2220.345459 ;
vmfb('c_Chem','a_Energy','ROW') = 24721.38281 ;
vmfb('c_Chem','a_Textiles','USA') = 4881.472168 ;
vmfb('c_Chem','a_Textiles','EU_28') = 19646.37305 ;
vmfb('c_Chem','a_Textiles','CHN') = 7451.26123 ;
vmfb('c_Chem','a_Textiles','JPN') = 975.2523193 ;
vmfb('c_Chem','a_Textiles','IND') = 6873.84668 ;
vmfb('c_Chem','a_Textiles','SSA') = 1018.010437 ;
vmfb('c_Chem','a_Textiles','ROW') = 25575.53711 ;
vmfb('c_Chem','a_Chem','USA') = 62522.20312 ;
vmfb('c_Chem','a_Chem','EU_28') = 298168.4688 ;
vmfb('c_Chem','a_Chem','CHN') = 126523.9453 ;
vmfb('c_Chem','a_Chem','JPN') = 29270.75977 ;
vmfb('c_Chem','a_Chem','IND') = 24828.85547 ;
vmfb('c_Chem','a_Chem','SSA') = 7950.755371 ;
vmfb('c_Chem','a_Chem','ROW') = 248521.7656 ;
vmfb('c_Chem','a_Manuf','USA') = 32815.58203 ;
vmfb('c_Chem','a_Manuf','EU_28') = 115286.3594 ;
vmfb('c_Chem','a_Manuf','CHN') = 54956.58594 ;
vmfb('c_Chem','a_Manuf','JPN') = 11991.78027 ;
vmfb('c_Chem','a_Manuf','IND') = 6795.350586 ;
vmfb('c_Chem','a_Manuf','SSA') = 5862.49707 ;
vmfb('c_Chem','a_Manuf','ROW') = 135011.375 ;
vmfb('c_Chem','a_ForestFish','USA') = 81.05328369 ;
vmfb('c_Chem','a_ForestFish','EU_28') = 931.3531494 ;
vmfb('c_Chem','a_ForestFish','CHN') = 222.4086609 ;
vmfb('c_Chem','a_ForestFish','JPN') = 68.33849335 ;
vmfb('c_Chem','a_ForestFish','IND') = 36.87095642 ;
vmfb('c_Chem','a_ForestFish','SSA') = 339.0991516 ;
vmfb('c_Chem','a_ForestFish','ROW') = 1960.423096 ;
vmfb('c_Chem','a_Svces','USA') = 68209.16406 ;
vmfb('c_Chem','a_Svces','EU_28') = 219728.7969 ;
vmfb('c_Chem','a_Svces','CHN') = 29939.66016 ;
vmfb('c_Chem','a_Svces','JPN') = 22922.35156 ;
vmfb('c_Chem','a_Svces','IND') = 4269.57373 ;
vmfb('c_Chem','a_Svces','SSA') = 10201.04297 ;
vmfb('c_Chem','a_Svces','ROW') = 173757.4531 ;
vmfb('c_Manuf','a_Rice','USA') = 20.11031914 ;
vmfb('c_Manuf','a_Rice','EU_28') = 64.21290588 ;
vmfb('c_Manuf','a_Rice','CHN') = 381.1011658 ;
vmfb('c_Manuf','a_Rice','JPN') = 19.22476387 ;
vmfb('c_Manuf','a_Rice','IND') = 41.41705704 ;
vmfb('c_Manuf','a_Rice','SSA') = 127.2403412 ;
vmfb('c_Manuf','a_Rice','ROW') = 1244.398438 ;
vmfb('c_Manuf','a_Crops','USA') = 1311.694702 ;
vmfb('c_Manuf','a_Crops','EU_28') = 2980.202637 ;
vmfb('c_Manuf','a_Crops','CHN') = 117.2537003 ;
vmfb('c_Manuf','a_Crops','JPN') = 46.96316147 ;
vmfb('c_Manuf','a_Crops','IND') = 38.64530945 ;
vmfb('c_Manuf','a_Crops','SSA') = 3815.349121 ;
vmfb('c_Manuf','a_Crops','ROW') = 5243.526855 ;
vmfb('c_Manuf','a_Livestock','USA') = 809.3516846 ;
vmfb('c_Manuf','a_Livestock','EU_28') = 1215.092041 ;
vmfb('c_Manuf','a_Livestock','CHN') = 145.132431 ;
vmfb('c_Manuf','a_Livestock','JPN') = 30.01488495 ;
vmfb('c_Manuf','a_Livestock','IND') = 26.26413155 ;
vmfb('c_Manuf','a_Livestock','SSA') = 478.7442627 ;
vmfb('c_Manuf','a_Livestock','ROW') = 3133.210205 ;
vmfb('c_Manuf','a_FoodProc','USA') = 3333.51123 ;
vmfb('c_Manuf','a_FoodProc','EU_28') = 25038.70703 ;
vmfb('c_Manuf','a_FoodProc','CHN') = 3251.401611 ;
vmfb('c_Manuf','a_FoodProc','JPN') = 1122.098511 ;
vmfb('c_Manuf','a_FoodProc','IND') = 986.8783569 ;
vmfb('c_Manuf','a_FoodProc','SSA') = 3769.464844 ;
vmfb('c_Manuf','a_FoodProc','ROW') = 28327.23242 ;
vmfb('c_Manuf','a_Energy','USA') = 10298.84375 ;
vmfb('c_Manuf','a_Energy','EU_28') = 22295.45312 ;
vmfb('c_Manuf','a_Energy','CHN') = 12090.14746 ;
vmfb('c_Manuf','a_Energy','JPN') = 415.4759827 ;
vmfb('c_Manuf','a_Energy','IND') = 3880.183594 ;
vmfb('c_Manuf','a_Energy','SSA') = 9165.574219 ;
vmfb('c_Manuf','a_Energy','ROW') = 99231.08594 ;
vmfb('c_Manuf','a_Textiles','USA') = 1881.356079 ;
vmfb('c_Manuf','a_Textiles','EU_28') = 10124.72168 ;
vmfb('c_Manuf','a_Textiles','CHN') = 2826.789795 ;
vmfb('c_Manuf','a_Textiles','JPN') = 133.351944 ;
vmfb('c_Manuf','a_Textiles','IND') = 1146.227417 ;
vmfb('c_Manuf','a_Textiles','SSA') = 982.229187 ;
vmfb('c_Manuf','a_Textiles','ROW') = 8989.207031 ;
vmfb('c_Manuf','a_Chem','USA') = 8435.605469 ;
vmfb('c_Manuf','a_Chem','EU_28') = 42994.82812 ;
vmfb('c_Manuf','a_Chem','CHN') = 11495.83398 ;
vmfb('c_Manuf','a_Chem','JPN') = 1721.378052 ;
vmfb('c_Manuf','a_Chem','IND') = 2053.82666 ;
vmfb('c_Manuf','a_Chem','SSA') = 2092.628662 ;
vmfb('c_Manuf','a_Chem','ROW') = 36320.0625 ;
vmfb('c_Manuf','a_Manuf','USA') = 402664.4375 ;
vmfb('c_Manuf','a_Manuf','EU_28') = 1327404.625 ;
vmfb('c_Manuf','a_Manuf','CHN') = 689625.1875 ;
vmfb('c_Manuf','a_Manuf','JPN') = 171939.7969 ;
vmfb('c_Manuf','a_Manuf','IND') = 104589.0625 ;
vmfb('c_Manuf','a_Manuf','SSA') = 36822.12891 ;
vmfb('c_Manuf','a_Manuf','ROW') = 1293633.875 ;
vmfb('c_Manuf','a_ForestFish','USA') = 169.4353485 ;
vmfb('c_Manuf','a_ForestFish','EU_28') = 2005.832886 ;
vmfb('c_Manuf','a_ForestFish','CHN') = 323.9096069 ;
vmfb('c_Manuf','a_ForestFish','JPN') = 136.2385254 ;
vmfb('c_Manuf','a_ForestFish','IND') = 560.2785034 ;
vmfb('c_Manuf','a_ForestFish','SSA') = 1745.879028 ;
vmfb('c_Manuf','a_ForestFish','ROW') = 4586.989746 ;
vmfb('c_Manuf','a_Svces','USA') = 221770.5938 ;
vmfb('c_Manuf','a_Svces','EU_28') = 488908.3438 ;
vmfb('c_Manuf','a_Svces','CHN') = 103427.5 ;
vmfb('c_Manuf','a_Svces','JPN') = 49196.83203 ;
vmfb('c_Manuf','a_Svces','IND') = 40041.47266 ;
vmfb('c_Manuf','a_Svces','SSA') = 51459.10547 ;
vmfb('c_Manuf','a_Svces','ROW') = 688522.5 ;
vmfb('c_ForestFish','a_Rice','USA') = 0.0005165192997 ;
vmfb('c_ForestFish','a_Rice','EU_28') = 5.427220345 ;
vmfb('c_ForestFish','a_Rice','CHN') = 382.945282 ;
vmfb('c_ForestFish','a_Rice','JPN') = 0.03454145789 ;
vmfb('c_ForestFish','a_Rice','IND') = 0.06662608683 ;
vmfb('c_ForestFish','a_Rice','SSA') = 0.07196111232 ;
vmfb('c_ForestFish','a_Rice','ROW') = 12.7036562 ;
vmfb('c_ForestFish','a_Crops','USA') = 0.002109101973 ;
vmfb('c_ForestFish','a_Crops','EU_28') = 15.91812801 ;
vmfb('c_ForestFish','a_Crops','CHN') = 0.8540969491 ;
vmfb('c_ForestFish','a_Crops','JPN') = 1.064346075 ;
vmfb('c_ForestFish','a_Crops','IND') = 0.08790004253 ;
vmfb('c_ForestFish','a_Crops','SSA') = 2.998293877 ;
vmfb('c_ForestFish','a_Crops','ROW') = 17.12010956 ;
vmfb('c_ForestFish','a_Livestock','USA') = 0.005251294933 ;
vmfb('c_ForestFish','a_Livestock','EU_28') = 9.774841309 ;
vmfb('c_ForestFish','a_Livestock','CHN') = 3.903503656 ;
vmfb('c_ForestFish','a_Livestock','JPN') = 0.006889794953 ;
vmfb('c_ForestFish','a_Livestock','IND') = 1.666040063 ;
vmfb('c_ForestFish','a_Livestock','SSA') = 1.017438293 ;
vmfb('c_ForestFish','a_Livestock','ROW') = 64.24167633 ;
vmfb('c_ForestFish','a_FoodProc','USA') = 1618.549561 ;
vmfb('c_ForestFish','a_FoodProc','EU_28') = 5035.792969 ;
vmfb('c_ForestFish','a_FoodProc','CHN') = 930.5136108 ;
vmfb('c_ForestFish','a_FoodProc','JPN') = 1428.753662 ;
vmfb('c_ForestFish','a_FoodProc','IND') = 42.08295441 ;
vmfb('c_ForestFish','a_FoodProc','SSA') = 90.64836884 ;
vmfb('c_ForestFish','a_FoodProc','ROW') = 2854.184326 ;
vmfb('c_ForestFish','a_Energy','USA') = 0.2213080674 ;
vmfb('c_ForestFish','a_Energy','EU_28') = 61.9907608 ;
vmfb('c_ForestFish','a_Energy','CHN') = 29.10705566 ;
vmfb('c_ForestFish','a_Energy','JPN') = 0.04829773307 ;
vmfb('c_ForestFish','a_Energy','IND') = 5.299188137 ;
vmfb('c_ForestFish','a_Energy','SSA') = 0.8115335703 ;
vmfb('c_ForestFish','a_Energy','ROW') = 44.48962784 ;
vmfb('c_ForestFish','a_Textiles','USA') = 16.28324699 ;
vmfb('c_ForestFish','a_Textiles','EU_28') = 115.5417633 ;
vmfb('c_ForestFish','a_Textiles','CHN') = 85.78461456 ;
vmfb('c_ForestFish','a_Textiles','JPN') = 2.213940382 ;
vmfb('c_ForestFish','a_Textiles','IND') = 4.083742619 ;
vmfb('c_ForestFish','a_Textiles','SSA') = 0.720733583 ;
vmfb('c_ForestFish','a_Textiles','ROW') = 14.02999783 ;
vmfb('c_ForestFish','a_Chem','USA') = 337.9868164 ;
vmfb('c_ForestFish','a_Chem','EU_28') = 379.1218872 ;
vmfb('c_ForestFish','a_Chem','CHN') = 2843.569824 ;
vmfb('c_ForestFish','a_Chem','JPN') = 18.88695145 ;
vmfb('c_ForestFish','a_Chem','IND') = 27.8359642 ;
vmfb('c_ForestFish','a_Chem','SSA') = 3.618969202 ;
vmfb('c_ForestFish','a_Chem','ROW') = 320.9053955 ;
vmfb('c_ForestFish','a_Manuf','USA') = 27.3647728 ;
vmfb('c_ForestFish','a_Manuf','EU_28') = 4094.96582 ;
vmfb('c_ForestFish','a_Manuf','CHN') = 5650.589355 ;
vmfb('c_ForestFish','a_Manuf','JPN') = 593.2780151 ;
vmfb('c_ForestFish','a_Manuf','IND') = 586.4437866 ;
vmfb('c_ForestFish','a_Manuf','SSA') = 46.62025833 ;
vmfb('c_ForestFish','a_Manuf','ROW') = 2173.761963 ;
vmfb('c_ForestFish','a_ForestFish','USA') = 11.03799915 ;
vmfb('c_ForestFish','a_ForestFish','EU_28') = 903.4544067 ;
vmfb('c_ForestFish','a_ForestFish','CHN') = 885.7251587 ;
vmfb('c_ForestFish','a_ForestFish','JPN') = 206.5101013 ;
vmfb('c_ForestFish','a_ForestFish','IND') = 24.38248253 ;
vmfb('c_ForestFish','a_ForestFish','SSA') = 8.472437859 ;
vmfb('c_ForestFish','a_ForestFish','ROW') = 943.2375488 ;
vmfb('c_ForestFish','a_Svces','USA') = 791.9316406 ;
vmfb('c_ForestFish','a_Svces','EU_28') = 2597.390381 ;
vmfb('c_ForestFish','a_Svces','CHN') = 2482.736816 ;
vmfb('c_ForestFish','a_Svces','JPN') = 582.6635132 ;
vmfb('c_ForestFish','a_Svces','IND') = 696.6398315 ;
vmfb('c_ForestFish','a_Svces','SSA') = 8.406027794 ;
vmfb('c_ForestFish','a_Svces','ROW') = 1787.197144 ;
vmfb('c_Svces','a_Rice','USA') = 85.67443085 ;
vmfb('c_Svces','a_Rice','EU_28') = 87.76124573 ;
vmfb('c_Svces','a_Rice','CHN') = 1433.787598 ;
vmfb('c_Svces','a_Rice','JPN') = 150.2182159 ;
vmfb('c_Svces','a_Rice','IND') = 137.4499054 ;
vmfb('c_Svces','a_Rice','SSA') = 105.7520065 ;
vmfb('c_Svces','a_Rice','ROW') = 674.6094971 ;
vmfb('c_Svces','a_Crops','USA') = 522.7489014 ;
vmfb('c_Svces','a_Crops','EU_28') = 2901.723389 ;
vmfb('c_Svces','a_Crops','CHN') = 342.2568359 ;
vmfb('c_Svces','a_Crops','JPN') = 83.32379913 ;
vmfb('c_Svces','a_Crops','IND') = 114.7512817 ;
vmfb('c_Svces','a_Crops','SSA') = 916.3683472 ;
vmfb('c_Svces','a_Crops','ROW') = 3172.065186 ;
vmfb('c_Svces','a_Livestock','USA') = 304.0444946 ;
vmfb('c_Svces','a_Livestock','EU_28') = 1552.223145 ;
vmfb('c_Svces','a_Livestock','CHN') = 620.1569214 ;
vmfb('c_Svces','a_Livestock','JPN') = 123.1424866 ;
vmfb('c_Svces','a_Livestock','IND') = 121.7462769 ;
vmfb('c_Svces','a_Livestock','SSA') = 388.288147 ;
vmfb('c_Svces','a_Livestock','ROW') = 1701.644043 ;
vmfb('c_Svces','a_FoodProc','USA') = 3781.224121 ;
vmfb('c_Svces','a_FoodProc','EU_28') = 40634.24609 ;
vmfb('c_Svces','a_FoodProc','CHN') = 9207.266602 ;
vmfb('c_Svces','a_FoodProc','JPN') = 1507.550171 ;
vmfb('c_Svces','a_FoodProc','IND') = 1215.53418 ;
vmfb('c_Svces','a_FoodProc','SSA') = 2425.797363 ;
vmfb('c_Svces','a_FoodProc','ROW') = 15957.27051 ;
vmfb('c_Svces','a_Energy','USA') = 5807.34375 ;
vmfb('c_Svces','a_Energy','EU_28') = 12724.19336 ;
vmfb('c_Svces','a_Energy','CHN') = 6266.917969 ;
vmfb('c_Svces','a_Energy','JPN') = 3038.395508 ;
vmfb('c_Svces','a_Energy','IND') = 1494.130249 ;
vmfb('c_Svces','a_Energy','SSA') = 4639.871094 ;
vmfb('c_Svces','a_Energy','ROW') = 37208.80469 ;
vmfb('c_Svces','a_Textiles','USA') = 639.7800903 ;
vmfb('c_Svces','a_Textiles','EU_28') = 11591.61719 ;
vmfb('c_Svces','a_Textiles','CHN') = 8195.265625 ;
vmfb('c_Svces','a_Textiles','JPN') = 214.0194244 ;
vmfb('c_Svces','a_Textiles','IND') = 1621.039673 ;
vmfb('c_Svces','a_Textiles','SSA') = 774.8310547 ;
vmfb('c_Svces','a_Textiles','ROW') = 7962.809082 ;
vmfb('c_Svces','a_Chem','USA') = 7133.401855 ;
vmfb('c_Svces','a_Chem','EU_28') = 64703.67578 ;
vmfb('c_Svces','a_Chem','CHN') = 17251.25781 ;
vmfb('c_Svces','a_Chem','JPN') = 2287.093994 ;
vmfb('c_Svces','a_Chem','IND') = 802.8878784 ;
vmfb('c_Svces','a_Chem','SSA') = 1067.646851 ;
vmfb('c_Svces','a_Chem','ROW') = 23961.54297 ;
vmfb('c_Svces','a_Manuf','USA') = 20322.4668 ;
vmfb('c_Svces','a_Manuf','EU_28') = 188260.0312 ;
vmfb('c_Svces','a_Manuf','CHN') = 61344.69922 ;
vmfb('c_Svces','a_Manuf','JPN') = 11280.93945 ;
vmfb('c_Svces','a_Manuf','IND') = 5413.531738 ;
vmfb('c_Svces','a_Manuf','SSA') = 6236.356934 ;
vmfb('c_Svces','a_Manuf','ROW') = 86306.26562 ;
vmfb('c_Svces','a_ForestFish','USA') = 62.22806931 ;
vmfb('c_Svces','a_ForestFish','EU_28') = 1177.484619 ;
vmfb('c_Svces','a_ForestFish','CHN') = 822.1522827 ;
vmfb('c_Svces','a_ForestFish','JPN') = 98.89459229 ;
vmfb('c_Svces','a_ForestFish','IND') = 145.1917114 ;
vmfb('c_Svces','a_ForestFish','SSA') = 975.3704224 ;
vmfb('c_Svces','a_ForestFish','ROW') = 2712.569336 ;
vmfb('c_Svces','a_Svces','USA') = 218014.0312 ;
vmfb('c_Svces','a_Svces','EU_28') = 900785.3125 ;
vmfb('c_Svces','a_Svces','CHN') = 113669.9453 ;
vmfb('c_Svces','a_Svces','JPN') = 63960.15625 ;
vmfb('c_Svces','a_Svces','IND') = 19290.59766 ;
vmfb('c_Svces','a_Svces','SSA') = 32529.91406 ;
vmfb('c_Svces','a_Svces','ROW') = 523478.75 ;

* vmfp data (700 cells)
vmfp('c_Rice','a_Rice','USA') = 0.7065551281 ;
vmfp('c_Rice','a_Rice','EU_28') = 52.85433197 ;
vmfp('c_Rice','a_Rice','CHN') = 105.066185 ;
vmfp('c_Rice','a_Rice','JPN') = 8.620189667 ;
vmfp('c_Rice','a_Rice','IND') = 4.679053307 ;
vmfp('c_Rice','a_Rice','SSA') = 102.5580597 ;
vmfp('c_Rice','a_Rice','ROW') = 987.479248 ;
vmfp('c_Rice','a_Crops','USA') = 0.6139993072 ;
vmfp('c_Rice','a_Crops','EU_28') = 82.22467041 ;
vmfp('c_Rice','a_Crops','CHN') = 0.7203772664 ;
vmfp('c_Rice','a_Crops','JPN') = 0.02912904508 ;
vmfp('c_Rice','a_Crops','IND') = 0.06653100252 ;
vmfp('c_Rice','a_Crops','SSA') = 44.75598145 ;
vmfp('c_Rice','a_Crops','ROW') = 132.4766235 ;
vmfp('c_Rice','a_Livestock','USA') = 1.837201953 ;
vmfp('c_Rice','a_Livestock','EU_28') = 11.47781658 ;
vmfp('c_Rice','a_Livestock','CHN') = 1.659554482 ;
vmfp('c_Rice','a_Livestock','JPN') = 0.2400803268 ;
vmfp('c_Rice','a_Livestock','IND') = 0.0701385662 ;
vmfp('c_Rice','a_Livestock','SSA') = 23.03723145 ;
vmfp('c_Rice','a_Livestock','ROW') = 213.5932159 ;
vmfp('c_Rice','a_FoodProc','USA') = 90.26128387 ;
vmfp('c_Rice','a_FoodProc','EU_28') = 847.0828247 ;
vmfp('c_Rice','a_FoodProc','CHN') = 1287.502319 ;
vmfp('c_Rice','a_FoodProc','JPN') = 203.3049164 ;
vmfp('c_Rice','a_FoodProc','IND') = 4.29333353 ;
vmfp('c_Rice','a_FoodProc','SSA') = 795.2422485 ;
vmfp('c_Rice','a_FoodProc','ROW') = 4932.085938 ;
vmfp('c_Rice','a_Energy','USA') = 0.291282177 ;
vmfp('c_Rice','a_Energy','EU_28') = 1.018571258 ;
vmfp('c_Rice','a_Energy','CHN') = 0.3523548245 ;
vmfp('c_Rice','a_Energy','JPN') = 0.03978069872 ;
vmfp('c_Rice','a_Energy','IND') = 0.04016080126 ;
vmfp('c_Rice','a_Energy','SSA') = 0.1618524045 ;
vmfp('c_Rice','a_Energy','ROW') = 6.47841835 ;
vmfp('c_Rice','a_Textiles','USA') = 0.1362916529 ;
vmfp('c_Rice','a_Textiles','EU_28') = 2.47844553 ;
vmfp('c_Rice','a_Textiles','CHN') = 2.832848549 ;
vmfp('c_Rice','a_Textiles','JPN') = 0.0164283216 ;
vmfp('c_Rice','a_Textiles','IND') = 0.03808928654 ;
vmfp('c_Rice','a_Textiles','SSA') = 11.61162186 ;
vmfp('c_Rice','a_Textiles','ROW') = 26.13703346 ;
vmfp('c_Rice','a_Chem','USA') = 1.467492104 ;
vmfp('c_Rice','a_Chem','EU_28') = 10.40040016 ;
vmfp('c_Rice','a_Chem','CHN') = 6.289809227 ;
vmfp('c_Rice','a_Chem','JPN') = 0.3991107345 ;
vmfp('c_Rice','a_Chem','IND') = 0.05980644003 ;
vmfp('c_Rice','a_Chem','SSA') = 12.37020397 ;
vmfp('c_Rice','a_Chem','ROW') = 35.79909515 ;
vmfp('c_Rice','a_Manuf','USA') = 1.665459394 ;
vmfp('c_Rice','a_Manuf','EU_28') = 14.94687271 ;
vmfp('c_Rice','a_Manuf','CHN') = 3.386832476 ;
vmfp('c_Rice','a_Manuf','JPN') = 0.4888082445 ;
vmfp('c_Rice','a_Manuf','IND') = 0.113636829 ;
vmfp('c_Rice','a_Manuf','SSA') = 14.90482807 ;
vmfp('c_Rice','a_Manuf','ROW') = 28.42863846 ;
vmfp('c_Rice','a_ForestFish','USA') = 0.05360938609 ;
vmfp('c_Rice','a_ForestFish','EU_28') = 3.104716063 ;
vmfp('c_Rice','a_ForestFish','CHN') = 3.700619221 ;
vmfp('c_Rice','a_ForestFish','JPN') = 0.5600473285 ;
vmfp('c_Rice','a_ForestFish','IND') = 0.06360900402 ;
vmfp('c_Rice','a_ForestFish','SSA') = 2.983855247 ;
vmfp('c_Rice','a_ForestFish','ROW') = 26.83134651 ;
vmfp('c_Rice','a_Svces','USA') = 174.9467468 ;
vmfp('c_Rice','a_Svces','EU_28') = 768.3307495 ;
vmfp('c_Rice','a_Svces','CHN') = 52.5831871 ;
vmfp('c_Rice','a_Svces','JPN') = 200.3289185 ;
vmfp('c_Rice','a_Svces','IND') = 1.489072561 ;
vmfp('c_Rice','a_Svces','SSA') = 332.9272461 ;
vmfp('c_Rice','a_Svces','ROW') = 1376.220947 ;
vmfp('c_Crops','a_Rice','USA') = 61.68069077 ;
vmfp('c_Crops','a_Rice','EU_28') = 31.70129967 ;
vmfp('c_Crops','a_Rice','CHN') = 3657.984131 ;
vmfp('c_Crops','a_Rice','JPN') = 344.1785583 ;
vmfp('c_Crops','a_Rice','IND') = 31.89720535 ;
vmfp('c_Crops','a_Rice','SSA') = 41.86724854 ;
vmfp('c_Crops','a_Rice','ROW') = 2329.254639 ;
vmfp('c_Crops','a_Crops','USA') = 574.2667847 ;
vmfp('c_Crops','a_Crops','EU_28') = 3280.215088 ;
vmfp('c_Crops','a_Crops','CHN') = 1228.359985 ;
vmfp('c_Crops','a_Crops','JPN') = 237.1686859 ;
vmfp('c_Crops','a_Crops','IND') = 237.6042938 ;
vmfp('c_Crops','a_Crops','SSA') = 444.7595215 ;
vmfp('c_Crops','a_Crops','ROW') = 5695.249512 ;
vmfp('c_Crops','a_Livestock','USA') = 869.3125 ;
vmfp('c_Crops','a_Livestock','EU_28') = 4062.385254 ;
vmfp('c_Crops','a_Livestock','CHN') = 1535.758789 ;
vmfp('c_Crops','a_Livestock','JPN') = 686.8735352 ;
vmfp('c_Crops','a_Livestock','IND') = 327.7445068 ;
vmfp('c_Crops','a_Livestock','SSA') = 544.3278809 ;
vmfp('c_Crops','a_Livestock','ROW') = 13505.42871 ;
vmfp('c_Crops','a_FoodProc','USA') = 13406.59277 ;
vmfp('c_Crops','a_FoodProc','EU_28') = 62253.50391 ;
vmfp('c_Crops','a_FoodProc','CHN') = 26102.07227 ;
vmfp('c_Crops','a_FoodProc','JPN') = 13591.8457 ;
vmfp('c_Crops','a_FoodProc','IND') = 2293.484375 ;
vmfp('c_Crops','a_FoodProc','SSA') = 4209.642578 ;
vmfp('c_Crops','a_FoodProc','ROW') = 88680.42188 ;
vmfp('c_Crops','a_Energy','USA') = 1.868916273 ;
vmfp('c_Crops','a_Energy','EU_28') = 83.19335938 ;
vmfp('c_Crops','a_Energy','CHN') = 1.856083393 ;
vmfp('c_Crops','a_Energy','JPN') = 0.06100222841 ;
vmfp('c_Crops','a_Energy','IND') = 3.147494793 ;
vmfp('c_Crops','a_Energy','SSA') = 2.794927597 ;
vmfp('c_Crops','a_Energy','ROW') = 73.90055847 ;
vmfp('c_Crops','a_Textiles','USA') = 131.1270142 ;
vmfp('c_Crops','a_Textiles','EU_28') = 504.9653625 ;
vmfp('c_Crops','a_Textiles','CHN') = 5229.658691 ;
vmfp('c_Crops','a_Textiles','JPN') = 134.6130066 ;
vmfp('c_Crops','a_Textiles','IND') = 558.1345825 ;
vmfp('c_Crops','a_Textiles','SSA') = 159.433548 ;
vmfp('c_Crops','a_Textiles','ROW') = 7816.756836 ;
vmfp('c_Crops','a_Chem','USA') = 297.1620178 ;
vmfp('c_Crops','a_Chem','EU_28') = 2400.393555 ;
vmfp('c_Crops','a_Chem','CHN') = 1352.125366 ;
vmfp('c_Crops','a_Chem','JPN') = 1079.193359 ;
vmfp('c_Crops','a_Chem','IND') = 363.2119141 ;
vmfp('c_Crops','a_Chem','SSA') = 44.09304428 ;
vmfp('c_Crops','a_Chem','ROW') = 2843.251221 ;
vmfp('c_Crops','a_Manuf','USA') = 69.25467682 ;
vmfp('c_Crops','a_Manuf','EU_28') = 526.130188 ;
vmfp('c_Crops','a_Manuf','CHN') = 699.8189087 ;
vmfp('c_Crops','a_Manuf','JPN') = 27.98955727 ;
vmfp('c_Crops','a_Manuf','IND') = 28.8558979 ;
vmfp('c_Crops','a_Manuf','SSA') = 78.66275787 ;
vmfp('c_Crops','a_Manuf','ROW') = 840.7092285 ;
vmfp('c_Crops','a_ForestFish','USA') = 24.95077705 ;
vmfp('c_Crops','a_ForestFish','EU_28') = 288.0745544 ;
vmfp('c_Crops','a_ForestFish','CHN') = 187.5161896 ;
vmfp('c_Crops','a_ForestFish','JPN') = 0.1466569602 ;
vmfp('c_Crops','a_ForestFish','IND') = 0.3978477716 ;
vmfp('c_Crops','a_ForestFish','SSA') = 31.27821159 ;
vmfp('c_Crops','a_ForestFish','ROW') = 307.8482361 ;
vmfp('c_Crops','a_Svces','USA') = 5379.783203 ;
vmfp('c_Crops','a_Svces','EU_28') = 9938.574219 ;
vmfp('c_Crops','a_Svces','CHN') = 1983.950317 ;
vmfp('c_Crops','a_Svces','JPN') = 1453.039307 ;
vmfp('c_Crops','a_Svces','IND') = 583.0806885 ;
vmfp('c_Crops','a_Svces','SSA') = 302.434967 ;
vmfp('c_Crops','a_Svces','ROW') = 13309.74902 ;
vmfp('c_Livestock','a_Rice','USA') = 0.3313351274 ;
vmfp('c_Livestock','a_Rice','EU_28') = 19.95464897 ;
vmfp('c_Livestock','a_Rice','CHN') = 202.9416809 ;
vmfp('c_Livestock','a_Rice','JPN') = 2.765560389 ;
vmfp('c_Livestock','a_Rice','IND') = 29.13083649 ;
vmfp('c_Livestock','a_Rice','SSA') = 1.491255283 ;
vmfp('c_Livestock','a_Rice','ROW') = 73.79886627 ;
vmfp('c_Livestock','a_Crops','USA') = 6.792670727 ;
vmfp('c_Livestock','a_Crops','EU_28') = 694.4346313 ;
vmfp('c_Livestock','a_Crops','CHN') = 10.36294556 ;
vmfp('c_Livestock','a_Crops','JPN') = 2.184827566 ;
vmfp('c_Livestock','a_Crops','IND') = 51.12521362 ;
vmfp('c_Livestock','a_Crops','SSA') = 7.807704926 ;
vmfp('c_Livestock','a_Crops','ROW') = 161.3887482 ;
vmfp('c_Livestock','a_Livestock','USA') = 491.7279053 ;
vmfp('c_Livestock','a_Livestock','EU_28') = 171.8477173 ;
vmfp('c_Livestock','a_Livestock','CHN') = 861.6751709 ;
vmfp('c_Livestock','a_Livestock','JPN') = 28.79950905 ;
vmfp('c_Livestock','a_Livestock','IND') = 1.737659097 ;
vmfp('c_Livestock','a_Livestock','SSA') = 62.29882431 ;
vmfp('c_Livestock','a_Livestock','ROW') = 1370.304443 ;
vmfp('c_Livestock','a_FoodProc','USA') = 3566.437256 ;
vmfp('c_Livestock','a_FoodProc','EU_28') = 17854.66797 ;
vmfp('c_Livestock','a_FoodProc','CHN') = 3845.033447 ;
vmfp('c_Livestock','a_FoodProc','JPN') = 796.3191528 ;
vmfp('c_Livestock','a_FoodProc','IND') = 69.19085693 ;
vmfp('c_Livestock','a_FoodProc','SSA') = 405.7647095 ;
vmfp('c_Livestock','a_FoodProc','ROW') = 5942.252441 ;
vmfp('c_Livestock','a_Energy','USA') = 0.03263419122 ;
vmfp('c_Livestock','a_Energy','EU_28') = 15.10137653 ;
vmfp('c_Livestock','a_Energy','CHN') = 0.009749593213 ;
vmfp('c_Livestock','a_Energy','JPN') = 0.004304021131 ;
vmfp('c_Livestock','a_Energy','IND') = 0.9688591957 ;
vmfp('c_Livestock','a_Energy','SSA') = 0.6612222195 ;
vmfp('c_Livestock','a_Energy','ROW') = 7.367706776 ;
vmfp('c_Livestock','a_Textiles','USA') = 503.5314026 ;
vmfp('c_Livestock','a_Textiles','EU_28') = 781.8422241 ;
vmfp('c_Livestock','a_Textiles','CHN') = 2006.832397 ;
vmfp('c_Livestock','a_Textiles','JPN') = 55.38511276 ;
vmfp('c_Livestock','a_Textiles','IND') = 165.4656982 ;
vmfp('c_Livestock','a_Textiles','SSA') = 100.4133606 ;
vmfp('c_Livestock','a_Textiles','ROW') = 2682.928223 ;
vmfp('c_Livestock','a_Chem','USA') = 56.02325058 ;
vmfp('c_Livestock','a_Chem','EU_28') = 1698.406372 ;
vmfp('c_Livestock','a_Chem','CHN') = 823.2930908 ;
vmfp('c_Livestock','a_Chem','JPN') = 4.777040005 ;
vmfp('c_Livestock','a_Chem','IND') = 70.54762268 ;
vmfp('c_Livestock','a_Chem','SSA') = 1.588686228 ;
vmfp('c_Livestock','a_Chem','ROW') = 276.2444458 ;
vmfp('c_Livestock','a_Manuf','USA') = 6.025666714 ;
vmfp('c_Livestock','a_Manuf','EU_28') = 51.01792908 ;
vmfp('c_Livestock','a_Manuf','CHN') = 102.9484177 ;
vmfp('c_Livestock','a_Manuf','JPN') = 3.584971666 ;
vmfp('c_Livestock','a_Manuf','IND') = 7.777384281 ;
vmfp('c_Livestock','a_Manuf','SSA') = 8.588720322 ;
vmfp('c_Livestock','a_Manuf','ROW') = 73.78676605 ;
vmfp('c_Livestock','a_ForestFish','USA') = 55.68709946 ;
vmfp('c_Livestock','a_ForestFish','EU_28') = 24.20640755 ;
vmfp('c_Livestock','a_ForestFish','CHN') = 7.914344311 ;
vmfp('c_Livestock','a_ForestFish','JPN') = 1.672553778 ;
vmfp('c_Livestock','a_ForestFish','IND') = 0.5842096806 ;
vmfp('c_Livestock','a_ForestFish','SSA') = 6.95042944 ;
vmfp('c_Livestock','a_ForestFish','ROW') = 121.8332596 ;
vmfp('c_Livestock','a_Svces','USA') = 169.0878143 ;
vmfp('c_Livestock','a_Svces','EU_28') = 1750.740112 ;
vmfp('c_Livestock','a_Svces','CHN') = 618.5267334 ;
vmfp('c_Livestock','a_Svces','JPN') = 193.1795654 ;
vmfp('c_Livestock','a_Svces','IND') = 113.1633072 ;
vmfp('c_Livestock','a_Svces','SSA') = 123.0555954 ;
vmfp('c_Livestock','a_Svces','ROW') = 2462.956055 ;
vmfp('c_FoodProc','a_Rice','USA') = 1.566532612 ;
vmfp('c_FoodProc','a_Rice','EU_28') = 20.78479767 ;
vmfp('c_FoodProc','a_Rice','CHN') = 1367.242554 ;
vmfp('c_FoodProc','a_Rice','JPN') = 0.375479728 ;
vmfp('c_FoodProc','a_Rice','IND') = 4.061373234 ;
vmfp('c_FoodProc','a_Rice','SSA') = 24.1648922 ;
vmfp('c_FoodProc','a_Rice','ROW') = 560.1956177 ;
vmfp('c_FoodProc','a_Crops','USA') = 1.322862148 ;
vmfp('c_FoodProc','a_Crops','EU_28') = 810.519043 ;
vmfp('c_FoodProc','a_Crops','CHN') = 6.088799953 ;
vmfp('c_FoodProc','a_Crops','JPN') = 10.61696339 ;
vmfp('c_FoodProc','a_Crops','IND') = 22.86054039 ;
vmfp('c_FoodProc','a_Crops','SSA') = 269.2295532 ;
vmfp('c_FoodProc','a_Crops','ROW') = 1711.512329 ;
vmfp('c_FoodProc','a_Livestock','USA') = 965.9202881 ;
vmfp('c_FoodProc','a_Livestock','EU_28') = 6761.60498 ;
vmfp('c_FoodProc','a_Livestock','CHN') = 1006.856812 ;
vmfp('c_FoodProc','a_Livestock','JPN') = 1252.810303 ;
vmfp('c_FoodProc','a_Livestock','IND') = 741.8144531 ;
vmfp('c_FoodProc','a_Livestock','SSA') = 483.5231934 ;
vmfp('c_FoodProc','a_Livestock','ROW') = 9787.289062 ;
vmfp('c_FoodProc','a_FoodProc','USA') = 21985.69336 ;
vmfp('c_FoodProc','a_FoodProc','EU_28') = 105415.9844 ;
vmfp('c_FoodProc','a_FoodProc','CHN') = 21111.77539 ;
vmfp('c_FoodProc','a_FoodProc','JPN') = 10906.625 ;
vmfp('c_FoodProc','a_FoodProc','IND') = 4776.189941 ;
vmfp('c_FoodProc','a_FoodProc','SSA') = 5497.011719 ;
vmfp('c_FoodProc','a_FoodProc','ROW') = 88003.86719 ;
vmfp('c_FoodProc','a_Energy','USA') = 179.807373 ;
vmfp('c_FoodProc','a_Energy','EU_28') = 336.5993958 ;
vmfp('c_FoodProc','a_Energy','CHN') = 88.06557465 ;
vmfp('c_FoodProc','a_Energy','JPN') = 0.6239403486 ;
vmfp('c_FoodProc','a_Energy','IND') = 13.29701519 ;
vmfp('c_FoodProc','a_Energy','SSA') = 10.99534225 ;
vmfp('c_FoodProc','a_Energy','ROW') = 210.1820068 ;
vmfp('c_FoodProc','a_Textiles','USA') = 132.6221619 ;
vmfp('c_FoodProc','a_Textiles','EU_28') = 2182.616211 ;
vmfp('c_FoodProc','a_Textiles','CHN') = 1127.006592 ;
vmfp('c_FoodProc','a_Textiles','JPN') = 126.291153 ;
vmfp('c_FoodProc','a_Textiles','IND') = 5.404849529 ;
vmfp('c_FoodProc','a_Textiles','SSA') = 176.1569519 ;
vmfp('c_FoodProc','a_Textiles','ROW') = 2495.530762 ;
vmfp('c_FoodProc','a_Chem','USA') = 2173.519531 ;
vmfp('c_FoodProc','a_Chem','EU_28') = 14325.68359 ;
vmfp('c_FoodProc','a_Chem','CHN') = 2887.799072 ;
vmfp('c_FoodProc','a_Chem','JPN') = 396.3275146 ;
vmfp('c_FoodProc','a_Chem','IND') = 144.5372772 ;
vmfp('c_FoodProc','a_Chem','SSA') = 331.4879761 ;
vmfp('c_FoodProc','a_Chem','ROW') = 3341.01001 ;
vmfp('c_FoodProc','a_Manuf','USA') = 326.4495544 ;
vmfp('c_FoodProc','a_Manuf','EU_28') = 1918.865845 ;
vmfp('c_FoodProc','a_Manuf','CHN') = 758.1071167 ;
vmfp('c_FoodProc','a_Manuf','JPN') = 75.20428467 ;
vmfp('c_FoodProc','a_Manuf','IND') = 21.85863113 ;
vmfp('c_FoodProc','a_Manuf','SSA') = 265.5161133 ;
vmfp('c_FoodProc','a_Manuf','ROW') = 1333.998779 ;
vmfp('c_FoodProc','a_ForestFish','USA') = 21.67986679 ;
vmfp('c_FoodProc','a_ForestFish','EU_28') = 297.0700378 ;
vmfp('c_FoodProc','a_ForestFish','CHN') = 156.4335175 ;
vmfp('c_FoodProc','a_ForestFish','JPN') = 164.6461639 ;
vmfp('c_FoodProc','a_ForestFish','IND') = 3.334246874 ;
vmfp('c_FoodProc','a_ForestFish','SSA') = 54.97519684 ;
vmfp('c_FoodProc','a_ForestFish','ROW') = 1326.56604 ;
vmfp('c_FoodProc','a_Svces','USA') = 16120.56348 ;
vmfp('c_FoodProc','a_Svces','EU_28') = 63757.25 ;
vmfp('c_FoodProc','a_Svces','CHN') = 10490.53418 ;
vmfp('c_FoodProc','a_Svces','JPN') = 12804.67969 ;
vmfp('c_FoodProc','a_Svces','IND') = 1030.172852 ;
vmfp('c_FoodProc','a_Svces','SSA') = 3676.125244 ;
vmfp('c_FoodProc','a_Svces','ROW') = 52950.85547 ;
vmfp('c_Energy','a_Rice','USA') = 21.63755798 ;
vmfp('c_Energy','a_Rice','EU_28') = 41.9514389 ;
vmfp('c_Energy','a_Rice','CHN') = 218.0286255 ;
vmfp('c_Energy','a_Rice','JPN') = 36.91386795 ;
vmfp('c_Energy','a_Rice','IND') = 108.4922791 ;
vmfp('c_Energy','a_Rice','SSA') = 16.13511467 ;
vmfp('c_Energy','a_Rice','ROW') = 532.9752808 ;
vmfp('c_Energy','a_Crops','USA') = 694.2263184 ;
vmfp('c_Energy','a_Crops','EU_28') = 3350.362549 ;
vmfp('c_Energy','a_Crops','CHN') = 520.6367188 ;
vmfp('c_Energy','a_Crops','JPN') = 85.73031616 ;
vmfp('c_Energy','a_Crops','IND') = 339.1429749 ;
vmfp('c_Energy','a_Crops','SSA') = 441.083252 ;
vmfp('c_Energy','a_Crops','ROW') = 7084.412598 ;
vmfp('c_Energy','a_Livestock','USA') = 290.278656 ;
vmfp('c_Energy','a_Livestock','EU_28') = 1028.889648 ;
vmfp('c_Energy','a_Livestock','CHN') = 191.4257355 ;
vmfp('c_Energy','a_Livestock','JPN') = 14.69579029 ;
vmfp('c_Energy','a_Livestock','IND') = 48.6321373 ;
vmfp('c_Energy','a_Livestock','SSA') = 138.2460022 ;
vmfp('c_Energy','a_Livestock','ROW') = 1703.029419 ;
vmfp('c_Energy','a_FoodProc','USA') = 197.9808655 ;
vmfp('c_Energy','a_FoodProc','EU_28') = 7888.339355 ;
vmfp('c_Energy','a_FoodProc','CHN') = 544.5349731 ;
vmfp('c_Energy','a_FoodProc','JPN') = 2226.80957 ;
vmfp('c_Energy','a_FoodProc','IND') = 98.48938751 ;
vmfp('c_Energy','a_FoodProc','SSA') = 336.1897278 ;
vmfp('c_Energy','a_FoodProc','ROW') = 4905.42334 ;
vmfp('c_Energy','a_Energy','USA') = 273041.5625 ;
vmfp('c_Energy','a_Energy','EU_28') = 501439.2188 ;
vmfp('c_Energy','a_Energy','CHN') = 257357.375 ;
vmfp('c_Energy','a_Energy','JPN') = 204606.5 ;
vmfp('c_Energy','a_Energy','IND') = 155567.875 ;
vmfp('c_Energy','a_Energy','SSA') = 24921.86133 ;
vmfp('c_Energy','a_Energy','ROW') = 577215.9375 ;
vmfp('c_Energy','a_Textiles','USA') = 55.090271 ;
vmfp('c_Energy','a_Textiles','EU_28') = 1507.280396 ;
vmfp('c_Energy','a_Textiles','CHN') = 338.3216553 ;
vmfp('c_Energy','a_Textiles','JPN') = 621.0275879 ;
vmfp('c_Energy','a_Textiles','IND') = 151.2904968 ;
vmfp('c_Energy','a_Textiles','SSA') = 107.0190811 ;
vmfp('c_Energy','a_Textiles','ROW') = 2364.000244 ;
vmfp('c_Energy','a_Chem','USA') = 21581.18164 ;
vmfp('c_Energy','a_Chem','EU_28') = 56914.125 ;
vmfp('c_Energy','a_Chem','CHN') = 10739.58691 ;
vmfp('c_Energy','a_Chem','JPN') = 10188.63379 ;
vmfp('c_Energy','a_Chem','IND') = 6955.336914 ;
vmfp('c_Energy','a_Chem','SSA') = 1568.050415 ;
vmfp('c_Energy','a_Chem','ROW') = 60127.92188 ;
vmfp('c_Energy','a_Manuf','USA') = 2149.427979 ;
vmfp('c_Energy','a_Manuf','EU_28') = 40033.45312 ;
vmfp('c_Energy','a_Manuf','CHN') = 11288.73145 ;
vmfp('c_Energy','a_Manuf','JPN') = 10053.47559 ;
vmfp('c_Energy','a_Manuf','IND') = 7087.358398 ;
vmfp('c_Energy','a_Manuf','SSA') = 3926.998535 ;
vmfp('c_Energy','a_Manuf','ROW') = 43634.47656 ;
vmfp('c_Energy','a_ForestFish','USA') = 53.87469101 ;
vmfp('c_Energy','a_ForestFish','EU_28') = 1558.155273 ;
vmfp('c_Energy','a_ForestFish','CHN') = 419.0177612 ;
vmfp('c_Energy','a_ForestFish','JPN') = 263.1819763 ;
vmfp('c_Energy','a_ForestFish','IND') = 155.6172638 ;
vmfp('c_Energy','a_ForestFish','SSA') = 401.9788818 ;
vmfp('c_Energy','a_ForestFish','ROW') = 4713.793457 ;
vmfp('c_Energy','a_Svces','USA') = 40024.53516 ;
vmfp('c_Energy','a_Svces','EU_28') = 229311.4531 ;
vmfp('c_Energy','a_Svces','CHN') = 13028.48047 ;
vmfp('c_Energy','a_Svces','JPN') = 16663 ;
vmfp('c_Energy','a_Svces','IND') = 4199.682617 ;
vmfp('c_Energy','a_Svces','SSA') = 23300.39062 ;
vmfp('c_Energy','a_Svces','ROW') = 220746.75 ;
vmfp('c_Textiles','a_Rice','USA') = 19.79843712 ;
vmfp('c_Textiles','a_Rice','EU_28') = 4.933535576 ;
vmfp('c_Textiles','a_Rice','CHN') = 28.01239586 ;
vmfp('c_Textiles','a_Rice','JPN') = 45.79587173 ;
vmfp('c_Textiles','a_Rice','IND') = 15.92123508 ;
vmfp('c_Textiles','a_Rice','SSA') = 23.30133438 ;
vmfp('c_Textiles','a_Rice','ROW') = 87.74822235 ;
vmfp('c_Textiles','a_Crops','USA') = 201.3478546 ;
vmfp('c_Textiles','a_Crops','EU_28') = 455.1439819 ;
vmfp('c_Textiles','a_Crops','CHN') = 1.412103653 ;
vmfp('c_Textiles','a_Crops','JPN') = 42.86975479 ;
vmfp('c_Textiles','a_Crops','IND') = 7.243159771 ;
vmfp('c_Textiles','a_Crops','SSA') = 999.9327393 ;
vmfp('c_Textiles','a_Crops','ROW') = 1010.304993 ;
vmfp('c_Textiles','a_Livestock','USA') = 150.5204468 ;
vmfp('c_Textiles','a_Livestock','EU_28') = 145.0328369 ;
vmfp('c_Textiles','a_Livestock','CHN') = 4.078777313 ;
vmfp('c_Textiles','a_Livestock','JPN') = 11.33823299 ;
vmfp('c_Textiles','a_Livestock','IND') = 9.531630516 ;
vmfp('c_Textiles','a_Livestock','SSA') = 88.73799133 ;
vmfp('c_Textiles','a_Livestock','ROW') = 340.1333008 ;
vmfp('c_Textiles','a_FoodProc','USA') = 62.82394028 ;
vmfp('c_Textiles','a_FoodProc','EU_28') = 1537.29126 ;
vmfp('c_Textiles','a_FoodProc','CHN') = 147.7070312 ;
vmfp('c_Textiles','a_FoodProc','JPN') = 235.7775879 ;
vmfp('c_Textiles','a_FoodProc','IND') = 33.11436844 ;
vmfp('c_Textiles','a_FoodProc','SSA') = 304.6662598 ;
vmfp('c_Textiles','a_FoodProc','ROW') = 1929.59668 ;
vmfp('c_Textiles','a_Energy','USA') = 80.2383728 ;
vmfp('c_Textiles','a_Energy','EU_28') = 418.4492493 ;
vmfp('c_Textiles','a_Energy','CHN') = 98.08376312 ;
vmfp('c_Textiles','a_Energy','JPN') = 48.02125549 ;
vmfp('c_Textiles','a_Energy','IND') = 17.35484695 ;
vmfp('c_Textiles','a_Energy','SSA') = 224.3561249 ;
vmfp('c_Textiles','a_Energy','ROW') = 1110.640259 ;
vmfp('c_Textiles','a_Textiles','USA') = 14995.90137 ;
vmfp('c_Textiles','a_Textiles','EU_28') = 77182.21875 ;
vmfp('c_Textiles','a_Textiles','CHN') = 27399.02148 ;
vmfp('c_Textiles','a_Textiles','JPN') = 6862.694824 ;
vmfp('c_Textiles','a_Textiles','IND') = 2834.123535 ;
vmfp('c_Textiles','a_Textiles','SSA') = 4306.414062 ;
vmfp('c_Textiles','a_Textiles','ROW') = 110684.625 ;
vmfp('c_Textiles','a_Chem','USA') = 1175.878906 ;
vmfp('c_Textiles','a_Chem','EU_28') = 10440.6377 ;
vmfp('c_Textiles','a_Chem','CHN') = 1589.36084 ;
vmfp('c_Textiles','a_Chem','JPN') = 640.5359497 ;
vmfp('c_Textiles','a_Chem','IND') = 153.1078339 ;
vmfp('c_Textiles','a_Chem','SSA') = 151.2693634 ;
vmfp('c_Textiles','a_Chem','ROW') = 4700.338379 ;
vmfp('c_Textiles','a_Manuf','USA') = 6975.820312 ;
vmfp('c_Textiles','a_Manuf','EU_28') = 20124.49609 ;
vmfp('c_Textiles','a_Manuf','CHN') = 4286.549316 ;
vmfp('c_Textiles','a_Manuf','JPN') = 3393.060303 ;
vmfp('c_Textiles','a_Manuf','IND') = 248.371582 ;
vmfp('c_Textiles','a_Manuf','SSA') = 1168.658447 ;
vmfp('c_Textiles','a_Manuf','ROW') = 15371.14941 ;
vmfp('c_Textiles','a_ForestFish','USA') = 68.28122711 ;
vmfp('c_Textiles','a_ForestFish','EU_28') = 405.0431824 ;
vmfp('c_Textiles','a_ForestFish','CHN') = 12.27078629 ;
vmfp('c_Textiles','a_ForestFish','JPN') = 187.7478638 ;
vmfp('c_Textiles','a_ForestFish','IND') = 58.64923477 ;
vmfp('c_Textiles','a_ForestFish','SSA') = 268.8713379 ;
vmfp('c_Textiles','a_ForestFish','ROW') = 637.1691895 ;
vmfp('c_Textiles','a_Svces','USA') = 7950.019531 ;
vmfp('c_Textiles','a_Svces','EU_28') = 34070.87891 ;
vmfp('c_Textiles','a_Svces','CHN') = 4864.751953 ;
vmfp('c_Textiles','a_Svces','JPN') = 10892.91797 ;
vmfp('c_Textiles','a_Svces','IND') = 466.9142761 ;
vmfp('c_Textiles','a_Svces','SSA') = 3716.250732 ;
vmfp('c_Textiles','a_Svces','ROW') = 30338.625 ;
vmfp('c_Chem','a_Rice','USA') = 335.728302 ;
vmfp('c_Chem','a_Rice','EU_28') = 77.50610352 ;
vmfp('c_Chem','a_Rice','CHN') = 922.5383301 ;
vmfp('c_Chem','a_Rice','JPN') = 335.0979919 ;
vmfp('c_Chem','a_Rice','IND') = 1156.02002 ;
vmfp('c_Chem','a_Rice','SSA') = 485.8840637 ;
vmfp('c_Chem','a_Rice','ROW') = 5287.074219 ;
vmfp('c_Chem','a_Crops','USA') = 3376.383545 ;
vmfp('c_Chem','a_Crops','EU_28') = 8311.820312 ;
vmfp('c_Chem','a_Crops','CHN') = 1770.300171 ;
vmfp('c_Chem','a_Crops','JPN') = 432.5472412 ;
vmfp('c_Chem','a_Crops','IND') = 1788.60022 ;
vmfp('c_Chem','a_Crops','SSA') = 6093.324707 ;
vmfp('c_Chem','a_Crops','ROW') = 25587.28125 ;
vmfp('c_Chem','a_Livestock','USA') = 954.7415771 ;
vmfp('c_Chem','a_Livestock','EU_28') = 2879.243164 ;
vmfp('c_Chem','a_Livestock','CHN') = 302.8699951 ;
vmfp('c_Chem','a_Livestock','JPN') = 96.46294403 ;
vmfp('c_Chem','a_Livestock','IND') = 22.36525917 ;
vmfp('c_Chem','a_Livestock','SSA') = 502.3041382 ;
vmfp('c_Chem','a_Livestock','ROW') = 6385.817871 ;
vmfp('c_Chem','a_FoodProc','USA') = 5979.223145 ;
vmfp('c_Chem','a_FoodProc','EU_28') = 25944.98633 ;
vmfp('c_Chem','a_FoodProc','CHN') = 3413.028809 ;
vmfp('c_Chem','a_FoodProc','JPN') = 1579.162231 ;
vmfp('c_Chem','a_FoodProc','IND') = 1511.4729 ;
vmfp('c_Chem','a_FoodProc','SSA') = 1831.890869 ;
vmfp('c_Chem','a_FoodProc','ROW') = 27847.41602 ;
vmfp('c_Chem','a_Energy','USA') = 3368.554688 ;
vmfp('c_Chem','a_Energy','EU_28') = 10745.5791 ;
vmfp('c_Chem','a_Energy','CHN') = 2478.426758 ;
vmfp('c_Chem','a_Energy','JPN') = 283.2503357 ;
vmfp('c_Chem','a_Energy','IND') = 4288.476562 ;
vmfp('c_Chem','a_Energy','SSA') = 2293.622559 ;
vmfp('c_Chem','a_Energy','ROW') = 25138.08398 ;
vmfp('c_Chem','a_Textiles','USA') = 4888.304688 ;
vmfp('c_Chem','a_Textiles','EU_28') = 19861.22852 ;
vmfp('c_Chem','a_Textiles','CHN') = 8466.138672 ;
vmfp('c_Chem','a_Textiles','JPN') = 1019.027222 ;
vmfp('c_Chem','a_Textiles','IND') = 6873.92334 ;
vmfp('c_Chem','a_Textiles','SSA') = 1061.039551 ;
vmfp('c_Chem','a_Textiles','ROW') = 26282.97461 ;
vmfp('c_Chem','a_Chem','USA') = 62717.71094 ;
vmfp('c_Chem','a_Chem','EU_28') = 300269.9688 ;
vmfp('c_Chem','a_Chem','CHN') = 143511.875 ;
vmfp('c_Chem','a_Chem','JPN') = 30589.93164 ;
vmfp('c_Chem','a_Chem','IND') = 24837.48633 ;
vmfp('c_Chem','a_Chem','SSA') = 8126.516602 ;
vmfp('c_Chem','a_Chem','ROW') = 252854.875 ;
vmfp('c_Chem','a_Manuf','USA') = 33016.17188 ;
vmfp('c_Chem','a_Manuf','EU_28') = 116994.9219 ;
vmfp('c_Chem','a_Manuf','CHN') = 62379.51172 ;
vmfp('c_Chem','a_Manuf','JPN') = 12543.48535 ;
vmfp('c_Chem','a_Manuf','IND') = 6792.946777 ;
vmfp('c_Chem','a_Manuf','SSA') = 5971.342285 ;
vmfp('c_Chem','a_Manuf','ROW') = 137538.4844 ;
vmfp('c_Chem','a_ForestFish','USA') = 82.33505249 ;
vmfp('c_Chem','a_ForestFish','EU_28') = 945.6485596 ;
vmfp('c_Chem','a_ForestFish','CHN') = 251.4962921 ;
vmfp('c_Chem','a_ForestFish','JPN') = 71.52810669 ;
vmfp('c_Chem','a_ForestFish','IND') = 36.83029938 ;
vmfp('c_Chem','a_ForestFish','SSA') = 348.8458557 ;
vmfp('c_Chem','a_ForestFish','ROW') = 2012.476685 ;
vmfp('c_Chem','a_Svces','USA') = 68710.21094 ;
vmfp('c_Chem','a_Svces','EU_28') = 240720.5469 ;
vmfp('c_Chem','a_Svces','CHN') = 33608.41797 ;
vmfp('c_Chem','a_Svces','JPN') = 23981.50391 ;
vmfp('c_Chem','a_Svces','IND') = 4270.942871 ;
vmfp('c_Chem','a_Svces','SSA') = 10436.56445 ;
vmfp('c_Chem','a_Svces','ROW') = 179706.4219 ;
vmfp('c_Manuf','a_Rice','USA') = 19.33506203 ;
vmfp('c_Manuf','a_Rice','EU_28') = 64.3194809 ;
vmfp('c_Manuf','a_Rice','CHN') = 423.7549133 ;
vmfp('c_Manuf','a_Rice','JPN') = 19.56378365 ;
vmfp('c_Manuf','a_Rice','IND') = 38.43013 ;
vmfp('c_Manuf','a_Rice','SSA') = 129.9327698 ;
vmfp('c_Manuf','a_Rice','ROW') = 1269.925293 ;
vmfp('c_Manuf','a_Crops','USA') = 1265.572632 ;
vmfp('c_Manuf','a_Crops','EU_28') = 2901.254883 ;
vmfp('c_Manuf','a_Crops','CHN') = 114.8852844 ;
vmfp('c_Manuf','a_Crops','JPN') = 46.62169266 ;
vmfp('c_Manuf','a_Crops','IND') = 28.10362434 ;
vmfp('c_Manuf','a_Crops','SSA') = 3967.248291 ;
vmfp('c_Manuf','a_Crops','ROW') = 5175.174316 ;
vmfp('c_Manuf','a_Livestock','USA') = 789.4331055 ;
vmfp('c_Manuf','a_Livestock','EU_28') = 1180.52002 ;
vmfp('c_Manuf','a_Livestock','CHN') = 143.4200745 ;
vmfp('c_Manuf','a_Livestock','JPN') = 29.82413292 ;
vmfp('c_Manuf','a_Livestock','IND') = 24.80645752 ;
vmfp('c_Manuf','a_Livestock','SSA') = 494.2418213 ;
vmfp('c_Manuf','a_Livestock','ROW') = 3088.232178 ;
vmfp('c_Manuf','a_FoodProc','USA') = 3357.527344 ;
vmfp('c_Manuf','a_FoodProc','EU_28') = 25233.00391 ;
vmfp('c_Manuf','a_FoodProc','CHN') = 3653.709717 ;
vmfp('c_Manuf','a_FoodProc','JPN') = 1172.976074 ;
vmfp('c_Manuf','a_FoodProc','IND') = 986.5059814 ;
vmfp('c_Manuf','a_FoodProc','SSA') = 3919.998535 ;
vmfp('c_Manuf','a_FoodProc','ROW') = 28978.67383 ;
vmfp('c_Manuf','a_Energy','USA') = 10438.53516 ;
vmfp('c_Manuf','a_Energy','EU_28') = 22418.54688 ;
vmfp('c_Manuf','a_Energy','CHN') = 13645.31348 ;
vmfp('c_Manuf','a_Energy','JPN') = 422.4710388 ;
vmfp('c_Manuf','a_Energy','IND') = 3880.30957 ;
vmfp('c_Manuf','a_Energy','SSA') = 9240.018555 ;
vmfp('c_Manuf','a_Energy','ROW') = 99939.30469 ;
vmfp('c_Manuf','a_Textiles','USA') = 1891.102905 ;
vmfp('c_Manuf','a_Textiles','EU_28') = 10170.4375 ;
vmfp('c_Manuf','a_Textiles','CHN') = 3171.512451 ;
vmfp('c_Manuf','a_Textiles','JPN') = 137.5035858 ;
vmfp('c_Manuf','a_Textiles','IND') = 1146.651978 ;
vmfp('c_Manuf','a_Textiles','SSA') = 1007.841003 ;
vmfp('c_Manuf','a_Textiles','ROW') = 9137.520508 ;
vmfp('c_Manuf','a_Chem','USA') = 8498.107422 ;
vmfp('c_Manuf','a_Chem','EU_28') = 43358.05469 ;
vmfp('c_Manuf','a_Chem','CHN') = 12924.11328 ;
vmfp('c_Manuf','a_Chem','JPN') = 1798.767578 ;
vmfp('c_Manuf','a_Chem','IND') = 2055.216553 ;
vmfp('c_Manuf','a_Chem','SSA') = 2141.384033 ;
vmfp('c_Manuf','a_Chem','ROW') = 36752.64062 ;
vmfp('c_Manuf','a_Manuf','USA') = 404617.3125 ;
vmfp('c_Manuf','a_Manuf','EU_28') = 1336243 ;
vmfp('c_Manuf','a_Manuf','CHN') = 782783.8125 ;
vmfp('c_Manuf','a_Manuf','JPN') = 178963.5781 ;
vmfp('c_Manuf','a_Manuf','IND') = 104617.0547 ;
vmfp('c_Manuf','a_Manuf','SSA') = 37640.33203 ;
vmfp('c_Manuf','a_Manuf','ROW') = 1314239.375 ;
vmfp('c_Manuf','a_ForestFish','USA') = 172.3640747 ;
vmfp('c_Manuf','a_ForestFish','EU_28') = 2037.343384 ;
vmfp('c_Manuf','a_ForestFish','CHN') = 364.8489075 ;
vmfp('c_Manuf','a_ForestFish','JPN') = 140.5912933 ;
vmfp('c_Manuf','a_ForestFish','IND') = 560.3269043 ;
vmfp('c_Manuf','a_ForestFish','SSA') = 1800.477173 ;
vmfp('c_Manuf','a_ForestFish','ROW') = 4640.442383 ;
vmfp('c_Manuf','a_Svces','USA') = 226161.7031 ;
vmfp('c_Manuf','a_Svces','EU_28') = 507189.875 ;
vmfp('c_Manuf','a_Svces','CHN') = 116770.8359 ;
vmfp('c_Manuf','a_Svces','JPN') = 51156.85156 ;
vmfp('c_Manuf','a_Svces','IND') = 40025.89453 ;
vmfp('c_Manuf','a_Svces','SSA') = 53617.70312 ;
vmfp('c_Manuf','a_Svces','ROW') = 703439.3125 ;
vmfp('c_ForestFish','a_Rice','USA') = 0.0005165192997 ;
vmfp('c_ForestFish','a_Rice','EU_28') = 5.426071167 ;
vmfp('c_ForestFish','a_Rice','CHN') = 420.911438 ;
vmfp('c_ForestFish','a_Rice','JPN') = 0.03454145789 ;
vmfp('c_ForestFish','a_Rice','IND') = 0.06662608683 ;
vmfp('c_ForestFish','a_Rice','SSA') = 0.07507742196 ;
vmfp('c_ForestFish','a_Rice','ROW') = 12.59110451 ;
vmfp('c_ForestFish','a_Crops','USA') = 0.002109101973 ;
vmfp('c_ForestFish','a_Crops','EU_28') = 15.63881874 ;
vmfp('c_ForestFish','a_Crops','CHN') = 0.8447036743 ;
vmfp('c_ForestFish','a_Crops','JPN') = 1.056382775 ;
vmfp('c_ForestFish','a_Crops','IND') = 0.08790004253 ;
vmfp('c_ForestFish','a_Crops','SSA') = 2.999587297 ;
vmfp('c_ForestFish','a_Crops','ROW') = 16.83850288 ;
vmfp('c_ForestFish','a_Livestock','USA') = 0.005251294933 ;
vmfp('c_ForestFish','a_Livestock','EU_28') = 9.597019196 ;
vmfp('c_ForestFish','a_Livestock','CHN') = 3.862656832 ;
vmfp('c_ForestFish','a_Livestock','JPN') = 0.006889794953 ;
vmfp('c_ForestFish','a_Livestock','IND') = 1.564336538 ;
vmfp('c_ForestFish','a_Livestock','SSA') = 1.045829415 ;
vmfp('c_ForestFish','a_Livestock','ROW') = 64.02927399 ;
vmfp('c_ForestFish','a_FoodProc','USA') = 1619.87915 ;
vmfp('c_ForestFish','a_FoodProc','EU_28') = 5060.320312 ;
vmfp('c_ForestFish','a_FoodProc','CHN') = 1024.439575 ;
vmfp('c_ForestFish','a_FoodProc','JPN') = 1488.969849 ;
vmfp('c_ForestFish','a_FoodProc','IND') = 42.08295059 ;
vmfp('c_ForestFish','a_FoodProc','SSA') = 91.46666718 ;
vmfp('c_ForestFish','a_FoodProc','ROW') = 2876.774414 ;
vmfp('c_ForestFish','a_Energy','USA') = 0.2213080674 ;
vmfp('c_ForestFish','a_Energy','EU_28') = 62.05371857 ;
vmfp('c_ForestFish','a_Energy','CHN') = 32.4005928 ;
vmfp('c_ForestFish','a_Energy','JPN') = 0.04829773307 ;
vmfp('c_ForestFish','a_Energy','IND') = 5.299188137 ;
vmfp('c_ForestFish','a_Energy','SSA') = 0.8136438727 ;
vmfp('c_ForestFish','a_Energy','ROW') = 44.51836395 ;
vmfp('c_ForestFish','a_Textiles','USA') = 16.28541565 ;
vmfp('c_ForestFish','a_Textiles','EU_28') = 115.7373276 ;
vmfp('c_ForestFish','a_Textiles','CHN') = 96.50153351 ;
vmfp('c_ForestFish','a_Textiles','JPN') = 2.339809418 ;
vmfp('c_ForestFish','a_Textiles','IND') = 4.083742619 ;
vmfp('c_ForestFish','a_Textiles','SSA') = 0.724427104 ;
vmfp('c_ForestFish','a_Textiles','ROW') = 14.14523029 ;
vmfp('c_ForestFish','a_Chem','USA') = 337.7477722 ;
vmfp('c_ForestFish','a_Chem','EU_28') = 381.7254639 ;
vmfp('c_ForestFish','a_Chem','CHN') = 3217.994629 ;
vmfp('c_ForestFish','a_Chem','JPN') = 19.71651649 ;
vmfp('c_ForestFish','a_Chem','IND') = 27.73892975 ;
vmfp('c_ForestFish','a_Chem','SSA') = 3.628939152 ;
vmfp('c_ForestFish','a_Chem','ROW') = 323.7315979 ;
vmfp('c_ForestFish','a_Manuf','USA') = 27.37265015 ;
vmfp('c_ForestFish','a_Manuf','EU_28') = 4103.433594 ;
vmfp('c_ForestFish','a_Manuf','CHN') = 6390.524902 ;
vmfp('c_ForestFish','a_Manuf','JPN') = 626.2712402 ;
vmfp('c_ForestFish','a_Manuf','IND') = 586.6519165 ;
vmfp('c_ForestFish','a_Manuf','SSA') = 47.01052856 ;
vmfp('c_ForestFish','a_Manuf','ROW') = 2201.133789 ;
vmfp('c_ForestFish','a_ForestFish','USA') = 11.03948307 ;
vmfp('c_ForestFish','a_ForestFish','EU_28') = 911.4203491 ;
vmfp('c_ForestFish','a_ForestFish','CHN') = 998.0715942 ;
vmfp('c_ForestFish','a_ForestFish','JPN') = 217.0670013 ;
vmfp('c_ForestFish','a_ForestFish','IND') = 24.38248062 ;
vmfp('c_ForestFish','a_ForestFish','SSA') = 8.559638977 ;
vmfp('c_ForestFish','a_ForestFish','ROW') = 949.0973511 ;
vmfp('c_ForestFish','a_Svces','USA') = 793.0799561 ;
vmfp('c_ForestFish','a_Svces','EU_28') = 2651.923584 ;
vmfp('c_ForestFish','a_Svces','CHN') = 2791.17334 ;
vmfp('c_ForestFish','a_Svces','JPN') = 608.9307251 ;
vmfp('c_ForestFish','a_Svces','IND') = 696.4450684 ;
vmfp('c_ForestFish','a_Svces','SSA') = 8.678941727 ;
vmfp('c_ForestFish','a_Svces','ROW') = 1867.026123 ;
vmfp('c_Svces','a_Rice','USA') = 85.32580566 ;
vmfp('c_Svces','a_Rice','EU_28') = 87.59716034 ;
vmfp('c_Svces','a_Rice','CHN') = 1523.144409 ;
vmfp('c_Svces','a_Rice','JPN') = 149.7023621 ;
vmfp('c_Svces','a_Rice','IND') = 114.708931 ;
vmfp('c_Svces','a_Rice','SSA') = 105.8657761 ;
vmfp('c_Svces','a_Rice','ROW') = 675.432251 ;
vmfp('c_Svces','a_Crops','USA') = 504.4471741 ;
vmfp('c_Svces','a_Crops','EU_28') = 2807.281006 ;
vmfp('c_Svces','a_Crops','CHN') = 335.6279602 ;
vmfp('c_Svces','a_Crops','JPN') = 82.70021057 ;
vmfp('c_Svces','a_Crops','IND') = 75.06806183 ;
vmfp('c_Svces','a_Crops','SSA') = 919.0106201 ;
vmfp('c_Svces','a_Crops','ROW') = 3170.06543 ;
vmfp('c_Svces','a_Livestock','USA') = 296.1416321 ;
vmfp('c_Svces','a_Livestock','EU_28') = 1509.202881 ;
vmfp('c_Svces','a_Livestock','CHN') = 611.5057373 ;
vmfp('c_Svces','a_Livestock','JPN') = 122.2280884 ;
vmfp('c_Svces','a_Livestock','IND') = 114.300209 ;
vmfp('c_Svces','a_Livestock','SSA') = 394.590271 ;
vmfp('c_Svces','a_Livestock','ROW') = 1717.112061 ;
vmfp('c_Svces','a_FoodProc','USA') = 3784.742676 ;
vmfp('c_Svces','a_FoodProc','EU_28') = 40742.80469 ;
vmfp('c_Svces','a_FoodProc','CHN') = 9750.921875 ;
vmfp('c_Svces','a_FoodProc','JPN') = 1507.684814 ;
vmfp('c_Svces','a_FoodProc','IND') = 1213.674561 ;
vmfp('c_Svces','a_FoodProc','SSA') = 2468.822021 ;
vmfp('c_Svces','a_FoodProc','ROW') = 16185.1377 ;
vmfp('c_Svces','a_Energy','USA') = 5808.351074 ;
vmfp('c_Svces','a_Energy','EU_28') = 12785.44531 ;
vmfp('c_Svces','a_Energy','CHN') = 6600.527832 ;
vmfp('c_Svces','a_Energy','JPN') = 3038.414307 ;
vmfp('c_Svces','a_Energy','IND') = 1493.59375 ;
vmfp('c_Svces','a_Energy','SSA') = 4644.442383 ;
vmfp('c_Svces','a_Energy','ROW') = 37767.98047 ;
vmfp('c_Svces','a_Textiles','USA') = 639.7025757 ;
vmfp('c_Svces','a_Textiles','EU_28') = 11681.18555 ;
vmfp('c_Svces','a_Textiles','CHN') = 8531.84375 ;
vmfp('c_Svces','a_Textiles','JPN') = 214.0515137 ;
vmfp('c_Svces','a_Textiles','IND') = 1620.578613 ;
vmfp('c_Svces','a_Textiles','SSA') = 782.9361572 ;
vmfp('c_Svces','a_Textiles','ROW') = 8039.67041 ;
vmfp('c_Svces','a_Chem','USA') = 7133.536133 ;
vmfp('c_Svces','a_Chem','EU_28') = 64984.66797 ;
vmfp('c_Svces','a_Chem','CHN') = 18165.56445 ;
vmfp('c_Svces','a_Chem','JPN') = 2287.249268 ;
vmfp('c_Svces','a_Chem','IND') = 802.8779297 ;
vmfp('c_Svces','a_Chem','SSA') = 1084.821411 ;
vmfp('c_Svces','a_Chem','ROW') = 24180.16016 ;
vmfp('c_Svces','a_Manuf','USA') = 20321.58594 ;
vmfp('c_Svces','a_Manuf','EU_28') = 189253.9375 ;
vmfp('c_Svces','a_Manuf','CHN') = 65141.34375 ;
vmfp('c_Svces','a_Manuf','JPN') = 11281.66113 ;
vmfp('c_Svces','a_Manuf','IND') = 5413.280273 ;
vmfp('c_Svces','a_Manuf','SSA') = 6399.541504 ;
vmfp('c_Svces','a_Manuf','ROW') = 87123.60938 ;
vmfp('c_Svces','a_ForestFish','USA') = 62.18246841 ;
vmfp('c_Svces','a_ForestFish','EU_28') = 1192.326294 ;
vmfp('c_Svces','a_ForestFish','CHN') = 856.7550049 ;
vmfp('c_Svces','a_ForestFish','JPN') = 98.90083313 ;
vmfp('c_Svces','a_ForestFish','IND') = 145.1527252 ;
vmfp('c_Svces','a_ForestFish','SSA') = 986.9154053 ;
vmfp('c_Svces','a_ForestFish','ROW') = 2751.603516 ;
vmfp('c_Svces','a_Svces','USA') = 218249.1562 ;
vmfp('c_Svces','a_Svces','EU_28') = 922340.125 ;
vmfp('c_Svces','a_Svces','CHN') = 123409.6562 ;
vmfp('c_Svces','a_Svces','JPN') = 63969.21875 ;
vmfp('c_Svces','a_Svces','IND') = 19286.69336 ;
vmfp('c_Svces','a_Svces','SSA') = 33189.78906 ;
vmfp('c_Svces','a_Svces','ROW') = 531328.25 ;

* makb data (70 cells)
makb('c_Rice','a_Rice','USA') = 6249.858398 ;
makb('c_Rice','a_Rice','EU_28') = 4372.296387 ;
makb('c_Rice','a_Rice','CHN') = 304238.625 ;
makb('c_Rice','a_Rice','JPN') = 34355.84375 ;
makb('c_Rice','a_Rice','IND') = 103224.8906 ;
makb('c_Rice','a_Rice','SSA') = 36695.36719 ;
makb('c_Rice','a_Rice','ROW') = 279730.375 ;
makb('c_Crops','a_Crops','USA') = 184809.3281 ;
makb('c_Crops','a_Crops','EU_28') = 204679.7188 ;
makb('c_Crops','a_Crops','CHN') = 322261.5312 ;
makb('c_Crops','a_Crops','JPN') = 17137.58789 ;
makb('c_Crops','a_Crops','IND') = 150652.4219 ;
makb('c_Crops','a_Crops','SSA') = 330466.0625 ;
makb('c_Crops','a_Crops','ROW') = 860436.0625 ;
makb('c_Livestock','a_Livestock','USA') = 179028.5781 ;
makb('c_Livestock','a_Livestock','EU_28') = 172209.3125 ;
makb('c_Livestock','a_Livestock','CHN') = 380470.5312 ;
makb('c_Livestock','a_Livestock','JPN') = 23903.19531 ;
makb('c_Livestock','a_Livestock','IND') = 88858.5 ;
makb('c_Livestock','a_Livestock','SSA') = 58268.76953 ;
makb('c_Livestock','a_Livestock','ROW') = 552094.8125 ;
makb('c_FoodProc','a_FoodProc','USA') = 1005170.25 ;
makb('c_FoodProc','a_FoodProc','EU_28') = 1512754.5 ;
makb('c_FoodProc','a_FoodProc','CHN') = 1346553.75 ;
makb('c_FoodProc','a_FoodProc','JPN') = 309441.125 ;
makb('c_FoodProc','a_FoodProc','IND') = 192605.1875 ;
makb('c_FoodProc','a_FoodProc','SSA') = 259127.0312 ;
makb('c_FoodProc','a_FoodProc','ROW') = 2446554 ;
makb('c_Energy','a_Energy','USA') = 1641761.625 ;
makb('c_Energy','a_Energy','EU_28') = 1286009 ;
makb('c_Energy','a_Energy','CHN') = 1437867.875 ;
makb('c_Energy','a_Energy','JPN') = 472416.0938 ;
makb('c_Energy','a_Energy','IND') = 532523.75 ;
makb('c_Energy','a_Energy','SSA') = 306452.375 ;
makb('c_Energy','a_Energy','ROW') = 5070708 ;
makb('c_Textiles','a_Textiles','USA') = 311238.125 ;
makb('c_Textiles','a_Textiles','EU_28') = 449541.5938 ;
makb('c_Textiles','a_Textiles','CHN') = 1370497.25 ;
makb('c_Textiles','a_Textiles','JPN') = 41577.00391 ;
makb('c_Textiles','a_Textiles','IND') = 167304.3281 ;
makb('c_Textiles','a_Textiles','SSA') = 57127.22656 ;
makb('c_Textiles','a_Textiles','ROW') = 866487.625 ;
makb('c_Chem','a_Chem','USA') = 1138051.625 ;
makb('c_Chem','a_Chem','EU_28') = 1668739.875 ;
makb('c_Chem','a_Chem','CHN') = 2226081.75 ;
makb('c_Chem','a_Chem','JPN') = 430498.7812 ;
makb('c_Chem','a_Chem','IND') = 180179.8594 ;
makb('c_Chem','a_Chem','SSA') = 81490.78125 ;
makb('c_Chem','a_Chem','ROW') = 1957781.375 ;
makb('c_Manuf','a_Manuf','USA') = 4922271 ;
makb('c_Manuf','a_Manuf','EU_28') = 6373571 ;
makb('c_Manuf','a_Manuf','CHN') = 9617441 ;
makb('c_Manuf','a_Manuf','JPN') = 2142986.25 ;
makb('c_Manuf','a_Manuf','IND') = 718617.25 ;
makb('c_Manuf','a_Manuf','SSA') = 384925.3125 ;
makb('c_Manuf','a_Manuf','ROW') = 7464134 ;
makb('c_ForestFish','a_ForestFish','USA') = 37711.75 ;
makb('c_ForestFish','a_ForestFish','EU_28') = 77597.3125 ;
makb('c_ForestFish','a_ForestFish','CHN') = 231231.2188 ;
makb('c_ForestFish','a_ForestFish','JPN') = 18927.41211 ;
makb('c_ForestFish','a_ForestFish','IND') = 59495.06641 ;
makb('c_ForestFish','a_ForestFish','SSA') = 55531.97656 ;
makb('c_ForestFish','a_ForestFish','ROW') = 258668.9219 ;
makb('c_Svces','a_Svces','USA') = 21731020 ;
makb('c_Svces','a_Svces','EU_28') = 23944386 ;
makb('c_Svces','a_Svces','CHN') = 10546791 ;
makb('c_Svces','a_Svces','JPN') = 5762623 ;
makb('c_Svces','a_Svces','IND') = 1990122.5 ;
makb('c_Svces','a_Svces','SSA') = 1384469.875 ;
makb('c_Svces','a_Svces','ROW') = 24734542 ;

* maks data (70 cells)
maks('c_Rice','a_Rice','USA') = 6230.04834 ;
maks('c_Rice','a_Rice','EU_28') = 4303.051758 ;
maks('c_Rice','a_Rice','CHN') = 304214.2812 ;
maks('c_Rice','a_Rice','JPN') = 34341.49219 ;
maks('c_Rice','a_Rice','IND') = 103230.4141 ;
maks('c_Rice','a_Rice','SSA') = 36693.48047 ;
maks('c_Rice','a_Rice','ROW') = 280160.0625 ;
maks('c_Crops','a_Crops','USA') = 185202.8906 ;
maks('c_Crops','a_Crops','EU_28') = 205939.75 ;
maks('c_Crops','a_Crops','CHN') = 322655.875 ;
maks('c_Crops','a_Crops','JPN') = 17585.05078 ;
maks('c_Crops','a_Crops','IND') = 150689.8438 ;
maks('c_Crops','a_Crops','SSA') = 331121.75 ;
maks('c_Crops','a_Crops','ROW') = 858624.5625 ;
maks('c_Livestock','a_Livestock','USA') = 179043.2344 ;
maks('c_Livestock','a_Livestock','EU_28') = 174225.7969 ;
maks('c_Livestock','a_Livestock','CHN') = 380478.1562 ;
maks('c_Livestock','a_Livestock','JPN') = 24286.86133 ;
maks('c_Livestock','a_Livestock','IND') = 88865.09375 ;
maks('c_Livestock','a_Livestock','SSA') = 57941.94922 ;
maks('c_Livestock','a_Livestock','ROW') = 552300.5 ;
maks('c_FoodProc','a_FoodProc','USA') = 996885.3125 ;
maks('c_FoodProc','a_FoodProc','EU_28') = 1511506.75 ;
maks('c_FoodProc','a_FoodProc','CHN') = 1346356.25 ;
maks('c_FoodProc','a_FoodProc','JPN') = 281955.0312 ;
maks('c_FoodProc','a_FoodProc','IND') = 192560.7969 ;
maks('c_FoodProc','a_FoodProc','SSA') = 258452.7344 ;
maks('c_FoodProc','a_FoodProc','ROW') = 2432568 ;
maks('c_Energy','a_Energy','USA') = 1583178.5 ;
maks('c_Energy','a_Energy','EU_28') = 1280754.625 ;
maks('c_Energy','a_Energy','CHN') = 1437662.375 ;
maks('c_Energy','a_Energy','JPN') = 411578.125 ;
maks('c_Energy','a_Energy','IND') = 532541.375 ;
maks('c_Energy','a_Energy','SSA') = 305326.4062 ;
maks('c_Energy','a_Energy','ROW') = 4996842.5 ;
maks('c_Textiles','a_Textiles','USA') = 308786.5625 ;
maks('c_Textiles','a_Textiles','EU_28') = 448574.2812 ;
maks('c_Textiles','a_Textiles','CHN') = 1370298.25 ;
maks('c_Textiles','a_Textiles','JPN') = 39920.32812 ;
maks('c_Textiles','a_Textiles','IND') = 167296.2656 ;
maks('c_Textiles','a_Textiles','SSA') = 57071.41406 ;
maks('c_Textiles','a_Textiles','ROW') = 864002.5625 ;
maks('c_Chem','a_Chem','USA') = 1130641.75 ;
maks('c_Chem','a_Chem','EU_28') = 1663418.5 ;
maks('c_Chem','a_Chem','CHN') = 2225769.75 ;
maks('c_Chem','a_Chem','JPN') = 420812.9688 ;
maks('c_Chem','a_Chem','IND') = 180176.6094 ;
maks('c_Chem','a_Chem','SSA') = 81371.73438 ;
maks('c_Chem','a_Chem','ROW') = 1951499 ;
maks('c_Manuf','a_Manuf','USA') = 4882924.5 ;
maks('c_Manuf','a_Manuf','EU_28') = 6352065.5 ;
maks('c_Manuf','a_Manuf','CHN') = 9616432 ;
maks('c_Manuf','a_Manuf','JPN') = 2120199.5 ;
maks('c_Manuf','a_Manuf','IND') = 718331.875 ;
maks('c_Manuf','a_Manuf','SSA') = 385333.0938 ;
maks('c_Manuf','a_Manuf','ROW') = 7441538.5 ;
maks('c_ForestFish','a_ForestFish','USA') = 35976.28125 ;
maks('c_ForestFish','a_ForestFish','EU_28') = 78028.8125 ;
maks('c_ForestFish','a_ForestFish','CHN') = 238364.75 ;
maks('c_ForestFish','a_ForestFish','JPN') = 18438.32812 ;
maks('c_ForestFish','a_ForestFish','IND') = 59494.83594 ;
maks('c_ForestFish','a_ForestFish','SSA') = 55049.98047 ;
maks('c_ForestFish','a_ForestFish','ROW') = 257232.8438 ;
maks('c_Svces','a_Svces','USA') = 21128386 ;
maks('c_Svces','a_Svces','EU_28') = 23743334 ;
maks('c_Svces','a_Svces','CHN') = 10573812 ;
maks('c_Svces','a_Svces','JPN') = 5603045 ;
maks('c_Svces','a_Svces','IND') = 1990432.625 ;
maks('c_Svces','a_Svces','SSA') = 1372334.375 ;
maks('c_Svces','a_Svces','ROW') = 24555948 ;

* evfb data (252 cells)
evfb('Land','a_Rice','USA') = 459.42453 ;
evfb('Land','a_Rice','EU_28') = 82.57416534 ;
evfb('Land','a_Rice','CHN') = 19609.25195 ;
evfb('Land','a_Rice','JPN') = 2545.510742 ;
evfb('Land','a_Rice','IND') = 15126.62988 ;
evfb('Land','a_Rice','SSA') = 3178.473145 ;
evfb('Land','a_Rice','ROW') = 38453.125 ;
evfb('Land','a_Crops','USA') = 33683.65625 ;
evfb('Land','a_Crops','EU_28') = 27376.48633 ;
evfb('Land','a_Crops','CHN') = 71604.1875 ;
evfb('Land','a_Crops','JPN') = 1902.972412 ;
evfb('Land','a_Crops','IND') = 44186.43359 ;
evfb('Land','a_Crops','SSA') = 32450.78516 ;
evfb('Land','a_Crops','ROW') = 154410.8594 ;
evfb('Land','a_Livestock','USA') = 12659.47656 ;
evfb('Land','a_Livestock','EU_28') = 39024.00391 ;
evfb('Land','a_Livestock','CHN') = 57877.96875 ;
evfb('Land','a_Livestock','JPN') = 1333.671021 ;
evfb('Land','a_Livestock','IND') = 26144.26367 ;
evfb('Land','a_Livestock','SSA') = 4887.48877 ;
evfb('Land','a_Livestock','ROW') = 70004.07031 ;
evfb('UnSkLab','a_Rice','USA') = 339.4313049 ;
evfb('UnSkLab','a_Rice','EU_28') = 357.219574 ;
evfb('UnSkLab','a_Rice','CHN') = 45382.78516 ;
evfb('UnSkLab','a_Rice','JPN') = 3524.082764 ;
evfb('UnSkLab','a_Rice','IND') = 21151.91992 ;
evfb('UnSkLab','a_Rice','SSA') = 17266.67969 ;
evfb('UnSkLab','a_Rice','ROW') = 42388.03516 ;
evfb('UnSkLab','a_Crops','USA') = 7024.983398 ;
evfb('UnSkLab','a_Crops','EU_28') = 42447.625 ;
evfb('UnSkLab','a_Crops','CHN') = 119036.75 ;
evfb('UnSkLab','a_Crops','JPN') = 3302.38623 ;
evfb('UnSkLab','a_Crops','IND') = 38022.28125 ;
evfb('UnSkLab','a_Crops','SSA') = 177205.1562 ;
evfb('UnSkLab','a_Crops','ROW') = 223108.1875 ;
evfb('UnSkLab','a_Livestock','USA') = 3095.615967 ;
evfb('UnSkLab','a_Livestock','EU_28') = 34669.78516 ;
evfb('UnSkLab','a_Livestock','CHN') = 106572.7422 ;
evfb('UnSkLab','a_Livestock','JPN') = 2231.884766 ;
evfb('UnSkLab','a_Livestock','IND') = 22497.05273 ;
evfb('UnSkLab','a_Livestock','SSA') = 23411.9707 ;
evfb('UnSkLab','a_Livestock','ROW') = 94056.30469 ;
evfb('UnSkLab','a_FoodProc','USA') = 102134.8203 ;
evfb('UnSkLab','a_FoodProc','EU_28') = 61299.82812 ;
evfb('UnSkLab','a_FoodProc','CHN') = 108911.8516 ;
evfb('UnSkLab','a_FoodProc','JPN') = 15657.45312 ;
evfb('UnSkLab','a_FoodProc','IND') = 16237.2959 ;
evfb('UnSkLab','a_FoodProc','SSA') = 18544.80273 ;
evfb('UnSkLab','a_FoodProc','ROW') = 154834.1094 ;
evfb('UnSkLab','a_Energy','USA') = 58970.32031 ;
evfb('UnSkLab','a_Energy','EU_28') = 24401.82422 ;
evfb('UnSkLab','a_Energy','CHN') = 98969.88281 ;
evfb('UnSkLab','a_Energy','JPN') = 6466.608398 ;
evfb('UnSkLab','a_Energy','IND') = 32907.51562 ;
evfb('UnSkLab','a_Energy','SSA') = 11896.76074 ;
evfb('UnSkLab','a_Energy','ROW') = 140781.5156 ;
evfb('UnSkLab','a_Textiles','USA') = 44310.28125 ;
evfb('UnSkLab','a_Textiles','EU_28') = 24970.27734 ;
evfb('UnSkLab','a_Textiles','CHN') = 129377.0156 ;
evfb('UnSkLab','a_Textiles','JPN') = 3975.290039 ;
evfb('UnSkLab','a_Textiles','IND') = 21508.47852 ;
evfb('UnSkLab','a_Textiles','SSA') = 5020.233398 ;
evfb('UnSkLab','a_Textiles','ROW') = 77738.05469 ;
evfb('UnSkLab','a_Chem','USA') = 141871.3594 ;
evfb('UnSkLab','a_Chem','EU_28') = 64299.79688 ;
evfb('UnSkLab','a_Chem','CHN') = 141437.3906 ;
evfb('UnSkLab','a_Chem','JPN') = 17739.79492 ;
evfb('UnSkLab','a_Chem','IND') = 10907.75391 ;
evfb('UnSkLab','a_Chem','SSA') = 3758.411621 ;
evfb('UnSkLab','a_Chem','ROW') = 113217.6875 ;
evfb('UnSkLab','a_Manuf','USA') = 731973.3125 ;
evfb('UnSkLab','a_Manuf','EU_28') = 342629.2188 ;
evfb('UnSkLab','a_Manuf','CHN') = 779793.875 ;
evfb('UnSkLab','a_Manuf','JPN') = 126188.5625 ;
evfb('UnSkLab','a_Manuf','IND') = 58725.15234 ;
evfb('UnSkLab','a_Manuf','SSA') = 23931.24414 ;
evfb('UnSkLab','a_Manuf','ROW') = 530983.6875 ;
evfb('UnSkLab','a_ForestFish','USA') = 949.039917 ;
evfb('UnSkLab','a_ForestFish','EU_28') = 5537.236328 ;
evfb('UnSkLab','a_ForestFish','CHN') = 59494.85938 ;
evfb('UnSkLab','a_ForestFish','JPN') = 1290.083008 ;
evfb('UnSkLab','a_ForestFish','IND') = 22055.99414 ;
evfb('UnSkLab','a_ForestFish','SSA') = 13900.16992 ;
evfb('UnSkLab','a_ForestFish','ROW') = 39171.65234 ;
evfb('UnSkLab','a_Svces','USA') = 3165214.25 ;
evfb('UnSkLab','a_Svces','EU_28') = 1626034.25 ;
evfb('UnSkLab','a_Svces','CHN') = 1549836.25 ;
evfb('UnSkLab','a_Svces','JPN') = 442755.1562 ;
evfb('UnSkLab','a_Svces','IND') = 290599.75 ;
evfb('UnSkLab','a_Svces','SSA') = 174418.7656 ;
evfb('UnSkLab','a_Svces','ROW') = 2912891.25 ;
evfb('SkLab','a_Rice','USA') = 561.8360596 ;
evfb('SkLab','a_Rice','EU_28') = 206.2525482 ;
evfb('SkLab','a_Rice','CHN') = 4676.574707 ;
evfb('SkLab','a_Rice','JPN') = 302.8323669 ;
evfb('SkLab','a_Rice','IND') = 1462.535278 ;
evfb('SkLab','a_Rice','SSA') = 1037.612793 ;
evfb('SkLab','a_Rice','ROW') = 5377.250488 ;
evfb('SkLab','a_Crops','USA') = 29270.79492 ;
evfb('SkLab','a_Crops','EU_28') = 12129.6084 ;
evfb('SkLab','a_Crops','CHN') = 7478.646484 ;
evfb('SkLab','a_Crops','JPN') = 203.815567 ;
evfb('SkLab','a_Crops','IND') = 138.7285461 ;
evfb('SkLab','a_Crops','SSA') = 7424.033203 ;
evfb('SkLab','a_Crops','ROW') = 18110.58398 ;
evfb('SkLab','a_Livestock','USA') = 12910.76367 ;
evfb('SkLab','a_Livestock','EU_28') = 11784.53027 ;
evfb('SkLab','a_Livestock','CHN') = 6695.555176 ;
evfb('SkLab','a_Livestock','JPN') = 137.6233215 ;
evfb('SkLab','a_Livestock','IND') = 82.08300781 ;
evfb('SkLab','a_Livestock','SSA') = 1489.368164 ;
evfb('SkLab','a_Livestock','ROW') = 11886.04102 ;
evfb('SkLab','a_FoodProc','USA') = 63733.55469 ;
evfb('SkLab','a_FoodProc','EU_28') = 68762.78125 ;
evfb('SkLab','a_FoodProc','CHN') = 21488.82227 ;
evfb('SkLab','a_FoodProc','JPN') = 8311.196289 ;
evfb('SkLab','a_FoodProc','IND') = 2824.223389 ;
evfb('SkLab','a_FoodProc','SSA') = 23751.64062 ;
evfb('SkLab','a_FoodProc','ROW') = 106603.1094 ;
evfb('SkLab','a_Energy','USA') = 48064.77734 ;
evfb('SkLab','a_Energy','EU_28') = 30224.07227 ;
evfb('SkLab','a_Energy','CHN') = 16974.50391 ;
evfb('SkLab','a_Energy','JPN') = 6714.22998 ;
evfb('SkLab','a_Energy','IND') = 51121.39062 ;
evfb('SkLab','a_Energy','SSA') = 7858.8125 ;
evfb('SkLab','a_Energy','ROW') = 133915.5469 ;
evfb('SkLab','a_Textiles','USA') = 27650.23828 ;
evfb('SkLab','a_Textiles','EU_28') = 25444.26172 ;
evfb('SkLab','a_Textiles','CHN') = 25526.69531 ;
evfb('SkLab','a_Textiles','JPN') = 2110.140137 ;
evfb('SkLab','a_Textiles','IND') = 3741.062744 ;
evfb('SkLab','a_Textiles','SSA') = 4668.388184 ;
evfb('SkLab','a_Textiles','ROW') = 53312.25 ;
evfb('SkLab','a_Chem','USA') = 88529.70312 ;
evfb('SkLab','a_Chem','EU_28') = 71350.71094 ;
evfb('SkLab','a_Chem','CHN') = 27906.26562 ;
evfb('SkLab','a_Chem','JPN') = 9416.533203 ;
evfb('SkLab','a_Chem','IND') = 1897.232788 ;
evfb('SkLab','a_Chem','SSA') = 3030.892578 ;
evfb('SkLab','a_Chem','ROW') = 82133.77344 ;
evfb('SkLab','a_Manuf','USA') = 459554.4375 ;
evfb('SkLab','a_Manuf','EU_28') = 373840.375 ;
evfb('SkLab','a_Manuf','CHN') = 148448 ;
evfb('SkLab','a_Manuf','JPN') = 66956.04688 ;
evfb('SkLab','a_Manuf','IND') = 10111.96484 ;
evfb('SkLab','a_Manuf','SSA') = 19811.09375 ;
evfb('SkLab','a_Manuf','ROW') = 375245.875 ;
evfb('SkLab','a_ForestFish','USA') = 3973.129883 ;
evfb('SkLab','a_ForestFish','EU_28') = 1438.24292 ;
evfb('SkLab','a_ForestFish','CHN') = 3737.720215 ;
evfb('SkLab','a_ForestFish','JPN') = 79.49643707 ;
evfb('SkLab','a_ForestFish','IND') = 80.47374725 ;
evfb('SkLab','a_ForestFish','SSA') = 746.4599609 ;
evfb('SkLab','a_ForestFish','ROW') = 3982.174072 ;
evfb('SkLab','a_Svces','USA') = 5124419 ;
evfb('SkLab','a_Svces','EU_28') = 2575614.25 ;
evfb('SkLab','a_Svces','CHN') = 683523.3125 ;
evfb('SkLab','a_Svces','JPN') = 603858 ;
evfb('SkLab','a_Svces','IND') = 369070.9062 ;
evfb('SkLab','a_Svces','SSA') = 257356.6406 ;
evfb('SkLab','a_Svces','ROW') = 3382319.5 ;
evfb('Capital','a_Rice','USA') = 775.1738281 ;
evfb('Capital','a_Rice','EU_28') = 833.4058228 ;
evfb('Capital','a_Rice','CHN') = 42266.39062 ;
evfb('Capital','a_Rice','JPN') = 4232.320801 ;
evfb('Capital','a_Rice','IND') = 11009.9082 ;
evfb('Capital','a_Rice','SSA') = 4745.729492 ;
evfb('Capital','a_Rice','ROW') = 28013.91211 ;
evfb('Capital','a_Crops','USA') = 36049.69531 ;
evfb('Capital','a_Crops','EU_28') = 29595.47266 ;
evfb('Capital','a_Crops','CHN') = 29196.15234 ;
evfb('Capital','a_Crops','JPN') = 3256.578857 ;
evfb('Capital','a_Crops','IND') = 18220.50391 ;
evfb('Capital','a_Crops','SSA') = 45426.64844 ;
evfb('Capital','a_Crops','ROW') = 148455.375 ;
evfb('Capital','a_Livestock','USA') = 15707.02539 ;
evfb('Capital','a_Livestock','EU_28') = 34588.39062 ;
evfb('Capital','a_Livestock','CHN') = 24871.99414 ;
evfb('Capital','a_Livestock','JPN') = 2199.888184 ;
evfb('Capital','a_Livestock','IND') = 10762.8252 ;
evfb('Capital','a_Livestock','SSA') = 8017.022949 ;
evfb('Capital','a_Livestock','ROW') = 70166.32031 ;
evfb('Capital','a_FoodProc','USA') = 118671.1719 ;
evfb('Capital','a_FoodProc','EU_28') = 181505.6875 ;
evfb('Capital','a_FoodProc','CHN') = 153768 ;
evfb('Capital','a_FoodProc','JPN') = 51861.875 ;
evfb('Capital','a_FoodProc','IND') = 18263.06836 ;
evfb('Capital','a_FoodProc','SSA') = 44017.99609 ;
evfb('Capital','a_FoodProc','ROW') = 396772.8438 ;
evfb('Capital','a_Energy','USA') = 286377.6875 ;
evfb('Capital','a_Energy','EU_28') = 218604 ;
evfb('Capital','a_Energy','CHN') = 160782.6719 ;
evfb('Capital','a_Energy','JPN') = 28954.52344 ;
evfb('Capital','a_Energy','IND') = 61076.87109 ;
evfb('Capital','a_Energy','SSA') = 104417.1562 ;
evfb('Capital','a_Energy','ROW') = 1333089.625 ;
evfb('Capital','a_Textiles','USA') = 19738.83594 ;
evfb('Capital','a_Textiles','EU_28') = 54498.69141 ;
evfb('Capital','a_Textiles','CHN') = 106785.2656 ;
evfb('Capital','a_Textiles','JPN') = 1554.058594 ;
evfb('Capital','a_Textiles','IND') = 18519.57422 ;
evfb('Capital','a_Textiles','SSA') = 7182.168457 ;
evfb('Capital','a_Textiles','ROW') = 132809.8281 ;
evfb('Capital','a_Chem','USA') = 173851.3125 ;
evfb('Capital','a_Chem','EU_28') = 284844.3438 ;
evfb('Capital','a_Chem','CHN') = 235594.4062 ;
evfb('Capital','a_Chem','JPN') = 51688.00781 ;
evfb('Capital','a_Chem','IND') = 24209.2832 ;
evfb('Capital','a_Chem','SSA') = 11240.06543 ;
evfb('Capital','a_Chem','ROW') = 325499.625 ;
evfb('Capital','a_Manuf','USA') = 362663.375 ;
evfb('Capital','a_Manuf','EU_28') = 718088.4375 ;
evfb('Capital','a_Manuf','CHN') = 875503.875 ;
evfb('Capital','a_Manuf','JPN') = 263171.9062 ;
evfb('Capital','a_Manuf','IND') = 75690.90625 ;
evfb('Capital','a_Manuf','SSA') = 78006.04688 ;
evfb('Capital','a_Manuf','ROW') = 1238351.625 ;
evfb('Capital','a_ForestFish','USA') = 8910.813477 ;
evfb('Capital','a_ForestFish','EU_28') = 19586.21484 ;
evfb('Capital','a_ForestFish','CHN') = 42511.72656 ;
evfb('Capital','a_ForestFish','JPN') = 4156.864746 ;
evfb('Capital','a_ForestFish','IND') = 17179.43359 ;
evfb('Capital','a_ForestFish','SSA') = 15444.12695 ;
evfb('Capital','a_ForestFish','ROW') = 59257.50781 ;
evfb('Capital','a_Svces','USA') = 3298263.25 ;
evfb('Capital','a_Svces','EU_28') = 6095332 ;
evfb('Capital','a_Svces','CHN') = 2491098.25 ;
evfb('Capital','a_Svces','JPN') = 1733347.875 ;
evfb('Capital','a_Svces','IND') = 560215.8125 ;
evfb('Capital','a_Svces','SSA') = 332339.6562 ;
evfb('Capital','a_Svces','ROW') = 6730628.5 ;
evfb('NatRes','a_Energy','USA') = 95806.875 ;
evfb('NatRes','a_Energy','EU_28') = 23758.05078 ;
evfb('NatRes','a_Energy','CHN') = 72574.90625 ;
evfb('NatRes','a_Energy','JPN') = 118.5942993 ;
evfb('NatRes','a_Energy','IND') = 16108.47168 ;
evfb('NatRes','a_Energy','SSA') = 54014.31641 ;
evfb('NatRes','a_Energy','ROW') = 605398.125 ;
evfb('NatRes','a_Manuf','USA') = 3596.048828 ;
evfb('NatRes','a_Manuf','EU_28') = 6885.617188 ;
evfb('NatRes','a_Manuf','CHN') = 21891.55273 ;
evfb('NatRes','a_Manuf','JPN') = 481.9685974 ;
evfb('NatRes','a_Manuf','IND') = 790.5274048 ;
evfb('NatRes','a_Manuf','SSA') = 3261.530518 ;
evfb('NatRes','a_Manuf','ROW') = 34607.60938 ;
evfb('NatRes','a_ForestFish','USA') = 3523.191406 ;
evfb('NatRes','a_ForestFish','EU_28') = 8274.930664 ;
evfb('NatRes','a_ForestFish','CHN') = 43121.14453 ;
evfb('NatRes','a_ForestFish','JPN') = 2949.691406 ;
evfb('NatRes','a_ForestFish','IND') = 8052.599609 ;
evfb('NatRes','a_ForestFish','SSA') = 8409.883789 ;
evfb('NatRes','a_ForestFish','ROW') = 38519.97656 ;

* evfp data (252 cells)
evfp('Land','a_Rice','USA') = 383.4012146 ;
evfp('Land','a_Rice','EU_28') = 63.30686188 ;
evfp('Land','a_Rice','CHN') = 16775.7168 ;
evfp('Land','a_Rice','JPN') = 1688.984497 ;
evfp('Land','a_Rice','IND') = 15128.14746 ;
evfp('Land','a_Rice','SSA') = 3260.503906 ;
evfp('Land','a_Rice','ROW') = 38548.73047 ;
evfp('Land','a_Crops','USA') = 27266.92188 ;
evfp('Land','a_Crops','EU_28') = 16797.98633 ;
evfp('Land','a_Crops','CHN') = 63022.99609 ;
evfp('Land','a_Crops','JPN') = 1677.276733 ;
evfp('Land','a_Crops','IND') = 44190.86719 ;
evfp('Land','a_Crops','SSA') = 33195.9375 ;
evfp('Land','a_Crops','ROW') = 152535.2812 ;
evfp('Land','a_Livestock','USA') = 12011.96582 ;
evfp('Land','a_Livestock','EU_28') = 13331.00391 ;
evfp('Land','a_Livestock','CHN') = 56348.95312 ;
evfp('Land','a_Livestock','JPN') = 1132.739014 ;
evfp('Land','a_Livestock','IND') = 26146.88672 ;
evfp('Land','a_Livestock','SSA') = 4993.427734 ;
evfp('Land','a_Livestock','ROW') = 69431.83594 ;
evfp('UnSkLab','a_Rice','USA') = 374.4065857 ;
evfp('UnSkLab','a_Rice','EU_28') = 491.2633972 ;
evfp('UnSkLab','a_Rice','CHN') = 46019.06641 ;
evfp('UnSkLab','a_Rice','JPN') = 4777.07959 ;
evfp('UnSkLab','a_Rice','IND') = 21154.04102 ;
evfp('UnSkLab','a_Rice','SSA') = 17972.99609 ;
evfp('UnSkLab','a_Rice','ROW') = 44152.05078 ;
evfp('UnSkLab','a_Crops','USA') = 7152.055176 ;
evfp('UnSkLab','a_Crops','EU_28') = 54628.22656 ;
evfp('UnSkLab','a_Crops','CHN') = 120640.0781 ;
evfp('UnSkLab','a_Crops','JPN') = 4476.550293 ;
evfp('UnSkLab','a_Crops','IND') = 38026.09375 ;
evfp('UnSkLab','a_Crops','SSA') = 183289.1719 ;
evfp('UnSkLab','a_Crops','ROW') = 245667.0781 ;
evfp('UnSkLab','a_Livestock','USA') = 3150.712891 ;
evfp('UnSkLab','a_Livestock','EU_28') = 42548.01953 ;
evfp('UnSkLab','a_Livestock','CHN') = 107864.4688 ;
evfp('UnSkLab','a_Livestock','JPN') = 3023.212158 ;
evfp('UnSkLab','a_Livestock','IND') = 22499.30859 ;
evfp('UnSkLab','a_Livestock','SSA') = 24250.50977 ;
evfp('UnSkLab','a_Livestock','ROW') = 104585.5547 ;
evfp('UnSkLab','a_FoodProc','USA') = 116229.8906 ;
evfp('UnSkLab','a_FoodProc','EU_28') = 93594.29688 ;
evfp('UnSkLab','a_FoodProc','CHN') = 111587.4062 ;
evfp('UnSkLab','a_FoodProc','JPN') = 23210.64844 ;
evfp('UnSkLab','a_FoodProc','IND') = 16238.9248 ;
evfp('UnSkLab','a_FoodProc','SSA') = 19101.99023 ;
evfp('UnSkLab','a_FoodProc','ROW') = 171666.8438 ;
evfp('UnSkLab','a_Energy','USA') = 67108.49219 ;
evfp('UnSkLab','a_Energy','EU_28') = 36632.76172 ;
evfp('UnSkLab','a_Energy','CHN') = 101401.2031 ;
evfp('UnSkLab','a_Energy','JPN') = 9586.117188 ;
evfp('UnSkLab','a_Energy','IND') = 32910.81641 ;
evfp('UnSkLab','a_Energy','SSA') = 12496.83398 ;
evfp('UnSkLab','a_Energy','ROW') = 163998.1094 ;
evfp('UnSkLab','a_Textiles','USA') = 50425.30469 ;
evfp('UnSkLab','a_Textiles','EU_28') = 38263.70312 ;
evfp('UnSkLab','a_Textiles','CHN') = 132555.3281 ;
evfp('UnSkLab','a_Textiles','JPN') = 5892.97998 ;
evfp('UnSkLab','a_Textiles','IND') = 21510.63672 ;
evfp('UnSkLab','a_Textiles','SSA') = 5187.838379 ;
evfp('UnSkLab','a_Textiles','ROW') = 86277.96875 ;
evfp('UnSkLab','a_Chem','USA') = 161450.2656 ;
evfp('UnSkLab','a_Chem','EU_28') = 98684.71875 ;
evfp('UnSkLab','a_Chem','CHN') = 144911.9844 ;
evfp('UnSkLab','a_Chem','JPN') = 26297.51758 ;
evfp('UnSkLab','a_Chem','IND') = 10908.84766 ;
evfp('UnSkLab','a_Chem','SSA') = 3910.633789 ;
evfp('UnSkLab','a_Chem','ROW') = 125984.375 ;
evfp('UnSkLab','a_Manuf','USA') = 832988.9375 ;
evfp('UnSkLab','a_Manuf','EU_28') = 525459 ;
evfp('UnSkLab','a_Manuf','CHN') = 798950.5 ;
evfp('UnSkLab','a_Manuf','JPN') = 187062.25 ;
evfp('UnSkLab','a_Manuf','IND') = 58731.04297 ;
evfp('UnSkLab','a_Manuf','SSA') = 24848.51367 ;
evfp('UnSkLab','a_Manuf','ROW') = 602997.375 ;
evfp('UnSkLab','a_ForestFish','USA') = 1080.011841 ;
evfp('UnSkLab','a_ForestFish','EU_28') = 8335.216797 ;
evfp('UnSkLab','a_ForestFish','CHN') = 60956.42578 ;
evfp('UnSkLab','a_ForestFish','JPN') = 1912.422363 ;
evfp('UnSkLab','a_ForestFish','IND') = 22058.20703 ;
evfp('UnSkLab','a_ForestFish','SSA') = 14412.79102 ;
evfp('UnSkLab','a_ForestFish','ROW') = 42728.22656 ;
evfp('UnSkLab','a_Svces','USA') = 3602028.25 ;
evfp('UnSkLab','a_Svces','EU_28') = 2453186.75 ;
evfp('UnSkLab','a_Svces','CHN') = 1587910 ;
evfp('UnSkLab','a_Svces','JPN') = 656341.375 ;
evfp('UnSkLab','a_Svces','IND') = 290628.9062 ;
evfp('UnSkLab','a_Svces','SSA') = 180639.6719 ;
evfp('UnSkLab','a_Svces','ROW') = 3291478.75 ;
evfp('SkLab','a_Rice','USA') = 590.645752 ;
evfp('SkLab','a_Rice','EU_28') = 300.639801 ;
evfp('SkLab','a_Rice','CHN') = 4761.278809 ;
evfp('SkLab','a_Rice','JPN') = 420.5965881 ;
evfp('SkLab','a_Rice','IND') = 1462.682007 ;
evfp('SkLab','a_Rice','SSA') = 1079.09436 ;
evfp('SkLab','a_Rice','ROW') = 5937.080566 ;
evfp('SkLab','a_Crops','USA') = 29853.05469 ;
evfp('SkLab','a_Crops','EU_28') = 15332.80566 ;
evfp('SkLab','a_Crops','CHN') = 7579.123047 ;
evfp('SkLab','a_Crops','JPN') = 275.7335205 ;
evfp('SkLab','a_Crops','IND') = 138.7424622 ;
evfp('SkLab','a_Crops','SSA') = 7681.348633 ;
evfp('SkLab','a_Crops','ROW') = 19649.57227 ;
evfp('SkLab','a_Livestock','USA') = 13151.24121 ;
evfp('SkLab','a_Livestock','EU_28') = 12581.37402 ;
evfp('SkLab','a_Livestock','CHN') = 6776.504395 ;
evfp('SkLab','a_Livestock','JPN') = 186.2150421 ;
evfp('SkLab','a_Livestock','IND') = 82.09124756 ;
evfp('SkLab','a_Livestock','SSA') = 1545.343872 ;
evfp('SkLab','a_Livestock','ROW') = 12793 ;
evfp('SkLab','a_FoodProc','USA') = 72529.07812 ;
evfp('SkLab','a_FoodProc','EU_28') = 103303.6641 ;
evfp('SkLab','a_FoodProc','CHN') = 22016.72266 ;
evfp('SkLab','a_FoodProc','JPN') = 12320.53809 ;
evfp('SkLab','a_FoodProc','IND') = 2824.506592 ;
evfp('SkLab','a_FoodProc','SSA') = 24658.02344 ;
evfp('SkLab','a_FoodProc','ROW') = 120254.0547 ;
evfp('SkLab','a_Energy','USA') = 54697.9375 ;
evfp('SkLab','a_Energy','EU_28') = 45028.62891 ;
evfp('SkLab','a_Energy','CHN') = 17391.50391 ;
evfp('SkLab','a_Energy','JPN') = 9953.191406 ;
evfp('SkLab','a_Energy','IND') = 51126.51562 ;
evfp('SkLab','a_Energy','SSA') = 8243.805664 ;
evfp('SkLab','a_Energy','ROW') = 157627.9062 ;
evfp('SkLab','a_Textiles','USA') = 31466.09766 ;
evfp('SkLab','a_Textiles','EU_28') = 38622.80469 ;
evfp('SkLab','a_Textiles','CHN') = 26153.79102 ;
evfp('SkLab','a_Textiles','JPN') = 3128.076904 ;
evfp('SkLab','a_Textiles','IND') = 3741.437988 ;
evfp('SkLab','a_Textiles','SSA') = 4845.708984 ;
evfp('SkLab','a_Textiles','ROW') = 60057.4375 ;
evfp('SkLab','a_Chem','USA') = 100747.2109 ;
evfp('SkLab','a_Chem','EU_28') = 107907.9141 ;
evfp('SkLab','a_Chem','CHN') = 28591.81836 ;
evfp('SkLab','a_Chem','JPN') = 13959.09277 ;
evfp('SkLab','a_Chem','IND') = 1897.423096 ;
evfp('SkLab','a_Chem','SSA') = 3152.848877 ;
evfp('SkLab','a_Chem','ROW') = 93473.88281 ;
evfp('SkLab','a_Manuf','USA') = 522975.0625 ;
evfp('SkLab','a_Manuf','EU_28') = 564810.4375 ;
evfp('SkLab','a_Manuf','CHN') = 152094.8125 ;
evfp('SkLab','a_Manuf','JPN') = 99255.82031 ;
evfp('SkLab','a_Manuf','IND') = 10112.97949 ;
evfp('SkLab','a_Manuf','SSA') = 20560.25781 ;
evfp('SkLab','a_Manuf','ROW') = 428422.7188 ;
evfp('SkLab','a_ForestFish','USA') = 4521.439941 ;
evfp('SkLab','a_ForestFish','EU_28') = 2116.699951 ;
evfp('SkLab','a_ForestFish','CHN') = 3829.541992 ;
evfp('SkLab','a_ForestFish','JPN') = 117.8457108 ;
evfp('SkLab','a_ForestFish','IND') = 80.48181915 ;
evfp('SkLab','a_ForestFish','SSA') = 773.52771 ;
evfp('SkLab','a_ForestFish','ROW') = 4369.262695 ;
evfp('SkLab','a_Svces','USA') = 5831612.5 ;
evfp('SkLab','a_Svces','EU_28') = 3909400.75 ;
evfp('SkLab','a_Svces','CHN') = 700314.9375 ;
evfp('SkLab','a_Svces','JPN') = 895160.625 ;
evfp('SkLab','a_Svces','IND') = 369107.9062 ;
evfp('SkLab','a_Svces','SSA') = 266994.4062 ;
evfp('SkLab','a_Svces','ROW') = 3842796.25 ;
evfp('Capital','a_Rice','USA') = 742.5289917 ;
evfp('Capital','a_Rice','EU_28') = 811.3911133 ;
evfp('Capital','a_Rice','CHN') = 41914.28906 ;
evfp('Capital','a_Rice','JPN') = 3882.698242 ;
evfp('Capital','a_Rice','IND') = 10961.01562 ;
evfp('Capital','a_Rice','SSA') = 4866.415039 ;
evfp('Capital','a_Rice','ROW') = 28110.93164 ;
evfp('Capital','a_Crops','USA') = 33109.83203 ;
evfp('Capital','a_Crops','EU_28') = 20368.52344 ;
evfp('Capital','a_Crops','CHN') = 26078.48242 ;
evfp('Capital','a_Crops','JPN') = 2888.643311 ;
evfp('Capital','a_Crops','IND') = 18078.08203 ;
evfp('Capital','a_Crops','SSA') = 46442.51953 ;
evfp('Capital','a_Crops','ROW') = 146411.8906 ;
evfp('Capital','a_Livestock','USA') = 14585.95996 ;
evfp('Capital','a_Livestock','EU_28') = 16657.05078 ;
evfp('Capital','a_Livestock','CHN') = 23316.80859 ;
evfp('Capital','a_Livestock','JPN') = 1950.828369 ;
evfp('Capital','a_Livestock','IND') = 10696.4541 ;
evfp('Capital','a_Livestock','SSA') = 8171.756836 ;
evfp('Capital','a_Livestock','ROW') = 65961.84375 ;
evfp('Capital','a_FoodProc','USA') = 122564.2266 ;
evfp('Capital','a_FoodProc','EU_28') = 187333.2656 ;
evfp('Capital','a_FoodProc','CHN') = 157545.5 ;
evfp('Capital','a_FoodProc','JPN') = 53491.27344 ;
evfp('Capital','a_FoodProc','IND') = 18264.90039 ;
evfp('Capital','a_FoodProc','SSA') = 44770.82812 ;
evfp('Capital','a_FoodProc','ROW') = 404368.9062 ;
evfp('Capital','a_Energy','USA') = 295772.4375 ;
evfp('Capital','a_Energy','EU_28') = 225029.6406 ;
evfp('Capital','a_Energy','CHN') = 164732.5 ;
evfp('Capital','a_Energy','JPN') = 29864.2168 ;
evfp('Capital','a_Energy','IND') = 61083 ;
evfp('Capital','a_Energy','SSA') = 107007.1016 ;
evfp('Capital','a_Energy','ROW') = 1361533.125 ;
evfp('Capital','a_Textiles','USA') = 20386.37695 ;
evfp('Capital','a_Textiles','EU_28') = 55693.71484 ;
evfp('Capital','a_Textiles','CHN') = 109408.5781 ;
evfp('Capital','a_Textiles','JPN') = 1602.884155 ;
evfp('Capital','a_Textiles','IND') = 18521.43164 ;
evfp('Capital','a_Textiles','SSA') = 7335.664551 ;
evfp('Capital','a_Textiles','ROW') = 134632.8281 ;
evfp('Capital','a_Chem','USA') = 179554.5781 ;
evfp('Capital','a_Chem','EU_28') = 292979.625 ;
evfp('Capital','a_Chem','CHN') = 241382.0781 ;
evfp('Capital','a_Chem','JPN') = 53311.94922 ;
evfp('Capital','a_Chem','IND') = 24211.71094 ;
evfp('Capital','a_Chem','SSA') = 11478.91797 ;
evfp('Capital','a_Chem','ROW') = 332346.2812 ;
evfp('Capital','a_Manuf','USA') = 374560.6875 ;
evfp('Capital','a_Manuf','EU_28') = 735824.25 ;
evfp('Capital','a_Manuf','CHN') = 897011.75 ;
evfp('Capital','a_Manuf','JPN') = 271440.2812 ;
evfp('Capital','a_Manuf','IND') = 75698.5 ;
evfp('Capital','a_Manuf','SSA') = 79748.6875 ;
evfp('Capital','a_Manuf','ROW') = 1265512.125 ;
evfp('Capital','a_ForestFish','USA') = 9203.136719 ;
evfp('Capital','a_ForestFish','EU_28') = 20219.16406 ;
evfp('Capital','a_ForestFish','CHN') = 43556.07812 ;
evfp('Capital','a_ForestFish','JPN') = 4287.465332 ;
evfp('Capital','a_ForestFish','IND') = 17181.15625 ;
evfp('Capital','a_ForestFish','SSA') = 15700.63184 ;
evfp('Capital','a_ForestFish','ROW') = 60114.93359 ;
evfp('Capital','a_Svces','USA') = 3406464.25 ;
evfp('Capital','a_Svces','EU_28') = 6279756 ;
evfp('Capital','a_Svces','CHN') = 2552295.25 ;
evfp('Capital','a_Svces','JPN') = 1787806.25 ;
evfp('Capital','a_Svces','IND') = 560272 ;
evfp('Capital','a_Svces','SSA') = 338850.6562 ;
evfp('Capital','a_Svces','ROW') = 6879495 ;
evfp('NatRes','a_Energy','USA') = 98949.85938 ;
evfp('NatRes','a_Energy','EU_28') = 24430.06641 ;
evfp('NatRes','a_Energy','CHN') = 74357.79688 ;
evfp('NatRes','a_Energy','JPN') = 122.3203049 ;
evfp('NatRes','a_Energy','IND') = 16110.08789 ;
evfp('NatRes','a_Energy','SSA') = 55328.08203 ;
evfp('NatRes','a_Energy','ROW') = 618501.5625 ;
evfp('NatRes','a_Manuf','USA') = 3714.018799 ;
evfp('NatRes','a_Manuf','EU_28') = 7102.917969 ;
evfp('NatRes','a_Manuf','CHN') = 22429.3457 ;
evfp('NatRes','a_Manuf','JPN') = 497.1111145 ;
evfp('NatRes','a_Manuf','IND') = 790.6066895 ;
evfp('NatRes','a_Manuf','SSA') = 3335.216309 ;
evfp('NatRes','a_Manuf','ROW') = 35457.05469 ;
evfp('NatRes','a_ForestFish','USA') = 3638.770996 ;
evfp('NatRes','a_ForestFish','EU_28') = 8543.325195 ;
evfp('NatRes','a_ForestFish','CHN') = 44180.46875 ;
evfp('NatRes','a_ForestFish','JPN') = 3042.36499 ;
evfp('NatRes','a_ForestFish','IND') = 8053.407227 ;
evfp('NatRes','a_ForestFish','SSA') = 8577.161133 ;
evfp('NatRes','a_ForestFish','ROW') = 39110.92578 ;

* evos data (252 cells)
evos('Land','a_Rice','USA') = 419.8306274 ;
evos('Land','a_Rice','EU_28') = 78.44800568 ;
evos('Land','a_Rice','CHN') = 17990.44727 ;
evos('Land','a_Rice','JPN') = 2392.927002 ;
evos('Land','a_Rice','IND') = 14020.01562 ;
evos('Land','a_Rice','SSA') = 2964.247314 ;
evos('Land','a_Rice','ROW') = 35736.09375 ;
evos('Land','a_Crops','USA') = 30780.74609 ;
evos('Land','a_Crops','EU_28') = 26008.50781 ;
evos('Land','a_Crops','CHN') = 65693.03906 ;
evos('Land','a_Crops','JPN') = 1788.903809 ;
evos('Land','a_Crops','IND') = 40953.89844 ;
evos('Land','a_Crops','SSA') = 30263.63867 ;
evos('Land','a_Crops','ROW') = 143500.4688 ;
evos('Land','a_Livestock','USA') = 11568.46387 ;
evos('Land','a_Livestock','EU_28') = 37074.00781 ;
evos('Land','a_Livestock','CHN') = 53099.96484 ;
evos('Land','a_Livestock','JPN') = 1253.727661 ;
evos('Land','a_Livestock','IND') = 24231.63477 ;
evos('Land','a_Livestock','SSA') = 4558.077148 ;
evos('Land','a_Livestock','ROW') = 65057.70703 ;
evos('UnSkLab','a_Rice','USA') = 287.3590393 ;
evos('UnSkLab','a_Rice','EU_28') = 247.5257874 ;
evos('UnSkLab','a_Rice','CHN') = 43909.58203 ;
evos('UnSkLab','a_Rice','JPN') = 2921.252197 ;
evos('UnSkLab','a_Rice','IND') = 20467.92578 ;
evos('UnSkLab','a_Rice','SSA') = 15119.21875 ;
evos('UnSkLab','a_Rice','ROW') = 37238.81641 ;
evos('UnSkLab','a_Crops','USA') = 5947.27832 ;
evos('UnSkLab','a_Crops','EU_28') = 29412.95117 ;
evos('UnSkLab','a_Crops','CHN') = 115172.6094 ;
evos('UnSkLab','a_Crops','JPN') = 2737.479248 ;
evos('UnSkLab','a_Crops','IND') = 36792.74609 ;
evos('UnSkLab','a_Crops','SSA') = 155166.1094 ;
evos('UnSkLab','a_Crops','ROW') = 196005.4062 ;
evos('UnSkLab','a_Livestock','USA') = 2620.716553 ;
evos('UnSkLab','a_Livestock','EU_28') = 24023.50391 ;
evos('UnSkLab','a_Livestock','CHN') = 103113.2109 ;
evos('UnSkLab','a_Livestock','JPN') = 1850.098022 ;
evos('UnSkLab','a_Livestock','IND') = 21769.5625 ;
evos('UnSkLab','a_Livestock','SSA') = 20500.21875 ;
evos('UnSkLab','a_Livestock','ROW') = 82630.51562 ;
evos('UnSkLab','a_FoodProc','USA') = 86466.28906 ;
evos('UnSkLab','a_FoodProc','EU_28') = 42476.08203 ;
evos('UnSkLab','a_FoodProc','CHN') = 105376.3906 ;
evos('UnSkLab','a_FoodProc','JPN') = 12979.08594 ;
evos('UnSkLab','a_FoodProc','IND') = 15712.22852 ;
evos('UnSkLab','a_FoodProc','SSA') = 16238.38184 ;
evos('UnSkLab','a_FoodProc','ROW') = 136025.1406 ;
evos('UnSkLab','a_Energy','USA') = 49923.66406 ;
evos('UnSkLab','a_Energy','EU_28') = 16908.5957 ;
evos('UnSkLab','a_Energy','CHN') = 95757.14844 ;
evos('UnSkLab','a_Energy','JPN') = 5360.428711 ;
evos('UnSkLab','a_Energy','IND') = 31843.38086 ;
evos('UnSkLab','a_Energy','SSA') = 10417.1582 ;
evos('UnSkLab','a_Energy','ROW') = 123679.6328 ;
evos('UnSkLab','a_Textiles','USA') = 37512.625 ;
evos('UnSkLab','a_Textiles','EU_28') = 17302.48828 ;
evos('UnSkLab','a_Textiles','CHN') = 125177.2109 ;
evos('UnSkLab','a_Textiles','JPN') = 3295.275879 ;
evos('UnSkLab','a_Textiles','IND') = 20812.95508 ;
evos('UnSkLab','a_Textiles','SSA') = 4395.866211 ;
evos('UnSkLab','a_Textiles','ROW') = 68294.57812 ;
evos('UnSkLab','a_Chem','USA') = 120106.8203 ;
evos('UnSkLab','a_Chem','EU_28') = 44554.83203 ;
evos('UnSkLab','a_Chem','CHN') = 136846.0938 ;
evos('UnSkLab','a_Chem','JPN') = 14705.22168 ;
evos('UnSkLab','a_Chem','IND') = 10555.02734 ;
evos('UnSkLab','a_Chem','SSA') = 3290.977051 ;
evos('UnSkLab','a_Chem','ROW') = 99464.20312 ;
evos('UnSkLab','a_Manuf','USA') = 619681.0625 ;
evos('UnSkLab','a_Manuf','EU_28') = 237415.7812 ;
evos('UnSkLab','a_Manuf','CHN') = 754480.4375 ;
evos('UnSkLab','a_Manuf','JPN') = 104602.7188 ;
evos('UnSkLab','a_Manuf','IND') = 56826.14844 ;
evos('UnSkLab','a_Manuf','SSA') = 20954.91016 ;
evos('UnSkLab','a_Manuf','ROW') = 466480.75 ;
evos('UnSkLab','a_ForestFish','USA') = 803.4473877 ;
evos('UnSkLab','a_ForestFish','EU_28') = 3836.880371 ;
evos('UnSkLab','a_ForestFish','CHN') = 57563.55469 ;
evos('UnSkLab','a_ForestFish','JPN') = 1069.401123 ;
evos('UnSkLab','a_ForestFish','IND') = 21342.76562 ;
evos('UnSkLab','a_ForestFish','SSA') = 12171.40234 ;
evos('UnSkLab','a_ForestFish','ROW') = 34413.15234 ;
evos('UnSkLab','a_Svces','USA') = 2679637.75 ;
evos('UnSkLab','a_Svces','EU_28') = 1126717.125 ;
evos('UnSkLab','a_Svces','CHN') = 1499525.875 ;
evos('UnSkLab','a_Svces','JPN') = 367017.3438 ;
evos('UnSkLab','a_Svces','IND') = 281202.5625 ;
evos('UnSkLab','a_Svces','SSA') = 152726.2656 ;
evos('UnSkLab','a_Svces','ROW') = 2559038.5 ;
evos('SkLab','a_Rice','USA') = 475.6446228 ;
evos('SkLab','a_Rice','EU_28') = 141.6131897 ;
evos('SkLab','a_Rice','CHN') = 4524.765137 ;
evos('SkLab','a_Rice','JPN') = 251.0297546 ;
evos('SkLab','a_Rice','IND') = 1415.240845 ;
evos('SkLab','a_Rice','SSA') = 893.6096802 ;
evos('SkLab','a_Rice','ROW') = 4645.475586 ;
evos('SkLab','a_Crops','USA') = 24780.35352 ;
evos('SkLab','a_Crops','EU_28') = 8328.200195 ;
evos('SkLab','a_Crops','CHN') = 7235.875977 ;
evos('SkLab','a_Crops','JPN') = 168.9508057 ;
evos('SkLab','a_Crops','IND') = 134.2424469 ;
evos('SkLab','a_Crops','SSA') = 6393.703125 ;
evos('SkLab','a_Crops','ROW') = 15645.96582 ;
evos('SkLab','a_Livestock','USA') = 10930.12012 ;
evos('SkLab','a_Livestock','EU_28') = 8091.269531 ;
evos('SkLab','a_Livestock','CHN') = 6478.206055 ;
evos('SkLab','a_Livestock','JPN') = 114.0814285 ;
evos('SkLab','a_Livestock','IND') = 79.42866516 ;
evos('SkLab','a_Livestock','SSA') = 1282.669067 ;
evos('SkLab','a_Livestock','ROW') = 10268.50293 ;
evos('SkLab','a_FoodProc','USA') = 53956.17188 ;
evos('SkLab','a_FoodProc','EU_28') = 47212.58984 ;
evos('SkLab','a_FoodProc','CHN') = 20791.25781 ;
evos('SkLab','a_FoodProc','JPN') = 6889.47998 ;
evos('SkLab','a_FoodProc','IND') = 2732.895752 ;
evos('SkLab','a_FoodProc','SSA') = 20455.31445 ;
evos('SkLab','a_FoodProc','ROW') = 92095.78906 ;
evos('SkLab','a_Energy','USA') = 40691.14844 ;
evos('SkLab','a_Energy','EU_28') = 20751.875 ;
evos('SkLab','a_Energy','CHN') = 16423.48242 ;
evos('SkLab','a_Energy','JPN') = 5565.691406 ;
evos('SkLab','a_Energy','IND') = 49468.26562 ;
evos('SkLab','a_Energy','SSA') = 6768.142578 ;
evos('SkLab','a_Energy','ROW') = 115691.3594 ;
evos('SkLab','a_Textiles','USA') = 23408.40625 ;
evos('SkLab','a_Textiles','EU_28') = 17470.05469 ;
evos('SkLab','a_Textiles','CHN') = 24698.05273 ;
evos('SkLab','a_Textiles','JPN') = 1749.178833 ;
evos('SkLab','a_Textiles','IND') = 3620.086914 ;
evos('SkLab','a_Textiles','SSA') = 4020.494873 ;
evos('SkLab','a_Textiles','ROW') = 46057.13672 ;
evos('SkLab','a_Chem','USA') = 74948.33594 ;
evos('SkLab','a_Chem','EU_28') = 48989.46094 ;
evos('SkLab','a_Chem','CHN') = 27000.37891 ;
evos('SkLab','a_Chem','JPN') = 7805.737793 ;
evos('SkLab','a_Chem','IND') = 1835.881348 ;
evos('SkLab','a_Chem','SSA') = 2610.255859 ;
evos('SkLab','a_Chem','ROW') = 70956.42188 ;
evos('SkLab','a_Manuf','USA') = 389054.0312 ;
evos('SkLab','a_Manuf','EU_28') = 256679.1406 ;
evos('SkLab','a_Manuf','CHN') = 143629.125 ;
evos('SkLab','a_Manuf','JPN') = 55502.52344 ;
evos('SkLab','a_Manuf','IND') = 9784.97168 ;
evos('SkLab','a_Manuf','SSA') = 17061.64844 ;
evos('SkLab','a_Manuf','ROW') = 324179.7188 ;
evos('SkLab','a_ForestFish','USA') = 3363.61084 ;
evos('SkLab','a_ForestFish','EU_28') = 987.4989624 ;
evos('SkLab','a_ForestFish','CHN') = 3616.387207 ;
evos('SkLab','a_ForestFish','JPN') = 65.89775085 ;
evos('SkLab','a_ForestFish','IND') = 77.8714447 ;
evos('SkLab','a_ForestFish','SSA') = 642.8639526 ;
evos('SkLab','a_ForestFish','ROW') = 3440.251221 ;
evos('SkLab','a_Svces','USA') = 4338280.5 ;
evos('SkLab','a_Svces','EU_28') = 1768419 ;
evos('SkLab','a_Svces','CHN') = 661334.9375 ;
evos('SkLab','a_Svces','JPN') = 500561.8438 ;
evos('SkLab','a_Svces','IND') = 357136.1562 ;
evos('SkLab','a_Svces','SSA') = 221639.8906 ;
evos('SkLab','a_Svces','ROW') = 2922029.25 ;
evos('Capital','a_Rice','USA') = 708.3681641 ;
evos('Capital','a_Rice','EU_28') = 784.0200806 ;
evos('Capital','a_Rice','CHN') = 38777.17969 ;
evos('Capital','a_Rice','JPN') = 3978.625977 ;
evos('Capital','a_Rice','IND') = 10204.46094 ;
evos('Capital','a_Rice','SSA') = 4378.192871 ;
evos('Capital','a_Rice','ROW') = 25754.84766 ;
evos('Capital','a_Crops','USA') = 32942.875 ;
evos('Capital','a_Crops','EU_28') = 27841.70898 ;
evos('Capital','a_Crops','CHN') = 26785.92773 ;
evos('Capital','a_Crops','JPN') = 3061.37207 ;
evos('Capital','a_Crops','IND') = 16887.55273 ;
evos('Capital','a_Crops','SSA') = 41908.54688 ;
evos('Capital','a_Crops','ROW') = 136483.8125 ;
evos('Capital','a_Livestock','USA') = 14353.37012 ;
evos('Capital','a_Livestock','EU_28') = 32538.75781 ;
evos('Capital','a_Livestock','CHN') = 22818.74023 ;
evos('Capital','a_Livestock','JPN') = 2068.021973 ;
evos('Capital','a_Livestock','IND') = 9975.453125 ;
evos('Capital','a_Livestock','SSA') = 7396.137695 ;
evos('Capital','a_Livestock','ROW') = 64508.05078 ;
evos('Capital','a_FoodProc','USA') = 108443.9062 ;
evos('Capital','a_FoodProc','EU_28') = 170750.0625 ;
evos('Capital','a_FoodProc','CHN') = 141074.0156 ;
evos('Capital','a_FoodProc','JPN') = 48753.15625 ;
evos('Capital','a_FoodProc','IND') = 16927.00391 ;
evos('Capital','a_FoodProc','SSA') = 40608.98828 ;
evos('Capital','a_FoodProc','ROW') = 364776.7812 ;
evos('Capital','a_Energy','USA') = 261697.2031 ;
evos('Capital','a_Energy','EU_28') = 205650.0156 ;
evos('Capital','a_Energy','CHN') = 147509.6094 ;
evos('Capital','a_Energy','JPN') = 27218.92383 ;
evos('Capital','a_Energy','IND') = 56608.69141 ;
evos('Capital','a_Energy','SSA') = 96330.48438 ;
evos('Capital','a_Energy','ROW') = 1225588.25 ;
evos('Capital','a_Textiles','USA') = 18037.71094 ;
evos('Capital','a_Textiles','EU_28') = 51269.21875 ;
evos('Capital','a_Textiles','CHN') = 97969.83594 ;
evos('Capital','a_Textiles','JPN') = 1460.904785 ;
evos('Capital','a_Textiles','IND') = 17164.74414 ;
evos('Capital','a_Textiles','SSA') = 6625.939453 ;
evos('Capital','a_Textiles','ROW') = 122099.9375 ;
evos('Capital','a_Chem','USA') = 158868.5312 ;
evos('Capital','a_Chem','EU_28') = 267965.0938 ;
evos('Capital','a_Chem','CHN') = 216145.4219 ;
evos('Capital','a_Chem','JPN') = 48589.71094 ;
evos('Capital','a_Chem','IND') = 22438.21289 ;
evos('Capital','a_Chem','SSA') = 10369.56934 ;
evos('Capital','a_Chem','ROW') = 299251.0938 ;
evos('Capital','a_Manuf','USA') = 331408.4688 ;
evos('Capital','a_Manuf','EU_28') = 675536.125 ;
evos('Capital','a_Manuf','CHN') = 803228.5 ;
evos('Capital','a_Manuf','JPN') = 247396.7812 ;
evos('Capital','a_Manuf','IND') = 70153.61719 ;
evos('Capital','a_Manuf','SSA') = 71964.80469 ;
evos('Capital','a_Manuf','ROW') = 1138490 ;
evos('Capital','a_ForestFish','USA') = 8142.865723 ;
evos('Capital','a_ForestFish','EU_28') = 18425.57812 ;
evos('Capital','a_ForestFish','CHN') = 39002.26172 ;
evos('Capital','a_ForestFish','JPN') = 3907.692871 ;
evos('Capital','a_ForestFish','IND') = 15922.64453 ;
evos('Capital','a_ForestFish','SSA') = 14248.04395 ;
evos('Capital','a_ForestFish','ROW') = 54478.93359 ;
evos('Capital','a_Svces','USA') = 3014013.75 ;
evos('Capital','a_Svces','EU_28') = 5734136 ;
evos('Capital','a_Svces','CHN') = 2285451 ;
evos('Capital','a_Svces','JPN') = 1629447.125 ;
evos('Capital','a_Svces','IND') = 519232.3125 ;
evos('Capital','a_Svces','SSA') = 306601.3438 ;
evos('Capital','a_Svces','ROW') = 6187865.5 ;
evos('NatRes','a_Energy','USA') = 87550.10938 ;
evos('NatRes','a_Energy','EU_28') = 22345.07422 ;
evos('NatRes','a_Energy','CHN') = 66583.63281 ;
evos('NatRes','a_Energy','JPN') = 111.4854736 ;
evos('NatRes','a_Energy','IND') = 14930.03223 ;
evos('NatRes','a_Energy','SSA') = 50030.66797 ;
evos('NatRes','a_Energy','ROW') = 554544 ;
evos('NatRes','a_Manuf','USA') = 3286.136475 ;
evos('NatRes','a_Manuf','EU_28') = 6476.10498 ;
evos('NatRes','a_Manuf','CHN') = 20084.33984 ;
evos('NatRes','a_Manuf','JPN') = 453.0782471 ;
evos('NatRes','a_Manuf','IND') = 732.6951904 ;
evos('NatRes','a_Manuf','SSA') = 3020.987061 ;
evos('NatRes','a_Manuf','ROW') = 31700.5293 ;
evos('NatRes','a_ForestFish','USA') = 3219.558105 ;
evos('NatRes','a_ForestFish','EU_28') = 7782.790527 ;
evos('NatRes','a_ForestFish','CHN') = 39561.36328 ;
evos('NatRes','a_ForestFish','JPN') = 2772.879883 ;
evos('NatRes','a_ForestFish','IND') = 7463.499023 ;
evos('NatRes','a_ForestFish','SSA') = 7789.640137 ;
evos('NatRes','a_ForestFish','ROW') = 35284.25391 ;

* vdpb data (70 cells)
vdpb('c_Rice','USA') = 1363.251465 ;
vdpb('c_Rice','EU_28') = 1098.227539 ;
vdpb('c_Rice','CHN') = 147811.1406 ;
vdpb('c_Rice','JPN') = 12046.94238 ;
vdpb('c_Rice','IND') = 45789.54297 ;
vdpb('c_Rice','SSA') = 29868.10352 ;
vdpb('c_Rice','ROW') = 121431.7344 ;
vdpb('c_Crops','USA') = 32962.29688 ;
vdpb('c_Crops','EU_28') = 36241.76172 ;
vdpb('c_Crops','CHN') = 59997.82031 ;
vdpb('c_Crops','JPN') = 7629.577637 ;
vdpb('c_Crops','IND') = 47455.16797 ;
vdpb('c_Crops','SSA') = 261278.0625 ;
vdpb('c_Crops','ROW') = 257613.2969 ;
vdpb('c_Livestock','USA') = 19479.08398 ;
vdpb('c_Livestock','EU_28') = 17703.56641 ;
vdpb('c_Livestock','CHN') = 119691.7266 ;
vdpb('c_Livestock','JPN') = 3182.780273 ;
vdpb('c_Livestock','IND') = 60020.62109 ;
vdpb('c_Livestock','SSA') = 21245.69141 ;
vdpb('c_Livestock','ROW') = 130007.3516 ;
vdpb('c_FoodProc','USA') = 545610.6875 ;
vdpb('c_FoodProc','EU_28') = 601827.1875 ;
vdpb('c_FoodProc','CHN') = 502751.4688 ;
vdpb('c_FoodProc','JPN') = 198891.0469 ;
vdpb('c_FoodProc','IND') = 133021 ;
vdpb('c_FoodProc','SSA') = 182730.0469 ;
vdpb('c_FoodProc','ROW') = 1315464.625 ;
vdpb('c_Energy','USA') = 344976.0312 ;
vdpb('c_Energy','EU_28') = 255656.3906 ;
vdpb('c_Energy','CHN') = 152238.5312 ;
vdpb('c_Energy','JPN') = 100151.0781 ;
vdpb('c_Energy','IND') = 93783.52344 ;
vdpb('c_Energy','SSA') = 20000.7793 ;
vdpb('c_Energy','ROW') = 533448.875 ;
vdpb('c_Textiles','USA') = 138210.75 ;
vdpb('c_Textiles','EU_28') = 80409.58594 ;
vdpb('c_Textiles','CHN') = 198441.9688 ;
vdpb('c_Textiles','JPN') = 15519.11523 ;
vdpb('c_Textiles','IND') = 70109.24219 ;
vdpb('c_Textiles','SSA') = 34195.11719 ;
vdpb('c_Textiles','ROW') = 296992.9688 ;
vdpb('c_Chem','USA') = 185331.125 ;
vdpb('c_Chem','EU_28') = 82022.10156 ;
vdpb('c_Chem','CHN') = 102309.125 ;
vdpb('c_Chem','JPN') = 26836.12109 ;
vdpb('c_Chem','IND') = 23296.02734 ;
vdpb('c_Chem','SSA') = 16879.29688 ;
vdpb('c_Chem','ROW') = 221211.7031 ;
vdpb('c_Manuf','USA') = 515647.0938 ;
vdpb('c_Manuf','EU_28') = 329645.4688 ;
vdpb('c_Manuf','CHN') = 325716.0938 ;
vdpb('c_Manuf','JPN') = 111240.7266 ;
vdpb('c_Manuf','IND') = 42722.90625 ;
vdpb('c_Manuf','SSA') = 38245.15625 ;
vdpb('c_Manuf','ROW') = 542275.6875 ;
vdpb('c_ForestFish','USA') = 6373.441406 ;
vdpb('c_ForestFish','EU_28') = 14498.85547 ;
vdpb('c_ForestFish','CHN') = 64731.90234 ;
vdpb('c_ForestFish','JPN') = 3760.696777 ;
vdpb('c_ForestFish','IND') = 32974.64844 ;
vdpb('c_ForestFish','SSA') = 31034.35352 ;
vdpb('c_ForestFish','ROW') = 75240.96094 ;
vdpb('c_Svces','USA') = 9169337 ;
vdpb('c_Svces','EU_28') = 6824322 ;
vdpb('c_Svces','CHN') = 1666014.125 ;
vdpb('c_Svces','JPN') = 2015613.25 ;
vdpb('c_Svces','IND') = 593901.1875 ;
vdpb('c_Svces','SSA') = 336891.5 ;
vdpb('c_Svces','ROW') = 7577991.5 ;

* vdpp data (70 cells)
vdpp('c_Rice','USA') = 1403.484863 ;
vdpp('c_Rice','EU_28') = 1216.383179 ;
vdpp('c_Rice','CHN') = 153886.2656 ;
vdpp('c_Rice','JPN') = 12046.94238 ;
vdpp('c_Rice','IND') = 38949.07422 ;
vdpp('c_Rice','SSA') = 29879.93945 ;
vdpp('c_Rice','ROW') = 125007.7344 ;
vdpp('c_Crops','USA') = 34536.16406 ;
vdpp('c_Crops','EU_28') = 38924.17188 ;
vdpp('c_Crops','CHN') = 59997.82031 ;
vdpp('c_Crops','JPN') = 7629.577637 ;
vdpp('c_Crops','IND') = 43613.26172 ;
vdpp('c_Crops','SSA') = 262050.8594 ;
vdpp('c_Crops','ROW') = 260453.4219 ;
vdpp('c_Livestock','USA') = 19905.13672 ;
vdpp('c_Livestock','EU_28') = 19100.23633 ;
vdpp('c_Livestock','CHN') = 120292.0234 ;
vdpp('c_Livestock','JPN') = 3182.780273 ;
vdpp('c_Livestock','IND') = 60354.26172 ;
vdpp('c_Livestock','SSA') = 21579.99805 ;
vdpp('c_Livestock','ROW') = 132526.7969 ;
vdpp('c_FoodProc','USA') = 599560.3125 ;
vdpp('c_FoodProc','EU_28') = 805473 ;
vdpp('c_FoodProc','CHN') = 574189.3125 ;
vdpp('c_FoodProc','JPN') = 198891.0469 ;
vdpp('c_FoodProc','IND') = 138778.8281 ;
vdpp('c_FoodProc','SSA') = 195515.0938 ;
vdpp('c_FoodProc','ROW') = 1497242.75 ;
vdpp('c_Energy','USA') = 386517.2188 ;
vdpp('c_Energy','EU_28') = 480323.6875 ;
vdpp('c_Energy','CHN') = 194549.0156 ;
vdpp('c_Energy','JPN') = 132612.1719 ;
vdpp('c_Energy','IND') = 121652.6172 ;
vdpp('c_Energy','SSA') = 23446.88477 ;
vdpp('c_Energy','ROW') = 665761.1875 ;
vdpp('c_Textiles','USA') = 151612.1875 ;
vdpp('c_Textiles','EU_28') = 107422.4531 ;
vdpp('c_Textiles','CHN') = 208734.5469 ;
vdpp('c_Textiles','JPN') = 15519.11523 ;
vdpp('c_Textiles','IND') = 70902.96875 ;
vdpp('c_Textiles','SSA') = 36256.58203 ;
vdpp('c_Textiles','ROW') = 318109.7812 ;
vdpp('c_Chem','USA') = 196687.5938 ;
vdpp('c_Chem','EU_28') = 104958.4766 ;
vdpp('c_Chem','CHN') = 112428.6562 ;
vdpp('c_Chem','JPN') = 26836.12109 ;
vdpp('c_Chem','IND') = 26620.7168 ;
vdpp('c_Chem','SSA') = 18200.86133 ;
vdpp('c_Chem','ROW') = 247760.0156 ;
vdpp('c_Manuf','USA') = 554608.25 ;
vdpp('c_Manuf','EU_28') = 406674.6875 ;
vdpp('c_Manuf','CHN') = 352681.1562 ;
vdpp('c_Manuf','JPN') = 111240.7266 ;
vdpp('c_Manuf','IND') = 46797.95312 ;
vdpp('c_Manuf','SSA') = 40569.01562 ;
vdpp('c_Manuf','ROW') = 611769.5 ;
vdpp('c_ForestFish','USA') = 6563.947754 ;
vdpp('c_ForestFish','EU_28') = 15971.39941 ;
vdpp('c_ForestFish','CHN') = 64731.90625 ;
vdpp('c_ForestFish','JPN') = 3760.696777 ;
vdpp('c_ForestFish','IND') = 32653.38672 ;
vdpp('c_ForestFish','SSA') = 32152.34375 ;
vdpp('c_ForestFish','ROW') = 76948.80469 ;
vdpp('c_Svces','USA') = 9227999 ;
vdpp('c_Svces','EU_28') = 7085418.5 ;
vdpp('c_Svces','CHN') = 1942950 ;
vdpp('c_Svces','JPN') = 2015613.25 ;
vdpp('c_Svces','IND') = 603744.1875 ;
vdpp('c_Svces','SSA') = 346793.4688 ;
vdpp('c_Svces','ROW') = 7826186 ;

* vmpb data (70 cells)
vmpb('c_Rice','USA') = 720.7247925 ;
vmpb('c_Rice','EU_28') = 1772.179688 ;
vmpb('c_Rice','CHN') = 27.95574379 ;
vmpb('c_Rice','JPN') = 573.0518188 ;
vmpb('c_Rice','IND') = 1.906418681 ;
vmpb('c_Rice','SSA') = 6694.526855 ;
vmpb('c_Rice','ROW') = 8651.223633 ;
vmpb('c_Crops','USA') = 14912.08691 ;
vmpb('c_Crops','EU_28') = 55127.01953 ;
vmpb('c_Crops','CHN') = 30605.83594 ;
vmpb('c_Crops','JPN') = 3787.556396 ;
vmpb('c_Crops','IND') = 4367.237305 ;
vmpb('c_Crops','SSA') = 5741.057617 ;
vmpb('c_Crops','ROW') = 60167.40625 ;
vmpb('c_Livestock','USA') = 1079.424561 ;
vmpb('c_Livestock','EU_28') = 2348.111572 ;
vmpb('c_Livestock','CHN') = 968.3429565 ;
vmpb('c_Livestock','JPN') = 138.3593597 ;
vmpb('c_Livestock','IND') = 297.2720032 ;
vmpb('c_Livestock','SSA') = 423.8509216 ;
vmpb('c_Livestock','ROW') = 6848.224609 ;
vmpb('c_FoodProc','USA') = 55295.83984 ;
vmpb('c_FoodProc','EU_28') = 218200.1719 ;
vmpb('c_FoodProc','CHN') = 15741 ;
vmpb('c_FoodProc','JPN') = 29722.79688 ;
vmpb('c_FoodProc','IND') = 12629.60156 ;
vmpb('c_FoodProc','SSA') = 32886.62109 ;
vmpb('c_FoodProc','ROW') = 245265.7344 ;
vmpb('c_Energy','USA') = 19580.83789 ;
vmpb('c_Energy','EU_28') = 60620.21094 ;
vmpb('c_Energy','CHN') = 3451.157471 ;
vmpb('c_Energy','JPN') = 8518.791992 ;
vmpb('c_Energy','IND') = 4629.25293 ;
vmpb('c_Energy','SSA') = 13960.89062 ;
vmpb('c_Energy','ROW') = 89164.76562 ;
vmpb('c_Textiles','USA') = 148479.7344 ;
vmpb('c_Textiles','EU_28') = 252137.0781 ;
vmpb('c_Textiles','CHN') = 7948.787598 ;
vmpb('c_Textiles','JPN') = 33180.03906 ;
vmpb('c_Textiles','IND') = 4990.99707 ;
vmpb('c_Textiles','SSA') = 24540.50195 ;
vmpb('c_Textiles','ROW') = 224206.5 ;
vmpb('c_Chem','USA') = 76205.24219 ;
vmpb('c_Chem','EU_28') = 126604.8281 ;
vmpb('c_Chem','CHN') = 3983.700684 ;
vmpb('c_Chem','JPN') = 6812.691406 ;
vmpb('c_Chem','IND') = 3283.630859 ;
vmpb('c_Chem','SSA') = 19553.37695 ;
vmpb('c_Chem','ROW') = 170826.3438 ;
vmpb('c_Manuf','USA') = 300993.1562 ;
vmpb('c_Manuf','EU_28') = 425121.1562 ;
vmpb('c_Manuf','CHN') = 18876.16602 ;
vmpb('c_Manuf','JPN') = 39118.36328 ;
vmpb('c_Manuf','IND') = 8500.626953 ;
vmpb('c_Manuf','SSA') = 35356.39844 ;
vmpb('c_Manuf','ROW') = 539643.3125 ;
vmpb('c_ForestFish','USA') = 419.1333923 ;
vmpb('c_ForestFish','EU_28') = 7108.709961 ;
vmpb('c_ForestFish','CHN') = 570.0467529 ;
vmpb('c_ForestFish','JPN') = 748.1923828 ;
vmpb('c_ForestFish','IND') = 1333.936401 ;
vmpb('c_ForestFish','SSA') = 163.4894867 ;
vmpb('c_ForestFish','ROW') = 4723.807129 ;
vmpb('c_Svces','USA') = 136569.8906 ;
vmpb('c_Svces','EU_28') = 199016.2969 ;
vmpb('c_Svces','CHN') = 31305.65625 ;
vmpb('c_Svces','JPN') = 39032.21094 ;
vmpb('c_Svces','IND') = 10814.66699 ;
vmpb('c_Svces','SSA') = 20989.6582 ;
vmpb('c_Svces','ROW') = 372069.125 ;

* vmpp data (70 cells)
vmpp('c_Rice','USA') = 742.7365112 ;
vmpp('c_Rice','EU_28') = 2107.468018 ;
vmpp('c_Rice','CHN') = 35.31202316 ;
vmpp('c_Rice','JPN') = 607.9789429 ;
vmpp('c_Rice','IND') = 1.906420469 ;
vmpp('c_Rice','SSA') = 7498.855957 ;
vmpp('c_Rice','ROW') = 7741.600098 ;
vmpp('c_Crops','USA') = 15908.71582 ;
vmpp('c_Crops','EU_28') = 60944.98438 ;
vmpp('c_Crops','CHN') = 44248.76172 ;
vmpp('c_Crops','JPN') = 4025.138184 ;
vmpp('c_Crops','IND') = 4367.243164 ;
vmpp('c_Crops','SSA') = 5977.842285 ;
vmpp('c_Crops','ROW') = 61589.78516 ;
vmpp('c_Livestock','USA') = 1121.833374 ;
vmpp('c_Livestock','EU_28') = 2787.278076 ;
vmpp('c_Livestock','CHN') = 1359.985107 ;
vmpp('c_Livestock','JPN') = 148.0948181 ;
vmpp('c_Livestock','IND') = 297.2718811 ;
vmpp('c_Livestock','SSA') = 459.0851135 ;
vmpp('c_Livestock','ROW') = 7055.575684 ;
vmpp('c_FoodProc','USA') = 58807.16406 ;
vmpp('c_FoodProc','EU_28') = 295192.4688 ;
vmpp('c_FoodProc','CHN') = 19955.77344 ;
vmpp('c_FoodProc','JPN') = 37347.82031 ;
vmpp('c_FoodProc','IND') = 12629.59961 ;
vmpp('c_FoodProc','SSA') = 36164.4375 ;
vmpp('c_FoodProc','ROW') = 278951 ;
vmpp('c_Energy','USA') = 23167.05273 ;
vmpp('c_Energy','EU_28') = 122555.7422 ;
vmpp('c_Energy','CHN') = 5257.80127 ;
vmpp('c_Energy','JPN') = 12832.2207 ;
vmpp('c_Energy','IND') = 4631.376465 ;
vmpp('c_Energy','SSA') = 14541.57129 ;
vmpp('c_Energy','ROW') = 116189.4062 ;
vmpp('c_Textiles','USA') = 163069.6406 ;
vmpp('c_Textiles','EU_28') = 348946.2812 ;
vmpp('c_Textiles','CHN') = 10185.61523 ;
vmpp('c_Textiles','JPN') = 35044.82031 ;
vmpp('c_Textiles','IND') = 4990.998047 ;
vmpp('c_Textiles','SSA') = 28099.82422 ;
vmpp('c_Textiles','ROW') = 249639.3281 ;
vmpp('c_Chem','USA') = 80951.1875 ;
vmpp('c_Chem','EU_28') = 162351.6875 ;
vmpp('c_Chem','CHN') = 5425.040527 ;
vmpp('c_Chem','JPN') = 7460.388672 ;
vmpp('c_Chem','IND') = 3283.086182 ;
vmpp('c_Chem','SSA') = 20888.44727 ;
vmpp('c_Chem','ROW') = 189248.7812 ;
vmpp('c_Manuf','USA') = 324410.2188 ;
vmpp('c_Manuf','EU_28') = 535062.8125 ;
vmpp('c_Manuf','CHN') = 27583.27148 ;
vmpp('c_Manuf','JPN') = 41718.71875 ;
vmpp('c_Manuf','IND') = 8511.964844 ;
vmpp('c_Manuf','SSA') = 38907.90234 ;
vmpp('c_Manuf','ROW') = 606667.4375 ;
vmpp('c_ForestFish','USA') = 433.62854 ;
vmpp('c_ForestFish','EU_28') = 8081.429688 ;
vmpp('c_ForestFish','CHN') = 786.6820068 ;
vmpp('c_ForestFish','JPN') = 823.3780518 ;
vmpp('c_ForestFish','IND') = 1333.936401 ;
vmpp('c_ForestFish','SSA') = 173.3760376 ;
vmpp('c_ForestFish','ROW') = 4862.35498 ;
vmpp('c_Svces','USA') = 136582.1719 ;
vmpp('c_Svces','EU_28') = 211741.2969 ;
vmpp('c_Svces','CHN') = 38285.64062 ;
vmpp('c_Svces','JPN') = 39042.03125 ;
vmpp('c_Svces','IND') = 10828.64258 ;
vmpp('c_Svces','SSA') = 21142.09766 ;
vmpp('c_Svces','ROW') = 382321.875 ;

* vdgb data (63 cells)
vdgb('c_Rice','USA') = 3.307765007 ;
vdgb('c_Rice','EU_28') = 6.972511292 ;
vdgb('c_Rice','CHN') = 1.800353289 ;
vdgb('c_Rice','JPN') = 1.157325983 ;
vdgb('c_Rice','IND') = 907.5318604 ;
vdgb('c_Rice','SSA') = 2.271253586 ;
vdgb('c_Rice','ROW') = 181.2632141 ;
vdgb('c_Crops','USA') = 14.84002495 ;
vdgb('c_Crops','EU_28') = 681.0892334 ;
vdgb('c_Crops','CHN') = 24.64343262 ;
vdgb('c_Crops','JPN') = 3.911386728 ;
vdgb('c_Crops','IND') = 2106.026855 ;
vdgb('c_Crops','SSA') = 3.552428007 ;
vdgb('c_Crops','ROW') = 2062.486084 ;
vdgb('c_Livestock','USA') = 270.7098389 ;
vdgb('c_Livestock','EU_28') = 532.8492432 ;
vdgb('c_Livestock','CHN') = 145.0398865 ;
vdgb('c_Livestock','JPN') = 69.14589691 ;
vdgb('c_Livestock','IND') = 731.5870361 ;
vdgb('c_Livestock','SSA') = 9.330182076 ;
vdgb('c_Livestock','ROW') = 1707.563965 ;
vdgb('c_FoodProc','USA') = 15.17793465 ;
vdgb('c_FoodProc','EU_28') = 894.2617798 ;
vdgb('c_FoodProc','CHN') = 8.222273827 ;
vdgb('c_FoodProc','JPN') = 1895.405029 ;
vdgb('c_FoodProc','IND') = 893.2889404 ;
vdgb('c_FoodProc','SSA') = 23.33489227 ;
vdgb('c_FoodProc','ROW') = 6502.049316 ;
vdgb('c_Textiles','USA') = 48.73181534 ;
vdgb('c_Textiles','EU_28') = 145.0869751 ;
vdgb('c_Textiles','CHN') = 26.3190918 ;
vdgb('c_Textiles','JPN') = 17.60095406 ;
vdgb('c_Textiles','IND') = 2486.712646 ;
vdgb('c_Textiles','SSA') = 9.888981819 ;
vdgb('c_Textiles','ROW') = 2647.310791 ;
vdgb('c_Chem','USA') = 148.2977905 ;
vdgb('c_Chem','EU_28') = 28106.97656 ;
vdgb('c_Chem','CHN') = 79.14729309 ;
vdgb('c_Chem','JPN') = 93.46317291 ;
vdgb('c_Chem','IND') = 2460.356934 ;
vdgb('c_Chem','SSA') = 39.83465958 ;
vdgb('c_Chem','ROW') = 11648.41602 ;
vdgb('c_Manuf','USA') = 116.8721695 ;
vdgb('c_Manuf','EU_28') = 11037.21387 ;
vdgb('c_Manuf','CHN') = 63.10344696 ;
vdgb('c_Manuf','JPN') = 60.71927643 ;
vdgb('c_Manuf','IND') = 5488.419922 ;
vdgb('c_Manuf','SSA') = 72.50301361 ;
vdgb('c_Manuf','ROW') = 47097.64062 ;
vdgb('c_ForestFish','USA') = 0.8277045488 ;
vdgb('c_ForestFish','EU_28') = 958.7319946 ;
vdgb('c_ForestFish','CHN') = 0.4488887191 ;
vdgb('c_ForestFish','JPN') = 0.2978470623 ;
vdgb('c_ForestFish','IND') = 0.2644135356 ;
vdgb('c_ForestFish','SSA') = 4.728067875 ;
vdgb('c_ForestFish','ROW') = 755.8321533 ;
vdgb('c_Svces','USA') = 2573501 ;
vdgb('c_Svces','EU_28') = 3830847 ;
vdgb('c_Svces','CHN') = 1371660.125 ;
vdgb('c_Svces','JPN') = 913742.3125 ;
vdgb('c_Svces','IND') = 206712.5156 ;
vdgb('c_Svces','SSA') = 222227.375 ;
vdgb('c_Svces','ROW') = 3704454 ;

* vdgp data (63 cells)
vdgp('c_Rice','USA') = 3.307765007 ;
vdgp('c_Rice','EU_28') = 7.00620842 ;
vdgp('c_Rice','CHN') = 1.800353289 ;
vdgp('c_Rice','JPN') = 1.157325983 ;
vdgp('c_Rice','IND') = 771.9584961 ;
vdgp('c_Rice','SSA') = 2.315876007 ;
vdgp('c_Rice','ROW') = 186.2164612 ;
vdgp('c_Crops','USA') = 14.84002495 ;
vdgp('c_Crops','EU_28') = 680.6585083 ;
vdgp('c_Crops','CHN') = 24.64343262 ;
vdgp('c_Crops','JPN') = 3.911386728 ;
vdgp('c_Crops','IND') = 1640.359131 ;
vdgp('c_Crops','SSA') = 3.72729516 ;
vdgp('c_Crops','ROW') = 2067.027344 ;
vdgp('c_Livestock','USA') = 270.7098389 ;
vdgp('c_Livestock','EU_28') = 532.4120483 ;
vdgp('c_Livestock','CHN') = 145.0398865 ;
vdgp('c_Livestock','JPN') = 69.14589691 ;
vdgp('c_Livestock','IND') = 735.0787964 ;
vdgp('c_Livestock','SSA') = 9.386124611 ;
vdgp('c_Livestock','ROW') = 1711.791016 ;
vdgp('c_FoodProc','USA') = 15.17793465 ;
vdgp('c_FoodProc','EU_28') = 988.5830688 ;
vdgp('c_FoodProc','CHN') = 8.222273827 ;
vdgp('c_FoodProc','JPN') = 1895.405029 ;
vdgp('c_FoodProc','IND') = 899.0158691 ;
vdgp('c_FoodProc','SSA') = 23.77358627 ;
vdgp('c_FoodProc','ROW') = 6601.085938 ;
vdgp('c_Textiles','USA') = 48.73181534 ;
vdgp('c_Textiles','EU_28') = 165.9406738 ;
vdgp('c_Textiles','CHN') = 26.3190918 ;
vdgp('c_Textiles','JPN') = 17.60095406 ;
vdgp('c_Textiles','IND') = 2564.050293 ;
vdgp('c_Textiles','SSA') = 10.22704601 ;
vdgp('c_Textiles','ROW') = 2724.647461 ;
vdgp('c_Chem','USA') = 148.2977905 ;
vdgp('c_Chem','EU_28') = 32895.17188 ;
vdgp('c_Chem','CHN') = 79.14729309 ;
vdgp('c_Chem','JPN') = 93.46317291 ;
vdgp('c_Chem','IND') = 2849.313477 ;
vdgp('c_Chem','SSA') = 40.49710846 ;
vdgp('c_Chem','ROW') = 11834.75781 ;
vdgp('c_Manuf','USA') = 116.8721695 ;
vdgp('c_Manuf','EU_28') = 11616.32617 ;
vdgp('c_Manuf','CHN') = 63.10344696 ;
vdgp('c_Manuf','JPN') = 60.71927643 ;
vdgp('c_Manuf','IND') = 6088.764648 ;
vdgp('c_Manuf','SSA') = 74.09968567 ;
vdgp('c_Manuf','ROW') = 47311.58203 ;
vdgp('c_ForestFish','USA') = 0.8277045488 ;
vdgp('c_ForestFish','EU_28') = 958.6697998 ;
vdgp('c_ForestFish','CHN') = 0.4488887191 ;
vdgp('c_ForestFish','JPN') = 0.2978470623 ;
vdgp('c_ForestFish','IND') = 0.264380306 ;
vdgp('c_ForestFish','SSA') = 4.742134571 ;
vdgp('c_ForestFish','ROW') = 755.5454102 ;
vdgp('c_Svces','USA') = 2573501 ;
vdgp('c_Svces','EU_28') = 3833597.5 ;
vdgp('c_Svces','CHN') = 1378454.625 ;
vdgp('c_Svces','JPN') = 913742.3125 ;
vdgp('c_Svces','IND') = 211161.5625 ;
vdgp('c_Svces','SSA') = 222977.7969 ;
vdgp('c_Svces','ROW') = 3713879.75 ;

* vmgb data (63 cells)
vmgb('c_Rice','USA') = 0.002190448344 ;
vmgb('c_Rice','EU_28') = 1.259385228 ;
vmgb('c_Rice','CHN') = 0.001693502418 ;
vmgb('c_Rice','JPN') = 0.000800363312 ;
vmgb('c_Rice','IND') = 0.07793396711 ;
vmgb('c_Rice','SSA') = 1.291643739 ;
vmgb('c_Rice','ROW') = 51.46409225 ;
vmgb('c_Crops','USA') = 0.2583367229 ;
vmgb('c_Crops','EU_28') = 1.43847096 ;
vmgb('c_Crops','CHN') = 0.1563119888 ;
vmgb('c_Crops','JPN') = 0.1006941721 ;
vmgb('c_Crops','IND') = 49.81613541 ;
vmgb('c_Crops','SSA') = 1.457384348 ;
vmgb('c_Crops','ROW') = 377.9498596 ;
vmgb('c_Livestock','USA') = 0.2213898003 ;
vmgb('c_Livestock','EU_28') = 0.1560681462 ;
vmgb('c_Livestock','CHN') = 0.1069247425 ;
vmgb('c_Livestock','JPN') = 0.01950567588 ;
vmgb('c_Livestock','IND') = 8.586920738 ;
vmgb('c_Livestock','SSA') = 1.459103107 ;
vmgb('c_Livestock','ROW') = 42.01911926 ;
vmgb('c_FoodProc','USA') = 2.212291479 ;
vmgb('c_FoodProc','EU_28') = 232.7426453 ;
vmgb('c_FoodProc','CHN') = 0.6334907413 ;
vmgb('c_FoodProc','JPN') = 292.7091675 ;
vmgb('c_FoodProc','IND') = 8.947854042 ;
vmgb('c_FoodProc','SSA') = 15.9367218 ;
vmgb('c_FoodProc','ROW') = 3222.10376 ;
vmgb('c_Textiles','USA') = 22.85559273 ;
vmgb('c_Textiles','EU_28') = 269.8713989 ;
vmgb('c_Textiles','CHN') = 12.7585535 ;
vmgb('c_Textiles','JPN') = 19.87089348 ;
vmgb('c_Textiles','IND') = 94.90001678 ;
vmgb('c_Textiles','SSA') = 2.518971205 ;
vmgb('c_Textiles','ROW') = 2315.412109 ;
vmgb('c_Chem','USA') = 182.1996002 ;
vmgb('c_Chem','EU_28') = 66297.85156 ;
vmgb('c_Chem','CHN') = 85.44657898 ;
vmgb('c_Chem','JPN') = 63.0410614 ;
vmgb('c_Chem','IND') = 378.7346191 ;
vmgb('c_Chem','SSA') = 171.2618866 ;
vmgb('c_Chem','ROW') = 8353.101562 ;
vmgb('c_Manuf','USA') = 19.26806068 ;
vmgb('c_Manuf','EU_28') = 4529.310547 ;
vmgb('c_Manuf','CHN') = 13.65958309 ;
vmgb('c_Manuf','JPN') = 14.49878883 ;
vmgb('c_Manuf','IND') = 2321.138428 ;
vmgb('c_Manuf','SSA') = 114.400322 ;
vmgb('c_Manuf','ROW') = 62307.73438 ;
vmgb('c_ForestFish','USA') = 0.0008633530233 ;
vmgb('c_ForestFish','EU_28') = 3.245312691 ;
vmgb('c_ForestFish','CHN') = 0.002923094202 ;
vmgb('c_ForestFish','JPN') = 0.004140117671 ;
vmgb('c_ForestFish','IND') = 0.01314942073 ;
vmgb('c_ForestFish','SSA') = 0.03567633778 ;
vmgb('c_ForestFish','ROW') = 25.73914528 ;
vmgb('c_Svces','USA') = 93.28643799 ;
vmgb('c_Svces','EU_28') = 16579.25977 ;
vmgb('c_Svces','CHN') = 21311.82031 ;
vmgb('c_Svces','JPN') = 4010.652588 ;
vmgb('c_Svces','IND') = 4878.145996 ;
vmgb('c_Svces','SSA') = 8633.383789 ;
vmgb('c_Svces','ROW') = 45127.60156 ;

* vmgp data (63 cells)
vmgp('c_Rice','USA') = 0.002190448344 ;
vmgp('c_Rice','EU_28') = 1.498409629 ;
vmgp('c_Rice','CHN') = 0.001693502418 ;
vmgp('c_Rice','JPN') = 0.000800363312 ;
vmgp('c_Rice','IND') = 0.07793396711 ;
vmgp('c_Rice','SSA') = 1.30642736 ;
vmgp('c_Rice','ROW') = 51.72600555 ;
vmgp('c_Crops','USA') = 0.2583367229 ;
vmgp('c_Crops','EU_28') = 1.479554415 ;
vmgp('c_Crops','CHN') = 0.1563119888 ;
vmgp('c_Crops','JPN') = 0.1006941721 ;
vmgp('c_Crops','IND') = 49.81613541 ;
vmgp('c_Crops','SSA') = 1.472560406 ;
vmgp('c_Crops','ROW') = 379.6216736 ;
vmgp('c_Livestock','USA') = 0.2213898003 ;
vmgp('c_Livestock','EU_28') = 0.1605257839 ;
vmgp('c_Livestock','CHN') = 0.1069247425 ;
vmgp('c_Livestock','JPN') = 0.01950567588 ;
vmgp('c_Livestock','IND') = 8.586920738 ;
vmgp('c_Livestock','SSA') = 1.674693108 ;
vmgp('c_Livestock','ROW') = 42.45126343 ;
vmgp('c_FoodProc','USA') = 2.212291479 ;
vmgp('c_FoodProc','EU_28') = 257.0278625 ;
vmgp('c_FoodProc','CHN') = 0.6334907413 ;
vmgp('c_FoodProc','JPN') = 310.2837524 ;
vmgp('c_FoodProc','IND') = 8.947854996 ;
vmgp('c_FoodProc','SSA') = 17.14617348 ;
vmgp('c_FoodProc','ROW') = 3223.764893 ;
vmgp('c_Textiles','USA') = 22.85559273 ;
vmgp('c_Textiles','EU_28') = 345.0891724 ;
vmgp('c_Textiles','CHN') = 12.7585535 ;
vmgp('c_Textiles','JPN') = 19.87089348 ;
vmgp('c_Textiles','IND') = 94.90002441 ;
vmgp('c_Textiles','SSA') = 2.633589983 ;
vmgp('c_Textiles','ROW') = 2322.030029 ;
vmgp('c_Chem','USA') = 182.1996002 ;
vmgp('c_Chem','EU_28') = 75306.99219 ;
vmgp('c_Chem','CHN') = 85.44657898 ;
vmgp('c_Chem','JPN') = 65.06439972 ;
vmgp('c_Chem','IND') = 375.4387207 ;
vmgp('c_Chem','SSA') = 176.3815918 ;
vmgp('c_Chem','ROW') = 8526.133789 ;
vmgp('c_Manuf','USA') = 19.26806068 ;
vmgp('c_Manuf','EU_28') = 5137.851562 ;
vmgp('c_Manuf','CHN') = 13.65958309 ;
vmgp('c_Manuf','JPN') = 15.19898701 ;
vmgp('c_Manuf','IND') = 2311.509521 ;
vmgp('c_Manuf','SSA') = 121.9519272 ;
vmgp('c_Manuf','ROW') = 62018.38672 ;
vmgp('c_ForestFish','USA') = 0.0008633530233 ;
vmgp('c_ForestFish','EU_28') = 3.248264074 ;
vmgp('c_ForestFish','CHN') = 0.002923094202 ;
vmgp('c_ForestFish','JPN') = 0.004140117671 ;
vmgp('c_ForestFish','IND') = 0.01314942073 ;
vmgp('c_ForestFish','SSA') = 0.03867618367 ;
vmgp('c_ForestFish','ROW') = 26.24872017 ;
vmgp('c_Svces','USA') = 93.28643799 ;
vmgp('c_Svces','EU_28') = 16658.74609 ;
vmgp('c_Svces','CHN') = 23520.27734 ;
vmgp('c_Svces','JPN') = 4011.128662 ;
vmgp('c_Svces','IND') = 4870.535156 ;
vmgp('c_Svces','SSA') = 9328.848633 ;
vmgp('c_Svces','ROW') = 45682.01172 ;

* vdib data (63 cells)
vdib('c_Rice','USA') = 0.08260007948 ;
vdib('c_Rice','EU_28') = 6.495727539 ;
vdib('c_Rice','CHN') = 0.113660261 ;
vdib('c_Rice','JPN') = 0.01753767207 ;
vdib('c_Rice','IND') = 0.0245412048 ;
vdib('c_Rice','SSA') = 0.8248870969 ;
vdib('c_Rice','ROW') = 588.4338989 ;
vdib('c_Crops','USA') = 155.4159698 ;
vdib('c_Crops','EU_28') = 1655.712036 ;
vdib('c_Crops','CHN') = 121.848526 ;
vdib('c_Crops','JPN') = 150.2245026 ;
vdib('c_Crops','IND') = 18.8740387 ;
vdib('c_Crops','SSA') = 165.1641693 ;
vdib('c_Crops','ROW') = 18100.46875 ;
vdib('c_Livestock','USA') = 312.7839966 ;
vdib('c_Livestock','EU_28') = 2017.644897 ;
vdib('c_Livestock','CHN') = 37836.69922 ;
vdib('c_Livestock','JPN') = 662.9221191 ;
vdib('c_Livestock','IND') = 420.6218262 ;
vdib('c_Livestock','SSA') = 2981.495361 ;
vdib('c_Livestock','ROW') = 26277.11719 ;
vdib('c_FoodProc','USA') = 25.85070229 ;
vdib('c_FoodProc','EU_28') = 72.85480499 ;
vdib('c_FoodProc','CHN') = 33.68321609 ;
vdib('c_FoodProc','JPN') = 7.132925987 ;
vdib('c_FoodProc','IND') = 5.063340187 ;
vdib('c_FoodProc','SSA') = 2119.417969 ;
vdib('c_FoodProc','ROW') = 8996.733398 ;
vdib('c_Textiles','USA') = 5141.21582 ;
vdib('c_Textiles','EU_28') = 1186.306274 ;
vdib('c_Textiles','CHN') = 34.6647644 ;
vdib('c_Textiles','JPN') = 1054.932251 ;
vdib('c_Textiles','IND') = 1293.124634 ;
vdib('c_Textiles','SSA') = 261.4195251 ;
vdib('c_Textiles','ROW') = 3610.537598 ;
vdib('c_Chem','USA') = 3221.429443 ;
vdib('c_Chem','EU_28') = 4920.342773 ;
vdib('c_Chem','CHN') = 142.0289307 ;
vdib('c_Chem','JPN') = 31.1771965 ;
vdib('c_Chem','IND') = 8867.848633 ;
vdib('c_Chem','SSA') = 817.4733887 ;
vdib('c_Chem','ROW') = 30649.32227 ;
vdib('c_Manuf','USA') = 964768.9375 ;
vdib('c_Manuf','EU_28') = 500596.1875 ;
vdib('c_Manuf','CHN') = 1200792.5 ;
vdib('c_Manuf','JPN') = 250146.25 ;
vdib('c_Manuf','IND') = 170477.8281 ;
vdib('c_Manuf','SSA') = 53220.03125 ;
vdib('c_Manuf','ROW') = 665739.125 ;
vdib('c_ForestFish','USA') = 2.435778856 ;
vdib('c_ForestFish','EU_28') = 849.4066772 ;
vdib('c_ForestFish','CHN') = 20.34604645 ;
vdib('c_ForestFish','JPN') = 0.6870310903 ;
vdib('c_ForestFish','IND') = 0.4976125956 ;
vdib('c_ForestFish','SSA') = 1607.837158 ;
vdib('c_ForestFish','ROW') = 3698.765381 ;
vdib('c_Svces','USA') = 2046067.375 ;
vdib('c_Svces','EU_28') = 2320778.25 ;
vdib('c_Svces','CHN') = 2807276.5 ;
vdib('c_Svces','JPN') = 622594.1875 ;
vdib('c_Svces','IND') = 390563.0312 ;
vdib('c_Svces','SSA') = 207192.125 ;
vdib('c_Svces','ROW') = 3723716.25 ;

* vdip data (63 cells)
vdip('c_Rice','USA') = 0.08260007948 ;
vdip('c_Rice','EU_28') = 6.437198162 ;
vdip('c_Rice','CHN') = 0.113660261 ;
vdip('c_Rice','JPN') = 0.01753767207 ;
vdip('c_Rice','IND') = 0.0245412048 ;
vdip('c_Rice','SSA') = 0.8248870969 ;
vdip('c_Rice','ROW') = 599.3397217 ;
vdip('c_Crops','USA') = 155.4159698 ;
vdip('c_Crops','EU_28') = 1591.17395 ;
vdip('c_Crops','CHN') = 121.848526 ;
vdip('c_Crops','JPN') = 150.2245026 ;
vdip('c_Crops','IND') = 18.8740387 ;
vdip('c_Crops','SSA') = 152.1552887 ;
vdip('c_Crops','ROW') = 18276.40039 ;
vdip('c_Livestock','USA') = 312.7839966 ;
vdip('c_Livestock','EU_28') = 1948.940918 ;
vdip('c_Livestock','CHN') = 37836.69922 ;
vdip('c_Livestock','JPN') = 662.9221191 ;
vdip('c_Livestock','IND') = 425.7920837 ;
vdip('c_Livestock','SSA') = 2982.887695 ;
vdip('c_Livestock','ROW') = 27263.18359 ;
vdip('c_FoodProc','USA') = 25.85070229 ;
vdip('c_FoodProc','EU_28') = 72.79546356 ;
vdip('c_FoodProc','CHN') = 33.68321609 ;
vdip('c_FoodProc','JPN') = 7.132925987 ;
vdip('c_FoodProc','IND') = 5.063340187 ;
vdip('c_FoodProc','SSA') = 2119.948486 ;
vdip('c_FoodProc','ROW') = 9076.71875 ;
vdip('c_Textiles','USA') = 5292.712402 ;
vdip('c_Textiles','EU_28') = 1244.227661 ;
vdip('c_Textiles','CHN') = 34.6647644 ;
vdip('c_Textiles','JPN') = 1054.932251 ;
vdip('c_Textiles','IND') = 1278.849731 ;
vdip('c_Textiles','SSA') = 281.0358887 ;
vdip('c_Textiles','ROW') = 3746.537598 ;
vdip('c_Chem','USA') = 3239.927002 ;
vdip('c_Chem','EU_28') = 5253.557617 ;
vdip('c_Chem','CHN') = 142.0289307 ;
vdip('c_Chem','JPN') = 31.1771965 ;
vdip('c_Chem','IND') = 9915.693359 ;
vdip('c_Chem','SSA') = 885.4836426 ;
vdip('c_Chem','ROW') = 30912.15234 ;
vdip('c_Manuf','USA') = 980186.5 ;
vdip('c_Manuf','EU_28') = 518398.0938 ;
vdip('c_Manuf','CHN') = 1239947.125 ;
vdip('c_Manuf','JPN') = 250146.25 ;
vdip('c_Manuf','IND') = 186729.3594 ;
vdip('c_Manuf','SSA') = 57459.69531 ;
vdip('c_Manuf','ROW') = 708710.5625 ;
vdip('c_ForestFish','USA') = 2.435778856 ;
vdip('c_ForestFish','EU_28') = 835.0336304 ;
vdip('c_ForestFish','CHN') = 20.34604645 ;
vdip('c_ForestFish','JPN') = 0.6870310903 ;
vdip('c_ForestFish','IND') = 0.4976125956 ;
vdip('c_ForestFish','SSA') = 1607.833374 ;
vdip('c_ForestFish','ROW') = 3771.779297 ;
vdip('c_Svces','USA') = 2047126.25 ;
vdip('c_Svces','EU_28') = 2500042.75 ;
vdip('c_Svces','CHN') = 2928893.5 ;
vdip('c_Svces','JPN') = 622594.1875 ;
vdip('c_Svces','IND') = 399509.7188 ;
vdip('c_Svces','SSA') = 209763.5312 ;
vdip('c_Svces','ROW') = 3845147.75 ;

* vmib data (63 cells)
vmib('c_Rice','USA') = 0.07702300698 ;
vmib('c_Rice','EU_28') = 3.015458345 ;
vmib('c_Rice','CHN') = 0.1495635211 ;
vmib('c_Rice','JPN') = 0.02230391651 ;
vmib('c_Rice','IND') = 0.007420760114 ;
vmib('c_Rice','SSA') = 75.46273041 ;
vmib('c_Rice','ROW') = 206.1547852 ;
vmib('c_Crops','USA') = 7.053996086 ;
vmib('c_Crops','EU_28') = 1769.465576 ;
vmib('c_Crops','CHN') = 40.82575989 ;
vmib('c_Crops','JPN') = 78.84785461 ;
vmib('c_Crops','IND') = 10.80294704 ;
vmib('c_Crops','SSA') = 22.95630264 ;
vmib('c_Crops','ROW') = 1971.053345 ;
vmib('c_Livestock','USA') = 28.22924232 ;
vmib('c_Livestock','EU_28') = 570.1166382 ;
vmib('c_Livestock','CHN') = 1802.192505 ;
vmib('c_Livestock','JPN') = 316.611969 ;
vmib('c_Livestock','IND') = 38.73077011 ;
vmib('c_Livestock','SSA') = 55.80190659 ;
vmib('c_Livestock','ROW') = 2605.108887 ;
vmib('c_FoodProc','USA') = 1.421936274 ;
vmib('c_FoodProc','EU_28') = 171.5865173 ;
vmib('c_FoodProc','CHN') = 0.9330275059 ;
vmib('c_FoodProc','JPN') = 0.2857747674 ;
vmib('c_FoodProc','IND') = 0.8480213881 ;
vmib('c_FoodProc','SSA') = 189.6034698 ;
vmib('c_FoodProc','ROW') = 5651.655273 ;
vmib('c_Textiles','USA') = 536.5349731 ;
vmib('c_Textiles','EU_28') = 1889.24231 ;
vmib('c_Textiles','CHN') = 9.828666687 ;
vmib('c_Textiles','JPN') = 1679.72937 ;
vmib('c_Textiles','IND') = 111.0286865 ;
vmib('c_Textiles','SSA') = 286.2762756 ;
vmib('c_Textiles','ROW') = 2336.085938 ;
vmib('c_Chem','USA') = 821.9729004 ;
vmib('c_Chem','EU_28') = 3374.996826 ;
vmib('c_Chem','CHN') = 33.27977753 ;
vmib('c_Chem','JPN') = 8.209449768 ;
vmib('c_Chem','IND') = 1325.065186 ;
vmib('c_Chem','SSA') = 834.8677368 ;
vmib('c_Chem','ROW') = 26277.26758 ;
vmib('c_Manuf','USA') = 348630.5 ;
vmib('c_Manuf','EU_28') = 535970.25 ;
vmib('c_Manuf','CHN') = 287430.2812 ;
vmib('c_Manuf','JPN') = 83576.14062 ;
vmib('c_Manuf','IND') = 57408.54297 ;
vmib('c_Manuf','SSA') = 71874.55469 ;
vmib('c_Manuf','ROW') = 965609.9375 ;
vmib('c_ForestFish','USA') = 0.0607082285 ;
vmib('c_ForestFish','EU_28') = 90.88082123 ;
vmib('c_ForestFish','CHN') = 1.433354974 ;
vmib('c_ForestFish','JPN') = 0.1063993722 ;
vmib('c_ForestFish','IND') = 0.05175889283 ;
vmib('c_ForestFish','SSA') = 1.995396852 ;
vmib('c_ForestFish','ROW') = 371.1773987 ;
vmib('c_Svces','USA') = 9748.887695 ;
vmib('c_Svces','EU_28') = 89180.82031 ;
vmib('c_Svces','CHN') = 28731.61914 ;
vmib('c_Svces','JPN') = 15670.75488 ;
vmib('c_Svces','IND') = 3198.55835 ;
vmib('c_Svces','SSA') = 9502.603516 ;
vmib('c_Svces','ROW') = 81712.28125 ;

* vmip data (63 cells)
vmip('c_Rice','USA') = 0.07702300698 ;
vmip('c_Rice','EU_28') = 3.015458345 ;
vmip('c_Rice','CHN') = 0.1495635211 ;
vmip('c_Rice','JPN') = 0.02230391651 ;
vmip('c_Rice','IND') = 0.007420760114 ;
vmip('c_Rice','SSA') = 87.58798218 ;
vmip('c_Rice','ROW') = 206.072113 ;
vmip('c_Crops','USA') = 7.053996086 ;
vmip('c_Crops','EU_28') = 1795.819214 ;
vmip('c_Crops','CHN') = 40.82575989 ;
vmip('c_Crops','JPN') = 84.01055908 ;
vmip('c_Crops','IND') = 10.80294704 ;
vmip('c_Crops','SSA') = 24.01680946 ;
vmip('c_Crops','ROW') = 1983.556519 ;
vmip('c_Livestock','USA') = 28.22924232 ;
vmip('c_Livestock','EU_28') = 575.9436646 ;
vmip('c_Livestock','CHN') = 1994.634277 ;
vmip('c_Livestock','JPN') = 333.6209717 ;
vmip('c_Livestock','IND') = 38.730793 ;
vmip('c_Livestock','SSA') = 56.51708984 ;
vmip('c_Livestock','ROW') = 2634.173096 ;
vmip('c_FoodProc','USA') = 1.421936274 ;
vmip('c_FoodProc','EU_28') = 171.6831512 ;
vmip('c_FoodProc','CHN') = 0.9330275059 ;
vmip('c_FoodProc','JPN') = 0.2857747674 ;
vmip('c_FoodProc','IND') = 0.8480213881 ;
vmip('c_FoodProc','SSA') = 210.6266022 ;
vmip('c_FoodProc','ROW') = 5652.309082 ;
vmip('c_Textiles','USA') = 551.8623657 ;
vmip('c_Textiles','EU_28') = 1965.846069 ;
vmip('c_Textiles','CHN') = 9.828666687 ;
vmip('c_Textiles','JPN') = 1787.286865 ;
vmip('c_Textiles','IND') = 111.0287476 ;
vmip('c_Textiles','SSA') = 354.6448364 ;
vmip('c_Textiles','ROW') = 2387.795898 ;
vmip('c_Chem','USA') = 822.4300537 ;
vmip('c_Chem','EU_28') = 3422.695557 ;
vmip('c_Chem','CHN') = 33.27977753 ;
vmip('c_Chem','JPN') = 8.209449768 ;
vmip('c_Chem','IND') = 1325.064819 ;
vmip('c_Chem','SSA') = 974.8317871 ;
vmip('c_Chem','ROW') = 26399.68555 ;
vmip('c_Manuf','USA') = 355227.8438 ;
vmip('c_Manuf','EU_28') = 564963.625 ;
vmip('c_Manuf','CHN') = 324007.9688 ;
vmip('c_Manuf','JPN') = 88976.85938 ;
vmip('c_Manuf','IND') = 57451.33594 ;
vmip('c_Manuf','SSA') = 76674.84375 ;
vmip('c_Manuf','ROW') = 1006791.75 ;
vmip('c_ForestFish','USA') = 0.0607082285 ;
vmip('c_ForestFish','EU_28') = 91.96587372 ;
vmip('c_ForestFish','CHN') = 1.433354974 ;
vmip('c_ForestFish','JPN') = 0.1063993722 ;
vmip('c_ForestFish','IND') = 0.05175889283 ;
vmip('c_ForestFish','SSA') = 1.998833895 ;
vmip('c_ForestFish','ROW') = 371.4441833 ;
vmip('c_Svces','USA') = 9750.023438 ;
vmip('c_Svces','EU_28') = 96032.99219 ;
vmip('c_Svces','CHN') = 31899.20312 ;
vmip('c_Svces','JPN') = 15670.75781 ;
vmip('c_Svces','IND') = 3199.155762 ;
vmip('c_Svces','SSA') = 9590.87207 ;
vmip('c_Svces','ROW') = 83283.72656 ;

* vst data (7 cells)
vst('c_Svces','USA') = 33505.67188 ;
vst('c_Svces','EU_28') = 243248.9688 ;
vst('c_Svces','CHN') = 50928.82422 ;
vst('c_Svces','JPN') = 53451.81641 ;
vst('c_Svces','IND') = 14384.63965 ;
vst('c_Svces','SSA') = 3965.50293 ;
vst('c_Svces','ROW') = 220773.8438 ;

* vxsb data (490 cells)
vxsb('c_Rice','USA','USA') = 1.999999995e-06 ;
vxsb('c_Rice','USA','EU_28') = 35.40325165 ;
vxsb('c_Rice','USA','CHN') = 0.5599901676 ;
vxsb('c_Rice','USA','JPN') = 235.8238373 ;
vxsb('c_Rice','USA','IND') = 0.2661694884 ;
vxsb('c_Rice','USA','SSA') = 47.7688942 ;
vxsb('c_Rice','USA','ROW') = 1607.858276 ;
vxsb('c_Rice','EU_28','USA') = 20.38262177 ;
vxsb('c_Rice','EU_28','EU_28') = 1398.19458 ;
vxsb('c_Rice','EU_28','CHN') = 0.6655734181 ;
vxsb('c_Rice','EU_28','JPN') = 0.4904376864 ;
vxsb('c_Rice','EU_28','IND') = 1.108408451 ;
vxsb('c_Rice','EU_28','SSA') = 7.087303162 ;
vxsb('c_Rice','EU_28','ROW') = 231.8018188 ;
vxsb('c_Rice','CHN','USA') = 67.75722504 ;
vxsb('c_Rice','CHN','EU_28') = 158.6025238 ;
vxsb('c_Rice','CHN','CHN') = 1.999999995e-06 ;
vxsb('c_Rice','CHN','JPN') = 26.49833679 ;
vxsb('c_Rice','CHN','IND') = 3.059469223 ;
vxsb('c_Rice','CHN','SSA') = 48.06888199 ;
vxsb('c_Rice','CHN','ROW') = 548.5056763 ;
vxsb('c_Rice','JPN','USA') = 1.557568908 ;
vxsb('c_Rice','JPN','EU_28') = 3.649165869 ;
vxsb('c_Rice','JPN','CHN') = 2.102082968 ;
vxsb('c_Rice','JPN','JPN') = 1.999999995e-06 ;
vxsb('c_Rice','JPN','IND') = 0.06394832581 ;
vxsb('c_Rice','JPN','SSA') = 10.65408421 ;
vxsb('c_Rice','JPN','ROW') = 15.49659729 ;
vxsb('c_Rice','IND','USA') = 180.5554962 ;
vxsb('c_Rice','IND','EU_28') = 425.9981384 ;
vxsb('c_Rice','IND','CHN') = 13.88132191 ;
vxsb('c_Rice','IND','JPN') = 1.7571491 ;
vxsb('c_Rice','IND','IND') = 1.999999995e-06 ;
vxsb('c_Rice','IND','SSA') = 1919.671143 ;
vxsb('c_Rice','IND','ROW') = 5541.489746 ;
vxsb('c_Rice','SSA','USA') = 9.746853828 ;
vxsb('c_Rice','SSA','EU_28') = 28.99952507 ;
vxsb('c_Rice','SSA','CHN') = 6.792367935 ;
vxsb('c_Rice','SSA','JPN') = 2.132922173 ;
vxsb('c_Rice','SSA','IND') = 0.650577724 ;
vxsb('c_Rice','SSA','SSA') = 167.249588 ;
vxsb('c_Rice','SSA','ROW') = 30.94429398 ;
vxsb('c_Rice','ROW','USA') = 631.6672363 ;
vxsb('c_Rice','ROW','EU_28') = 1119.984863 ;
vxsb('c_Rice','ROW','CHN') = 1243.073608 ;
vxsb('c_Rice','ROW','JPN') = 185.723526 ;
vxsb('c_Rice','ROW','IND') = 6.918654919 ;
vxsb('c_Rice','ROW','SSA') = 4306.092773 ;
vxsb('c_Rice','ROW','ROW') = 6000.344238 ;
vxsb('c_Crops','USA','USA') = 7.000000096e-06 ;
vxsb('c_Crops','USA','EU_28') = 6131.256836 ;
vxsb('c_Crops','USA','CHN') = 18936.75195 ;
vxsb('c_Crops','USA','JPN') = 6215.5625 ;
vxsb('c_Crops','USA','IND') = 907.0805054 ;
vxsb('c_Crops','USA','SSA') = 1183.789307 ;
vxsb('c_Crops','USA','ROW') = 35441.15234 ;
vxsb('c_Crops','EU_28','USA') = 1008.967224 ;
vxsb('c_Crops','EU_28','EU_28') = 73195.17188 ;
vxsb('c_Crops','EU_28','CHN') = 993.1174927 ;
vxsb('c_Crops','EU_28','JPN') = 283.1621094 ;
vxsb('c_Crops','EU_28','IND') = 100.0897827 ;
vxsb('c_Crops','EU_28','SSA') = 1717.909546 ;
vxsb('c_Crops','EU_28','ROW') = 20840.40039 ;
vxsb('c_Crops','CHN','USA') = 799.185791 ;
vxsb('c_Crops','CHN','EU_28') = 1501.42334 ;
vxsb('c_Crops','CHN','CHN') = 7.000000096e-06 ;
vxsb('c_Crops','CHN','JPN') = 1374.21228 ;
vxsb('c_Crops','CHN','IND') = 301.4488525 ;
vxsb('c_Crops','CHN','SSA') = 113.1029739 ;
vxsb('c_Crops','CHN','ROW') = 8351.339844 ;
vxsb('c_Crops','JPN','USA') = 23.85700417 ;
vxsb('c_Crops','JPN','EU_28') = 33.10557556 ;
vxsb('c_Crops','JPN','CHN') = 102.4516449 ;
vxsb('c_Crops','JPN','JPN') = 7.000000096e-06 ;
vxsb('c_Crops','JPN','IND') = 0.8883985281 ;
vxsb('c_Crops','JPN','SSA') = 3.836615324 ;
vxsb('c_Crops','JPN','ROW') = 250.0172577 ;
vxsb('c_Crops','IND','USA') = 776.7615967 ;
vxsb('c_Crops','IND','EU_28') = 1405.241821 ;
vxsb('c_Crops','IND','CHN') = 1603.779053 ;
vxsb('c_Crops','IND','JPN') = 145.5289459 ;
vxsb('c_Crops','IND','IND') = 7.000000096e-06 ;
vxsb('c_Crops','IND','SSA') = 196.1657562 ;
vxsb('c_Crops','IND','ROW') = 7879.106934 ;
vxsb('c_Crops','SSA','USA') = 1537.661255 ;
vxsb('c_Crops','SSA','EU_28') = 8751.731445 ;
vxsb('c_Crops','SSA','CHN') = 1870.964111 ;
vxsb('c_Crops','SSA','JPN') = 609.81604 ;
vxsb('c_Crops','SSA','IND') = 1834.391113 ;
vxsb('c_Crops','SSA','SSA') = 2878.342529 ;
vxsb('c_Crops','SSA','ROW') = 8522.174805 ;
vxsb('c_Crops','ROW','USA') = 28941.94336 ;
vxsb('c_Crops','ROW','EU_28') = 35290.86328 ;
vxsb('c_Crops','ROW','CHN') = 36837.03906 ;
vxsb('c_Crops','ROW','JPN') = 7578.243164 ;
vxsb('c_Crops','ROW','IND') = 3818.940186 ;
vxsb('c_Crops','ROW','SSA') = 3375.18335 ;
vxsb('c_Crops','ROW','ROW') = 77298.72656 ;
vxsb('c_Livestock','USA','USA') = 3.99999999e-06 ;
vxsb('c_Livestock','USA','EU_28') = 567.8250122 ;
vxsb('c_Livestock','USA','CHN') = 1697.654785 ;
vxsb('c_Livestock','USA','JPN') = 117.2225876 ;
vxsb('c_Livestock','USA','IND') = 15.52981567 ;
vxsb('c_Livestock','USA','SSA') = 19.42219543 ;
vxsb('c_Livestock','USA','ROW') = 2568.135498 ;
vxsb('c_Livestock','EU_28','USA') = 582.3060303 ;
vxsb('c_Livestock','EU_28','EU_28') = 17671.45312 ;
vxsb('c_Livestock','EU_28','CHN') = 2451.810547 ;
vxsb('c_Livestock','EU_28','JPN') = 149.3270264 ;
vxsb('c_Livestock','EU_28','IND') = 41.38145828 ;
vxsb('c_Livestock','EU_28','SSA') = 156.0567627 ;
vxsb('c_Livestock','EU_28','ROW') = 3902.611572 ;
vxsb('c_Livestock','CHN','USA') = 501.3845215 ;
vxsb('c_Livestock','CHN','EU_28') = 1578.564209 ;
vxsb('c_Livestock','CHN','CHN') = 3.99999999e-06 ;
vxsb('c_Livestock','CHN','JPN') = 533.8598633 ;
vxsb('c_Livestock','CHN','IND') = 309.9015198 ;
vxsb('c_Livestock','CHN','SSA') = 131.4337158 ;
vxsb('c_Livestock','CHN','ROW') = 2715.813232 ;
vxsb('c_Livestock','JPN','USA') = 4.869247913 ;
vxsb('c_Livestock','JPN','EU_28') = 20.2068119 ;
vxsb('c_Livestock','JPN','CHN') = 33.52257919 ;
vxsb('c_Livestock','JPN','JPN') = 3.99999999e-06 ;
vxsb('c_Livestock','JPN','IND') = 0.0256169904 ;
vxsb('c_Livestock','JPN','SSA') = 0.2837760746 ;
vxsb('c_Livestock','JPN','ROW') = 228.274353 ;
vxsb('c_Livestock','IND','USA') = 127.8450851 ;
vxsb('c_Livestock','IND','EU_28') = 177.8270264 ;
vxsb('c_Livestock','IND','CHN') = 36.30900955 ;
vxsb('c_Livestock','IND','JPN') = 28.52257347 ;
vxsb('c_Livestock','IND','IND') = 3.99999999e-06 ;
vxsb('c_Livestock','IND','SSA') = 11.74021149 ;
vxsb('c_Livestock','IND','ROW') = 259.2874756 ;
vxsb('c_Livestock','SSA','USA') = 43.61062622 ;
vxsb('c_Livestock','SSA','EU_28') = 292.4317932 ;
vxsb('c_Livestock','SSA','CHN') = 367.1825562 ;
vxsb('c_Livestock','SSA','JPN') = 17.04174995 ;
vxsb('c_Livestock','SSA','IND') = 30.26421738 ;
vxsb('c_Livestock','SSA','SSA') = 384.3985901 ;
vxsb('c_Livestock','SSA','ROW') = 1203.675171 ;
vxsb('c_Livestock','ROW','USA') = 4598.654297 ;
vxsb('c_Livestock','ROW','EU_28') = 2945.826416 ;
vxsb('c_Livestock','ROW','CHN') = 4697.938477 ;
vxsb('c_Livestock','ROW','JPN') = 510.5841675 ;
vxsb('c_Livestock','ROW','IND') = 354.375824 ;
vxsb('c_Livestock','ROW','SSA') = 137.1555481 ;
vxsb('c_Livestock','ROW','ROW') = 7121.269043 ;
vxsb('c_FoodProc','USA','USA') = 7.000000096e-06 ;
vxsb('c_FoodProc','USA','EU_28') = 7365.707031 ;
vxsb('c_FoodProc','USA','CHN') = 5688.506836 ;
vxsb('c_FoodProc','USA','JPN') = 7444.253906 ;
vxsb('c_FoodProc','USA','IND') = 143.2253265 ;
vxsb('c_FoodProc','USA','SSA') = 1184.803955 ;
vxsb('c_FoodProc','USA','ROW') = 56681.09766 ;
vxsb('c_FoodProc','EU_28','USA') = 20273.11719 ;
vxsb('c_FoodProc','EU_28','EU_28') = 295516.4688 ;
vxsb('c_FoodProc','EU_28','CHN') = 8301.03418 ;
vxsb('c_FoodProc','EU_28','JPN') = 6569.937988 ;
vxsb('c_FoodProc','EU_28','IND') = 529.427124 ;
vxsb('c_FoodProc','EU_28','SSA') = 10166.41699 ;
vxsb('c_FoodProc','EU_28','ROW') = 77763.39062 ;
vxsb('c_FoodProc','CHN','USA') = 5752.937988 ;
vxsb('c_FoodProc','CHN','EU_28') = 5917.239746 ;
vxsb('c_FoodProc','CHN','CHN') = 7.000000096e-06 ;
vxsb('c_FoodProc','CHN','JPN') = 7402.190918 ;
vxsb('c_FoodProc','CHN','IND') = 148.1416016 ;
vxsb('c_FoodProc','CHN','SSA') = 1754.823486 ;
vxsb('c_FoodProc','CHN','ROW') = 21296.06641 ;
vxsb('c_FoodProc','JPN','USA') = 715.2682495 ;
vxsb('c_FoodProc','JPN','EU_28') = 277.4243164 ;
vxsb('c_FoodProc','JPN','CHN') = 433.9458923 ;
vxsb('c_FoodProc','JPN','JPN') = 7.000000096e-06 ;
vxsb('c_FoodProc','JPN','IND') = 6.063058853 ;
vxsb('c_FoodProc','JPN','SSA') = 28.71226692 ;
vxsb('c_FoodProc','JPN','ROW') = 2745.098877 ;
vxsb('c_FoodProc','IND','USA') = 3378.871338 ;
vxsb('c_FoodProc','IND','EU_28') = 2562.976807 ;
vxsb('c_FoodProc','IND','CHN') = 559.3868408 ;
vxsb('c_FoodProc','IND','JPN') = 689.6194458 ;
vxsb('c_FoodProc','IND','IND') = 7.000000096e-06 ;
vxsb('c_FoodProc','IND','SSA') = 1422.439331 ;
vxsb('c_FoodProc','IND','ROW') = 12428.6377 ;
vxsb('c_FoodProc','SSA','USA') = 849.2457275 ;
vxsb('c_FoodProc','SSA','EU_28') = 7619.982422 ;
vxsb('c_FoodProc','SSA','CHN') = 976.7511597 ;
vxsb('c_FoodProc','SSA','JPN') = 346.1749878 ;
vxsb('c_FoodProc','SSA','IND') = 56.70198441 ;
vxsb('c_FoodProc','SSA','SSA') = 7909.909668 ;
vxsb('c_FoodProc','SSA','ROW') = 2998.256104 ;
vxsb('c_FoodProc','ROW','USA') = 60241.66016 ;
vxsb('c_FoodProc','ROW','EU_28') = 64294.21484 ;
vxsb('c_FoodProc','ROW','CHN') = 29554.71289 ;
vxsb('c_FoodProc','ROW','JPN') = 22645.0625 ;
vxsb('c_FoodProc','ROW','IND') = 11505.30469 ;
vxsb('c_FoodProc','ROW','SSA') = 14118.19141 ;
vxsb('c_FoodProc','ROW','ROW') = 186881.5781 ;
vxsb('c_Energy','USA','USA') = 6.000000212e-06 ;
vxsb('c_Energy','USA','EU_28') = 33117.82422 ;
vxsb('c_Energy','USA','CHN') = 2875.660889 ;
vxsb('c_Energy','USA','JPN') = 4505.792969 ;
vxsb('c_Energy','USA','IND') = 1342.355835 ;
vxsb('c_Energy','USA','SSA') = 4968.790039 ;
vxsb('c_Energy','USA','ROW') = 122996.5 ;
vxsb('c_Energy','EU_28','USA') = 11430.3584 ;
vxsb('c_Energy','EU_28','EU_28') = 153798.8281 ;
vxsb('c_Energy','EU_28','CHN') = 1222.892334 ;
vxsb('c_Energy','EU_28','JPN') = 253.1917572 ;
vxsb('c_Energy','EU_28','IND') = 401.4705811 ;
vxsb('c_Energy','EU_28','SSA') = 8409.677734 ;
vxsb('c_Energy','EU_28','ROW') = 52759.92969 ;
vxsb('c_Energy','CHN','USA') = 713.2891846 ;
vxsb('c_Energy','CHN','EU_28') = 2409.939941 ;
vxsb('c_Energy','CHN','CHN') = 6.000000212e-06 ;
vxsb('c_Energy','CHN','JPN') = 1634.552612 ;
vxsb('c_Energy','CHN','IND') = 1134.96875 ;
vxsb('c_Energy','CHN','SSA') = 1362.634277 ;
vxsb('c_Energy','CHN','ROW') = 29417.54492 ;
vxsb('c_Energy','JPN','USA') = 484.361145 ;
vxsb('c_Energy','JPN','EU_28') = 166.4027405 ;
vxsb('c_Energy','JPN','CHN') = 1649.584595 ;
vxsb('c_Energy','JPN','JPN') = 6.000000212e-06 ;
vxsb('c_Energy','JPN','IND') = 188.1715088 ;
vxsb('c_Energy','JPN','SSA') = 52.62166214 ;
vxsb('c_Energy','JPN','ROW') = 11182.20605 ;
vxsb('c_Energy','IND','USA') = 3760.652588 ;
vxsb('c_Energy','IND','EU_28') = 3464.485107 ;
vxsb('c_Energy','IND','CHN') = 426.7173767 ;
vxsb('c_Energy','IND','JPN') = 2506.572021 ;
vxsb('c_Energy','IND','IND') = 6.000000212e-06 ;
vxsb('c_Energy','IND','SSA') = 6473.996582 ;
vxsb('c_Energy','IND','ROW') = 20740.16992 ;
vxsb('c_Energy','SSA','USA') = 14750.04199 ;
vxsb('c_Energy','SSA','EU_28') = 58357.87891 ;
vxsb('c_Energy','SSA','CHN') = 41665.89453 ;
vxsb('c_Energy','SSA','JPN') = 5635.219238 ;
vxsb('c_Energy','SSA','IND') = 27790.69336 ;
vxsb('c_Energy','SSA','SSA') = 17912.77148 ;
vxsb('c_Energy','SSA','ROW') = 39403.79688 ;
vxsb('c_Energy','ROW','USA') = 298620.0625 ;
vxsb('c_Energy','ROW','EU_28') = 437786.3125 ;
vxsb('c_Energy','ROW','CHN') = 222130.8438 ;
vxsb('c_Energy','ROW','JPN') = 202040.0469 ;
vxsb('c_Energy','ROW','IND') = 137853.8906 ;
vxsb('c_Energy','ROW','SSA') = 21346.73242 ;
vxsb('c_Energy','ROW','ROW') = 599801.875 ;
vxsb('c_Textiles','USA','USA') = 3.000000106e-06 ;
vxsb('c_Textiles','USA','EU_28') = 3331.254883 ;
vxsb('c_Textiles','USA','CHN') = 2026.542969 ;
vxsb('c_Textiles','USA','JPN') = 717.2838135 ;
vxsb('c_Textiles','USA','IND') = 212.6285858 ;
vxsb('c_Textiles','USA','SSA') = 361.2489319 ;
vxsb('c_Textiles','USA','ROW') = 17571.06641 ;
vxsb('c_Textiles','EU_28','USA') = 10031.7793 ;
vxsb('c_Textiles','EU_28','EU_28') = 176191.5938 ;
vxsb('c_Textiles','EU_28','CHN') = 6656.992188 ;
vxsb('c_Textiles','EU_28','JPN') = 4261.149902 ;
vxsb('c_Textiles','EU_28','IND') = 631.5546265 ;
vxsb('c_Textiles','EU_28','SSA') = 2618.072754 ;
vxsb('c_Textiles','EU_28','ROW') = 56084.82031 ;
vxsb('c_Textiles','CHN','USA') = 71663.96094 ;
vxsb('c_Textiles','CHN','EU_28') = 79235.89844 ;
vxsb('c_Textiles','CHN','CHN') = 3.000000106e-06 ;
vxsb('c_Textiles','CHN','JPN') = 32857.10156 ;
vxsb('c_Textiles','CHN','IND') = 4475.54834 ;
vxsb('c_Textiles','CHN','SSA') = 16911.08594 ;
vxsb('c_Textiles','CHN','ROW') = 167000.4062 ;
vxsb('c_Textiles','JPN','USA') = 706.2042847 ;
vxsb('c_Textiles','JPN','EU_28') = 900.8135376 ;
vxsb('c_Textiles','JPN','CHN') = 4220.847656 ;
vxsb('c_Textiles','JPN','JPN') = 3.000000106e-06 ;
vxsb('c_Textiles','JPN','IND') = 139.1459808 ;
vxsb('c_Textiles','JPN','SSA') = 241.8391266 ;
vxsb('c_Textiles','JPN','ROW') = 3669.036865 ;
vxsb('c_Textiles','IND','USA') = 7962.671875 ;
vxsb('c_Textiles','IND','EU_28') = 14154.81934 ;
vxsb('c_Textiles','IND','CHN') = 2621.847168 ;
vxsb('c_Textiles','IND','JPN') = 537.2599487 ;
vxsb('c_Textiles','IND','IND') = 3.000000106e-06 ;
vxsb('c_Textiles','IND','SSA') = 2358.802734 ;
vxsb('c_Textiles','IND','ROW') = 13590.12891 ;
vxsb('c_Textiles','SSA','USA') = 1173.190674 ;
vxsb('c_Textiles','SSA','EU_28') = 1873.107178 ;
vxsb('c_Textiles','SSA','CHN') = 322.5984497 ;
vxsb('c_Textiles','SSA','JPN') = 44.1374855 ;
vxsb('c_Textiles','SSA','IND') = 60.95532227 ;
vxsb('c_Textiles','SSA','SSA') = 2315.022949 ;
vxsb('c_Textiles','SSA','ROW') = 805.2226562 ;
vxsb('c_Textiles','ROW','USA') = 65885.55469 ;
vxsb('c_Textiles','ROW','EU_28') = 92818.82812 ;
vxsb('c_Textiles','ROW','CHN') = 22222.40234 ;
vxsb('c_Textiles','ROW','JPN') = 11670.14941 ;
vxsb('c_Textiles','ROW','IND') = 2114.784424 ;
vxsb('c_Textiles','ROW','SSA') = 3002.464355 ;
vxsb('c_Textiles','ROW','ROW') = 84505.21875 ;
vxsb('c_Chem','USA','USA') = 3.000000106e-06 ;
vxsb('c_Chem','USA','EU_28') = 68939.94531 ;
vxsb('c_Chem','USA','CHN') = 19056.32617 ;
vxsb('c_Chem','USA','JPN') = 11966.74121 ;
vxsb('c_Chem','USA','IND') = 3802.889404 ;
vxsb('c_Chem','USA','SSA') = 2539.378662 ;
vxsb('c_Chem','USA','ROW') = 149838.6719 ;
vxsb('c_Chem','EU_28','USA') = 94182.50781 ;
vxsb('c_Chem','EU_28','EU_28') = 618528.6875 ;
vxsb('c_Chem','EU_28','CHN') = 31234.81445 ;
vxsb('c_Chem','EU_28','JPN') = 18757.64258 ;
vxsb('c_Chem','EU_28','IND') = 7508.234375 ;
vxsb('c_Chem','EU_28','SSA') = 14434.63867 ;
vxsb('c_Chem','EU_28','ROW') = 236547.0781 ;
vxsb('c_Chem','CHN','USA') = 30612.21094 ;
vxsb('c_Chem','CHN','EU_28') = 28407.89258 ;
vxsb('c_Chem','CHN','CHN') = 3.000000106e-06 ;
vxsb('c_Chem','CHN','JPN') = 13047.74219 ;
vxsb('c_Chem','CHN','IND') = 13067.56836 ;
vxsb('c_Chem','CHN','SSA') = 8656.532227 ;
vxsb('c_Chem','CHN','ROW') = 96800.3125 ;
vxsb('c_Chem','JPN','USA') = 12443.6748 ;
vxsb('c_Chem','JPN','EU_28') = 11612.9668 ;
vxsb('c_Chem','JPN','CHN') = 30413.85352 ;
vxsb('c_Chem','JPN','JPN') = 3.000000106e-06 ;
vxsb('c_Chem','JPN','IND') = 1572.801636 ;
vxsb('c_Chem','JPN','SSA') = 544.616272 ;
vxsb('c_Chem','JPN','ROW') = 50697.36328 ;
vxsb('c_Chem','IND','USA') = 8334.513672 ;
vxsb('c_Chem','IND','EU_28') = 7887.134277 ;
vxsb('c_Chem','IND','CHN') = 1952.028076 ;
vxsb('c_Chem','IND','JPN') = 957.2953491 ;
vxsb('c_Chem','IND','IND') = 3.000000106e-06 ;
vxsb('c_Chem','IND','SSA') = 4754.022949 ;
vxsb('c_Chem','IND','ROW') = 18641.33398 ;
vxsb('c_Chem','SSA','USA') = 1183.401978 ;
vxsb('c_Chem','SSA','EU_28') = 2912.950928 ;
vxsb('c_Chem','SSA','CHN') = 540.7943726 ;
vxsb('c_Chem','SSA','JPN') = 219.2646637 ;
vxsb('c_Chem','SSA','IND') = 411.7966003 ;
vxsb('c_Chem','SSA','SSA') = 7434.321777 ;
vxsb('c_Chem','SSA','ROW') = 2267.020264 ;
vxsb('c_Chem','ROW','USA') = 100202.8359 ;
vxsb('c_Chem','ROW','EU_28') = 127274.3125 ;
vxsb('c_Chem','ROW','CHN') = 126144.4219 ;
vxsb('c_Chem','ROW','JPN') = 25626.00391 ;
vxsb('c_Chem','ROW','IND') = 24167.08594 ;
vxsb('c_Chem','ROW','SSA') = 11858.16309 ;
vxsb('c_Chem','ROW','ROW') = 259944.5938 ;
vxsb('c_Manuf','USA','USA') = 1.299999985e-05 ;
vxsb('c_Manuf','USA','EU_28') = 137896.8125 ;
vxsb('c_Manuf','USA','CHN') = 92600.98438 ;
vxsb('c_Manuf','USA','JPN') = 28092.26172 ;
vxsb('c_Manuf','USA','IND') = 11598.98633 ;
vxsb('c_Manuf','USA','SSA') = 11066.41016 ;
vxsb('c_Manuf','USA','ROW') = 556282.6875 ;
vxsb('c_Manuf','EU_28','USA') = 220210.0469 ;
vxsb('c_Manuf','EU_28','EU_28') = 1837136.875 ;
vxsb('c_Manuf','EU_28','CHN') = 189036.7969 ;
vxsb('c_Manuf','EU_28','JPN') = 38630.05078 ;
vxsb('c_Manuf','EU_28','IND') = 41781.94922 ;
vxsb('c_Manuf','EU_28','SSA') = 52898.06641 ;
vxsb('c_Manuf','EU_28','ROW') = 802255.0625 ;
vxsb('c_Manuf','CHN','USA') = 320760.6562 ;
vxsb('c_Manuf','CHN','EU_28') = 292617.9688 ;
vxsb('c_Manuf','CHN','CHN') = 1.299999985e-05 ;
vxsb('c_Manuf','CHN','JPN') = 126610.5469 ;
vxsb('c_Manuf','CHN','IND') = 46862.21094 ;
vxsb('c_Manuf','CHN','SSA') = 51441.19922 ;
vxsb('c_Manuf','CHN','ROW') = 768818.25 ;
vxsb('c_Manuf','JPN','USA') = 109092.3594 ;
vxsb('c_Manuf','JPN','EU_28') = 66619.97656 ;
vxsb('c_Manuf','JPN','CHN') = 175118.5 ;
vxsb('c_Manuf','JPN','JPN') = 1.299999985e-05 ;
vxsb('c_Manuf','JPN','IND') = 7366.369629 ;
vxsb('c_Manuf','JPN','SSA') = 7721.579102 ;
vxsb('c_Manuf','JPN','ROW') = 273286.875 ;
vxsb('c_Manuf','IND','USA') = 13202.49414 ;
vxsb('c_Manuf','IND','EU_28') = 20631.24219 ;
vxsb('c_Manuf','IND','CHN') = 6945.32666 ;
vxsb('c_Manuf','IND','JPN') = 1585.932495 ;
vxsb('c_Manuf','IND','IND') = 1.299999985e-05 ;
vxsb('c_Manuf','IND','SSA') = 8990.458984 ;
vxsb('c_Manuf','IND','ROW') = 61987.19141 ;
vxsb('c_Manuf','SSA','USA') = 6863.590332 ;
vxsb('c_Manuf','SSA','EU_28') = 27102.74805 ;
vxsb('c_Manuf','SSA','CHN') = 23047.63477 ;
vxsb('c_Manuf','SSA','JPN') = 5534.937988 ;
vxsb('c_Manuf','SSA','IND') = 7681.354492 ;
vxsb('c_Manuf','SSA','SSA') = 24510.52148 ;
vxsb('c_Manuf','SSA','ROW') = 40457.72656 ;
vxsb('c_Manuf','ROW','USA') = 581713.6875 ;
vxsb('c_Manuf','ROW','EU_28') = 411814.9375 ;
vxsb('c_Manuf','ROW','CHN') = 559546.4375 ;
vxsb('c_Manuf','ROW','JPN') = 129080.4531 ;
vxsb('c_Manuf','ROW','IND') = 83896.08594 ;
vxsb('c_Manuf','ROW','SSA') = 33268.33594 ;
vxsb('c_Manuf','ROW','ROW') = 987731.125 ;
vxsb('c_ForestFish','USA','USA') = 1.999999995e-06 ;
vxsb('c_ForestFish','USA','EU_28') = 342.9403687 ;
vxsb('c_ForestFish','USA','CHN') = 1532.78833 ;
vxsb('c_ForestFish','USA','JPN') = 510.4325867 ;
vxsb('c_ForestFish','USA','IND') = 47.89976501 ;
vxsb('c_ForestFish','USA','SSA') = 14.44486427 ;
vxsb('c_ForestFish','USA','ROW') = 1582.527466 ;
vxsb('c_ForestFish','EU_28','USA') = 242.4104156 ;
vxsb('c_ForestFish','EU_28','EU_28') = 10824.97852 ;
vxsb('c_ForestFish','EU_28','CHN') = 565.0258789 ;
vxsb('c_ForestFish','EU_28','JPN') = 87.67227173 ;
vxsb('c_ForestFish','EU_28','IND') = 46.51647568 ;
vxsb('c_ForestFish','EU_28','SSA') = 28.90522194 ;
vxsb('c_ForestFish','EU_28','ROW') = 1033.741455 ;
vxsb('c_ForestFish','CHN','USA') = 97.84283447 ;
vxsb('c_ForestFish','CHN','EU_28') = 222.6600189 ;
vxsb('c_ForestFish','CHN','CHN') = 1.999999995e-06 ;
vxsb('c_ForestFish','CHN','JPN') = 447.4709473 ;
vxsb('c_ForestFish','CHN','IND') = 29.01968193 ;
vxsb('c_ForestFish','CHN','SSA') = 10.45179462 ;
vxsb('c_ForestFish','CHN','ROW') = 1154.231445 ;
vxsb('c_ForestFish','JPN','USA') = 126.5475159 ;
vxsb('c_ForestFish','JPN','EU_28') = 45.54825592 ;
vxsb('c_ForestFish','JPN','CHN') = 168.4814606 ;
vxsb('c_ForestFish','JPN','JPN') = 1.999999995e-06 ;
vxsb('c_ForestFish','JPN','IND') = 4.975094795 ;
vxsb('c_ForestFish','JPN','SSA') = 0.3427891731 ;
vxsb('c_ForestFish','JPN','ROW') = 515.3862305 ;
vxsb('c_ForestFish','IND','USA') = 66.93480682 ;
vxsb('c_ForestFish','IND','EU_28') = 282.1612549 ;
vxsb('c_ForestFish','IND','CHN') = 59.01197815 ;
vxsb('c_ForestFish','IND','JPN') = 10.32252502 ;
vxsb('c_ForestFish','IND','IND') = 1.999999995e-06 ;
vxsb('c_ForestFish','IND','SSA') = 7.487471104 ;
vxsb('c_ForestFish','IND','ROW') = 357.403595 ;
vxsb('c_ForestFish','SSA','USA') = 85.68289185 ;
vxsb('c_ForestFish','SSA','EU_28') = 497.7145691 ;
vxsb('c_ForestFish','SSA','CHN') = 1626.598267 ;
vxsb('c_ForestFish','SSA','JPN') = 30.03242874 ;
vxsb('c_ForestFish','SSA','IND') = 147.948349 ;
vxsb('c_ForestFish','SSA','SSA') = 101.7154846 ;
vxsb('c_ForestFish','SSA','ROW') = 464.6978455 ;
vxsb('c_ForestFish','ROW','USA') = 2292.647949 ;
vxsb('c_ForestFish','ROW','EU_28') = 6082.260254 ;
vxsb('c_ForestFish','ROW','CHN') = 8238.632812 ;
vxsb('c_ForestFish','ROW','JPN') = 1929.888672 ;
vxsb('c_ForestFish','ROW','IND') = 1991.206787 ;
vxsb('c_ForestFish','ROW','SSA') = 102.8674316 ;
vxsb('c_ForestFish','ROW','ROW') = 6109.224121 ;
vxsb('c_Svces','USA','USA') = 1.800000064e-05 ;
vxsb('c_Svces','USA','EU_28') = 220246.625 ;
vxsb('c_Svces','USA','CHN') = 37329.23828 ;
vxsb('c_Svces','USA','JPN') = 28677.22656 ;
vxsb('c_Svces','USA','IND') = 8458.71582 ;
vxsb('c_Svces','USA','SSA') = 14790.28125 ;
vxsb('c_Svces','USA','ROW') = 201464.1094 ;
vxsb('c_Svces','EU_28','USA') = 177800.3281 ;
vxsb('c_Svces','EU_28','EU_28') = 725869.1875 ;
vxsb('c_Svces','EU_28','CHN') = 109730.6484 ;
vxsb('c_Svces','EU_28','JPN') = 50012.36328 ;
vxsb('c_Svces','EU_28','IND') = 21207.52734 ;
vxsb('c_Svces','EU_28','SSA') = 37762.45312 ;
vxsb('c_Svces','EU_28','ROW') = 485420.25 ;
vxsb('c_Svces','CHN','USA') = 18553.93945 ;
vxsb('c_Svces','CHN','EU_28') = 56274.5625 ;
vxsb('c_Svces','CHN','CHN') = 1.800000064e-05 ;
vxsb('c_Svces','CHN','JPN') = 8624.165039 ;
vxsb('c_Svces','CHN','IND') = 1598.656372 ;
vxsb('c_Svces','CHN','SSA') = 3953.735596 ;
vxsb('c_Svces','CHN','ROW') = 57943.45703 ;
vxsb('c_Svces','JPN','USA') = 11268.49902 ;
vxsb('c_Svces','JPN','EU_28') = 29512.21094 ;
vxsb('c_Svces','JPN','CHN') = 13282.00684 ;
vxsb('c_Svces','JPN','JPN') = 1.800000064e-05 ;
vxsb('c_Svces','JPN','IND') = 851.380127 ;
vxsb('c_Svces','JPN','SSA') = 2480.175537 ;
vxsb('c_Svces','JPN','ROW') = 32489.72461 ;
vxsb('c_Svces','IND','USA') = 17842.03125 ;
vxsb('c_Svces','IND','EU_28') = 51619.51172 ;
vxsb('c_Svces','IND','CHN') = 10841.42871 ;
vxsb('c_Svces','IND','JPN') = 3488.10791 ;
vxsb('c_Svces','IND','IND') = 1.800000064e-05 ;
vxsb('c_Svces','IND','SSA') = 3180.220459 ;
vxsb('c_Svces','IND','ROW') = 40507.91797 ;
vxsb('c_Svces','SSA','USA') = 6320.007812 ;
vxsb('c_Svces','SSA','EU_28') = 14414.25684 ;
vxsb('c_Svces','SSA','CHN') = 4071.119873 ;
vxsb('c_Svces','SSA','JPN') = 1341.14209 ;
vxsb('c_Svces','SSA','IND') = 447.0814819 ;
vxsb('c_Svces','SSA','SSA') = 857.2566528 ;
vxsb('c_Svces','SSA','ROW') = 14414.87695 ;
vxsb('c_Svces','ROW','USA') = 171300.1719 ;
vxsb('c_Svces','ROW','EU_28') = 431258.3438 ;
vxsb('c_Svces','ROW','CHN') = 125248.3828 ;
vxsb('c_Svces','ROW','JPN') = 49314.35938 ;
vxsb('c_Svces','ROW','IND') = 16684.86719 ;
vxsb('c_Svces','ROW','SSA') = 26161.7168 ;
vxsb('c_Svces','ROW','ROW') = 369804.9688 ;

* vfob data (490 cells)
vfob('c_Rice','USA','USA') = 1.999999995e-06 ;
vfob('c_Rice','USA','EU_28') = 35.40325165 ;
vfob('c_Rice','USA','CHN') = 0.5599901676 ;
vfob('c_Rice','USA','JPN') = 235.8238373 ;
vfob('c_Rice','USA','IND') = 0.2661694884 ;
vfob('c_Rice','USA','SSA') = 47.7688942 ;
vfob('c_Rice','USA','ROW') = 1607.858276 ;
vfob('c_Rice','EU_28','USA') = 20.38262177 ;
vfob('c_Rice','EU_28','EU_28') = 1398.19458 ;
vfob('c_Rice','EU_28','CHN') = 0.6655734181 ;
vfob('c_Rice','EU_28','JPN') = 0.4904376864 ;
vfob('c_Rice','EU_28','IND') = 1.108408451 ;
vfob('c_Rice','EU_28','SSA') = 7.087303162 ;
vfob('c_Rice','EU_28','ROW') = 231.8018188 ;
vfob('c_Rice','CHN','USA') = 67.75722504 ;
vfob('c_Rice','CHN','EU_28') = 158.6025238 ;
vfob('c_Rice','CHN','CHN') = 1.999999995e-06 ;
vfob('c_Rice','CHN','JPN') = 26.49833679 ;
vfob('c_Rice','CHN','IND') = 3.059469223 ;
vfob('c_Rice','CHN','SSA') = 48.06888199 ;
vfob('c_Rice','CHN','ROW') = 548.5056763 ;
vfob('c_Rice','JPN','USA') = 1.557568908 ;
vfob('c_Rice','JPN','EU_28') = 3.649165869 ;
vfob('c_Rice','JPN','CHN') = 2.102082968 ;
vfob('c_Rice','JPN','JPN') = 1.999999995e-06 ;
vfob('c_Rice','JPN','IND') = 0.06394832581 ;
vfob('c_Rice','JPN','SSA') = 10.65408421 ;
vfob('c_Rice','JPN','ROW') = 15.49659729 ;
vfob('c_Rice','IND','USA') = 180.5554962 ;
vfob('c_Rice','IND','EU_28') = 425.9981384 ;
vfob('c_Rice','IND','CHN') = 13.88132191 ;
vfob('c_Rice','IND','JPN') = 1.7571491 ;
vfob('c_Rice','IND','IND') = 1.999999995e-06 ;
vfob('c_Rice','IND','SSA') = 1919.671143 ;
vfob('c_Rice','IND','ROW') = 5541.489746 ;
vfob('c_Rice','SSA','USA') = 9.746853828 ;
vfob('c_Rice','SSA','EU_28') = 28.99952507 ;
vfob('c_Rice','SSA','CHN') = 6.792367935 ;
vfob('c_Rice','SSA','JPN') = 2.132922173 ;
vfob('c_Rice','SSA','IND') = 0.650577724 ;
vfob('c_Rice','SSA','SSA') = 167.249588 ;
vfob('c_Rice','SSA','ROW') = 30.94429398 ;
vfob('c_Rice','ROW','USA') = 631.6672363 ;
vfob('c_Rice','ROW','EU_28') = 1119.984863 ;
vfob('c_Rice','ROW','CHN') = 1243.073608 ;
vfob('c_Rice','ROW','JPN') = 185.723526 ;
vfob('c_Rice','ROW','IND') = 6.918654919 ;
vfob('c_Rice','ROW','SSA') = 4306.092773 ;
vfob('c_Rice','ROW','ROW') = 6000.344238 ;
vfob('c_Crops','USA','USA') = 7.000000096e-06 ;
vfob('c_Crops','USA','EU_28') = 6134.427734 ;
vfob('c_Crops','USA','CHN') = 18959.06055 ;
vfob('c_Crops','USA','JPN') = 6217.070801 ;
vfob('c_Crops','USA','IND') = 907.0813599 ;
vfob('c_Crops','USA','SSA') = 1183.796997 ;
vfob('c_Crops','USA','ROW') = 35451.6875 ;
vfob('c_Crops','EU_28','USA') = 1008.915344 ;
vfob('c_Crops','EU_28','EU_28') = 73195.17188 ;
vfob('c_Crops','EU_28','CHN') = 993.0932007 ;
vfob('c_Crops','EU_28','JPN') = 283.2183533 ;
vfob('c_Crops','EU_28','IND') = 100.0921478 ;
vfob('c_Crops','EU_28','SSA') = 1717.905396 ;
vfob('c_Crops','EU_28','ROW') = 20841.25977 ;
vfob('c_Crops','CHN','USA') = 799.185791 ;
vfob('c_Crops','CHN','EU_28') = 1501.42334 ;
vfob('c_Crops','CHN','CHN') = 7.000000096e-06 ;
vfob('c_Crops','CHN','JPN') = 1374.21228 ;
vfob('c_Crops','CHN','IND') = 301.4488525 ;
vfob('c_Crops','CHN','SSA') = 113.1029739 ;
vfob('c_Crops','CHN','ROW') = 8351.339844 ;
vfob('c_Crops','JPN','USA') = 23.85700417 ;
vfob('c_Crops','JPN','EU_28') = 33.10557556 ;
vfob('c_Crops','JPN','CHN') = 102.4516449 ;
vfob('c_Crops','JPN','JPN') = 7.000000096e-06 ;
vfob('c_Crops','JPN','IND') = 0.8883985281 ;
vfob('c_Crops','JPN','SSA') = 3.836615324 ;
vfob('c_Crops','JPN','ROW') = 250.0172577 ;
vfob('c_Crops','IND','USA') = 777.1773682 ;
vfob('c_Crops','IND','EU_28') = 1405.726562 ;
vfob('c_Crops','IND','CHN') = 1603.911499 ;
vfob('c_Crops','IND','JPN') = 145.5316315 ;
vfob('c_Crops','IND','IND') = 7.000000096e-06 ;
vfob('c_Crops','IND','SSA') = 196.1800995 ;
vfob('c_Crops','IND','ROW') = 7881.490723 ;
vfob('c_Crops','SSA','USA') = 1537.953247 ;
vfob('c_Crops','SSA','EU_28') = 8753.033203 ;
vfob('c_Crops','SSA','CHN') = 1872.102783 ;
vfob('c_Crops','SSA','JPN') = 610.1235352 ;
vfob('c_Crops','SSA','IND') = 1834.460938 ;
vfob('c_Crops','SSA','SSA') = 2878.809814 ;
vfob('c_Crops','SSA','ROW') = 8523.500977 ;
vfob('c_Crops','ROW','USA') = 29084.0957 ;
vfob('c_Crops','ROW','EU_28') = 35439.04297 ;
vfob('c_Crops','ROW','CHN') = 37703.01953 ;
vfob('c_Crops','ROW','JPN') = 7767.825684 ;
vfob('c_Crops','ROW','IND') = 3819.95459 ;
vfob('c_Crops','ROW','SSA') = 3376.842529 ;
vfob('c_Crops','ROW','ROW') = 77584.85156 ;
vfob('c_Livestock','USA','USA') = 3.99999999e-06 ;
vfob('c_Livestock','USA','EU_28') = 567.8272705 ;
vfob('c_Livestock','USA','CHN') = 1697.656372 ;
vfob('c_Livestock','USA','JPN') = 117.2227936 ;
vfob('c_Livestock','USA','IND') = 15.5316782 ;
vfob('c_Livestock','USA','SSA') = 19.42290115 ;
vfob('c_Livestock','USA','ROW') = 2568.142334 ;
vfob('c_Livestock','EU_28','USA') = 581.7143555 ;
vfob('c_Livestock','EU_28','EU_28') = 17671.45312 ;
vfob('c_Livestock','EU_28','CHN') = 2449.903564 ;
vfob('c_Livestock','EU_28','JPN') = 149.1817322 ;
vfob('c_Livestock','EU_28','IND') = 41.42440414 ;
vfob('c_Livestock','EU_28','SSA') = 155.8878632 ;
vfob('c_Livestock','EU_28','ROW') = 3901.548584 ;
vfob('c_Livestock','CHN','USA') = 501.4694824 ;
vfob('c_Livestock','CHN','EU_28') = 1578.775391 ;
vfob('c_Livestock','CHN','CHN') = 3.99999999e-06 ;
vfob('c_Livestock','CHN','JPN') = 533.8944092 ;
vfob('c_Livestock','CHN','IND') = 309.9056091 ;
vfob('c_Livestock','CHN','SSA') = 131.4486847 ;
vfob('c_Livestock','CHN','ROW') = 2716.114258 ;
vfob('c_Livestock','JPN','USA') = 4.869247913 ;
vfob('c_Livestock','JPN','EU_28') = 20.2068119 ;
vfob('c_Livestock','JPN','CHN') = 33.52257919 ;
vfob('c_Livestock','JPN','JPN') = 3.99999999e-06 ;
vfob('c_Livestock','JPN','IND') = 0.0256169904 ;
vfob('c_Livestock','JPN','SSA') = 0.2837760746 ;
vfob('c_Livestock','JPN','ROW') = 228.274353 ;
vfob('c_Livestock','IND','USA') = 128.1062317 ;
vfob('c_Livestock','IND','EU_28') = 178.5864105 ;
vfob('c_Livestock','IND','CHN') = 36.43890381 ;
vfob('c_Livestock','IND','JPN') = 28.57193375 ;
vfob('c_Livestock','IND','IND') = 3.99999999e-06 ;
vfob('c_Livestock','IND','SSA') = 11.75920582 ;
vfob('c_Livestock','IND','ROW') = 259.8492432 ;
vfob('c_Livestock','SSA','USA') = 43.74367905 ;
vfob('c_Livestock','SSA','EU_28') = 295.4871216 ;
vfob('c_Livestock','SSA','CHN') = 372.8987732 ;
vfob('c_Livestock','SSA','JPN') = 17.15989876 ;
vfob('c_Livestock','SSA','IND') = 30.67211533 ;
vfob('c_Livestock','SSA','SSA') = 384.4761963 ;
vfob('c_Livestock','SSA','ROW') = 1204.161865 ;
vfob('c_Livestock','ROW','USA') = 4599.99707 ;
vfob('c_Livestock','ROW','EU_28') = 2957.4375 ;
vfob('c_Livestock','ROW','CHN') = 4705.6875 ;
vfob('c_Livestock','ROW','JPN') = 511.2355652 ;
vfob('c_Livestock','ROW','IND') = 355.884613 ;
vfob('c_Livestock','ROW','SSA') = 137.2994843 ;
vfob('c_Livestock','ROW','ROW') = 7127.436523 ;
vfob('c_FoodProc','USA','USA') = 7.000000096e-06 ;
vfob('c_FoodProc','USA','EU_28') = 7365.707031 ;
vfob('c_FoodProc','USA','CHN') = 5688.506836 ;
vfob('c_FoodProc','USA','JPN') = 7444.253906 ;
vfob('c_FoodProc','USA','IND') = 143.2253265 ;
vfob('c_FoodProc','USA','SSA') = 1184.803955 ;
vfob('c_FoodProc','USA','ROW') = 56681.09766 ;
vfob('c_FoodProc','EU_28','USA') = 20273.11719 ;
vfob('c_FoodProc','EU_28','EU_28') = 295516.4688 ;
vfob('c_FoodProc','EU_28','CHN') = 8301.03418 ;
vfob('c_FoodProc','EU_28','JPN') = 6569.937988 ;
vfob('c_FoodProc','EU_28','IND') = 529.427124 ;
vfob('c_FoodProc','EU_28','SSA') = 10166.41699 ;
vfob('c_FoodProc','EU_28','ROW') = 77763.39062 ;
vfob('c_FoodProc','CHN','USA') = 5752.937988 ;
vfob('c_FoodProc','CHN','EU_28') = 5917.239746 ;
vfob('c_FoodProc','CHN','CHN') = 7.000000096e-06 ;
vfob('c_FoodProc','CHN','JPN') = 7402.190918 ;
vfob('c_FoodProc','CHN','IND') = 148.1416016 ;
vfob('c_FoodProc','CHN','SSA') = 1754.823486 ;
vfob('c_FoodProc','CHN','ROW') = 21296.06641 ;
vfob('c_FoodProc','JPN','USA') = 715.2682495 ;
vfob('c_FoodProc','JPN','EU_28') = 277.4243164 ;
vfob('c_FoodProc','JPN','CHN') = 433.9458923 ;
vfob('c_FoodProc','JPN','JPN') = 7.000000096e-06 ;
vfob('c_FoodProc','JPN','IND') = 6.063058853 ;
vfob('c_FoodProc','JPN','SSA') = 28.71226692 ;
vfob('c_FoodProc','JPN','ROW') = 2745.098877 ;
vfob('c_FoodProc','IND','USA') = 3375.366211 ;
vfob('c_FoodProc','IND','EU_28') = 2543.992676 ;
vfob('c_FoodProc','IND','CHN') = 558.0361328 ;
vfob('c_FoodProc','IND','JPN') = 689.5352783 ;
vfob('c_FoodProc','IND','IND') = 7.000000096e-06 ;
vfob('c_FoodProc','IND','SSA') = 1287.766479 ;
vfob('c_FoodProc','IND','ROW') = 12260.28418 ;
vfob('c_FoodProc','SSA','USA') = 849.2457275 ;
vfob('c_FoodProc','SSA','EU_28') = 7619.982422 ;
vfob('c_FoodProc','SSA','CHN') = 976.7511597 ;
vfob('c_FoodProc','SSA','JPN') = 346.1749878 ;
vfob('c_FoodProc','SSA','IND') = 56.70198441 ;
vfob('c_FoodProc','SSA','SSA') = 7909.909668 ;
vfob('c_FoodProc','SSA','ROW') = 2998.256104 ;
vfob('c_FoodProc','ROW','USA') = 60199.13281 ;
vfob('c_FoodProc','ROW','EU_28') = 64230.41016 ;
vfob('c_FoodProc','ROW','CHN') = 29549.90039 ;
vfob('c_FoodProc','ROW','JPN') = 22642.23242 ;
vfob('c_FoodProc','ROW','IND') = 11504.93457 ;
vfob('c_FoodProc','ROW','SSA') = 14115.28027 ;
vfob('c_FoodProc','ROW','ROW') = 186811.875 ;
vfob('c_Energy','USA','USA') = 6.000000212e-06 ;
vfob('c_Energy','USA','EU_28') = 33251.67578 ;
vfob('c_Energy','USA','CHN') = 2889.934814 ;
vfob('c_Energy','USA','JPN') = 4524.564941 ;
vfob('c_Energy','USA','IND') = 1347.418579 ;
vfob('c_Energy','USA','SSA') = 4996.215332 ;
vfob('c_Energy','USA','ROW') = 123345.6016 ;
vfob('c_Energy','EU_28','USA') = 12452.31543 ;
vfob('c_Energy','EU_28','EU_28') = 153798.8281 ;
vfob('c_Energy','EU_28','CHN') = 1274.584229 ;
vfob('c_Energy','EU_28','JPN') = 261.4430847 ;
vfob('c_Energy','EU_28','IND') = 406.6089172 ;
vfob('c_Energy','EU_28','SSA') = 8751.764648 ;
vfob('c_Energy','EU_28','ROW') = 54629.625 ;
vfob('c_Energy','CHN','USA') = 783.8302612 ;
vfob('c_Energy','CHN','EU_28') = 2649.869629 ;
vfob('c_Energy','CHN','CHN') = 6.000000212e-06 ;
vfob('c_Energy','CHN','JPN') = 1809.944702 ;
vfob('c_Energy','CHN','IND') = 1255.251953 ;
vfob('c_Energy','CHN','SSA') = 1508.018799 ;
vfob('c_Energy','CHN','ROW') = 32499.92188 ;
vfob('c_Energy','JPN','USA') = 484.361145 ;
vfob('c_Energy','JPN','EU_28') = 166.4027405 ;
vfob('c_Energy','JPN','CHN') = 1649.584595 ;
vfob('c_Energy','JPN','JPN') = 6.000000212e-06 ;
vfob('c_Energy','JPN','IND') = 188.1715088 ;
vfob('c_Energy','JPN','SSA') = 52.62166214 ;
vfob('c_Energy','JPN','ROW') = 11182.20605 ;
vfob('c_Energy','IND','USA') = 4678.915039 ;
vfob('c_Energy','IND','EU_28') = 4310.36084 ;
vfob('c_Energy','IND','CHN') = 530.9043579 ;
vfob('c_Energy','IND','JPN') = 3118.639648 ;
vfob('c_Energy','IND','IND') = 6.000000212e-06 ;
vfob('c_Energy','IND','SSA') = 8054.847168 ;
vfob('c_Energy','IND','ROW') = 25792.55078 ;
vfob('c_Energy','SSA','USA') = 14778.74316 ;
vfob('c_Energy','SSA','EU_28') = 58405.92969 ;
vfob('c_Energy','SSA','CHN') = 41678.17578 ;
vfob('c_Energy','SSA','JPN') = 5637.620117 ;
vfob('c_Energy','SSA','IND') = 27795.24805 ;
vfob('c_Energy','SSA','SSA') = 18462.01953 ;
vfob('c_Energy','SSA','ROW') = 39451.4375 ;
vfob('c_Energy','ROW','USA') = 300688.4062 ;
vfob('c_Energy','ROW','EU_28') = 509187.8125 ;
vfob('c_Energy','ROW','CHN') = 228454.2656 ;
vfob('c_Energy','ROW','JPN') = 218906.8438 ;
vfob('c_Energy','ROW','IND') = 138224.2812 ;
vfob('c_Energy','ROW','SSA') = 21473.01562 ;
vfob('c_Energy','ROW','ROW') = 635415.25 ;
vfob('c_Textiles','USA','USA') = 3.000000106e-06 ;
vfob('c_Textiles','USA','EU_28') = 3333.276611 ;
vfob('c_Textiles','USA','CHN') = 2028.000244 ;
vfob('c_Textiles','USA','JPN') = 717.6672974 ;
vfob('c_Textiles','USA','IND') = 212.8051605 ;
vfob('c_Textiles','USA','SSA') = 361.5299072 ;
vfob('c_Textiles','USA','ROW') = 17577.47266 ;
vfob('c_Textiles','EU_28','USA') = 10052.91992 ;
vfob('c_Textiles','EU_28','EU_28') = 176191.5938 ;
vfob('c_Textiles','EU_28','CHN') = 6671.19873 ;
vfob('c_Textiles','EU_28','JPN') = 4270.060059 ;
vfob('c_Textiles','EU_28','IND') = 633.2684937 ;
vfob('c_Textiles','EU_28','SSA') = 2626.823242 ;
vfob('c_Textiles','EU_28','ROW') = 56201.23047 ;
vfob('c_Textiles','CHN','USA') = 72971.05469 ;
vfob('c_Textiles','CHN','EU_28') = 80639.34375 ;
vfob('c_Textiles','CHN','CHN') = 3.000000106e-06 ;
vfob('c_Textiles','CHN','JPN') = 33424.37891 ;
vfob('c_Textiles','CHN','IND') = 4574.874512 ;
vfob('c_Textiles','CHN','SSA') = 17247.93945 ;
vfob('c_Textiles','CHN','ROW') = 170276.0312 ;
vfob('c_Textiles','JPN','USA') = 706.2042847 ;
vfob('c_Textiles','JPN','EU_28') = 900.8135376 ;
vfob('c_Textiles','JPN','CHN') = 4220.847656 ;
vfob('c_Textiles','JPN','JPN') = 3.000000106e-06 ;
vfob('c_Textiles','JPN','IND') = 139.1459808 ;
vfob('c_Textiles','JPN','SSA') = 241.8391266 ;
vfob('c_Textiles','JPN','ROW') = 3669.036865 ;
vfob('c_Textiles','IND','USA') = 7983.736816 ;
vfob('c_Textiles','IND','EU_28') = 14239.93945 ;
vfob('c_Textiles','IND','CHN') = 2615.816406 ;
vfob('c_Textiles','IND','JPN') = 539.338501 ;
vfob('c_Textiles','IND','IND') = 3.000000106e-06 ;
vfob('c_Textiles','IND','SSA') = 2360.133301 ;
vfob('c_Textiles','IND','ROW') = 13597.27637 ;
vfob('c_Textiles','SSA','USA') = 1229.266479 ;
vfob('c_Textiles','SSA','EU_28') = 1911.57666 ;
vfob('c_Textiles','SSA','CHN') = 336.7023315 ;
vfob('c_Textiles','SSA','JPN') = 46.38256836 ;
vfob('c_Textiles','SSA','IND') = 63.02724075 ;
vfob('c_Textiles','SSA','SSA') = 2393.481689 ;
vfob('c_Textiles','SSA','ROW') = 839.395813 ;
vfob('c_Textiles','ROW','USA') = 66142.94531 ;
vfob('c_Textiles','ROW','EU_28') = 93269.85156 ;
vfob('c_Textiles','ROW','CHN') = 22327.58594 ;
vfob('c_Textiles','ROW','JPN') = 11707.27051 ;
vfob('c_Textiles','ROW','IND') = 2127.536377 ;
vfob('c_Textiles','ROW','SSA') = 3015.815186 ;
vfob('c_Textiles','ROW','ROW') = 84975.23438 ;
vfob('c_Chem','USA','USA') = 3.000000106e-06 ;
vfob('c_Chem','USA','EU_28') = 69340.75 ;
vfob('c_Chem','USA','CHN') = 19167.11133 ;
vfob('c_Chem','USA','JPN') = 12036.31055 ;
vfob('c_Chem','USA','IND') = 3824.997314 ;
vfob('c_Chem','USA','SSA') = 2554.141602 ;
vfob('c_Chem','USA','ROW') = 150266.75 ;
vfob('c_Chem','EU_28','USA') = 94247.72656 ;
vfob('c_Chem','EU_28','EU_28') = 618528.6875 ;
vfob('c_Chem','EU_28','CHN') = 31257.69922 ;
vfob('c_Chem','EU_28','JPN') = 18769.98047 ;
vfob('c_Chem','EU_28','IND') = 7511.358887 ;
vfob('c_Chem','EU_28','SSA') = 14448.4873 ;
vfob('c_Chem','EU_28','ROW') = 236724.0938 ;
vfob('c_Chem','CHN','USA') = 31546.52734 ;
vfob('c_Chem','CHN','EU_28') = 29272.02148 ;
vfob('c_Chem','CHN','CHN') = 3.000000106e-06 ;
vfob('c_Chem','CHN','JPN') = 13437.73242 ;
vfob('c_Chem','CHN','IND') = 13452.14648 ;
vfob('c_Chem','CHN','SSA') = 8918.546875 ;
vfob('c_Chem','CHN','ROW') = 99692.82812 ;
vfob('c_Chem','JPN','USA') = 12443.6748 ;
vfob('c_Chem','JPN','EU_28') = 11612.9668 ;
vfob('c_Chem','JPN','CHN') = 30413.85352 ;
vfob('c_Chem','JPN','JPN') = 3.000000106e-06 ;
vfob('c_Chem','JPN','IND') = 1572.801636 ;
vfob('c_Chem','JPN','SSA') = 544.616272 ;
vfob('c_Chem','JPN','ROW') = 50697.36328 ;
vfob('c_Chem','IND','USA') = 8785.566406 ;
vfob('c_Chem','IND','EU_28') = 8313.975586 ;
vfob('c_Chem','IND','CHN') = 2057.669434 ;
vfob('c_Chem','IND','JPN') = 1009.102905 ;
vfob('c_Chem','IND','IND') = 3.000000106e-06 ;
vfob('c_Chem','IND','SSA') = 5011.304688 ;
vfob('c_Chem','IND','ROW') = 19650.17773 ;
vfob('c_Chem','SSA','USA') = 1205.29187 ;
vfob('c_Chem','SSA','EU_28') = 2981.413086 ;
vfob('c_Chem','SSA','CHN') = 556.0614624 ;
vfob('c_Chem','SSA','JPN') = 222.9154816 ;
vfob('c_Chem','SSA','IND') = 420.8305054 ;
vfob('c_Chem','SSA','SSA') = 7617.605957 ;
vfob('c_Chem','SSA','ROW') = 2320.285889 ;
vfob('c_Chem','ROW','USA') = 100528.4375 ;
vfob('c_Chem','ROW','EU_28') = 128148.7109 ;
vfob('c_Chem','ROW','CHN') = 126569.0625 ;
vfob('c_Chem','ROW','JPN') = 25741.12109 ;
vfob('c_Chem','ROW','IND') = 24295.1543 ;
vfob('c_Chem','ROW','SSA') = 11937.40918 ;
vfob('c_Chem','ROW','ROW') = 261861.1094 ;
vfob('c_Manuf','USA','USA') = 1.299999985e-05 ;
vfob('c_Manuf','USA','EU_28') = 138435.8125 ;
vfob('c_Manuf','USA','CHN') = 92949.71094 ;
vfob('c_Manuf','USA','JPN') = 28228.43945 ;
vfob('c_Manuf','USA','IND') = 11641.87207 ;
vfob('c_Manuf','USA','SSA') = 11113.64844 ;
vfob('c_Manuf','USA','ROW') = 557397.125 ;
vfob('c_Manuf','EU_28','USA') = 220378.3125 ;
vfob('c_Manuf','EU_28','EU_28') = 1837136.875 ;
vfob('c_Manuf','EU_28','CHN') = 189123.0781 ;
vfob('c_Manuf','EU_28','JPN') = 38651.89453 ;
vfob('c_Manuf','EU_28','IND') = 41662.15625 ;
vfob('c_Manuf','EU_28','SSA') = 52933.64844 ;
vfob('c_Manuf','EU_28','ROW') = 802677.125 ;
vfob('c_Manuf','CHN','USA') = 328300.875 ;
vfob('c_Manuf','CHN','EU_28') = 299587.9062 ;
vfob('c_Manuf','CHN','CHN') = 1.299999985e-05 ;
vfob('c_Manuf','CHN','JPN') = 129579.9688 ;
vfob('c_Manuf','CHN','IND') = 47999.96094 ;
vfob('c_Manuf','CHN','SSA') = 52874.37891 ;
vfob('c_Manuf','CHN','ROW') = 787867 ;
vfob('c_Manuf','JPN','USA') = 109092.3594 ;
vfob('c_Manuf','JPN','EU_28') = 66619.97656 ;
vfob('c_Manuf','JPN','CHN') = 175118.5 ;
vfob('c_Manuf','JPN','JPN') = 1.299999985e-05 ;
vfob('c_Manuf','JPN','IND') = 7366.369629 ;
vfob('c_Manuf','JPN','SSA') = 7721.579102 ;
vfob('c_Manuf','JPN','ROW') = 273286.875 ;
vfob('c_Manuf','IND','USA') = 13573.78125 ;
vfob('c_Manuf','IND','EU_28') = 21096.46289 ;
vfob('c_Manuf','IND','CHN') = 7347.351562 ;
vfob('c_Manuf','IND','JPN') = 1634.889648 ;
vfob('c_Manuf','IND','IND') = 1.299999985e-05 ;
vfob('c_Manuf','IND','SSA') = 8943.521484 ;
vfob('c_Manuf','IND','ROW') = 62835.75391 ;
vfob('c_Manuf','SSA','USA') = 6972.584961 ;
vfob('c_Manuf','SSA','EU_28') = 27571.29492 ;
vfob('c_Manuf','SSA','CHN') = 23467.62695 ;
vfob('c_Manuf','SSA','JPN') = 5556.12793 ;
vfob('c_Manuf','SSA','IND') = 7766.907227 ;
vfob('c_Manuf','SSA','SSA') = 25215.98047 ;
vfob('c_Manuf','SSA','ROW') = 41088.98047 ;
vfob('c_Manuf','ROW','USA') = 583464.8125 ;
vfob('c_Manuf','ROW','EU_28') = 415593.875 ;
vfob('c_Manuf','ROW','CHN') = 562019.5 ;
vfob('c_Manuf','ROW','JPN') = 130161.9531 ;
vfob('c_Manuf','ROW','IND') = 84272.44531 ;
vfob('c_Manuf','ROW','SSA') = 33564.33594 ;
vfob('c_Manuf','ROW','ROW') = 996830.0625 ;
vfob('c_ForestFish','USA','USA') = 1.999999995e-06 ;
vfob('c_ForestFish','USA','EU_28') = 343.0067139 ;
vfob('c_ForestFish','USA','CHN') = 1533.085327 ;
vfob('c_ForestFish','USA','JPN') = 510.5315247 ;
vfob('c_ForestFish','USA','IND') = 47.90904236 ;
vfob('c_ForestFish','USA','SSA') = 14.44766521 ;
vfob('c_ForestFish','USA','ROW') = 1582.645264 ;
vfob('c_ForestFish','EU_28','USA') = 242.922821 ;
vfob('c_ForestFish','EU_28','EU_28') = 10824.97852 ;
vfob('c_ForestFish','EU_28','CHN') = 564.3284912 ;
vfob('c_ForestFish','EU_28','JPN') = 87.77227783 ;
vfob('c_ForestFish','EU_28','IND') = 46.36193085 ;
vfob('c_ForestFish','EU_28','SSA') = 28.82250214 ;
vfob('c_ForestFish','EU_28','ROW') = 1033.903931 ;
vfob('c_ForestFish','CHN','USA') = 97.84283447 ;
vfob('c_ForestFish','CHN','EU_28') = 222.6600189 ;
vfob('c_ForestFish','CHN','CHN') = 1.999999995e-06 ;
vfob('c_ForestFish','CHN','JPN') = 447.4709473 ;
vfob('c_ForestFish','CHN','IND') = 29.01968193 ;
vfob('c_ForestFish','CHN','SSA') = 10.45179462 ;
vfob('c_ForestFish','CHN','ROW') = 1154.231445 ;
vfob('c_ForestFish','JPN','USA') = 126.5475082 ;
vfob('c_ForestFish','JPN','EU_28') = 45.54825211 ;
vfob('c_ForestFish','JPN','CHN') = 168.4814453 ;
vfob('c_ForestFish','JPN','JPN') = 1.999999995e-06 ;
vfob('c_ForestFish','JPN','IND') = 4.975094318 ;
vfob('c_ForestFish','JPN','SSA') = 0.3427891731 ;
vfob('c_ForestFish','JPN','ROW') = 515.3861694 ;
vfob('c_ForestFish','IND','USA') = 66.74333191 ;
vfob('c_ForestFish','IND','EU_28') = 279.9581909 ;
vfob('c_ForestFish','IND','CHN') = 58.76377106 ;
vfob('c_ForestFish','IND','JPN') = 10.29112244 ;
vfob('c_ForestFish','IND','IND') = 1.999999995e-06 ;
vfob('c_ForestFish','IND','SSA') = 7.463171005 ;
vfob('c_ForestFish','IND','ROW') = 354.9565125 ;
vfob('c_ForestFish','SSA','USA') = 86.31404114 ;
vfob('c_ForestFish','SSA','EU_28') = 500.3236694 ;
vfob('c_ForestFish','SSA','CHN') = 1627.611694 ;
vfob('c_ForestFish','SSA','JPN') = 30.19355392 ;
vfob('c_ForestFish','SSA','IND') = 147.6988068 ;
vfob('c_ForestFish','SSA','SSA') = 101.8777847 ;
vfob('c_ForestFish','SSA','ROW') = 467.9440918 ;
vfob('c_ForestFish','ROW','USA') = 2295.449463 ;
vfob('c_ForestFish','ROW','EU_28') = 6100.138184 ;
vfob('c_ForestFish','ROW','CHN') = 8395.905273 ;
vfob('c_ForestFish','ROW','JPN') = 1956.277222 ;
vfob('c_ForestFish','ROW','IND') = 1998.968018 ;
vfob('c_ForestFish','ROW','SSA') = 103.0213547 ;
vfob('c_ForestFish','ROW','ROW') = 6143.106445 ;
vfob('c_Svces','USA','USA') = 1.800000064e-05 ;
vfob('c_Svces','USA','EU_28') = 220246.625 ;
vfob('c_Svces','USA','CHN') = 37329.23828 ;
vfob('c_Svces','USA','JPN') = 28677.22656 ;
vfob('c_Svces','USA','IND') = 8458.71582 ;
vfob('c_Svces','USA','SSA') = 14790.28125 ;
vfob('c_Svces','USA','ROW') = 201464.1094 ;
vfob('c_Svces','EU_28','USA') = 177800.3281 ;
vfob('c_Svces','EU_28','EU_28') = 725869.1875 ;
vfob('c_Svces','EU_28','CHN') = 109730.6484 ;
vfob('c_Svces','EU_28','JPN') = 50012.36328 ;
vfob('c_Svces','EU_28','IND') = 21207.52734 ;
vfob('c_Svces','EU_28','SSA') = 37762.45312 ;
vfob('c_Svces','EU_28','ROW') = 485420.25 ;
vfob('c_Svces','CHN','USA') = 18553.93945 ;
vfob('c_Svces','CHN','EU_28') = 56274.5625 ;
vfob('c_Svces','CHN','CHN') = 1.800000064e-05 ;
vfob('c_Svces','CHN','JPN') = 8624.165039 ;
vfob('c_Svces','CHN','IND') = 1598.656372 ;
vfob('c_Svces','CHN','SSA') = 3953.735596 ;
vfob('c_Svces','CHN','ROW') = 57943.45703 ;
vfob('c_Svces','JPN','USA') = 11268.49902 ;
vfob('c_Svces','JPN','EU_28') = 29512.21094 ;
vfob('c_Svces','JPN','CHN') = 13282.00684 ;
vfob('c_Svces','JPN','JPN') = 1.800000064e-05 ;
vfob('c_Svces','JPN','IND') = 851.380127 ;
vfob('c_Svces','JPN','SSA') = 2480.175537 ;
vfob('c_Svces','JPN','ROW') = 32489.72461 ;
vfob('c_Svces','IND','USA') = 17842.03125 ;
vfob('c_Svces','IND','EU_28') = 51619.51172 ;
vfob('c_Svces','IND','CHN') = 10841.42871 ;
vfob('c_Svces','IND','JPN') = 3488.10791 ;
vfob('c_Svces','IND','IND') = 1.800000064e-05 ;
vfob('c_Svces','IND','SSA') = 3180.220459 ;
vfob('c_Svces','IND','ROW') = 40507.91797 ;
vfob('c_Svces','SSA','USA') = 6320.007812 ;
vfob('c_Svces','SSA','EU_28') = 14414.25684 ;
vfob('c_Svces','SSA','CHN') = 4071.119873 ;
vfob('c_Svces','SSA','JPN') = 1341.14209 ;
vfob('c_Svces','SSA','IND') = 447.0814819 ;
vfob('c_Svces','SSA','SSA') = 857.2566528 ;
vfob('c_Svces','SSA','ROW') = 14414.87695 ;
vfob('c_Svces','ROW','USA') = 171300.1719 ;
vfob('c_Svces','ROW','EU_28') = 431258.3438 ;
vfob('c_Svces','ROW','CHN') = 125248.3828 ;
vfob('c_Svces','ROW','JPN') = 49314.35938 ;
vfob('c_Svces','ROW','IND') = 16684.86719 ;
vfob('c_Svces','ROW','SSA') = 26161.7168 ;
vfob('c_Svces','ROW','ROW') = 369804.9688 ;

* vcif data (490 cells)
vcif('c_Rice','USA','USA') = 1.999999995e-06 ;
vcif('c_Rice','USA','EU_28') = 38.57646942 ;
vcif('c_Rice','USA','CHN') = 0.5833387971 ;
vcif('c_Rice','USA','JPN') = 257.6938782 ;
vcif('c_Rice','USA','IND') = 0.2856416702 ;
vcif('c_Rice','USA','SSA') = 52.19473648 ;
vcif('c_Rice','USA','ROW') = 1715.732666 ;
vcif('c_Rice','EU_28','USA') = 22.18228912 ;
vcif('c_Rice','EU_28','EU_28') = 1460.422119 ;
vcif('c_Rice','EU_28','CHN') = 0.6789790988 ;
vcif('c_Rice','EU_28','JPN') = 0.5202935338 ;
vcif('c_Rice','EU_28','IND') = 1.204170823 ;
vcif('c_Rice','EU_28','SSA') = 7.725818157 ;
vcif('c_Rice','EU_28','ROW') = 249.9116669 ;
vcif('c_Rice','CHN','USA') = 68.1413269 ;
vcif('c_Rice','CHN','EU_28') = 158.6529083 ;
vcif('c_Rice','CHN','CHN') = 1.999999995e-06 ;
vcif('c_Rice','CHN','JPN') = 26.55596542 ;
vcif('c_Rice','CHN','IND') = 3.059469223 ;
vcif('c_Rice','CHN','SSA') = 51.48997498 ;
vcif('c_Rice','CHN','ROW') = 578.5082397 ;
vcif('c_Rice','JPN','USA') = 1.594222665 ;
vcif('c_Rice','JPN','EU_28') = 3.766964197 ;
vcif('c_Rice','JPN','CHN') = 2.140654802 ;
vcif('c_Rice','JPN','JPN') = 1.999999995e-06 ;
vcif('c_Rice','JPN','IND') = 0.06520732492 ;
vcif('c_Rice','JPN','SSA') = 11.6227169 ;
vcif('c_Rice','JPN','ROW') = 16.522789 ;
vcif('c_Rice','IND','USA') = 196.2880859 ;
vcif('c_Rice','IND','EU_28') = 463.4632568 ;
vcif('c_Rice','IND','CHN') = 13.88149548 ;
vcif('c_Rice','IND','JPN') = 1.79611218 ;
vcif('c_Rice','IND','IND') = 1.999999995e-06 ;
vcif('c_Rice','IND','SSA') = 2097.68335 ;
vcif('c_Rice','IND','ROW') = 6053.028809 ;
vcif('c_Rice','SSA','USA') = 9.885356903 ;
vcif('c_Rice','SSA','EU_28') = 29.01703835 ;
vcif('c_Rice','SSA','CHN') = 6.793174267 ;
vcif('c_Rice','SSA','JPN') = 2.133280277 ;
vcif('c_Rice','SSA','IND') = 0.6507368684 ;
vcif('c_Rice','SSA','SSA') = 182.6266479 ;
vcif('c_Rice','SSA','ROW') = 30.97588158 ;
vcif('c_Rice','ROW','USA') = 682.6333618 ;
vcif('c_Rice','ROW','EU_28') = 1201.569458 ;
vcif('c_Rice','ROW','CHN') = 1352.66333 ;
vcif('c_Rice','ROW','JPN') = 201.0919647 ;
vcif('c_Rice','ROW','IND') = 7.014429569 ;
vcif('c_Rice','ROW','SSA') = 4704.515625 ;
vcif('c_Rice','ROW','ROW') = 6536.086426 ;
vcif('c_Crops','USA','USA') = 7.000000096e-06 ;
vcif('c_Crops','USA','EU_28') = 6482.574707 ;
vcif('c_Crops','USA','CHN') = 20580.37695 ;
vcif('c_Crops','USA','JPN') = 6907.742188 ;
vcif('c_Crops','USA','IND') = 945.6486816 ;
vcif('c_Crops','USA','SSA') = 1333.168335 ;
vcif('c_Crops','USA','ROW') = 38050.30469 ;
vcif('c_Crops','EU_28','USA') = 1100.378296 ;
vcif('c_Crops','EU_28','EU_28') = 80284.77344 ;
vcif('c_Crops','EU_28','CHN') = 1065.154541 ;
vcif('c_Crops','EU_28','JPN') = 310.0485229 ;
vcif('c_Crops','EU_28','IND') = 107.3191833 ;
vcif('c_Crops','EU_28','SSA') = 1930.484009 ;
vcif('c_Crops','EU_28','ROW') = 23294.84375 ;
vcif('c_Crops','CHN','USA') = 861.7576294 ;
vcif('c_Crops','CHN','EU_28') = 1596.445801 ;
vcif('c_Crops','CHN','CHN') = 7.000000096e-06 ;
vcif('c_Crops','CHN','JPN') = 1540.369629 ;
vcif('c_Crops','CHN','IND') = 327.5388184 ;
vcif('c_Crops','CHN','SSA') = 123.1948624 ;
vcif('c_Crops','CHN','ROW') = 9555.730469 ;
vcif('c_Crops','JPN','USA') = 26.63081741 ;
vcif('c_Crops','JPN','EU_28') = 35.24121475 ;
vcif('c_Crops','JPN','CHN') = 107.4816971 ;
vcif('c_Crops','JPN','JPN') = 7.000000096e-06 ;
vcif('c_Crops','JPN','IND') = 0.9208995104 ;
vcif('c_Crops','JPN','SSA') = 4.22692728 ;
vcif('c_Crops','JPN','ROW') = 279.266449 ;
vcif('c_Crops','IND','USA') = 816.8108521 ;
vcif('c_Crops','IND','EU_28') = 1489.09021 ;
vcif('c_Crops','IND','CHN') = 1707.038818 ;
vcif('c_Crops','IND','JPN') = 151.3464661 ;
vcif('c_Crops','IND','IND') = 7.000000096e-06 ;
vcif('c_Crops','IND','SSA') = 215.0334473 ;
vcif('c_Crops','IND','ROW') = 8518.727539 ;
vcif('c_Crops','SSA','USA') = 1591.242676 ;
vcif('c_Crops','SSA','EU_28') = 9552.320312 ;
vcif('c_Crops','SSA','CHN') = 1988.63855 ;
vcif('c_Crops','SSA','JPN') = 645.7284546 ;
vcif('c_Crops','SSA','IND') = 1903.112793 ;
vcif('c_Crops','SSA','SSA') = 3310.513916 ;
vcif('c_Crops','SSA','ROW') = 9086.594727 ;
vcif('c_Crops','ROW','USA') = 31212.59766 ;
vcif('c_Crops','ROW','EU_28') = 38914.00781 ;
vcif('c_Crops','ROW','CHN') = 41386.59375 ;
vcif('c_Crops','ROW','JPN') = 8670.835938 ;
vcif('c_Crops','ROW','IND') = 4052.664551 ;
vcif('c_Crops','ROW','SSA') = 3782.718262 ;
vcif('c_Crops','ROW','ROW') = 86042.63281 ;
vcif('c_Livestock','USA','USA') = 3.99999999e-06 ;
vcif('c_Livestock','USA','EU_28') = 597.4696655 ;
vcif('c_Livestock','USA','CHN') = 1794.789307 ;
vcif('c_Livestock','USA','JPN') = 123.4726028 ;
vcif('c_Livestock','USA','IND') = 16.10665703 ;
vcif('c_Livestock','USA','SSA') = 26.51631927 ;
vcif('c_Livestock','USA','ROW') = 2782.433594 ;
vcif('c_Livestock','EU_28','USA') = 603.5114746 ;
vcif('c_Livestock','EU_28','EU_28') = 19812.14453 ;
vcif('c_Livestock','EU_28','CHN') = 2540.397705 ;
vcif('c_Livestock','EU_28','JPN') = 157.5920105 ;
vcif('c_Livestock','EU_28','IND') = 43.63674927 ;
vcif('c_Livestock','EU_28','SSA') = 184.6676483 ;
vcif('c_Livestock','EU_28','ROW') = 4829.862793 ;
vcif('c_Livestock','CHN','USA') = 522.1125488 ;
vcif('c_Livestock','CHN','EU_28') = 1625.144775 ;
vcif('c_Livestock','CHN','CHN') = 3.99999999e-06 ;
vcif('c_Livestock','CHN','JPN') = 553.4124146 ;
vcif('c_Livestock','CHN','IND') = 324.7795715 ;
vcif('c_Livestock','CHN','SSA') = 135.1956177 ;
vcif('c_Livestock','CHN','ROW') = 3044.637695 ;
vcif('c_Livestock','JPN','USA') = 5.053229332 ;
vcif('c_Livestock','JPN','EU_28') = 21.24352646 ;
vcif('c_Livestock','JPN','CHN') = 35.03001022 ;
vcif('c_Livestock','JPN','JPN') = 3.99999999e-06 ;
vcif('c_Livestock','JPN','IND') = 0.02611599118 ;
vcif('c_Livestock','JPN','SSA') = 0.2911197245 ;
vcif('c_Livestock','JPN','ROW') = 239.9174805 ;
vcif('c_Livestock','IND','USA') = 132.5824585 ;
vcif('c_Livestock','IND','EU_28') = 184.4608154 ;
vcif('c_Livestock','IND','CHN') = 36.86042786 ;
vcif('c_Livestock','IND','JPN') = 30.67153549 ;
vcif('c_Livestock','IND','IND') = 3.99999999e-06 ;
vcif('c_Livestock','IND','SSA') = 12.46670246 ;
vcif('c_Livestock','IND','ROW') = 270.3188171 ;
vcif('c_Livestock','SSA','USA') = 45.26450729 ;
vcif('c_Livestock','SSA','EU_28') = 305.8405457 ;
vcif('c_Livestock','SSA','CHN') = 385.5496521 ;
vcif('c_Livestock','SSA','JPN') = 17.69478798 ;
vcif('c_Livestock','SSA','IND') = 31.73789024 ;
vcif('c_Livestock','SSA','SSA') = 631.5914307 ;
vcif('c_Livestock','SSA','ROW') = 1324.05603 ;
vcif('c_Livestock','ROW','USA') = 4654.155762 ;
vcif('c_Livestock','ROW','EU_28') = 3050.040283 ;
vcif('c_Livestock','ROW','CHN') = 5205.25293 ;
vcif('c_Livestock','ROW','JPN') = 545.6983643 ;
vcif('c_Livestock','ROW','IND') = 366.9474487 ;
vcif('c_Livestock','ROW','SSA') = 154.722641 ;
vcif('c_Livestock','ROW','ROW') = 9506.447266 ;
vcif('c_FoodProc','USA','USA') = 7.000000096e-06 ;
vcif('c_FoodProc','USA','EU_28') = 7751.51709 ;
vcif('c_FoodProc','USA','CHN') = 6025.459961 ;
vcif('c_FoodProc','USA','JPN') = 7801.402832 ;
vcif('c_FoodProc','USA','IND') = 149.9807587 ;
vcif('c_FoodProc','USA','SSA') = 1239.822388 ;
vcif('c_FoodProc','USA','ROW') = 58824.20703 ;
vcif('c_FoodProc','EU_28','USA') = 21364.05273 ;
vcif('c_FoodProc','EU_28','EU_28') = 305711.9062 ;
vcif('c_FoodProc','EU_28','CHN') = 8692.3125 ;
vcif('c_FoodProc','EU_28','JPN') = 6905.212891 ;
vcif('c_FoodProc','EU_28','IND') = 552.269165 ;
vcif('c_FoodProc','EU_28','SSA') = 10803.82227 ;
vcif('c_FoodProc','EU_28','ROW') = 81692.32812 ;
vcif('c_FoodProc','CHN','USA') = 6120.01416 ;
vcif('c_FoodProc','CHN','EU_28') = 6232.35791 ;
vcif('c_FoodProc','CHN','CHN') = 7.000000096e-06 ;
vcif('c_FoodProc','CHN','JPN') = 7822.979004 ;
vcif('c_FoodProc','CHN','IND') = 156.9005585 ;
vcif('c_FoodProc','CHN','SSA') = 1860.28479 ;
vcif('c_FoodProc','CHN','ROW') = 22605.90039 ;
vcif('c_FoodProc','JPN','USA') = 759.2300415 ;
vcif('c_FoodProc','JPN','EU_28') = 290.8247681 ;
vcif('c_FoodProc','JPN','CHN') = 453.6890869 ;
vcif('c_FoodProc','JPN','JPN') = 7.000000096e-06 ;
vcif('c_FoodProc','JPN','IND') = 6.360803127 ;
vcif('c_FoodProc','JPN','SSA') = 29.74109268 ;
vcif('c_FoodProc','JPN','ROW') = 2894.626221 ;
vcif('c_FoodProc','IND','USA') = 3496.472656 ;
vcif('c_FoodProc','IND','EU_28') = 2666.108398 ;
vcif('c_FoodProc','IND','CHN') = 588.722229 ;
vcif('c_FoodProc','IND','JPN') = 721.4963379 ;
vcif('c_FoodProc','IND','IND') = 7.000000096e-06 ;
vcif('c_FoodProc','IND','SSA') = 1362.321533 ;
vcif('c_FoodProc','IND','ROW') = 12828.69922 ;
vcif('c_FoodProc','SSA','USA') = 881.9920044 ;
vcif('c_FoodProc','SSA','EU_28') = 7947.535645 ;
vcif('c_FoodProc','SSA','CHN') = 1006.900391 ;
vcif('c_FoodProc','SSA','JPN') = 363.6389771 ;
vcif('c_FoodProc','SSA','IND') = 59.28302383 ;
vcif('c_FoodProc','SSA','SSA') = 8387.224609 ;
vcif('c_FoodProc','SSA','ROW') = 3126.739258 ;
vcif('c_FoodProc','ROW','USA') = 62399.73047 ;
vcif('c_FoodProc','ROW','EU_28') = 67528.17188 ;
vcif('c_FoodProc','ROW','CHN') = 31132.64453 ;
vcif('c_FoodProc','ROW','JPN') = 23687.46875 ;
vcif('c_FoodProc','ROW','IND') = 12152.41406 ;
vcif('c_FoodProc','ROW','SSA') = 14901.9541 ;
vcif('c_FoodProc','ROW','ROW') = 197131.5 ;
vcif('c_Energy','USA','USA') = 6.000000212e-06 ;
vcif('c_Energy','USA','EU_28') = 34718.63281 ;
vcif('c_Energy','USA','CHN') = 3051.199707 ;
vcif('c_Energy','USA','JPN') = 4765.220703 ;
vcif('c_Energy','USA','IND') = 1454.636963 ;
vcif('c_Energy','USA','SSA') = 5218.215332 ;
vcif('c_Energy','USA','ROW') = 129993.4844 ;
vcif('c_Energy','EU_28','USA') = 12906.99512 ;
vcif('c_Energy','EU_28','EU_28') = 159004.1094 ;
vcif('c_Energy','EU_28','CHN') = 1305.383301 ;
vcif('c_Energy','EU_28','JPN') = 266.1496887 ;
vcif('c_Energy','EU_28','IND') = 414.7341309 ;
vcif('c_Energy','EU_28','SSA') = 9105.125 ;
vcif('c_Energy','EU_28','ROW') = 56441.12891 ;
vcif('c_Energy','CHN','USA') = 812.9979858 ;
vcif('c_Energy','CHN','EU_28') = 2803.013428 ;
vcif('c_Energy','CHN','CHN') = 6.000000212e-06 ;
vcif('c_Energy','CHN','JPN') = 1964.030518 ;
vcif('c_Energy','CHN','IND') = 1365.210938 ;
vcif('c_Energy','CHN','SSA') = 1576.252075 ;
vcif('c_Energy','CHN','ROW') = 34106.52344 ;
vcif('c_Energy','JPN','USA') = 504.1435852 ;
vcif('c_Energy','JPN','EU_28') = 171.3847046 ;
vcif('c_Energy','JPN','CHN') = 1716.951294 ;
vcif('c_Energy','JPN','JPN') = 6.000000212e-06 ;
vcif('c_Energy','JPN','IND') = 204.2631378 ;
vcif('c_Energy','JPN','SSA') = 54.02968979 ;
vcif('c_Energy','JPN','ROW') = 11642.97363 ;
vcif('c_Energy','IND','USA') = 4868.115234 ;
vcif('c_Energy','IND','EU_28') = 4477.979492 ;
vcif('c_Energy','IND','CHN') = 549.7290039 ;
vcif('c_Energy','IND','JPN') = 3245.82251 ;
vcif('c_Energy','IND','IND') = 6.000000212e-06 ;
vcif('c_Energy','IND','SSA') = 8402.878906 ;
vcif('c_Energy','IND','ROW') = 26931.86914 ;
vcif('c_Energy','SSA','USA') = 15308.74805 ;
vcif('c_Energy','SSA','EU_28') = 60601.28906 ;
vcif('c_Energy','SSA','CHN') = 43291.94922 ;
vcif('c_Energy','SSA','JPN') = 5846.17627 ;
vcif('c_Energy','SSA','IND') = 29049.63867 ;
vcif('c_Energy','SSA','SSA') = 19130.22852 ;
vcif('c_Energy','SSA','ROW') = 40963.94922 ;
vcif('c_Energy','ROW','USA') = 315070.6875 ;
vcif('c_Energy','ROW','EU_28') = 532006.375 ;
vcif('c_Energy','ROW','CHN') = 239672.8906 ;
vcif('c_Energy','ROW','JPN') = 229084.8125 ;
vcif('c_Energy','ROW','IND') = 144791 ;
vcif('c_Energy','ROW','SSA') = 22337.49609 ;
vcif('c_Energy','ROW','ROW') = 662826.5625 ;
vcif('c_Textiles','USA','USA') = 3.000000106e-06 ;
vcif('c_Textiles','USA','EU_28') = 3464.561279 ;
vcif('c_Textiles','USA','CHN') = 2114.782959 ;
vcif('c_Textiles','USA','JPN') = 747.1071167 ;
vcif('c_Textiles','USA','IND') = 225.8798828 ;
vcif('c_Textiles','USA','SSA') = 386.080719 ;
vcif('c_Textiles','USA','ROW') = 18090.41406 ;
vcif('c_Textiles','EU_28','USA') = 10464.05371 ;
vcif('c_Textiles','EU_28','EU_28') = 180441.9375 ;
vcif('c_Textiles','EU_28','CHN') = 6945.876953 ;
vcif('c_Textiles','EU_28','JPN') = 4442.888184 ;
vcif('c_Textiles','EU_28','IND') = 661.6864624 ;
vcif('c_Textiles','EU_28','SSA') = 2782.773682 ;
vcif('c_Textiles','EU_28','ROW') = 58236.76172 ;
vcif('c_Textiles','CHN','USA') = 75981.125 ;
vcif('c_Textiles','CHN','EU_28') = 83847.51562 ;
vcif('c_Textiles','CHN','CHN') = 3.000000106e-06 ;
vcif('c_Textiles','CHN','JPN') = 34758.02734 ;
vcif('c_Textiles','CHN','IND') = 4794.137695 ;
vcif('c_Textiles','CHN','SSA') = 18028.27539 ;
vcif('c_Textiles','CHN','ROW') = 177821.2188 ;
vcif('c_Textiles','JPN','USA') = 744.7558594 ;
vcif('c_Textiles','JPN','EU_28') = 950.9606323 ;
vcif('c_Textiles','JPN','CHN') = 4458.925781 ;
vcif('c_Textiles','JPN','JPN') = 3.000000106e-06 ;
vcif('c_Textiles','JPN','IND') = 146.0990753 ;
vcif('c_Textiles','JPN','SSA') = 254.7703552 ;
vcif('c_Textiles','JPN','ROW') = 3871.348389 ;
vcif('c_Textiles','IND','USA') = 8318.52832 ;
vcif('c_Textiles','IND','EU_28') = 14797.31641 ;
vcif('c_Textiles','IND','CHN') = 2718.242676 ;
vcif('c_Textiles','IND','JPN') = 560.6987305 ;
vcif('c_Textiles','IND','IND') = 3.000000106e-06 ;
vcif('c_Textiles','IND','SSA') = 2472.230957 ;
vcif('c_Textiles','IND','ROW') = 14209.06934 ;
vcif('c_Textiles','SSA','USA') = 1266.378418 ;
vcif('c_Textiles','SSA','EU_28') = 1963.125244 ;
vcif('c_Textiles','SSA','CHN') = 341.7865295 ;
vcif('c_Textiles','SSA','JPN') = 47.018116 ;
vcif('c_Textiles','SSA','IND') = 64.73026276 ;
vcif('c_Textiles','SSA','SSA') = 2503.525391 ;
vcif('c_Textiles','SSA','ROW') = 854.7364502 ;
vcif('c_Textiles','ROW','USA') = 68311.83594 ;
vcif('c_Textiles','ROW','EU_28') = 96599.28125 ;
vcif('c_Textiles','ROW','CHN') = 23253.17383 ;
vcif('c_Textiles','ROW','JPN') = 12171.77344 ;
vcif('c_Textiles','ROW','IND') = 2232.252197 ;
vcif('c_Textiles','ROW','SSA') = 3172.357422 ;
vcif('c_Textiles','ROW','ROW') = 88734.72656 ;
vcif('c_Chem','USA','USA') = 3.000000106e-06 ;
vcif('c_Chem','USA','EU_28') = 71267.83594 ;
vcif('c_Chem','USA','CHN') = 20086.65039 ;
vcif('c_Chem','USA','JPN') = 12441.85254 ;
vcif('c_Chem','USA','IND') = 4004.432129 ;
vcif('c_Chem','USA','SSA') = 2661.739746 ;
vcif('c_Chem','USA','ROW') = 154476.8594 ;
vcif('c_Chem','EU_28','USA') = 96497.83594 ;
vcif('c_Chem','EU_28','EU_28') = 634334.6875 ;
vcif('c_Chem','EU_28','CHN') = 32570.94727 ;
vcif('c_Chem','EU_28','JPN') = 19248.42578 ;
vcif('c_Chem','EU_28','IND') = 7849.899414 ;
vcif('c_Chem','EU_28','SSA') = 15014.01562 ;
vcif('c_Chem','EU_28','ROW') = 244648.75 ;
vcif('c_Chem','CHN','USA') = 33343.17188 ;
vcif('c_Chem','CHN','EU_28') = 30695.01562 ;
vcif('c_Chem','CHN','CHN') = 3.000000106e-06 ;
vcif('c_Chem','CHN','JPN') = 14134.87305 ;
vcif('c_Chem','CHN','IND') = 14085.86816 ;
vcif('c_Chem','CHN','SSA') = 9443.71582 ;
vcif('c_Chem','CHN','ROW') = 105007.5547 ;
vcif('c_Chem','JPN','USA') = 12934.02246 ;
vcif('c_Chem','JPN','EU_28') = 12039.25488 ;
vcif('c_Chem','JPN','CHN') = 32125.31641 ;
vcif('c_Chem','JPN','JPN') = 3.000000106e-06 ;
vcif('c_Chem','JPN','IND') = 1655.189819 ;
vcif('c_Chem','JPN','SSA') = 572.9492188 ;
vcif('c_Chem','JPN','ROW') = 53319.94922 ;
vcif('c_Chem','IND','USA') = 9015.469727 ;
vcif('c_Chem','IND','EU_28') = 8597.472656 ;
vcif('c_Chem','IND','CHN') = 2146.08667 ;
vcif('c_Chem','IND','JPN') = 1033.97229 ;
vcif('c_Chem','IND','IND') = 3.000000106e-06 ;
vcif('c_Chem','IND','SSA') = 5176.182129 ;
vcif('c_Chem','IND','ROW') = 20412.57617 ;
vcif('c_Chem','SSA','USA') = 1273.963379 ;
vcif('c_Chem','SSA','EU_28') = 3120.570801 ;
vcif('c_Chem','SSA','CHN') = 582.640564 ;
vcif('c_Chem','SSA','JPN') = 229.557312 ;
vcif('c_Chem','SSA','IND') = 449.9508667 ;
vcif('c_Chem','SSA','SSA') = 8113.110352 ;
vcif('c_Chem','SSA','ROW') = 2445.034424 ;
vcif('c_Chem','ROW','USA') = 103651.8672 ;
vcif('c_Chem','ROW','EU_28') = 132756.0156 ;
vcif('c_Chem','ROW','CHN') = 134134.2188 ;
vcif('c_Chem','ROW','JPN') = 27001.17188 ;
vcif('c_Chem','ROW','IND') = 25754.14648 ;
vcif('c_Chem','ROW','SSA') = 12602.05078 ;
vcif('c_Chem','ROW','ROW') = 275515.4688 ;
vcif('c_Manuf','USA','USA') = 1.299999985e-05 ;
vcif('c_Manuf','USA','EU_28') = 141749.875 ;
vcif('c_Manuf','USA','CHN') = 95384.6875 ;
vcif('c_Manuf','USA','JPN') = 28995.01953 ;
vcif('c_Manuf','USA','IND') = 11969.30371 ;
vcif('c_Manuf','USA','SSA') = 11460.33008 ;
vcif('c_Manuf','USA','ROW') = 566991.8125 ;
vcif('c_Manuf','EU_28','USA') = 226570.2656 ;
vcif('c_Manuf','EU_28','EU_28') = 1877813.375 ;
vcif('c_Manuf','EU_28','CHN') = 194493.7344 ;
vcif('c_Manuf','EU_28','JPN') = 39701.64844 ;
vcif('c_Manuf','EU_28','IND') = 42906.14062 ;
vcif('c_Manuf','EU_28','SSA') = 54947.37891 ;
vcif('c_Manuf','EU_28','ROW') = 826725.9375 ;
vcif('c_Manuf','CHN','USA') = 339483.1562 ;
vcif('c_Manuf','CHN','EU_28') = 309737.375 ;
vcif('c_Manuf','CHN','CHN') = 1.299999985e-05 ;
vcif('c_Manuf','CHN','JPN') = 133930.4688 ;
vcif('c_Manuf','CHN','IND') = 49519.08203 ;
vcif('c_Manuf','CHN','SSA') = 55475.375 ;
vcif('c_Manuf','CHN','ROW') = 815468.375 ;
vcif('c_Manuf','JPN','USA') = 111826.6875 ;
vcif('c_Manuf','JPN','EU_28') = 68314.44531 ;
vcif('c_Manuf','JPN','CHN') = 179902.7344 ;
vcif('c_Manuf','JPN','JPN') = 1.299999985e-05 ;
vcif('c_Manuf','JPN','IND') = 7642.952148 ;
vcif('c_Manuf','JPN','SSA') = 7942.468262 ;
vcif('c_Manuf','JPN','ROW') = 281716.5625 ;
vcif('c_Manuf','IND','USA') = 14076.70312 ;
vcif('c_Manuf','IND','EU_28') = 21920.17578 ;
vcif('c_Manuf','IND','CHN') = 7779.464355 ;
vcif('c_Manuf','IND','JPN') = 1719.589233 ;
vcif('c_Manuf','IND','IND') = 1.299999985e-05 ;
vcif('c_Manuf','IND','SSA') = 9296.245117 ;
vcif('c_Manuf','IND','ROW') = 64970.41797 ;
vcif('c_Manuf','SSA','USA') = 7164.525879 ;
vcif('c_Manuf','SSA','EU_28') = 28529.50391 ;
vcif('c_Manuf','SSA','CHN') = 24833.74609 ;
vcif('c_Manuf','SSA','JPN') = 5790.644043 ;
vcif('c_Manuf','SSA','IND') = 8032.412598 ;
vcif('c_Manuf','SSA','SSA') = 26673.81445 ;
vcif('c_Manuf','SSA','ROW') = 41906.62891 ;
vcif('c_Manuf','ROW','USA') = 593697 ;
vcif('c_Manuf','ROW','EU_28') = 428616.0625 ;
vcif('c_Manuf','ROW','CHN') = 583465.6875 ;
vcif('c_Manuf','ROW','JPN') = 136752.7969 ;
vcif('c_Manuf','ROW','IND') = 86882.84375 ;
vcif('c_Manuf','ROW','SSA') = 35064.97266 ;
vcif('c_Manuf','ROW','ROW') = 1032295.312 ;
vcif('c_ForestFish','USA','USA') = 1.999999995e-06 ;
vcif('c_ForestFish','USA','EU_28') = 369.3655396 ;
vcif('c_ForestFish','USA','CHN') = 1682.874756 ;
vcif('c_ForestFish','USA','JPN') = 568.9174194 ;
vcif('c_ForestFish','USA','IND') = 51.99838257 ;
vcif('c_ForestFish','USA','SSA') = 15.93211651 ;
vcif('c_ForestFish','USA','ROW') = 1654.01001 ;
vcif('c_ForestFish','EU_28','USA') = 291.0664062 ;
vcif('c_ForestFish','EU_28','EU_28') = 11915.02539 ;
vcif('c_ForestFish','EU_28','CHN') = 640.7651978 ;
vcif('c_ForestFish','EU_28','JPN') = 108.0244598 ;
vcif('c_ForestFish','EU_28','IND') = 51.51973724 ;
vcif('c_ForestFish','EU_28','SSA') = 32.30651855 ;
vcif('c_ForestFish','EU_28','ROW') = 1144.061768 ;
vcif('c_ForestFish','CHN','USA') = 104.2086334 ;
vcif('c_ForestFish','CHN','EU_28') = 237.5546417 ;
vcif('c_ForestFish','CHN','CHN') = 1.999999995e-06 ;
vcif('c_ForestFish','CHN','JPN') = 535.4858398 ;
vcif('c_ForestFish','CHN','IND') = 30.24512482 ;
vcif('c_ForestFish','CHN','SSA') = 10.9846468 ;
vcif('c_ForestFish','CHN','ROW') = 1360.612793 ;
vcif('c_ForestFish','JPN','USA') = 138.11763 ;
vcif('c_ForestFish','JPN','EU_28') = 51.31347656 ;
vcif('c_ForestFish','JPN','CHN') = 187.7783508 ;
vcif('c_ForestFish','JPN','JPN') = 1.999999995e-06 ;
vcif('c_ForestFish','JPN','IND') = 5.579993248 ;
vcif('c_ForestFish','JPN','SSA') = 0.3817964494 ;
vcif('c_ForestFish','JPN','ROW') = 603.5189819 ;
vcif('c_ForestFish','IND','USA') = 69.38214111 ;
vcif('c_ForestFish','IND','EU_28') = 301.4293823 ;
vcif('c_ForestFish','IND','CHN') = 60.39274597 ;
vcif('c_ForestFish','IND','JPN') = 11.00270844 ;
vcif('c_ForestFish','IND','IND') = 1.999999995e-06 ;
vcif('c_ForestFish','IND','SSA') = 7.649773598 ;
vcif('c_ForestFish','IND','ROW') = 395.2784729 ;
vcif('c_ForestFish','SSA','USA') = 88.72257233 ;
vcif('c_ForestFish','SSA','EU_28') = 549.5102539 ;
vcif('c_ForestFish','SSA','CHN') = 1798.619385 ;
vcif('c_ForestFish','SSA','JPN') = 31.83963966 ;
vcif('c_ForestFish','SSA','IND') = 162.0484467 ;
vcif('c_ForestFish','SSA','SSA') = 121.5661469 ;
vcif('c_ForestFish','SSA','ROW') = 495.92099 ;
vcif('c_ForestFish','ROW','USA') = 2528.736328 ;
vcif('c_ForestFish','ROW','EU_28') = 6823.341797 ;
vcif('c_ForestFish','ROW','CHN') = 9349.921875 ;
vcif('c_ForestFish','ROW','JPN') = 2227.168213 ;
vcif('c_ForestFish','ROW','IND') = 2212.322754 ;
vcif('c_ForestFish','ROW','SSA') = 125.8033218 ;
vcif('c_ForestFish','ROW','ROW') = 7222.193848 ;
vcif('c_Svces','USA','USA') = 1.800000064e-05 ;
vcif('c_Svces','USA','EU_28') = 220246.625 ;
vcif('c_Svces','USA','CHN') = 37329.23828 ;
vcif('c_Svces','USA','JPN') = 28677.22656 ;
vcif('c_Svces','USA','IND') = 8458.71582 ;
vcif('c_Svces','USA','SSA') = 14790.28125 ;
vcif('c_Svces','USA','ROW') = 201464.1094 ;
vcif('c_Svces','EU_28','USA') = 177800.3281 ;
vcif('c_Svces','EU_28','EU_28') = 725869.1875 ;
vcif('c_Svces','EU_28','CHN') = 109730.6484 ;
vcif('c_Svces','EU_28','JPN') = 50012.36328 ;
vcif('c_Svces','EU_28','IND') = 21207.52734 ;
vcif('c_Svces','EU_28','SSA') = 37762.45312 ;
vcif('c_Svces','EU_28','ROW') = 485420.25 ;
vcif('c_Svces','CHN','USA') = 18553.93945 ;
vcif('c_Svces','CHN','EU_28') = 56274.5625 ;
vcif('c_Svces','CHN','CHN') = 1.800000064e-05 ;
vcif('c_Svces','CHN','JPN') = 8624.165039 ;
vcif('c_Svces','CHN','IND') = 1598.656372 ;
vcif('c_Svces','CHN','SSA') = 3953.735596 ;
vcif('c_Svces','CHN','ROW') = 57943.45703 ;
vcif('c_Svces','JPN','USA') = 11268.49902 ;
vcif('c_Svces','JPN','EU_28') = 29512.21094 ;
vcif('c_Svces','JPN','CHN') = 13282.00684 ;
vcif('c_Svces','JPN','JPN') = 1.800000064e-05 ;
vcif('c_Svces','JPN','IND') = 851.380127 ;
vcif('c_Svces','JPN','SSA') = 2480.175537 ;
vcif('c_Svces','JPN','ROW') = 32489.72461 ;
vcif('c_Svces','IND','USA') = 17842.03125 ;
vcif('c_Svces','IND','EU_28') = 51619.51172 ;
vcif('c_Svces','IND','CHN') = 10841.42871 ;
vcif('c_Svces','IND','JPN') = 3488.10791 ;
vcif('c_Svces','IND','IND') = 1.800000064e-05 ;
vcif('c_Svces','IND','SSA') = 3180.220459 ;
vcif('c_Svces','IND','ROW') = 40507.91797 ;
vcif('c_Svces','SSA','USA') = 6320.007812 ;
vcif('c_Svces','SSA','EU_28') = 14414.25684 ;
vcif('c_Svces','SSA','CHN') = 4071.119873 ;
vcif('c_Svces','SSA','JPN') = 1341.14209 ;
vcif('c_Svces','SSA','IND') = 447.0814819 ;
vcif('c_Svces','SSA','SSA') = 857.2566528 ;
vcif('c_Svces','SSA','ROW') = 14414.87695 ;
vcif('c_Svces','ROW','USA') = 171300.1719 ;
vcif('c_Svces','ROW','EU_28') = 431258.3438 ;
vcif('c_Svces','ROW','CHN') = 125248.3828 ;
vcif('c_Svces','ROW','JPN') = 49314.35938 ;
vcif('c_Svces','ROW','IND') = 16684.86719 ;
vcif('c_Svces','ROW','SSA') = 26161.7168 ;
vcif('c_Svces','ROW','ROW') = 369804.9688 ;

* vmsb data (490 cells)
vmsb('c_Rice','USA','USA') = 1.999999995e-06 ;
vmsb('c_Rice','USA','EU_28') = 47.45325851 ;
vmsb('c_Rice','USA','CHN') = 0.5891721845 ;
vmsb('c_Rice','USA','JPN') = 511.4743042 ;
vmsb('c_Rice','USA','IND') = 0.3616825938 ;
vmsb('c_Rice','USA','SSA') = 58.19274902 ;
vmsb('c_Rice','USA','ROW') = 1783.550171 ;
vmsb('c_Rice','EU_28','USA') = 23.49141121 ;
vmsb('c_Rice','EU_28','EU_28') = 1460.422119 ;
vmsb('c_Rice','EU_28','CHN') = 0.6821676493 ;
vmsb('c_Rice','EU_28','JPN') = 0.9155130982 ;
vmsb('c_Rice','EU_28','IND') = 1.237421155 ;
vmsb('c_Rice','EU_28','SSA') = 8.862944603 ;
vmsb('c_Rice','EU_28','ROW') = 256.0163879 ;
vmsb('c_Rice','CHN','USA') = 71.39155579 ;
vmsb('c_Rice','CHN','EU_28') = 165.2203674 ;
vmsb('c_Rice','CHN','CHN') = 1.999999995e-06 ;
vmsb('c_Rice','CHN','JPN') = 53.08960724 ;
vmsb('c_Rice','CHN','IND') = 3.059469223 ;
vmsb('c_Rice','CHN','SSA') = 55.06073761 ;
vmsb('c_Rice','CHN','ROW') = 601.6375732 ;
vmsb('c_Rice','JPN','USA') = 1.656711221 ;
vmsb('c_Rice','JPN','EU_28') = 4.567452908 ;
vmsb('c_Rice','JPN','CHN') = 2.162057638 ;
vmsb('c_Rice','JPN','JPN') = 1.999999995e-06 ;
vmsb('c_Rice','JPN','IND') = 0.06520732492 ;
vmsb('c_Rice','JPN','SSA') = 12.22817707 ;
vmsb('c_Rice','JPN','ROW') = 17.01835823 ;
vmsb('c_Rice','IND','USA') = 197.6177063 ;
vmsb('c_Rice','IND','EU_28') = 501.8050232 ;
vmsb('c_Rice','IND','CHN') = 14.00298023 ;
vmsb('c_Rice','IND','JPN') = 3.314457178 ;
vmsb('c_Rice','IND','IND') = 1.999999995e-06 ;
vmsb('c_Rice','IND','SSA') = 2280.635498 ;
vmsb('c_Rice','IND','ROW') = 6826.615234 ;
vmsb('c_Rice','SSA','USA') = 9.885356903 ;
vmsb('c_Rice','SSA','EU_28') = 29.03378677 ;
vmsb('c_Rice','SSA','CHN') = 6.793174267 ;
vmsb('c_Rice','SSA','JPN') = 2.133280277 ;
vmsb('c_Rice','SSA','IND') = 0.6527785063 ;
vmsb('c_Rice','SSA','SSA') = 183.9729767 ;
vmsb('c_Rice','SSA','ROW') = 30.97674942 ;
vmsb('c_Rice','ROW','USA') = 688.2305908 ;
vmsb('c_Rice','ROW','EU_28') = 1329.932861 ;
vmsb('c_Rice','ROW','CHN') = 1366.128906 ;
vmsb('c_Rice','ROW','JPN') = 404.3223877 ;
vmsb('c_Rice','ROW','IND') = 7.553721905 ;
vmsb('c_Rice','ROW','SSA') = 5460.590332 ;
vmsb('c_Rice','ROW','ROW') = 7123.154785 ;
vmsb('c_Crops','USA','USA') = 7.000000096e-06 ;
vmsb('c_Crops','USA','EU_28') = 6596.991211 ;
vmsb('c_Crops','USA','CHN') = 21191.8125 ;
vmsb('c_Crops','USA','JPN') = 8197.558594 ;
vmsb('c_Crops','USA','IND') = 1164.352295 ;
vmsb('c_Crops','USA','SSA') = 1413.319092 ;
vmsb('c_Crops','USA','ROW') = 43171.26953 ;
vmsb('c_Crops','EU_28','USA') = 1115.138306 ;
vmsb('c_Crops','EU_28','EU_28') = 80284.77344 ;
vmsb('c_Crops','EU_28','CHN') = 1099.94751 ;
vmsb('c_Crops','EU_28','JPN') = 329.5114441 ;
vmsb('c_Crops','EU_28','IND') = 126.8069305 ;
vmsb('c_Crops','EU_28','SSA') = 2110.100098 ;
vmsb('c_Crops','EU_28','ROW') = 25443.76367 ;
vmsb('c_Crops','CHN','USA') = 868.7768555 ;
vmsb('c_Crops','CHN','EU_28') = 1684.885254 ;
vmsb('c_Crops','CHN','CHN') = 7.000000096e-06 ;
vmsb('c_Crops','CHN','JPN') = 1613.196045 ;
vmsb('c_Crops','CHN','IND') = 410.4449158 ;
vmsb('c_Crops','CHN','SSA') = 141.7923889 ;
vmsb('c_Crops','CHN','ROW') = 11099.53223 ;
vmsb('c_Crops','JPN','USA') = 27.01349449 ;
vmsb('c_Crops','JPN','EU_28') = 36.41366959 ;
vmsb('c_Crops','JPN','CHN') = 111.8038864 ;
vmsb('c_Crops','JPN','JPN') = 7.000000096e-06 ;
vmsb('c_Crops','JPN','IND') = 1.144795775 ;
vmsb('c_Crops','JPN','SSA') = 4.41443634 ;
vmsb('c_Crops','JPN','ROW') = 300.7377319 ;
vmsb('c_Crops','IND','USA') = 817.5070801 ;
vmsb('c_Crops','IND','EU_28') = 1505.044922 ;
vmsb('c_Crops','IND','CHN') = 1725.529541 ;
vmsb('c_Crops','IND','JPN') = 153.1920013 ;
vmsb('c_Crops','IND','IND') = 7.000000096e-06 ;
vmsb('c_Crops','IND','SSA') = 239.0743408 ;
vmsb('c_Crops','IND','ROW') = 9468.246094 ;
vmsb('c_Crops','SSA','USA') = 1591.25061 ;
vmsb('c_Crops','SSA','EU_28') = 9619.868164 ;
vmsb('c_Crops','SSA','CHN') = 2019.924927 ;
vmsb('c_Crops','SSA','JPN') = 661.046875 ;
vmsb('c_Crops','SSA','IND') = 2079.709473 ;
vmsb('c_Crops','SSA','SSA') = 3425.290771 ;
vmsb('c_Crops','SSA','ROW') = 9817.292969 ;
vmsb('c_Crops','ROW','USA') = 31258.50195 ;
vmsb('c_Crops','ROW','EU_28') = 39856.5 ;
vmsb('c_Crops','ROW','CHN') = 42508.32422 ;
vmsb('c_Crops','ROW','JPN') = 9703.388672 ;
vmsb('c_Crops','ROW','IND') = 5229.871582 ;
vmsb('c_Crops','ROW','SSA') = 4217.630859 ;
vmsb('c_Crops','ROW','ROW') = 97766.35156 ;
vmsb('c_Livestock','USA','USA') = 3.99999999e-06 ;
vmsb('c_Livestock','USA','EU_28') = 598.994873 ;
vmsb('c_Livestock','USA','CHN') = 1905.231079 ;
vmsb('c_Livestock','USA','JPN') = 127.7365723 ;
vmsb('c_Livestock','USA','IND') = 18.46368599 ;
vmsb('c_Livestock','USA','SSA') = 26.7509594 ;
vmsb('c_Livestock','USA','ROW') = 2828.435059 ;
vmsb('c_Livestock','EU_28','USA') = 607.2352905 ;
vmsb('c_Livestock','EU_28','EU_28') = 19812.14453 ;
vmsb('c_Livestock','EU_28','CHN') = 2770.976074 ;
vmsb('c_Livestock','EU_28','JPN') = 163.524765 ;
vmsb('c_Livestock','EU_28','IND') = 47.3822937 ;
vmsb('c_Livestock','EU_28','SSA') = 202.2768555 ;
vmsb('c_Livestock','EU_28','ROW') = 4986.648926 ;
vmsb('c_Livestock','CHN','USA') = 525.2461548 ;
vmsb('c_Livestock','CHN','EU_28') = 1690.71228 ;
vmsb('c_Livestock','CHN','CHN') = 3.99999999e-06 ;
vmsb('c_Livestock','CHN','JPN') = 590.9282837 ;
vmsb('c_Livestock','CHN','IND') = 399.510437 ;
vmsb('c_Livestock','CHN','SSA') = 140.9071655 ;
vmsb('c_Livestock','CHN','ROW') = 3125.147217 ;
vmsb('c_Livestock','JPN','USA') = 5.133457661 ;
vmsb('c_Livestock','JPN','EU_28') = 21.62586212 ;
vmsb('c_Livestock','JPN','CHN') = 37.41504288 ;
vmsb('c_Livestock','JPN','JPN') = 3.99999999e-06 ;
vmsb('c_Livestock','JPN','IND') = 0.0284327548 ;
vmsb('c_Livestock','JPN','SSA') = 0.2932221293 ;
vmsb('c_Livestock','JPN','ROW') = 244.427536 ;
vmsb('c_Livestock','IND','USA') = 133.5888977 ;
vmsb('c_Livestock','IND','EU_28') = 190.3246002 ;
vmsb('c_Livestock','IND','CHN') = 38.27829742 ;
vmsb('c_Livestock','IND','JPN') = 30.70184708 ;
vmsb('c_Livestock','IND','IND') = 3.99999999e-06 ;
vmsb('c_Livestock','IND','SSA') = 13.91613007 ;
vmsb('c_Livestock','IND','ROW') = 277.0642395 ;
vmsb('c_Livestock','SSA','USA') = 45.4557991 ;
vmsb('c_Livestock','SSA','EU_28') = 305.8518677 ;
vmsb('c_Livestock','SSA','CHN') = 397.443634 ;
vmsb('c_Livestock','SSA','JPN') = 17.69862175 ;
vmsb('c_Livestock','SSA','IND') = 32.73574448 ;
vmsb('c_Livestock','SSA','SSA') = 643.4002686 ;
vmsb('c_Livestock','SSA','ROW') = 1328.892822 ;
vmsb('c_Livestock','ROW','USA') = 4658.497559 ;
vmsb('c_Livestock','ROW','EU_28') = 3116.511719 ;
vmsb('c_Livestock','ROW','CHN') = 5381.192871 ;
vmsb('c_Livestock','ROW','JPN') = 572.8428345 ;
vmsb('c_Livestock','ROW','IND') = 385.136322 ;
vmsb('c_Livestock','ROW','SSA') = 163.7915497 ;
vmsb('c_Livestock','ROW','ROW') = 9750.260742 ;
vmsb('c_FoodProc','USA','USA') = 7.000000096e-06 ;
vmsb('c_FoodProc','USA','EU_28') = 8483.301758 ;
vmsb('c_FoodProc','USA','CHN') = 6557.248535 ;
vmsb('c_FoodProc','USA','JPN') = 9516.508789 ;
vmsb('c_FoodProc','USA','IND') = 228.6012726 ;
vmsb('c_FoodProc','USA','SSA') = 1409.444214 ;
vmsb('c_FoodProc','USA','ROW') = 62692.72656 ;
vmsb('c_FoodProc','EU_28','USA') = 21843.99609 ;
vmsb('c_FoodProc','EU_28','EU_28') = 305711.9062 ;
vmsb('c_FoodProc','EU_28','CHN') = 9658.466797 ;
vmsb('c_FoodProc','EU_28','JPN') = 8400.651367 ;
vmsb('c_FoodProc','EU_28','IND') = 962.8474731 ;
vmsb('c_FoodProc','EU_28','SSA') = 12261.19043 ;
vmsb('c_FoodProc','EU_28','ROW') = 92036.33594 ;
vmsb('c_FoodProc','CHN','USA') = 6282.48877 ;
vmsb('c_FoodProc','CHN','EU_28') = 6950.744629 ;
vmsb('c_FoodProc','CHN','CHN') = 7.000000096e-06 ;
vmsb('c_FoodProc','CHN','JPN') = 8531.582031 ;
vmsb('c_FoodProc','CHN','IND') = 211.5158081 ;
vmsb('c_FoodProc','CHN','SSA') = 2157.008789 ;
vmsb('c_FoodProc','CHN','ROW') = 24773.26758 ;
vmsb('c_FoodProc','JPN','USA') = 779.9035645 ;
vmsb('c_FoodProc','JPN','EU_28') = 314.9717102 ;
vmsb('c_FoodProc','JPN','CHN') = 516.1759644 ;
vmsb('c_FoodProc','JPN','JPN') = 7.000000096e-06 ;
vmsb('c_FoodProc','JPN','IND') = 9.544591904 ;
vmsb('c_FoodProc','JPN','SSA') = 31.96249008 ;
vmsb('c_FoodProc','JPN','ROW') = 3211.76709 ;
vmsb('c_FoodProc','IND','USA') = 3508.135254 ;
vmsb('c_FoodProc','IND','EU_28') = 2801.936035 ;
vmsb('c_FoodProc','IND','CHN') = 640.067749 ;
vmsb('c_FoodProc','IND','JPN') = 738.7127075 ;
vmsb('c_FoodProc','IND','IND') = 7.000000096e-06 ;
vmsb('c_FoodProc','IND','SSA') = 1618.043823 ;
vmsb('c_FoodProc','IND','ROW') = 14337.87109 ;
vmsb('c_FoodProc','SSA','USA') = 896.7606201 ;
vmsb('c_FoodProc','SSA','EU_28') = 8013.88623 ;
vmsb('c_FoodProc','SSA','CHN') = 1094.281006 ;
vmsb('c_FoodProc','SSA','JPN') = 385.1679688 ;
vmsb('c_FoodProc','SSA','IND') = 74.5951004 ;
vmsb('c_FoodProc','SSA','SSA') = 8960.696289 ;
vmsb('c_FoodProc','SSA','ROW') = 3494.411133 ;
vmsb('c_FoodProc','ROW','USA') = 63327.51562 ;
vmsb('c_FoodProc','ROW','EU_28') = 74042.67969 ;
vmsb('c_FoodProc','ROW','CHN') = 33260.10547 ;
vmsb('c_FoodProc','ROW','JPN') = 26574.64062 ;
vmsb('c_FoodProc','ROW','IND') = 17975.73633 ;
vmsb('c_FoodProc','ROW','SSA') = 16980.39062 ;
vmsb('c_FoodProc','ROW','ROW') = 210384.4062 ;
vmsb('c_Energy','USA','USA') = 6.000000212e-06 ;
vmsb('c_Energy','USA','EU_28') = 35046.97656 ;
vmsb('c_Energy','USA','CHN') = 3134.261963 ;
vmsb('c_Energy','USA','JPN') = 4777.025879 ;
vmsb('c_Energy','USA','IND') = 1514.287842 ;
vmsb('c_Energy','USA','SSA') = 5578.175781 ;
vmsb('c_Energy','USA','ROW') = 130973.0156 ;
vmsb('c_Energy','EU_28','USA') = 13077.24414 ;
vmsb('c_Energy','EU_28','EU_28') = 159004.1094 ;
vmsb('c_Energy','EU_28','CHN') = 1345.906982 ;
vmsb('c_Energy','EU_28','JPN') = 268.7884216 ;
vmsb('c_Energy','EU_28','IND') = 425.9338989 ;
vmsb('c_Energy','EU_28','SSA') = 9713.31543 ;
vmsb('c_Energy','EU_28','ROW') = 57130.65234 ;
vmsb('c_Energy','CHN','USA') = 817.5289307 ;
vmsb('c_Energy','CHN','EU_28') = 2803.141357 ;
vmsb('c_Energy','CHN','CHN') = 6.000000212e-06 ;
vmsb('c_Energy','CHN','JPN') = 1968.367554 ;
vmsb('c_Energy','CHN','IND') = 1470.486694 ;
vmsb('c_Energy','CHN','SSA') = 1704.871826 ;
vmsb('c_Energy','CHN','ROW') = 34759.38281 ;
vmsb('c_Energy','JPN','USA') = 511.4538879 ;
vmsb('c_Energy','JPN','EU_28') = 172.7268982 ;
vmsb('c_Energy','JPN','CHN') = 1798.652954 ;
vmsb('c_Energy','JPN','JPN') = 6.000000212e-06 ;
vmsb('c_Energy','JPN','IND') = 221.5034485 ;
vmsb('c_Energy','JPN','SSA') = 55.96670532 ;
vmsb('c_Energy','JPN','ROW') = 11783.99805 ;
vmsb('c_Energy','IND','USA') = 4923.98584 ;
vmsb('c_Energy','IND','EU_28') = 4540.691406 ;
vmsb('c_Energy','IND','CHN') = 573.2394409 ;
vmsb('c_Energy','IND','JPN') = 3263.707275 ;
vmsb('c_Energy','IND','IND') = 6.000000212e-06 ;
vmsb('c_Energy','IND','SSA') = 8708.753906 ;
vmsb('c_Energy','IND','ROW') = 28001.81445 ;
vmsb('c_Energy','SSA','USA') = 15308.74805 ;
vmsb('c_Energy','SSA','EU_28') = 60601.34766 ;
vmsb('c_Energy','SSA','CHN') = 43296.90234 ;
vmsb('c_Energy','SSA','JPN') = 5846.182129 ;
vmsb('c_Energy','SSA','IND') = 29178.39453 ;
vmsb('c_Energy','SSA','SSA') = 19417.70312 ;
vmsb('c_Energy','SSA','ROW') = 41091.04297 ;
vmsb('c_Energy','ROW','USA') = 315282.8438 ;
vmsb('c_Energy','ROW','EU_28') = 533336.4375 ;
vmsb('c_Energy','ROW','CHN') = 240762.8125 ;
vmsb('c_Energy','ROW','JPN') = 229252.7969 ;
vmsb('c_Energy','ROW','IND') = 146528.5469 ;
vmsb('c_Energy','ROW','SSA') = 22846.41992 ;
vmsb('c_Energy','ROW','ROW') = 670839.3125 ;
vmsb('c_Textiles','USA','USA') = 3.000000106e-06 ;
vmsb('c_Textiles','USA','EU_28') = 3695.577148 ;
vmsb('c_Textiles','USA','CHN') = 2274.070801 ;
vmsb('c_Textiles','USA','JPN') = 816.2523193 ;
vmsb('c_Textiles','USA','IND') = 249.9378815 ;
vmsb('c_Textiles','USA','SSA') = 464.1887512 ;
vmsb('c_Textiles','USA','ROW') = 18524.58594 ;
vmsb('c_Textiles','EU_28','USA') = 11266.53223 ;
vmsb('c_Textiles','EU_28','EU_28') = 180441.9375 ;
vmsb('c_Textiles','EU_28','CHN') = 7696.155762 ;
vmsb('c_Textiles','EU_28','JPN') = 4927.611816 ;
vmsb('c_Textiles','EU_28','IND') = 737.2331543 ;
vmsb('c_Textiles','EU_28','SSA') = 3281.337402 ;
vmsb('c_Textiles','EU_28','ROW') = 60548.01172 ;
vmsb('c_Textiles','CHN','USA') = 84482.96875 ;
vmsb('c_Textiles','CHN','EU_28') = 92498.04688 ;
vmsb('c_Textiles','CHN','CHN') = 3.000000106e-06 ;
vmsb('c_Textiles','CHN','JPN') = 37679.52734 ;
vmsb('c_Textiles','CHN','IND') = 5394.223145 ;
vmsb('c_Textiles','CHN','SSA') = 22064.67188 ;
vmsb('c_Textiles','CHN','ROW') = 197723.7188 ;
vmsb('c_Textiles','JPN','USA') = 785.5582886 ;
vmsb('c_Textiles','JPN','EU_28') = 1007.107056 ;
vmsb('c_Textiles','JPN','CHN') = 4866.538574 ;
vmsb('c_Textiles','JPN','JPN') = 3.000000106e-06 ;
vmsb('c_Textiles','JPN','IND') = 162.0087433 ;
vmsb('c_Textiles','JPN','SSA') = 272.6591797 ;
vmsb('c_Textiles','JPN','ROW') = 4069.34375 ;
vmsb('c_Textiles','IND','USA') = 9065.632812 ;
vmsb('c_Textiles','IND','EU_28') = 15793.25684 ;
vmsb('c_Textiles','IND','CHN') = 2850.512695 ;
vmsb('c_Textiles','IND','JPN') = 568.4672852 ;
vmsb('c_Textiles','IND','IND') = 3.000000106e-06 ;
vmsb('c_Textiles','IND','SSA') = 3012.733887 ;
vmsb('c_Textiles','IND','ROW') = 15438.63477 ;
vmsb('c_Textiles','SSA','USA') = 1271.032349 ;
vmsb('c_Textiles','SSA','EU_28') = 1969.008667 ;
vmsb('c_Textiles','SSA','CHN') = 359.9168091 ;
vmsb('c_Textiles','SSA','JPN') = 48.65133286 ;
vmsb('c_Textiles','SSA','IND') = 69.62471008 ;
vmsb('c_Textiles','SSA','SSA') = 2594.763428 ;
vmsb('c_Textiles','SSA','ROW') = 899.4266968 ;
vmsb('c_Textiles','ROW','USA') = 73652.61719 ;
vmsb('c_Textiles','ROW','EU_28') = 98431.10156 ;
vmsb('c_Textiles','ROW','CHN') = 24326.38672 ;
vmsb('c_Textiles','ROW','JPN') = 12457.01074 ;
vmsb('c_Textiles','ROW','IND') = 2435.746826 ;
vmsb('c_Textiles','ROW','SSA') = 3799.525391 ;
vmsb('c_Textiles','ROW','ROW') = 94541.89062 ;
vmsb('c_Chem','USA','USA') = 3.000000106e-06 ;
vmsb('c_Chem','USA','EU_28') = 72721.22656 ;
vmsb('c_Chem','USA','CHN') = 21277.5918 ;
vmsb('c_Chem','USA','JPN') = 12616.52637 ;
vmsb('c_Chem','USA','IND') = 4319.131836 ;
vmsb('c_Chem','USA','SSA') = 2817.987549 ;
vmsb('c_Chem','USA','ROW') = 157258.6562 ;
vmsb('c_Chem','EU_28','USA') = 97708.02344 ;
vmsb('c_Chem','EU_28','EU_28') = 634334.6875 ;
vmsb('c_Chem','EU_28','CHN') = 34489.08203 ;
vmsb('c_Chem','EU_28','JPN') = 19473.63672 ;
vmsb('c_Chem','EU_28','IND') = 8512.462891 ;
vmsb('c_Chem','EU_28','SSA') = 15708.22754 ;
vmsb('c_Chem','EU_28','ROW') = 251668.0625 ;
vmsb('c_Chem','CHN','USA') = 34337.84766 ;
vmsb('c_Chem','CHN','EU_28') = 32113.04102 ;
vmsb('c_Chem','CHN','CHN') = 3.000000106e-06 ;
vmsb('c_Chem','CHN','JPN') = 14157.75488 ;
vmsb('c_Chem','CHN','IND') = 15155.44629 ;
vmsb('c_Chem','CHN','SSA') = 10452.84473 ;
vmsb('c_Chem','CHN','ROW') = 109774.0625 ;
vmsb('c_Chem','JPN','USA') = 13238.9668 ;
vmsb('c_Chem','JPN','EU_28') = 12496.19336 ;
vmsb('c_Chem','JPN','CHN') = 34022.60938 ;
vmsb('c_Chem','JPN','JPN') = 3.000000106e-06 ;
vmsb('c_Chem','JPN','IND') = 1792.580933 ;
vmsb('c_Chem','JPN','SSA') = 617.9026489 ;
vmsb('c_Chem','JPN','ROW') = 55320.64844 ;
vmsb('c_Chem','IND','USA') = 9060.397461 ;
vmsb('c_Chem','IND','EU_28') = 8867.459961 ;
vmsb('c_Chem','IND','CHN') = 2253.849854 ;
vmsb('c_Chem','IND','JPN') = 1036.635986 ;
vmsb('c_Chem','IND','IND') = 3.000000106e-06 ;
vmsb('c_Chem','IND','SSA') = 5485.02002 ;
vmsb('c_Chem','IND','ROW') = 21285.97266 ;
vmsb('c_Chem','SSA','USA') = 1280.345825 ;
vmsb('c_Chem','SSA','EU_28') = 3126.217285 ;
vmsb('c_Chem','SSA','CHN') = 611.9205933 ;
vmsb('c_Chem','SSA','JPN') = 229.6125031 ;
vmsb('c_Chem','SSA','IND') = 487.0308533 ;
vmsb('c_Chem','SSA','SSA') = 8417.542969 ;
vmsb('c_Chem','SSA','ROW') = 2539.109619 ;
vmsb('c_Chem','ROW','USA') = 104186.1562 ;
vmsb('c_Chem','ROW','EU_28') = 134312.8594 ;
vmsb('c_Chem','ROW','CHN') = 138741.5469 ;
vmsb('c_Chem','ROW','JPN') = 27255.59766 ;
vmsb('c_Chem','ROW','IND') = 27575.00977 ;
vmsb('c_Chem','ROW','SSA') = 13363.65918 ;
vmsb('c_Chem','ROW','ROW') = 282162.5938 ;
vmsb('c_Manuf','USA','USA') = 1.299999985e-05 ;
vmsb('c_Manuf','USA','EU_28') = 144281.625 ;
vmsb('c_Manuf','USA','CHN') = 101213.3203 ;
vmsb('c_Manuf','USA','JPN') = 29083.87695 ;
vmsb('c_Manuf','USA','IND') = 12857.27637 ;
vmsb('c_Manuf','USA','SSA') = 12461.68848 ;
vmsb('c_Manuf','USA','ROW') = 576269.75 ;
vmsb('c_Manuf','EU_28','USA') = 228632.2656 ;
vmsb('c_Manuf','EU_28','EU_28') = 1877813.375 ;
vmsb('c_Manuf','EU_28','CHN') = 211963.6094 ;
vmsb('c_Manuf','EU_28','JPN') = 39808.16797 ;
vmsb('c_Manuf','EU_28','IND') = 46644.76172 ;
vmsb('c_Manuf','EU_28','SSA') = 58821.99219 ;
vmsb('c_Manuf','EU_28','ROW') = 853135.9375 ;
vmsb('c_Manuf','CHN','USA') = 342644.1562 ;
vmsb('c_Manuf','CHN','EU_28') = 314840 ;
vmsb('c_Manuf','CHN','CHN') = 1.299999985e-05 ;
vmsb('c_Manuf','CHN','JPN') = 134055.8281 ;
vmsb('c_Manuf','CHN','IND') = 52016.53906 ;
vmsb('c_Manuf','CHN','SSA') = 61658.78516 ;
vmsb('c_Manuf','CHN','ROW') = 845003.1875 ;
vmsb('c_Manuf','JPN','USA') = 112965.4922 ;
vmsb('c_Manuf','JPN','EU_28') = 70265.47656 ;
vmsb('c_Manuf','JPN','CHN') = 190685.2344 ;
vmsb('c_Manuf','JPN','JPN') = 1.299999985e-05 ;
vmsb('c_Manuf','JPN','IND') = 8194.052734 ;
vmsb('c_Manuf','JPN','SSA') = 8911.548828 ;
vmsb('c_Manuf','JPN','ROW') = 294776.2188 ;
vmsb('c_Manuf','IND','USA') = 14133.87695 ;
vmsb('c_Manuf','IND','EU_28') = 22098.41016 ;
vmsb('c_Manuf','IND','CHN') = 7916.080078 ;
vmsb('c_Manuf','IND','JPN') = 1722.915161 ;
vmsb('c_Manuf','IND','IND') = 1.299999985e-05 ;
vmsb('c_Manuf','IND','SSA') = 10290.14648 ;
vmsb('c_Manuf','IND','ROW') = 67929.46875 ;
vmsb('c_Manuf','SSA','USA') = 7165.655273 ;
vmsb('c_Manuf','SSA','EU_28') = 28540.97656 ;
vmsb('c_Manuf','SSA','CHN') = 24941.39453 ;
vmsb('c_Manuf','SSA','JPN') = 5796.314453 ;
vmsb('c_Manuf','SSA','IND') = 8592.71582 ;
vmsb('c_Manuf','SSA','SSA') = 27511.97852 ;
vmsb('c_Manuf','SSA','ROW') = 42579.38672 ;
vmsb('c_Manuf','ROW','USA') = 594796.4375 ;
vmsb('c_Manuf','ROW','EU_28') = 430812.875 ;
vmsb('c_Manuf','ROW','CHN') = 593284.5 ;
vmsb('c_Manuf','ROW','JPN') = 137003.25 ;
vmsb('c_Manuf','ROW','IND') = 93289.21875 ;
vmsb('c_Manuf','ROW','SSA') = 38147.5625 ;
vmsb('c_Manuf','ROW','ROW') = 1057099.25 ;
vmsb('c_ForestFish','USA','USA') = 1.999999995e-06 ;
vmsb('c_ForestFish','USA','EU_28') = 389.5455933 ;
vmsb('c_ForestFish','USA','CHN') = 1707.62915 ;
vmsb('c_ForestFish','USA','JPN') = 571.7449951 ;
vmsb('c_ForestFish','USA','IND') = 56.56959152 ;
vmsb('c_ForestFish','USA','SSA') = 16.1236515 ;
vmsb('c_ForestFish','USA','ROW') = 1672.51001 ;
vmsb('c_ForestFish','EU_28','USA') = 291.7616577 ;
vmsb('c_ForestFish','EU_28','EU_28') = 11915.02539 ;
vmsb('c_ForestFish','EU_28','CHN') = 662.6818237 ;
vmsb('c_ForestFish','EU_28','JPN') = 111.3021622 ;
vmsb('c_ForestFish','EU_28','IND') = 56.17095184 ;
vmsb('c_ForestFish','EU_28','SSA') = 35.46099472 ;
vmsb('c_ForestFish','EU_28','ROW') = 1193.629761 ;
vmsb('c_ForestFish','CHN','USA') = 104.3842621 ;
vmsb('c_ForestFish','CHN','EU_28') = 247.3274231 ;
vmsb('c_ForestFish','CHN','CHN') = 1.999999995e-06 ;
vmsb('c_ForestFish','CHN','JPN') = 561.7894897 ;
vmsb('c_ForestFish','CHN','IND') = 34.67095184 ;
vmsb('c_ForestFish','CHN','SSA') = 11.22777081 ;
vmsb('c_ForestFish','CHN','ROW') = 1463.169922 ;
vmsb('c_ForestFish','JPN','USA') = 138.482605 ;
vmsb('c_ForestFish','JPN','EU_28') = 51.67134094 ;
vmsb('c_ForestFish','JPN','CHN') = 203.019043 ;
vmsb('c_ForestFish','JPN','JPN') = 1.999999995e-06 ;
vmsb('c_ForestFish','JPN','IND') = 6.394645214 ;
vmsb('c_ForestFish','JPN','SSA') = 0.386095494 ;
vmsb('c_ForestFish','JPN','ROW') = 623.7888794 ;
vmsb('c_ForestFish','IND','USA') = 69.41394043 ;
vmsb('c_ForestFish','IND','EU_28') = 309.8995667 ;
vmsb('c_ForestFish','IND','CHN') = 66.35421753 ;
vmsb('c_ForestFish','IND','JPN') = 11.22603893 ;
vmsb('c_ForestFish','IND','IND') = 1.999999995e-06 ;
vmsb('c_ForestFish','IND','SSA') = 7.980620384 ;
vmsb('c_ForestFish','IND','ROW') = 425.3339539 ;
vmsb('c_ForestFish','SSA','USA') = 88.72267151 ;
vmsb('c_ForestFish','SSA','EU_28') = 551.710022 ;
vmsb('c_ForestFish','SSA','CHN') = 1801.550293 ;
vmsb('c_ForestFish','SSA','JPN') = 32.12345505 ;
vmsb('c_ForestFish','SSA','IND') = 173.148468 ;
vmsb('c_ForestFish','SSA','SSA') = 126.8673401 ;
vmsb('c_ForestFish','SSA','ROW') = 503.9130859 ;
vmsb('c_ForestFish','ROW','USA') = 2529.812744 ;
vmsb('c_ForestFish','ROW','EU_28') = 6957.035645 ;
vmsb('c_ForestFish','ROW','CHN') = 9425.979492 ;
vmsb('c_ForestFish','ROW','JPN') = 2293.57666 ;
vmsb('c_ForestFish','ROW','IND') = 2395.635254 ;
vmsb('c_ForestFish','ROW','SSA') = 130.8601227 ;
vmsb('c_ForestFish','ROW','ROW') = 7470.25 ;
vmsb('c_Svces','USA','USA') = 1.800000064e-05 ;
vmsb('c_Svces','USA','EU_28') = 220246.625 ;
vmsb('c_Svces','USA','CHN') = 37329.23828 ;
vmsb('c_Svces','USA','JPN') = 28677.22656 ;
vmsb('c_Svces','USA','IND') = 8458.71582 ;
vmsb('c_Svces','USA','SSA') = 14790.28125 ;
vmsb('c_Svces','USA','ROW') = 201464.1094 ;
vmsb('c_Svces','EU_28','USA') = 177800.3281 ;
vmsb('c_Svces','EU_28','EU_28') = 725869.1875 ;
vmsb('c_Svces','EU_28','CHN') = 109730.6484 ;
vmsb('c_Svces','EU_28','JPN') = 50012.36328 ;
vmsb('c_Svces','EU_28','IND') = 21207.52734 ;
vmsb('c_Svces','EU_28','SSA') = 37762.45312 ;
vmsb('c_Svces','EU_28','ROW') = 485420.25 ;
vmsb('c_Svces','CHN','USA') = 18553.93945 ;
vmsb('c_Svces','CHN','EU_28') = 56274.5625 ;
vmsb('c_Svces','CHN','CHN') = 1.800000064e-05 ;
vmsb('c_Svces','CHN','JPN') = 8624.165039 ;
vmsb('c_Svces','CHN','IND') = 1598.656372 ;
vmsb('c_Svces','CHN','SSA') = 3953.735596 ;
vmsb('c_Svces','CHN','ROW') = 57943.45703 ;
vmsb('c_Svces','JPN','USA') = 11268.49902 ;
vmsb('c_Svces','JPN','EU_28') = 29512.21094 ;
vmsb('c_Svces','JPN','CHN') = 13282.00684 ;
vmsb('c_Svces','JPN','JPN') = 1.800000064e-05 ;
vmsb('c_Svces','JPN','IND') = 851.380127 ;
vmsb('c_Svces','JPN','SSA') = 2480.175537 ;
vmsb('c_Svces','JPN','ROW') = 32489.72461 ;
vmsb('c_Svces','IND','USA') = 17842.03125 ;
vmsb('c_Svces','IND','EU_28') = 51619.51172 ;
vmsb('c_Svces','IND','CHN') = 10841.42871 ;
vmsb('c_Svces','IND','JPN') = 3488.10791 ;
vmsb('c_Svces','IND','IND') = 1.800000064e-05 ;
vmsb('c_Svces','IND','SSA') = 3180.220459 ;
vmsb('c_Svces','IND','ROW') = 40507.91797 ;
vmsb('c_Svces','SSA','USA') = 6320.007812 ;
vmsb('c_Svces','SSA','EU_28') = 14414.25684 ;
vmsb('c_Svces','SSA','CHN') = 4071.119873 ;
vmsb('c_Svces','SSA','JPN') = 1341.14209 ;
vmsb('c_Svces','SSA','IND') = 447.0814819 ;
vmsb('c_Svces','SSA','SSA') = 857.2566528 ;
vmsb('c_Svces','SSA','ROW') = 14414.87695 ;
vmsb('c_Svces','ROW','USA') = 171300.1719 ;
vmsb('c_Svces','ROW','EU_28') = 431258.3438 ;
vmsb('c_Svces','ROW','CHN') = 125248.3828 ;
vmsb('c_Svces','ROW','JPN') = 49314.35938 ;
vmsb('c_Svces','ROW','IND') = 16684.86719 ;
vmsb('c_Svces','ROW','SSA') = 26161.7168 ;
vmsb('c_Svces','ROW','ROW') = 369804.9688 ;

* vtwr data (404 cells)
vtwr('c_Svces','c_Rice','USA','EU_28') = 3.173203468 ;
vtwr('c_Svces','c_Rice','USA','CHN') = 0.02334868535 ;
vtwr('c_Svces','c_Rice','USA','JPN') = 21.87004471 ;
vtwr('c_Svces','c_Rice','USA','IND') = 0.01947216131 ;
vtwr('c_Svces','c_Rice','USA','SSA') = 4.425842762 ;
vtwr('c_Svces','c_Rice','USA','ROW') = 107.874382 ;
vtwr('c_Svces','c_Rice','EU_28','USA') = 1.799667716 ;
vtwr('c_Svces','c_Rice','EU_28','EU_28') = 62.22755432 ;
vtwr('c_Svces','c_Rice','EU_28','CHN') = 0.0134056313 ;
vtwr('c_Svces','c_Rice','EU_28','JPN') = 0.02985587716 ;
vtwr('c_Svces','c_Rice','EU_28','IND') = 0.09576236457 ;
vtwr('c_Svces','c_Rice','EU_28','SSA') = 0.6385146976 ;
vtwr('c_Svces','c_Rice','EU_28','ROW') = 18.10985184 ;
vtwr('c_Svces','c_Rice','CHN','USA') = 0.3840994835 ;
vtwr('c_Svces','c_Rice','CHN','EU_28') = 0.05037326738 ;
vtwr('c_Svces','c_Rice','CHN','JPN') = 0.05762804672 ;
vtwr('c_Svces','c_Rice','CHN','SSA') = 3.421091318 ;
vtwr('c_Svces','c_Rice','CHN','ROW') = 30.00257111 ;
vtwr('c_Svces','c_Rice','JPN','USA') = 0.03665375337 ;
vtwr('c_Svces','c_Rice','JPN','EU_28') = 0.1177974492 ;
vtwr('c_Svces','c_Rice','JPN','CHN') = 0.0385719724 ;
vtwr('c_Svces','c_Rice','JPN','IND') = 0.001258999691 ;
vtwr('c_Svces','c_Rice','JPN','SSA') = 0.9686328173 ;
vtwr('c_Svces','c_Rice','JPN','ROW') = 1.026190877 ;
vtwr('c_Svces','c_Rice','IND','USA') = 15.73259449 ;
vtwr('c_Svces','c_Rice','IND','EU_28') = 37.465065 ;
vtwr('c_Svces','c_Rice','IND','CHN') = 0.0001730002259 ;
vtwr('c_Svces','c_Rice','IND','JPN') = 0.03896300122 ;
vtwr('c_Svces','c_Rice','IND','SSA') = 178.0122223 ;
vtwr('c_Svces','c_Rice','IND','ROW') = 511.5391541 ;
vtwr('c_Svces','c_Rice','SSA','USA') = 0.1385032237 ;
vtwr('c_Svces','c_Rice','SSA','EU_28') = 0.01751369238 ;
vtwr('c_Svces','c_Rice','SSA','CHN') = 0.0008064182475 ;
vtwr('c_Svces','c_Rice','SSA','JPN') = 0.0003580713528 ;
vtwr('c_Svces','c_Rice','SSA','IND') = 0.0001591192704 ;
vtwr('c_Svces','c_Rice','SSA','SSA') = 15.37707043 ;
vtwr('c_Svces','c_Rice','SSA','ROW') = 0.03158740699 ;
vtwr('c_Svces','c_Rice','ROW','USA') = 50.9661026 ;
vtwr('c_Svces','c_Rice','ROW','EU_28') = 81.58457184 ;
vtwr('c_Svces','c_Rice','ROW','CHN') = 109.5896835 ;
vtwr('c_Svces','c_Rice','ROW','JPN') = 15.36845207 ;
vtwr('c_Svces','c_Rice','ROW','IND') = 0.09577444941 ;
vtwr('c_Svces','c_Rice','ROW','SSA') = 398.4227295 ;
vtwr('c_Svces','c_Rice','ROW','ROW') = 535.7422485 ;
vtwr('c_Svces','c_Crops','USA','EU_28') = 348.145874 ;
vtwr('c_Svces','c_Crops','USA','CHN') = 1621.31604 ;
vtwr('c_Svces','c_Crops','USA','JPN') = 690.6715698 ;
vtwr('c_Svces','c_Crops','USA','IND') = 38.56739807 ;
vtwr('c_Svces','c_Crops','USA','SSA') = 149.3713837 ;
vtwr('c_Svces','c_Crops','USA','ROW') = 2598.612549 ;
vtwr('c_Svces','c_Crops','EU_28','USA') = 91.46298981 ;
vtwr('c_Svces','c_Crops','EU_28','EU_28') = 7089.599609 ;
vtwr('c_Svces','c_Crops','EU_28','CHN') = 72.061203 ;
vtwr('c_Svces','c_Crops','EU_28','JPN') = 26.83016777 ;
vtwr('c_Svces','c_Crops','EU_28','IND') = 7.227033138 ;
vtwr('c_Svces','c_Crops','EU_28','SSA') = 212.5785065 ;
vtwr('c_Svces','c_Crops','EU_28','ROW') = 2453.583984 ;
vtwr('c_Svces','c_Crops','CHN','USA') = 62.57184601 ;
vtwr('c_Svces','c_Crops','CHN','EU_28') = 95.02249908 ;
vtwr('c_Svces','c_Crops','CHN','JPN') = 166.1573029 ;
vtwr('c_Svces','c_Crops','CHN','IND') = 26.09024048 ;
vtwr('c_Svces','c_Crops','CHN','SSA') = 10.0918932 ;
vtwr('c_Svces','c_Crops','CHN','ROW') = 1204.392212 ;
vtwr('c_Svces','c_Crops','JPN','USA') = 2.773814678 ;
vtwr('c_Svces','c_Crops','JPN','EU_28') = 2.135639191 ;
vtwr('c_Svces','c_Crops','JPN','CHN') = 5.030049324 ;
vtwr('c_Svces','c_Crops','JPN','IND') = 0.03250111639 ;
vtwr('c_Svces','c_Crops','JPN','SSA') = 0.3903120458 ;
vtwr('c_Svces','c_Crops','JPN','ROW') = 29.24921799 ;
vtwr('c_Svces','c_Crops','IND','USA') = 39.63348389 ;
vtwr('c_Svces','c_Crops','IND','EU_28') = 83.36369324 ;
vtwr('c_Svces','c_Crops','IND','CHN') = 103.1272278 ;
vtwr('c_Svces','c_Crops','IND','JPN') = 5.814826488 ;
vtwr('c_Svces','c_Crops','IND','SSA') = 18.85334587 ;
vtwr('c_Svces','c_Crops','IND','ROW') = 637.2366943 ;
vtwr('c_Svces','c_Crops','SSA','USA') = 53.2894516 ;
vtwr('c_Svces','c_Crops','SSA','EU_28') = 799.286438 ;
vtwr('c_Svces','c_Crops','SSA','CHN') = 116.535759 ;
vtwr('c_Svces','c_Crops','SSA','JPN') = 35.60496902 ;
vtwr('c_Svces','c_Crops','SSA','IND') = 68.65193939 ;
vtwr('c_Svces','c_Crops','SSA','SSA') = 431.7041016 ;
vtwr('c_Svces','c_Crops','SSA','ROW') = 563.0927734 ;
vtwr('c_Svces','c_Crops','ROW','USA') = 2128.502441 ;
vtwr('c_Svces','c_Crops','ROW','EU_28') = 3474.968262 ;
vtwr('c_Svces','c_Crops','ROW','CHN') = 3683.576172 ;
vtwr('c_Svces','c_Crops','ROW','JPN') = 903.0100098 ;
vtwr('c_Svces','c_Crops','ROW','IND') = 232.7106018 ;
vtwr('c_Svces','c_Crops','ROW','SSA') = 405.875885 ;
vtwr('c_Svces','c_Crops','ROW','ROW') = 8457.774414 ;
vtwr('c_Svces','c_Livestock','USA','EU_28') = 29.64237022 ;
vtwr('c_Svces','c_Livestock','USA','CHN') = 97.1329422 ;
vtwr('c_Svces','c_Livestock','USA','JPN') = 6.249816418 ;
vtwr('c_Svces','c_Livestock','USA','IND') = 0.5749809742 ;
vtwr('c_Svces','c_Livestock','USA','SSA') = 7.093366623 ;
vtwr('c_Svces','c_Livestock','USA','ROW') = 214.2910309 ;
vtwr('c_Svces','c_Livestock','EU_28','USA') = 21.79710388 ;
vtwr('c_Svces','c_Livestock','EU_28','EU_28') = 2140.691895 ;
vtwr('c_Svces','c_Livestock','EU_28','CHN') = 90.49420166 ;
vtwr('c_Svces','c_Livestock','EU_28','JPN') = 8.410279274 ;
vtwr('c_Svces','c_Livestock','EU_28','IND') = 2.212347746 ;
vtwr('c_Svces','c_Livestock','EU_28','SSA') = 28.779562 ;
vtwr('c_Svces','c_Livestock','EU_28','ROW') = 928.3144531 ;
vtwr('c_Svces','c_Livestock','CHN','USA') = 20.64308357 ;
vtwr('c_Svces','c_Livestock','CHN','EU_28') = 46.37006378 ;
vtwr('c_Svces','c_Livestock','CHN','JPN') = 19.51800728 ;
vtwr('c_Svces','c_Livestock','CHN','IND') = 14.87409496 ;
vtwr('c_Svces','c_Livestock','CHN','SSA') = 3.746931791 ;
vtwr('c_Svces','c_Livestock','CHN','ROW') = 328.523468 ;
vtwr('c_Svces','c_Livestock','JPN','USA') = 0.1839814633 ;
vtwr('c_Svces','c_Livestock','JPN','EU_28') = 1.036694169 ;
vtwr('c_Svces','c_Livestock','JPN','CHN') = 1.507434011 ;
vtwr('c_Svces','c_Livestock','JPN','IND') = 0.0004990049638 ;
vtwr('c_Svces','c_Livestock','JPN','SSA') = 0.00734365778 ;
vtwr('c_Svces','c_Livestock','JPN','ROW') = 11.64311695 ;
vtwr('c_Svces','c_Livestock','IND','USA') = 4.476236343 ;
vtwr('c_Svces','c_Livestock','IND','EU_28') = 5.874399185 ;
vtwr('c_Svces','c_Livestock','IND','CHN') = 0.4215247333 ;
vtwr('c_Svces','c_Livestock','IND','JPN') = 2.099602461 ;
vtwr('c_Svces','c_Livestock','IND','SSA') = 0.7074969411 ;
vtwr('c_Svces','c_Livestock','IND','ROW') = 10.46956158 ;
vtwr('c_Svces','c_Livestock','SSA','USA') = 1.52082932 ;
vtwr('c_Svces','c_Livestock','SSA','EU_28') = 10.35342121 ;
vtwr('c_Svces','c_Livestock','SSA','CHN') = 12.65088367 ;
vtwr('c_Svces','c_Livestock','SSA','JPN') = 0.5348898172 ;
vtwr('c_Svces','c_Livestock','SSA','IND') = 1.065777063 ;
vtwr('c_Svces','c_Livestock','SSA','SSA') = 247.1155243 ;
vtwr('c_Svces','c_Livestock','SSA','ROW') = 119.894722 ;
vtwr('c_Svces','c_Livestock','ROW','USA') = 54.15855789 ;
vtwr('c_Svces','c_Livestock','ROW','EU_28') = 92.60288239 ;
vtwr('c_Svces','c_Livestock','ROW','CHN') = 499.5652161 ;
vtwr('c_Svces','c_Livestock','ROW','JPN') = 34.46279526 ;
vtwr('c_Svces','c_Livestock','ROW','IND') = 11.06287003 ;
vtwr('c_Svces','c_Livestock','ROW','SSA') = 17.42318344 ;
vtwr('c_Svces','c_Livestock','ROW','ROW') = 2379.010742 ;
vtwr('c_Svces','c_FoodProc','USA','EU_28') = 385.8103333 ;
vtwr('c_Svces','c_FoodProc','USA','CHN') = 336.9529724 ;
vtwr('c_Svces','c_FoodProc','USA','JPN') = 357.1488342 ;
vtwr('c_Svces','c_FoodProc','USA','IND') = 6.755438328 ;
vtwr('c_Svces','c_FoodProc','USA','SSA') = 55.0185051 ;
vtwr('c_Svces','c_FoodProc','USA','ROW') = 2143.108398 ;
vtwr('c_Svces','c_FoodProc','EU_28','USA') = 1090.935547 ;
vtwr('c_Svces','c_FoodProc','EU_28','EU_28') = 10195.44727 ;
vtwr('c_Svces','c_FoodProc','EU_28','CHN') = 391.2780762 ;
vtwr('c_Svces','c_FoodProc','EU_28','JPN') = 335.2751465 ;
vtwr('c_Svces','c_FoodProc','EU_28','IND') = 22.84206581 ;
vtwr('c_Svces','c_FoodProc','EU_28','SSA') = 637.4053345 ;
vtwr('c_Svces','c_FoodProc','EU_28','ROW') = 3928.9375 ;
vtwr('c_Svces','c_FoodProc','CHN','USA') = 367.0761108 ;
vtwr('c_Svces','c_FoodProc','CHN','EU_28') = 315.1208801 ;
vtwr('c_Svces','c_FoodProc','CHN','JPN') = 420.7883606 ;
vtwr('c_Svces','c_FoodProc','CHN','IND') = 8.758940697 ;
vtwr('c_Svces','c_FoodProc','CHN','SSA') = 105.4612961 ;
vtwr('c_Svces','c_FoodProc','CHN','ROW') = 1309.839355 ;
vtwr('c_Svces','c_FoodProc','JPN','USA') = 43.96182251 ;
vtwr('c_Svces','c_FoodProc','JPN','EU_28') = 13.40040779 ;
vtwr('c_Svces','c_FoodProc','JPN','CHN') = 19.74318886 ;
vtwr('c_Svces','c_FoodProc','JPN','IND') = 0.2977441847 ;
vtwr('c_Svces','c_FoodProc','JPN','SSA') = 1.028825641 ;
vtwr('c_Svces','c_FoodProc','JPN','ROW') = 149.5274963 ;
vtwr('c_Svces','c_FoodProc','IND','USA') = 121.1064148 ;
vtwr('c_Svces','c_FoodProc','IND','EU_28') = 122.1150131 ;
vtwr('c_Svces','c_FoodProc','IND','CHN') = 30.68608475 ;
vtwr('c_Svces','c_FoodProc','IND','JPN') = 31.96108437 ;
vtwr('c_Svces','c_FoodProc','IND','SSA') = 74.5552063 ;
vtwr('c_Svces','c_FoodProc','IND','ROW') = 568.4151611 ;
vtwr('c_Svces','c_FoodProc','SSA','USA') = 32.74625778 ;
vtwr('c_Svces','c_FoodProc','SSA','EU_28') = 327.5534668 ;
vtwr('c_Svces','c_FoodProc','SSA','CHN') = 30.14926147 ;
vtwr('c_Svces','c_FoodProc','SSA','JPN') = 17.46401596 ;
vtwr('c_Svces','c_FoodProc','SSA','IND') = 2.581039906 ;
vtwr('c_Svces','c_FoodProc','SSA','SSA') = 477.3146362 ;
vtwr('c_Svces','c_FoodProc','SSA','ROW') = 128.4830017 ;
vtwr('c_Svces','c_FoodProc','ROW','USA') = 2200.595703 ;
vtwr('c_Svces','c_FoodProc','ROW','EU_28') = 3297.768066 ;
vtwr('c_Svces','c_FoodProc','ROW','CHN') = 1582.744751 ;
vtwr('c_Svces','c_FoodProc','ROW','JPN') = 1045.237549 ;
vtwr('c_Svces','c_FoodProc','ROW','IND') = 647.4799805 ;
vtwr('c_Svces','c_FoodProc','ROW','SSA') = 786.6742554 ;
vtwr('c_Svces','c_FoodProc','ROW','ROW') = 10319.61523 ;
vtwr('c_Svces','c_Energy','USA','EU_28') = 1466.955933 ;
vtwr('c_Svces','c_Energy','USA','CHN') = 161.2649689 ;
vtwr('c_Svces','c_Energy','USA','JPN') = 240.6561432 ;
vtwr('c_Svces','c_Energy','USA','IND') = 107.2183533 ;
vtwr('c_Svces','c_Energy','USA','SSA') = 222.0001221 ;
vtwr('c_Svces','c_Energy','USA','ROW') = 6647.882812 ;
vtwr('c_Svces','c_Energy','EU_28','USA') = 454.6792908 ;
vtwr('c_Svces','c_Energy','EU_28','EU_28') = 5205.282227 ;
vtwr('c_Svces','c_Energy','EU_28','CHN') = 30.79911613 ;
vtwr('c_Svces','c_Energy','EU_28','JPN') = 4.706606865 ;
vtwr('c_Svces','c_Energy','EU_28','IND') = 8.125203133 ;
vtwr('c_Svces','c_Energy','EU_28','SSA') = 353.3602905 ;
vtwr('c_Svces','c_Energy','EU_28','ROW') = 1811.503662 ;
vtwr('c_Svces','c_Energy','CHN','USA') = 29.16770744 ;
vtwr('c_Svces','c_Energy','CHN','EU_28') = 153.1438599 ;
vtwr('c_Svces','c_Energy','CHN','JPN') = 154.0858459 ;
vtwr('c_Svces','c_Energy','CHN','IND') = 109.9589615 ;
vtwr('c_Svces','c_Energy','CHN','SSA') = 68.233284 ;
vtwr('c_Svces','c_Energy','CHN','ROW') = 1606.603271 ;
vtwr('c_Svces','c_Energy','JPN','USA') = 19.78243637 ;
vtwr('c_Svces','c_Energy','JPN','EU_28') = 4.981962204 ;
vtwr('c_Svces','c_Energy','JPN','CHN') = 67.36671448 ;
vtwr('c_Svces','c_Energy','JPN','IND') = 16.09163475 ;
vtwr('c_Svces','c_Energy','JPN','SSA') = 1.408028126 ;
vtwr('c_Svces','c_Energy','JPN','ROW') = 460.7675171 ;
vtwr('c_Svces','c_Energy','IND','USA') = 189.2002563 ;
vtwr('c_Svces','c_Energy','IND','EU_28') = 167.6184387 ;
vtwr('c_Svces','c_Energy','IND','CHN') = 18.8246727 ;
vtwr('c_Svces','c_Energy','IND','JPN') = 127.1829758 ;
vtwr('c_Svces','c_Energy','IND','SSA') = 348.0314636 ;
vtwr('c_Svces','c_Energy','IND','ROW') = 1139.318726 ;
vtwr('c_Svces','c_Energy','SSA','USA') = 530.0047607 ;
vtwr('c_Svces','c_Energy','SSA','EU_28') = 2195.359131 ;
vtwr('c_Svces','c_Energy','SSA','CHN') = 1613.775757 ;
vtwr('c_Svces','c_Energy','SSA','JPN') = 208.5560303 ;
vtwr('c_Svces','c_Energy','SSA','IND') = 1254.390381 ;
vtwr('c_Svces','c_Energy','SSA','SSA') = 668.2094116 ;
vtwr('c_Svces','c_Energy','SSA','ROW') = 1512.514648 ;
vtwr('c_Svces','c_Energy','ROW','USA') = 14382.26953 ;
vtwr('c_Svces','c_Energy','ROW','EU_28') = 22818.54883 ;
vtwr('c_Svces','c_Energy','ROW','CHN') = 11218.62598 ;
vtwr('c_Svces','c_Energy','ROW','JPN') = 10177.96094 ;
vtwr('c_Svces','c_Energy','ROW','IND') = 6566.71582 ;
vtwr('c_Svces','c_Energy','ROW','SSA') = 864.4794312 ;
vtwr('c_Svces','c_Energy','ROW','ROW') = 27411.3125 ;
vtwr('c_Svces','c_Textiles','USA','EU_28') = 131.2849121 ;
vtwr('c_Svces','c_Textiles','USA','CHN') = 86.78268433 ;
vtwr('c_Svces','c_Textiles','USA','JPN') = 29.43981934 ;
vtwr('c_Svces','c_Textiles','USA','IND') = 13.07476997 ;
vtwr('c_Svces','c_Textiles','USA','SSA') = 24.55080223 ;
vtwr('c_Svces','c_Textiles','USA','ROW') = 512.9442139 ;
vtwr('c_Svces','c_Textiles','EU_28','USA') = 411.1339722 ;
vtwr('c_Svces','c_Textiles','EU_28','EU_28') = 4250.355957 ;
vtwr('c_Svces','c_Textiles','EU_28','CHN') = 274.6783142 ;
vtwr('c_Svces','c_Textiles','EU_28','JPN') = 172.8278656 ;
vtwr('c_Svces','c_Textiles','EU_28','IND') = 28.41816711 ;
vtwr('c_Svces','c_Textiles','EU_28','SSA') = 155.9505005 ;
vtwr('c_Svces','c_Textiles','EU_28','ROW') = 2035.530151 ;
vtwr('c_Svces','c_Textiles','CHN','USA') = 3010.069092 ;
vtwr('c_Svces','c_Textiles','CHN','EU_28') = 3208.189209 ;
vtwr('c_Svces','c_Textiles','CHN','JPN') = 1333.648071 ;
vtwr('c_Svces','c_Textiles','CHN','IND') = 219.2648773 ;
vtwr('c_Svces','c_Textiles','CHN','SSA') = 780.3363647 ;
vtwr('c_Svces','c_Textiles','CHN','ROW') = 7545.211426 ;
vtwr('c_Svces','c_Textiles','JPN','USA') = 38.5516243 ;
vtwr('c_Svces','c_Textiles','JPN','EU_28') = 50.14719772 ;
vtwr('c_Svces','c_Textiles','JPN','CHN') = 238.0783234 ;
vtwr('c_Svces','c_Textiles','JPN','IND') = 6.953104973 ;
vtwr('c_Svces','c_Textiles','JPN','SSA') = 12.93122482 ;
vtwr('c_Svces','c_Textiles','JPN','ROW') = 202.311142 ;
vtwr('c_Svces','c_Textiles','IND','USA') = 334.7918091 ;
vtwr('c_Svces','c_Textiles','IND','EU_28') = 557.376709 ;
vtwr('c_Svces','c_Textiles','IND','CHN') = 102.4262543 ;
vtwr('c_Svces','c_Textiles','IND','JPN') = 21.36021996 ;
vtwr('c_Svces','c_Textiles','IND','SSA') = 112.0977325 ;
vtwr('c_Svces','c_Textiles','IND','ROW') = 611.7937622 ;
vtwr('c_Svces','c_Textiles','SSA','USA') = 37.11195755 ;
vtwr('c_Svces','c_Textiles','SSA','EU_28') = 51.54859924 ;
vtwr('c_Svces','c_Textiles','SSA','CHN') = 5.084205627 ;
vtwr('c_Svces','c_Textiles','SSA','JPN') = 0.6355462074 ;
vtwr('c_Svces','c_Textiles','SSA','IND') = 1.703025699 ;
vtwr('c_Svces','c_Textiles','SSA','SSA') = 110.043663 ;
vtwr('c_Svces','c_Textiles','SSA','ROW') = 15.34061813 ;
vtwr('c_Svces','c_Textiles','ROW','USA') = 2168.898193 ;
vtwr('c_Svces','c_Textiles','ROW','EU_28') = 3329.435303 ;
vtwr('c_Svces','c_Textiles','ROW','CHN') = 925.5873413 ;
vtwr('c_Svces','c_Textiles','ROW','JPN') = 464.5024719 ;
vtwr('c_Svces','c_Textiles','ROW','IND') = 104.716301 ;
vtwr('c_Svces','c_Textiles','ROW','SSA') = 156.5424652 ;
vtwr('c_Svces','c_Textiles','ROW','ROW') = 3759.491943 ;
vtwr('c_Svces','c_Chem','USA','EU_28') = 1927.082397 ;
vtwr('c_Svces','c_Chem','USA','CHN') = 919.5379639 ;
vtwr('c_Svces','c_Chem','USA','JPN') = 405.5414734 ;
vtwr('c_Svces','c_Chem','USA','IND') = 179.4348297 ;
vtwr('c_Svces','c_Chem','USA','SSA') = 107.5982208 ;
vtwr('c_Svces','c_Chem','USA','ROW') = 4210.100586 ;
vtwr('c_Svces','c_Chem','EU_28','USA') = 2250.108887 ;
vtwr('c_Svces','c_Chem','EU_28','EU_28') = 15806.00488 ;
vtwr('c_Svces','c_Chem','EU_28','CHN') = 1313.248291 ;
vtwr('c_Svces','c_Chem','EU_28','JPN') = 478.443573 ;
vtwr('c_Svces','c_Chem','EU_28','IND') = 338.5408325 ;
vtwr('c_Svces','c_Chem','EU_28','SSA') = 565.52771 ;
vtwr('c_Svces','c_Chem','EU_28','ROW') = 7924.646484 ;
vtwr('c_Svces','c_Chem','CHN','USA') = 1796.646118 ;
vtwr('c_Svces','c_Chem','CHN','EU_28') = 1423.00769 ;
vtwr('c_Svces','c_Chem','CHN','JPN') = 697.1408081 ;
vtwr('c_Svces','c_Chem','CHN','IND') = 633.7174072 ;
vtwr('c_Svces','c_Chem','CHN','SSA') = 525.1685791 ;
vtwr('c_Svces','c_Chem','CHN','ROW') = 5314.730469 ;
vtwr('c_Svces','c_Chem','JPN','USA') = 490.3479614 ;
vtwr('c_Svces','c_Chem','JPN','EU_28') = 426.2868652 ;
vtwr('c_Svces','c_Chem','JPN','CHN') = 1711.463867 ;
vtwr('c_Svces','c_Chem','JPN','IND') = 82.38818359 ;
vtwr('c_Svces','c_Chem','JPN','SSA') = 28.33297729 ;
vtwr('c_Svces','c_Chem','JPN','ROW') = 2622.587891 ;
vtwr('c_Svces','c_Chem','IND','USA') = 229.902771 ;
vtwr('c_Svces','c_Chem','IND','EU_28') = 283.4974976 ;
vtwr('c_Svces','c_Chem','IND','CHN') = 88.41732788 ;
vtwr('c_Svces','c_Chem','IND','JPN') = 24.86937523 ;
vtwr('c_Svces','c_Chem','IND','SSA') = 164.8780518 ;
vtwr('c_Svces','c_Chem','IND','ROW') = 762.3985596 ;
vtwr('c_Svces','c_Chem','SSA','USA') = 68.67152405 ;
vtwr('c_Svces','c_Chem','SSA','EU_28') = 139.157486 ;
vtwr('c_Svces','c_Chem','SSA','CHN') = 26.57909775 ;
vtwr('c_Svces','c_Chem','SSA','JPN') = 6.641823292 ;
vtwr('c_Svces','c_Chem','SSA','IND') = 29.12034225 ;
vtwr('c_Svces','c_Chem','SSA','SSA') = 495.5051575 ;
vtwr('c_Svces','c_Chem','SSA','ROW') = 124.7484894 ;
vtwr('c_Svces','c_Chem','ROW','USA') = 3123.423828 ;
vtwr('c_Svces','c_Chem','ROW','EU_28') = 4607.311523 ;
vtwr('c_Svces','c_Chem','ROW','CHN') = 7565.148926 ;
vtwr('c_Svces','c_Chem','ROW','JPN') = 1260.051758 ;
vtwr('c_Svces','c_Chem','ROW','IND') = 1458.991455 ;
vtwr('c_Svces','c_Chem','ROW','SSA') = 664.6427002 ;
vtwr('c_Svces','c_Chem','ROW','ROW') = 13654.36816 ;
vtwr('c_Svces','c_Manuf','USA','EU_28') = 3314.052734 ;
vtwr('c_Svces','c_Manuf','USA','CHN') = 2434.979492 ;
vtwr('c_Svces','c_Manuf','USA','JPN') = 766.5808716 ;
vtwr('c_Svces','c_Manuf','USA','IND') = 327.4329529 ;
vtwr('c_Svces','c_Manuf','USA','SSA') = 346.6813965 ;
vtwr('c_Svces','c_Manuf','USA','ROW') = 9594.722656 ;
vtwr('c_Svces','c_Manuf','EU_28','USA') = 6191.947266 ;
vtwr('c_Svces','c_Manuf','EU_28','EU_28') = 40676.61328 ;
vtwr('c_Svces','c_Manuf','EU_28','CHN') = 5370.65332 ;
vtwr('c_Svces','c_Manuf','EU_28','JPN') = 1049.754883 ;
vtwr('c_Svces','c_Manuf','EU_28','IND') = 1243.987793 ;
vtwr('c_Svces','c_Manuf','EU_28','SSA') = 2013.731201 ;
vtwr('c_Svces','c_Manuf','EU_28','ROW') = 24048.78711 ;
vtwr('c_Svces','c_Manuf','CHN','USA') = 11182.2793 ;
vtwr('c_Svces','c_Manuf','CHN','EU_28') = 10149.5166 ;
vtwr('c_Svces','c_Manuf','CHN','JPN') = 4350.500977 ;
vtwr('c_Svces','c_Manuf','CHN','IND') = 1519.107056 ;
vtwr('c_Svces','c_Manuf','CHN','SSA') = 2600.999023 ;
vtwr('c_Svces','c_Manuf','CHN','ROW') = 27601.39844 ;
vtwr('c_Svces','c_Manuf','JPN','USA') = 2734.323242 ;
vtwr('c_Svces','c_Manuf','JPN','EU_28') = 1694.471802 ;
vtwr('c_Svces','c_Manuf','JPN','CHN') = 4784.227051 ;
vtwr('c_Svces','c_Manuf','JPN','IND') = 276.5830078 ;
vtwr('c_Svces','c_Manuf','JPN','SSA') = 220.889328 ;
vtwr('c_Svces','c_Manuf','JPN','ROW') = 8429.667969 ;
vtwr('c_Svces','c_Manuf','IND','USA') = 502.9226685 ;
vtwr('c_Svces','c_Manuf','IND','EU_28') = 823.7155151 ;
vtwr('c_Svces','c_Manuf','IND','CHN') = 432.1125793 ;
vtwr('c_Svces','c_Manuf','IND','JPN') = 84.69961548 ;
vtwr('c_Svces','c_Manuf','IND','SSA') = 352.7240601 ;
vtwr('c_Svces','c_Manuf','IND','ROW') = 2134.664795 ;
vtwr('c_Svces','c_Manuf','SSA','USA') = 191.9408112 ;
vtwr('c_Svces','c_Manuf','SSA','EU_28') = 958.2108765 ;
vtwr('c_Svces','c_Manuf','SSA','CHN') = 1366.12085 ;
vtwr('c_Svces','c_Manuf','SSA','JPN') = 234.5160675 ;
vtwr('c_Svces','c_Manuf','SSA','IND') = 265.5054932 ;
vtwr('c_Svces','c_Manuf','SSA','SSA') = 1457.835205 ;
vtwr('c_Svces','c_Manuf','SSA','ROW') = 817.6505127 ;
vtwr('c_Svces','c_Manuf','ROW','USA') = 10232.15723 ;
vtwr('c_Svces','c_Manuf','ROW','EU_28') = 13022.19238 ;
vtwr('c_Svces','c_Manuf','ROW','CHN') = 21446.20117 ;
vtwr('c_Svces','c_Manuf','ROW','JPN') = 6590.844727 ;
vtwr('c_Svces','c_Manuf','ROW','IND') = 2610.40332 ;
vtwr('c_Svces','c_Manuf','ROW','SSA') = 1500.638306 ;
vtwr('c_Svces','c_Manuf','ROW','ROW') = 35465.28906 ;
vtwr('c_Svces','c_ForestFish','USA','EU_28') = 26.35897636 ;
vtwr('c_Svces','c_ForestFish','USA','CHN') = 149.7895355 ;
vtwr('c_Svces','c_ForestFish','USA','JPN') = 58.38587952 ;
vtwr('c_Svces','c_ForestFish','USA','IND') = 4.089357376 ;
vtwr('c_Svces','c_ForestFish','USA','SSA') = 1.484451175 ;
vtwr('c_Svces','c_ForestFish','USA','ROW') = 71.36508179 ;
vtwr('c_Svces','c_ForestFish','EU_28','USA') = 48.14357376 ;
vtwr('c_Svces','c_ForestFish','EU_28','EU_28') = 1090.046875 ;
vtwr('c_Svces','c_ForestFish','EU_28','CHN') = 76.43671417 ;
vtwr('c_Svces','c_ForestFish','EU_28','JPN') = 20.25218773 ;
vtwr('c_Svces','c_ForestFish','EU_28','IND') = 5.157806873 ;
vtwr('c_Svces','c_ForestFish','EU_28','SSA') = 3.484016895 ;
vtwr('c_Svces','c_ForestFish','EU_28','ROW') = 110.1577988 ;
vtwr('c_Svces','c_ForestFish','CHN','USA') = 6.365811348 ;
vtwr('c_Svces','c_ForestFish','CHN','EU_28') = 14.89462566 ;
vtwr('c_Svces','c_ForestFish','CHN','JPN') = 88.01489258 ;
vtwr('c_Svces','c_ForestFish','CHN','IND') = 1.225434184 ;
vtwr('c_Svces','c_ForestFish','CHN','SSA') = 0.5328507423 ;
vtwr('c_Svces','c_ForestFish','CHN','ROW') = 206.3807983 ;
vtwr('c_Svces','c_ForestFish','JPN','USA') = 11.57012081 ;
vtwr('c_Svces','c_ForestFish','JPN','EU_28') = 5.76521492 ;
vtwr('c_Svces','c_ForestFish','JPN','CHN') = 19.29691696 ;
vtwr('c_Svces','c_ForestFish','JPN','IND') = 0.6049041152 ;
vtwr('c_Svces','c_ForestFish','JPN','SSA') = 0.03900711983 ;
vtwr('c_Svces','c_ForestFish','JPN','ROW') = 88.13286591 ;
vtwr('c_Svces','c_ForestFish','IND','USA') = 2.638806343 ;
vtwr('c_Svces','c_ForestFish','IND','EU_28') = 21.47138405 ;
vtwr('c_Svces','c_ForestFish','IND','CHN') = 1.628974438 ;
vtwr('c_Svces','c_ForestFish','IND','JPN') = 0.7115850449 ;
vtwr('c_Svces','c_ForestFish','IND','SSA') = 0.1866021603 ;
vtwr('c_Svces','c_ForestFish','IND','ROW') = 40.32198715 ;
vtwr('c_Svces','c_ForestFish','SSA','USA') = 2.408531427 ;
vtwr('c_Svces','c_ForestFish','SSA','EU_28') = 49.18650818 ;
vtwr('c_Svces','c_ForestFish','SSA','CHN') = 171.0075836 ;
vtwr('c_Svces','c_ForestFish','SSA','JPN') = 1.646085501 ;
vtwr('c_Svces','c_ForestFish','SSA','IND') = 14.34967804 ;
vtwr('c_Svces','c_ForestFish','SSA','SSA') = 19.68839073 ;
vtwr('c_Svces','c_ForestFish','SSA','ROW') = 27.97691154 ;
vtwr('c_Svces','c_ForestFish','ROW','USA') = 233.2867432 ;
vtwr('c_Svces','c_ForestFish','ROW','EU_28') = 723.206665 ;
vtwr('c_Svces','c_ForestFish','ROW','CHN') = 954.0177612 ;
vtwr('c_Svces','c_ForestFish','ROW','JPN') = 270.8910828 ;
vtwr('c_Svces','c_ForestFish','ROW','IND') = 213.3542786 ;
vtwr('c_Svces','c_ForestFish','ROW','SSA') = 22.78192329 ;
vtwr('c_Svces','c_ForestFish','ROW','ROW') = 1079.088867 ;

* save data (7 cells)
save('USA') = 635141 ;
save('EU_28') = 1197948.875 ;
save('CHN') = 3379357.5 ;
save('JPN') = 260377.75 ;
save('IND') = 323481.5 ;
save('SSA') = 150908.9062 ;
save('ROW') = 3245489 ;

* vdep data (7 cells)
vdep('USA') = 2153940 ;
vdep('EU_28') = 2540275.75 ;
vdep('CHN') = 1631747.375 ;
vdep('JPN') = 709095.5625 ;
vdep('IND') = 249586.1562 ;
vdep('SSA') = 179562.5 ;
vdep('ROW') = 2791231 ;

* vkb data (7 cells)
vkb('USA') = 53848504 ;
vkb('EU_28') = 63506900 ;
vkb('CHN') = 40793684 ;
vkb('JPN') = 17727390 ;
vkb('IND') = 6239654 ;
vkb('SSA') = 4489062.5 ;
vkb('ROW') = 69780776 ;

* pop0 data (7 cells)
pop0('USA') = 318.9074097 ;
pop0('EU_28') = 507.4208374 ;
pop0('CHN') = 1364.27002 ;
pop0('JPN') = 127.1317978 ;
pop0('IND') = 1295.291504 ;
pop0('SSA') = 964.8621216 ;
pop0('ROW') = 2670.406494 ;


ftrv(fp,a0,r) = evfp(fp,a0,r) - evfb(fp,a0,r) ;

* FBEP data (injected from basedata.har)
FBEP('Land','a_Rice','USA') = 91.09492493 ;
FBEP('Land','a_Rice','EU_28') = 20.85706711 ;
FBEP('Land','a_Rice','CHN') = 3315.259033 ;
FBEP('Land','a_Rice','JPN') = 936.5014648 ;
FBEP('Land','a_Rice','ROW') = 278.0159912 ;
FBEP('Land','a_Crops','USA') = 7521.741699 ;
FBEP('Land','a_Crops','EU_28') = 11168.43457 ;
FBEP('Land','a_Crops','CHN') = 10340.23633 ;
FBEP('Land','a_Crops','JPN') = 285.4833374 ;
FBEP('Land','a_Crops','ROW') = 4221.250488 ;
FBEP('Land','a_Livestock','USA') = 1062.810913 ;
FBEP('Land','a_Livestock','EU_28') = 26329.04883 ;
FBEP('Land','a_Livestock','CHN') = 2950.861816 ;
FBEP('Land','a_Livestock','JPN') = 242.8332977 ;
FBEP('Land','a_Livestock','ROW') = 1794.74646 ;
FBEP('UnSkLab','a_Rice','USA') = 11.86780643 ;
FBEP('UnSkLab','a_Rice','EU_28') = 55.9383316 ;
FBEP('UnSkLab','a_Rice','CHN') = 478.6055298 ;
FBEP('UnSkLab','a_Rice','JPN') = 447.0296631 ;
FBEP('UnSkLab','a_Rice','SSA') = 0.02436284348 ;
FBEP('UnSkLab','a_Rice','ROW') = 120.089653 ;
FBEP('UnSkLab','a_Crops','USA') = 842.4078369 ;
FBEP('UnSkLab','a_Crops','EU_28') = 12029.67578 ;
FBEP('UnSkLab','a_Crops','CHN') = 1320.963623 ;
FBEP('UnSkLab','a_Crops','JPN') = 418.9153442 ;
FBEP('UnSkLab','a_Crops','SSA') = 15.71821404 ;
FBEP('UnSkLab','a_Crops','ROW') = 1545.688599 ;
FBEP('UnSkLab','a_Livestock','USA') = 372.1124878 ;
FBEP('UnSkLab','a_Livestock','EU_28') = 11137.44824 ;
FBEP('UnSkLab','a_Livestock','CHN') = 1326.370239 ;
FBEP('UnSkLab','a_Livestock','JPN') = 285.3397217 ;
FBEP('UnSkLab','a_Livestock','SSA') = 12.37298965 ;
FBEP('UnSkLab','a_Livestock','ROW') = 614.2157593 ;
FBEP('SkLab','a_Rice','USA') = 48.72623062 ;
FBEP('SkLab','a_Rice','EU_28') = 15.22386169 ;
FBEP('SkLab','a_Rice','CHN') = 30.18163681 ;
FBEP('SkLab','a_Rice','JPN') = 28.32287979 ;
FBEP('SkLab','a_Rice','SSA') = 0.01146790385 ;
FBEP('SkLab','a_Rice','ROW') = 7.009754181 ;
FBEP('SkLab','a_Crops','USA') = 3457.243896 ;
FBEP('SkLab','a_Crops','EU_28') = 3752.260254 ;
FBEP('SkLab','a_Crops','CHN') = 83.24647522 ;
FBEP('SkLab','a_Crops','JPN') = 26.40319443 ;
FBEP('SkLab','a_Crops','SSA') = 7.398416996 ;
FBEP('SkLab','a_Crops','ROW') = 207.823288 ;
FBEP('SkLab','a_Livestock','USA') = 1541.266846 ;
FBEP('SkLab','a_Livestock','EU_28') = 5169.984375 ;
FBEP('SkLab','a_Livestock','CHN') = 83.53578186 ;
FBEP('SkLab','a_Livestock','JPN') = 17.79812813 ;
FBEP('SkLab','a_Livestock','SSA') = 5.822704315 ;
FBEP('SkLab','a_Livestock','ROW') = 134.036972 ;
FBEP('Capital','a_Rice','USA') = 58.07472229 ;
FBEP('Capital','a_Rice','EU_28') = 40.84436035 ;
FBEP('Capital','a_Rice','CHN') = 1390.425415 ;
FBEP('Capital','a_Rice','JPN') = 482.5939941 ;
FBEP('Capital','a_Rice','IND') = 49.99735641 ;
FBEP('Capital','a_Rice','SSA') = 0.0372803472 ;
FBEP('Capital','a_Rice','ROW') = 315.7438965 ;
FBEP('Capital','a_Crops','USA') = 4122.486816 ;
FBEP('Capital','a_Crops','EU_28') = 9992.775391 ;
FBEP('Capital','a_Crops','CHN') = 3834.912598 ;
FBEP('Capital','a_Crops','JPN') = 470.2510986 ;
FBEP('Capital','a_Crops','IND') = 144.2480164 ;
FBEP('Capital','a_Crops','SSA') = 24.04995346 ;
FBEP('Capital','a_Crops','ROW') = 5144.815918 ;
FBEP('Capital','a_Livestock','USA') = 1636.342896 ;
FBEP('Capital','a_Livestock','EU_28') = 18857.62695 ;
FBEP('Capital','a_Livestock','CHN') = 2166.198486 ;
FBEP('Capital','a_Livestock','JPN') = 318.1762085 ;
FBEP('Capital','a_Livestock','IND') = 67.45127869 ;
FBEP('Capital','a_Livestock','SSA') = 18.92404175 ;
FBEP('Capital','a_Livestock','ROW') = 5783.098145 ;
* FTRV data (injected from basedata.har)
FTRV('Land','a_Rice','USA') = 15.07161999 ;
FTRV('Land','a_Rice','EU_28') = 1.589757085 ;
FTRV('Land','a_Rice','CHN') = 481.7262573 ;
FTRV('Land','a_Rice','JPN') = 79.97502136 ;
FTRV('Land','a_Rice','IND') = 1.517270327 ;
FTRV('Land','a_Rice','SSA') = 82.0308609 ;
FTRV('Land','a_Rice','ROW') = 373.6235657 ;
FTRV('Land','a_Crops','USA') = 1105.006958 ;
FTRV('Land','a_Crops','EU_28') = 589.9334106 ;
FTRV('Land','a_Crops','CHN') = 1759.048096 ;
FTRV('Land','a_Crops','JPN') = 59.78770828 ;
FTRV('Land','a_Crops','IND') = 4.432101727 ;
FTRV('Land','a_Crops','SSA') = 745.1520996 ;
FTRV('Land','a_Crops','ROW') = 2345.670898 ;
FTRV('Land','a_Livestock','USA') = 415.2995911 ;
FTRV('Land','a_Livestock','EU_28') = 636.0488281 ;
FTRV('Land','a_Livestock','CHN') = 1421.846191 ;
FTRV('Land','a_Livestock','JPN') = 41.90136337 ;
FTRV('Land','a_Livestock','IND') = 2.622389555 ;
FTRV('Land','a_Livestock','SSA') = 105.9391632 ;
FTRV('Land','a_Livestock','ROW') = 1222.516479 ;
FTRV('UnSkLab','a_Rice','USA') = 46.84307098 ;
FTRV('UnSkLab','a_Rice','EU_28') = 189.982132 ;
FTRV('UnSkLab','a_Rice','CHN') = 1114.886108 ;
FTRV('UnSkLab','a_Rice','JPN') = 1700.026367 ;
FTRV('UnSkLab','a_Rice','IND') = 2.121634483 ;
FTRV('UnSkLab','a_Rice','SSA') = 706.3397217 ;
FTRV('UnSkLab','a_Rice','ROW') = 1884.106812 ;
FTRV('UnSkLab','a_Crops','USA') = 969.4797974 ;
FTRV('UnSkLab','a_Crops','EU_28') = 24210.27539 ;
FTRV('UnSkLab','a_Crops','CHN') = 2924.289795 ;
FTRV('UnSkLab','a_Crops','JPN') = 1593.079468 ;
FTRV('UnSkLab','a_Crops','IND') = 3.813808918 ;
FTRV('UnSkLab','a_Crops','SSA') = 6099.73291 ;
FTRV('UnSkLab','a_Crops','ROW') = 24104.57812 ;
FTRV('UnSkLab','a_Livestock','USA') = 427.2091675 ;
FTRV('UnSkLab','a_Livestock','EU_28') = 19015.68555 ;
FTRV('UnSkLab','a_Livestock','CHN') = 2618.095459 ;
FTRV('UnSkLab','a_Livestock','JPN') = 1076.66687 ;
FTRV('UnSkLab','a_Livestock','IND') = 2.256557465 ;
FTRV('UnSkLab','a_Livestock','SSA') = 850.9126587 ;
FTRV('UnSkLab','a_Livestock','ROW') = 11143.46191 ;
FTRV('UnSkLab','a_FoodProc','USA') = 14095.07129 ;
FTRV('UnSkLab','a_FoodProc','EU_28') = 32294.47266 ;
FTRV('UnSkLab','a_FoodProc','CHN') = 2675.558594 ;
FTRV('UnSkLab','a_FoodProc','JPN') = 7553.195312 ;
FTRV('UnSkLab','a_FoodProc','IND') = 1.628675222 ;
FTRV('UnSkLab','a_FoodProc','SSA') = 557.1886597 ;
FTRV('UnSkLab','a_FoodProc','ROW') = 16832.73438 ;
FTRV('UnSkLab','a_Energy','USA') = 8138.17334 ;
FTRV('UnSkLab','a_Energy','EU_28') = 12230.9375 ;
FTRV('UnSkLab','a_Energy','CHN') = 2431.321533 ;
FTRV('UnSkLab','a_Energy','JPN') = 3119.508301 ;
FTRV('UnSkLab','a_Energy','IND') = 3.300774336 ;
FTRV('UnSkLab','a_Energy','SSA') = 600.0727539 ;
FTRV('UnSkLab','a_Energy','ROW') = 23216.59766 ;
FTRV('UnSkLab','a_Textiles','USA') = 6115.021973 ;
FTRV('UnSkLab','a_Textiles','EU_28') = 13293.42773 ;
FTRV('UnSkLab','a_Textiles','CHN') = 3178.311523 ;
FTRV('UnSkLab','a_Textiles','JPN') = 1917.689941 ;
FTRV('UnSkLab','a_Textiles','IND') = 2.157398939 ;
FTRV('UnSkLab','a_Textiles','SSA') = 167.6054688 ;
FTRV('UnSkLab','a_Textiles','ROW') = 8539.917969 ;
FTRV('UnSkLab','a_Chem','USA') = 19578.89648 ;
FTRV('UnSkLab','a_Chem','EU_28') = 34384.92188 ;
FTRV('UnSkLab','a_Chem','CHN') = 3474.590088 ;
FTRV('UnSkLab','a_Chem','JPN') = 8557.722656 ;
FTRV('UnSkLab','a_Chem','IND') = 1.094097614 ;
FTRV('UnSkLab','a_Chem','SSA') = 152.2223969 ;
FTRV('UnSkLab','a_Chem','ROW') = 12766.68848 ;
FTRV('UnSkLab','a_Manuf','USA') = 101015.6562 ;
FTRV('UnSkLab','a_Manuf','EU_28') = 182829.8281 ;
FTRV('UnSkLab','a_Manuf','CHN') = 19156.63086 ;
FTRV('UnSkLab','a_Manuf','JPN') = 60873.68359 ;
FTRV('UnSkLab','a_Manuf','IND') = 5.89040184 ;
FTRV('UnSkLab','a_Manuf','SSA') = 917.2686157 ;
FTRV('UnSkLab','a_Manuf','ROW') = 72013.71094 ;
FTRV('UnSkLab','a_ForestFish','USA') = 130.9718475 ;
FTRV('UnSkLab','a_ForestFish','EU_28') = 2797.980225 ;
FTRV('UnSkLab','a_ForestFish','CHN') = 1461.567139 ;
FTRV('UnSkLab','a_ForestFish','JPN') = 622.3392944 ;
FTRV('UnSkLab','a_ForestFish','IND') = 2.212317467 ;
FTRV('UnSkLab','a_ForestFish','SSA') = 512.6218872 ;
FTRV('UnSkLab','a_ForestFish','ROW') = 3556.574463 ;
FTRV('UnSkLab','a_Svces','USA') = 436814.0312 ;
FTRV('UnSkLab','a_Svces','EU_28') = 827152.5 ;
FTRV('UnSkLab','a_Svces','CHN') = 38073.70312 ;
FTRV('UnSkLab','a_Svces','JPN') = 213586.2188 ;
FTRV('UnSkLab','a_Svces','IND') = 29.14848709 ;
FTRV('UnSkLab','a_Svces','SSA') = 6220.907715 ;
FTRV('UnSkLab','a_Svces','ROW') = 378587.625 ;
FTRV('SkLab','a_Rice','USA') = 77.53594208 ;
FTRV('SkLab','a_Rice','EU_28') = 109.6111145 ;
FTRV('SkLab','a_Rice','CHN') = 114.8860245 ;
FTRV('SkLab','a_Rice','JPN') = 146.0870972 ;
FTRV('SkLab','a_Rice','IND') = 0.1466989815 ;
FTRV('SkLab','a_Rice','SSA') = 41.49294662 ;
FTRV('SkLab','a_Rice','ROW') = 566.8398438 ;
FTRV('SkLab','a_Crops','USA') = 4039.503418 ;
FTRV('SkLab','a_Crops','EU_28') = 6955.45752 ;
FTRV('SkLab','a_Crops','CHN') = 183.7225037 ;
FTRV('SkLab','a_Crops','JPN') = 98.3211441 ;
FTRV('SkLab','a_Crops','IND') = 0.01391510852 ;
FTRV('SkLab','a_Crops','SSA') = 264.714325 ;
FTRV('SkLab','a_Crops','ROW') = 1746.810059 ;
FTRV('SkLab','a_Livestock','USA') = 1781.744263 ;
FTRV('SkLab','a_Livestock','EU_28') = 5966.828125 ;
FTRV('SkLab','a_Livestock','CHN') = 164.4848633 ;
FTRV('SkLab','a_Livestock','JPN') = 66.38983917 ;
FTRV('SkLab','a_Livestock','IND') = 0.008233301342 ;
FTRV('SkLab','a_Livestock','SSA') = 61.79840088 ;
FTRV('SkLab','a_Livestock','ROW') = 1040.995117 ;
FTRV('SkLab','a_FoodProc','USA') = 8795.521484 ;
FTRV('SkLab','a_FoodProc','EU_28') = 34540.88281 ;
FTRV('SkLab','a_FoodProc','CHN') = 527.9003296 ;
FTRV('SkLab','a_FoodProc','JPN') = 4009.342041 ;
FTRV('SkLab','a_FoodProc','IND') = 0.2832825184 ;
FTRV('SkLab','a_FoodProc','SSA') = 906.3830566 ;
FTRV('SkLab','a_FoodProc','ROW') = 13650.94141 ;
FTRV('SkLab','a_Energy','USA') = 6633.158691 ;
FTRV('SkLab','a_Energy','EU_28') = 14804.55566 ;
FTRV('SkLab','a_Energy','CHN') = 417.0003357 ;
FTRV('SkLab','a_Energy','JPN') = 3238.961426 ;
FTRV('SkLab','a_Energy','IND') = 5.127709389 ;
FTRV('SkLab','a_Energy','SSA') = 384.9931641 ;
FTRV('SkLab','a_Energy','ROW') = 23712.36914 ;
FTRV('SkLab','a_Textiles','USA') = 3815.859131 ;
FTRV('SkLab','a_Textiles','EU_28') = 13178.54297 ;
FTRV('SkLab','a_Textiles','CHN') = 627.0958252 ;
FTRV('SkLab','a_Textiles','JPN') = 1017.93689 ;
FTRV('SkLab','a_Textiles','IND') = 0.3752457201 ;
FTRV('SkLab','a_Textiles','SSA') = 177.3205872 ;
FTRV('SkLab','a_Textiles','ROW') = 6745.187012 ;
FTRV('SkLab','a_Chem','USA') = 12217.50391 ;
FTRV('SkLab','a_Chem','EU_28') = 36557.20312 ;
FTRV('SkLab','a_Chem','CHN') = 685.5530396 ;
FTRV('SkLab','a_Chem','JPN') = 4542.55957 ;
FTRV('SkLab','a_Chem','IND') = 0.1903011501 ;
FTRV('SkLab','a_Chem','SSA') = 121.9561996 ;
FTRV('SkLab','a_Chem','ROW') = 11340.10449 ;
FTRV('SkLab','a_Manuf','USA') = 63420.61328 ;
FTRV('SkLab','a_Manuf','EU_28') = 190970.0469 ;
FTRV('SkLab','a_Manuf','CHN') = 3646.814697 ;
FTRV('SkLab','a_Manuf','JPN') = 32299.76953 ;
FTRV('SkLab','a_Manuf','IND') = 1.014276385 ;
FTRV('SkLab','a_Manuf','SSA') = 749.1643677 ;
FTRV('SkLab','a_Manuf','ROW') = 53176.84375 ;
FTRV('SkLab','a_ForestFish','USA') = 548.3100586 ;
FTRV('SkLab','a_ForestFish','EU_28') = 678.4570923 ;
FTRV('SkLab','a_ForestFish','CHN') = 91.82186127 ;
FTRV('SkLab','a_ForestFish','JPN') = 38.34928131 ;
FTRV('SkLab','a_ForestFish','IND') = 0.008071885444 ;
FTRV('SkLab','a_ForestFish','SSA') = 27.06772995 ;
FTRV('SkLab','a_ForestFish','ROW') = 387.0884705 ;
FTRV('SkLab','a_Svces','USA') = 707193.25 ;
FTRV('SkLab','a_Svces','EU_28') = 1333786.75 ;
FTRV('SkLab','a_Svces','CHN') = 16791.62109 ;
FTRV('SkLab','a_Svces','JPN') = 291302.625 ;
FTRV('SkLab','a_Svces','IND') = 37.01950073 ;
FTRV('SkLab','a_Svces','SSA') = 9637.772461 ;
FTRV('SkLab','a_Svces','ROW') = 460476.9375 ;
FTRV('Capital','a_Rice','USA') = 25.42991066 ;
FTRV('Capital','a_Rice','EU_28') = 18.8296833 ;
FTRV('Capital','a_Rice','CHN') = 1038.327759 ;
FTRV('Capital','a_Rice','JPN') = 132.9713287 ;
FTRV('Capital','a_Rice','IND') = 1.104344249 ;
FTRV('Capital','a_Rice','SSA') = 120.7225876 ;
FTRV('Capital','a_Rice','ROW') = 412.7633972 ;
FTRV('Capital','a_Crops','USA') = 1182.625854 ;
FTRV('Capital','a_Crops','EU_28') = 765.8278198 ;
FTRV('Capital','a_Crops','CHN') = 717.2407227 ;
FTRV('Capital','a_Crops','JPN') = 102.3154068 ;
FTRV('Capital','a_Crops','IND') = 1.827599883 ;
FTRV('Capital','a_Crops','SSA') = 1039.92041 ;
FTRV('Capital','a_Crops','ROW') = 3101.332764 ;
FTRV('Capital','a_Livestock','USA') = 515.2757568 ;
FTRV('Capital','a_Livestock','EU_28') = 926.286499 ;
FTRV('Capital','a_Livestock','CHN') = 611.0122681 ;
FTRV('Capital','a_Livestock','JPN') = 69.1162262 ;
FTRV('Capital','a_Livestock','IND') = 1.079560757 ;
FTRV('Capital','a_Livestock','SSA') = 173.6578522 ;
FTRV('Capital','a_Livestock','ROW') = 1578.621216 ;
FTRV('Capital','a_FoodProc','USA') = 3893.059082 ;
FTRV('Capital','a_FoodProc','EU_28') = 5827.581055 ;
FTRV('Capital','a_FoodProc','CHN') = 3777.506836 ;
FTRV('Capital','a_FoodProc','JPN') = 1629.399658 ;
FTRV('Capital','a_FoodProc','IND') = 1.831869364 ;
FTRV('Capital','a_FoodProc','SSA') = 752.8323975 ;
FTRV('Capital','a_FoodProc','ROW') = 7596.05127 ;
FTRV('Capital','a_Energy','USA') = 9394.744141 ;
FTRV('Capital','a_Energy','EU_28') = 6425.637695 ;
FTRV('Capital','a_Energy','CHN') = 3949.831543 ;
FTRV('Capital','a_Energy','JPN') = 909.6950073 ;
FTRV('Capital','a_Energy','IND') = 6.126290321 ;
FTRV('Capital','a_Energy','SSA') = 2589.948242 ;
FTRV('Capital','a_Energy','ROW') = 28443.5625 ;
FTRV('Capital','a_Textiles','USA') = 647.5410156 ;
FTRV('Capital','a_Textiles','EU_28') = 1195.02356 ;
FTRV('Capital','a_Textiles','CHN') = 2623.316406 ;
FTRV('Capital','a_Textiles','JPN') = 48.82551193 ;
FTRV('Capital','a_Textiles','IND') = 1.857598186 ;
FTRV('Capital','a_Textiles','SSA') = 153.4963684 ;
FTRV('Capital','a_Textiles','ROW') = 1822.999268 ;
FTRV('Capital','a_Chem','USA') = 5703.267578 ;
FTRV('Capital','a_Chem','EU_28') = 8135.259766 ;
FTRV('Capital','a_Chem','CHN') = 5787.676758 ;
FTRV('Capital','a_Chem','JPN') = 1623.937256 ;
FTRV('Capital','a_Chem','IND') = 2.428301811 ;
FTRV('Capital','a_Chem','SSA') = 238.8524017 ;
FTRV('Capital','a_Chem','ROW') = 6846.675781 ;
FTRV('Capital','a_Manuf','USA') = 11897.3291 ;
FTRV('Capital','a_Manuf','EU_28') = 17735.75977 ;
FTRV('Capital','a_Manuf','CHN') = 21507.86914 ;
FTRV('Capital','a_Manuf','JPN') = 8268.352539 ;
FTRV('Capital','a_Manuf','IND') = 7.592144966 ;
FTRV('Capital','a_Manuf','SSA') = 1742.640991 ;
FTRV('Capital','a_Manuf','ROW') = 27160.5293 ;
FTRV('Capital','a_ForestFish','USA') = 292.3231201 ;
FTRV('Capital','a_ForestFish','EU_28') = 632.9489136 ;
FTRV('Capital','a_ForestFish','CHN') = 1044.354736 ;
FTRV('Capital','a_ForestFish','JPN') = 130.600647 ;
FTRV('Capital','a_ForestFish','IND') = 1.723175883 ;
FTRV('Capital','a_ForestFish','SSA') = 256.505249 ;
FTRV('Capital','a_ForestFish','ROW') = 857.4240112 ;
FTRV('Capital','a_Svces','USA') = 108200.9531 ;
FTRV('Capital','a_Svces','EU_28') = 184424.25 ;
FTRV('Capital','a_Svces','CHN') = 61197.00781 ;
FTRV('Capital','a_Svces','JPN') = 54458.43359 ;
FTRV('Capital','a_Svces','IND') = 56.19221115 ;
FTRV('Capital','a_Svces','SSA') = 6511.009277 ;
FTRV('Capital','a_Svces','ROW') = 148866.2812 ;
FTRV('NatRes','a_Energy','USA') = 3142.986084 ;
FTRV('NatRes','a_Energy','EU_28') = 672.0161743 ;
FTRV('NatRes','a_Energy','CHN') = 1782.895142 ;
FTRV('NatRes','a_Energy','JPN') = 3.726003408 ;
FTRV('NatRes','a_Energy','IND') = 1.615753531 ;
FTRV('NatRes','a_Energy','SSA') = 1313.764038 ;
FTRV('NatRes','a_Energy','ROW') = 13103.46387 ;
FTRV('NatRes','a_Manuf','USA') = 117.9699402 ;
FTRV('NatRes','a_Manuf','EU_28') = 217.3004608 ;
FTRV('NatRes','a_Manuf','CHN') = 537.7938843 ;
FTRV('NatRes','a_Manuf','JPN') = 15.14251995 ;
FTRV('NatRes','a_Manuf','IND') = 0.07929351926 ;
FTRV('NatRes','a_Manuf','SSA') = 73.68591309 ;
FTRV('NatRes','a_Manuf','ROW') = 849.4476929 ;
FTRV('NatRes','a_ForestFish','USA') = 115.5798187 ;
FTRV('NatRes','a_ForestFish','EU_28') = 268.3947449 ;
FTRV('NatRes','a_ForestFish','CHN') = 1059.325928 ;
FTRV('NatRes','a_ForestFish','JPN') = 92.67359161 ;
FTRV('NatRes','a_ForestFish','IND') = 0.8077126741 ;
FTRV('NatRes','a_ForestFish','SSA') = 167.277359 ;
FTRV('NatRes','a_ForestFish','ROW') = 590.9492188 ;

ptax(i0,a0,r) = makb(i0,a0,r) - maks(i0,a0,r) ;

* --------------------------------------------------------------------------------------------------
*
*     Read in CO2 emissions data
*
* --------------------------------------------------------------------------------------------------

Parameters
   mdf(i0, a0, r)          "CO2 emissions from domestic intermediate demand"
   mmf(i0, a0, r)          "CO2 emissions from domestic intermediate demand"
   mdp(i0, r)              "CO2 emissions from domestic private demand"
   mmp(i0, r)              "CO2 emissions from domestic private demand"
   mdg(i0, r)              "CO2 emissions from domestic public demand"
   mmg(i0, r)              "CO2 emissions from domestic public demand"
   mdi(i0, r)              "CO2 emissions from investment demand"
   mmi(i0, r)              "CO2 emissions from investment demand"
;

$ifthen exist "%inDir%/%BaseName%Emiss.gdx"
   * [stripped for NEOS inline] $gdxin "%inDir%/%BaseName%Emiss.gdx"
   * [stripped for NEOS inline] $load mdf mmf mdp mmp mdg mmg mdi mmi
   * [stripped for NEOS inline] $gdxin
$else
   mdf(i0,a0,r) = 0 ;
   mmf(i0,a0,r) = 0 ;
   mdp(i0,r)    = 0 ;
   mmp(i0,r)    = 0 ;
   mdg(i0,r)    = 0 ;
   mmg(i0,r)    = 0 ;
   mdi(i0,r)    = 0 ;
   mmi(i0,r)    = 0 ;
$endif

* --------------------------------------------------------------------------------------------------
*
*     Read in the GTAP Parameters
*
* --------------------------------------------------------------------------------------------------

Parameters
   esubt(a0,r)       "Top level CES substitution elasticity"
   esubc(a0,r)       "ND nest CES substitution elasticity"
   esubva(a0,r)      "VA nest CES substitution elasticity"

   etraq(a0,r)       "CET make elasticity"
   esubq(i0,r)       "CES make elasticity"

   incpar(i0,r)      "CDE expansion parameter"
   subpar(i0,r)      "CDE substitution parameter"

   esubg(r)          "CES government expenditure elasticity"
   esubi(r)          "CES investment expenditure elasticity"

   esubd(i0,r)       "Top level Armington elasticity"
   esubm(i0,r)       "Second level Armington elasticity"
   esubs(i0)         "CES margin elasticity"

   etrae(fp,r)       "CET elasticity for factors"
   rorFlex0(r)       "Flexibility of foreign capital"
;

* [stripped for NEOS inline] $gdxin "%inDir%/%BaseName%Prm.gdx"
* [stripped for NEOS inline] $loadDC esubt=esubt esubc=esubc esubva=esubva
* [stripped for NEOS inline] $loadDC etraq=etraq esubq=esubq
* [stripped for NEOS inline] $loadDC incpar=incpar subpar=subpar esubg=esubg esubi=esubi
* [stripped for NEOS inline] $loadDC esubd=esubd esubm=esubm esubs=esubs
* [stripped for NEOS inline] $loadDC etrae=etrae rorFlex0=rorFlex
* [stripped for NEOS inline] $gdxin

* === Inlined PARAMETER data from in.gdx ===

$onImplicitAssign

* esubva data (70 cells)
esubva('a_Rice','USA') = 0.5135527253 ;
esubva('a_Rice','EU_28') = 0.5135527253 ;
esubva('a_Rice','CHN') = 0.5135527253 ;
esubva('a_Rice','JPN') = 0.5135527253 ;
esubva('a_Rice','IND') = 0.5135527253 ;
esubva('a_Rice','SSA') = 0.5135527253 ;
esubva('a_Rice','ROW') = 0.5135527253 ;
esubva('a_Crops','USA') = 0.2516225278 ;
esubva('a_Crops','EU_28') = 0.2516225278 ;
esubva('a_Crops','CHN') = 0.2516225278 ;
esubva('a_Crops','JPN') = 0.2516225278 ;
esubva('a_Crops','IND') = 0.2516225278 ;
esubva('a_Crops','SSA') = 0.2516225278 ;
esubva('a_Crops','ROW') = 0.2516225278 ;
esubva('a_Livestock','USA') = 0.2516225278 ;
esubva('a_Livestock','EU_28') = 0.2516225278 ;
esubva('a_Livestock','CHN') = 0.2516225278 ;
esubva('a_Livestock','JPN') = 0.2516225278 ;
esubva('a_Livestock','IND') = 0.2516225278 ;
esubva('a_Livestock','SSA') = 0.2516225278 ;
esubva('a_Livestock','ROW') = 0.2516225278 ;
esubva('a_FoodProc','USA') = 1.120000005 ;
esubva('a_FoodProc','EU_28') = 1.120000005 ;
esubva('a_FoodProc','CHN') = 1.120000005 ;
esubva('a_FoodProc','JPN') = 1.120000005 ;
esubva('a_FoodProc','IND') = 1.120000005 ;
esubva('a_FoodProc','SSA') = 1.120000005 ;
esubva('a_FoodProc','ROW') = 1.120000005 ;
esubva('a_Energy','USA') = 0.574757576 ;
esubva('a_Energy','EU_28') = 0.574757576 ;
esubva('a_Energy','CHN') = 0.574757576 ;
esubva('a_Energy','JPN') = 0.574757576 ;
esubva('a_Energy','IND') = 0.574757576 ;
esubva('a_Energy','SSA') = 0.574757576 ;
esubva('a_Energy','ROW') = 0.574757576 ;
esubva('a_Textiles','USA') = 1.25999999 ;
esubva('a_Textiles','EU_28') = 1.25999999 ;
esubva('a_Textiles','CHN') = 1.25999999 ;
esubva('a_Textiles','JPN') = 1.25999999 ;
esubva('a_Textiles','IND') = 1.25999999 ;
esubva('a_Textiles','SSA') = 1.25999999 ;
esubva('a_Textiles','ROW') = 1.25999999 ;
esubva('a_Chem','USA') = 1.25999999 ;
esubva('a_Chem','EU_28') = 1.25999999 ;
esubva('a_Chem','CHN') = 1.25999999 ;
esubva('a_Chem','JPN') = 1.25999999 ;
esubva('a_Chem','IND') = 1.25999999 ;
esubva('a_Chem','SSA') = 1.25999999 ;
esubva('a_Chem','ROW') = 1.25999999 ;
esubva('a_Manuf','USA') = 1.196712613 ;
esubva('a_Manuf','EU_28') = 1.196712613 ;
esubva('a_Manuf','CHN') = 1.196712613 ;
esubva('a_Manuf','JPN') = 1.196712613 ;
esubva('a_Manuf','IND') = 1.196712613 ;
esubva('a_Manuf','SSA') = 1.196712613 ;
esubva('a_Manuf','ROW') = 1.196712613 ;
esubva('a_ForestFish','USA') = 0.200000003 ;
esubva('a_ForestFish','EU_28') = 0.200000003 ;
esubva('a_ForestFish','CHN') = 0.200000003 ;
esubva('a_ForestFish','JPN') = 0.200000003 ;
esubva('a_ForestFish','IND') = 0.200000003 ;
esubva('a_ForestFish','SSA') = 0.200000003 ;
esubva('a_ForestFish','ROW') = 0.200000003 ;
esubva('a_Svces','USA') = 1.37506187 ;
esubva('a_Svces','EU_28') = 1.37506187 ;
esubva('a_Svces','CHN') = 1.37506187 ;
esubva('a_Svces','JPN') = 1.37506187 ;
esubva('a_Svces','IND') = 1.37506187 ;
esubva('a_Svces','SSA') = 1.37506187 ;
esubva('a_Svces','ROW') = 1.37506187 ;

* etraq data (70 cells)
etraq('a_Rice','USA') = -9.999999975e-07 ;
etraq('a_Rice','EU_28') = -9.999999975e-07 ;
etraq('a_Rice','CHN') = -9.999999975e-07 ;
etraq('a_Rice','JPN') = -9.999999975e-07 ;
etraq('a_Rice','IND') = -9.999999975e-07 ;
etraq('a_Rice','SSA') = -9.999999975e-07 ;
etraq('a_Rice','ROW') = -9.999999975e-07 ;
etraq('a_Crops','USA') = -9.999999975e-07 ;
etraq('a_Crops','EU_28') = -9.999999975e-07 ;
etraq('a_Crops','CHN') = -9.999999975e-07 ;
etraq('a_Crops','JPN') = -9.999999975e-07 ;
etraq('a_Crops','IND') = -9.999999975e-07 ;
etraq('a_Crops','SSA') = -9.999999975e-07 ;
etraq('a_Crops','ROW') = -9.999999975e-07 ;
etraq('a_Livestock','USA') = -9.999999975e-07 ;
etraq('a_Livestock','EU_28') = -9.999999975e-07 ;
etraq('a_Livestock','CHN') = -9.999999975e-07 ;
etraq('a_Livestock','JPN') = -9.999999975e-07 ;
etraq('a_Livestock','IND') = -9.999999975e-07 ;
etraq('a_Livestock','SSA') = -9.999999975e-07 ;
etraq('a_Livestock','ROW') = -9.999999975e-07 ;
etraq('a_FoodProc','USA') = -9.999999975e-07 ;
etraq('a_FoodProc','EU_28') = -9.999999975e-07 ;
etraq('a_FoodProc','CHN') = -9.999999975e-07 ;
etraq('a_FoodProc','JPN') = -9.999999975e-07 ;
etraq('a_FoodProc','IND') = -9.999999975e-07 ;
etraq('a_FoodProc','SSA') = -9.999999975e-07 ;
etraq('a_FoodProc','ROW') = -9.999999975e-07 ;
etraq('a_Energy','USA') = -9.999999975e-07 ;
etraq('a_Energy','EU_28') = -9.999999975e-07 ;
etraq('a_Energy','CHN') = -9.999999975e-07 ;
etraq('a_Energy','JPN') = -9.999999975e-07 ;
etraq('a_Energy','IND') = -9.999999975e-07 ;
etraq('a_Energy','SSA') = -9.999999975e-07 ;
etraq('a_Energy','ROW') = -9.999999975e-07 ;
etraq('a_Textiles','USA') = -9.999999975e-07 ;
etraq('a_Textiles','EU_28') = -9.999999975e-07 ;
etraq('a_Textiles','CHN') = -9.999999975e-07 ;
etraq('a_Textiles','JPN') = -9.999999975e-07 ;
etraq('a_Textiles','IND') = -9.999999975e-07 ;
etraq('a_Textiles','SSA') = -9.999999975e-07 ;
etraq('a_Textiles','ROW') = -9.999999975e-07 ;
etraq('a_Chem','USA') = -9.999999975e-07 ;
etraq('a_Chem','EU_28') = -9.999999975e-07 ;
etraq('a_Chem','CHN') = -9.999999975e-07 ;
etraq('a_Chem','JPN') = -9.999999975e-07 ;
etraq('a_Chem','IND') = -9.999999975e-07 ;
etraq('a_Chem','SSA') = -9.999999975e-07 ;
etraq('a_Chem','ROW') = -9.999999975e-07 ;
etraq('a_Manuf','USA') = -9.999999975e-07 ;
etraq('a_Manuf','EU_28') = -9.999999975e-07 ;
etraq('a_Manuf','CHN') = -9.999999975e-07 ;
etraq('a_Manuf','JPN') = -9.999999975e-07 ;
etraq('a_Manuf','IND') = -9.999999975e-07 ;
etraq('a_Manuf','SSA') = -9.999999975e-07 ;
etraq('a_Manuf','ROW') = -9.999999975e-07 ;
etraq('a_ForestFish','USA') = -9.999999975e-07 ;
etraq('a_ForestFish','EU_28') = -9.999999975e-07 ;
etraq('a_ForestFish','CHN') = -9.999999975e-07 ;
etraq('a_ForestFish','JPN') = -9.999999975e-07 ;
etraq('a_ForestFish','IND') = -9.999999975e-07 ;
etraq('a_ForestFish','SSA') = -9.999999975e-07 ;
etraq('a_ForestFish','ROW') = -9.999999975e-07 ;
etraq('a_Svces','USA') = -9.999999975e-07 ;
etraq('a_Svces','EU_28') = -9.999999975e-07 ;
etraq('a_Svces','CHN') = -9.999999975e-07 ;
etraq('a_Svces','JPN') = -9.999999975e-07 ;
etraq('a_Svces','IND') = -9.999999975e-07 ;
etraq('a_Svces','SSA') = -9.999999975e-07 ;
etraq('a_Svces','ROW') = -9.999999975e-07 ;

* esubd data (70 cells)
esubd('c_Rice','USA') = 3.570111752 ;
esubd('c_Rice','EU_28') = 3.570111752 ;
esubd('c_Rice','CHN') = 3.570111752 ;
esubd('c_Rice','JPN') = 3.570111752 ;
esubd('c_Rice','IND') = 3.570111752 ;
esubd('c_Rice','SSA') = 3.570111752 ;
esubd('c_Rice','ROW') = 3.570111752 ;
esubd('c_Crops','USA') = 2.355346918 ;
esubd('c_Crops','EU_28') = 2.355346918 ;
esubd('c_Crops','CHN') = 2.355346918 ;
esubd('c_Crops','JPN') = 2.355346918 ;
esubd('c_Crops','IND') = 2.355346918 ;
esubd('c_Crops','SSA') = 2.355346918 ;
esubd('c_Crops','ROW') = 2.355346918 ;
esubd('c_Livestock','USA') = 2.251348734 ;
esubd('c_Livestock','EU_28') = 2.251348734 ;
esubd('c_Livestock','CHN') = 2.251348734 ;
esubd('c_Livestock','JPN') = 2.251348734 ;
esubd('c_Livestock','IND') = 2.251348734 ;
esubd('c_Livestock','SSA') = 2.251348734 ;
esubd('c_Livestock','ROW') = 2.251348734 ;
esubd('c_FoodProc','USA') = 2.47520256 ;
esubd('c_FoodProc','EU_28') = 2.47520256 ;
esubd('c_FoodProc','CHN') = 2.47520256 ;
esubd('c_FoodProc','JPN') = 2.47520256 ;
esubd('c_FoodProc','IND') = 2.47520256 ;
esubd('c_FoodProc','SSA') = 2.47520256 ;
esubd('c_FoodProc','ROW') = 2.47520256 ;
esubd('c_Energy','USA') = 3.873147726 ;
esubd('c_Energy','EU_28') = 3.873147726 ;
esubd('c_Energy','CHN') = 3.873147726 ;
esubd('c_Energy','JPN') = 3.873147726 ;
esubd('c_Energy','IND') = 3.873147726 ;
esubd('c_Energy','SSA') = 3.873147726 ;
esubd('c_Energy','ROW') = 3.873147726 ;
esubd('c_Textiles','USA') = 3.783996344 ;
esubd('c_Textiles','EU_28') = 3.783996344 ;
esubd('c_Textiles','CHN') = 3.783996344 ;
esubd('c_Textiles','JPN') = 3.783996344 ;
esubd('c_Textiles','IND') = 3.783996344 ;
esubd('c_Textiles','SSA') = 3.783996344 ;
esubd('c_Textiles','ROW') = 3.783996344 ;
esubd('c_Chem','USA') = 3.299999714 ;
esubd('c_Chem','EU_28') = 3.299999714 ;
esubd('c_Chem','CHN') = 3.299999714 ;
esubd('c_Chem','JPN') = 3.299999714 ;
esubd('c_Chem','IND') = 3.299999714 ;
esubd('c_Chem','SSA') = 3.299999714 ;
esubd('c_Chem','ROW') = 3.299999714 ;
esubd('c_Manuf','USA') = 3.564627409 ;
esubd('c_Manuf','EU_28') = 3.564627409 ;
esubd('c_Manuf','CHN') = 3.564627409 ;
esubd('c_Manuf','JPN') = 3.564627409 ;
esubd('c_Manuf','IND') = 3.564627409 ;
esubd('c_Manuf','SSA') = 3.564627409 ;
esubd('c_Manuf','ROW') = 3.564627409 ;
esubd('c_ForestFish','USA') = 1.835560679 ;
esubd('c_ForestFish','EU_28') = 1.835560679 ;
esubd('c_ForestFish','CHN') = 1.835560679 ;
esubd('c_ForestFish','JPN') = 1.835560679 ;
esubd('c_ForestFish','IND') = 1.835560679 ;
esubd('c_ForestFish','SSA') = 1.835560679 ;
esubd('c_ForestFish','ROW') = 1.835560679 ;
esubd('c_Svces','USA') = 1.91368103 ;
esubd('c_Svces','EU_28') = 1.91368103 ;
esubd('c_Svces','CHN') = 1.91368103 ;
esubd('c_Svces','JPN') = 1.91368103 ;
esubd('c_Svces','IND') = 1.91368103 ;
esubd('c_Svces','SSA') = 1.91368103 ;
esubd('c_Svces','ROW') = 1.91368103 ;

* esubm data (70 cells)
esubm('c_Rice','USA') = 5.403444767 ;
esubm('c_Rice','EU_28') = 5.403444767 ;
esubm('c_Rice','CHN') = 5.403444767 ;
esubm('c_Rice','JPN') = 5.403444767 ;
esubm('c_Rice','IND') = 5.403444767 ;
esubm('c_Rice','SSA') = 5.403444767 ;
esubm('c_Rice','ROW') = 5.403444767 ;
esubm('c_Crops','USA') = 4.909033775 ;
esubm('c_Crops','EU_28') = 4.909033775 ;
esubm('c_Crops','CHN') = 4.909033775 ;
esubm('c_Crops','JPN') = 4.909033775 ;
esubm('c_Crops','IND') = 4.909033775 ;
esubm('c_Crops','SSA') = 4.909033775 ;
esubm('c_Crops','ROW') = 4.909033775 ;
esubm('c_Livestock','USA') = 4.996641159 ;
esubm('c_Livestock','EU_28') = 4.996641159 ;
esubm('c_Livestock','CHN') = 4.996641159 ;
esubm('c_Livestock','JPN') = 4.996641159 ;
esubm('c_Livestock','IND') = 4.996641159 ;
esubm('c_Livestock','SSA') = 4.996641159 ;
esubm('c_Livestock','ROW') = 4.996641159 ;
esubm('c_FoodProc','USA') = 4.961065292 ;
esubm('c_FoodProc','EU_28') = 4.961065292 ;
esubm('c_FoodProc','CHN') = 4.961065292 ;
esubm('c_FoodProc','JPN') = 4.961065292 ;
esubm('c_FoodProc','IND') = 4.961065292 ;
esubm('c_FoodProc','SSA') = 4.961065292 ;
esubm('c_FoodProc','ROW') = 4.961065292 ;
esubm('c_Energy','USA') = 11.09232807 ;
esubm('c_Energy','EU_28') = 11.09232807 ;
esubm('c_Energy','CHN') = 11.09232807 ;
esubm('c_Energy','JPN') = 11.09232807 ;
esubm('c_Energy','IND') = 11.09232807 ;
esubm('c_Energy','SSA') = 11.09232807 ;
esubm('c_Energy','ROW') = 11.09232807 ;
esubm('c_Textiles','USA') = 7.587846756 ;
esubm('c_Textiles','EU_28') = 7.587846756 ;
esubm('c_Textiles','CHN') = 7.587846756 ;
esubm('c_Textiles','JPN') = 7.587846756 ;
esubm('c_Textiles','IND') = 7.587846756 ;
esubm('c_Textiles','SSA') = 7.587846756 ;
esubm('c_Textiles','ROW') = 7.587846756 ;
esubm('c_Chem','USA') = 6.599999428 ;
esubm('c_Chem','EU_28') = 6.599999428 ;
esubm('c_Chem','CHN') = 6.599999428 ;
esubm('c_Chem','JPN') = 6.599999428 ;
esubm('c_Chem','IND') = 6.599999428 ;
esubm('c_Chem','SSA') = 6.599999428 ;
esubm('c_Chem','ROW') = 6.599999428 ;
esubm('c_Manuf','USA') = 7.44317627 ;
esubm('c_Manuf','EU_28') = 7.44317627 ;
esubm('c_Manuf','CHN') = 7.44317627 ;
esubm('c_Manuf','JPN') = 7.44317627 ;
esubm('c_Manuf','IND') = 7.44317627 ;
esubm('c_Manuf','SSA') = 7.44317627 ;
esubm('c_Manuf','ROW') = 7.44317627 ;
esubm('c_ForestFish','USA') = 3.620230198 ;
esubm('c_ForestFish','EU_28') = 3.620230198 ;
esubm('c_ForestFish','CHN') = 3.620230198 ;
esubm('c_ForestFish','JPN') = 3.620230198 ;
esubm('c_ForestFish','IND') = 3.620230198 ;
esubm('c_ForestFish','SSA') = 3.620230198 ;
esubm('c_ForestFish','ROW') = 3.620230198 ;
esubm('c_Svces','USA') = 3.803604364 ;
esubm('c_Svces','EU_28') = 3.803604364 ;
esubm('c_Svces','CHN') = 3.803604364 ;
esubm('c_Svces','JPN') = 3.803604364 ;
esubm('c_Svces','IND') = 3.803604364 ;
esubm('c_Svces','SSA') = 3.803604364 ;
esubm('c_Svces','ROW') = 3.803604364 ;

* incpar data (70 cells)
incpar('c_Rice','USA') = 9.999999975e-07 ;
incpar('c_Rice','EU_28') = 0.002129649976 ;
incpar('c_Rice','CHN') = 0.1689950526 ;
incpar('c_Rice','JPN') = 9.999998838e-07 ;
incpar('c_Rice','IND') = 0.4789770842 ;
incpar('c_Rice','SSA') = 0.5187476277 ;
incpar('c_Rice','ROW') = 0.3224232793 ;
incpar('c_Crops','USA') = 0.001775741461 ;
incpar('c_Crops','EU_28') = 0.008234397508 ;
incpar('c_Crops','CHN') = 0.1697686315 ;
incpar('c_Crops','JPN') = 0.00749504054 ;
incpar('c_Crops','IND') = 0.4795795679 ;
incpar('c_Crops','SSA') = 0.5027121305 ;
incpar('c_Crops','ROW') = 0.2288155556 ;
incpar('c_Livestock','USA') = 0.5534712672 ;
incpar('c_Livestock','EU_28') = 0.5648928881 ;
incpar('c_Livestock','CHN') = 0.478959471 ;
incpar('c_Livestock','JPN') = 0.571833849 ;
incpar('c_Livestock','IND') = 0.6619587541 ;
incpar('c_Livestock','SSA') = 0.8359147906 ;
incpar('c_Livestock','ROW') = 0.5907714367 ;
incpar('c_FoodProc','USA') = 0.4650306106 ;
incpar('c_FoodProc','EU_28') = 0.4672154486 ;
incpar('c_FoodProc','CHN') = 0.4082420766 ;
incpar('c_FoodProc','JPN') = 0.4596375823 ;
incpar('c_FoodProc','IND') = 0.6111623645 ;
incpar('c_FoodProc','SSA') = 0.7407380342 ;
incpar('c_FoodProc','ROW') = 0.4678422511 ;
incpar('c_Energy','USA') = 0.9255603552 ;
incpar('c_Energy','EU_28') = 0.9857451916 ;
incpar('c_Energy','CHN') = 0.9920838475 ;
incpar('c_Energy','JPN') = 0.9596258998 ;
incpar('c_Energy','IND') = 0.9125449061 ;
incpar('c_Energy','SSA') = 1.129429102 ;
incpar('c_Energy','ROW') = 1.008030653 ;
incpar('c_Textiles','USA') = 0.5405119061 ;
incpar('c_Textiles','EU_28') = 0.5446942449 ;
incpar('c_Textiles','CHN') = 0.4675910771 ;
incpar('c_Textiles','JPN') = 0.5583386421 ;
incpar('c_Textiles','IND') = 0.656852901 ;
incpar('c_Textiles','SSA') = 0.7822679877 ;
incpar('c_Textiles','ROW') = 0.5414489508 ;
incpar('c_Chem','USA') = 0.9759130478 ;
incpar('c_Chem','EU_28') = 1.036785245 ;
incpar('c_Chem','CHN') = 1.039153337 ;
incpar('c_Chem','JPN') = 1.007901907 ;
incpar('c_Chem','IND') = 0.7550168633 ;
incpar('c_Chem','SSA') = 1.029819846 ;
incpar('c_Chem','ROW') = 1.0475806 ;
incpar('c_Manuf','USA') = 0.9699983597 ;
incpar('c_Manuf','EU_28') = 1.028767467 ;
incpar('c_Manuf','CHN') = 1.016089678 ;
incpar('c_Manuf','JPN') = 1.003447056 ;
incpar('c_Manuf','IND') = 0.7592086196 ;
incpar('c_Manuf','SSA') = 1.111501455 ;
incpar('c_Manuf','ROW') = 1.040680528 ;
incpar('c_ForestFish','USA') = 0.8864712715 ;
incpar('c_ForestFish','EU_28') = 0.7550605536 ;
incpar('c_ForestFish','CHN') = 0.4890772104 ;
incpar('c_ForestFish','JPN') = 0.7261424661 ;
incpar('c_ForestFish','IND') = 0.7171699405 ;
incpar('c_ForestFish','SSA') = 0.9845145345 ;
incpar('c_ForestFish','ROW') = 0.6832205653 ;
incpar('c_Svces','USA') = 1.066531539 ;
incpar('c_Svces','EU_28') = 1.1210953 ;
incpar('c_Svces','CHN') = 1.388803959 ;
incpar('c_Svces','JPN') = 1.088562131 ;
incpar('c_Svces','IND') = 1.312386036 ;
incpar('c_Svces','SSA') = 1.583066583 ;
incpar('c_Svces','ROW') = 1.188859463 ;

* subpar data (70 cells)
subpar('c_Rice','USA') = 0.9999989867 ;
subpar('c_Rice','EU_28') = 0.9949529767 ;
subpar('c_Rice','CHN') = 0.8560618758 ;
subpar('c_Rice','JPN') = 0.9999989867 ;
subpar('c_Rice','IND') = 0.8384756446 ;
subpar('c_Rice','SSA') = 0.8864633441 ;
subpar('c_Rice','ROW') = 0.8864554167 ;
subpar('c_Crops','USA') = 0.9973615408 ;
subpar('c_Crops','EU_28') = 0.9877716303 ;
subpar('c_Crops','CHN') = 0.855630815 ;
subpar('c_Crops','JPN') = 0.9911714196 ;
subpar('c_Crops','IND') = 0.8383111358 ;
subpar('c_Crops','SSA') = 0.8908513784 ;
subpar('c_Crops','ROW') = 0.899836123 ;
subpar('c_Livestock','USA') = 0.1928139776 ;
subpar('c_Livestock','EU_28') = 0.3470960259 ;
subpar('c_Livestock','CHN') = 0.6868976355 ;
subpar('c_Livestock','JPN') = 0.3369477689 ;
subpar('c_Livestock','IND') = 0.7894253135 ;
subpar('c_Livestock','SSA') = 0.7854576707 ;
subpar('c_Livestock','ROW') = 0.6589668393 ;
subpar('c_FoodProc','USA') = 0.2246208489 ;
subpar('c_FoodProc','EU_28') = 0.3680952787 ;
subpar('c_FoodProc','CHN') = 0.722650826 ;
subpar('c_FoodProc','JPN') = 0.39201352 ;
subpar('c_FoodProc','IND') = 0.803322196 ;
subpar('c_FoodProc','SSA') = 0.7839372754 ;
subpar('c_FoodProc','ROW') = 0.623506844 ;
subpar('c_Energy','USA') = 0.1243605241 ;
subpar('c_Energy','EU_28') = 0.2147355974 ;
subpar('c_Energy','CHN') = 0.5264045 ;
subpar('c_Energy','JPN') = 0.235345453 ;
subpar('c_Energy','IND') = 0.7368935943 ;
subpar('c_Energy','SSA') = 0.6747711897 ;
subpar('c_Energy','ROW') = 0.4335831106 ;
subpar('c_Textiles','USA') = 0.1967412978 ;
subpar('c_Textiles','EU_28') = 0.3104714751 ;
subpar('c_Textiles','CHN') = 0.6896890998 ;
subpar('c_Textiles','JPN') = 0.3423144221 ;
subpar('c_Textiles','IND') = 0.7899128795 ;
subpar('c_Textiles','SSA') = 0.7754455805 ;
subpar('c_Textiles','ROW') = 0.5815315843 ;
subpar('c_Chem','USA') = 0.1184841171 ;
subpar('c_Chem','EU_28') = 0.207583636 ;
subpar('c_Chem','CHN') = 0.5154314041 ;
subpar('c_Chem','JPN') = 0.2256425023 ;
subpar('c_Chem','IND') = 0.7670187354 ;
subpar('c_Chem','SSA') = 0.7078821659 ;
subpar('c_Chem','ROW') = 0.4272919297 ;
subpar('c_Manuf','USA') = 0.1191760823 ;
subpar('c_Manuf','EU_28') = 0.1940407455 ;
subpar('c_Manuf','CHN') = 0.5208292603 ;
subpar('c_Manuf','JPN') = 0.2265075296 ;
subpar('c_Manuf','IND') = 0.7662861943 ;
subpar('c_Manuf','SSA') = 0.6884028912 ;
subpar('c_Manuf','ROW') = 0.3748440146 ;
subpar('c_ForestFish','USA') = 0.1342208683 ;
subpar('c_ForestFish','EU_28') = 0.3097929657 ;
subpar('c_ForestFish','CHN') = 0.6838669777 ;
subpar('c_ForestFish','JPN') = 0.2975487411 ;
subpar('c_ForestFish','IND') = 0.7761543393 ;
subpar('c_ForestFish','SSA') = 0.7552233338 ;
subpar('c_ForestFish','ROW') = 0.6640415788 ;
subpar('c_Svces','USA') = 0.1202678755 ;
subpar('c_Svces','EU_28') = 0.1874320209 ;
subpar('c_Svces','CHN') = 0.459456414 ;
subpar('c_Svces','JPN') = 0.2187420875 ;
subpar('c_Svces','IND') = 0.6740190387 ;
subpar('c_Svces','SSA') = 0.6122540236 ;
subpar('c_Svces','ROW') = 0.3453398645 ;

* esubc (empty in GDX — relying on $onImplicitAssign suppression)

* esubt (empty in GDX — relying on $onImplicitAssign suppression)

* esubq (empty in GDX — relying on $onImplicitAssign suppression)

* etrae data (7 cells)
etrae('Land','USA') = -1 ;
etrae('Land','EU_28') = -1 ;
etrae('Land','CHN') = -1 ;
etrae('Land','JPN') = -1 ;
etrae('Land','IND') = -1 ;
etrae('Land','SSA') = -1 ;
etrae('Land','ROW') = -1 ;

* esubg data (7 cells)
esubg('USA') = 1 ;
esubg('EU_28') = 1 ;
esubg('CHN') = 1 ;
esubg('JPN') = 1 ;
esubg('IND') = 1 ;
esubg('SSA') = 1 ;
esubg('ROW') = 1 ;

* rorFlex0 data (7 cells)
rorFlex0('USA') = 10 ;
rorFlex0('EU_28') = 10 ;
rorFlex0('CHN') = 10 ;
rorFlex0('JPN') = 10 ;
rorFlex0('IND') = 10 ;
rorFlex0('SSA') = 10 ;
rorFlex0('ROW') = 10 ;

* esubi (empty in GDX — relying on $onImplicitAssign suppression)

* esubs data (1 cells)
esubs('c_Svces') = 1 ;

* --------------------------------------------------------------------------------------------------
*
*     Declare and initialize the model parameters--overrides can be inserted before 'cal.gms'
*
* --------------------------------------------------------------------------------------------------

Parameters

*  Parameters normally sourced from GTAP

   sigmap(r,a)       "Top level CES production elasticity (ND/VA)"
   sigmand(r,a)      "CES elasticity across intermediate inputs"
   sigmav(r,a)       "CES elasticity across factors of production"

   omegas(r,a)       "Commodity supply CET elasticity"
   sigmas(r,i)       "Commodity supply CES elasticity"

   eh0(r,i)          "CDE expansion parameter"
   bh0(r,i)          "CDE substitution parameter"

   sigmag(r)         "CES government expenditure elasticity"
   sigmai(r)         "CES investment expenditure elasticity"

   sigmam(r,i,aa)    "Top level Armington elasticity"
   sigmaw(r,i)       "Second level Armington elasticity"
   sigmamg(i)        "CES expenditure elasticity for margin services exports"

   omegaf(r,fp)      "CET mobility elasticity for mobile factors"
   rorFlex(r,t)      "Flexibility of foreign capital"

*  Parameters in addition to standard GTAP model

   omegax(r,i)       "Top level output CET elasticity"
   omegaw(r,i)       "Second level export CET elasticity"

   etaf(r,fp)        "Aggregate factor supply elasticity"
   etaff(r,fp,a)     "Sector specific supply elasticity for non-mobile factors"

   mdtx0(r)          "Initial marginal tax rate"
   RoRFlag           "Capital account closure flag"
;

*  Overrides for GTAP-based parameters
*  If no overrides, parameters will be set in 'cal.gms'

sigmap(r,a)    = na ;
sigmand(r,a)   = na ;
sigmav(r,a)    = na ;

*  !!!! Explicitly assumes that these are not aggregated

omegas(r,a)    = -etraq(a, r) ;
sigmas(r,i)    = inf$(esubq(i,r) eq 0)
               + (1/esubq(i,r))$(esubq(i,r) ne 0)
               ;

eh0(r,i)       = na ;
bh0(r,i)       = na ;

sigmag(r)      = na ;
sigmai(r)      = na ;

sigmam(r,i,aa) = na ;
sigmaw(r,i)    = na ;
sigmamg(i)     = na ;

loop(fm,
   loop(endwm,
      omegaf(r,fm)$sameas(endwm,fm) = inf ;
   ) ;
   loop(endws,
      omegaf(r,fm)$sameas(endws,fm) = na ;
   ) ;
) ;
rorFlex(r,t)   = rorFlex0(r) ;

*  Other initialization -- use default GTAP assumptions

omegax(r,i)   = inf ;
omegaw(r,i)   = inf ;

etaf(r,fm)    = 0 ;
etaff(r,fp,a) = 0 ;

mdtx0(r)      = na ;

* -------------------------------------------------------------------------
*
*  Required user definitions
*
* -------------------------------------------------------------------------

set l(fp) "Labor factors" /
   UnSkLab           "Unskilled labor"
   SkLab             "Skilled labor"
/ ;

set cap(fp) "Capital factor" /
   Capital
/ ;

set rres(r) "Residual region" /
   ROW
/ ;

set rmuv(r) "RMUV regions" /
   USA, EU_28, CHN, JPN, IND, SSA, ROW
/ ;

set imuv(i) "IMUV commodities" /
   c_Rice, c_Crops, c_Livestock, c_FoodProc, c_Energy, c_Textiles, c_Chem, c_Manuf, c_ForestFish, c_Svces
/ ;

* -------------------------------------------------------------------------
*
*  Parameter overrides, for example factor supply elasticities,
*     output transformation elasticities
*
* -------------------------------------------------------------------------

* -------------------------------------------------------------------------
*  ALTERTAX overrides (Malcolm 1998, mirrored from
*  cgebox/scen/Parameters/parameter_altertax.gms):
*     - Cobb-Douglas value-added (esubva = 1)
*     - Armington top + second level both 0.95
*     - CET for factors: 1 (CD)
*     - Government / investment expenditure: CD (sigmag, sigmai = 1)
*     - All factors fully mobile (omegaf set on all fp, fm := all factors)
* -------------------------------------------------------------------------

esubva(a0,r) = 1.0 ;
esubd(i0,r)  = 0.95 ;
esubm(i0,r)  = 0.95 ;
etrae(fp,r)  = 1.0 ;

* Make ALL factors mobile under altertax (override the fnm/fm split).
fnm(fp)      = no ;
fm(fp)       = yes ;

* CET mobility for ALL fp set to CD (omegaf = 1).
omegaf(r,fp) = 1.0 ;

* Government / investment expenditure: CD limit (esubg, esubi = 1)
esubg(r)     = 1.0 ;
esubi(r)     = 1.0 ;

* Force ND/VA (sigmap), intermediate nest (sigmand), VA (sigmav) to CD.
sigmap(r,a)  = 1.0 ;
sigmand(r,a) = 1.0 ;
sigmav(r,a)  = 1.0 ;

* Mark altertax run for diagnostics
scalar altertax / 1 / ;

* -------------------------------------------------------------------------
*
*  Load model, initialize variables and calibrate parameters
*
* -------------------------------------------------------------------------

*  Get the model specification
acronym CDE, CD, capFlex, capshrFix, capFix, capSFix ;

set rs(r) "Simulation regions" ;

alias(is,js) ; alias(r,rp) ; alias(i,j) ; alias(j,jp) ; alias(m,i) ; alias(i0,j0) ; alias(m0,i0) ;

$macro M_PP(r,a,i,t)        ((p(r,a,i,t)*(1 + prdtx(r,a,i,t)))$ifSUB + (pp(r,a,i,t))$(not ifSUB))
$macro M_PDP(r,i,aa,t)      ((pd(r,i,t)*(1 + dintx(r,i,aa,t)))$ifSUB + (pdp(r,i,aa,t))$(not ifSUB))
$macro M_PMP(r,i,aa,t)      ((pmt(r,i,t)*(1 + mintx(r,i,aa,t)))$ifSUB + (pmp(r,i,aa,t))$(not ifSUB))
$macro M_XWMG(r,i,rp,t)     ((tmarg(r,i,rp,t)*xw(r,i,rp,t))$ifSUB + (xwmg(r,i,rp,t))$(not ifSUB))
$macro M_XMGM(m,r,i,rp,t)   ((amgm(m,r,i,rp)*M_XWMG(r,i,rp,t)/lambdamg(m,r,i,rp,t))$ifSUB + (xmgm(m,r,i,rp,t))$(not ifSUB))
$macro M_PWMG(r,i,rp,t)     ((sum(m, amgm(m,r,i,rp)*ptmg(m,t)/lambdamg(m,r,i,rp,t)))$ifSUB + (pwmg(r,i,rp,t))$(not ifSUB))
$macro M_PEFOB(r,i,rp,t)    (((1 + exptx(r,i,rp,t) + etax(r,i,t))*pe(r,i,rp,t))$ifSUB + (pefob(r,i,rp,t))$(not ifSUB))
$macro M_PMCIF(r,i,rp,t)    ((M_PEFOB(r,i,rp,t) + M_PWMG(r,i,rp,t)*tmarg(r,i,rp,t))$ifSUB + (pmcif(r,i,rp,t))$(not ifSUB))
$macro M_PM(r,i,rp,t)       (((1 + imptx(r,i,rp,t) + mtax(rp,i,t))*M_PMCIF(r,i,rp,t)/chipm(r,i,rp))$ifSUB + (pm(r,i,rp,t))$(not ifSUB))
$macro M_PFA(r,fp,a,t)      ((pf(r,fp,a,t)*(1 + fctts(r,fp,a,t) + fcttx(r,fp,a,t)))$ifSUB + (pfa(r,fp,a,t))$(not ifSUB))
$macro M_PFY(r,fp,a,t)      ((pf(r,fp,a,t)*(1 - kappaf(r,fp,a,t)))$(ifSUB) + (pfy(r,fp,a,t))$(not ifSUB))

sets
   gy Government tax stream revenues /
      pt       "Tax revenues from output taxes"
      fc       "Indirect tax revenues from firm consumption"
      pc       "Indirect tax revenues from private consumption"
      gc       "Indirect tax revenues from government consumption"
      ic       "Indirect tax revenues from investment consumption"
      dt       "Direct tax on factor income"
      mt       "Import tax revenues"
      et       "Export tax revenues"
      ft       "Tax revenues from factor taxes"
      fs       "Revenue costs of subsidies"
   /
;


Variables
   axp(r,a,t)           "Production frontier shifter"
   lambdand(r,a,t)      "Shifter for ND bundle"
   lambdava(r,a,t)      "Shifter for VA bundle"
   nd(r,a,t)            "Demand for aggregate intermediate (ND)"
   va(r,a,t)            "Demand for aggregate value added  (VA)"
   px(r,a,t)            "Unit cost of production"

   lambdaio(r,i,a,t)    "Shifter for intermediate demand"
   pnd(r,a,t)           "Price of ND bundle"

   lambdaf(r,fp,a,t)    "Factor specific technical change"
   xf(r,fp,a,t)         "Factor demand"
   pva(r,a,t)           "Price of value added"

   ytax(r,gy,t)         "Government tax stream revenues"
   ytaxTot(r,t)         "Total government revenues"
   ytaxInd(r,t)         "Total revenues from indirect taxes"
   factY(r,t)           "Factor income net of depreciation"
   regY(r,t)            "Regional income"

*  Allocation of national income

   phiP(r,t)            "Elasticity of private exp. wrt to private utility"
   phi(r,t)             "Elasticity of total exp. wrt to total utility"
   yc(r,t)              "Nominal private expenditure on goods and services"
   yg(r,t)              "Nominal government expenditures"
   rsav(r,t)            "Regional savings"
   uh(r,h,t)            "Private utility per capita"
   ug(r,t)              "Utility per capita from public expenditure"
   us(r,t)              "Utility per capita from savings"
   u(r,t)               "Total per capita utility"

*  Private consumption

   zcons(r,i,h,t)       "Auxiliary consumption variable"
   xcshr(r,i,h,t)       "Household budget shares"
   pcons(r,t)           "Consumer expenditure deflator"

   pg(r,t)              "Public expenditure price deflator"
   xg(r,t)              "Aggregate volume of government expenditures"

   pi(r,t)              "Investment expenditure price deflator"
   yi(r,t)              "Nominal Investment expenditures"
   xi(r,t)              "Aggregate volume of Investment expenditures"

   xa(r,i,aa,t)         "Demand for Armington good"
   xd(r,i,aa,t)         "Demand for domestic goods"
   xm(r,i,aa,t)         "Demand for imported goods"
   pdp(r,i,aa,t)        "Purchasers price of domestic goods"
   pmp(r,i,aa,t)        "Purchasers price of imported goods"
   pa(r,i,aa,t)         "Agents price of Armington good"

   xmt(r,i,t)           "Aggregate import demand"
   xw(r,i,rp,t)         "Bilateral demand for imports"
   pmt(r,i,t)           "Price of aggregate imports"

   xds(r,i,t)           "Supply of domestically produced goods"
   xet(r,i,t)           "Aggregate export supply"
   xp(r,a,t)            "Domestic output"
   xs(r,i,t)            "Domestic supply"
   ps(r,i,t)            "Price of domestic supply"
   x(r,a,i,t)           "Supply of commodity 'i' by activity 'a'"
   p(r,a,i,t)           "Pre-tax price of X"
   pp(r,a,i,t)          "Post-tax price of X"
   pe(r,i,rp,t)         "Bilateral export supply"
   pet(r,i,t)           "Price of aggregate exports"

   xwmg(r,i,rp,t)       "Demand for international trade and transport services"
   xmgm(m,r,i,rp,t)     "Demand for TT services by mode"
   pwmg(r,i,rp,t)       "Average price of TT services by node"
   xtmg(m,t)            "Global demand for TT services by mode"
   ptmg(m,t)            "Global price index of TT services by mode"

   pefob(r,i,rp,t)      "Border price of exports"
   pmcif(r,i,rp,t)      "Border price of imports"
   pm(r,i,rp,t)         "Bilateral price of imports, tariff-inclusive"

   pd(r,i,t)            "Supply of domestically produced goods"

   xft(r,fp,t)          "Aggregate supply of mobile factors"
   pf(r,fp,a,t)         "Factor price tax exclusive"
   pft(r,fp,t)          "Aggregate price of mobile factors"
   pfa(r,fp,a,t)        "Factor prices tax inclusive"
   pfy(r,fp,a,t)        "After tax factor prices"

*  Allocation of global savings

   arent(r,t)           "Aggregate rate of return to capital after tax"
   kapEnd(r,t)          "End of period capital stock"
   rorc(r,t)            "Net rate of return to capital"
   rore(r,t)            "Expected rate of return to capital"
   rorg(t)              "Global rate of return"
   chiSave(t)           "Global adjustment factor for price of savings"
   psave(r,t)           "Regional price of savings"
   xigbl(t)             "Global net investment"
   pigbl(t)             "Global price of investment"
   chiInv(r,t)          "Regional share of global net investment"
   chif(r,t)            "Share of nominal foreign savings in regional income"
   savf(r,t)            "Real foreign savings"

*  Prices and exchange rates

   pabs(r,t)            "Price of aggregate domestic absorption"
   pmuv(t)              "Price of HIC manufactured exports"
   pfact(r,t)           "Regional factor price index"
   pwfact(t)            "World factor price index"
   pnum(t)              "Model numeraire"

   walras               "Walras check"

*  Closure variables

   dintx(r,i,aa,t)      "Indirect taxes on consumption of domestic goods"
   mintx(r,i,aa,t)      "Indirect taxes on consumption of import goods"
   ytaxshr(r,gy,t)      "Indirect tax revenues as share of regional income"

   gdpmp(r,t)           "Nominal GDP at market price"
   rgdpmp(r,t)          "Real GDP at market price"
   pgdpmp(r,t)          "GDP price deflator"
   rgdppc(r,t)          "Per capita income"
   rgdppcgr(r,t)        "Change in per capita income"

*  Policy variables

   fctts(r,fp,a,t)      "Subsidies on factors of production"
   fcttx(r,fp,a,t)      "Taxes on factors of production"
   prdtx(r,a,i,t)       "Production tax"
   dtxshft(r,i,aa,t)    "Shifter on domestic indirect taxes"
   mtxshft(r,i,aa,t)    "Shifter on imported indirect taxes"
   rtxshft(r,aa,t)      "Uniform shifter on indirect taxes"
   kappaf(r,fp,a,t)     "Income tax on factor f used in activity a"
   exptx(r,i,rp,t)      "Bilateral export taxes"
   etax(r,i,t)          "Export tax shifter across destinations"
   imptx(r,i,rp,t)      "Bilateral import taxes"
   mtax(r,i,t)          "Import tax shifter uniform across sources"
   adtx(r,t)            "Direct tax schedule intercept"
   mdtx(r,t)            "Marginal rate of direct taxation"

   emid(r,i,aa,t)       "CO2 emissions from consumption of domestic goods"
   emim(r,i,aa,t)       "CO2 emissions from consumption of imported goods"

*  Technical variables

   axpsec(a,t)          "World-wide shift in production by sector"
   axpreg(r,t)          "Region-wide shift in production across sectors"
   axpall(r,a,t)        "Region and sector specific shift in production"

   andsec(a,t)          "World-wide technical shift in ND demand by sector"
   andreg(r,t)          "Region-wide technical shift in ND demand across sectors"
   andall(r,a,t)        "Region and sector specific technical shift in ND demand"

   avasec(a,t)          "World-wide technical shift in VA demand by sector"
   avareg(r,t)          "Region-wide technical shift in VA demand across sectors"
   avaall(r,a,t)        "Region and sector specific technical shift in VA demand"

   aiocom(i,t)          "World-wide technical shift in IO demand by input"
   aiosec(a,t)          "World-wide technical shift in IO demand by activity"
   aioreg(r,t)          "Region-wide tech. shift in IO demand across inputs/activities"
   aioall(r,i,a,t)      "Region/input/activity specific technical shift in IO demand"

   afecom(fp,t)         "World-wide technical shift in VA demand by factor"
   afesec(a,t)          "World-wide technical shift in VA demand by activity"
   afefac(r,fp,t)       "Region-wide tech. shift in VA demand across factors"
   afeLab(r,t)          "Region-wide labor augmenting technical shift"
   afereg(r,t)          "Region-wide tech. shift in VA demand across inputs/activities"
   afeall(r,fp,a,t)     "Region/factor/activity specific technical shift in VA demand"

   atm(m,t)             "Global tech change for mode m"
   atf(i,t)             "Global tech change for transporting good i"
   ats(r,t)             "Global tech change for transporting from region r"
   atd(r,t)             "Global tech change for transporting to region r"
   atall(m,r,i,rp,t)    "Global tech change for transporint i from r to rp using mode m"

   lambdai(r,i,t)       "Technology changes in investment expenditure function"

   lambdam(rp,i,r,t)    "Change in second-level Armington preferences"

   lambdamg(m,r,i,rp,t) "Technical change in TT demand"

   tmarg(r,i,rp,t)      "International trade and transport margin"

*  Top level utility parameters

   betap(r,t)           "Private consumption share coefficient"
   betag(r,t)           "Public consumption share coefficient"
   betas(r,t)           "Savings share coefficients"

   aug(r,t)             "Public expenditure utility shifter"
   aus(r,t)             "Savings expenditure utility shifter"
   au(r,t)              "Aggregate utility shifter"

*  Consumer demand

   bh(r,i,t)            "CDE substitution parameters"
   eh(r,i,t)            "CDE expansion parameters"
   ued(r,i,j,t)         "Uncompensated price elasticities"
   ced(r,i,j,t)         "Compensated price elasticities"
   ape(r,i,j,t)         "Allen-Uzawa price elasticities"
   incelas(r,i,t)       "Income elasticities"

*  Other

   kstock(r,t)          "Beginning of period capital stock"
   pop(r,t)             "Population"

   ev(r,h,t)            "Equivalent variation"
   cv(r,h,t)            "Compensating variation"

   gl(r,t)              "Economy-wide labor productivity parameter"
   ggdppc(r,t)          "Growth of real GDP per capita"
;

Parameters
   xscale(r,aa)         "Scale factor for IO columns"
   and(r,a,t)           "ND bundle share parameter"
   ava(r,a,t)           "VA bundle share parameter"
   sigmap(r,a)          "CES elasticity between ND and VA"

   io(r,i,a,t)          "Input output coefficient wrt ND"
   sigmand(r,a)         "CES elasticity across intermediate demand"

   af(r,fp,a,t)         "Factor shares wrt VA"
   sigmav(r,a)          "CES elasticity across factors"

   gx(r,a,i,t)          "CET share parameter for commodity supply"
   omegas(r,a)          "CET elasticity for commodity supply"

   ax(r,a,i,t)          "CES share parameter for commodity demand"
   sigmas(r,i)          "CES elasticity for commodity demand"

   auh(r,h,t)           "Utility shifter for Cobb-Douglas"

   axg(r,t)             "CES aggregate shifter for government expenditures"
   sigmag(r)            "CES elasticity in government expenditures"
   axi(r,t)             "CES aggregate shifter for investment expenditures"
   sigmai(r)            "CES elasticity in investment"

   alphaa(r,i,aa,t)     "Armington demand shift parameter"
   alphad(r,i,aa,t)     "Armington demand domestic shift parameter"
   alpham(r,i,aa,t)     "Armington demand import shift parameter"
   sigmam(r,i,aa)       "Top level Armington elasticity"

   amw(r,i,rp,t)        "Import share parameters by region of origin"
   sigmaw(r,i)          "Second level Armington elasticity"
   chipm(r,i,rp)        "Import price normalization factor"

   gd(r,i,t)            "Domestic CET share parameter"
   ge(r,i,t)            "Export CET share parameter"
   omegax(r,i)          "Top level CET elasticity"
   gw(r,i,rp,t)         "Export share parameters by region of destination"
   omegaw(r,i)          "Second level CET elasticity"

   amgm(m,r,i,rp)       "Share parameter for demand for TT services by mode"

   aft(r,fp,t)          "Aggregate factor supply shifter"
   etaf(r,fp)           "Aggregate factor supply elasticity"

   gf(r,fp,a,t)         "Sector supply share/shift parameter"
   omegaf(r,fp)         "CET elasticity of factor supply across sectors"
   etaff(r,fp,a)        "Sector specific factor supply elasticity"

   RoRflex(r,t)         "Flexibility of expected net ROR"
   fdepr(r,t)           "Fiscal depreciation rate"
   depr(r,t)            "Physical depreciation rate"
   risk(r,t)            "Regional risk factor"
   krat(r,t)            "Ratio of normalized capital stock & non-normalized capital stock"

   sigmamg(m)           "TT elasticity across suppliers"
   axmg(m,t)            "TT shift parameter"

   savfBar(r,t)         "Exogenous 'real' foreign savings flow"
   ggdppcT(r,t)         "Exogenous rate of growth of per capita GDP"

   invwgt(r,t)          "Regional share of global investment"
   savwgt(r,t)          "Regional share of global savings"

   piadd(r,l,a,t)       "Labor productivity additive sectoral shifter"
   pimlt(r,l,a,t)       "Labor productivity multiplicative sectoral shifter"

   dintx0(r,i,aa)       "Base year indirect tax on domestic consumption"
   mintx0(r,i,aa)       "Base year indirect tax on imported consumption"

   work                 "A working scalar"
   rwork(r)             "A working vector for regions"
   kron(is,js)          "Kronecker delta"
;

Parameters
   ndFlag(r,a)          "ND flags"
   vaFlag(r,a)          "VA flags"
   xpFlag(r,a)          "XP flags"
   xsFlag(r,i)          "XS flags"
   xFlag(r,a,i)         "X flags"

   xaFlag(r,i,aa)       "XA flags"
   xfFlag(r,fp,a)       "XF flags"
   xftFlag(r,fp)        "XFT flags"

   fdFlag(r,fd)         "FD flags"

   xatFlag(r,i)         "XAT flags"
   xdFlag(r,i)          "XD flags"
   xmtFlag(r,i)         "XMT flags"
   xetFlag(r,i)         "XET flags"
   xwFlag(r,i,rp)       "XW flag"
   tmgFlag(r,i,rp)      "TT flag"
   mFlag(m)             "Margin flags"
   RoRFlag              "Type of foreign savings closure"
   intxFlag(r,i,aa)     "Set to 1 for endogenous indirect sales tax, else to 0"
   afeFlag(r,fp)        "Factor or Hicks neutral tech change"
;

Equations

*  Top production nest

   ndeq(r,a,t)          "Demand for aggregate intermediate (ND)"
   vaeq(r,a,t)          "Demand for aggregate value added  (VA)"
   pxeq(r,a,t)          "Unit cost of production"

*  Intermediate demand nest

   pndeq(r,a,t)         "Price of ND bundle"
   xapeq(r,i,a,t)       "Intermediate demand food goods and services"

*  Value added demand nest

   xfeq(r,fp,a,t)       "Factor demand"
   pvaeq(r,a,t)         "Price of value added"

*  Commodity supply/demand

   xeq(r,a,i,t)         "Supply of commodity 'i' by activity 'a'"
   xpeq(r,a,t)          "Aggregate production by activity 'a'"
   ppeq(r,a,i,t)        "Post tax price of X"
   peq(r,a,i,t)         "Pre-tax price of X"
   pseq(r,i,t)          "Total domestic supply of commodity 'i'"

*  Income distribution

   ytaxeq(r,gy,t)       "Government tax revenues by stream"
   ytaxToteq(r,t)       "Total government tax revenues"
   ytaxIndeq(r,t)       "Total revenues from indirect taxes"
   factYeq(r,t)         "Factor income net of depreciation"
   regYeq(r,t)          "Regional income"

*  Top level regional expenditure decisions

   phiPeq(r,t)          "Elast. of priv. exp. wrt to priv. utility"
   phieq(r,t)           "Elast. of total exp. wrt to total utility"
   yceq(r,t)            "Determination of nominal private consumption"
   ygeq(r,t)            "Determination of government nominal expenditures"
   rsaveq(r,t)          "Determination of national savings"
   uheq(r,h,t)          "Private utility per capita"
   ugeq(r,t)            "Per capita utility from public spending"
   useq(r,t)            "Per capita utility from savings"
   ueq(r,t)             "Total utility"

*  Private demand

   zconseq(r,i,h,t)     "Auxiliary consumption variable"
   xcshreq(r,i,h,t)     "Household budget share"
   xaceq(r,i,h,t)       "Private demand for goods and services"
   pconseq(r,t)         "Household aggregate expenditure deflator"

*  Public demand

   xageq(r,i,gov,t)     "Public expenditure on Armington goods and services"
   pgeq(r,t)            "Public expenditure price deflator"
   xgeq(r,t)            "Real government expenditure"

*  Investment demand

   xaieq(r,i,inv,t)     "Investment expenditure on Armington goods and services"
   pieq(r,t)            "Investment expenditure price deflator"
   xieq(r,t)            "Nominal Investment expenditure"

*  Top level Armington demand

   pdpeq(r,i,aa,t)      "Agents price of domestic goods"
   pmpeq(r,i,aa,t)      "Agents price of import goods"
   paeq(r,i,aa,t)       "Agents composite (or Armington) price"
   xdeq(r,i,aa,t)       "Agents demand for domestic goods"
   xmeq(r,i,aa,t)       "Agents demand for import goods"

*  Second level Armington nest

   xmteq(r,i,t)         "Aggregate import demand"
   xweq(r,i,rp,t)       "Bilateral demand for imports"
   pmteq(r,i,t)         "Price of aggregate imports"

*  Allocation of domestic production

   xdseq(r,i,t)         "Supply of for domestically produced goods"
   xeteq(r,i,t)         "Aggregate export supply"
   xpeq(r,a,t)          "Domestic output"
   xeq(r,a,i,t)         "Domestic output of 'i' by activity 'a'"
   xseq(r,i,t)          "Domestic supply of good 'i'"
   peq(r,a,i,t)         "Price of X"
   peeq(r,i,rp,t)       "Bilateral export supply"
   peteq(r,i,t)         "Price of aggregate exports"

*  TT services

   xwmgeq(r,i,rp,t)     "Demand for international trade and transport services by node"
   xmgmeq(m,r,i,rp,t)   "Demand for TT services by mode and node"
   pwmgeq(r,i,rp,t)     "Price index of TT services by node"
   xtmgeq(m,t)          "Global demand for TT services by mode"
   xatmgeq(r,m,tmg,t)   "Regional supply of TT services by mode"
   ptmgeq(m,t)          "Global price index of TT services by mode"

*  Bilateral price relations

   pefobeq(r,i,rp,t)    "Border price of exports"
   pmcifeq(r,i,rp,t)    "Border price of imports"
   pmeq(r,i,rp,t)       "Bilateral price of imports, tariff-inclusive"

*  Commodity equilibrium

   pdeq(r,i,t)          "Price of domestically produced goods"
*  peeq(r,i,rp,t)       "Equilibrium for bilateral trade (substituted out)"

*  Factor supply and allocation

   xfteq(r,fp,t)        "Aggregate supply of mobile factors"
   pfeq(r,fp,a,t)       "Factor price tax exclusive"
   pfteq(r,fp,t)        "Aggregate price of mobile factors"
   pfaeq(r,fp,a,t)      "Factor prices pre-tax/subsdidies"
   pfyeq(r,fp,a,t)      "Factor prices post-tax/subsdidies"
   kstockeq(r,t)        "Beginning of period capital stock"

*  Investment determination and its allocation

   arenteq(r,t)         "Aggregate rate of return"
   kapEndeq(r,t)        "End of period capital stock"
   rorceq(r,t)          "Net rate of return to capital"
   roreeq(r,t)          "Expected rate of return to capital"
   yieq(r,t)            "Gross investment by region"
   savfeq(r,t)          "Determination of foreign savings"
   rorgeq(t)            "Global rate of return"
   chifeq(r,t)          "Share of nominal foreign savings in regional income"
   capAccteq(t)         "Capital account consistency"
   chiSaveeq(t)         "Global adjustment factor for regional price of savings"
   psaveeq(r,t)         "Price of savings"
   xigbleq(t)           "Global net investment"
   pigbleq(t)           "Price of global net investment"

*  Price indices and numeraire

   pabseq(r,t)          "Aggregate price of domestic absorption"
   pmuveq(t)            "Price index of HIC manufactured exports"
   pfacteq(r,t)         "Regional factor price index"
   pwfacteq(t)          "World factor price index"
   pnumeq(t)            "Definition of numeraire"
   walraseq             "Walras check"

*  Closure equations

   dintxeq(r,i,aa,t)    "Indirect taxes on domestic consumption"
   mintxeq(r,i,aa,t)    "Direct taxes on import consumption"
   ytaxshreq(r,gy,t)    "Indirect tax revenues as share of regional income"

   gdpmpeq(r,t)         "Nominal GDP at market price"
   rgdpmpeq(r,t)        "Real GDP at market price"
   pgdpmpeq(r,t)        "GDP price deflator"

*  Technology equations

   axpeq(r,a,t)         "Production frontier shifter"
   lambdandeq(r,a,t)    "Tech shifter for ND bundle"
   lambdavaeq(r,a,t)    "Tech shifter for VA bundle"
   lambdaioeq(r,i,a,t)  "Tech shifter for IO demand"
   lambdafeq(r,fp,a,t)  "Factor specific technical change"

   glcaleq(r,t)         "Growth of real GDP per capita"
   afealleq(r,fp,a,t)   "Growth of labor productivity"

*  Other

   uedeq(r,i,j,h,t)     "Uncompensated price elasticities"
   incelaseq(r,i,h,t)   "Income elasticities"
   cedeq(r,i,j,h,t)     "Compensated price elasticities"
   apeeq(r,i,j,h,t)     "Allen-Uzawa price elasticities"

   eveq(r,h,t)          "Equivalent variation"
   cveq(r,h,t)          "Compensating variation"
;

*  -------------------------------------------------------------------------------------------------
*
*     Section 1 -- Production
*
*  -------------------------------------------------------------------------------------------------

*  Top level nest -- (E_qint (983), no equivalent)

ndeq(r,a,t)$(rs(r) and ts(t) and ndFlag(r,a))..
   nd(r,a,t) =e= and(r,a,t)*xp(r,a,t)*(px(r,a,t)/pnd(r,a,t))**sigmap(r,a)
              *  (axp(r,a,t)*lambdand(r,a,t))**(sigmap(r,a)-1) ;

*  Demand for aggregate value added -- (E_qva (997), VADEMAND (1262))

vaeq(r,a,t)$(rs(r) and ts(t) and vaFlag(r,a))..
   va(r,a,t) =e= ava(r,a,t)*xp(r,a,t)*(px(r,a,t)/pva(r,a,t))**sigmap(r,a)
              *  (axp(r,a,t)*lambdava(r,a,t))**(sigmap(r,a)-1) ;

*  Unit cost definition (also zero profit condition) -- (E_qo (1027), ZEROPROFITS (1464))

pxeq(r,a,t)$(rs(r) and ts(t) and xpFlag(r,a))..
   px(r,a,t)**(1-sigmap(r,a)) =e= (axp(r,a,t)**(sigmap(r,a)-1))
      *  (and(r,a,t)*(pnd(r,a,t)/lambdand(r,a,t))**(1-sigmap(r,a))
      +   ava(r,a,t)*(pva(r,a,t)/lambdava(r,a,t))**(1-sigmap(r,a))) ;

*  Intermediate demand nest

*  Demand for intermediates -- (E_qfa (1052), ~INTDEMAND (1286))

xapeq(r,i,a,t)$(rs(r) and ts(t) and xaFlag(r,i,a))..
   xa(r,i,a,t) =e= io(r,i,a,t)*nd(r,a,t)*(pnd(r,a,t)/pa(r,i,a,t))**sigmand(r,a)
                *  lambdaio(r,i,a,t)**(sigmand(r,a)-1) ;

*  Price if ND bundle -- (E_pint (1071), no equivalent)

pndeq(r,a,t)$(rs(r) and ts(t) and ndFlag(r,a))..
   pnd(r,a,t)**(1-sigmand(r,a)) =e= sum(i$io(r,i,a,t), io(r,i,a,t)
      *  (pa(r,i,a,t)/lambdaio(r,i,a,t))**(1-sigmand(r,a))) ;

*  Value added decomposition

*  Demand for value added -- (E_qfe (1103), ENDWDEMAND (1423))

xfeq(r,fp,a,t)$(rs(r) and ts(t) and xfFlag(r,fp,a))..
   xf(r,fp,a,t) =e= af(r,fp,a,t)*va(r,a,t)*(pva(r,a,t)/M_PFA(r,fp,a,t))**sigmav(r,a)
                *  (lambdaf(r,fp,a,t))**(sigmav(r,a)-1) ;

*  Price of value added bundle -- (E_pva (1110), VAPRICE (1403))

pvaeq(r,a,t)$(rs(r) and ts(t) and vaFlag(r,a))..
   pva(r,a,t)**(1-sigmav(r,a)) =e=
      sum(fp, af(r,fp,a,t)*(M_PFA(r,fp,a,t)/lambdaf(r,fp,a,t))**(1-sigmav(r,a))) ;

*  Sourcing of commodities by firm (see below xdeq, xmeq, paeq -- one set of Armington equations)
*  Consolidates E_qfd, E_qfm and E_pfa

*  -------------------------------------------------------------------------------------------------
*
*     Section 2 -- Commodity supply
*
*  -------------------------------------------------------------------------------------------------

*  Convert output into commodities -- (E_qca (1253), no equivalent)
*  N.B. The GAMS version allows for perfect transformation

xeq(r,a,i,t)$(rs(r) and ts(t) and xFlag(r,a,i))..
   0 =e= (x(r,a,i,t) - gx(r,a,i,t)*(xp(r,a,t)/xscale(r,a))
      *  (p(r,a,i,t)/px(r,a,t))**omegas(r,a))$(omegas(r,a) ne inf)
      +  (p(r,a,i,t) - px(r,a,t))$(omegas(r,a) eq inf)
      ;

*  Zero profit for make 'CET' -- (E_po (1259), no equivalent)

xpeq(r,a,t)$(rs(r) and ts(t) and xpFlag(r,a))..
   0 =e= (xp(r,a,t)/xscale(r,a) - sum(i$xFlag(r,a,i), x(r,a,i,t)))
      $  (omegas(r,a) eq inf)
      +  (px(r,a,t)**(1+omegas(r,a))
      -   sum(i$xFlag(r,a,i), gx(r,a,i,t)*p(r,a,i,t)**(1+omegas(r,a))))
      $  (omegas(r,a) ne inf)
      ;

*  Output tax on commodity i produced by activity a -- (E_ps (1264), ~OUTPUTPRICES (1436))

ppeq(r,a,i,t)$(rs(r) and ts(t) and xFlag(r,a,i) and not ifSUB)..
   pp(r,a,i,t) =e= ((1 + prdtx(r,a,i,t))*p(r,a,i,t)) ;

*  N.B. We are not calculating pb in the GAMS version (E_pb (1286))

*  Aggregate commodities (E_pca (1327) -- no equivalent)

peq(r,a,i,t)$(rs(r) and ts(t) and xFlag(r,a,i))..
   0 =e= (x(r,a,i,t) - ax(r,a,i,t)*xs(r,i,t)
      *  (ps(r,i,t)/M_PP(r,a,i,t))**sigmas(r,i))$(sigmas(r,i) ne inf)
      +  (M_PP(r,a,i,t) - ps(r,i,t))$(sigmas(r,i) eq inf)
      ;

*  Price of domestic supply (E_qc (1333) -- no equivalent)

pseq(r,i,t)$(rs(r) and ts(t) and xsFlag(r,i))..
   0 =e= (xs(r,i,t) - sum(a$xFlag(r,a,i), x(r,a,i,t)))
      $  (sigmas(r,i) eq inf)
      +  (ps(r,i,t)**(1-sigmas(r,i))
      -     sum(a$xFlag(r,a,i), ax(r,a,i,t)*M_PP(r,a,i,t)**(1-sigmas(r,i))))
      $  (sigmas(r,i) ne inf)
      ;

*  -------------------------------------------------------------------------------------------------
*
*     Section 3 -- Income distribution
*
*  -------------------------------------------------------------------------------------------------

*  N.B. In the GEMPACK code, the tax revenue equations are listed towards the
*       end of the code, section 9.
*  Income distribution

ytaxeq(r,gy,t)$(rs(r) and ts(t))..

   ytax(r,gy,t) =e=

*  Tax revenues from production tax -- (E_del_taxrout (2582), TOUTRATIO (1446))
      + (sum((a,i)$xFlag(r,a,i), prdtx(r,a,i,t)*p(r,a,i,t)*x(r,a,i,t)))$sameas(gy,"pt")

*  Tax revenues from factor taxes -- (E_del_taxrfu (2589), TFURATIO (1408))
      +  (sum((fp,a)$xfFlag(r,fp,a), fcttx(r,fp,a,t)*pf(r,fp,a,t)*(xf(r,fp,a,t)/xScale(r,a))))
      $sameas(gy,"ft")

*  Revenue costs from factor subsidies -- N/A
      +  (sum((fp,a)$xfFlag(r,fp,a), fctts(r,fp,a,t)*pf(r,fp,a,t)*(xf(r,fp,a,t)/xScale(r,a))))
      $sameas(gy,"fs")

*  Indirect tax revenues from firm consumption -- (E_del_taxriu (2596), TIURATIO (1327))
      + (sum((i,a), dintx(r,i,a,t)*pd(r,i,t)*(xd(r,i,a,t)/xScale(r,a))
      +             mintx(r,i,a,t)*pmt(r,i,t)*(xm(r,i,a,t)/xScale(r,a))))
      $sameas(gy,"fc")

*  Indirect tax revenues from private consumption -- (E_del_taxrpc (2610), TPCRATIO (1133))
      +  (sum((i,h), dintx(r,i,h,t)*pd(r,i,t)*xd(r,i,h,t)
      +              mintx(r,i,h,t)*pmt(r,i,t)*xm(r,i,h,t)))
      $sameas(gy,"pc")

*  Indirect tax revenues from government consumption -- (E_del_taxrgc (2619), TGCRATIO (965))
      +  (sum((i,gov), dintx(r,i,gov,t)*pd(r,i,t)*xd(r,i,gov,t)
      +                mintx(r,i,gov,t)*pmt(r,i,t)*xm(r,i,gov,t)))
      $sameas(gy,"gc")

*  Indirect tax revenues from investment consumption -- (E_del_taxric (2628), TIURATIO (1327))
      +  (sum((i,inv), dintx(r,i,inv,t)*pd(r,i,t)*xd(r,i,inv,t)
      +                mintx(r,i,inv,t)*pmt(r,i,t)*xm(r,i,inv,t)))
      $sameas(gy,"ic")

*  Export tax revenues -- (E_del_taxrexp (2642), TEXPRATIO (1768))
      +  (sum((i,rp), (exptx(r,i,rp,t) + etax(r,i,t))*pe(r,i,rp,t)*xw(r,i,rp,t)))
      $sameas(gy,"et")

*  Import tax revenues -- (E_del_taxrimp (2649), TIMPRATIO (1842))
      +  (sum((i,rp), (imptx(rp,i,r,t) + mtax(r,i,t))*M_PMCIF(rp,i,r,t)*xw(rp,i,r,t)))
      $sameas(gy,"mt")

*  Direct tax revenues -- (E_del_taxrinc (2667), TINCRATIO (2141))
      +  (sum((fp,a)$xfFlag(r,fp,a), kappaf(r,fp,a,t)*pf(r,fp,a,t)*xf(r,fp,a,t)/xScale(r,a)))
      $sameas(gy,"dt")
      ;

*  Total tax revenue -- (E_del_ttaxr (2684), DTAXRATIO (2201))

ytaxToteq(r,t)$(rs(r) and ts(t))..
   ytaxTot(r,t) =e= sum(gy, ytax(r,gy,t)) ;

*  Total indirect tax revenues -- (E_del_indtaxr (2674), DINDTAXRATIO (2192))

ytaxIndeq(r,t)$(rs(r) and ts(t))..
   yTaxInd(r,t) =e= ytaxTot(r,t) - ytax(r,"dt",t) ;

*  Factor income, net of depreciation -- (E_fincome (1351), FACTORINCOME (2183))

factYeq(r,t)$(rs(r) and ts(t))..
   factY(r,t) =e= sum((fp,a)$xfFlag(r,fp,a), pf(r,fp,a,t)*xf(r,fp,a,t)/xScale(r,a))
               -     fdepr(r,t)*pi(r,t)*kstock(r,t) ;

*  Regional income -- (E_y (1370), REGIONALINCOME (2224))

regYeq(r,t)$(rs(r) and ts(t))..
   regY(r,t) =e= factY(r,t) + yTaxInd(r,t) ;

*  -------------------------------------------------------------------------------------------------
*
*     Section 4 -- Allocation of regional income across expenditure categories
*
*  -------------------------------------------------------------------------------------------------

*  N.B. This section needs to be reviewed


*  Total nominal saving -- (E_qsave (1394), SAVING (2270))

rsaveq(r,t)$(rs(r) and ts(t))..
   rsav(r,t) =e= betaS(r,t)*phi(r,t)*regY(r,t) ;


*  Total government consumption expenditure -- (E_yg (1399), GOVCONSEXP (2265))

ygeq(r,t)$(rs(r) and ts(t))..
   yg(r,t) =e= betaG(r,t)*phi(r,t)*regY(r,t) ;

*  Total private consumption expenditure -- (E_yp (1404), PRIVCONSEXP (2260))

yceq(r,t)$(rs(r) and ts(t))..
   yc(r,t) =e= betaP(r,t)*(phi(r,t)/phiP(r,t))*regY(r,t) ;

*  Elasticity of total expenditure wrt to utility -- UTILITELASTIC (2255)

phieq(r,t)$(rs(r) and ts(t))..
   phi(r,t)*(betaP(r,t)/phiP(r,t) + betaG(r,t) + betaS(r,t)) =e= 1 ;

*  Top level utility function -- (E_u (1496), UTILITY (2347))

ueq(r,t)$(rs(r) and ts(t))..
   log(u(r,t)) =e= log(au(r,t))
                +  betaP(r,t)*sum(h, log(uh(r,h,t)))
                +  betaG(r,t)*log(ug(r,t))
                +  betaS(r,t)*log(us(r,t)) ;

*  Utility from national savings consumption -- XXX (XXX)

useq(r,t)$(rs(r) and ts(t))..
   us(r,t) =e= aus(r,t)*(rsav(r,t)/psave(r,t))/pop(r,t) ;

*  -------------------------------------------------------------------------------------------------
*
*     Section 5 -- Domestic final demand
*
*  -------------------------------------------------------------------------------------------------

*  Factor needed for household consumption function

zconseq(r,i,h,t)$(rs(r) and ts(t) and xaFlag(r,i,h) ne 0)..
   zcons(r,i,h,t) =e= (alphaa(r,i,h,t)*bh(r,i,t)
                   * (pa(r,i,h,t)**bh(r,i,t))
                   * (uh(r,h,t)**(eh(r,i,t)*bh(r,i,t)))
                   * ((yc(r,t)/pop(r,t))**(-bh(r,i,t))))$(%utility% eq CDE)
                   + (alphaa(r,i,h,t))$(%utility% eq CD) ;

*  Budget shares

xcshreq(r,i,h,t)$(rs(r) and ts(t) and xaFlag(r,i,h) ne 0)..
   xcshr(r,i,h,t) =e= zcons(r,i,h,t)/sum(j$xaFlag(r,j,h), zcons(r,j,h,t)) ;

*  Household demands for goods and services -- (E_qpa (1570), PRIVDMNDS (1080))

xaceq(r,i,h,t)$(rs(r) and ts(t) and xaFlag(r,i,h) ne 0)..
  pa(r,i,h,t)*xa(r,i,h,t) =e= xcshr(r,i,h,t)*yc(r,t) ;

*  Elasticity of expenditure wrt utility from private consumption
*     -- (E_uepriv (1587), UTILELASPRIV (1026))

phiPeq(r,t)$(rs(r) and ts(t))..
   phiP(r,t) =e= sum((i,h), xcshr(r,i,h,t)*eh(r,i,t))$(%utility% eq CDE)
              +  sum((i,h), xcshr(r,i,h,t))$(%utility% eq CD)
              ;

*  Consumer expenditure deflator (approx.) -- (E_ppriv (1592), PHHLDINDEX (1005))

pconseq(r,t)$(rs(r) and ts(t))..
   pcons(r,t) =e= sum((i,h), xcshr(r,i,h,t)*pa(r,i,h,t)) ;

* Household utility (per capita) -- (E_up (1597), PRIVATEU (1010))

uheq(r,h,t)$(rs(r) and ts(t))..
   0 =e= (1 - sum(i$xaFlag(r,i,h), zcons(r,i,h,t)/bh(r,i,t)))$(%utility% eq CDE)
      +  (uh(r,h,t) - auh(r,h,t)*prod(i$xaFlag(r,i,h), xa(r,i,h,t)**alphaa(r,i,h,t)))
      $(%utility% eq CD) ;

*  Sourcing of commodities by households
*     (see below xdeq, xmeq, paeq -- one set of Armington equations)
*     Consolidates E_qpd, E_qpm and E_ppa

*  Decomposition of public demand

*  CES expenditure function -- (E_qga (1644), GOVDMNDS (913))

xageq(r,i,gov,t)$(rs(r) and ts(t) and xaFlag(r,i,gov) ne 0)..
   xa(r,i,gov,t) =e= alphaa(r,i,gov,t)*xg(r,t)*(pg(r,t)/pa(r,i,gov,t))**sigmag(r) ;

*  Government expenditure price deflator -- (E_pgov (1649), GPRICEINDEX (908))

pgeq(r,t)$(rs(r) and ts(t))..
   0 =e= (axg(r,t)*pg(r,t) - sum(gov,prod(i$xaFlag(r,i,gov),
                  (pa(r,i,gov,t)/alphaa(r,i,gov,t))**alphaa(r,i,gov,t))))$(sigmag(r) eq 1)
      +  ((axg(r,t)*pg(r,t))**(1-sigmag(r)) - sum(gov,sum(i$xaFlag(r,i,gov),
                     alphaa(r,i,gov,t)*pa(r,i,gov,t)**(1-sigmag(r)))))$(sigmag(r) ne 1)
      +  (pg(r,t)*xg(r,t) - (sum(gov, sum(i$xaFlag(r,i,gov), pa(r,i,gov,t)*xa(r,i,gov,t)))))$(0)
      ;

*  Nominal government expenditures

xgeq(r,t)$(rs(r) and ts(t))..
   pg(r,t)*xg(r,t) =e= yg(r,t) ;

*  Utility from government consumption -- (E_ug (1654), GOVU (918))

ugeq(r,t)$(rs(r) and ts(t))..
   ug(r,t) =e= aug(r,t)*xg(r,t)/pop(r,t) ;

*  Sourcing of commodities by government
*     (see below xdeq, xmeq, paeq -- one set of Armington equations)
*     Consolidates E_qgd, E_qgm and E_pga

*  Decomposition of investment demand
*  N.B. Uses CES expenditure function

*  CES expenditure function -- (E_qia (1692), INTDEMAND (1286))

xaieq(r,i,inv,t)$(rs(r) and ts(t) and xaFlag(r,i,inv) ne 0)..
   xa(r,i,inv,t)*lambdai(r,i,t) =e=
      alphaa(r,i,inv,t)*xi(r,t)*(lambdai(r,i,t)*pi(r,t)/pa(r,i,inv,t))**sigmai(r) ;

*  Investment expenditure price deflator -- (E_pinv (1697), ZEROPROFITS (1464))

pieq(r,t)$(rs(r) and ts(t))..
   0 =e= (axi(r,t)*pi(r,t) - sum(inv,prod(i$alphaa(r,i,inv,t),
                  (pa(r,i,inv,t)/(lambdai(r,i,t)*alphaa(r,i,inv,t)))**alphaa(r,i,inv,t))))
      $(sigmai(r) eq 1)
      +  ((axi(r,t)*pi(r,t))**(1-sigmai(r)) - sum(inv,sum(i$alphaa(r,i,inv,t),
                     alphaa(r,i,inv,t)*(pa(r,i,inv,t)/lambdai(r,i,t))**(1-sigmai(r)))))
      $(sigmai(r) ne 1)
      +  (pi(r,t)*xi(r,t) - (sum(inv, sum(i$xaFlag(r,i,inv), pa(r,i,inv,t)*xa(r,i,inv,t)))))
      $(0)
      ;

*  Sourcing of commodities by investment
*     (see below xdeq, xmeq, paeq -- one set of Armington equations)
*     Consolidates E_qid, E_qim and E_pia

*  Volume of investment expenditures

xieq(r,t)$(rs(r) and ts(t))..
   pi(r,t)*xi(r,t) =e= yi(r,t) ;

*  -------------------------------------------------------------------------------------------------
*
*     Section 6 -- Trade, goods market equilibrium and prices
*
*  -------------------------------------------------------------------------------------------------

*
*  Trade section
*
*  1. Armington decomposition across agents
*
*  Firm purchasers' prices

*  Domestic goods --
*           firms -- E_pfd (2141), DMNDDPRICE (1305)
*         private -- E_ppd (2168), PHHDPRICE  (1114)
*          public -- E_pgd (2183), GHHDPRICE  (935)
*      investment -- E_pid (2198), DMNDDPRICE (1305)
*              TT -- N/A

pdpeq(r,i,aa,t)$(rs(r) and ts(t) and alphad(r,i,aa,t) ne 0 and not ifSUB)..
   pdp(r,i,aa,t) =e= pd(r,i,t)*(1 + dintx(r,i,aa,t)) ;

*  Imported goods --
*           firms -- E_pfm (2150), DMNDIPRICES (1317)
*         private -- E_ppm (2173), PHHIPRICES  (1128)
*          public -- E_pgm (2188), GHHIPRICES  (940)
*      investment -- E_pim (2203), DMNDIPRICES (1317)
*              TT -- N/A

pmpeq(r,i,aa,t)$(rs(r) and ts(t) and alpham(r,i,aa,t) ne 0 and not ifSUB)..
   pmp(r,i,aa,t) =e= pmt(r,i,t)*(1 + mintx(r,i,aa,t)) ;

*  Armington price --
*            firms -- E_pfa (1137), ICOMPRICE (1340)
*          private -- E_ppa (1623), PCOMPRICE (1147)
*           public -- E_pga (1675), GCOMPRICE (950)
*       investment -- E_pia (1717), ICOMPRICE (1340)
*               TT -- N/A

paeq(r,i,aa,t)$(rs(r) and ts(t) and xaFlag(r,i,aa) ne 0)..
   pa(r,i,aa,t)**(1-sigmam(r,i,aa)) =e=
          alphad(r,i,aa,t)*M_PDP(r,i,aa,t)**(1-sigmam(r,i,aa))
      +   alpham(r,i,aa,t)*M_PMP(r,i,aa,t)**(1-sigmam(r,i,aa)) ;

*  Armington decomposition of purchases -- domestic
*            firms -- E_qfd (1120), INDDOM   (1350)
*          private -- E_qpd (1607), PHHLDDOM (1152)
*           public -- E_qgd (1665), GHHLDDOM (960)
*       investment -- E_qid (1702), INDDOM   (1350)
*               TT -- N/A

xdeq(r,i,aa,t)$(rs(r) and ts(t) and alphad(r,i,aa,t) ne 0)..
   xd(r,i,aa,t) =e= alphad(r,i,aa,t)*xa(r,i,aa,t)
                 *  (pa(r,i,aa,t)/M_PDP(r,i,aa,t))**sigmam(r,i,aa) ;

*  Armington decomposition of purchases -- imports
*            firms -- E_qfm (1125), INDIMP     (1345)
*          private -- E_qpm (1618), PHHLAGRIMP (1157)
*           public -- E_qgm (1670), GHHLAGRIMP (955)
*       investment -- E_qim (1707), INDIMP     (1345)
*               TT -- N/A

xmeq(r,i,aa,t)$(rs(r) and ts(t) and alpham(r,i,aa,t) ne 0)..
   xm(r,i,aa,t) =e= alpham(r,i,aa,t)*xa(r,i,aa,t)
                 *  (pa(r,i,aa,t)/M_PMP(r,i,aa,t))**sigmam(r,i,aa) ;

*  Allocation of aggregate import by region of origin --

*  Calculate total import demand -- (E_qms (1759), MKTCLIMP (2465))

xmteq(r,i,t)$(rs(r) and ts(t) and xmtFlag(r,i))..
   xmt(r,i,t) =e= sum(aa$alpham(r,i,aa,t), xm(r,i,aa,t)/xScale(r,aa)) ;

*  Calculate bilateral import demand -- (E_qxs (1777), IMPORTDEMAND (1835))

xweq(rp,i,r,t)$(rs(r) and ts(t) and xwFlag(rp,i,r))..
   xw(rp,i,r,t) =e= amw(rp,i,r,t)*xmt(r,i,t)*((pmt(r,i,t)/(M_PM(rp,i,r,t)))**sigmaw(r,i))
                 *  lambdam(rp,i,r,t)**(sigmaw(r,i) - 1) ;

*  Calculate aggregate import price -- (E_pms (1793), DPRICEIMP (1806))

pmteq(r,i,t)$(rs(r) and ts(t) and xmtFlag(r,i))..
   pmt(r,i,t)**(1-sigmaw(r,i)) =e=
      sum(rp$xwFlag(rp,i,r), amw(rp,i,r,t)*(M_PM(rp,i,r,t)/lambdam(rp,i,r,t))**(1-sigmaw(r,i))) ;

*  Allocation of domestic supply (no equivalent as there is no CET)

*  Top nest

xdseq(r,i,t)$(rs(r) and ts(t) and xdFlag(r,i))..
   0 =e= (xds(r,i,t) - gd(r,i,t)*xs(r,i,t)*(pd(r,i,t)/ps(r,i,t))**omegax(r,i))
      $(omegax(r,i) ne inf)
      +  (pd(r,i,t) - ps(r,i,t))
      $(omegax(r,i) eq inf) ;

xeteq(r,i,t)$(rs(r) and ts(t) and xetFlag(r,i))..
   0 =e= (xet(r,i,t) - ge(r,i,t)*xs(r,i,t)*(pet(r,i,t)/ps(r,i,t))**omegax(r,i))
      $(omegax(r,i) ne inf)
      +  (pet(r,i,t) - ps(r,i,t))
      $(omegax(r,i) eq inf) ;

*  Corresponds to equilibrium condition for domestic output --
*     MKTCLTRD_MARG (2429) and MKTCLTRD_MARG (2437)

xseq(r,i,t)$(rs(r) and ts(t) and xsFlag(r,i))..
   0 =e= (ps(r,i,t)**(1+omegax(r,i)) - (gd(r,i,t)*pd(r,i,t)**(1+omegax(r,i))
      +      ge(r,i,t)*pet(r,i,t)**(1+omegax(r,i))))$(omegax(r,i) ne inf)
      +  (xs(r,i,t) - (xds(r,i,t) + xet(r,i,t)))$(omegax(r,i) eq inf)
      ;

*  This function substitutes out the equilibrium condition for bilateral trade

peeq(r,i,rp,t)$(rs(r) and ts(t) and xwFlag(r,i,rp))..
   0 =e= (xw(r,i,rp,t) - gw(r,i,rp,t)*xet(r,i,t)*(pe(r,i,rp,t)/pet(r,i,t))**omegaw(r,i))
      $(omegaw(r,i) ne inf)
      +  (pe(r,i,rp,t) - pet(r,i,t))
      $(omegaw(r,i) eq inf) ;

peteq(r,i,t)$(rs(r) and ts(t) and xetFlag(r,i))..
   0 =e= (pet(r,i,t)**(1+omegaw(r,i))
      -     sum(rp$xwFlag(r,i,rp), gw(r,i,rp,t)*pe(r,i,rp,t)**(1+omegaw(r,i))))
      $(omegaw(r,i) ne inf)
      +  (xet(r,i,t) - sum(rp$xwFlag(r,i,rp), xw(r,i,rp,t)))$
      (omegaw(r,i) eq inf)
      ;

*  Trade margins

*  Total demand for TT services from r to rp for good i -- Additional

xwmgeq(r,i,rp,t)$(ts(t) and tmgFlag(r,i,rp) and not ifSUB)..
   xwmg(r,i,rp,t) =e= tmarg(r,i,rp,t)*xw(r,i,rp,t) ;

*  Demand for TT services using m from r to rp for good i -- (E_qtmfsd (1829), QTRANS_MFSD (1951))

xmgmeq(m,r,i,rp,t)$(rs(r) and ts(t) and amgm(m,r,i,rp) ne 0 and not ifSUB)..
   xmgm(m,r,i,rp,t) =e= amgm(m,r,i,rp)*M_XWMG(r,i,rp,t)/lambdamg(m,r,i,rp,t) ;

*  The aggregate price of transporting i between r and rp --
*        (E_ptrans (1883), TRANSCOSTINDEX (2029))
*  Note--the price per transport mode is uniform globally

pwmgeq(r,i,rp,t)$(ts(t) and tmgFlag(r,i,rp) and not ifSUB)..
   pwmg(r,i,rp,t) =e= sum(m, amgm(m,r,i,rp)*ptmg(m,t)/lambdamg(m,r,i,rp,t)) ;

*  Global demand for TT services of type m -- (E_qtm (1916), TRANSDEMAND (1978))

xtmgeq(m,t)$(ts(t) and mFlag(m))..
   xtmg(m,t) =e= sum((r,i,rp), M_XMGM(m,r,i,rp,t)) ;

*  Allocation across regions -- (E_qst (1930), TRANSVCES (2040))

xatmgeq(r,m,tmg,t)$(rs(r) and ts(t) and xaFlag(r,m,tmg) ne 0)..
   xa(r,m,tmg,t) =e= alphaa(r,m,tmg,t)*xtmg(m,t)*(ptmg(m,t)/pa(r,m,tmg,t))**sigmamg(m) ;

*  The average global price of mode m -- (E_pt (1947), PTRANSPORT (1998))

ptmgeq(m,t)$(ts(t) and mFlag(m))..
   0 =e= (ptmg(m,t)**(1-sigmamg(m))
      - sum(tmg, sum(r, alphaa(r,m,tmg,t)*pa(r,m,tmg,t)**(1-sigmamg(m)))))
      $(sigmamg(m) ne 1)
      +  (axmg(m,t)*ptmg(m,t)
      - sum(tmg, prod(r$alphaa(r,m,tmg,t), (pa(r,m,tmg,t)/alphaa(r,m,tmg,t))**(alphaa(r,m,tmg,t)))))
      $(sigmamg(m) eq 1)
      + (ptmg(m,t)*xtmg(m,t) - (sum((r,tmg), pa(r,m,tmg,t)*xa(r,m,tmg,t))))$(0)
      ;

*  Bilateral FOB export prices -- (E_pfob (2005), EXPRICES (1763))

pefobeq(r,i,rp,t)$(rs(r) and ts(t) and xwFlag(r,i,rp) and not ifSUB)..
   pefob(r,i,rp,t) =e= (1 + exptx(r,i,rp,t) + etax(r,i,t))*pe(r,i,rp,t) ;

*  Border price of bilateral imports -- (E_pcif (2027), FOBCIF (2066))

pmcifeq(r,i,rp,t)$(rs(r) and ts(t) and xwFlag(r,i,rp) and not ifSUB)..
   pmcif(r,i,rp,t) =e= pefob(r,i,rp,t) + pwmg(r,i,rp,t)*tmarg(r,i,rp,t) ;

*  Calculate bilateral import prices tariff inclusive -- (E_pmds (2050), MKTPRICES (1797))

pmeq(r,i,rp,t)$(rs(r) and ts(t) and xwFlag(r,i,rp) and not ifSUB)..
   pm(r,i,rp,t) =e= (1 + imptx(r,i,rp,t) + mtax(rp,i,t))*pmcif(r,i,rp,t)/chipm(r,i,rp) ;

*  Goods market equilibrium
*  The bilateral trade equilibrium is directly substituted out.
*  N.B. Without the CET, the two market equilibrium conditions collapse to the
*        GTAP market condition, i.e. XDS(r,i)+sum(rp, XWD(r,i,rp)) = XS(r,i)

*  Domestic goods market equilibrium --
*     (E_qds (2096) & E_pds (2124), MKTCLDOM (2398))

pdeq(r,i,t)$(rs(r) and ts(t) and xdFlag(r,i))..
   xds(r,i,t) =e= sum(aa$alphad(r,i,aa,t), xd(r,i,aa,t)/xScale(r,aa)) ;

$ontext

*  Bilateral trade equilibrium condition is substituted out

peeq(r,i,t)$(rs(r) and ts(t) and xwFlag(r,i,rp))..
   xwd(r,i,rp,t) =e= xws(r,i,rp,t) ;
$offtext

*  -------------------------------------------------------------------------------------------------
*
*     Section 7 -- Factor supply and market equilibrium
*
*  -------------------------------------------------------------------------------------------------

*  Aggregate supply of mobile factors -- N/A

xfteq(r,fm,t)$(rs(r) and ts(t) and xftFlag(r,fm))..
   xft(r,fm,t) =e= aft(r,fm,t)*(pft(r,fm,t)/pabs(r,t))**etaf(r,fm) ;

*  Sectoral supply of factors -- ENDW_SUPPLY (2166)  and MKTCLENDWS (2487)
*                                for sluggish commodities, eq. condition not explicit

pfeq(r,fp,a,t)$(rs(r) and ts(t) and xfFlag(r,fp,a))..

*  CET expression for partially mobile factors -- (E_qes2 (2283))
*  N.B. We substitute out the supply = demand equation for each activity,
*       wrt to GTAP this is represented by equation E_peb

   0 =e= (xf(r,fp,a,t) - (xscale(r,a)*gf(r,fp,a,t)*xft(r,fp,t)
      *  (M_PFY(r,fp,a,t)/pft(r,fp,t))**omegaf(r,fp)))
*     *  (pf(r,fp,a,t)/pft(r,fp,t))**omegaf(r,fp)))
      $(fm(fp) and omegaf(r,fp) ne inf)

*  Law of one price for perfectly mobile factors -- (E_qes1 (2266))
      +  (M_PFY(r,fp,a,t) - pft(r,fp,t))
*     +  (pf(r,fp,a,t) - pft(r,fp,t))
      $(fm(fp) and omegaf(r,fp) eq inf)

*  Supply function (and equilibrium condition) for sector-specific factors (E_qes3 (2307))
      +  (xf(r,fp,a,t) - xscale(r,a)*gf(r,fp,a,t)*(M_PFY(r,fp,a,t)/pabs(r,t))**etaff(r,fp,a))
*     +  (xf(r,fp,a,t) - xscale(r,a)*gf(r,fp,a,t)*(pf(r,fp,a,t)/pabs(r,t))**etaff(r,fp,a))
      $(fnm(fp)) ;

*  Aggregate factor price -- (E_pe2 (2294), ENDW_PRICE (2152)) for sluggish commodities
*                         -- (E_pe1 (2261), MKTCLENDWM (2478)) for perfectly mobile commodities

pfteq(r,fm,t)$(rs(r) and ts(t) and xftFlag(r,fm))..

*  Aggregate factor price for partially mobile CET
   0 =e= (pft(r,fm,t)**(1+omegaf(r,fm))
      -   sum(a, gf(r,fm,a,t)*M_PFY(r,fm,a,t)**(1+omegaf(r,fm))))$(omegaf(r,fm) ne inf)
*     -   sum(a, gf(r,fm,a,t)*pf(r,fm,a,t)**(1+omegaf(r,fm))))$(omegaf(r,fm) ne inf)

*  Aggregation condition for fully mobile CET --
*     (E_pe1 (2261), MKTCLENDWM (2478)) for perfectly mobile commodities
      +  (xft(r,fm,t) - sum(a, xf(r,fm,a,t)/xScale(r,a)))$(omegaf(r,fm) eq inf)
      ;

*  Agents' price of factors -- (E_pfe (2323), MPFACTPRICE (1364) and SPFACTPRICE (1369))

pfaeq(r,fp,a,t)$(rs(r) and ts(t) and xfFlag(r,fp,a) and not ifSUB)..
   pfa(r,fp,a,t) =e= pf(r,fp,a,t)*(1 + fctts(r,fp,a,t) + fcttx(r,fp,a,t)) ;

pfyeq(r,fp,a,t)$(rs(r) and ts(t) and xfFlag(r,fp,a) and not ifSUB)..
   pfy(r,fp,a,t) =e= pf(r,fp,a,t)*(1 - kappaf(r,fp,a,t)) ;

*  -------------------------------------------------------------------------------------------------
*
*     Section 8 -- Allocation of global saving
*
*  -------------------------------------------------------------------------------------------------

*  Aggregate capital stock -- (E_kb (2402), KAPSVCES (1521)) (To be verified)
*  Non-normalized level of the capital stock

kstockeq(r,t)$(rs(r) and ts(t))..
   krat(r,t)*kstock(r,t) =e= sum(cap, xft(r,cap,t)) ;

*  End of period stock of capital -- (E_ke (2367), KEND (1581))

kapEndeq(r,t)$(rs(r) and ts(t))..
   kapEnd(r,t) =e= (1 - depr(r,t))*kstock(r,t) + xi(r,t) ;

*  Aggregate capital rate of return after tax --
*     (E_rental (2392), KAPRENTAL (1533) (to be verified))

arenteq(r,t)$(rs(r) and ts(t))..
   arent(r,t) =e= sum((a,cap),
                     (1-kappaf(r,cap,a,t))*pf(r,cap,a,t)*xf(r,cap,a,t)/xScale(r,a))
               /  kstock(r,t) ;

*  Net rate of return to capital -- (E_rorc (2397), RORCURRENT (1601))

rorceq(r,t)$(rs(r) and ts(t))..
   rorc(r,t) =e= arent(r,t)/pi(r,t) - fdepr(r,t) ;

*  Expected rate of return -- (E_rore (2430), ROREXPECTED (1620))

roreeq(r,t)$(rs(r) and ts(t))..
   rore(r,t) =e= rorc(r,t)*(kstock(r,t)/kapEnd(r,t))**RoRFlex(r,t) ;

*  Determination of capital flow -- (E_qinv (2459), RORGLOBAL (1669)) (to be verified)
*  Determines savf for all regions in the case of capFlex, for r-1 regions in all other cases

savfeq(r,t)$(rs(r) and ts(t))..
   0 =e= (risk(r,t)*rore(r,t) - rorg(t))
      $(RoRFlag eq capFlex)
      +  (xi(r,t) - depr(r,t)*kstock(r,t) - chiInv(r,t)*xigbl(t))
      $(RoRFlag eq capShrFix and not rres(r))
      +  (savf(r,t) - piGbl(t)*savfBar(r,t))
      $(RoRFlag eq capFix and not rres(r))
      +  (savf(r,t) - chif(r,t)*regY(r,t))
      $(RoRFlag eq capSFix and not rres(r))
      ;

*  Determination of RoRg -- (E_globalcgds (2488), GLOBALINV (1682)) (to be verified)
*  Determines RoRg as an average for all cases save capFlex

rorgeq(t)$(ts(t) and RoRFlag ne capFlex)..
   0 =e= (rorg(t) - sum(r, rore(r,t)*pi(r,t)*(xi(r,t) - depr(r,t)*kstock(r,t)))
                   / sum(rp, pi(rp,t)*(xi(rp,t) - depr(rp,t)*kstock(rp,t)))) ;

*  Determines nominal foreign savings as a share of regional income for
*  all cases except capSFix when chif is exogenous

chifeq(r,t)$(ts(t) and RoRFlag ne capSFix)..
   savf(r,t) =e= chif(r,t)*regY(r,t) ;

*  Determines Sf residually for all cases except capFlex
*  Determines RoRg for capFlex

capAccteq(t)$(ts(t))..
   0 =e= (sum(r, savf(r,t))) ;

* Nominal gross investment

yieq(r,t)$(rs(r) and ts(t) and not rres(r))..
   yi(r,t) =e= pi(r,t)*depr(r,t)*kstock(r,t) + rsav(r,t) + savf(r,t) ;

*  Global net investment -- GLOBINV (1682) (to be verified)

xigbleq(t)$ts(t)..
   xigbl(t) =e= sum(r, xi(r,t) - depr(r,t)*kstock(r,t)) ;

*  Price of global investment -- PRICGDS (1701) (to be verified)

pigbleq(t)$ts(t)..
   pigbl(t)*xigbl(t) =e= sum(r, pi(r,t)*(xi(r,t) - depr(r,t)*kstock(r,t))) ;

*  Price of savings -- SAVEPRICE (1721) (to be verified)

*  Calculate adjustment factor to make global savings and investment price line up

chiSaveeq(t)$ts(t)..
   chiSave(t) =e= sum((rp,t0), invwgt(rp,t)*pi(rp,t)/pi(rp,t0))
                 /  sum((rp,t0), savwgt(rp,t)*psave(rp,t)/psave(rp,t0)) ;

*  Price of savings equals investment price multiplied by adjustment factor

psaveeq(r,t)$(rs(r) and ts(t))..
   psave(r,t) =e= sum(t0, psave(r,t0)*chiSave(t)*pi(r,t)/pi(r,t0)) ;

*  Model prices

$macro mqabs(r,tp,tq) (sum((i,fd), pa(r,i,fd,tp)*xa(r,i,fd,tq)))

pabseq(r,t)$(rs(r) and ts(t))..
$iftheni "%simType%" == "compStat"
*  Always use baseyear
   pabs(r,t) =e= sum(t0, pabs(r,t0)
              *   sqrt((mqabs(r,t,t0)/mqabs(r,t0,t0))
              *        (mqabs(r,t,t)/mqabs(r,t0,t)))) ;
$else
   pabs(r,t) =e= pabs(r,t-1)
              *   sqrt((mqabs(r,t,t-1)/mqabs(r,t-1,t-1))
              *        (mqabs(r,t,t)/mqabs(r,t-1,t))) ;
$endif

$macro mqmuv(tp,tq) (sum((s,j,d)$(rmuv(s) and imuv(j)), M_PEFOB(s,j,d,tp)*xw(s,j,d,tq)))

pmuveq(t)$ts(t)..
$iftheni "%simType%" == "compStat"
*  Always use baseyear
   pmuv(t) =e= sum(t0, pmuv(t0)
            *     sqrt((mqmuv(t,t0)/mqmuv(t0,t0))
            *          (mqmuv(t,t)/mqmuv(t0,t)))) ;
$else
   pmuv(t) =e= pmuv(t-1)
            *     sqrt((mqmuv(t,t-1)/mqmuv(t-1,t-1))
            *          (mqmuv(t,t)/mqmuv(t-1,t))) ;
$endif

*  Regional index of factor prices

$macro mqfactr(r,tp,tq) (sum((fp,a), pf(r,fp,a,tp)*xf(r,fp,a,tq)/xscale(r,a)))

pfacteq(r,t)$ts(t)..
$iftheni "%simType%" == "compStat"
   pfact(r,t) =e= sum(t0, pfact(r,t0)
               *   sqrt((mqfactr(r,t,t0)/mqfactr(r,t0,t0))
               *        (mqfactr(r,t,t)/mqfactr(r,t0,t)))) ;
$else
   pfact(r,t) =e= pfact(r,t-1)
               *   sqrt((mqfactr(r,t,t-1)/mqfactr(r,t-1,t-1))
               *        (mqfactr(r,t,t)/mqfactr(r,t-1,t))) ;
$endif

$macro mqfactw(tp,tq) (sum((r,fp,a), \
    pf(r,fp,a,tp)*xf(r,fp,a,tq)/xscale(r,a)))

pwfacteq(t)$ts(t)..
$iftheni "%simType%" == "compStat"
   pwfact(t) =e= sum(t0, pwfact(t0)
              *   sqrt((mqfactw(t,t0)/mqfactw(t0,t0))
              *        (mqfactw(t,t)/mqfactw(t0,t)))) ;
$else
   pwfact(t) =e= pwfact(t-1)
              *   sqrt((mqfactw(t,t-1)/mqfactw(t-1,t-1))
              *        (mqfactw(t,t)/mqfactw(t-1,t))) ;
$endif

pnumeq(t)$ts(t)..
   pnum(t) =e= pwfact(t) ;

walraseq..
   walras =e= sum((r,t)$(rres(r) and ts(t)),
      yi(r,t) - (pi(r,t)*depr(r,t)*kstock(r,t) + rsav(r,t) + savf(r,t))) ;

* ------------------------------------------------------------------------------
*
*     Closure equations
*
* ------------------------------------------------------------------------------

dintxeq(r,i,aa,t)$(rs(r) and ts(t) and intxFlag(r,i,aa))..
   dintx(r,i,aa,t) =e= dintx0(r,i,aa) + dtxshft(r,i,aa,t) + rtxshft(r,aa,t) ;

mintxeq(r,i,aa,t)$(rs(r) and ts(t) and intxFlag(r,i,aa))..
   mintx(r,i,aa,t) =e= mintx0(r,i,aa) + mtxshft(r,i,aa,t) + rtxshft(r,aa,t) ;

ytaxshreq(r,gy,t)$(rs(r) and ts(t))..
   ytaxshr(r,gy,t) =e= ytax(r,gy,t)/regY(r,t) ;

gdpmpeq(r,t)$(rs(r) and ts(t))..
   gdpmp(r,t) =e= (sum((i,fd), pa(r,i,fd,t)*xa(r,i,fd,t))
               +   sum((i,rp), M_PEFOB(r,i,rp,t)*xw(r,i,rp,t) - M_PMCIF(rp,i,r,t)*xw(rp,i,r,t))) ;

*  Real GDP at market price -- using Fisher indexing

$macro mqgdp(tp,tq)  (sum((i,fd), pa(r,i,fd,tp)*xa(r,i,fd,tq)) + sum((i,rp), M_PEFOB(r,i,rp,tp)*xw(r,i,rp,tq) - M_PMCIF(rp,i,r,tp)*xw(rp,i,r,tq)))

rgdpmpeq(r,t)$(rs(r) and ts(t))..
$iftheni "%simType%" == "compStat"
   rgdpmp(r,t) =e= sum(t0, rgdpmp(r,t0)
                *    sqrt((gdpmp(r,t)/gdpmp(r,t0))*(mqgdp(t0,t)/mqgdp(t,t0)))) ;
$else
   rgdpmp(r,t) =e= rgdpmp(r,t-1)
                *    sqrt((gdpmp(r,t)/gdpmp(r,t-1))*(mqgdp(t-1,t)/mqgdp(t,t-1))) ;
$endif

pgdpmpeq(r,t)$(rs(r) and ts(t))..
   pgdpmp(r,t) =e= gdpmp(r,t)/rgdpmp(r,t) ;

*  Equivalent variation (E(p0,u))

eveq(r,h,t)$(rs(r) and ts(t) and (%utility% eq CDE))..
   sum(i$xaFlag(r,i,h), alphaa(r,i,h,t)*(uh(r,h,t)**(bh(r,i,t)*eh(r,i,t)))
          * (sum(t0, pa(r,i,h,t0))*Pop(r,t)/ev(r,h,t))**bh(r,i,t)) =e= 1 ;

*  Compensating variation (E(p,u0))

cveq(r,h,t)$(rs(r) and ts(t) and (%utility% eq CDE))..
   sum(i$xaFlag(r,i,h), alphaa(r,i,h,t)*(sum(t0, uh(r,h,t0))**(bh(r,i,t)*eh(r,i,t)))
          * (pa(r,i,h,t)*Pop(r,t)/cv(r,h,t))**bh(r,i,t)) =e= 1 ;

* ------------------------------------------------------------------------------
*
*     Dynamic equations
*
* ------------------------------------------------------------------------------

*  Top level uniform productivity shifter -- AOWORLD (1240)

axpeq(r,a,t)$(rs(r) and ts(t) and xpFlag(r,a))..
   axp(r,a,t) =e= axp(r,a,t-1)*(1 + axpsec(a,t) + axpreg(r,t) + axpall(r,a,t)) ;

*  ND bundle shifter -- no equivalent (TBV)

lambdandeq(r,a,t)$(rs(r) and ts(t) and ndFlag(r,a))..
   lambdand(r,a,t) =e= lambdand(r,a,t-1)*(1 + andsec(a,t) + andreg(r,t) + andall(r,a,t)) ;

*  VA bundle shifter -- AVAWORLD (1251)

lambdavaeq(r,a,t)$(rs(r) and ts(t) and vaFlag(r,a))..
   lambdava(r,a,t) =e= lambdava(r,a,t-1)*(1 + avasec(a,t) + avareg(r,t) + avaall(r,a,t)) ;

*  Factor demand technical change -- AFEWORLD (1382)

lambdafeq(r,fp,a,t)$(rs(r) and ts(t) and xfFlag(r,fp,a))..
   lambdaf(r,fp,a,t) =e= lambdaf(r,fp,a,t-1)
      * (1 + afecom(fp,t) + afesec(a,t) + afefac(r,fp,t)
      + afereg(r,t)$afeFlag(r,fp) + afeall(r,fp,a,t)) ;

*  Intermediate augmenting technical change -- AFWORLD (1281) with adjustments

lambdaioeq(r,i,a,t)$(rs(r) and ts(t) and xaFlag(r,i,a))..
   lambdaio(r,i,a,t) =e= lambdaio(r,i,a,t-1)
      *(1 + aiocom(i,t) + aiosec(a,t) + aioreg(r,t) + aioall(r,i,a,t)) ;

*  Real GDP growth

glcaleq(r,t)$(rs(r) and ts(t) and years(t) gt FirstYear)..
   rgdpmp(r,t) =e= (1 + ggdppc(r,t))*rgdpmp(r,t-1)*(pop(r,t)/pop(r,t-1)) ;

*  Labor productivity

afealleq(r,l,a,t)$(ifCal eq 1 and rs(r) and ts(t) and years(t) gt FirstYear and xfFlag(r,l,a))..
   afeall(r,l,a,t) =e= piadd(r,l,a,t) + pimlt(r,l,a,t)*gl(r,t) ;

*  Other equations

uedeq(r,i,j,h,t)$(rs(r) and ts(t) and xaFlag(r,i,h) ne 0 and xaFlag(r,j,h) and (%utility% eq CDE))..
   ued(r,i,j,t) =e= xcshr(r,i,h,t)*(-bh(r,i,t)
                 - (eh(r,i,t)*bh(r,i,t) - sum(jp, xcshr(r,jp,h,t)*eh(r,jp,t)*bh(r,jp,t)))
                 /  sum(jp, xcshr(r,jp,h,t)*eh(r,jp,t))) + kron(i,j)*(bh(r,i,t) - 1) ;

incelaseq(r,i,h,t)$(rs(r) and ts(t) and xaFlag(r,i,h) and (%utility% eq CDE))..
   incelas(r,i,t) =e= (eh(r,i,t)*bh(r,i,t) - sum(jp, xcshr(r,jp,h,t)*eh(r,jp,t)*bh(r,jp,t)))
                   /   sum(jp, xcshr(r,jp,h,t)*eh(r,jp,t))
                   -  (bh(r,i,t) - 1) + sum(jp, xcshr(r,jp,h,t)*bh(r,jp,t)) ;

cedeq(r,i,j,h,t)$(rs(r) and ts(t) and xaFlag(r,i,h) ne 0 and xaFlag(r,j,h) and (%utility% eq CDE))..
   ced(r,i,j,t) =e= ued(r,i,j,t) + xcshr(r,j,h,t) * incelas(r,i,t) ;

apeeq(r,i,j,h,t)$(rs(r) and ts(t) and xaFlag(r,i,h) ne 0 and xaFlag(r,j,h) and (%utility% eq CDE))..
   ape(r,i,j,t) =e= 1 - bh(r,j,t) - bh(r,i,t) + sum(jp, xcshr(r,jp,h,t)*bh(r,jp,t))
                 -  kron(i,j)*(1-bh(r,i,t))/xcshr(r,j,h,t) ;

model gtap /
   axpeq.axp, lambdandeq.lambdand, lambdavaeq.lambdava,
   ndeq.nd, vaeq.va, pxeq.px,
   lambdaioeq.lambdaio, pndeq.pnd, xapeq.xa,
   xeq.x, xpeq.xp, ppeq.pp, peq.p, pseq.ps,
   lambdafeq.lambdaf, xfeq.xf, pvaeq.pva,
   yTaxeq.ytax, yTaxToteq.ytaxtot, yTaxIndeq.ytaxind,
   factYeq.factY, regYeq.regY,
   phiPeq.phiP, phieq.phi, yceq.yc, ygeq.yg, rsaveq.rsav, uheq.uh, ugeq.ug, useq.us, ueq.u,
   zconseq.zcons, xcshreq.xcshr, xaceq.xa, pconseq.pcons,
   xageq.xa, pgeq.pg, xgeq.xg, xaieq.xa, pieq.pi, yieq.yi,
   pdpeq.pdp, pmpeq.pmp,  paeq.pa, xdeq.xd, xmeq.xm,
   xmteq.xmt, xweq.xw, pmteq.pmt, pmeq.pm,
*  xdseq.xds, xeteq.xet, xseq.xs, peeq.pe, peteq.pet, pefobeq.pefob,
   xdseq.xds, xeteq.xet, xseq, peeq.pe, peteq.pet, pefobeq.pefob,
   xwmgeq.xwmg, xmgmeq.xmgm, pwmgeq.pwmg, xtmgeq.xtmg, ptmgeq.ptmg, xatmgeq.xa, pmcifeq.pmcif,
   pdeq.pd,
*  xfteq.xft, pfeq.pf, pfteq.pft, pfaeq.pfa, pfyeq.pfy, kstockeq.kstock,
   xfteq.xft, pfeq.pf, pfteq, pfaeq.pfa, pfyeq.pfy, kstockeq.kstock,
   arenteq.arent, kapEndeq.kapEnd, rorceq.rorc, roreeq.rore, xieq.xi,
   savfeq, rorgeq.rorg, chifeq.chif, capAccteq,
   chiSaveeq.chiSave, psaveeq.psave, xigbleq.xigbl, pigbleq.pigbl,
   dintxeq.dintx, mintxeq.mintx, ytaxshreq.ytaxshr,
   gdpmpeq.gdpmp, rgdpmpeq.rgdpmp, pgdpmpeq.pgdpmp,
   pabseq.pabs, pmuveq.pmuv, pfacteq.pfact, pwfacteq.pwfact, pnumeq,
   eveq, cveq,
   walraseq
/ ;

gtap.holdfixed = 1 ;
gtap.scaleopt      = 1 ;
gtap.tolinfrep     = 1e-5 ;

*  Define dynamic models

model dynCal /
   gtap + glcaleq + afealleq.afeall
/ ;
dyncal.holdfixed = 1 ;
dyncal.scaleopt    = 1 ;
dyncal.tolinfrep   = 1e-5 ;

model dynGTAP /
   gtap + glcaleq.ggdppc
/ ;
dynGTAP.holdfixed = 1 ;
dynGTAP.scaleopt   = 1 ;
dynGTAP.tolinfrep  = 1e-5 ;

*  Define sub model used to calibrate the top level utility function

model betaCal / phieq.phi, yceq.betap, ygeq.betag, rsaveq.betas / ;
betaCal.holdfixed = 1 ;

* ------------------------------------------------------------------------------
*
*  Declare post-simulation parameters
*
* ------------------------------------------------------------------------------

parameters
   sam(r,is,js,t)
;

*  Initialize the model
* --------------------------------------------------------------------------------------------------
*
*  Initialize model variables
*
* --------------------------------------------------------------------------------------------------

* --------------------------------------------------------------------------------------------------
*
*  Initialize prices
*
* --------------------------------------------------------------------------------------------------

loop(t$t0(t),
   px.l(r,a,t)      = ifdebug*uniform(0.5,1.5) + (1 - ifDebug)*1 ;
   ps.l(r,i,t)      = ifdebug*uniform(0.5,1.5) + (1 - ifDebug)*1 ;
   pft.l(r,fm,t)    = ifdebug*uniform(0.5,1.5) + (1 - ifDebug)*1 ;
   if(1,
      pfy.l(r,fnm,a,t) = ifdebug*uniform(0.5,1.5) + (1 - ifDebug)*1 ;
   else
      pf.l(r,fnm,a,t)  = ifdebug*uniform(0.5,1.5) + (1 - ifDebug)*1 ;
   ) ;
   pa.l(r,i,aa,t)   = ifdebug*uniform(0.5,1.5) + (1 - ifDebug)*1 ;
   pg.l(r,t)        = ifdebug*uniform(0.5,1.5) + (1 - ifDebug)*1 ;
   pi.l(r,t)        = ifdebug*uniform(0.5,1.5) + (1 - ifDebug)*1 ;
   pmt.l(r,i,t)     = ifdebug*uniform(0.5,1.5) + (1 - ifDebug)*1 ;
   pnd.l(r,a,t)     = ifdebug*uniform(0.5,1.5) + (1 - ifDebug)*1 ;
   pva.l(r,a,t)     = ifdebug*uniform(0.5,1.5) + (1 - ifDebug)*1 ;
   ptmg.l(m,t)      = ifdebug*uniform(0.5,1.5) + (1 - ifDebug)*1 ;
) ;

loop(t$(not t0(t)),
   loop(t0,
      px.l(r,a,t)      = px.l(r,a,t0) ;
      ps.l(r,i,t)      = ps.l(r,i,t0) ;
      pft.l(r,fm,t)    = pft.l(r,fm,t0) ;
      if(1,
         pfy.l(r,fnm,a,t) = pfy.l(r,fnm,a,t0) ;
      else
         pf.l(r,fnm,a,t)  = pf.l(r,fnm,a,t0) ;
      ) ;
      pa.l(r,i,aa,t)   = pa.l(r,i,aa,t0) ;
      pg.l(r,t)        = pg.l(r,t0) ;
      pi.l(r,t)        = pi.l(r,t0) ;
      pmt.l(r,i,t)     = pmt.l(r,i,t0) ;
      pnd.l(r,a,t)     = pnd.l(r,a,t0) ;
      pva.l(r,a,t)     = pva.l(r,a,t0) ;
      ptmg.l(m,t)      = ptmg.l(m,t0) ;
   ) ;
) ;

pd.l(r,i,t)     = ps.l(r,i,t) ;
pabs.l(r,t)     = 1 ;
pmuv.l(t)       = 1 ;
pnum.l(t)       = 1 ;
pfact.l(r,t)    = 1 ;
pwfact.l(t)     = 1 ;

* --------------------------------------------------------------------------------------------------
*
*     Initialize Armington matrices
*
* --------------------------------------------------------------------------------------------------

*  Firm demand

xd.l(r,i,a,t) = sum((i0,a0)$(mapi0(i0,i) and mapa0(a0,a)), inScale*vdfb(i0,a0,r))/pd.l(r,i,t) ;
xm.l(r,i,a,t) = sum((i0,a0)$(mapi0(i0,i) and mapa0(a0,a)), inScale*vmfb(i0,a0,r))/pmt.l(r,i,t) ;

dintx.fx(r,i,a,t)$xd.l(r,i,a,t)
   = sum((i0,a0)$(mapi0(i0,i) and mapa0(a0,a)), inScale*(vdfp(i0,a0,r) - vdfb(i0,a0,r)))
   / (pd.l(r,i,t)*xd.l(r,i,a,t)) ;
mintx.fx(r,i,a,t)$xm.l(r,i,a,t)
   = sum((i0,a0)$(mapi0(i0,i) and mapa0(a0,a)), inScale*(vmfp(i0,a0,r) - vmfb(i0,a0,r)))
   / (pmt.l(r,i,t)*xm.l(r,i,a,t)) ;

*  Private demand

xd.l(r,i,h,t) = sum(i0$mapi0(i0,i), inScale*vdpb(i0,r))/pd.l(r,i,t) ;
xm.l(r,i,h,t) = sum(i0$mapi0(i0,i), inScale*vmpb(i0,r))/pmt.l(r,i,t) ;

dintx.fx(r,i,h,t)$xd.l(r,i,h,t)
   = sum(i0$mapi0(i0,i), inScale*(vdpp(i0,r) - vdpb(i0,r)))
   / (pd.l(r,i,t)*xd.l(r,i,h,t)) ;
mintx.fx(r,i,h,t)$xm.l(r,i,h,t)
   = sum(i0$mapi0(i0,i), inScale*(vmpp(i0,r) - vmpb(i0,r)))
   / (pmt.l(r,i,t)*xm.l(r,i,h,t)) ;

*  Government demand

xd.l(r,i,gov,t) = sum(i0$mapi0(i0,i), inScale*vdgb(i0,r))/pd.l(r,i,t) ;
xm.l(r,i,gov,t) = sum(i0$mapi0(i0,i), inScale*vmgb(i0,r))/pmt.l(r,i,t) ;

dintx.fx(r,i,gov,t)$xd.l(r,i,gov,t)
   = sum(i0$mapi0(i0,i), inScale*(vdgp(i0,r) - vdgb(i0,r)))
   / (pd.l(r,i,t)*xd.l(r,i,gov,t)) ;
mintx.fx(r,i,gov,t)$xm.l(r,i,gov,t)
   = sum(i0$mapi0(i0,i), inScale*(vmgp(i0,r) - vmgb(i0,r)))
   / (pmt.l(r,i,t)*xm.l(r,i,gov,t)) ;

*  Investment demand

xd.l(r,i,inv,t) = sum(i0$mapi0(i0,i), inScale*vdib(i0,r))/pd.l(r,i,t) ;
xm.l(r,i,inv,t) = sum(i0$mapi0(i0,i), inScale*vmib(i0,r))/pmt.l(r,i,t) ;

dintx.fx(r,i,inv,t)$xd.l(r,i,inv,t)
   = sum(i0$mapi0(i0,i), inScale*(vdip(i0,r) - vdib(i0,r)))
   / (pd.l(r,i,t)*xd.l(r,i,inv,t)) ;
mintx.fx(r,i,inv,t)$xm.l(r,i,inv,t)
   = sum(i0$mapi0(i0,i), inScale*(vmip(i0,r) - vmib(i0,r)))
   / (pmt.l(r,i,t)*xm.l(r,i,inv,t)) ;

*  Domestic supply of margin services

xd.l(r,i,tmg,t) = sum(i0$mapi0(i0,i), inScale*vst(i0,r))/pd.l(r,i,t) ;
xm.l(r,i,tmg,t) = 0 ;

dintx.fx(r,i,tmg,t)$xd.l(r,i,tmg,t) = 0 ;
mintx.fx(r,i,tmg,t)$xm.l(r,i,tmg,t) = 0 ;

*  End user prices of goods

pdp.l(r,i,aa,t) = pd.l(r,i,t)*(1 + dintx.l(r,i,aa,t)) ;
pmp.l(r,i,aa,t) = pmt.l(r,i,t)*(1 + mintx.l(r,i,aa,t)) ;

*  Armington demand

xa.l(r,i,aa,t)  = (pdp.l(r,i,aa,t)*xd.l(r,i,aa,t)
                +  pmp.l(r,i,aa,t)*xm.l(r,i,aa,t))/pa.l(r,i,aa,t) ;

* --------------------------------------------------------------------------------------------------
*
* Production module initialization
*
* --------------------------------------------------------------------------------------------------

*  Initialize factor prices and volumes

*  CET decision is based on after tax remuneration --> set pfy = pft ;
*  PFY for sector-specific factors initialized above

if(1,
   pfy.l(r,fm,a,t)    = pft.l(r,fm,t) ;
   kappaf.l(r,fp,a,t) = inscale*(sum(a0$mapa0(a0,a), EVFB(fp,a0,r))) ;
   kappaf.fx(r,fp,a,t)$kappaf.l(r,fp,a,t)
                      = inscale*(sum(a0$mapa0(a0,a), EVFB(fp,a0,r) - EVOS(fp,a0,r)))
                      /    kappaf.l(r,fp,a,t) ;
   pf.l(r,fp,a,t)     = pfy.l(r,fp,a,t)/(1 - kappaf.l(r,fp,a,t)) ;
   xf.l(r,fp,a,t)     = sum(a0$mapa0(a0,a), inScale*evfb(fp,a0,r)) / pf.l(r,fp,a,t) ;
   xft.l(r,fm,t)      = sum(a, pfy.l(r,fm,a,t)*xf.l(r,fm,a,t)) / pft.l(r,fm,t) ;
else
   pf.l(r,fm,a,t)     = pft.l(r,fm,t) ;
   kappaf.l(r,fp,a,t) = inscale*(sum(a0$mapa0(a0,a), EVFB(fp,a0,r))) ;
   kappaf.fx(r,fp,a,t)$kappaf.l(r,fp,a,t)
                      = inscale*(sum(a0$mapa0(a0,a), EVFB(fp,a0,r) - EVOS(fp,a0,r)))
                      /    kappaf.l(r,fp,a,t) ;
   pfy.l(r,fp,a,t)    = pf.l(r,fp,a,t)*(1 - kappaf.l(r,fp,a,t)) ;
   xf.l(r,fp,a,t)     = sum(a0$mapa0(a0,a), inScale*evfb(fp,a0,r)) / pf.l(r,fp,a,t) ;
   xft.l(r,fm,t)      = sum(a, pf.l(r,fm,a,t)*xf.l(r,fm,a,t)) / pft.l(r,fm,t) ;
) ;

fctts.fx(r,fp,a,t)$xf.l(r,fp,a,t)
   = -sum(a0$mapa0(a0,a), inScale*fbep(fp,a0,r))/(pf.l(r,fp,a,t)*xf.l(r,fp,a,t)) ;
fcttx.fx(r,fp,a,t)$xf.l(r,fp,a,t)
   =  sum(a0$mapa0(a0,a), inScale*ftrv(fp,a0,r))/(pf.l(r,fp,a,t)*xf.l(r,fp,a,t)) ;
pfa.l(r,fp,a,t) = pf.l(r,fp,a,t)*(1 + fctts.l(r,fp,a,t) + fcttx.l(r,fp,a,t)) ;

xp.l(r,a,t) = (sum(i, pdp.l(r,i,a,t)*xd.l(r,i,a,t) + pmp.l(r,i,a,t)*xm.l(r,i,a,t))
            +  sum(fp, pfa.l(r,fp,a,t)*xf.l(r,fp,a,t)))/px.l(r,a,t) ;

xScale(r,aa) = 1 ;

loop(t0,
   xpFlag(r,a)$(xp.l(r,a,t0) ne 0) = 1 ;
   xpFlag(r,a)$xpFlag(r,a) = xpScale*10**(-round(log10(xp.l(r,a,t0)))) ;
   xScale(r,a)$xpFlag(r,a) = xpFlag(r,a) ;
) ;

if(0, xScale(r,aa) = 1 ; ) ;

loop(t0,
   xaFlag(r,i,aa)$xa.l(r,i,aa,t0) = 1 ;
) ;

nd.l(r,a,t) = sum(i, pa.l(r,i,a,t)*xa.l(r,i,a,t))/pnd.l(r,a,t) ;
loop(t0,
   ndFlag(r,a)$nd.l(r,a,t0) = 1 ;
) ;

va.l(r,a,t)    = sum(fp, pfa.l(r,fp,a,t)*xf.l(r,fp,a,t))/pva.l(r,a,t) ;
loop(t0,
   vaFlag(r,a)$va.l(r,a,t0) = 1 ;
   xfFlag(r,fp,a)$xf.l(r,fp,a,t0) = 1 ;
) ;

*  Tech parameters

axp.l(r,a,t)        = 1 ;
axpsec.fx(a,t)      = 0 ;
axpreg.fx(r,t)      = 0 ;
axpall.fx(r,a,t)    = 0 ;

lambdand.l(r,a,t)   = 1 ;
andsec.fx(a,t)      = 0 ;
andreg.fx(r,t)      = 0 ;
andall.fx(r,a,t)    = 0 ;

lambdava.l(r,a,t)   = 1 ;
avasec.fx(a,t)      = 0 ;
avareg.fx(r,t)      = 0 ;
avaall.fx(r,a,t)    = 0 ;

lambdaio.l(r,i,a,t) = 1 ;
aiocom.fx(i,t)      = 0 ;
aiosec.fx(a,t)      = 0 ;
aioreg.fx(r,t)      = 0 ;
aioall.fx(r,i,a,t)  = 0 ;

lambdaf.l(r,fp,a,t) = 1 ;
afecom.fx(fp,t)     = 0 ;
afesec.fx(a,t)      = 0 ;
afereg.fx(r,t)      = 0 ;
afefac.fx(r,fp,t)   = 0 ;
afeall.fx(r,fp,a,t) = 0 ;
*  Make labor augmenting by default ;
afeFlag(r,l)        = yes ;

* --------------------------------------------------------------------------------------------------
*
* Private demand module initialization
*
* --------------------------------------------------------------------------------------------------

pop.fx(r,t) = pop0(r) ;

loop(h,

   yc.l(r,t) = sum(i, pa.l(r,i,h,t)*xa.l(r,i,h,t)) ;

   xcshr.l(r,i,h,t) = pa.l(r,i,h,t)*xa.l(r,i,h,t)/yc.l(r,t) ;

   pcons.l(r,t) = sum(i, xcshr.l(r,i,h,t)*pa.l(r,i,h,t)) ;

   uh.l(r,h,t) = 1 ;

   ev.l(r,h,t) = yc.l(r,t) ;
   cv.l(r,h,t) = yc.l(r,t) ;

) ;

* --------------------------------------------------------------------------------------------------
*
* Public demand module initialization
*
* --------------------------------------------------------------------------------------------------

loop(gov,
   yg.l(r,t) = sum(i, pa.l(r,i,gov,t)*xa.l(r,i,gov,t)) ;
   xg.l(r,t) = yg.l(r,t)/pg.l(r,t) ;
   ug.l(r,t) = 1 ;
) ;

* --------------------------------------------------------------------------------------------------
*
* Investment demand module initialization
*
* --------------------------------------------------------------------------------------------------

loop(inv,
   yi.l(r,t)    = sum(i, pa.l(r,i,inv,t)*xa.l(r,i,inv,t)) ;
   xi.l(r,t)    = yi.l(r,t)/pi.l(r,t) ;
   us.l(r,t)    = 1 ;
) ;

* --------------------------------------------------------------------------------------------------
*
*  Make module
*
* --------------------------------------------------------------------------------------------------

*  Set 'pp' to ps as it is more likely that demand has perfect substitutes than
*  supply

*  Calculate x tax-inclusive

x.l(r,a,i,t) = inScale*sum((a0,i0)$(mapa0(a0,a) and mapi0(i0,i)), makb(i0,a0,r)) ;
loop(t0,
   xFlag(r,a,i)$x.l(r,a,i,t0) = 1 ;
) ;

prdtx.l(r,a,i,t) = inScale*sum((a0,i0)$(mapa0(a0,a) and mapi0(i0,i)), maks(i0,a0,r)) ;
prdtx.l(r,a,i,t)$prdtx.l(r,a,i,t) = x.l(r,a,i,t)/prdtx.l(r,a,i,t) - 1 ;
x.l(r,a,i,t)$xFlag(r,a,i) = x.l(r,a,i,t) / ps.l(r,i,t) ;
p.l(r,a,i,t)  = (ps.l(r,i,t)/(1+prdtx.l(r,a,i,t)))$xFlag(r,a,i)
              + 1$(not xFlag(r,a,i)) ;
pp.l(r,a,i,t) = (1+prdtx.l(r,a,i,t))*p.l(r,a,i,t) ;

xs.l(r,i,t)  = sum(a, pp.l(r,a,i,t)*x.l(r,a,i,t))/ps.l(r,i,t) ;

* --------------------------------------------------------------------------------------------------
*
*  Trade module
*
* --------------------------------------------------------------------------------------------------

*  Allow for the possibility of perfect transformation

pet.l(r,i,t)   = ps.l(r,i,t) ;
pd.l(r,i,t)    = ps.l(r,i,t) ;
pe.l(r,i,rp,t) = pet.l(r,i,t) ;

xw.l(r,i,rp,t) = sum(i0$mapi0(i0,i), inScale*VXSB(i0, r, rp))/pe.l(r,i,rp,t) ;
loop(t0,
   xwFlag(r,i,rp)$xw.l(r,i,rp,t0) = 1 ;
) ;
etax.fx(r,i,t) = 0 ;
exptx.fx(r,i,rp,t)$xwFlag(r,i,rp)
   = sum(i0$mapi0(i0,i), inScale*(VFOB(i0, r, rp)-VXSB(i0, r, rp)))
   / (pe.l(r,i,rp,t)*xw.l(r,i,rp,t)) ;
pefob.l(r,i,rp,t)$xwFlag(r,i,rp)  = (1 + exptx.l(r,i,rp,t))*pe.l(r,i,rp,t) ;

pwmg.l(r,i,rp,t) = 1 ;
tmarg.fx(r,i,rp,t)$xwFlag(r,i,rp)
   = sum(i0$mapi0(i0,i), inScale*(VCIF(i0, r, rp)-VFOB(i0, r, rp)))
   / (xw.l(r,i,rp,t)*pwmg.l(r,i,rp,t)) ;

loop(t0,
   tmgFlag(r,i,rp)$tmarg.l(r,i,rp,t0) = 1 ;
) ;

pmCIF.l(r,i,rp,t)$xwFlag(r,i,rp)
   = (pefob.l(r,i,rp,t) + pwmg.l(r,i,rp,t)*tmarg.l(r,i,rp,t)) ;

imptx.fx(rp,i,r,t)$xwFlag(rp,i,r)
   = sum(i0$mapi0(i0,i), inScale*(VMSB(i0, rp, r)-VCIF(i0, rp, r)))
   / (pmCIF.l(rp,i,r,t)*xw.l(rp,i,r,t)) ;
loop(t0,
   chipm(rp,i,r)$xwFlag(rp,i,r)    = (1 + imptx.l(rp,i,r,t0))*pmCIF.l(rp,i,r,t0) ;
) ;
if(1,
   pm.l(r,i,rp,t) = chipm(r,i,rp) ;
   chipm(r,i,rp)   = 1 ;
else
   pm.l(r,i,rp,t)  = 1 ;
) ;

mtax.fx(rp,i,t) = 0 ;
lambdam.fx(rp,i,r,t) = 1 ;

xmt.l(r,i,t) = sum(aa, xm.l(r,i,aa,t)) ;
xds.l(r,i,t) = sum(aa, xd.l(r,i,aa,t)) ;

xet.l(r,i,t) = sum(rp, pe.l(r,i,rp,t)*xw.l(r,i,rp,t)) / pet.l(r,i,t) ;
xet.l(r,i,t) = (ps.l(r,i,t)*xs.l(r,i,t) - pd.l(r,i,t)*xds.l(r,i,t))/pet.l(r,i,t) ;

loop(t0,
   xsFlag(r,i)$xs.l(r,i,t0)   = 1 ;
   xdFlag(r,i)$xds.l(r,i,t0)  = 1 ;
   xmtFlag(r,i)$xmt.l(r,i,t0) = 1 ;
   xetFlag(r,i)$xet.l(r,i,t0) = 1 ;
) ;

* --------------------------------------------------------------------------------------------------
*
*  Margins module
*
* --------------------------------------------------------------------------------------------------

ptmg.l(m,t) = 1 ;
loop(tmg,
   xtmg.l(m,t) = sum(r, pa.l(r,m,tmg,t)*xa.l(r,m,tmg,t)) / ptmg.l(m,t) ;
   xwmg.l(r,i,rp,t) = tmarg.l(r,i,rp,t)*xw.l(r,i,rp,t) ;
   xmgm.l(m,r,i,rp,t)
      = sum((m0,i0)$(mapi0(m0,m) and mapi0(i0,i)), inScale*VTWR(m0,i0,r,rp)) / ptmg.l(m,t) ;
   pwmg.l(r,i,rp,t)$xwmg.l(r,i,rp,t)
      = sum(m, ptmg.l(m,t)*xmgm.l(m,r,i,rp,t)) / xwmg.l(r,i,rp,t) ;
) ;

loop(t0,
   mFlag(m)$xtmg.l(m,t0) = 1 ;
) ;

lambdamg.fx(m,r,i,rp,t) = 1 ;

* --------------------------------------------------------------------------------------------------
*
*  Income distribution
*
* --------------------------------------------------------------------------------------------------

YTAX.l(r,"pt",t) = sum((a,i), prdtx.l(r,a,i,t)*p.l(r,a,i,t)*x.l(r,a,i,t)) ;
YTAX.l(r,"fc",t) = sum((i,a), dintx.l(r,i,a,t)*pd.l(r,i,t)*xd.l(r,i,a,t)
                 +            mintx.l(r,i,a,t)*pmt.l(r,i,t)*xm.l(r,i,a,t)) ;
YTAX.l(r,"pc",t) = sum((i,h), dintx.l(r,i,h,t)*pd.l(r,i,t)*xd.l(r,i,h,t)
                 +            mintx.l(r,i,h,t)*pmt.l(r,i,t)*xm.l(r,i,h,t)) ;
YTAX.l(r,"gc",t) = sum((i,gov), dintx.l(r,i,gov,t)*pd.l(r,i,t)*xd.l(r,i,gov,t)
                 +              mintx.l(r,i,gov,t)*pmt.l(r,i,t)*xm.l(r,i,gov,t)) ;
YTAX.l(r,"ic",t) = sum((i,inv), dintx.l(r,i,inv,t)*pd.l(r,i,t)*xd.l(r,i,inv,t)
                 +              mintx.l(r,i,inv,t)*pmt.l(r,i,t)*xm.l(r,i,inv,t)) ;
YTAX.l(r,"et",t) = sum((i,rp), (exptx.l(r,i,rp,t) + etax.l(r,i,t))*pe.l(r,i,rp,t)*xw.l(r,i,rp,t)) ;
YTAX.l(r,"mt",t) = sum((i,rp), (imptx.l(rp,i,r,t)
                 +   mtax.l(r,i,t))*pmcif.l(rp,i,r,t)*xw.l(rp,i,r,t)) ;
YTAX.l(r,"ft",t) = sum((fp,a), fcttx.l(r,fp,a,t)*pf.l(r,fp,a,t)*xf.l(r,fp,a,t)) ;
YTAX.l(r,"fs",t) = sum((fp,a), fctts.l(r,fp,a,t)*pf.l(r,fp,a,t)*xf.l(r,fp,a,t)) ;

YTAX.l(r,"dt",t) = sum((a,fp), kappaf.l(r,fp,a,t)*pf.l(r,fp,a,t)*xf.l(r,fp,a,t)) ;

yTaxTot.l(r,t)   = sum(gy, ytax.l(r,gy,t)) ;
yTaxInd.l(r,t)   = yTaxTot.l(r,t) - ytax.l(r,"dt",t) ;
kstock.l(r,t)    = inScale*VKB(r) ;
fdepr(r,t)       = inScale*VDEP(r)/(pi.l(r,t)*kstock.l(r,t)) ;
depr(r,t)        = fdepr(r,t) ;
loop(cap,
   krat(r,t)     = xft.l(r,cap,t)/kstock.l(r,t) ;
) ;

loop((h,inv,gov),
   rsav.l(r,t) = inScale*SAVE(r) ;
   savf.l(r,t) = sum((i,rp), pmCIF.l(rp,i,r,t)*xw.l(rp,i,r,t) - peFOB.l(r,i,rp,t)*xw.l(r,i,rp,t))
               - sum(i0, inScale*vst(i0,r)) ;
) ;

work = sum((r,t0)$(not rres(r)), savf.l(r,t0)) ;
savf.l(rres,t) = -work ;

xigbl.l(t)     = sum(r, xi.l(r,t) - depr(r,t)*kstock.l(r,t)) ;
chiInv.l(r,t)  = (xi.l(r,t) - depr(r,t)*kstock.l(r,t))/xigbl.l(t) ;
pigbl.l(t)     = sum(r, pi.l(r,t)*(xi.l(r,t) - depr(r,t)*kstock.l(r,t)))/xigbl.l(t) ;
invwgt(r,t)    = pi.l(r,t)*(xi.l(r,t) - depr(r,t)*kstock.l(r,t))
               / sum(rp, pi.l(rp,t)*(xi.l(rp,t) - depr(rp,t)*kstock.l(rp,t))) ;
savwgt(r,t)    = rsav.l(r,t) / sum(rp, rsav.l(rp,t)) ;
chiSave.l(t)   = 1 ;
psave.l(r,t)   = 1 ;
factY.l(r,t)   = sum((fp,a), pf.l(r,fp,a,t)*xf.l(r,fp,a,t)) - fdepr(r,t)*pi.l(r,t)*kstock.l(r,t) ;
regY.l(r,t)    = factY.l(r,t) + yTaxInd.l(r,t) ;
chif.l(r,t)    = savf.l(r,t) / regY.l(r,t) ;

savfBar(r,t)   = savf.l(r,t)/pigbl.l(t) ;

* --------------------------------------------------------------------------------------------------
*
*  Emissions module
*
* --------------------------------------------------------------------------------------------------

*  Production emissions

emid.l(r,i,a,t) = sum((i0,a0)$(mapi0(i0,i) and mapa0(a0,a)), mdf(i0, a0, r)) ;
emim.l(r,i,a,t) = sum((i0,a0)$(mapi0(i0,i) and mapa0(a0,a)), mmf(i0, a0, r)) ;

*  Household emissions

emid.l(r,i,h,t) = sum(i0$mapi0(i0,i), mdp(i0, r)) ;
emim.l(r,i,h,t) = sum(i0$mapi0(i0,i), mmp(i0, r)) ;

*  Government emissions

emid.l(r,i,gov,t) = sum(i0$mapi0(i0,i), mdg(i0, r)) ;
emim.l(r,i,gov,t) = sum(i0$mapi0(i0,i), mmg(i0, r)) ;

*  Investment emissions

emid.l(r,i,inv,t) = sum(i0$mapi0(i0,i), mdi(i0, r)) ;
emim.l(r,i,inv,t) = sum(i0$mapi0(i0,i), mmi(i0, r)) ;

* --------------------------------------------------------------------------------------------------
*
*  Initialize model parameters
*
* --------------------------------------------------------------------------------------------------

loop(t0,

*  sigmap is top level subsitution elasticity, by default equal to esubt
*  use production weights

   tvom(a0,r) = sum(i0, vdfp(i0,a0,r) + vmfp(i0,a0,r)) + sum(fp, evfp(fp,a0,r)) ;
   sigmap(r,a)$(sigmap(r,a) eq na and xp.l(r,a,t0))
      = sum(a0$mapa0(a0,a), tvom(a0,r)*esubt(a0,r))/sum(a0$mapa0(a0,a), tvom(a0,r)) ;

*  sigmand by default is equal to esubc

   tvom(a0,r) = sum(i0, vdfp(i0,a0,r) + vmfp(i0,a0,r)) ;
   sigmand(r,a)$(sigmand(r,a) eq na and nd.l(r,a,t0))
      = sum(a0$mapa0(a0,a), tvom(a0,r)*esubc(a0,r))/sum(a0$mapa0(a0,a), tvom(a0,r)) ;

*  sigmav is subsitution across factors, by default equal to esubva
*  use value added weights
   tvom(a0,r) = sum(fp, evfp(fp,a0,r)) ;
   sigmav(r,a)$(sigmav(r,a) eq na and va.l(r,a,t0))
      = sum(a0$mapa0(a0,a), tvom(a0,r)*esubva(a0,r))/sum(a0$mapa0(a0,a), tvom(a0,r)) ;

*  sigmam is region and agent specific, by default set to esubd

   sigmam(r,i,a)$(sigmam(r,i,a) eq na and xa.l(r,i,a,t0))
      = sum((i0,a0)$(mapi0(i0,i) and mapa0(a0,a)), (vdfp(i0,a0,r)+vmfp(i0,a0,r))*esubd(i0,r))
      / sum((i0,a0)$(mapi0(i0,i) and mapa0(a0,a)), (vdfp(i0,a0,r)+vmfp(i0,a0,r))) ;
   sigmam(r,i,h)$(sigmam(r,i,h) eq na and xa.l(r,i,h,t0))
      = sum(i0$mapi0(i0,i), (vdpp(i0,r)+vmpp(i0,r))*esubd(i0,r))
      / sum(i0$mapi0(i0,i), (vdpp(i0,r)+vmpp(i0,r))) ;
   sigmam(r,i,gov)$(sigmam(r,i,gov) eq na and xa.l(r,i,gov,t0))
      = sum(i0$mapi0(i0,i), (vdgp(i0,r)+vmgp(i0,r))*esubd(i0,r))
      / sum(i0$mapi0(i0,i), (vdgp(i0,r)+vmgp(i0,r))) ;
   sigmam(r,i,inv)$(sigmam(r,i,inv) eq na and xa.l(r,i,inv,t0))
      = sum(i0$mapi0(i0,i), (vdip(i0,r)+vmip(i0,r))*esubd(i0,r))
      / sum(i0$mapi0(i0,i), (vdip(i0,r)+vmip(i0,r))) ;

*  sigmam for trade margins does not exist in the standard GTAP model and is mostly
*  irrelevant since there are no imports for this activity. Set it to the investment elasticity

   sigmam(r,i,tmg)$(sigmam(r,i,tmg)) = sum(inv, sigmam(r,i,inv)) ;

*  sigmaw is second level Armington subsitution elasticity, by default equal to esubm
*  use import weights

   sigmaw(r,i)$(sigmaw(r,i) eq na and xmt.l(r,i,t0))
      = sum((i0,rp)$mapi0(i0,i), vcif(i0, rp, r)*esubm(i0,r))
      / sum((i0,rp)$mapi0(i0,i), vcif(i0, rp, r)) ;

*  eh0 and bh0 are the CDE expansion and substitution parameters, by default equal
*  to incpar and subpar respectively. Use consumption weights

   loop(h,
      eh0(r,i)$(eh0(r,i) eq na and xa.l(r,i,h,t0))
         = sum(i0$mapi0(i0,i), incpar(i0,r)*(vdpp(i0,r) + vmpp(i0,r)))
         / sum(i0$mapi0(i0,i), (vdpp(i0,r) + vmpp(i0,r))) ;
      bh0(r,i)$(bh0(r,i) eq na and xa.l(r,i,h,t0))
         = sum(i0$mapi0(i0,i), subpar(i0,r)*(vdpp(i0,r) + vmpp(i0,r)))
         / sum(i0$mapi0(i0,i), (vdpp(i0,r) + vmpp(i0,r))) ;
   ) ;

*  The GEMPACK version assumes CET elasticities are negative

   omegaf(r,fp)$(omegaf(r,fp) eq na) = -etrae(fp,r) ;
) ;

*  At exactly 1 the power-form price equations pxeq, pndeq and pvaeq reduce to
*  1 = 1 and stop pinning their price (altertax sets all three to 1, #192).
*  Same treatment as sigmag, sigmai and sigmamg below.

sigmap(r,a)$(sigmap(r,a) eq 1)   = 1.01 ;
sigmand(r,a)$(sigmand(r,a) eq 1) = 1.01 ;
sigmav(r,a)$(sigmav(r,a) eq 1)   = 1.01 ;

$ontext
*  DvdM--12-Dec-2016
*  Aggregation is now done in aggregation facility

loop(t0,

*  sigmap is top level subsitution elasticity, by default equal to esubt
*  use production weights

   sigmap(r,a)$(sigmap(r,a) eq na and xp.l(r,a,t0)) = esubt(a,r) ;

*  sigmand by default is equat to sigmap

   sigmand(r,a)$(sigmand(r,a) eq na) = sigmap(r,a) ;

*  sigmav is subsitution across factors, by default equal to esubva
*  use value added weights

   sigmav(r,a)$(sigmav(r,a) eq na and va.l(r,a,t0)) = esubva(a,r) ;

*  sigmam is region and agent specific, by default set to esubd

   sigmam(r,i,a)$(sigmam(r,i,a) eq na and xa.l(r,i,a,t0)) = esubd(i,r) ;
   sigmam(r,i,h)$(sigmam(r,i,h) eq na and xa.l(r,i,h,t0)) = esubd(i,r) ;
   sigmam(r,i,gov)$(sigmam(r,i,gov) eq na and xa.l(r,i,gov,t0)) = esubd(i,r) ;
   sigmam(r,i,inv)$(sigmam(r,i,inv) eq na and xa.l(r,i,inv,t0)) = esubd(i,r) ;

*  sigmam for trade margins does not exist in the standard GTAP model and is mostly
*  irrelevant since there are no imports for this activity. Set it to the investment elasticity

   sigmam(r,i,tmg)$(sigmam(r,i,tmg)) = sum(inv, sigmam(r,i,inv)) ;

*  sigmaw is second level Armington subsitution elasticity, by default equal to esubm
*  use import weights

   sigmaw(r,i)$(sigmaw(r,i) eq na and xmt.l(r,i,t0)) = esubm(i,r) ;

*  eh0 and bh0 are the CDE expansion and substitution parameters, by default equal
*  to incpar and subpar respectively. Use consumption weights

   loop(h,
*     If we don't have overrides, then aggregate
      eh0(r,i)$(eh0(r,i) eq na) = incpar(i,r) ;
      bh0(r,i)$(bh0(r,i) eq na) = subpar(i,r) ;
   ) ;
) ;
$offtext

* --------------------------------------------------------------------------------------------------
*
*  Income allocation module
*
* --------------------------------------------------------------------------------------------------

eh.fx(r,i,t) = eh0(r,i) ;
bh.fx(r,i,t) = bh0(r,i) ;
phiP.fx(r,t) = sum((i,h), xcshr.l(r,i,h,t)*eh.l(r,i,t))$(%utility% eq CDE)
             + sum((i,h), xcshr.l(r,i,h,t))$(%utility% eq CD) ;

display eh.l, bh.l, eh0, bh0, phiP.l, xcshr.l ;

kron(is,is) = 1 ; display kron ;

loop(h,
   ued.l(r,i,j,t)   = xcshr.l(r,i,h,t)*(-bh.l(r,i,t)
                    - (eh.l(r,i,t)*bh.l(r,i,t)
                    - sum(jp, xcshr.l(r,jp,h,t)*eh.l(r,jp,t)*bh.l(r,jp,t)))
                    /  sum(jp, xcshr.l(r,jp,h,t)*eh.l(r,jp,t))) + kron(i,j)*(bh.l(r,i,t) - 1) ;

   incelas.l(r,i,t) = (eh.l(r,i,t)*bh.l(r,i,t)
                    - sum(jp, xcshr.l(r,jp,h,t)*eh.l(r,jp,t)*bh.l(r,jp,t)))
                    /   sum(jp, xcshr.l(r,jp,h,t)*eh.l(r,jp,t))
                    -  (bh.l(r,i,t) - 1) + sum(jp, xcshr.l(r,jp,h,t)*bh.l(r,jp,t)) ;

   ced.l(r,i,j,t)   = ued.l(r,i,j,t) + xcshr.l(r,j,h,t) * incelas.l(r,i,t) ;

   ape.l(r,i,j,t)$xcshr.l(r,j,h,t)
                    = 1 - bh.l(r,j,t) - bh.l(r,i,t) + sum(jp, xcshr.l(r,jp,h,t)*bh.l(r,jp,t))
                    -  kron(i,j)*(1-bh.l(r,i,t))/xcshr.l(r,j,h,t) ;
) ;

*  Initialize parameters

betaP.l(r,t) = yc.l(r,t)/regY.l(r,t) ;
betaG.l(r,t) = yg.l(r,t)/regY.l(r,t) ;
betaS.l(r,t) = rsav.l(r,t)/regY.l(r,t) ;
phi.l(r,t)   = 1/(phiP.l(r,t)*betaP.l(r,t) + betaG.l(r,t) + betaS.l(r,t)) ;

*  Fix nominal levels

yc.fx(r,t)   = yc.l(r,t) ;
yg.fx(r,t)   = yg.l(r,t) ;
rsav.fx(r,t) = rsav.l(r,t) ;
regY.fx(r,t) = (yc.l(r,t) + yg.l(r,t) + rsav.l(r,t)) ;

rs(r) = yes ;
loop(tsim$t0(tsim),
   ts(tsim) = yes ;
   options limrow=0, limcol=0 ;
   solve betaCal using mcp ;
   ts(tsim) = no ;
) ;
rs(r) = no ;

*  Fix parameters
betaP.fx(r,t) = betaP.l(r,t) ;
betaG.fx(r,t) = betaG.l(r,t) ;
betaS.fx(r,t) = betaS.l(r,t) ;

*  Free nominal variables
phiP.lo(r,t) = -inf ; phiP.up(r,t) = + inf ;
yc.lo(r,t)   = -inf ; yc.up(r,t) = + inf ;
yg.lo(r,t)   = -inf ; yg.up(r,t) = + inf ;
rsav.lo(r,t) = -inf ; rsav.up(r,t) = + inf ;
regY.lo(r,t) = -inf ; regY.up(r,t) = + inf ;

yi.l(r,t) = pi.l(r,t)*depr(r,t)*kstock.l(r,t) + rsav.l(r,t) + savf.l(r,t) ;

* --------------------------------------------------------------------------------------------------
*
*  Factors
*
* --------------------------------------------------------------------------------------------------

loop(t0,
   xftFlag(r,fm)$xft.l(r,fm,t0) = 1 ;
) ;

rorFlag       = %savfFlag% ;

loop(cap,
   arent.l(r,t) = krat(r,t)*sum(a, (1-kappaf.l(r,cap,a,t))*pf.l(r,cap,a,t)*xf.l(r,cap,a,t))
                /    sum((a), xf.l(r,cap,a,t)) ;
) ;

kapEnd.l(r,t) = (1-depr(r,t))*kstock.l(r,t) + xi.l(r,t) ;
rorc.l(r,t)   = arent.l(r,t)/pi.l(r,t) - fdepr(r,t) ;
rore.l(r,t)   = rorc.l(r,t)*(kstock.l(r,t)/kapEnd.l(r,t))**RoRFlex(r,t) ;
rorg.l(t)     = sum(r, rore.l(r,t)*pi.l(r,t)*(xi.l(r,t) - depr(r,t)*kstock.l(r,t)))
              / sum(rp, pi.l(rp,t)*(xi.l(rp,t) - depr(rp,t)*kstock.l(rp,t))) ;
risk(r,t)     = rorg.l(t) / rore.l(r,t) ;

* display arent.l, kapEnd.l, rorc.l, rore.l, rorg.l, risk ;

* --------------------------------------------------------------------------------------------------
*
*  Closure
*
* --------------------------------------------------------------------------------------------------

loop(t0,
   dintx0(r,i,aa) = dintx.l(r,i,aa,t0) ;
   mintx0(r,i,aa) = mintx.l(r,i,aa,t0) ;
) ;
dtxshft.fx(r,i,aa,t) = 0 ;
mtxshft.fx(r,i,aa,t) = 0 ;
rtxshft.fx(r,aa,t)   = 0 ;
intxFlag(r,i,aa)     = 0 ;

ytaxshr.l(r,gy,t)    = ytax.l(r,gy,t) / regY.l(r,t) ;

gdpmp.l(r,t) = (sum((i,fd), pa.l(r,i,fd,t)*xa.l(r,i,fd,t))
             +  sum((i,rp), pefob.l(r,i,rp,t)*xw.l(r,i,rp,t) - pmcif.l(rp,i,r,t)*xw.l(rp,i,r,t))) ;
rgdpmp.l(r,t) = gdpmp.l(r,t) ;
pgdpmp.l(r,t) = gdpmp.l(r,t)/rgdpmp.l(r,t) ;

ggdppc.l(r,t) = 0 ;
gl.l(r,t)     = 0 ;

* --------------------------------------------------------------------------------------------------
*
*  Emissions module
*
* --------------------------------------------------------------------------------------------------

$ontext
emid.l(r,i,aa) = emid0(r,i,aa) ;
emii.l(r,i,aa) = emii0(r,i,aa) ;
$offtext

* --------------------------------------------------------------------------------------------------
*
*  Calibration of parameters
*
* --------------------------------------------------------------------------------------------------

*  Domestic production

and(r,a,t)$ndFlag(r,a) = (nd.l(r,a,t)/xp.l(r,a,t))*(pnd.l(r,a,t)/px.l(r,a,t))**sigmap(r,a) ;
ava(r,a,t)$vaFlag(r,a) = (va.l(r,a,t)/xp.l(r,a,t))*(pva.l(r,a,t)/px.l(r,a,t))**sigmap(r,a) ;

io(r,i,a,t)$xaFlag(r,i,a)   = (xa.l(r,i,a,t)/nd.l(r,a,t))
                            * (pa.l(r,i,a,t)/pnd.l(r,a,t))**sigmand(r,a) ;
af(r,fp,a,t)$xfFlag(r,fp,a) = (xf.l(r,fp,a,t)/va.l(r,a,t))
                            * (pfa.l(r,fp,a,t)/pva.l(r,a,t))**sigmav(r,a) ;

*  Make module

gx(r,a,i,t)$xFlag(r,a,i)
   = ((x.l(r,a,i,t)/xp.l(r,a,t))*(px.l(r,a,t)/p.l(r,a,i,t))**omegas(r,a))$(omegas(r,a) ne inf)
   + ((p.l(r,a,i,t)*x.l(r,a,i,t))/(px.l(r,a,t)*xp.l(r,a,t)))$(omegas(r,a) eq inf) ;

ax(r,a,i,t)$xFlag(r,a,i)
   = ((x.l(r,a,i,t)/xs.l(r,i,t))*((1+prdtx.l(r,a,i,t))*p.l(r,a,i,t)/ps.l(r,i,t))**sigmas(r,i))
   $(sigmas(r,i) ne inf)
   + (((1+prdtx.l(r,a,i,t))*p.l(r,a,i,t)*x.l(r,a,i,t))/(ps.l(r,i,t)*xs.l(r,i,t)))
   $(sigmas(r,i) eq inf) ;

if(%utility% eq CDE,

*  CDE utility function

   alphaa(r,i,h,t)$xaFlag(r,i,h) = ((xcshr.l(r,i,h,t)/bh.l(r,i,t))
                                 *  (((yc.l(r,t)/pop.l(r,t))/pa.l(r,i,h,t))**bh.l(r,i,t))
                                 *  (uh.l(r,h,t)**(-eh.l(r,i,t)*bh.l(r,i,t))))
                                 /  (sum(j$bh.l(r,j,t), xcshr.l(r,j,h,t)/bh.l(r,j,t))) ;

   zcons.l(r,i,h,t)$xaFlag(r,i,h) = alphaa(r,i,h,t)*bh.l(r,i,t)
                 * (uh.l(r,h,t)**(eh.l(r,i,t)*bh.l(r,i,t)))
                 * (pa.l(r,i,h,t)**(bh.l(r,i,t)))
                 * ((yc.l(r,t)/pop.l(r,t))**(-bh.l(r,i,t))) ;

elseif(%utility% eq CD),

*  CD utility function

   alphaa(r,i,h,t)$xaFlag(r,i,h) = xcshr.l(r,i,h,t) ;

*  Get them to add to one

   alphaa(r,i,h,t)$xaFlag(r,i,h)  = alphaa(r,i,h,t)/sum(j, alphaa(r,j,h,t)) ;
   zcons.l(r,i,h,t)$xaFlag(r,i,h) = alphaa(r,i,h,t) ;
   auh(r,h,t) = uh.l(r,h,t)/prod(i$xaFlag(r,i,h), xa.l(r,i,h,t)**alphaa(r,i,h,t)) ;

) ;

*  Government demand

*  sigmag is top level subsitution elasticity, by default equal to esubg

sigmag(r)$(sigmag(r) eq na) = esubg(r) ;
sigmag(r)$(sigmag(r) eq 1)  = 1.01 ;

alphaa(r,i,gov,t)$xaFlag(r,i,gov)
   = (xa.l(r,i,gov,t)/xg.l(r,t))*(pa.l(r,i,gov,t)/pg.l(r,t))**sigmag(r) ;

aug.fx(r,t) = ug.l(r,t)*pop.l(r,t)/xg.l(r,t) ;

loop(gov,
   axg(r,t)$(sigmag(r) ne 1) = 1 ;
   axg(r,t)$(sigmag(r) eq 1) = (prod(i$(alphaa(r,i,gov,t) ne 0),
               (pa.l(r,i,gov,t)/alphaa(r,i,gov,t))**alphaa(r,i,gov,t)))/pg.l(r,t) ;
) ;

*  Investment/savings

*  sigmai is top level subsitution elasticity, by default equal to esubi

sigmai(r)$(sigmai(r) eq na) = esubi(r) ;
sigmai(r)$(sigmai(r) eq 1)  = 1.01 ;

alphaa(r,i,inv,t)$xaFlag(r,i,inv)
   = (xa.l(r,i,inv,t)/xi.l(r,t))*(pa.l(r,i,inv,t)/pi.l(r,t))**sigmai(r) ;

aus.fx(r,t) = us.l(r,t)*pop.l(r,t)/(rsav.l(r,t)/psave.l(r,t)) ;

lambdai.fx(r,i,t) = 1 ;
loop(inv,
   axi(r,t)$(sigmai(r) ne 1) = 1 ;
   axi(r,t)$(sigmai(r) eq 1) = (prod(i$(alphaa(r,i,inv,t) ne 0),
               (pa.l(r,i,inv,t)/alphaa(r,i,inv,t))**alphaa(r,i,inv,t)))/pi.l(r,t) ;
) ;

u.l(r,t)   = 1 ;
au.fx(r,t) = u.l(r,t)*(sum(h,uh.l(r,h,t))**(-betaP.l(r,t)))
           *   (ug.l(r,t)**(-betaG.l(r,t)))
           *   (us.l(r,t)**(-betaS.l(r,t))) ;

*  Top level Armington demand

alphad(r,i,aa,t)$xaFlag(r,i,aa) =
      (xd.l(r,i,aa,t)/xa.l(r,i,aa,t))*(pdp.l(r,i,aa,t)/pa.l(r,i,aa,t))**sigmam(r,i,aa) ;
alpham(r,i,aa,t)$xaFlag(r,i,aa) =
      (xm.l(r,i,aa,t)/xa.l(r,i,aa,t))*(pmp.l(r,i,aa,t)/pa.l(r,i,aa,t))**sigmam(r,i,aa) ;

*  Second level Armington

amw(rp,i,r,t)$xwFlag(rp,i,r) = (xw.l(rp,i,r,t)/xmt.l(r,i,t))
                             *   (pm.l(rp,i,r,t)/pmt.l(r,i,t))**sigmaw(r,i) ;

*  Top level CET

display xdFlag, xetFlag, xsFlag, xs.l ;
gd(r,i,t)$(xdFlag(r,i) and omegax(r,i) ne inf)  = (xds.l(r,i,t)/xs.l(r,i,t))
                                                * (ps.l(r,i,t)/pd.l(r,i,t))**omegax(r,i) ;
ge(r,i,t)$(xetFlag(r,i) and omegax(r,i) ne inf) = (xet.l(r,i,t)/xs.l(r,i,t))
                                                * (ps.l(r,i,t)/pet.l(r,i,t))**omegax(r,i) ;

gd(r,i,t)$(xdFlag(r,i) and omegax(r,i) eq inf)  = (pd.l(r,i,t)*xds.l(r,i,t)
                                                / (ps.l(r,i,t)*xs.l(r,i,t))) ;
ge(r,i,t)$(xetFlag(r,i) and omegax(r,i) eq inf) = (pet.l(r,i,t)*xet.l(r,i,t)
                                                / (ps.l(r,i,t)*xs.l(r,i,t))) ;

*  Second level CET

gw(r,i,rp,t)$(xwFlag(r,i,rp) and omegaw(r,i) ne inf) = (xw.l(r,i,rp,t)/xet.l(r,i,t))
                                                     * (pet.l(r,i,t)/pe.l(r,i,rp,t))**omegaw(r,i) ;
gw(r,i,rp,t)$(xwFlag(r,i,rp) and omegaw(r,i) eq inf) = (pe.l(r,i,rp,t)*xw.l(r,i,rp,t)
                                                     / (pet.l(r,i,t)*xet.l(r,i,t))) ;

*  TT services

loop(t$t0(t),
   amgm(m,r,i,rp)$xwmg.l(r,i,rp,t) = xmgm.l(m,r,i,rp,t)/xwmg.l(r,i,rp,t) ;
) ;

*  sigmamg is top level subsitution elasticity, by default equal to esubs

Loop(t0,
   work = sum((r,rp,m0,i0), VTWR(m0,i0,r,rp)) ;
   sigmamg(m)$(sigmamg(m) eq na and work)
      = sum((r,rp,m0,i0)$mapi0(m0,m), VTWR(m0,i0,r,rp)*esubs(m0)) / work ;
) ;

sigmamg(m)$(sigmamg(m) eq 1) = 1.01 ;

alphaa(r,m,tmg,t)$mflag(m) = (xa.l(r,m,tmg,t)/xtmg.l(m,t))
                           * (pa.l(r,m,tmg,t)/ptmg.l(m,t))**sigmamg(m) ;
loop(tmg,
   axmg(m,t)$(sigmamg(m) eq 1) = prod(r$alphaa(r,m,tmg,t),
      (pa.l(r,m,tmg,t)/alphaa(r,m,tmg,t))**(alphaa(r,m,tmg,t)))/ptmg.l(m,t) ;
) ;
axmg(m,t)$(sigmamg(m) ne 1) = 1 ;

*  Factor markets

aft(r,fm,t) = xft.l(r,fm,t)*(pabs.l(r,t)/pft.l(r,fm,t))**etaf(r,fm) ;

if(1,
   gf(r,fm,a,t)$(xfFlag(r,fm,a) and omegaf(r,fm) ne inf) =
      (xf.l(r,fm,a,t)/xft.l(r,fm,t))*(pft.l(r,fm,t)/pfy.l(r,fm,a,t))**omegaf(r,fm) ;
   gf(r,fm,a,t)$(xfFlag(r,fm,a) and omegaf(r,fm) eq inf) =
      ((pfy.l(r,fm,a,t)*xf.l(r,fm,a,t))/(pft.l(r,fm,t)*xft.l(r,fm,t))) ;
   gf(r,fnm,a,t)$(xfFlag(r,fnm,a)) =
      xf.l(r,fnm,a,t)*(pabs.l(r,t)/pfy.l(r,fnm,a,t))**etaff(r,fnm,a) ;
else
   gf(r,fm,a,t)$(xfFlag(r,fm,a) and omegaf(r,fm) ne inf) =
      (xf.l(r,fm,a,t)/xft.l(r,fm,t))*(pft.l(r,fm,t)/pf.l(r,fm,a,t))**omegaf(r,fm) ;
   gf(r,fm,a,t)$(xfFlag(r,fm,a) and omegaf(r,fm) eq inf) =
      ((pf.l(r,fm,a,t)*xf.l(r,fm,a,t))/(pft.l(r,fm,t)*xft.l(r,fm,t))) ;
   gf(r,fnm,a,t)$(xfFlag(r,fnm,a)) =
      xf.l(r,fnm,a,t)*(pabs.l(r,t)/pf.l(r,fnm,a,t))**etaff(r,fnm,a) ;
) ;

ggdppcT(r,t) = 0 ;

$ontext
walras.l = sum((r,t)$(rres(r) and t0(t)), yi.l(r,t) -
   (pi.l(r,t)*depr(r,t)*kstock.l(r,t) + rsav.l(r,t) + pigbl.l(t)*savf.l(r,t))) ;
display walras.l ;
abort$(1) "Temp" ;
$offtext

* --------------------------------------------------------------------------------------------------
*
*  Rescale production side variables
*
* --------------------------------------------------------------------------------------------------

xd.l(r,i,a,t)  = xScale(r,a)*xd.l(r,i,a,t) ;
xm.l(r,i,a,t)  = xScale(r,a)*xm.l(r,i,a,t) ;
xa.l(r,i,a,t)  = xScale(r,a)*xa.l(r,i,a,t) ;
xf.l(r,fp,a,t) = xScale(r,a)*xf.l(r,fp,a,t) ;
xp.l(r,a,t)    = xScale(r,a)*xp.l(r,a,t) ;
va.l(r,a,t)    = xScale(r,a)*va.l(r,a,t) ;
nd.l(r,a,t)    = xScale(r,a)*nd.l(r,a,t) ;

* -------------------------------------------------------------------------
*
*  Run the simulations for each time period
*
* -------------------------------------------------------------------------

rs(r) = yes ;
ts(t) = no ;

loop(tsim,

   ts(tsim) = yes ;
* --------------------------------------------------------------------------------------------------
*
*  Code implemented between solution periods
*
* --------------------------------------------------------------------------------------------------

if(years(tsim) gt FirstYear and ifDyn,

*  Update variables

*  Calculate the growth of total GDP by region

   rwork(r) = power(1 + ggdppcT(r,tsim), gap(tsim))*pop.l(r,tsim)/pop.l(r,tsim-1) ;


$macro initVar0(x, pFlag)              x.l(r, tsim) = x.l(r, tsim-1)*(1$pFlag + rwork(r)$(not pFlag))
$macro initVar1(x,i__1, pFlag)         x.l(r, i__1, tsim) = x.l(r, i__1, tsim-1)*(1$pFlag + rwork(r)$(not pFlag))
$macro initVar2(x,i__1, i__2, pFlag)   x.l(r, i__1, i__2, tsim) = x.l(r, i__1, i__2, tsim-1)*(1$pFlag + rwork(r)$(not pFlag))

$macro initVar0g(x, pFlag)             x.l(tsim) = x.l(tsim-1)*(1$pFlag + 1$(not pFlag))
$macro initVar1g(x,i__1, pFlag)        x.l(i__1, tsim) = x.l(i__1, tsim-1)*(1$pFlag + 1$(not pFlag))
$macro initVar4g(x,i__1, i__2, i__3, i__4, pFlag)   x.l(i__1, i__2, i__3, i__4, tsim) = x.l(i__1, i__2, i__3, i__4, tsim-1)*(1$pFlag + 1$(not pFlag))

initvar1(nd,a,0) ;
initvar1(va,a,0) ;
initvar1(px,a,1) ;

initvar2(xa,i,aa,0) ;
initvar1(pnd,a,1) ;
initvar2(xf,fp,a,0) ;
initvar1(pva,a,1) ;

initvar2(x,a,i,0) ;
initvar1(xp,a,0) ;
initvar2(pp,a,i,1) ;
initvar2(p,a,i,1) ;
initvar1(ps,i,1) ;

initvar1(ytax,gy,0) ;
initvar0(ytaxTot,0) ;
initvar0(yTaxInd,0) ;
initvar0(factY,0) ;
initvar0(regY,0) ;

initvar0(rsav,0) ;
initvar0(yg,0) ;
initvar0(yc,0) ;
initvar0(phi,1) ;
initvar0(u,0) ;
initvar0(us,0) ;

initvar2(zcons,i,h,0) ;
initvar2(xcshr,i,h,1) ;
*  initvar2(xa,i,h,0) ;
initvar0(phiP,1) ;
initvar0(pcons,1) ;
initvar1(uh,h,1) ;

*  initvar2(xa,i,gov,0) ;
initvar0(pg,1) ;
initvar0(xg,0) ;
initvar0(ug,0) ;

*  initvar2(xa,i,inv,0) ;
initvar0(pi,1) ;
initvar0(xi,0) ;

initvar2(pdp,i,aa,1) ;
initvar2(pmp,i,aa,1) ;
initvar2(pa,i,aa,1) ;
initvar2(xd,i,aa,0) ;
initvar2(xm,i,aa,0) ;

initvar1(xmt,i,0) ;
initvar2(xw,i,rp,0) ;
initvar1(pmt,i,1) ;
initvar1(xds,i,1) ;
initvar1(xet,i,0) ;
initvar1(xs,i,0) ;
initvar2(pe,i,rp,1) ;
initvar1(pet,i,1) ;

initvar2(xwmg,i,rp,0) ;

initvar4g(xmgm,m,r,i,rp,1) ;
initvar2(pwmg,i,rp,1) ;
initvar1g(xtmg,m,1) ;
*  initvar2(xa,i,tmg,0) ;
initvar1g(ptmg,m,1) ;

initvar2(pefob,i,rp,1) ;
initvar2(pmcif,i,rp,1) ;
initvar2(pm,i,rp,1) ;

initvar1(pd,i,1) ;

initvar1(xft,fm,0) ;
initvar2(pf,fp,a,1) ;
initvar1(pft,fm,1) ;
initvar2(pfa,fp,a,1) ;

initvar0(kstock,0) ;
initvar0(kapEnd,0) ;
initvar0(arent,1) ;
initvar0(rorc,1) ;
initvar0(rore,1) ;
initvar0(savf,1) ;
initvar0g(rorg,1) ;
initvar0(yi,0) ;
initvar0g(xigbl,0) ;
initvar0g(pigbl,1) ;
initvar0g(chiSave,1) ;
initvar0(psave,1) ;

initvar0(pabs,1) ;
initvar0g(pmuv,1) ;
initvar0(pfact,1) ;
initvar0g(pwfact,1) ;
initvar0g(pnum,1) ;

initvar2(dintx,i,aa,1) ;
initvar2(mintx,i,aa,1) ;
initvar1(ytaxshr,gy,1) ;

initvar0(gdpmp,0) ;
initvar0(rgdpmp,0) ;
initvar0(pgdpmp,1) ;

initvar1(axp,a,1) ;
initvar1(lambdand,a,1) ;
initvar1(lambdava,a,1) ;
initvar2(lambdaf,fp,a,1) ;
initvar2(lambdaio,i,a,1) ;

initvar0(ggdppc,1) ;
initvar0(gl,1) ;
initvar2(afeall,fp,a,1) ;

initvar2(ued,i,j,1) ;
initvar1(incElas,i,1) ;
initvar2(ced,i,j,1) ;
initvar2(ape,i,j,1) ;

initvar1(ev,h,1) ;
initvar1(cv,h,1) ;


) ;

*  Closure

*  Policy variables

fctts.fx(r,fp,a,tsim) = fctts.l(r,fp,a,tsim) ;
fcttx.fx(r,fp,a,tsim) = fcttx.l(r,fp,a,tsim) ;
prdtx.fx(r,a,i,tsim)  = prdtx.l(r,a,i,tsim) ;
exptx.fx(r,i,rp,tsim) = exptx.l(r,i,rp,tsim) ;
imptx.fx(r,i,rp,tsim) = imptx.l(r,i,rp,tsim) ;

dtxshft.fx(r,i,aa,tsim) = dtxshft.l(r,i,aa,tsim) ;
mtxshft.fx(r,i,aa,tsim) = mtxshft.l(r,i,aa,tsim) ;
rtxshft.fx(r,aa,tsim)   = rtxshft.l(r,aa,tsim) ;
dintx.fx(r,i,aa,tsim)$(not intxFlag(r,i,aa)) =
   dintx0(r,i,aa) + dtxshft.l(r,i,aa,tsim) + rtxshft.l(r,aa,tsim) ;
mintx.fx(r,i,aa,tsim)$(not intxFlag(r,i,aa)) =
   mintx0(r,i,aa) + mtxshft.l(r,i,aa,tsim) + rtxshft.l(r,aa,tsim) ;

ytaxshr.l(r,gy,t)    = ytax.l(r,gy,t) / regY.l(r,t) ;

*  Fix the numeraire

pnum.fx(t)   = pnum.l(t) ;

*  Capital account closure

if(RoRFlag eq capSFix,
   chif.fx(r,t)$(not rres(r)) = chif.l(r,t) ;
) ;

chiInv.lo(r,t) = -inf ;
chiInv.up(r,t) = +inf ;
if(RoRFlag eq capShrFix,
   chiInv.fx(r,t) = chiInv.l(r,t) ;
) ;

*  Technology variables

tmarg.fx(r,i,rp,tsim) = tmarg.l(r,i,rp,tsim) ;

*  Put a lower bound on prices

px.lo(r,a,tsim)$xpFlag(r,a)             = 0.001*px.l(r,a,tsim-1) ;
pva.lo(r,a,tsim)$vaFlag(r,a)            = 0.001*pva.l(r,a,tsim-1) ;
pnd.lo(r,a,tsim)$ndFlag(r,a)            = 0.001*pnd.l(r,a,tsim-1) ;
p.lo(r,a,i,tsim)$xFlag(r,a,i)           = 0.001*p.l(r,a,i,tsim-1) ;
ps.lo(r,i,tsim)$xsFlag(r,i)             = 0.001*ps.l(r,i,tsim-1) ;
pdp.lo(r,i,aa,tsim)$alphad(r,i,aa,tsim) = 0.001*pdp.l(r,i,aa,tsim-1) ;
pmp.lo(r,i,aa,tsim)$alpham(r,i,aa,tsim) = 0.001*pmp.l(r,i,aa,tsim-1) ;
pa.lo(r,i,aa,tsim)$xaFlag(r,i,aa)       = 0.001*pa.l(r,i,aa,tsim-1) ;
pmt.lo(r,i,tsim)$xmtFlag(r,i)           = 0.001*pmt.l(r,i,tsim-1) ;
pe.lo(r,i,rp,tsim)$xwFlag(r,i,rp)       = 0.001*pe.l(r,i,rp,tsim-1) ;
pefob.lo(r,i,rp,tsim)$xwFlag(r,i,rp)    = 0.001*pefob.l(r,i,rp,tsim-1) ;
pmcif.lo(r,i,rp,tsim)$xwFlag(r,i,rp)    = 0.001*pmcif.l(r,i,rp,tsim-1) ;
pm.lo(r,i,rp,tsim)$xwFlag(r,i,rp)       = 0.001*pm.l(r,i,rp,tsim-1) ;
pet.lo(r,i,tsim)$xetFlag(r,i)           = 0.001*pet.l(r,i,tsim-1) ;
pd.lo(r,i,tsim)$xdFlag(r,i)             = 0.001*pd.l(r,i,tsim-1) ;
pwmg.lo(r,i,rp,tsim)$tmgFlag(r,i,rp)    = 0.001*pwmg.l(r,i,rp,tsim-1) ;
pf.lo(r,fp,a,tsim)$xfFlag(r,fp,a)       = 0.001*pf.l(r,fp,a,tsim-1) ;
pfa.lo(r,fp,a,tsim)$xfFlag(r,fp,a)      = 0.001*pfa.l(r,fp,a,tsim-1) ;
*pft.lo(r,fm,tsim)$xftFlag(r,fm)         = 0.001*pft.l(r,fm,tsim-1) ;

uh.lo(r,h,tsim)  = 0.001*uh.l(r,h,tsim-1) ;
ug.lo(r,tsim)    = 0.001*ug.l(r,tsim-1) ;
us.lo(r,tsim)    = 0.001*us.l(r,tsim-1) ;
u.lo(r,tsim)     = 0.001*u.l(r,tsim-1) ;
pcons.lo(r,tsim) = 0.001*pcons.l(r,tsim-1) ;
pg.lo(r,tsim)    = 0.001*pg.l(r,tsim-1) ;
pi.lo(r,tsim)    = 0.001*pi.l(r,tsim-1) ;
ptmg.lo(m,tsim)  = 0.001*ptmg.l(m,tsim-1) ;

*  Fix zero variables

loop(t0,

   lambdand.fx(r,a,tsim)$(not ndFlag(r,a)) = 1 ;
   lambdava.fx(r,a,tsim)$(not vaFlag(r,a)) = 1 ;
   nd.fx(r,a,tsim)$(not ndFlag(r,a))       = 0 ;
   va.fx(r,a,tsim)$(not vaFlag(r,a))       = 0 ;
   px.fx(r,a,tsim)$(not xpFlag(r,a))       = px.l(r,a,t0) ;

   lambdaio.fx(r,i,a,t)$(not xaFlag(r,i,a)) = 1 ;
   xa.fx(r,i,aa,tsim)$(not xaFlag(r,i,aa))  = 0 ;
   pa.fx(r,i,aa,tsim)$(not xaFlag(r,i,aa))  = pa.l(r,i,aa,tsim) ;
   pnd.fx(r,a,tsim)$(not ndFlag(r,a))       = pnd.l(r,a,t0) ;

   lambdaf.fx(r,fp,a,t)$(not xfFlag(r,fp,a)) = 1 ;
   xf.fx(r,fp,a,tsim)$(not xfFlag(r,fp,a))   = 0 ;
   pf.fx(r,fp,a,tsim)$(not xfFlag(r,fp,a))   = pf.l(r,fp,a,t0) ;
   pva.fx(r,a,tsim)$(not vaFlag(r,a))        = pva.l(r,a,t0) ;

   x.fx(r,a,i,tsim)$(not xFlag(r,a,i)) = 0.0 ;
   p.fx(r,a,i,tsim)$(not xFlag(r,a,i)) = p.l(r,a,i,t0) ;
   xs.fx(r,i,tsim)$(not xsFlag(r,i))   = 0.0 ;
   ps.fx(r,i,tsim)$(not xsFlag(r,i))   = ps.l(r,i,t0) ;

   zcons.fx(r,i,h,t)$(not xaFlag(r,i,h)) = 0 ;
   xcshr.fx(r,i,h,t)$(not xaFlag(r,i,h)) = 0 ;

   xd.fx(r,i,aa,t)$(not alphad(r,i,aa,t))  = 0 ;
   xm.fx(r,i,aa,t)$(not alpham(r,i,aa,t))  = 0 ;
   pdp.fx(r,i,aa,t)$(not alphad(r,i,aa,t)) = pdp.l(r,i,aa,t) ;
   pmp.fx(r,i,aa,t)$(not alpham(r,i,aa,t)) = pmp.l(r,i,aa,t) ;

   xmt.fx(r,i,tsim)$(not xmtFlag(r,i)) = 0 ;
   pmt.fx(r,i,tsim)$(not xmtFlag(r,i)) = pmt.l(r,i,t0) ;

   xw.fx(r,i,rp,tsim)$(not xwFlag(r,i,rp))    = 0 ;
   pe.fx(r,i,rp,tsim)$(not xwFlag(r,i,rp))    = pe.l(r,i,rp,t0) ;
   pefob.fx(r,i,rp,tsim)$(not xwFlag(r,i,rp)) = pefob.l(r,i,rp,t0) ;
   pmcif.fx(r,i,rp,tsim)$(not xwFlag(r,i,rp)) = pmcif.l(r,i,rp,t0) ;
   pm.fx(r,i,rp,tsim)$(not xwFlag(r,i,rp))    = pm.l(r,i,rp,t0) ;

   xwmg.fx(r,i,rp,tsim)$(not tmgFlag(r,i,rp))  = 0 ;
*  Force pwmg=0 on no-flow routes (mirrors 9x10 convention; default cal.gms
*  init leaves pwmg=1 here, causing spurious divergence vs Python).
   pwmg.l(r,i,rp,tsim)$(not tmgFlag(r,i,rp))   = 0 ;
   
* === NEOS bundle fix: enforce pwmg convention (0 where tmarg=0) ===
pwmg.l(r,i,rp,tsim)$(tmarg.l(r,i,rp,tsim) eq 0) = 0 ;
pwmg.fx(r,i,rp,tsim)$(not tmgFlag(r,i,rp))  = pwmg.l(r,i,rp,tsim) ;
   xmgm.fx(m,r,i,rp,tsim)$(not amgm(m,r,i,rp)) = 0 ;

   xds.fx(r,i,tsim)$(not xdFlag(r,i))  = 0 ;
   pd.fx(r,i,tsim)$(not xdFlag(r,i))   = pd.l(r,i,t0) ;
   xet.fx(r,i,tsim)$(not xetFlag(r,i)) = 0 ;
   pet.fx(r,i,tsim)$(not xetFlag(r,i)) = pet.l(r,i,t0) ;

   pfa.fx(r,fp,a,tsim)$(not xfFlag(r,fp,a)) = pfa.l(r,fp,a,t0) ;
   xft.fx(r,fm,tsim)$(not xftFlag(r,fm))    = 0 ;
   pft.fx(r,fm,tsim)$(not xftFlag(r,fm))    = pft.l(r,fm,t0) ;
) ;

*  Fix lags

if(years(tsim) ne firstYear,
   axp.fx(r,a,tsim-1)        = axp.l(r,a,tsim-1) ;
   lambdand.fx(r,a,tsim-1)   = lambdand.l(r,a,tsim-1) ;
   lambdava.fx(r,a,tsim-1)   = lambdava.l(r,a,tsim-1) ;
   lambdaio.fx(r,i,a,tsim-1) = lambdaio.l(r,i,a,tsim-1) ;
   lambdaf.fx(r,fp,a,tsim-1) = lambdaf.l(r,fp,a,tsim-1) ;

   pf.fx(r,fp,a,tsim-1)      = pf.l(r,fp,a,tsim-1) ;
   xf.fx(r,fp,a,tsim-1)      = xf.l(r,fp,a,tsim-1) ;

   pa.fx(r,i,aa,tsim-1)      = pa.l(r,i,aa,tsim-1) ;
   xa.fx(r,i,aa,tsim-1)      = xa.l(r,i,aa,tsim-1) ;
   pe.fx(r,i,rp,tsim-1)      = pe.l(r,i,rp,tsim-1) ;
   pefob.fx(r,i,rp,tsim-1)   = pefob.l(r,i,rp,tsim-1) ;
   pmcif.fx(r,i,rp,tsim-1)   = pmcif.l(r,i,rp,tsim-1) ;
   pm.fx(r,i,rp,tsim-1)      = pm.l(r,i,rp,tsim-1) ;
   xw.fx(r,i,rp,tsim-1)      = xw.l(r,i,rp,tsim-1) ;
   ptmg.fx(m,tsim-1)         = ptmg.l(m,tsim-1) ;

   psave.fx(r,tsim-1)        = psave.l(r,tsim-1) ;
   pi.fx(r,tsim-1)           = pi.l(r,tsim-1) ;

   uh.fx(r,h,tsim-1)         = uh.l(r,h,tsim-1) ;

   pabs.fx(r,tsim-1)         = pabs.l(r,tsim-1) ;
   pmuv.fx(tsim-1)           = pmuv.l(tsim-1) ;
   pfact.fx(r,tsim-1)        = pfact.l(r,tsim-1) ;
   pwfact.fx(tsim-1)         = pwfact.l(tsim-1) ;
   gdpmp.fx(r,tsim-1)        = gdpmp.l(r,tsim-1) ;
   rgdpmp.fx(r,tsim-1)       = rgdpmp.l(r,tsim-1) ;
   pgdpmp.fx(r,tsim-1)       = pgdpmp.l(r,tsim-1) ;
) ;

*  Define the simulation specific shock

   if(sameas(tsim,'shock'),
* === NEOS bundle: altertax tariff shock +10% on all import tariffs ===
      imptx.fx(r,i,rp,tsim)$xwFlag(r,i,rp) =
         imptx.l(r,i,rp,tsim) * 1.1 ;
   ) ;

   options limrow = 3, limcol = 3, solprint = off, iterlim = 1000 ;

   if(years(tsim) gt firstYear,

      $$iftheni.solve "%simType%" == "CompStat"
if(ifMCP,
   solve gtap using mcp ;
else
   option nlp=ipopt;
   solve gtap using nlp maximizing walras ;
) ;

*  Update the substituted variables

if(ifSUB,
   pp.l(r,a,i,t)      = p.l(r,a,i,t)*(1 + prdtx.l(r,a,i,t)) ;
   pdp.l(r,i,aa,t)    = pd.l(r,i,t)*(1 + dintx.l(r,i,aa,t)) ;
   pmp.l(r,i,aa,t)    = pmt.l(r,i,t)*(1 + mintx.l(r,i,aa,t)) ;
   xwmg.l(r,i,rp,t)   = tmarg.l(r,i,rp,t)*xw.l(r,i,rp,t) ;
   xmgm.l(m,r,i,rp,t) = amgm(m,r,i,rp)*xwmg.l(r,i,rp,t)/lambdamg.l(m,r,i,rp,t) ;
   pwmg.l(r,i,rp,t)   = sum(m, amgm(m,r,i,rp)*ptmg.l(m,t)/lambdamg.l(m,r,i,rp,t)) ;
   pefob.l(r,i,rp,t)  = (1 + exptx.l(r,i,rp,t) + etax.l(r,i,t))*pe.l(r,i,rp,t) ;
   pmcif.l(r,i,rp,t)  = pefob.l(r,i,rp,t) + pwmg.l(r,i,rp,t)*tmarg.l(r,i,rp,t) ;
   pm.l(r,i,rp,t)     = (1 + imptx.l(r,i,rp,t) + mtax.l(rp,i,t))*pmcif.l(r,i,rp,t)/chipm(r,i,rp) ;
   pfa.l(r,fp,a,t)    = pf.l(r,fp,a,t)*(1 + fctts.l(r,fp,a,t) + fcttx.l(r,fp,a,t)) ;
   pfy.l(r,fp,a,t)    = pf.l(r,fp,a,t)*(1 - kappaf.l(r,fp,a,t)) ;
) ;


      $$else.solve

         $$ifthen.calStatus %ifCal% == 1
if(ifMCP,
   solve dynCal using mcp ;
else
   option nlp=ipopt;
   solve dynCal using nlp maximizing walras ;
) ;

*  Update the substituted variables

if(ifSUB,
   pp.l(r,a,i,t)      = p.l(r,a,i,t)*(1 + prdtx.l(r,a,i,t)) ;
   pdp.l(r,i,aa,t)    = pd.l(r,i,t)*(1 + dintx.l(r,i,aa,t)) ;
   pmp.l(r,i,aa,t)    = pmt.l(r,i,t)*(1 + mintx.l(r,i,aa,t)) ;
   xwmg.l(r,i,rp,t)   = tmarg.l(r,i,rp,t)*xw.l(r,i,rp,t) ;
   xmgm.l(m,r,i,rp,t) = amgm(m,r,i,rp)*xwmg.l(r,i,rp,t)/lambdamg.l(m,r,i,rp,t) ;
   pwmg.l(r,i,rp,t)   = sum(m, amgm(m,r,i,rp)*ptmg.l(m,t)/lambdamg.l(m,r,i,rp,t)) ;
   pefob.l(r,i,rp,t)  = (1 + exptx.l(r,i,rp,t) + etax.l(r,i,t))*pe.l(r,i,rp,t) ;
   pmcif.l(r,i,rp,t)  = pefob.l(r,i,rp,t) + pwmg.l(r,i,rp,t)*tmarg.l(r,i,rp,t) ;
   pm.l(r,i,rp,t)     = (1 + imptx.l(r,i,rp,t) + mtax.l(rp,i,t))*pmcif.l(r,i,rp,t)/chipm(r,i,rp) ;
   pfa.l(r,fp,a,t)    = pf.l(r,fp,a,t)*(1 + fctts.l(r,fp,a,t) + fcttx.l(r,fp,a,t)) ;
   pfy.l(r,fp,a,t)    = pf.l(r,fp,a,t)*(1 - kappaf.l(r,fp,a,t)) ;
) ;


         $$else.calStatus
if(ifMCP,
   solve dynGTAP using mcp ;
else
   option nlp=ipopt;
   solve dynGTAP using nlp maximizing walras ;
) ;

*  Update the substituted variables

if(ifSUB,
   pp.l(r,a,i,t)      = p.l(r,a,i,t)*(1 + prdtx.l(r,a,i,t)) ;
   pdp.l(r,i,aa,t)    = pd.l(r,i,t)*(1 + dintx.l(r,i,aa,t)) ;
   pmp.l(r,i,aa,t)    = pmt.l(r,i,t)*(1 + mintx.l(r,i,aa,t)) ;
   xwmg.l(r,i,rp,t)   = tmarg.l(r,i,rp,t)*xw.l(r,i,rp,t) ;
   xmgm.l(m,r,i,rp,t) = amgm(m,r,i,rp)*xwmg.l(r,i,rp,t)/lambdamg.l(m,r,i,rp,t) ;
   pwmg.l(r,i,rp,t)   = sum(m, amgm(m,r,i,rp)*ptmg.l(m,t)/lambdamg.l(m,r,i,rp,t)) ;
   pefob.l(r,i,rp,t)  = (1 + exptx.l(r,i,rp,t) + etax.l(r,i,t))*pe.l(r,i,rp,t) ;
   pmcif.l(r,i,rp,t)  = pefob.l(r,i,rp,t) + pwmg.l(r,i,rp,t)*tmarg.l(r,i,rp,t) ;
   pm.l(r,i,rp,t)     = (1 + imptx.l(r,i,rp,t) + mtax.l(rp,i,t))*pmcif.l(r,i,rp,t)/chipm(r,i,rp) ;
   pfa.l(r,fp,a,t)    = pf.l(r,fp,a,t)*(1 + fctts.l(r,fp,a,t) + fcttx.l(r,fp,a,t)) ;
   pfy.l(r,fp,a,t)    = pf.l(r,fp,a,t)*(1 - kappaf.l(r,fp,a,t)) ;
) ;


         $$endif.calStatus

      $$endif.solve
   ) ;

   display walras.l ;
   put screen ;
   put / ;
   put "Walras: ", (walras.l/inScale) / ;
   putclose screen ;

   ts(tsim) = no ;
) ;
* --------------------------------------------------------------------------------------------------
*
*  Calculate post-simulation results
*
* --------------------------------------------------------------------------------------------------

*  Recalc pdp/pmp post-solve for ALL cells (including alpha=0 ones where the
*  pdpeq/pmpeq are gated off and `iterloop.gms` would otherwise leave them at
*  the cal.gms init of 1.0). This matches the 9x10 reference GDX convention
*  and the NEOS regen -- both have pdp = pd*(1+dintx), pmp = pmt*(1+mintx) for
*  every cell, not just the ones where alpha != 0.
pdp.l(r,i,aa,t) = pd.l(r,i,t)*(1 + dintx.l(r,i,aa,t)) ;
pmp.l(r,i,aa,t) = pmt.l(r,i,t)*(1 + mintx.l(r,i,aa,t)) ;

*  SAM calculation

*  Domestic production

sam(r,i,aa,t)      = pd.l(r,i,t)*xd.l(r,i,aa,t)/xScale(r,aa)
                   + pmt.l(r,i,t)*xm.l(r,i,aa,t)/xScale(r,aa) ;
sam(r,"itax",aa,t) = sum(i, dintx.l(r,i,aa,t)*pd.l(r,i,t)*xd.l(r,i,aa,t)/xScale(r,aa)
                   +   mintx.l(r,i,aa,t)*pmt.l(r,i,t)*xm.l(r,i,aa,t)/xScale(r,aa)) ;
sam(r,fp,a,t)      = pf.l(r,fp,a,t)*xf.l(r,fp,a,t)/xScale(r,a) ;
sam(r,"vtax",a,t)  = sum(fp, fcttx.l(r,fp,a,t)*pf.l(r,fp,a,t)*xf.l(r,fp,a,t)/xScale(r,a)) ;
sam(r,"vsub",a,t)  = sum(fp, fctts.l(r,fp,a,t)*pf.l(r,fp,a,t)*xf.l(r,fp,a,t)/xScale(r,a)) ;

sam(r,a,i,t)$xFlag(r,a,i) = p.l(r,a,i,t)*x.l(r,a,i,t) ;
sam(r,"ptax",i,t)  = sum(a, prdtx.l(r,a,i,t)*p.l(r,a,i,t)*x.l(r,a,i,t)) ;

*  Income distribution
sam(r,h,fp,t)        = sum(a, (1-kappaf.l(r,fp,a,t))*pf.l(r,fp,a,t)*xf.l(r,fp,a,t)/xScale(r,a)) ;
sam(r,"dtax",fp,t)   = sum(a, kappaf.l(r,fp,a,t)*pf.l(r,fp,a,t)*xf.l(r,fp,a,t)/xScale(r,a)) ;
sam(r,gov,"vsub",t)  = sum(a, sam(r,"vsub",a,t)) ;
sam(r,gov,"vtax",t)  = sum(a, sam(r,"vtax",a,t)) ;
sam(r,"etax",i,t)    = sum(rp, exptx.l(r,i,rp,t)*pe.l(r,i,rp,t)*xw.l(r,i,rp,t)) ;
sam(r,"mtax",i,t)    = sum(rp, imptx.l(rp,i,r,t)*pmcif.l(rp,i,r,t)*xw.l(rp,i,r,t)) ;
sam(r,gov,"etax",t)  = sum(j, sam(r,"etax",j,t)) ;
sam(r,gov,"mtax",t)  = sum(j, sam(r,"mtax",j,t)) ;
sam(r,gov,"ptax",t)  = sum(i, sam(r,"ptax",i,t)) ;
sam(r,gov,"itax",t)  = sum(aa, sam(r,"itax",aa,t)) ;
sam(r,gov,"dtax",t)  = sum(js, sam(r,"dtax",js,t)) ;
sam(r,inv,h,t)       = rsav.l(r,t) ;
sam(r,"depry",h,t)   = pi.l(r,t)*kstock.l(r,t)*depr(r,t) ;
sam(r,inv,"depry",t) = pi.l(r,t)*kstock.l(r,t)*depr(r,t) ;
sam(r,inv,"bop",t)   = savf.l(r,t) ;

sam(r,gov,h,t)       = yg.l(r,t) - ytaxTot.l(r,t) ;

*  Trade

sam(r,rp,i,t)     = pmcif.l(rp,i,r,t)*xw.l(rp,i,r,t) ;
sam(r,"bop",rp,t) = sum(i, sam(r,rp,i,t)) ;

sam(r,i,rp,t)     = pefob.l(r,i,rp,t)*xw.l(r,i,rp,t) ;
sam(r,rp,"bop",t) = sum(i, sam(r,i,rp,t)) ;

loop(tmg,
   sam(r,tmg,"bop",t) = sum(i, sam(r,i,tmg,t)) ;
) ;

*  Convert back to scale
sam(r,is,js,t) = sam(r,is,js,t) / inScale ;

*  Calculate other post-simulation statistics

*  Output the results
if(ifCSV,
   put csv ;

   loop((r,is,js,t)$(sam(r,is,js,t) ne 0),
      put "sam", r.tl, is.tl, js.tl, years(t):4:0, sam(r,is,js,t) / ;
   ) ;

*  Production variables

   loop((r,a,t)$xpFlag(r,a),
      put "xp", r.tl, a.tl, "", years(t):4:0, ((xp.l(r,a,t)/xScale(r,a))/inScale) / ;
      put "nd", r.tl, a.tl, "", years(t):4:0, ((nd.l(r,a,t)/xScale(r,a))/inScale) / ;
      put "va", r.tl, a.tl, "", years(t):4:0, ((va.l(r,a,t)/xScale(r,a))/inScale) / ;
      put "px", r.tl, a.tl, "", years(t):4:0, px.l(r,a,t) / ;
   ) ;

*  Supply variables

   loop((r,i,t)$xsFlag(r,i),
      put "xs",  r.tl, i.tl, "", years(t):4:0, (xs.l(r,i,t)/inScale) / ;
      put "xds", r.tl, i.tl, "", years(t):4:0, (xds.l(r,i,t)/inScale) / ;
      put "xet", r.tl, i.tl, "", years(t):4:0, (xet.l(r,i,t)/inScale) / ;
      put "ps",  r.tl, i.tl, "", years(t):4:0, ps.l(r,i,t) / ;
      put "pd",  r.tl, i.tl, "", years(t):4:0, pd.l(r,i,t) / ;
      put "pet", r.tl, i.tl, "", years(t):4:0, pet.l(r,i,t) / ;
      loop(aa$alphad(r,i,aa,t),
         put "xd",  r.tl, i.tl, aa.tl, years(t):4:0, ((xd.l(r,i,aa,t)/xScale(r,aa))/inScale) / ;
         put "pdp", r.tl, i.tl, aa.tl, years(t):4:0, (pdp.l(r,i,aa,t)) / ;
         put "dintx", r.tl, i.tl, aa.tl, years(t):4:0, (dintx.l(r,i,aa,t)) / ;
      ) ;
   ) ;

   loop((r,a,i,t)$xFlag(r,a,i),
      put "prdtx", r.tl,a.tl, i.tl, years(t):4:0, (100*prdtx.l(r,a,i,t)) / ;
      put "p", r.tl,a.tl, i.tl, years(t):4:0, (p.l(r,a,i,t)) / ;
      put "x", r.tl,a.tl, i.tl, years(t):4:0, (x.l(r,a,i,t)/inScale) / ;
   ) ;

*  Factor variables

   loop((r,fp,a,t)$xfFlag(r,fp,a),
      put "xf",    r.tl, a.tl, fp.tl, years(t):4:0, ((xf.l(r,fp,a,t)/xScale(r,a))/inScale) / ;
      put "pf",    r.tl, a.tl, fp.tl, years(t):4:0, (pf.l(r,fp,a,t)) / ;
      put "pfy",   r.tl, a.tl, fp.tl, years(t):4:0, (pfy.l(r,fp,a,t)) / ;
      put "fcttx", r.tl, a.tl, fp.tl, years(t):4:0, (100*fcttx.l(r,fp,a,t)) / ;
      put "fctts", r.tl, a.tl, fp.tl, years(t):4:0, (100*fctts.l(r,fp,a,t)) / ;
   ) ;

*  Income

   loop((r,t),
      loop(gy,
         put "ytax", r.tl, "", gy.tl, years(t):4:0, (ytax.l(r,gy,t)/inScale) / ;
      ) ;
      put "ytax",    r.tl, "", "IND", years(t):4:0, (ytaxInd.l(r,t)/inScale) / ;
      put "ytax",    r.tl, "", "TOT", years(t):4:0, (ytaxTot.l(r,t)/inScale) / ;
      put "factY",   r.tl, "", "", years(t):4:0, (factY.l(r,t)/inScale) / ;
      put "deprY",   r.tl, "", "", years(t):4:0, ((fdepr(r,t)*pi.l(r,t)*kstock.l(r,t))/inScale) / ;
      put "regY",    r.tl, "", "", years(t):4:0, (regY.l(r,t)/inScale) / ;
      put "yg",      r.tl, "", "", years(t):4:0, (yg.l(r,t)/inScale) / ;
      put "yc",      r.tl, "", "", years(t):4:0, (yc.l(r,t)/inScale) / ;
      put "rsav",    r.tl, "", "", years(t):4:0, (rsav.l(r,t)/inScale) / ;
      put "yi",      r.tl, "", "", years(t):4:0, (yi.l(r,t)/inScale) / ;
      put "savf",    r.tl, "", "", years(t):4:0, (savf.l(r,t)/inScale) / ;
      put "uh",      r.tl, "", "", years(t):4:0, (sum(h, uh.l(r,h,t))) / ;
      put "ug",      r.tl, "", "", years(t):4:0, (ug.l(r,t)) / ;
      put "us",      r.tl, "", "", years(t):4:0, (us.l(r,t)) / ;
      put "u",       r.tl, "", "", years(t):4:0, (u.l(r,t)) / ;
      put "pop",     r.tl, "", "", years(t):4:0, (pop.l(r,t)) / ;
      put "pabs",    r.tl, "", "", years(t):4:0, (pabs.l(r,t)) / ;
      put "rgdpmp",  r.tl, "", "", years(t):4:0, (rgdpmp.l(r,t)/inscale) / ;
      put "gdpmp",   r.tl, "", "", years(t):4:0, (gdpmp.l(r,t)/inscale) / ;
      put "gl",      r.tl, "", "", years(t):4:0, (100*gl.l(r,t)) / ;
   ) ;

*  Trade
   loop((r,i,rp,t),
      put "xw",   r.tl, i.tl, rp.tl, years(t):4:0, (xw.l(r,i,rp,t)/inScale) / ;
      put "pe",   r.tl, i.tl, rp.tl, years(t):4:0, (pe.l(r,i,rp,t)) / ;
      put "xwmg", r.tl, i.tl, rp.tl, years(t):4:0, (xwmg.l(r,i,rp,t)/inScale) / ;
      put "pwmg", r.tl, i.tl, rp.tl, years(t):4:0, (pwmg.l(r,i,rp,t)) / ;
      loop(m, put "xmgm", r.tl, i.tl, rp.tl, years(t):4:0, (xmgm.l(m,r,i,rp,t)) / ; ) ;
*     put "amw",  r.tl, i.tl, rp.tl, years(t):4:0, (amw(r,i,rp,t)) / ;
*     put "gw",   r.tl, i.tl, rp.tl, years(t):4:0, (gw(r,i,rp,t)) / ;
   ) ;

   loop((r,i,aa,t),
      put "xa",     r.tl, i.tl, aa.tl, years(t):4:0, ((xa.l(r,i,aa,t)/xScale(r,aa))/inScale) / ;
      put "pa",     r.tl, i.tl, aa.tl, years(t):4:0, (pa.l(r,i,aa,t)) / ;
      put "alphaa", r.tl, i.tl, aa.tl, years(t):4:0, (alphaa(r,i,aa,t)) / ;
*     put "alphad", r.tl, i.tl, aa.tl, years(t):4:0, (alphad(r,i,aa,t)) / ;
*     put "alpham", r.tl, i.tl, aa.tl, years(t):4:0, (alpham(r,i,aa,t)) / ;
   ) ;

   loop((r,i,h,t),
      put "eh",     r.tl, i.tl, h.tl, years(t):4:0, (eh.l(r,i,t)) / ;
      put "bh",     r.tl, i.tl, h.tl, years(t):4:0, (bh.l(r,i,t)) / ;
   ) ;

   loop((m,t),
      put "xtmg", "GBL", m.tl, "", years(t):4:0, (xtmg.l(m,t)/1e-6) / ;
      put "ptmg", "GBL", m.tl, "", years(t):4:0, (ptmg.l(m,t)) / ;
   ) ;

*  Investment variables

   loop((r,t),
      put "arent",  r.tl, "", "", years(t):4:0, (100*arent.l(r,t)) / ;
      put "rorc",   r.tl, "", "", years(t):4:0, (100*rorc.l(r,t)) / ;
      put "rore",   r.tl, "", "", years(t):4:0, (100*rore.l(r,t)) / ;
      put "risk",   r.tl, "", "", years(t):4:0, (risk(r,t)) / ;
      put "kapend", r.tl, "", "", years(t):4:0, (kapend.l(r,t)/inScale) / ;
      put "kstock", r.tl, "", "", years(t):4:0, (kstock.l(r,t)/inScale) / ;
      put "xi",     r.tl, "", "", years(t):4:0, (xi.l(r,t)/inScale) / ;
      loop(cap, put "pcap",   r.tl, "", "", years(t):4:0, (pft.l(r,cap,t)) / ; ) ;
   ) ;

   loop((r,fp,t)$xft.l(r,fp,t),
      put "xft",   r.tl, fp.tl, "", years(t):4:0, (xft.l(r,fp,t)/inscale) / ;
      put "pft",   r.tl, fp.tl, "", years(t):4:0, (pft.l(r,fp,t)) / ;
   ) ;

   loop(t,
      put "rorg",   "GBL", "", "", years(t):4:0, (100*rorg.l(t)) / ;
   ) ;

   $$iftheni "%simType%" == "RcvDyn"
      if(1,
         loop((r,tranche,t),
            put "PopScen", r.tl, tranche.tl, "", years(t):4:0,
               (popScen("%POPSCEN%", r, tranche, t)) / ;
         ) ;
         loop((r,t),
            put "GDPScen", r.tl, "", "", years(t):4:0,
               gdpScen("%SSPMOD%","%SSPSCEN%","GDP",r,t) / ;
         ) ;
      ) ;
   $$endif

   if(1,
      loop(r,
         put "save",  r.tl, "", "", (2011):4:0, (save(r)) / ;
         put "vdep",  r.tl, "", "", (2011):4:0, (vdep(r)) / ;
         loop(fp,
            loop(a0,
               put "evfp", r.tl, fp.tl, a0.tl, (2011):4:0, (evfp(fp,a0,r)) / ;
               put "evfb",  r.tl, fp.tl, a0.tl, (2011):4:0, (evfb(fp,a0,r)) / ;
               put "evos", r.tl, fp.tl, a0.tl, (2011):4:0, (evos(fp,a0,r)) / ;
               put "fbep", r.tl, fp.tl, a0.tl, (2011):4:0, (fbep(fp,a0,r)) / ;
               put "ftrv", r.tl, fp.tl, a0.tl, (2011):4:0, (ftrv(fp,a0,r)) / ;
            ) ;
         ) ;
         loop((i0,a0),
            put "vdfp", r.tl, i0.tl, a0.tl, (2011):4:0, (vdfp(i0,a0,r)) / ;
            put "vdfb", r.tl, i0.tl, a0.tl, (2011):4:0, (vdfb(i0,a0,r)) / ;
            put "vmfp", r.tl, i0.tl, a0.tl, (2011):4:0, (vmfp(i0,a0,r)) / ;
            put "vmfb", r.tl, i0.tl, a0.tl, (2011):4:0, (vmfb(i0,a0,r)) / ;
         ) ;
         loop(i0,
            put "vdpp", r.tl, i0.tl, "", (2011):4:0, (vdpp(i0,r)) / ;
            put "vmpp", r.tl, i0.tl, "", (2011):4:0, (vmpp(i0,r)) / ;
            put "vdpb", r.tl, i0.tl, "", (2011):4:0, (vdpb(i0,r)) / ;
            put "vmpb", r.tl, i0.tl, "", (2011):4:0, (vmpb(i0,r)) / ;
            put "vdgp", r.tl, i0.tl, "", (2011):4:0, (vdgp(i0,r)) / ;
            put "vmgp", r.tl, i0.tl, "", (2011):4:0, (vmgp(i0,r)) / ;
            put "vdgb", r.tl, i0.tl, "", (2011):4:0, (vdgb(i0,r)) / ;
            put "vmgb", r.tl, i0.tl, "", (2011):4:0, (vmgb(i0,r)) / ;
            put "vdip", r.tl, i0.tl, "", (2011):4:0, (vdip(i0,r)) / ;
            put "vmip", r.tl, i0.tl, "", (2011):4:0, (vmip(i0,r)) / ;
            put "vdib", r.tl, i0.tl, "", (2011):4:0, (vdib(i0,r)) / ;
            put "vmib", r.tl, i0.tl, "", (2011):4:0, (vmib(i0,r)) / ;
            put "vst",  r.tl, i0.tl, "", (2011):4:0, (vst(i0,r)) / ;
         ) ;
         loop((i0,rp),
            put "vxsb",  r.tl, i0.tl, rp.tl, (2011):4:0, (vxsb(i0,r,rp)) / ;
            put "vfob",  r.tl, i0.tl, rp.tl, (2011):4:0, (vfob(i0,r,rp)) / ;
            put "vmsb",  r.tl, i0.tl, rp.tl, (2011):4:0, (vmsb(i0,r,rp)) / ;
            put "vcif",  r.tl, i0.tl, rp.tl, (2011):4:0, (vcif(i0,r,rp)) / ;
         ) ;
      ) ;
   ) ;
) ;


* === NEOS bundle fix: recompute pdp/pmp for ALL cells (alpha=0 too) ===
pdp.l(r,i,aa,tsim) = pd.l(r,i,tsim) * (1 + dintx.l(r,i,aa,tsim)) ;
pmp.l(r,i,aa,tsim) = pmt.l(r,i,tsim) * (1 + mintx.l(r,i,aa,tsim)) ;
execute_unload "out.gdx" ;
