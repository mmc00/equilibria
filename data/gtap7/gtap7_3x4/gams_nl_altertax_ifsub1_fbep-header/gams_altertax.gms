$setGlobal simType   CompStat
$setGlobal simName   COMP
$setGlobal baseName  9x10
$setGlobal inDir     .
$setGlobal outDir    .
$setGlobal utility   cde
$setGlobal savfFlag  capFix
$setGlobal ifCal     0
$setGlobal ifSUB     1
$setGlobal ifCSV     0
$setGlobal ifMCP     0
* -------------------------------------------------------------------------
*
*  Standard model diagnostics
*
*  Model preamble -- user options
*
* -------------------------------------------------------------------------

$setGlobal simType   CompStat
$setGlobal simName   COMP
$if not setGlobal baseName $setGlobal baseName  9x10
$if not setGlobal inDir $setGlobal inDir     ../data
$if not setGlobal outDir $setGlobal outDir    ../output
$setGlobal utility   cde
$setGlobal savfFlag  capFix
$setGlobal ifCal       0
$setGlobal ifSUB     1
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
   ifMCP       "Set to 1 to solve using MCP"           / 1 /
;

*  CSV results go to this file

file
   csv      / "%outDir%/%simName%.csv" /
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

file debug / "%outDir%/%simName%DBG.csv" / ;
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


* getData.gms REPLACEMENT (aggregated subset) -- from v7_consolidated.gdx
sets
   acts           "Activities"      / a_Food, a_Mnfcs, a_Svces /
   comm           "Commodities"     / c_Food, c_Mnfcs, c_Svces /
   marg(comm)     "Margin comm"     / c_Svces /
   reg            "Regions"         / USA, EU_28, EGY, ROW /
   endw           "Endowments"      / Land, UnSkLab, SkLab, Capital, NatRes /
   endwf(endw)    "Fixed factors"   / NatRes /
   endwm(endw)    "Mobile factors"  / UnSkLab, SkLab, Capital /
   endws(endw)    "Sluggish factors"/ Land /
;

set stdlab "Standard SAM labels" /
   TRD, hhd, gov, inv, deprY, tmg, itax, ptax, mtax, etax, vtax, vsub, dtax, ctax, bop, tot
/ ;

set findem(stdlab) "Final demand accounts" / hhd, gov, inv, tmg / ;

set is "SAM accounts" /
   a_Food, a_Mnfcs, a_Svces, c_Food, c_Mnfcs, c_Svces, Land, UnSkLab, SkLab, Capital, NatRes, TRD, hhd, gov, inv, deprY, tmg, itax, ptax, mtax, etax,
   vtax, vsub, dtax, ctax, bop, tot, USA, EU_28, EGY, ROW
/ ;
alias(is, js) ;

set aa(is) "Armington agents" / a_Food, a_Mnfcs, a_Svces, hhd, gov, inv, tmg / ;
set a(aa)  "Activities"       / a_Food, a_Mnfcs, a_Svces / ;
set i(is)  "Commodities"      / c_Food, c_Mnfcs, c_Svces / ;
alias(i, j) ;

set r(is)  "Regions" / USA, EU_28, EGY, ROW / ;
alias(r,s) ; alias(r,d) ; alias(r,rp) ;

set fp(is) "Factors"          / Land, UnSkLab, SkLab, Capital, NatRes / ;
set fnm(fp) "Non-mobile"      / NatRes / ;
set fm(fp) "Mobile factors" ;
fm(fp)$(not fnm(fp)) = yes ;

set fd(aa) "Domestic final demand agents" / hhd, gov, inv, tmg / ;
set h(fd)  "Households"   / hhd / ;
set gov(fd) "Government"  / gov / ;
set inv(fd) "Investment"  / inv / ;
set fdc(fd) "CES final demand" / gov, inv / ;
set tmg(fd) "Trade margins" / tmg / ;

alias(i0,i) ; alias(a0,a) ; alias(j0,i0) ; alias(m0,i0) ;
set mapa0(a,a0) ; set mapi0(i,i0) ;
mapa0(a,a0)$(sameas(a,a0)) = yes ;
mapi0(i,i0)$(sameas(i,i0)) = yes ;

$onImplicitAssign
parameter vdfb(*,*,*) ;
vdfb("c_Food","a_Food","USA") = 401338.6875 ;
vdfb("c_Food","a_Food","EU_28") = 469403.75 ;
vdfb("c_Food","a_Food","EGY") = 27695.533203125 ;
vdfb("c_Food","a_Food","ROW") = 2689981.5 ;
vdfb("c_Food","a_Mnfcs","USA") = 30904.291015625 ;
vdfb("c_Food","a_Mnfcs","EU_28") = 49343.6015625 ;
vdfb("c_Food","a_Mnfcs","EGY") = 2754.71728515625 ;
vdfb("c_Food","a_Mnfcs","ROW") = 431387.15625 ;
vdfb("c_Food","a_Svces","USA") = 215868.828125 ;
vdfb("c_Food","a_Svces","EU_28") = 217117.71875 ;
vdfb("c_Food","a_Svces","EGY") = 8036.35107421875 ;
vdfb("c_Food","a_Svces","ROW") = 766602.125 ;
vdfb("c_Mnfcs","a_Food","USA") = 136245.453125 ;
vdfb("c_Mnfcs","a_Food","EU_28") = 114640.0546875 ;
vdfb("c_Mnfcs","a_Food","EGY") = 3869.05346679688 ;
vdfb("c_Mnfcs","a_Food","ROW") = 490844.5 ;
vdfb("c_Mnfcs","a_Mnfcs","USA") = 2414698 ;
vdfb("c_Mnfcs","a_Mnfcs","EU_28") = 2027558.625 ;
vdfb("c_Mnfcs","a_Mnfcs","EGY") = 34429.55078125 ;
vdfb("c_Mnfcs","a_Mnfcs","ROW") = 13027621 ;
vdfb("c_Mnfcs","a_Svces","USA") = 1656444.875 ;
vdfb("c_Mnfcs","a_Svces","EU_28") = 1295581.125 ;
vdfb("c_Mnfcs","a_Svces","EGY") = 37126.3046875 ;
vdfb("c_Mnfcs","a_Svces","ROW") = 5722241 ;
vdfb("c_Svces","a_Food","USA") = 327416.25 ;
vdfb("c_Svces","a_Food","EU_28") = 421026.0625 ;
vdfb("c_Svces","a_Food","EGY") = 3666.37768554688 ;
vdfb("c_Svces","a_Food","ROW") = 1213033.25 ;
vdfb("c_Svces","a_Mnfcs","USA") = 1466419.875 ;
vdfb("c_Svces","a_Mnfcs","EU_28") = 1703448.25 ;
vdfb("c_Svces","a_Mnfcs","EGY") = 17331.716796875 ;
vdfb("c_Svces","a_Mnfcs","ROW") = 5081942 ;
vdfb("c_Svces","a_Svces","USA") = 5964420.5 ;
vdfb("c_Svces","a_Svces","EU_28") = 7351376 ;
vdfb("c_Svces","a_Svces","EGY") = 23348.634765625 ;
vdfb("c_Svces","a_Svces","ROW") = 11327717 ;
parameter vdfp(*,*,*) ;
vdfp("c_Food","a_Food","USA") = 400262.625 ;
vdfp("c_Food","a_Food","EU_28") = 467984.15625 ;
vdfp("c_Food","a_Food","EGY") = 27695.556640625 ;
vdfp("c_Food","a_Food","ROW") = 2706857 ;
vdfp("c_Food","a_Mnfcs","USA") = 30915.623046875 ;
vdfp("c_Food","a_Mnfcs","EU_28") = 49715.078125 ;
vdfp("c_Food","a_Mnfcs","EGY") = 2754.67895507812 ;
vdfp("c_Food","a_Mnfcs","ROW") = 446283.1875 ;
vdfp("c_Food","a_Svces","USA") = 227806.59375 ;
vdfp("c_Food","a_Svces","EU_28") = 235708.671875 ;
vdfp("c_Food","a_Svces","EGY") = 8040.216796875 ;
vdfp("c_Food","a_Svces","ROW") = 798517.25 ;
vdfp("c_Mnfcs","a_Food","USA") = 138188.109375 ;
vdfp("c_Mnfcs","a_Food","EU_28") = 120809.8125 ;
vdfp("c_Mnfcs","a_Food","EGY") = 3869.14428710938 ;
vdfp("c_Mnfcs","a_Food","ROW") = 506264.1875 ;
vdfp("c_Mnfcs","a_Mnfcs","USA") = 2432911.75 ;
vdfp("c_Mnfcs","a_Mnfcs","EU_28") = 2067180 ;
vdfp("c_Mnfcs","a_Mnfcs","EGY") = 34432.3671875 ;
vdfp("c_Mnfcs","a_Mnfcs","ROW") = 13403582 ;
vdfp("c_Mnfcs","a_Svces","USA") = 1724483.625 ;
vdfp("c_Mnfcs","a_Svces","EU_28") = 1456607.125 ;
vdfp("c_Mnfcs","a_Svces","EGY") = 37117.03125 ;
vdfp("c_Mnfcs","a_Svces","ROW") = 6027506 ;
vdfp("c_Svces","a_Food","USA") = 326163.1875 ;
vdfp("c_Svces","a_Food","EU_28") = 426537 ;
vdfp("c_Svces","a_Food","EGY") = 3666.52465820312 ;
vdfp("c_Svces","a_Food","ROW") = 1235233.875 ;
vdfp("c_Svces","a_Mnfcs","USA") = 1478080 ;
vdfp("c_Svces","a_Mnfcs","EU_28") = 1753280.375 ;
vdfp("c_Svces","a_Mnfcs","EGY") = 17329.5546875 ;
vdfp("c_Svces","a_Mnfcs","ROW") = 5246352.5 ;
vdfp("c_Svces","a_Svces","USA") = 6033425.5 ;
vdfp("c_Svces","a_Svces","EU_28") = 7598001.5 ;
vdfp("c_Svces","a_Svces","EGY") = 23353.185546875 ;
vdfp("c_Svces","a_Svces","ROW") = 11619726 ;
parameter vmfb(*,*,*) ;
vmfb("c_Food","a_Food","USA") = 43748.69921875 ;
vmfb("c_Food","a_Food","EU_28") = 206644.484375 ;
vmfb("c_Food","a_Food","EGY") = 11735.265625 ;
vmfb("c_Food","a_Food","ROW") = 325399.96875 ;
vmfb("c_Food","a_Mnfcs","USA") = 4259.7392578125 ;
vmfb("c_Food","a_Mnfcs","EU_28") = 28504.16015625 ;
vmfb("c_Food","a_Mnfcs","EGY") = 1035.88098144531 ;
vmfb("c_Food","a_Mnfcs","ROW") = 51126.41015625 ;
vmfb("c_Food","a_Svces","USA") = 22031.775390625 ;
vmfb("c_Food","a_Svces","EU_28") = 73051.9609375 ;
vmfb("c_Food","a_Svces","EGY") = 3362.70483398438 ;
vmfb("c_Food","a_Svces","ROW") = 100929.1171875 ;
vmfb("c_Mnfcs","a_Food","USA") = 17940.8125 ;
vmfb("c_Mnfcs","a_Food","EU_28") = 81098.8125 ;
vmfb("c_Mnfcs","a_Food","EGY") = 5071.47607421875 ;
vmfb("c_Mnfcs","a_Food","ROW") = 172820.9375 ;
vmfb("c_Mnfcs","a_Mnfcs","USA") = 833647.25 ;
vmfb("c_Mnfcs","a_Mnfcs","EU_28") = 2418261 ;
vmfb("c_Mnfcs","a_Mnfcs","EGY") = 33492.08984375 ;
vmfb("c_Mnfcs","a_Mnfcs","ROW") = 4396335 ;
vmfb("c_Mnfcs","a_Svces","USA") = 339013.15625 ;
vmfb("c_Mnfcs","a_Svces","EU_28") = 963546.25 ;
vmfb("c_Mnfcs","a_Svces","EGY") = 22280.71484375 ;
vmfb("c_Mnfcs","a_Svces","ROW") = 1759000.625 ;
vmfb("c_Svces","a_Food","USA") = 4873.73828125 ;
vmfb("c_Svces","a_Food","EU_28") = 48338.53125 ;
vmfb("c_Svces","a_Food","EGY") = 822.921203613281 ;
vmfb("c_Svces","a_Food","ROW") = 45570.828125 ;
vmfb("c_Svces","a_Mnfcs","USA") = 32590.166015625 ;
vmfb("c_Svces","a_Mnfcs","EU_28") = 283310.125 ;
vmfb("c_Svces","a_Mnfcs","EGY") = 4579.7578125 ;
vmfb("c_Svces","a_Mnfcs","ROW") = 276611.4375 ;
vmfb("c_Svces","a_Svces","USA") = 223731.390625 ;
vmfb("c_Svces","a_Svces","EU_28") = 929014.75 ;
vmfb("c_Svces","a_Svces","EGY") = 5294.8525390625 ;
vmfb("c_Svces","a_Svces","ROW") = 775888.25 ;
parameter vmfp(*,*,*) ;
vmfp("c_Food","a_Food","USA") = 43758.36328125 ;
vmfp("c_Food","a_Food","EU_28") = 208986.109375 ;
vmfp("c_Food","a_Food","EGY") = 11735.599609375 ;
vmfp("c_Food","a_Food","ROW") = 334961.4375 ;
vmfp("c_Food","a_Mnfcs","USA") = 4261.42333984375 ;
vmfp("c_Food","a_Mnfcs","EU_28") = 29212.48828125 ;
vmfp("c_Food","a_Mnfcs","EGY") = 1037.41589355469 ;
vmfp("c_Food","a_Mnfcs","ROW") = 54165.50390625 ;
vmfp("c_Food","a_Svces","USA") = 22638.6484375 ;
vmfp("c_Food","a_Svces","EU_28") = 79170.9375 ;
vmfp("c_Food","a_Svces","EGY") = 3339.70043945312 ;
vmfp("c_Food","a_Svces","ROW") = 106824.7578125 ;
vmfp("c_Mnfcs","a_Food","USA") = 17975.595703125 ;
vmfp("c_Mnfcs","a_Food","EU_28") = 83733.3359375 ;
vmfp("c_Mnfcs","a_Food","EGY") = 5070.9599609375 ;
vmfp("c_Mnfcs","a_Food","ROW") = 176957.8125 ;
vmfp("c_Mnfcs","a_Mnfcs","USA") = 838350.75 ;
vmfp("c_Mnfcs","a_Mnfcs","EU_28") = 2455217.25 ;
vmfp("c_Mnfcs","a_Mnfcs","EGY") = 33473.390625 ;
vmfp("c_Mnfcs","a_Mnfcs","ROW") = 4576963.5 ;
vmfp("c_Mnfcs","a_Svces","USA") = 349581.84375 ;
vmfp("c_Mnfcs","a_Svces","EU_28") = 1083476.625 ;
vmfp("c_Mnfcs","a_Svces","EGY") = 22345.7109375 ;
vmfp("c_Mnfcs","a_Svces","ROW") = 1841389.5 ;
vmfp("c_Svces","a_Food","USA") = 4850.658203125 ;
vmfp("c_Svces","a_Food","EU_28") = 48596.66796875 ;
vmfp("c_Svces","a_Food","EGY") = 822.992431640625 ;
vmfp("c_Svces","a_Food","ROW") = 46586.765625 ;
vmfp("c_Svces","a_Mnfcs","USA") = 32589.646484375 ;
vmfp("c_Svces","a_Mnfcs","EU_28") = 287564.9375 ;
vmfp("c_Svces","a_Mnfcs","EGY") = 4579.95068359375 ;
vmfp("c_Svces","a_Mnfcs","ROW") = 283997.40625 ;
vmfp("c_Svces","a_Svces","USA") = 223967.46875 ;
vmfp("c_Svces","a_Svces","EU_28") = 954200.875 ;
vmfp("c_Svces","a_Svces","EGY") = 5298.10400390625 ;
vmfp("c_Svces","a_Svces","ROW") = 796068.0625 ;
parameter makb(*,*,*) ;
makb("c_Food","a_Food","USA") = 1412969.75 ;
makb("c_Food","a_Food","EU_28") = 1971613.25 ;
makb("c_Food","a_Food","EGY") = 118460.03125 ;
makb("c_Food","a_Food","ROW") = 8602470 ;
makb("c_Mnfcs","a_Mnfcs","USA") = 7470002 ;
makb("c_Mnfcs","a_Mnfcs","EU_28") = 9219471 ;
makb("c_Mnfcs","a_Mnfcs","EGY") = 164986.265625 ;
makb("c_Mnfcs","a_Mnfcs","ROW") = 33272376 ;
makb("c_Svces","a_Svces","USA") = 22274340 ;
makb("c_Svces","a_Svces","EU_28") = 24502778 ;
makb("c_Svces","a_Svces","EGY") = 257734 ;
makb("c_Svces","a_Svces","ROW") = 46250548 ;
parameter maks(*,*,*) ;
maks("c_Food","a_Food","USA") = 1403337.75 ;
maks("c_Food","a_Food","EU_28") = 1974004.25 ;
maks("c_Food","a_Food","EGY") = 118458.140625 ;
maks("c_Food","a_Food","ROW") = 8565205 ;
maks("c_Mnfcs","a_Mnfcs","USA") = 7381256.5 ;
maks("c_Mnfcs","a_Mnfcs","EU_28") = 9191767 ;
maks("c_Mnfcs","a_Mnfcs","EGY") = 164970 ;
maks("c_Mnfcs","a_Mnfcs","ROW") = 33086318 ;
maks("c_Svces","a_Svces","USA") = 21652660 ;
maks("c_Svces","a_Svces","EU_28") = 24296384 ;
maks("c_Svces","a_Svces","EGY") = 257758.734375 ;
maks("c_Svces","a_Svces","ROW") = 45910528 ;
parameter evfb(*,*,*) ;
evfb("Land","a_Food","USA") = 46802.55859375 ;
evfb("Land","a_Food","EU_28") = 66483.0625 ;
evfb("Land","a_Food","EGY") = 4434.84765625 ;
evfb("Land","a_Food","ROW") = 539280.8125 ;
evfb("UnSkLab","a_Food","USA") = 113543.890625 ;
evfb("UnSkLab","a_Food","EU_28") = 144311.6875 ;
evfb("UnSkLab","a_Food","EGY") = 25940.7734375 ;
evfb("UnSkLab","a_Food","ROW") = 1363315.75 ;
evfb("UnSkLab","a_Mnfcs","USA") = 944070.8125 ;
evfb("UnSkLab","a_Mnfcs","EU_28") = 437133.875 ;
evfb("UnSkLab","a_Mnfcs","EGY") = 8105.26953125 ;
evfb("UnSkLab","a_Mnfcs","ROW") = 2199667.5 ;
evfb("UnSkLab","a_Svces","USA") = 3198268.75 ;
evfb("UnSkLab","a_Svces","EU_28") = 1645201.5 ;
evfb("UnSkLab","a_Svces","EGY") = 21895.318359375 ;
evfb("UnSkLab","a_Svces","ROW") = 5476158 ;
evfb("SkLab","a_Food","USA") = 110450.078125 ;
evfb("SkLab","a_Food","EU_28") = 94321.4140625 ;
evfb("SkLab","a_Food","EGY") = 6626.92529296875 ;
evfb("SkLab","a_Food","ROW") = 231481.671875 ;
evfb("SkLab","a_Mnfcs","USA") = 601575.375 ;
evfb("SkLab","a_Mnfcs","EU_28") = 476383.84375 ;
evfb("SkLab","a_Mnfcs","EGY") = 10519.0703125 ;
evfb("SkLab","a_Mnfcs","ROW") = 926681.3125 ;
evfb("SkLab","a_Svces","USA") = 5146643 ;
evfb("SkLab","a_Svces","EU_28") = 2600089.75 ;
evfb("SkLab","a_Svces","EGY") = 63767.16015625 ;
evfb("SkLab","a_Svces","ROW") = 5346061.5 ;
evfb("Capital","a_Food","USA") = 180113.890625 ;
evfb("Capital","a_Food","EU_28") = 266109.1875 ;
evfb("Capital","a_Food","EGY") = 27050.275390625 ;
evfb("Capital","a_Food","ROW") = 1227024.75 ;
evfb("Capital","a_Mnfcs","USA") = 680215.625 ;
evfb("Capital","a_Mnfcs","EU_28") = 1100071.625 ;
evfb("Capital","a_Mnfcs","EGY") = 45921.734375 ;
evfb("Capital","a_Mnfcs","ROW") = 4684058 ;
evfb("Capital","a_Svces","USA") = 3460679 ;
evfb("Capital","a_Svces","EU_28") = 6271296 ;
evfb("Capital","a_Svces","EGY") = 71488.09375 ;
evfb("Capital","a_Svces","ROW") = 12180290 ;
evfb("NatRes","a_Food","USA") = 3523.19140625 ;
evfb("NatRes","a_Food","EU_28") = 8274.9306640625 ;
evfb("NatRes","a_Food","EGY") = 1082.70642089844 ;
evfb("NatRes","a_Food","ROW") = 99970.5859375 ;
evfb("NatRes","a_Mnfcs","USA") = 99402.921875 ;
evfb("NatRes","a_Mnfcs","EU_28") = 30643.66796875 ;
evfb("NatRes","a_Mnfcs","EGY") = 6314.15625 ;
evfb("NatRes","a_Mnfcs","ROW") = 802933.4375 ;
parameter evfp(*,*,*) ;
evfp("Land","a_Food","USA") = 39662.2890625 ;
evfp("Land","a_Food","EU_28") = 30192.296875 ;
evfp("Land","a_Food","EGY") = 4466.29150390625 ;
evfp("Land","a_Food","ROW") = 523612 ;
evfp("UnSkLab","a_Food","USA") = 127987.078125 ;
evfp("UnSkLab","a_Food","EU_28") = 199597.03125 ;
evfp("UnSkLab","a_Food","EGY") = 26124.69921875 ;
evfp("UnSkLab","a_Food","ROW") = 1446146.5 ;
evfp("UnSkLab","a_Mnfcs","USA") = 1074356.875 ;
evfp("UnSkLab","a_Mnfcs","EU_28") = 670183 ;
evfp("UnSkLab","a_Mnfcs","EGY") = 8162.7373046875 ;
evfp("UnSkLab","a_Mnfcs","ROW") = 2407514.5 ;
evfp("UnSkLab","a_Svces","USA") = 3639644.5 ;
evfp("UnSkLab","a_Svces","EU_28") = 2482044 ;
evfp("UnSkLab","a_Svces","EGY") = 22050.560546875 ;
evfp("UnSkLab","a_Svces","ROW") = 6125692 ;
evfp("SkLab","a_Food","USA") = 120645.4609375 ;
evfp("SkLab","a_Food","EU_28") = 133635.1875 ;
evfp("SkLab","a_Food","EGY") = 6673.91162109375 ;
evfp("SkLab","a_Food","ROW") = 254939 ;
evfp("SkLab","a_Mnfcs","USA") = 684595.5 ;
evfp("SkLab","a_Mnfcs","EU_28") = 719453.5625 ;
evfp("SkLab","a_Mnfcs","EGY") = 10593.65234375 ;
evfp("SkLab","a_Mnfcs","ROW") = 1058391.75 ;
evfp("SkLab","a_Svces","USA") = 5856903 ;
evfp("SkLab","a_Svces","EU_28") = 3946317 ;
evfp("SkLab","a_Svces","EGY") = 64219.28125 ;
evfp("SkLab","a_Svces","ROW") = 6134960.5 ;
evfp("Capital","a_Food","USA") = 180205.6875 ;
evfp("Capital","a_Food","EU_28") = 245389.40625 ;
evfp("Capital","a_Food","EGY") = 27242.06640625 ;
evfp("Capital","a_Food","ROW") = 1231772.25 ;
evfp("Capital","a_Mnfcs","USA") = 702530.375 ;
evfp("Capital","a_Mnfcs","EU_28") = 1128427.25 ;
evfp("Capital","a_Mnfcs","EGY") = 46247.32421875 ;
evfp("Capital","a_Mnfcs","ROW") = 4788497 ;
evfp("Capital","a_Svces","USA") = 3574208 ;
evfp("Capital","a_Svces","EU_28") = 6460856 ;
evfp("Capital","a_Svces","EGY") = 71994.953125 ;
evfp("Capital","a_Svces","ROW") = 12459843 ;
evfp("NatRes","a_Food","USA") = 3638.77099609375 ;
evfp("NatRes","a_Food","EU_28") = 8543.3251953125 ;
evfp("NatRes","a_Food","EGY") = 1090.38293457031 ;
evfp("NatRes","a_Food","ROW") = 101873.9453125 ;
evfp("NatRes","a_Mnfcs","USA") = 102663.875 ;
evfp("NatRes","a_Mnfcs","EU_28") = 31532.984375 ;
evfp("NatRes","a_Mnfcs","EGY") = 6358.92431640625 ;
evfp("NatRes","a_Mnfcs","ROW") = 820570.25 ;
parameter evos(*,*,*) ;
evos("Land","a_Food","USA") = 42769.04296875 ;
evos("Land","a_Food","EU_28") = 63160.9609375 ;
evos("Land","a_Food","EGY") = 3994.71484375 ;
evos("Land","a_Food","ROW") = 499510.0625 ;
evos("UnSkLab","a_Food","USA") = 96125.0859375 ;
evos("UnSkLab","a_Food","EU_28") = 99996.9375 ;
evos("UnSkLab","a_Food","EGY") = 25146.54296875 ;
evos("UnSkLab","a_Food","ROW") = 1241400.125 ;
evos("UnSkLab","a_Mnfcs","USA") = 799240.625 ;
evos("UnSkLab","a_Mnfcs","EU_28") = 302900.28125 ;
evos("UnSkLab","a_Mnfcs","EGY") = 7857.109375 ;
evos("UnSkLab","a_Mnfcs","ROW") = 2002960.5 ;
evos("UnSkLab","a_Svces","USA") = 2707621.25 ;
evos("UnSkLab","a_Svces","EU_28") = 1139998.625 ;
evos("UnSkLab","a_Svces","EGY") = 21224.947265625 ;
evos("UnSkLab","a_Svces","ROW") = 4986448.5 ;
evos("SkLab","a_Food","USA") = 93505.890625 ;
evos("SkLab","a_Food","EU_28") = 64761.16796875 ;
evos("SkLab","a_Food","EGY") = 6424.0263671875 ;
evos("SkLab","a_Food","ROW") = 203893.09375 ;
evos("SkLab","a_Mnfcs","USA") = 509287.46875 ;
evos("SkLab","a_Mnfcs","EU_28") = 327085.59375 ;
evos("SkLab","a_Mnfcs","EGY") = 10197.0048828125 ;
evos("SkLab","a_Mnfcs","ROW") = 816237.0625 ;
evos("SkLab","a_Svces","USA") = 4357094.5 ;
evos("SkLab","a_Svces","EU_28") = 1785224 ;
evos("SkLab","a_Svces","EGY") = 61814.78125 ;
evos("SkLab","a_Svces","ROW") = 4708904 ;
evos("Capital","a_Food","USA") = 164591.390625 ;
evos("Capital","a_Food","EU_28") = 250340.140625 ;
evos("Capital","a_Food","EGY") = 24365.69921875 ;
evos("Capital","a_Food","ROW") = 1131284.375 ;
evos("Capital","a_Mnfcs","USA") = 621593.625 ;
evos("Capital","a_Mnfcs","EU_28") = 1034883.8125 ;
evos("Capital","a_Mnfcs","EGY") = 41364.27734375 ;
evos("Capital","a_Mnfcs","ROW") = 4318577.5 ;
evos("Capital","a_Svces","USA") = 3162432.25 ;
evos("Capital","a_Svces","EU_28") = 5899673 ;
evos("Capital","a_Svces","EGY") = 64393.328125 ;
evos("Capital","a_Svces","ROW") = 11229905 ;
evos("NatRes","a_Food","USA") = 3219.55810546875 ;
evos("NatRes","a_Food","EU_28") = 7782.79052734375 ;
evos("NatRes","a_Food","EGY") = 975.254211425781 ;
evos("NatRes","a_Food","ROW") = 91721.4609375 ;
evos("NatRes","a_Mnfcs","USA") = 90836.2421875 ;
evos("NatRes","a_Mnfcs","EU_28") = 28821.1796875 ;
evos("NatRes","a_Mnfcs","EGY") = 5687.513671875 ;
evos("NatRes","a_Mnfcs","ROW") = 736678.9375 ;
parameter vdpb(*,*) ;
vdpb("c_Food","USA") = 605788.75 ;
vdpb("c_Food","EU_28") = 671369.625 ;
vdpb("c_Food","EGY") = 73809.765625 ;
vdpb("c_Food","ROW") = 3791860.5 ;
vdpb("c_Mnfcs","USA") = 1010866.1875 ;
vdpb("c_Mnfcs","EU_28") = 586509.4375 ;
vdpb("c_Mnfcs","EGY") = 57105.234375 ;
vdpb("c_Mnfcs","ROW") = 2406071.75 ;
vdpb("c_Svces","USA") = 9342636 ;
vdpb("c_Svces","EU_28") = 6985546.5 ;
vdpb("c_Svces","EGY") = 123649.7265625 ;
vdpb("c_Svces","ROW") = 12569199 ;
parameter vdpp(*,*) ;
vdpp("c_Food","USA") = 661969.0625 ;
vdpp("c_Food","EU_28") = 880685.1875 ;
vdpp("c_Food","EGY") = 73809.7734375 ;
vdpp("c_Food","ROW") = 4072505.25 ;
vdpp("c_Mnfcs","USA") = 1110801.5 ;
vdpp("c_Mnfcs","EU_28") = 838773.25 ;
vdpp("c_Mnfcs","EGY") = 57101.76171875 ;
vdpp("c_Mnfcs","ROW") = 2786978 ;
vdpp("c_Svces","USA") = 9406622 ;
vdpp("c_Svces","EU_28") = 7346024.5 ;
vdpp("c_Svces","EGY") = 123660.3515625 ;
vdpp("c_Svces","ROW") = 13149996 ;
parameter vmpb(*,*) ;
vmpb("c_Food","USA") = 72427.2109375 ;
vmpb("c_Food","EU_28") = 284556.1875 ;
vmpb("c_Food","EGY") = 2514.5595703125 ;
vmpb("c_Food","ROW") = 470564.46875 ;
vmpb("c_Mnfcs","USA") = 542689.1875 ;
vmpb("c_Mnfcs","EU_28") = 852226.75 ;
vmpb("c_Mnfcs","EGY") = 2449.98022460938 ;
vmpb("c_Mnfcs","ROW") = 1250056.875 ;
vmpb("c_Svces","USA") = 139139.671875 ;
vmpb("c_Svces","EU_28") = 211272.859375 ;
vmpb("c_Svces","EGY") = 3.34364914894104 ;
vmpb("c_Svces","ROW") = 482247.375 ;
parameter vmpp(*,*) ;
vmpp("c_Food","USA") = 77014.078125 ;
vmpp("c_Food","EU_28") = 369113.625 ;
vmpp("c_Food","EGY") = 2515.48022460938 ;
vmpp("c_Food","ROW") = 535927.3125 ;
vmpp("c_Mnfcs","USA") = 589028.3125 ;
vmpp("c_Mnfcs","EU_28") = 1149682.875 ;
vmpp("c_Mnfcs","EGY") = 2457.23681640625 ;
vmpp("c_Mnfcs","ROW") = 1419385.5 ;
vmpp("c_Svces","USA") = 139151.96875 ;
vmpp("c_Svces","EU_28") = 230975.03125 ;
vmpp("c_Svces","EGY") = 3.34675478935242 ;
vmpp("c_Svces","ROW") = 500882.21875 ;
parameter vdgb(*,*) ;
vdgb("c_Food","USA") = 304.863250732422 ;
vdgb("c_Food","EU_28") = 3073.90478515625 ;
vdgb("c_Food","EGY") = 174.485641479492 ;
vdgb("c_Food","ROW") = 17866.697265625 ;
vdgb("c_Mnfcs","USA") = 313.901763916016 ;
vdgb("c_Mnfcs","EU_28") = 39289.27734375 ;
vdgb("c_Mnfcs","EGY") = 227.951873779297 ;
vdgb("c_Mnfcs","ROW") = 72063.484375 ;
vdgb("c_Svces","USA") = 2573501 ;
vdgb("c_Svces","EU_28") = 3830847 ;
vdgb("c_Svces","EGY") = 36945.18359375 ;
vdgb("c_Svces","ROW") = 6381851 ;
parameter vdgp(*,*) ;
vdgp("c_Food","USA") = 304.863250732422 ;
vdgp("c_Food","EU_28") = 3167.32958984375 ;
vdgp("c_Food","EGY") = 174.563552856445 ;
vdgp("c_Food","ROW") = 17387.796875 ;
vdgp("c_Mnfcs","USA") = 313.901763916016 ;
vdgp("c_Mnfcs","EU_28") = 44677.4375 ;
vdgp("c_Mnfcs","EGY") = 227.951171875 ;
vdgp("c_Mnfcs","ROW") = 73610.34375 ;
vdgp("c_Svces","USA") = 2573501 ;
vdgp("c_Svces","EU_28") = 3833597.5 ;
vdgp("c_Svces","EGY") = 36945.16796875 ;
vdgp("c_Svces","ROW") = 6403271 ;
parameter vmgb(*,*) ;
vmgb("c_Food","USA") = 2.69507169723511 ;
vmgb("c_Food","EU_28") = 238.841873168945 ;
vmgb("c_Food","EGY") = 6.71857929229736 ;
vmgb("c_Food","ROW") = 4093.91552734375 ;
vmgb("c_Mnfcs","USA") = 224.3232421875 ;
vmgb("c_Mnfcs","EU_28") = 71097.0390625 ;
vmgb("c_Mnfcs","EGY") = 139.281448364258 ;
vmgb("c_Mnfcs","ROW") = 76129.1953125 ;
vmgb("c_Svces","USA") = 93.2864379882812 ;
vmgb("c_Svces","EU_28") = 16579.259765625 ;
vmgb("c_Svces","EGY") = 155.893814086914 ;
vmgb("c_Svces","ROW") = 83805.7109375 ;
parameter vmgp(*,*) ;
vmgp("c_Food","USA") = 2.69507169723511 ;
vmgp("c_Food","EU_28") = 263.414611816406 ;
vmgp("c_Food","EGY") = 7.36717748641968 ;
vmgp("c_Food","ROW") = 4116.83642578125 ;
vmgp("c_Mnfcs","USA") = 224.3232421875 ;
vmgp("c_Mnfcs","EU_28") = 80789.9296875 ;
vmgp("c_Mnfcs","EGY") = 148.519607543945 ;
vmgp("c_Mnfcs","ROW") = 76012.84375 ;
vmgp("c_Svces","USA") = 93.2864379882812 ;
vmgp("c_Svces","EU_28") = 16658.74609375 ;
vmgp("c_Svces","EGY") = 178.342651367188 ;
vmgp("c_Svces","ROW") = 87234.4609375 ;
parameter vdib(*,*) ;
vdib("c_Food","USA") = 496.569061279297 ;
vdib("c_Food","EU_28") = 4602.1142578125 ;
vdib("c_Food","EGY") = 278.294830322266 ;
vdib("c_Food","ROW") = 103536.71875 ;
vdib("c_Mnfcs","USA") = 973131.5625 ;
vdib("c_Mnfcs","EU_28") = 506702.84375 ;
vdib("c_Mnfcs","EGY") = 5460.46923828125 ;
vdib("c_Mnfcs","ROW") = 2381677.75 ;
vdib("c_Svces","USA") = 2046067.375 ;
vdib("c_Svces","EU_28") = 2320778.25 ;
vdib("c_Svces","EGY") = 33823.80078125 ;
vdib("c_Svces","ROW") = 7717518 ;
parameter vdip(*,*) ;
vdip("c_Food","USA") = 496.569061279297 ;
vdip("c_Food","EU_28") = 4454.38134765625 ;
vdip("c_Food","EGY") = 278.294830322266 ;
vdip("c_Food","ROW") = 104856.703125 ;
vdip("c_Mnfcs","USA") = 988719.125 ;
vdip("c_Mnfcs","EU_28") = 524895.875 ;
vdip("c_Mnfcs","EGY") = 5460.5654296875 ;
vdip("c_Mnfcs","ROW") = 2485815 ;
vdip("c_Svces","USA") = 2047126.25 ;
vdip("c_Svces","EU_28") = 2500042.75 ;
vdip("c_Svces","EGY") = 33823.7578125 ;
vdip("c_Svces","ROW") = 7972085 ;
parameter vmib(*,*) ;
vmib("c_Food","USA") = 36.8429069519043 ;
vmib("c_Food","EU_28") = 2605.06494140625 ;
vmib("c_Food","EGY") = 2.81784653663635 ;
vmib("c_Food","ROW") = 13440.0009765625 ;
vmib("c_Mnfcs","USA") = 349989 ;
vmib("c_Mnfcs","EU_28") = 541234.4375 ;
vmib("c_Mnfcs","EGY") = 10.6157808303833 ;
vmib("c_Mnfcs","ROW") = 1498790.5 ;
vmib("c_Svces","USA") = 9748.8876953125 ;
vmib("c_Svces","EU_28") = 89180.8203125 ;
vmib("c_Svces","EGY") = 0.17856727540493 ;
vmib("c_Svces","ROW") = 138815.640625 ;
parameter vmip(*,*) ;
vmip("c_Food","USA") = 36.8429069519043 ;
vmip("c_Food","EU_28") = 2638.42724609375 ;
vmip("c_Food","EGY") = 2.8266978263855 ;
vmip("c_Food","ROW") = 13731.9384765625 ;
vmip("c_Mnfcs","USA") = 356602.125 ;
vmip("c_Mnfcs","EU_28") = 570352.1875 ;
vmip("c_Mnfcs","EGY") = 11.0267238616943 ;
vmip("c_Mnfcs","ROW") = 1587283.375 ;
vmip("c_Svces","USA") = 9750.0234375 ;
vmip("c_Svces","EU_28") = 96032.9921875 ;
vmip("c_Svces","EGY") = 0.179420351982117 ;
vmip("c_Svces","ROW") = 143643.546875 ;
parameter vst(*,*) ;
vst("c_Svces","USA") = 33505.671875 ;
vst("c_Svces","EU_28") = 243248.96875 ;
vst("c_Svces","EGY") = 898.660888671875 ;
vst("c_Svces","ROW") = 342605.96875 ;
parameter vxsb(*,*,*) ;
vxsb("c_Food","USA","USA") = 2.2000000171829E-5 ;
vxsb("c_Food","USA","EU_28") = 14443.1318359375 ;
vxsb("c_Food","USA","EGY") = 1746.48046875 ;
vxsb("c_Food","USA","ROW") = 142078.078125 ;
vxsb("c_Food","EU_28","USA") = 22127.18359375 ;
vxsb("c_Food","EU_28","EU_28") = 398606.25 ;
vxsb("c_Food","EU_28","EGY") = 2679.90405273438 ;
vxsb("c_Food","EU_28","ROW") = 133289.1875 ;
vxsb("c_Food","EGY","USA") = 144.456893920898 ;
vxsb("c_Food","EGY","EU_28") = 1115.40661621094 ;
vxsb("c_Food","EGY","EGY") = 2.2000000171829E-5 ;
vxsb("c_Food","EGY","ROW") = 4451.01708984375 ;
vxsb("c_Food","ROW","USA") = 111710.234375 ;
vxsb("c_Food","ROW","EU_28") = 140421.234375 ;
vxsb("c_Food","ROW","EGY") = 10807.072265625 ;
vxsb("c_Food","ROW","ROW") = 538296.8125 ;
vxsb("c_Mnfcs","USA","USA") = 2.30000005103648E-5 ;
vxsb("c_Mnfcs","USA","EU_28") = 238132.4375 ;
vxsb("c_Mnfcs","USA","EGY") = 4001.84155273438 ;
vxsb("c_Mnfcs","USA","ROW") = 1036167.5 ;
vxsb("c_Mnfcs","EU_28","USA") = 335031.28125 ;
vxsb("c_Mnfcs","EU_28","EU_28") = 2757584.25 ;
vxsb("c_Mnfcs","EU_28","EGY") = 16677.787109375 ;
vxsb("c_Mnfcs","EU_28","ROW") = 1539896.375 ;
vxsb("c_Mnfcs","EGY","USA") = 1666.25146484375 ;
vxsb("c_Mnfcs","EGY","EU_28") = 8608.7900390625 ;
vxsb("c_Mnfcs","EGY","EGY") = 2.30000005103648E-5 ;
vxsb("c_Mnfcs","EGY","ROW") = 16492.658203125 ;
vxsb("c_Mnfcs","ROW","USA") = 1642194.5 ;
vxsb("c_Mnfcs","ROW","EU_28") = 1664165.375 ;
vxsb("c_Mnfcs","ROW","EGY") = 35245.16796875 ;
vxsb("c_Mnfcs","ROW","ROW") = 5830251 ;
vxsb("c_Svces","USA","USA") = 1.99999994947575E-5 ;
vxsb("c_Svces","USA","EU_28") = 225400.015625 ;
vxsb("c_Svces","USA","EGY") = 2185.7685546875 ;
vxsb("c_Svces","USA","ROW") = 292787.71875 ;
vxsb("c_Svces","EU_28","USA") = 178623.75 ;
vxsb("c_Svces","EU_28","EU_28") = 753940.9375 ;
vxsb("c_Svces","EU_28","EGY") = 4452.22265625 ;
vxsb("c_Svces","EU_28","ROW") = 709490.9375 ;
vxsb("c_Svces","EGY","USA") = 3279.89184570312 ;
vxsb("c_Svces","EGY","EU_28") = 6880.0107421875 ;
vxsb("c_Svces","EGY","EGY") = 1.99999994947575E-5 ;
vxsb("c_Svces","EGY","ROW") = 7910.00537109375 ;
vxsb("c_Svces","ROW","USA") = 228273.46875 ;
vxsb("c_Svces","ROW","EU_28") = 591475.375 ;
vxsb("c_Svces","ROW","EGY") = 4218.95703125 ;
vxsb("c_Svces","ROW","ROW") = 792714.6875 ;
parameter vfob(*,*,*) ;
vfob("c_Food","USA","USA") = 2.2000000171829E-5 ;
vfob("c_Food","USA","EU_28") = 14446.3720703125 ;
vfob("c_Food","USA","EGY") = 1746.97399902344 ;
vfob("c_Food","USA","ROW") = 142112.484375 ;
vfob("c_Food","EU_28","USA") = 22127.052734375 ;
vfob("c_Food","EU_28","EU_28") = 398606.25 ;
vfob("c_Food","EU_28","EGY") = 2680.197265625 ;
vfob("c_Food","EU_28","ROW") = 133285.875 ;
vfob("c_Food","EGY","USA") = 144.457000732422 ;
vfob("c_Food","EGY","EU_28") = 1119.50341796875 ;
vfob("c_Food","EGY","EGY") = 2.2000000171829E-5 ;
vfob("c_Food","EGY","ROW") = 4451.37548828125 ;
vfob("c_Food","ROW","USA") = 111812.1328125 ;
vfob("c_Food","ROW","EU_28") = 140518.234375 ;
vfob("c_Food","ROW","EGY") = 10810.0107421875 ;
vfob("c_Food","ROW","ROW") = 539509.8125 ;
vfob("c_Mnfcs","USA","USA") = 2.30000005103648E-5 ;
vfob("c_Mnfcs","USA","EU_28") = 239208.109375 ;
vfob("c_Mnfcs","USA","EGY") = 4019.81787109375 ;
vfob("c_Mnfcs","USA","ROW") = 1038907.625 ;
vfob("c_Mnfcs","EU_28","USA") = 336307.84375 ;
vfob("c_Mnfcs","EU_28","EU_28") = 2757584.25 ;
vfob("c_Mnfcs","EU_28","EGY") = 16751.529296875 ;
vfob("c_Mnfcs","EU_28","ROW") = 1542924.75 ;
vfob("c_Mnfcs","EGY","USA") = 1666.25463867188 ;
vfob("c_Mnfcs","EGY","EU_28") = 8608.63671875 ;
vfob("c_Mnfcs","EGY","EGY") = 2.30000005103648E-5 ;
vfob("c_Mnfcs","EGY","ROW") = 16492.400390625 ;
vfob("c_Mnfcs","ROW","USA") = 1658426.5 ;
vfob("c_Mnfcs","ROW","EU_28") = 1752595.375 ;
vfob("c_Mnfcs","ROW","EGY") = 36051.85546875 ;
vfob("c_Mnfcs","ROW","ROW") = 5954598.5 ;
vfob("c_Svces","USA","USA") = 1.99999994947575E-5 ;
vfob("c_Svces","USA","EU_28") = 225400.015625 ;
vfob("c_Svces","USA","EGY") = 2185.7685546875 ;
vfob("c_Svces","USA","ROW") = 292787.71875 ;
vfob("c_Svces","EU_28","USA") = 178623.75 ;
vfob("c_Svces","EU_28","EU_28") = 753940.9375 ;
vfob("c_Svces","EU_28","EGY") = 4452.22265625 ;
vfob("c_Svces","EU_28","ROW") = 709490.9375 ;
vfob("c_Svces","EGY","USA") = 3279.89184570312 ;
vfob("c_Svces","EGY","EU_28") = 6880.0107421875 ;
vfob("c_Svces","EGY","EGY") = 1.99999994947575E-5 ;
vfob("c_Svces","EGY","ROW") = 7910.00537109375 ;
vfob("c_Svces","ROW","USA") = 228273.46875 ;
vfob("c_Svces","ROW","EU_28") = 591475.375 ;
vfob("c_Svces","ROW","EGY") = 4218.95703125 ;
vfob("c_Svces","ROW","ROW") = 792714.6875 ;
parameter vcif(*,*,*) ;
vcif("c_Food","USA","USA") = 2.2000000171829E-5 ;
vcif("c_Food","USA","EU_28") = 15239.5029296875 ;
vcif("c_Food","USA","EGY") = 1896.310546875 ;
vcif("c_Food","USA","ROW") = 150705.34375 ;
vcif("c_Food","EU_28","USA") = 23381.19140625 ;
vcif("c_Food","EU_28","EU_28") = 419184.28125 ;
vcif("c_Food","EU_28","EGY") = 2932.1953125 ;
vcif("c_Food","EU_28","ROW") = 142414.46875 ;
vcif("c_Food","EGY","USA") = 151.223327636719 ;
vcif("c_Food","EGY","EU_28") = 1223.96228027344 ;
vcif("c_Food","EGY","EGY") = 2.2000000171829E-5 ;
vcif("c_Food","EGY","ROW") = 4876.48388671875 ;
vcif("c_Food","ROW","USA") = 117262.1328125 ;
vcif("c_Food","ROW","EU_28") = 150034.5 ;
vcif("c_Food","ROW","EGY") = 11651.74609375 ;
vcif("c_Food","ROW","ROW") = 581844.6875 ;
vcif("c_Mnfcs","USA","USA") = 2.30000005103648E-5 ;
vcif("c_Mnfcs","USA","EU_28") = 246047.5 ;
vcif("c_Mnfcs","USA","EGY") = 4192.28955078125 ;
vcif("c_Mnfcs","USA","ROW") = 1066073.5 ;
vcif("c_Mnfcs","EU_28","USA") = 345615.71875 ;
vcif("c_Mnfcs","EU_28","EU_28") = 2823522.5 ;
vcif("c_Mnfcs","EU_28","EGY") = 17483.208984375 ;
vcif("c_Mnfcs","EU_28","ROW") = 1591416.25 ;
vcif("c_Mnfcs","EGY","USA") = 1739.55541992188 ;
vcif("c_Mnfcs","EGY","EU_28") = 9005.064453125 ;
vcif("c_Mnfcs","EGY","EGY") = 2.30000005103648E-5 ;
vcif("c_Mnfcs","EGY","ROW") = 17340.33984375 ;
vcif("c_Mnfcs","ROW","USA") = 1709645.625 ;
vcif("c_Mnfcs","ROW","EU_28") = 1818262.5 ;
vcif("c_Mnfcs","ROW","EGY") = 37745.80078125 ;
vcif("c_Mnfcs","ROW","ROW") = 6196885.5 ;
vcif("c_Svces","USA","USA") = 1.99999994947575E-5 ;
vcif("c_Svces","USA","EU_28") = 225400.015625 ;
vcif("c_Svces","USA","EGY") = 2185.7685546875 ;
vcif("c_Svces","USA","ROW") = 292787.71875 ;
vcif("c_Svces","EU_28","USA") = 178623.75 ;
vcif("c_Svces","EU_28","EU_28") = 753940.9375 ;
vcif("c_Svces","EU_28","EGY") = 4452.22265625 ;
vcif("c_Svces","EU_28","ROW") = 709490.9375 ;
vcif("c_Svces","EGY","USA") = 3279.89184570312 ;
vcif("c_Svces","EGY","EU_28") = 6880.0107421875 ;
vcif("c_Svces","EGY","EGY") = 1.99999994947575E-5 ;
vcif("c_Svces","EGY","ROW") = 7910.00537109375 ;
vcif("c_Svces","ROW","USA") = 228273.46875 ;
vcif("c_Svces","ROW","EU_28") = 591475.375 ;
vcif("c_Svces","ROW","EGY") = 4218.95703125 ;
vcif("c_Svces","ROW","ROW") = 792714.6875 ;
parameter vmsb(*,*,*) ;
vmsb("c_Food","USA","USA") = 2.2000000171829E-5 ;
vmsb("c_Food","USA","EU_28") = 16116.287109375 ;
vmsb("c_Food","USA","EGY") = 2580.044921875 ;
vmsb("c_Food","USA","ROW") = 164248.15625 ;
vmsb("c_Food","EU_28","USA") = 23881.623046875 ;
vmsb("c_Food","EU_28","EU_28") = 419184.28125 ;
vmsb("c_Food","EU_28","EGY") = 4062.962890625 ;
vmsb("c_Food","EU_28","ROW") = 158864.4375 ;
vmsb("c_Food","EGY","USA") = 154.804565429688 ;
vmsb("c_Food","EGY","EU_28") = 1249.11218261719 ;
vmsb("c_Food","EGY","EGY") = 2.2000000171829E-5 ;
vmsb("c_Food","EGY","ROW") = 5088.0302734375 ;
vmsb("c_Food","ROW","USA") = 118470.5703125 ;
vmsb("c_Food","ROW","EU_28") = 159051.046875 ;
vmsb("c_Food","ROW","EGY") = 12014.9384765625 ;
vmsb("c_Food","ROW","ROW") = 637353.375 ;
vmsb("c_Mnfcs","USA","USA") = 2.30000005103648E-5 ;
vmsb("c_Mnfcs","USA","EU_28") = 250592.015625 ;
vmsb("c_Mnfcs","USA","EGY") = 4462.439453125 ;
vmsb("c_Mnfcs","USA","ROW") = 1089765.25 ;
vmsb("c_Mnfcs","EU_28","USA") = 349860.625 ;
vmsb("c_Mnfcs","EU_28","EU_28") = 2823522.5 ;
vmsb("c_Mnfcs","EU_28","EGY") = 18214.6953125 ;
vmsb("c_Mnfcs","EU_28","ROW") = 1658276.125 ;
vmsb("c_Mnfcs","EGY","USA") = 1877.24072265625 ;
vmsb("c_Mnfcs","EGY","EU_28") = 9005.603515625 ;
vmsb("c_Mnfcs","EGY","EGY") = 2.30000005103648E-5 ;
vmsb("c_Mnfcs","EGY","ROW") = 17607.955078125 ;
vmsb("c_Mnfcs","ROW","USA") = 1731765.75 ;
vmsb("c_Mnfcs","ROW","EU_28") = 1844344.375 ;
vmsb("c_Mnfcs","ROW","EGY") = 40767.02734375 ;
vmsb("c_Mnfcs","ROW","ROW") = 6387483.5 ;
vmsb("c_Svces","USA","USA") = 1.99999994947575E-5 ;
vmsb("c_Svces","USA","EU_28") = 225400.015625 ;
vmsb("c_Svces","USA","EGY") = 2185.7685546875 ;
vmsb("c_Svces","USA","ROW") = 292787.71875 ;
vmsb("c_Svces","EU_28","USA") = 178623.75 ;
vmsb("c_Svces","EU_28","EU_28") = 753940.9375 ;
vmsb("c_Svces","EU_28","EGY") = 4452.22265625 ;
vmsb("c_Svces","EU_28","ROW") = 709491.0625 ;
vmsb("c_Svces","EGY","USA") = 3279.89184570312 ;
vmsb("c_Svces","EGY","EU_28") = 6880.0107421875 ;
vmsb("c_Svces","EGY","EGY") = 1.99999994947575E-5 ;
vmsb("c_Svces","EGY","ROW") = 7910.00537109375 ;
vmsb("c_Svces","ROW","USA") = 228273.46875 ;
vmsb("c_Svces","ROW","EU_28") = 591475.375 ;
vmsb("c_Svces","ROW","EGY") = 4218.95703125 ;
vmsb("c_Svces","ROW","ROW") = 792750.5 ;
parameter vtwr(*,*,*,*) ;
vtwr("c_Svces","c_Food","USA","EU_28") = 793.130737304688 ;
vtwr("c_Svces","c_Food","USA","EGY") = 149.336624145508 ;
vtwr("c_Svces","c_Food","USA","ROW") = 8592.8564453125 ;
vtwr("c_Svces","c_Food","EU_28","USA") = 1254.13891601562 ;
vtwr("c_Svces","c_Food","EU_28","EU_28") = 20578.013671875 ;
vtwr("c_Svces","c_Food","EU_28","EGY") = 251.997955322266 ;
vtwr("c_Svces","c_Food","EU_28","ROW") = 9128.607421875 ;
vtwr("c_Svces","c_Food","EGY","USA") = 6.76632833480835 ;
vtwr("c_Svces","c_Food","EGY","EU_28") = 104.458862304688 ;
vtwr("c_Svces","c_Food","EGY","ROW") = 425.108612060547 ;
vtwr("c_Svces","c_Food","ROW","USA") = 5450.00146484375 ;
vtwr("c_Svces","c_Food","ROW","EU_28") = 9516.2724609375 ;
vtwr("c_Svces","c_Food","ROW","EGY") = 841.735229492188 ;
vtwr("c_Svces","c_Food","ROW","ROW") = 42334.88671875 ;
vtwr("c_Svces","c_Mnfcs","USA","EU_28") = 6839.3759765625 ;
vtwr("c_Svces","c_Mnfcs","USA","EGY") = 172.471542358398 ;
vtwr("c_Svces","c_Mnfcs","USA","ROW") = 27165.953125 ;
vtwr("c_Svces","c_Mnfcs","EU_28","USA") = 9307.869140625 ;
vtwr("c_Svces","c_Mnfcs","EU_28","EU_28") = 65938.2578125 ;
vtwr("c_Svces","c_Mnfcs","EU_28","EGY") = 731.679138183594 ;
vtwr("c_Svces","c_Mnfcs","EU_28","ROW") = 48491.54296875 ;
vtwr("c_Svces","c_Mnfcs","EGY","USA") = 73.3007965087891 ;
vtwr("c_Svces","c_Mnfcs","EGY","EU_28") = 396.428466796875 ;
vtwr("c_Svces","c_Mnfcs","EGY","ROW") = 847.938354492188 ;
vtwr("c_Svces","c_Mnfcs","ROW","USA") = 51219.1640625 ;
vtwr("c_Svces","c_Mnfcs","ROW","EU_28") = 65667.2890625 ;
vtwr("c_Svces","c_Mnfcs","ROW","EGY") = 1693.94567871094 ;
vtwr("c_Svces","c_Mnfcs","ROW","ROW") = 242287.0625 ;
parameter save(*) ;
save("USA") = 635141 ;
save("EU_28") = 1197948.875 ;
save("EGY") = -11396.59375 ;
save("ROW") = 7371011.5 ;
parameter vdep(*) ;
vdep("USA") = 2153940 ;
vdep("EU_28") = 2540275.75 ;
vdep("EGY") = 15665.88671875 ;
vdep("ROW") = 5545557 ;
parameter vkb(*) ;
vkb("USA") = 53848504 ;
vkb("EU_28") = 63506900 ;
vkb("EGY") = 391647.1875 ;
vkb("ROW") = 138638928 ;
parameter pop0(*) ;
pop0("USA") = 318.907409667969 ;
pop0("EU_28") = 507.420837402344 ;
pop0("EGY") = 89.5796737670898 ;
pop0("ROW") = 6332.38232421875 ;
parameter esubva(*,*) ;
esubva("a_Food","USA") = 0.613913953304291 ;
esubva("a_Food","EU_28") = 0.613913953304291 ;
esubva("a_Food","EGY") = 0.613913953304291 ;
esubva("a_Food","ROW") = 0.613913953304291 ;
esubva("a_Mnfcs","USA") = 1.03436505794525 ;
esubva("a_Mnfcs","EU_28") = 1.03436505794525 ;
esubva("a_Mnfcs","EGY") = 1.03436505794525 ;
esubva("a_Mnfcs","ROW") = 1.03436505794525 ;
esubva("a_Svces","USA") = 1.37244498729706 ;
esubva("a_Svces","EU_28") = 1.37244498729706 ;
esubva("a_Svces","EGY") = 1.37244498729706 ;
esubva("a_Svces","ROW") = 1.37244498729706 ;
parameter etraq(*,*) ;
etraq("a_Food","USA") = -9.99999997475243E-7 ;
etraq("a_Food","EU_28") = -9.99999997475243E-7 ;
etraq("a_Food","EGY") = -9.99999997475243E-7 ;
etraq("a_Food","ROW") = -9.99999997475243E-7 ;
etraq("a_Mnfcs","USA") = -9.99999997475243E-7 ;
etraq("a_Mnfcs","EU_28") = -9.99999997475243E-7 ;
etraq("a_Mnfcs","EGY") = -9.99999997475243E-7 ;
etraq("a_Mnfcs","ROW") = -9.99999997475243E-7 ;
etraq("a_Svces","USA") = -9.99999997475243E-7 ;
etraq("a_Svces","EU_28") = -9.99999997475243E-7 ;
etraq("a_Svces","EGY") = -9.99999997475243E-7 ;
etraq("a_Svces","ROW") = -9.99999997475243E-7 ;
parameter esubd(*,*) ;
esubd("c_Food","USA") = 2.45808434486389 ;
esubd("c_Food","EU_28") = 2.45808434486389 ;
esubd("c_Food","EGY") = 2.45808434486389 ;
esubd("c_Food","ROW") = 2.45808434486389 ;
esubd("c_Mnfcs","USA") = 3.65972852706909 ;
esubd("c_Mnfcs","EU_28") = 3.65972852706909 ;
esubd("c_Mnfcs","EGY") = 3.65972852706909 ;
esubd("c_Mnfcs","ROW") = 3.65972852706909 ;
esubd("c_Svces","USA") = 1.94625723361969 ;
esubd("c_Svces","EU_28") = 1.94625723361969 ;
esubd("c_Svces","EGY") = 1.94625723361969 ;
esubd("c_Svces","ROW") = 1.94625723361969 ;
parameter esubm(*,*) ;
esubm("c_Food","USA") = 4.91299200057983 ;
esubm("c_Food","EU_28") = 4.91299200057983 ;
esubm("c_Food","EGY") = 4.91299200057983 ;
esubm("c_Food","ROW") = 4.91299200057983 ;
esubm("c_Mnfcs","USA") = 8.00669193267822 ;
esubm("c_Mnfcs","EU_28") = 8.00669193267822 ;
esubm("c_Mnfcs","EGY") = 8.00669193267822 ;
esubm("c_Mnfcs","ROW") = 8.00669193267822 ;
esubm("c_Svces","USA") = 3.85136270523071 ;
esubm("c_Svces","EU_28") = 3.85136270523071 ;
esubm("c_Svces","EGY") = 3.85136270523071 ;
esubm("c_Svces","ROW") = 3.85136270523071 ;
parameter incpar(*,*) ;
incpar("c_Food","USA") = 0.438564240932465 ;
incpar("c_Food","EU_28") = 0.43655252456665 ;
incpar("c_Food","EGY") = 0.44199013710022 ;
incpar("c_Food","ROW") = 0.459437936544418 ;
incpar("c_Mnfcs","USA") = 0.87984710931778 ;
incpar("c_Mnfcs","EU_28") = 0.904271721839905 ;
incpar("c_Mnfcs","EGY") = 0.895103812217712 ;
incpar("c_Mnfcs","ROW") = 0.903587102890015 ;
incpar("c_Svces","USA") = 1.06485903263092 ;
incpar("c_Svces","EU_28") = 1.11806070804596 ;
incpar("c_Svces","EGY") = 1.39492416381836 ;
incpar("c_Svces","ROW") = 1.21219801902771 ;
parameter subpar(*,*) ;
subpar("c_Food","USA") = 0.277860969305038 ;
subpar("c_Food","EU_28") = 0.417789876461029 ;
subpar("c_Food","EGY") = 0.825641214847565 ;
subpar("c_Food","ROW") = 0.707450687885284 ;
subpar("c_Mnfcs","USA") = 0.134780392050743 ;
subpar("c_Mnfcs","EU_28") = 0.227305561304092 ;
subpar("c_Mnfcs","EGY") = 0.701198577880859 ;
subpar("c_Mnfcs","ROW") = 0.479756832122803 ;
subpar("c_Svces","USA") = 0.120227821171284 ;
subpar("c_Svces","EU_28") = 0.188083410263062 ;
subpar("c_Svces","EGY") = 0.603376090526581 ;
subpar("c_Svces","ROW") = 0.366082340478897 ;
parameter esubc(*,*) ;
parameter esubt(*,*) ;
parameter esubq(*,*) ;
parameter etrae(*,*) ;
etrae("Land","USA") = -1 ;
etrae("Land","EU_28") = -1 ;
etrae("Land","EGY") = -1 ;
etrae("Land","ROW") = -1 ;
parameter esubg(*) ;
esubg("USA") = 1 ;
esubg("EU_28") = 1 ;
esubg("EGY") = 1 ;
esubg("ROW") = 1 ;
parameter rorFlex0(*) ;
rorFlex0("USA") = 10 ;
rorFlex0("EU_28") = 10 ;
rorFlex0("EGY") = 10 ;
rorFlex0("ROW") = 10 ;
parameter esubi(*) ;
parameter esubs(*) ;
esubs("c_Svces") = 1 ;

parameter esubd(*,*) ;
esubd("c_Food","USA") = 2.4580843448638916 ;
esubd("c_Mnfcs","USA") = 3.659728527069092 ;
esubd("c_Svces","USA") = 1.94625723361969 ;
esubd("c_Food","EU_28") = 2.4580843448638916 ;
esubd("c_Mnfcs","EU_28") = 3.659728527069092 ;
esubd("c_Svces","EU_28") = 1.94625723361969 ;
esubd("c_Food","EGY") = 2.4580843448638916 ;
esubd("c_Mnfcs","EGY") = 3.659728527069092 ;
esubd("c_Svces","EGY") = 1.94625723361969 ;
esubd("c_Food","ROW") = 2.4580843448638916 ;
esubd("c_Mnfcs","ROW") = 3.659728527069092 ;
esubd("c_Svces","ROW") = 1.94625723361969 ;
parameter esubm(*,*) ;
esubm("c_Food","USA") = 4.912992000579834 ;
esubm("c_Mnfcs","USA") = 8.006691932678223 ;
esubm("c_Svces","USA") = 3.851362705230713 ;
esubm("c_Food","EU_28") = 4.912992000579834 ;
esubm("c_Mnfcs","EU_28") = 8.006691932678223 ;
esubm("c_Svces","EU_28") = 3.851362705230713 ;
esubm("c_Food","EGY") = 4.912992000579834 ;
esubm("c_Mnfcs","EGY") = 8.006691932678223 ;
esubm("c_Svces","EGY") = 3.851362705230713 ;
esubm("c_Food","ROW") = 4.912992000579834 ;
esubm("c_Mnfcs","ROW") = 8.006691932678223 ;
esubm("c_Svces","ROW") = 3.851362705230713 ;
parameter esubt(*,*) ;
parameter esubc(*,*) ;
parameter esubva(*,*) ;
esubva("a_Food","USA") = 0.6139139533042908 ;
esubva("a_Mnfcs","USA") = 1.0343650579452515 ;
esubva("a_Svces","USA") = 1.372444987297058 ;
esubva("a_Food","EU_28") = 0.6139139533042908 ;
esubva("a_Mnfcs","EU_28") = 1.0343650579452515 ;
esubva("a_Svces","EU_28") = 1.372444987297058 ;
esubva("a_Food","EGY") = 0.6139139533042908 ;
esubva("a_Mnfcs","EGY") = 1.0343650579452515 ;
esubva("a_Svces","EGY") = 1.372444987297058 ;
esubva("a_Food","ROW") = 0.6139139533042908 ;
esubva("a_Mnfcs","ROW") = 1.0343650579452515 ;
esubva("a_Svces","ROW") = 1.372444987297058 ;
parameter esubq(*,*) ;
parameter esubg(*) ;
esubg("USA") = 1.0 ;
esubg("EU_28") = 1.0 ;
esubg("EGY") = 1.0 ;
esubg("ROW") = 1.0 ;
parameter esubi(*) ;
parameter esubs(*) ;
esubs("c_Svces") = 1.0 ;
parameter etraq(*,*) ;
etraq("a_Food","USA") = -9.999999974752427e-07 ;
etraq("a_Mnfcs","USA") = -9.999999974752427e-07 ;
etraq("a_Svces","USA") = -9.999999974752427e-07 ;
etraq("a_Food","EU_28") = -9.999999974752427e-07 ;
etraq("a_Mnfcs","EU_28") = -9.999999974752427e-07 ;
etraq("a_Svces","EU_28") = -9.999999974752427e-07 ;
etraq("a_Food","EGY") = -9.999999974752427e-07 ;
etraq("a_Mnfcs","EGY") = -9.999999974752427e-07 ;
etraq("a_Svces","EGY") = -9.999999974752427e-07 ;
etraq("a_Food","ROW") = -9.999999974752427e-07 ;
etraq("a_Mnfcs","ROW") = -9.999999974752427e-07 ;
etraq("a_Svces","ROW") = -9.999999974752427e-07 ;
parameter etrae(*,*) ;
etrae("Land","USA") = -1.0 ;
etrae("Land","EU_28") = -1.0 ;
etrae("Land","EGY") = -1.0 ;
etrae("Land","ROW") = -1.0 ;
parameter incpar(*,*) ;
incpar("c_Food","USA") = 0.4385642409324646 ;
incpar("c_Mnfcs","USA") = 0.8798471093177795 ;
incpar("c_Svces","USA") = 1.0648590326309204 ;
incpar("c_Food","EU_28") = 0.4365525245666504 ;
incpar("c_Mnfcs","EU_28") = 0.9042717218399048 ;
incpar("c_Svces","EU_28") = 1.1180607080459595 ;
incpar("c_Food","EGY") = 0.4419901371002197 ;
incpar("c_Mnfcs","EGY") = 0.8951038122177124 ;
incpar("c_Svces","EGY") = 1.3949241638183594 ;
incpar("c_Food","ROW") = 0.45943793654441833 ;
incpar("c_Mnfcs","ROW") = 0.9035871028900146 ;
incpar("c_Svces","ROW") = 1.21219801902771 ;
parameter subpar(*,*) ;
subpar("c_Food","USA") = 0.27786096930503845 ;
subpar("c_Mnfcs","USA") = 0.1347803920507431 ;
subpar("c_Svces","USA") = 0.12022782117128372 ;
subpar("c_Food","EU_28") = 0.41778987646102905 ;
subpar("c_Mnfcs","EU_28") = 0.2273055613040924 ;
subpar("c_Svces","EU_28") = 0.18808341026306152 ;
subpar("c_Food","EGY") = 0.8256412148475647 ;
subpar("c_Mnfcs","EGY") = 0.7011985778808594 ;
subpar("c_Svces","EGY") = 0.6033760905265808 ;
subpar("c_Food","ROW") = 0.7074506878852844 ;
subpar("c_Mnfcs","ROW") = 0.47975683212280273 ;
subpar("c_Svces","ROW") = 0.3660823404788971 ;
parameter rorFlex0(*) ;
rorFlex0("USA") = 10.0 ;
rorFlex0("EU_28") = 10.0 ;
rorFlex0("EGY") = 10.0 ;
rorFlex0("ROW") = 10.0 ;
parameter fbep(*,*,*) ; fbep(fp,a0,r) = 0 ;
parameter ftrv(*,*,*) ; ftrv(fp,a0,r) = evfp(fp,a0,r) - evfb(fp,a0,r) ;
* FBEP data (injected from basedata.har)
FBEP('Land','a_Food','USA') = 8675.647461 ;
FBEP('Land','a_Food','EU_28') = 37518.33984 ;
FBEP('Land','a_Food','ROW') = 24365.18945 ;
FBEP('UnSkLab','a_Food','USA') = 1226.388184 ;
FBEP('UnSkLab','a_Food','EU_28') = 23223.0625 ;
FBEP('UnSkLab','a_Food','ROW') = 6585.333984 ;
FBEP('SkLab','a_Food','USA') = 5047.236816 ;
FBEP('SkLab','a_Food','EU_28') = 8937.46875 ;
FBEP('SkLab','a_Food','ROW') = 631.5906982 ;
FBEP('Capital','a_Food','USA') = 5816.904297 ;
FBEP('Capital','a_Food','EU_28') = 28891.24609 ;
FBEP('Capital','a_Food','ROW') = 20210.92383 ;
* FTRV data (injected from basedata.har)
FTRV('Land','a_Food','USA') = 1535.378174 ;
FTRV('Land','a_Food','EU_28') = 1227.572021 ;
FTRV('Land','a_Food','EGY') = 31.44381905 ;
FTRV('Land','a_Food','ROW') = 8696.345703 ;
FTRV('UnSkLab','a_Food','USA') = 15669.5752 ;
FTRV('UnSkLab','a_Food','EU_28') = 78508.39844 ;
FTRV('UnSkLab','a_Food','EGY') = 183.9244843 ;
FTRV('UnSkLab','a_Food','ROW') = 89416.0625 ;
FTRV('UnSkLab','a_Mnfcs','USA') = 130286.0859 ;
FTRV('UnSkLab','a_Mnfcs','EU_28') = 233049.125 ;
FTRV('UnSkLab','a_Mnfcs','EGY') = 57.46773148 ;
FTRV('UnSkLab','a_Mnfcs','ROW') = 207846.7656 ;
FTRV('UnSkLab','a_Svces','USA') = 441375.6875 ;
FTRV('UnSkLab','a_Svces','EU_28') = 836842.5 ;
FTRV('UnSkLab','a_Svces','EGY') = 155.2415161 ;
FTRV('UnSkLab','a_Svces','ROW') = 649534.125 ;
FTRV('SkLab','a_Food','USA') = 15242.61523 ;
FTRV('SkLab','a_Food','EU_28') = 48251.23438 ;
FTRV('SkLab','a_Food','EGY') = 46.98602295 ;
FTRV('SkLab','a_Food','ROW') = 24088.91016 ;
FTRV('SkLab','a_Mnfcs','USA') = 83020.14844 ;
FTRV('SkLab','a_Mnfcs','EU_28') = 243069.6719 ;
FTRV('SkLab','a_Mnfcs','EGY') = 74.58198547 ;
FTRV('SkLab','a_Mnfcs','ROW') = 131710.4375 ;
FTRV('SkLab','a_Svces','USA') = 710260.1875 ;
FTRV('SkLab','a_Svces','EU_28') = 1346227.375 ;
FTRV('SkLab','a_Svces','EGY') = 452.1199341 ;
FTRV('SkLab','a_Svces','ROW') = 788899.1875 ;
FTRV('Capital','a_Food','USA') = 5908.713867 ;
FTRV('Capital','a_Food','EU_28') = 8171.474121 ;
FTRV('Capital','a_Food','EGY') = 191.7910309 ;
FTRV('Capital','a_Food','ROW') = 24958.45312 ;
FTRV('Capital','a_Mnfcs','USA') = 22314.76758 ;
FTRV('Capital','a_Mnfcs','EU_28') = 28355.66602 ;
FTRV('Capital','a_Mnfcs','EGY') = 325.5928345 ;
FTRV('Capital','a_Mnfcs','ROW') = 104439.4062 ;
FTRV('Capital','a_Svces','USA') = 113529.0703 ;
FTRV('Capital','a_Svces','EU_28') = 189560.2656 ;
FTRV('Capital','a_Svces','EGY') = 506.8626404 ;
FTRV('Capital','a_Svces','ROW') = 279553.2812 ;
FTRV('NatRes','a_Food','USA') = 115.5798187 ;
FTRV('NatRes','a_Food','EU_28') = 268.3947449 ;
FTRV('NatRes','a_Food','EGY') = 7.676571369 ;
FTRV('NatRes','a_Food','ROW') = 1903.357178 ;
FTRV('NatRes','a_Mnfcs','USA') = 3260.956055 ;
FTRV('NatRes','a_Mnfcs','EU_28') = 889.3166504 ;
FTRV('NatRes','a_Mnfcs','EGY') = 44.76843262 ;
FTRV('NatRes','a_Mnfcs','ROW') = 17636.8457 ;
parameter ptax(*,*,*) ; ptax(i0,a0,r) = makb(i0,a0,r) - maks(i0,a0,r) ;
parameter tvom(a0,r)  ; tvom(a0,r) = sum(i0, vdfp(i0,a0,r) + vmfp(i0,a0,r)) + sum(fp, evfp(fp,a0,r)) ;
parameter check(a0,r) ; check(a0,r) = 0 ;

parameters mdf(i0,a0,r), mmf(i0,a0,r), mdp(i0,r), mmp(i0,r),
   mdg(i0,r), mmg(i0,r), mdi(i0,r), mmi(i0,r) ;
mdf(i0,a0,r)=0; mmf(i0,a0,r)=0; mdp(i0,r)=0; mmp(i0,r)=0;
mdg(i0,r)=0; mmg(i0,r)=0; mdi(i0,r)=0; mmi(i0,r)=0;

parameters sigmap(r,a), sigmand(r,a), sigmav(r,a), omegas(r,a), sigmas(r,i),
   eh0(r,i), bh0(r,i), sigmag(r), sigmai(r), sigmam(r,i,aa), sigmaw(r,i),
   sigmamg(i), omegaf(r,fp), omegax(r,i), omegaw(r,i), etaf(r,fp),
   etaff(r,fp,a), mdtx0(r), RoRFlag ;
sigmap(r,a)=na; sigmand(r,a)=na; sigmav(r,a)=na;
omegas(r,a) = -etraq(a,r) ;
sigmas(r,i) = inf$(esubq(i,r) eq 0) + (1/esubq(i,r))$(esubq(i,r) ne 0) ;
eh0(r,i)=na; bh0(r,i)=na; sigmag(r)=na; sigmai(r)=na;
sigmam(r,i,aa)=na; sigmaw(r,i)=na; sigmamg(i)=na;
loop(fp$(not fnm(fp)), loop(endwm, omegaf(r,fp)$sameas(endwm,fp) = inf ; ) ;
                        loop(endws, omegaf(r,fp)$sameas(endws,fp) = na  ; ) ; ) ;
parameter rorFlex0(*) ;
parameter rorFlex(r,t) ; rorFlex(r,t) = rorFlex0(r) ;
omegax(r,i)=inf; omegaw(r,i)=inf; etaf(r,fp)=0; etaff(r,fp,a)=0; mdtx0(r)=na;
* END getData.gms replacement (aggregated subset)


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

set rres(r) "rres" /
   ROW
/ ;

set rmuv(r) "rmuv" /
   EU_28
/ ;

set imuv(i) "imuv" /
   c_Svces
/ ;

* -------------------------------------------------------------------------
*
*  Parameter overrides, for example factor supply elasticities,
*     output transformation elasticities
*
* -------------------------------------------------------------------------


* -------------------------------------------------------------------------
*
*  Load model, initialize variables and calibrate parameters
*
* -------------------------------------------------------------------------

*  Get the model specification

* --- inlined: model.gms ---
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

* --- end: model.gms ---

*  Initialize the model

* --- inlined: cal.gms ---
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
      = [sum((r,rp,m0,i0)$mapi0(m0,m), VTWR(m0,i0,r,rp)*esubs(m0))
      /  sum((r,rp,m0,i0)$mapi0(m0,m), VTWR(m0,i0,r,rp))]$sum((r,rp,m0,i0)$mapi0(m0,m), VTWR(m0,i0,r,rp)) ;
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

* --- end: cal.gms ---


* ============================================================
* CONVERT-mode solve (ALTERTAX period): write gtap.nl — Layer 6 diagnostic
* Mirrors Malcolm (1998) altertax: CD elasticities (all subst. elast. = 1),
* mobile factors (omegaf=inf or large), Armington 0.95.
* Signatures from standard_gtap_7/cal.gms:
*   esubva(a,r), esubd(i,r), esubm(i,r), etrae(fp,r), omegaf(r,fp).
* Use NLP mode (ifMCP=0) — GAMS CONVERT cannot write .nl for MCP.
* ============================================================
rs(r) = yes ;
ts('base') = yes ;

* Apply altertax elasticity overrides (parameter_altertax.gms equivalent)
esubva(a,r)  = 1 ;
esubd(i,r)   = 0.95 ;
esubm(i,r)   = 0.95 ;
etrae(fp,r)  = 1 ;
omegaf(r,fp) = 1 ;

* Recalibrate derived elasticities from the overrides (mirrors cal.gms flow)
sigmav(r,a)$(va.l(r,a,'base')) = 1 ;
sigmam(r,i,aa)$(xa.l(r,i,aa,'base')) = 0.95 ;
sigmaw(r,i)$(xmt.l(r,i,'base')) = 0.95 ;

option limrow = 0, limcol = 0, solprint = off ;
option NLP = CONVERT;
gtap.optfile = 1 ;
solve gtap using nlp maximizing walras ;
