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
   acts           "Activities"      / a_Agri, a_Food, a_Energy, a_Manuf, a_Svces /
   comm           "Commodities"     / c_Agri, c_Food, c_Energy, c_Manuf, c_Svces /
   marg(comm)     "Margin comm"     / c_Svces /
   reg            "Regions"         / USA, EU_28, CHN, LatinAmer, ROW /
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
   a_Agri, a_Food, a_Energy, a_Manuf, a_Svces, c_Agri, c_Food, c_Energy, c_Manuf, c_Svces, Land, UnSkLab, SkLab, Capital, NatRes, TRD, hhd, gov, inv,
   deprY, tmg, itax, ptax, mtax, etax, vtax, vsub, dtax, ctax, bop, tot, USA, EU_28, CHN, LatinAmer, ROW
/ ;
alias(is, js) ;

set aa(is) "Armington agents" / a_Agri, a_Food, a_Energy, a_Manuf, a_Svces, hhd, gov, inv, tmg / ;
set a(aa)  "Activities"       / a_Agri, a_Food, a_Energy, a_Manuf, a_Svces / ;
set i(is)  "Commodities"      / c_Agri, c_Food, c_Energy, c_Manuf, c_Svces / ;
alias(i, j) ;

set r(is)  "Regions" / USA, EU_28, CHN, LatinAmer, ROW / ;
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
vdfb("c_Agri","a_Agri","USA") = 36949.796875 ;
vdfb("c_Agri","a_Agri","EU_28") = 32969.42578125 ;
vdfb("c_Agri","a_Agri","CHN") = 107113.90625 ;
vdfb("c_Agri","a_Agri","LatinAmer") = 45165.94921875 ;
vdfb("c_Agri","a_Agri","ROW") = 216354.421875 ;
vdfb("c_Agri","a_Food","USA") = 181070.953125 ;
vdfb("c_Agri","a_Food","EU_28") = 161739.1875 ;
vdfb("c_Agri","a_Food","CHN") = 368926.03125 ;
vdfb("c_Agri","a_Food","LatinAmer") = 218943.890625 ;
vdfb("c_Agri","a_Food","ROW") = 616014.5625 ;
vdfb("c_Agri","a_Energy","USA") = 33.6807746887207 ;
vdfb("c_Agri","a_Energy","EU_28") = 759.386779785156 ;
vdfb("c_Agri","a_Energy","CHN") = 266.779418945312 ;
vdfb("c_Agri","a_Energy","LatinAmer") = 201.554077148438 ;
vdfb("c_Agri","a_Energy","ROW") = 1495.12548828125 ;
vdfb("c_Agri","a_Manuf","USA") = 25088.9296875 ;
vdfb("c_Agri","a_Manuf","EU_28") = 28342.46484375 ;
vdfb("c_Agri","a_Manuf","CHN") = 146321.328125 ;
vdfb("c_Agri","a_Manuf","LatinAmer") = 23907.419921875 ;
vdfb("c_Agri","a_Manuf","ROW") = 115865.515625 ;
vdfb("c_Agri","a_Svces","USA") = 23078.310546875 ;
vdfb("c_Agri","a_Svces","EU_28") = 20394.763671875 ;
vdfb("c_Agri","a_Svces","CHN") = 81874.0390625 ;
vdfb("c_Agri","a_Svces","LatinAmer") = 11695.357421875 ;
vdfb("c_Agri","a_Svces","ROW") = 126106.1171875 ;
vdfb("c_Food","a_Agri","USA") = 44511.5859375 ;
vdfb("c_Food","a_Agri","EU_28") = 35968.4140625 ;
vdfb("c_Food","a_Agri","CHN") = 135112.34375 ;
vdfb("c_Food","a_Agri","LatinAmer") = 31995.11328125 ;
vdfb("c_Food","a_Agri","ROW") = 76230.71875 ;
vdfb("c_Food","a_Food","USA") = 138806.359375 ;
vdfb("c_Food","a_Food","EU_28") = 238726.703125 ;
vdfb("c_Food","a_Food","CHN") = 426897.90625 ;
vdfb("c_Food","a_Food","LatinAmer") = 114319.25 ;
vdfb("c_Food","a_Food","ROW") = 360603.03125 ;
vdfb("c_Food","a_Energy","USA") = 100.32177734375 ;
vdfb("c_Food","a_Energy","EU_28") = 740.003845214844 ;
vdfb("c_Food","a_Energy","CHN") = 3804.07373046875 ;
vdfb("c_Food","a_Energy","LatinAmer") = 198.881042480469 ;
vdfb("c_Food","a_Energy","ROW") = 1315.8291015625 ;
vdfb("c_Food","a_Manuf","USA") = 5687.7333984375 ;
vdfb("c_Food","a_Manuf","EU_28") = 20721.5859375 ;
vdfb("c_Food","a_Manuf","CHN") = 108479.6875 ;
vdfb("c_Food","a_Manuf","LatinAmer") = 10112.3046875 ;
vdfb("c_Food","a_Manuf","ROW") = 25078.0703125 ;
vdfb("c_Food","a_Svces","USA") = 192784.140625 ;
vdfb("c_Food","a_Svces","EU_28") = 195503.125 ;
vdfb("c_Food","a_Svces","CHN") = 209485.359375 ;
vdfb("c_Food","a_Svces","LatinAmer") = 77673.703125 ;
vdfb("c_Food","a_Svces","ROW") = 264899.21875 ;
vdfb("c_Energy","a_Agri","USA") = 14731.9189453125 ;
vdfb("c_Energy","a_Agri","EU_28") = 17187.857421875 ;
vdfb("c_Energy","a_Agri","CHN") = 21284.9375 ;
vdfb("c_Energy","a_Agri","LatinAmer") = 17290.7734375 ;
vdfb("c_Energy","a_Agri","ROW") = 89462.4921875 ;
vdfb("c_Energy","a_Food","USA") = 13890.06640625 ;
vdfb("c_Energy","a_Food","EU_28") = 22895.138671875 ;
vdfb("c_Energy","a_Food","CHN") = 15530.84375 ;
vdfb("c_Energy","a_Food","LatinAmer") = 9541.62109375 ;
vdfb("c_Energy","a_Food","ROW") = 44627.61328125 ;
vdfb("c_Energy","a_Energy","USA") = 501829.9375 ;
vdfb("c_Energy","a_Energy","EU_28") = 209299.15625 ;
vdfb("c_Energy","a_Energy","CHN") = 510010.46875 ;
vdfb("c_Energy","a_Energy","LatinAmer") = 249232.4375 ;
vdfb("c_Energy","a_Energy","ROW") = 1278368.875 ;
vdfb("c_Energy","a_Manuf","USA") = 144106.625 ;
vdfb("c_Energy","a_Manuf","EU_28") = 202530.78125 ;
vdfb("c_Energy","a_Manuf","CHN") = 483403.5625 ;
vdfb("c_Energy","a_Manuf","LatinAmer") = 104382.984375 ;
vdfb("c_Energy","a_Manuf","ROW") = 731830.9375 ;
vdfb("c_Energy","a_Svces","USA") = 452420.21875 ;
vdfb("c_Energy","a_Svces","EU_28") = 350163.28125 ;
vdfb("c_Energy","a_Svces","CHN") = 218726.671875 ;
vdfb("c_Energy","a_Svces","LatinAmer") = 141905.046875 ;
vdfb("c_Energy","a_Svces","ROW") = 791881.6875 ;
vdfb("c_Manuf","a_Agri","USA") = 28646.296875 ;
vdfb("c_Manuf","a_Agri","EU_28") = 24154.1875 ;
vdfb("c_Manuf","a_Agri","CHN") = 71958.84375 ;
vdfb("c_Manuf","a_Agri","LatinAmer") = 43689.75390625 ;
vdfb("c_Manuf","a_Agri","ROW") = 68209.765625 ;
vdfb("c_Manuf","a_Food","USA") = 94804.4296875 ;
vdfb("c_Manuf","a_Food","EU_28") = 78628.9296875 ;
vdfb("c_Manuf","a_Food","CHN") = 79111.7265625 ;
vdfb("c_Manuf","a_Food","LatinAmer") = 50438.63671875 ;
vdfb("c_Manuf","a_Food","ROW") = 106530.7265625 ;
vdfb("c_Manuf","a_Energy","USA") = 34268.0703125 ;
vdfb("c_Manuf","a_Energy","EU_28") = 44434.5859375 ;
vdfb("c_Manuf","a_Energy","CHN") = 112571.390625 ;
vdfb("c_Manuf","a_Energy","LatinAmer") = 26328.654296875 ;
vdfb("c_Manuf","a_Energy","ROW") = 168345.453125 ;
vdfb("c_Manuf","a_Manuf","USA") = 1991808.875 ;
vdfb("c_Manuf","a_Manuf","EU_28") = 1822191.125 ;
vdfb("c_Manuf","a_Manuf","CHN") = 6748215 ;
vdfb("c_Manuf","a_Manuf","LatinAmer") = 633006.25 ;
vdfb("c_Manuf","a_Manuf","ROW") = 3507668.5 ;
vdfb("c_Manuf","a_Svces","USA") = 1291496.625 ;
vdfb("c_Manuf","a_Svces","EU_28") = 1024756.3125 ;
vdfb("c_Manuf","a_Svces","CHN") = 2204711 ;
vdfb("c_Manuf","a_Svces","LatinAmer") = 399120.46875 ;
vdfb("c_Manuf","a_Svces","ROW") = 1937242.125 ;
vdfb("c_Svces","a_Agri","USA") = 109381.1640625 ;
vdfb("c_Svces","a_Agri","EU_28") = 65988.0703125 ;
vdfb("c_Svces","a_Agri","CHN") = 61433.234375 ;
vdfb("c_Svces","a_Agri","LatinAmer") = 53121.26953125 ;
vdfb("c_Svces","a_Agri","ROW") = 209776.375 ;
vdfb("c_Svces","a_Food","USA") = 202207.84375 ;
vdfb("c_Svces","a_Food","EU_28") = 326811.9375 ;
vdfb("c_Svces","a_Food","CHN") = 212354.6875 ;
vdfb("c_Svces","a_Food","LatinAmer") = 141439.515625 ;
vdfb("c_Svces","a_Food","ROW") = 415610.40625 ;
vdfb("c_Svces","a_Energy","USA") = 233655.296875 ;
vdfb("c_Svces","a_Energy","EU_28") = 140294.734375 ;
vdfb("c_Svces","a_Energy","CHN") = 144137.5 ;
vdfb("c_Svces","a_Energy","LatinAmer") = 79740.7578125 ;
vdfb("c_Svces","a_Energy","ROW") = 546000.25 ;
vdfb("c_Svces","a_Manuf","USA") = 1253870 ;
vdfb("c_Svces","a_Manuf","EU_28") = 1510351.25 ;
vdfb("c_Svces","a_Manuf","CHN") = 1606624.5 ;
vdfb("c_Svces","a_Manuf","LatinAmer") = 389086.625 ;
vdfb("c_Svces","a_Manuf","ROW") = 1827326.25 ;
vdfb("c_Svces","a_Svces","USA") = 5598527.5 ;
vdfb("c_Svces","a_Svces","EU_28") = 7073943 ;
vdfb("c_Svces","a_Svces","CHN") = 2479411.75 ;
vdfb("c_Svces","a_Svces","LatinAmer") = 1271895 ;
vdfb("c_Svces","a_Svces","ROW") = 6680583.5 ;
parameter vdfp(*,*,*) ;
vdfp("c_Agri","a_Agri","USA") = 35935.37109375 ;
vdfp("c_Agri","a_Agri","EU_28") = 32150.6328125 ;
vdfp("c_Agri","a_Agri","CHN") = 105807.3828125 ;
vdfp("c_Agri","a_Agri","LatinAmer") = 44379.3203125 ;
vdfp("c_Agri","a_Agri","ROW") = 208984.5 ;
vdfp("c_Agri","a_Food","USA") = 181161.4375 ;
vdfp("c_Agri","a_Food","EU_28") = 158953.703125 ;
vdfp("c_Agri","a_Food","CHN") = 369043.15625 ;
vdfp("c_Agri","a_Food","LatinAmer") = 224596.046875 ;
vdfp("c_Agri","a_Food","ROW") = 611060.25 ;
vdfp("c_Agri","a_Energy","USA") = 33.6807746887207 ;
vdfp("c_Agri","a_Energy","EU_28") = 757.479064941406 ;
vdfp("c_Agri","a_Energy","CHN") = 266.779418945312 ;
vdfp("c_Agri","a_Energy","LatinAmer") = 201.845184326172 ;
vdfp("c_Agri","a_Energy","ROW") = 1506.35571289062 ;
vdfp("c_Agri","a_Manuf","USA") = 25095.75 ;
vdfp("c_Agri","a_Manuf","EU_28") = 28087.759765625 ;
vdfp("c_Agri","a_Manuf","CHN") = 146321.765625 ;
vdfp("c_Agri","a_Manuf","LatinAmer") = 24643.71484375 ;
vdfp("c_Agri","a_Manuf","ROW") = 115423.1953125 ;
vdfp("c_Agri","a_Svces","USA") = 23155.490234375 ;
vdfp("c_Agri","a_Svces","EU_28") = 20365.77734375 ;
vdfp("c_Agri","a_Svces","CHN") = 81884.75 ;
vdfp("c_Agri","a_Svces","LatinAmer") = 11846.31640625 ;
vdfp("c_Agri","a_Svces","ROW") = 126804.171875 ;
vdfp("c_Food","a_Agri","USA") = 43562.67578125 ;
vdfp("c_Food","a_Agri","EU_28") = 34854.78125 ;
vdfp("c_Food","a_Agri","CHN") = 134467.609375 ;
vdfp("c_Food","a_Agri","LatinAmer") = 31273.255859375 ;
vdfp("c_Food","a_Agri","ROW") = 75340.3046875 ;
vdfp("c_Food","a_Food","USA") = 139603.109375 ;
vdfp("c_Food","a_Food","EU_28") = 242025.03125 ;
vdfp("c_Food","a_Food","CHN") = 439938.59375 ;
vdfp("c_Food","a_Food","LatinAmer") = 118265.8828125 ;
vdfp("c_Food","a_Food","ROW") = 371396.1875 ;
vdfp("c_Food","a_Energy","USA") = 100.32177734375 ;
vdfp("c_Food","a_Energy","EU_28") = 753.31689453125 ;
vdfp("c_Food","a_Energy","CHN") = 4925.0849609375 ;
vdfp("c_Food","a_Energy","LatinAmer") = 201.217071533203 ;
vdfp("c_Food","a_Energy","ROW") = 1344.36596679688 ;
vdfp("c_Food","a_Manuf","USA") = 5692.24365234375 ;
vdfp("c_Food","a_Manuf","EU_28") = 21343.810546875 ;
vdfp("c_Food","a_Manuf","CHN") = 121679.6796875 ;
vdfp("c_Food","a_Manuf","LatinAmer") = 10585.970703125 ;
vdfp("c_Food","a_Manuf","ROW") = 25372.55859375 ;
vdfp("c_Food","a_Svces","USA") = 204644.734375 ;
vdfp("c_Food","a_Svces","EU_28") = 214115.609375 ;
vdfp("c_Food","a_Svces","CHN") = 220667.96875 ;
vdfp("c_Food","a_Svces","LatinAmer") = 85828.328125 ;
vdfp("c_Food","a_Svces","ROW") = 276091.25 ;
vdfp("c_Energy","a_Agri","USA") = 16910.560546875 ;
vdfp("c_Energy","a_Agri","EU_28") = 24068.6015625 ;
vdfp("c_Energy","a_Agri","CHN") = 23072.08203125 ;
vdfp("c_Energy","a_Agri","LatinAmer") = 21095.1640625 ;
vdfp("c_Energy","a_Agri","ROW") = 94305.6640625 ;
vdfp("c_Energy","a_Food","USA") = 14397.5986328125 ;
vdfp("c_Energy","a_Food","EU_28") = 28936.607421875 ;
vdfp("c_Energy","a_Food","CHN") = 16357.1015625 ;
vdfp("c_Energy","a_Food","LatinAmer") = 11010.1845703125 ;
vdfp("c_Energy","a_Food","ROW") = 46926.75 ;
vdfp("c_Energy","a_Energy","USA") = 504419.6875 ;
vdfp("c_Energy","a_Energy","EU_28") = 214474.734375 ;
vdfp("c_Energy","a_Energy","CHN") = 525769.0625 ;
vdfp("c_Energy","a_Energy","LatinAmer") = 250204.65625 ;
vdfp("c_Energy","a_Energy","ROW") = 1312265.375 ;
vdfp("c_Energy","a_Manuf","USA") = 155956.6875 ;
vdfp("c_Energy","a_Manuf","EU_28") = 278167.84375 ;
vdfp("c_Energy","a_Manuf","CHN") = 513381.9375 ;
vdfp("c_Energy","a_Manuf","LatinAmer") = 116610.5625 ;
vdfp("c_Energy","a_Manuf","ROW") = 796999.5 ;
vdfp("c_Energy","a_Svces","USA") = 506446.875 ;
vdfp("c_Energy","a_Svces","EU_28") = 507086.4375 ;
vdfp("c_Energy","a_Svces","CHN") = 237557.15625 ;
vdfp("c_Energy","a_Svces","LatinAmer") = 158412.484375 ;
vdfp("c_Energy","a_Svces","ROW") = 888615.4375 ;
vdfp("c_Manuf","a_Agri","USA") = 27759.705078125 ;
vdfp("c_Manuf","a_Agri","EU_28") = 23452.642578125 ;
vdfp("c_Manuf","a_Agri","CHN") = 71128.8359375 ;
vdfp("c_Manuf","a_Agri","LatinAmer") = 42545.046875 ;
vdfp("c_Manuf","a_Agri","ROW") = 65803.28125 ;
vdfp("c_Manuf","a_Food","USA") = 95417.765625 ;
vdfp("c_Manuf","a_Food","EU_28") = 78860.1015625 ;
vdfp("c_Manuf","a_Food","CHN") = 81841.2109375 ;
vdfp("c_Manuf","a_Food","LatinAmer") = 52609.17578125 ;
vdfp("c_Manuf","a_Food","ROW") = 107571.9609375 ;
vdfp("c_Manuf","a_Energy","USA") = 34528.03125 ;
vdfp("c_Manuf","a_Energy","EU_28") = 44385.1796875 ;
vdfp("c_Manuf","a_Energy","CHN") = 116017.671875 ;
vdfp("c_Manuf","a_Energy","LatinAmer") = 27945.27734375 ;
vdfp("c_Manuf","a_Energy","ROW") = 169204.71875 ;
vdfp("c_Manuf","a_Manuf","USA") = 2000645 ;
vdfp("c_Manuf","a_Manuf","EU_28") = 1826081.5 ;
vdfp("c_Manuf","a_Manuf","CHN") = 6977635 ;
vdfp("c_Manuf","a_Manuf","LatinAmer") = 658384.125 ;
vdfp("c_Manuf","a_Manuf","ROW") = 3544001.25 ;
vdfp("c_Manuf","a_Svces","USA") = 1310421.75 ;
vdfp("c_Manuf","a_Svces","EU_28") = 1060435.375 ;
vdfp("c_Manuf","a_Svces","CHN") = 2283180 ;
vdfp("c_Manuf","a_Svces","LatinAmer") = 422665 ;
vdfp("c_Manuf","a_Svces","ROW") = 1980753.875 ;
vdfp("c_Svces","a_Agri","USA") = 106500.296875 ;
vdfp("c_Svces","a_Agri","EU_28") = 64356.12109375 ;
vdfp("c_Svces","a_Agri","CHN") = 61788.421875 ;
vdfp("c_Svces","a_Agri","LatinAmer") = 52518.8671875 ;
vdfp("c_Svces","a_Agri","ROW") = 205326.890625 ;
vdfp("c_Svces","a_Food","USA") = 203365.359375 ;
vdfp("c_Svces","a_Food","EU_28") = 327672.71875 ;
vdfp("c_Svces","a_Food","CHN") = 232194.171875 ;
vdfp("c_Svces","a_Food","LatinAmer") = 144673.34375 ;
vdfp("c_Svces","a_Food","ROW") = 418265.59375 ;
vdfp("c_Svces","a_Energy","USA") = 234648.59375 ;
vdfp("c_Svces","a_Energy","EU_28") = 140957.46875 ;
vdfp("c_Svces","a_Energy","CHN") = 152498.640625 ;
vdfp("c_Svces","a_Energy","LatinAmer") = 83215.0859375 ;
vdfp("c_Svces","a_Energy","ROW") = 548183.5 ;
vdfp("c_Svces","a_Manuf","USA") = 1261957.375 ;
vdfp("c_Svces","a_Manuf","EU_28") = 1516989.75 ;
vdfp("c_Svces","a_Manuf","CHN") = 1714568.75 ;
vdfp("c_Svces","a_Manuf","LatinAmer") = 399512.1875 ;
vdfp("c_Svces","a_Manuf","ROW") = 1837095.25 ;
vdfp("c_Svces","a_Svces","USA") = 5659876.5 ;
vdfp("c_Svces","a_Svces","EU_28") = 7286490.5 ;
vdfp("c_Svces","a_Svces","CHN") = 2602381.75 ;
vdfp("c_Svces","a_Svces","LatinAmer") = 1326985.125 ;
vdfp("c_Svces","a_Svces","ROW") = 6765356 ;
parameter vmfb(*,*,*) ;
vmfb("c_Agri","a_Agri","USA") = 2099.140625 ;
vmfb("c_Agri","a_Agri","EU_28") = 9741.68359375 ;
vmfb("c_Agri","a_Agri","CHN") = 5042.689453125 ;
vmfb("c_Agri","a_Agri","LatinAmer") = 4320.677734375 ;
vmfb("c_Agri","a_Agri","ROW") = 21484.966796875 ;
vmfb("c_Agri","a_Food","USA") = 18606.9609375 ;
vmfb("c_Agri","a_Food","EU_28") = 84436.5625 ;
vmfb("c_Agri","a_Food","CHN") = 31419.833984375 ;
vmfb("c_Agri","a_Food","LatinAmer") = 19747.40234375 ;
vmfb("c_Agri","a_Food","ROW") = 102790.9140625 ;
vmfb("c_Agri","a_Energy","USA") = 2.12526416778564 ;
vmfb("c_Agri","a_Energy","EU_28") = 159.906799316406 ;
vmfb("c_Agri","a_Energy","CHN") = 30.9739685058594 ;
vmfb("c_Agri","a_Energy","LatinAmer") = 26.6426773071289 ;
vmfb("c_Agri","a_Energy","ROW") = 113.815795898438 ;
vmfb("c_Agri","a_Manuf","USA") = 1444.57556152344 ;
vmfb("c_Agri","a_Manuf","EU_28") = 10486.7890625 ;
vmfb("c_Agri","a_Manuf","CHN") = 17764.681640625 ;
vmfb("c_Agri","a_Manuf","LatinAmer") = 1043.84936523438 ;
vmfb("c_Agri","a_Manuf","ROW") = 19986.841796875 ;
vmfb("c_Agri","a_Svces","USA") = 6295.0439453125 ;
vmfb("c_Agri","a_Svces","EU_28") = 13985.29296875 ;
vmfb("c_Agri","a_Svces","CHN") = 4822.74365234375 ;
vmfb("c_Agri","a_Svces","LatinAmer") = 984.653686523438 ;
vmfb("c_Agri","a_Svces","ROW") = 20352.55078125 ;
vmfb("c_Food","a_Agri","USA") = 1014.27624511719 ;
vmfb("c_Food","a_Agri","EU_28") = 8141.943359375 ;
vmfb("c_Food","a_Agri","CHN") = 1172.96020507812 ;
vmfb("c_Food","a_Agri","LatinAmer") = 2454.96020507812 ;
vmfb("c_Food","a_Agri","ROW") = 14146.7529296875 ;
vmfb("c_Food","a_Food","USA") = 22028.3203125 ;
vmfb("c_Food","a_Food","EU_28") = 104324.2890625 ;
vmfb("c_Food","a_Food","CHN") = 21955.435546875 ;
vmfb("c_Food","a_Food","LatinAmer") = 15261.1865234375 ;
vmfb("c_Food","a_Food","ROW") = 97337.46875 ;
vmfb("c_Food","a_Energy","USA") = 180.072677612305 ;
vmfb("c_Food","a_Energy","EU_28") = 331.446380615234 ;
vmfb("c_Food","a_Energy","CHN") = 82.9220504760742 ;
vmfb("c_Food","a_Energy","LatinAmer") = 12.5093574523926 ;
vmfb("c_Food","a_Energy","ROW") = 223.670394897461 ;
vmfb("c_Food","a_Manuf","USA") = 2634.154296875 ;
vmfb("c_Food","a_Manuf","EU_28") = 17824.9453125 ;
vmfb("c_Food","a_Manuf","CHN") = 4402.17919921875 ;
vmfb("c_Food","a_Manuf","LatinAmer") = 1731.12426757812 ;
vmfb("c_Food","a_Manuf","ROW") = 6874.07568359375 ;
vmfb("c_Food","a_Svces","USA") = 15735.54296875 ;
vmfb("c_Food","a_Svces","EU_28") = 58767.73828125 ;
vmfb("c_Food","a_Svces","CHN") = 9717.7392578125 ;
vmfb("c_Food","a_Svces","LatinAmer") = 4999.41259765625 ;
vmfb("c_Food","a_Svces","ROW") = 63283.7265625 ;
vmfb("c_Energy","a_Agri","USA") = 902.055725097656 ;
vmfb("c_Energy","a_Agri","EU_28") = 4105.41455078125 ;
vmfb("c_Energy","a_Agri","CHN") = 1118.84375 ;
vmfb("c_Energy","a_Agri","LatinAmer") = 2374.64575195312 ;
vmfb("c_Energy","a_Agri","ROW") = 11593.068359375 ;
vmfb("c_Energy","a_Food","USA") = 185.845275878906 ;
vmfb("c_Energy","a_Food","EU_28") = 6949.1279296875 ;
vmfb("c_Energy","a_Food","CHN") = 559.709411621094 ;
vmfb("c_Energy","a_Food","LatinAmer") = 696.746948242188 ;
vmfb("c_Energy","a_Food","ROW") = 6269.58056640625 ;
vmfb("c_Energy","a_Energy","USA") = 272951.15625 ;
vmfb("c_Energy","a_Energy","EU_28") = 499649.5625 ;
vmfb("c_Energy","a_Energy","CHN") = 254478.234375 ;
vmfb("c_Energy","a_Energy","LatinAmer") = 87873.3203125 ;
vmfb("c_Energy","a_Energy","ROW") = 869110.8125 ;
vmfb("c_Energy","a_Manuf","USA") = 21693.19140625 ;
vmfb("c_Energy","a_Manuf","EU_28") = 74615.0625 ;
vmfb("c_Energy","a_Manuf","CHN") = 19758.39453125 ;
vmfb("c_Energy","a_Manuf","LatinAmer") = 19743.287109375 ;
vmfb("c_Energy","a_Manuf","ROW") = 116134.921875 ;
vmfb("c_Energy","a_Svces","USA") = 34608.7109375 ;
vmfb("c_Energy","a_Svces","EU_28") = 149566.015625 ;
vmfb("c_Energy","a_Svces","CHN") = 11545.4716796875 ;
vmfb("c_Energy","a_Svces","LatinAmer") = 39906.078125 ;
vmfb("c_Energy","a_Svces","ROW") = 197344.265625 ;
vmfb("c_Manuf","a_Agri","USA") = 7358.71240234375 ;
vmfb("c_Manuf","a_Agri","EU_28") = 19688.392578125 ;
vmfb("c_Manuf","a_Agri","CHN") = 3437.4970703125 ;
vmfb("c_Manuf","a_Agri","LatinAmer") = 15189.4921875 ;
vmfb("c_Manuf","a_Agri","ROW") = 60185.3671875 ;
vmfb("c_Manuf","a_Food","USA") = 9612.017578125 ;
vmfb("c_Manuf","a_Food","EU_28") = 52340.97265625 ;
vmfb("c_Manuf","a_Food","CHN") = 7191.4189453125 ;
vmfb("c_Manuf","a_Food","LatinAmer") = 18537.8125 ;
vmfb("c_Manuf","a_Food","ROW") = 51978.828125 ;
vmfb("c_Manuf","a_Energy","USA") = 13740.5673828125 ;
vmfb("c_Manuf","a_Energy","EU_28") = 33362.66015625 ;
vmfb("c_Manuf","a_Energy","CHN") = 14371.41015625 ;
vmfb("c_Manuf","a_Energy","LatinAmer") = 14279.193359375 ;
vmfb("c_Manuf","a_Energy","ROW") = 131309.265625 ;
vmfb("c_Manuf","a_Manuf","USA") = 536300.75 ;
vmfb("c_Manuf","a_Manuf","EU_28") = 1919023.625 ;
vmfb("c_Manuf","a_Manuf","CHN") = 922545.0625 ;
vmfb("c_Manuf","a_Manuf","LatinAmer") = 324291.40625 ;
vmfb("c_Manuf","a_Manuf","ROW") = 1988077.75 ;
vmfb("c_Manuf","a_Svces","USA") = 297770.53125 ;
vmfb("c_Manuf","a_Svces","EU_28") = 739850.25 ;
vmfb("c_Manuf","a_Svces","CHN") = 137835.296875 ;
vmfb("c_Manuf","a_Svces","LatinAmer") = 159143.15625 ;
vmfb("c_Manuf","a_Svces","ROW") = 925437.875 ;
vmfb("c_Svces","a_Agri","USA") = 898.155212402344 ;
vmfb("c_Svces","a_Agri","EU_28") = 5639.62841796875 ;
vmfb("c_Svces","a_Agri","CHN") = 1991.52502441406 ;
vmfb("c_Svces","a_Agri","LatinAmer") = 1195.61743164062 ;
vmfb("c_Svces","a_Agri","ROW") = 9882.578125 ;
vmfb("c_Svces","a_Food","USA") = 3857.7646484375 ;
vmfb("c_Svces","a_Food","EU_28") = 40713.8125 ;
vmfb("c_Svces","a_Food","CHN") = 10434.095703125 ;
vmfb("c_Svces","a_Food","LatinAmer") = 4842.3369140625 ;
vmfb("c_Svces","a_Food","ROW") = 16807.005859375 ;
vmfb("c_Svces","a_Energy","USA") = 5807.34375 ;
vmfb("c_Svces","a_Energy","EU_28") = 12724.193359375 ;
vmfb("c_Svces","a_Energy","CHN") = 6266.91796875 ;
vmfb("c_Svces","a_Energy","LatinAmer") = 11230.6484375 ;
vmfb("c_Svces","a_Energy","ROW") = 35150.5546875 ;
vmfb("c_Svces","a_Manuf","USA") = 28095.6484375 ;
vmfb("c_Svces","a_Manuf","EU_28") = 264555.34375 ;
vmfb("c_Svces","a_Manuf","CHN") = 86791.21875 ;
vmfb("c_Svces","a_Manuf","LatinAmer") = 15516.0595703125 ;
vmfb("c_Svces","a_Manuf","ROW") = 132412.90625 ;
vmfb("c_Svces","a_Svces","USA") = 218014.03125 ;
vmfb("c_Svces","a_Svces","EU_28") = 900785.3125 ;
vmfb("c_Svces","a_Svces","CHN") = 113669.9453125 ;
vmfb("c_Svces","a_Svces","LatinAmer") = 77658.578125 ;
vmfb("c_Svces","a_Svces","ROW") = 561600.8125 ;
parameter vmfp(*,*,*) ;
vmfp("c_Agri","a_Agri","USA") = 2041.81103515625 ;
vmfp("c_Agri","a_Agri","EU_28") = 9486.263671875 ;
vmfp("c_Agri","a_Agri","CHN") = 5111.80419921875 ;
vmfp("c_Agri","a_Agri","LatinAmer") = 4183.248046875 ;
vmfp("c_Agri","a_Agri","ROW") = 21199.935546875 ;
vmfp("c_Agri","a_Food","USA") = 18664.376953125 ;
vmfp("c_Agri","a_Food","EU_28") = 85280.265625 ;
vmfp("c_Agri","a_Food","CHN") = 34987.94140625 ;
vmfp("c_Agri","a_Food","LatinAmer") = 19882.201171875 ;
vmfp("c_Agri","a_Food","ROW") = 104297.125 ;
vmfp("c_Agri","a_Energy","USA") = 2.12526416778564 ;
vmfp("c_Agri","a_Energy","EU_28") = 160.365356445312 ;
vmfp("c_Agri","a_Energy","CHN") = 34.267505645752 ;
vmfp("c_Agri","a_Energy","LatinAmer") = 27.3102111816406 ;
vmfp("c_Agri","a_Energy","ROW") = 114.510719299316 ;
vmfp("c_Agri","a_Manuf","USA") = 1445.03991699219 ;
vmfp("c_Agri","a_Manuf","EU_28") = 10564.0869140625 ;
vmfp("c_Agri","a_Manuf","CHN") = 19922.822265625 ;
vmfp("c_Agri","a_Manuf","LatinAmer") = 1058.35168457031 ;
vmfp("c_Agri","a_Manuf","ROW") = 20260.80859375 ;
vmfp("c_Agri","a_Svces","USA") = 6342.3583984375 ;
vmfp("c_Agri","a_Svces","EU_28") = 14344.4765625 ;
vmfp("c_Agri","a_Svces","CHN") = 5394.74853515625 ;
vmfp("c_Agri","a_Svces","LatinAmer") = 1001.25665283203 ;
vmfp("c_Agri","a_Svces","ROW") = 20786.34375 ;
vmfp("c_Food","a_Agri","USA") = 989.324829101562 ;
vmfp("c_Food","a_Agri","EU_28") = 7941.14208984375 ;
vmfp("c_Food","a_Agri","CHN") = 1175.48876953125 ;
vmfp("c_Food","a_Agri","LatinAmer") = 2442.59716796875 ;
vmfp("c_Food","a_Agri","ROW") = 13767.978515625 ;
vmfp("c_Food","a_Food","USA") = 22062.849609375 ;
vmfp("c_Food","a_Food","EU_28") = 106278.4375 ;
vmfp("c_Food","a_Food","CHN") = 23859.560546875 ;
vmfp("c_Food","a_Food","LatinAmer") = 15724.6650390625 ;
vmfp("c_Food","a_Food","ROW") = 100064.5 ;
vmfp("c_Food","a_Energy","USA") = 180.096252441406 ;
vmfp("c_Food","a_Energy","EU_28") = 337.60107421875 ;
vmfp("c_Food","a_Energy","CHN") = 88.4168548583984 ;
vmfp("c_Food","a_Energy","LatinAmer") = 13.0235996246338 ;
vmfp("c_Food","a_Energy","ROW") = 226.559555053711 ;
vmfp("c_Food","a_Manuf","USA") = 2635.35034179688 ;
vmfp("c_Food","a_Manuf","EU_28") = 18454.556640625 ;
vmfp("c_Food","a_Manuf","CHN") = 4782.296875 ;
vmfp("c_Food","a_Manuf","LatinAmer") = 1783.54772949219 ;
vmfp("c_Food","a_Manuf","ROW") = 7024.1533203125 ;
vmfp("c_Food","a_Svces","USA") = 16295.1025390625 ;
vmfp("c_Food","a_Svces","EU_28") = 64522.33984375 ;
vmfp("c_Food","a_Svces","CHN") = 10542.0185546875 ;
vmfp("c_Food","a_Svces","LatinAmer") = 5262.17822265625 ;
vmfp("c_Food","a_Svces","ROW") = 67044.7578125 ;
vmfp("c_Energy","a_Agri","USA") = 1059.02880859375 ;
vmfp("c_Energy","a_Agri","EU_28") = 5944.5322265625 ;
vmfp("c_Energy","a_Agri","CHN") = 1264.00756835938 ;
vmfp("c_Energy","a_Agri","LatinAmer") = 2827.99365234375 ;
vmfp("c_Energy","a_Agri","ROW") = 13114.923828125 ;
vmfp("c_Energy","a_Food","USA") = 198.969268798828 ;
vmfp("c_Energy","a_Food","EU_28") = 7923.16650390625 ;
vmfp("c_Energy","a_Food","CHN") = 629.636291503906 ;
vmfp("c_Energy","a_Food","LatinAmer") = 766.635131835938 ;
vmfp("c_Energy","a_Food","ROW") = 6941.419921875 ;
vmfp("c_Energy","a_Energy","USA") = 273041.5625 ;
vmfp("c_Energy","a_Energy","EU_28") = 501439.21875 ;
vmfp("c_Energy","a_Energy","CHN") = 257357.375 ;
vmfp("c_Energy","a_Energy","LatinAmer") = 88510.7734375 ;
vmfp("c_Energy","a_Energy","ROW") = 873801.375 ;
vmfp("c_Energy","a_Manuf","USA") = 23785.701171875 ;
vmfp("c_Energy","a_Manuf","EU_28") = 98454.859375 ;
vmfp("c_Energy","a_Manuf","CHN") = 22366.640625 ;
vmfp("c_Energy","a_Manuf","LatinAmer") = 21898.1484375 ;
vmfp("c_Energy","a_Manuf","ROW") = 124887.4375 ;
vmfp("c_Energy","a_Svces","USA") = 40024.53515625 ;
vmfp("c_Energy","a_Svces","EU_28") = 229311.453125 ;
vmfp("c_Energy","a_Svces","CHN") = 13028.48046875 ;
vmfp("c_Energy","a_Svces","LatinAmer") = 45499.84765625 ;
vmfp("c_Energy","a_Svces","ROW") = 219409.96875 ;
vmfp("c_Manuf","a_Agri","USA") = 7136.77783203125 ;
vmfp("c_Manuf","a_Agri","EU_28") = 19283.013671875 ;
vmfp("c_Manuf","a_Agri","CHN") = 3457.11889648438 ;
vmfp("c_Manuf","a_Agri","LatinAmer") = 14952.5361328125 ;
vmfp("c_Manuf","a_Agri","ROW") = 59040.75 ;
vmfp("c_Manuf","a_Food","USA") = 9698.6376953125 ;
vmfp("c_Manuf","a_Food","EU_28") = 52840.078125 ;
vmfp("c_Manuf","a_Food","CHN") = 8097.21484375 ;
vmfp("c_Manuf","a_Food","LatinAmer") = 19191.54296875 ;
vmfp("c_Manuf","a_Food","ROW") = 53078.12109375 ;
vmfp("c_Manuf","a_Energy","USA") = 13887.328125 ;
vmfp("c_Manuf","a_Energy","EU_28") = 33582.57421875 ;
vmfp("c_Manuf","a_Energy","CHN") = 16221.82421875 ;
vmfp("c_Manuf","a_Energy","LatinAmer") = 14703.3974609375 ;
vmfp("c_Manuf","a_Energy","ROW") = 132182.515625 ;
vmfp("c_Manuf","a_Manuf","USA") = 538776.3125 ;
vmfp("c_Manuf","a_Manuf","EU_28") = 1934645 ;
vmfp("c_Manuf","a_Manuf","CHN") = 1046511.9375 ;
vmfp("c_Manuf","a_Manuf","LatinAmer") = 334715.90625 ;
vmfp("c_Manuf","a_Manuf","ROW") = 2019928.375 ;
vmfp("c_Manuf","a_Svces","USA") = 302821.9375 ;
vmfp("c_Manuf","a_Svces","EU_28") = 781981.3125 ;
vmfp("c_Manuf","a_Svces","CHN") = 155244 ;
vmfp("c_Manuf","a_Svces","LatinAmer") = 165420.671875 ;
vmfp("c_Manuf","a_Svces","ROW") = 946629.1875 ;
vmfp("c_Svces","a_Agri","USA") = 871.548217773438 ;
vmfp("c_Svces","a_Agri","EU_28") = 5516.55615234375 ;
vmfp("c_Svces","a_Agri","CHN") = 2008.84045410156 ;
vmfp("c_Svces","a_Agri","LatinAmer") = 1185.43872070312 ;
vmfp("c_Svces","a_Agri","ROW") = 9885.2314453125 ;
vmfp("c_Svces","a_Food","USA") = 3861.29150390625 ;
vmfp("c_Svces","a_Food","EU_28") = 40822.65625 ;
vmfp("c_Svces","a_Food","CHN") = 11069.115234375 ;
vmfp("c_Svces","a_Food","LatinAmer") = 4984.65185546875 ;
vmfp("c_Svces","a_Food","ROW") = 16943.353515625 ;
vmfp("c_Svces","a_Energy","USA") = 5808.35107421875 ;
vmfp("c_Svces","a_Energy","EU_28") = 12785.4453125 ;
vmfp("c_Svces","a_Energy","CHN") = 6600.52783203125 ;
vmfp("c_Svces","a_Energy","LatinAmer") = 11496.06640625 ;
vmfp("c_Svces","a_Energy","ROW") = 35448.3671875 ;
vmfp("c_Svces","a_Manuf","USA") = 28094.82421875 ;
vmfp("c_Svces","a_Manuf","EU_28") = 265919.78125 ;
vmfp("c_Svces","a_Manuf","CHN") = 91838.75 ;
vmfp("c_Svces","a_Manuf","LatinAmer") = 15886.681640625 ;
vmfp("c_Svces","a_Manuf","ROW") = 133343.765625 ;
vmfp("c_Svces","a_Svces","USA") = 218249.15625 ;
vmfp("c_Svces","a_Svces","EU_28") = 922340.125 ;
vmfp("c_Svces","a_Svces","CHN") = 123409.65625 ;
vmfp("c_Svces","a_Svces","LatinAmer") = 79638.640625 ;
vmfp("c_Svces","a_Svces","ROW") = 568135.3125 ;
parameter makb(*,*,*) ;
makb("c_Agri","a_Agri","USA") = 404184.59375 ;
makb("c_Agri","a_Agri","EU_28") = 455344.4375 ;
makb("c_Agri","a_Agri","CHN") = 1023742.5 ;
makb("c_Agri","a_Agri","LatinAmer") = 514015.53125 ;
makb("c_Agri","a_Agri","ROW") = 2178122.5 ;
makb("c_Food","a_Food","USA") = 1008785.125 ;
makb("c_Food","a_Food","EU_28") = 1516268.75 ;
makb("c_Food","a_Food","CHN") = 1561013.25 ;
makb("c_Food","a_Food","LatinAmer") = 877065.8125 ;
makb("c_Food","a_Food","ROW") = 2566970.75 ;
makb("c_Energy","a_Energy","USA") = 1641761.625 ;
makb("c_Energy","a_Energy","EU_28") = 1286009 ;
makb("c_Energy","a_Energy","CHN") = 1437867.875 ;
makb("c_Energy","a_Energy","LatinAmer") = 832956.5 ;
makb("c_Energy","a_Energy","ROW") = 5549144 ;
makb("c_Manuf","a_Manuf","USA") = 6371561 ;
makb("c_Manuf","a_Manuf","EU_28") = 8491852 ;
makb("c_Manuf","a_Manuf","CHN") = 13214020 ;
makb("c_Manuf","a_Manuf","LatinAmer") = 2423694.75 ;
makb("c_Manuf","a_Manuf","ROW") = 12069415 ;
makb("c_Svces","a_Svces","USA") = 21731020 ;
makb("c_Svces","a_Svces","EU_28") = 23944386 ;
makb("c_Svces","a_Svces","CHN") = 10546791 ;
makb("c_Svces","a_Svces","LatinAmer") = 6333504.5 ;
makb("c_Svces","a_Svces","ROW") = 27538254 ;
parameter maks(*,*,*) ;
maks("c_Agri","a_Agri","USA") = 402861.53125 ;
maks("c_Agri","a_Agri","EU_28") = 459062.21875 ;
maks("c_Agri","a_Agri","CHN") = 1031279 ;
maks("c_Agri","a_Agri","LatinAmer") = 514951.1875 ;
maks("c_Agri","a_Agri","ROW") = 2175178.5 ;
maks("c_Food","a_Food","USA") = 1000476.1875 ;
maks("c_Food","a_Food","EU_28") = 1514942.125 ;
maks("c_Food","a_Food","CHN") = 1560790.375 ;
maks("c_Food","a_Food","LatinAmer") = 868827.375 ;
maks("c_Food","a_Food","ROW") = 2532636.75 ;
maks("c_Energy","a_Energy","USA") = 1583178.5 ;
maks("c_Energy","a_Energy","EU_28") = 1280754.625 ;
maks("c_Energy","a_Energy","CHN") = 1437662.375 ;
maks("c_Energy","a_Energy","LatinAmer") = 772755.4375 ;
maks("c_Energy","a_Energy","ROW") = 5473534 ;
maks("c_Manuf","a_Manuf","USA") = 6322353 ;
maks("c_Manuf","a_Manuf","EU_28") = 8464057 ;
maks("c_Manuf","a_Manuf","CHN") = 13212498 ;
maks("c_Manuf","a_Manuf","LatinAmer") = 2402349.25 ;
maks("c_Manuf","a_Manuf","ROW") = 12025204 ;
maks("c_Svces","a_Svces","USA") = 21128386 ;
maks("c_Svces","a_Svces","EU_28") = 23743334 ;
maks("c_Svces","a_Svces","CHN") = 10573812 ;
maks("c_Svces","a_Svces","LatinAmer") = 6278850 ;
maks("c_Svces","a_Svces","ROW") = 27242910 ;
parameter evfb(*,*,*) ;
evfb("Land","a_Agri","USA") = 46802.55859375 ;
evfb("Land","a_Agri","EU_28") = 66483.0625 ;
evfb("Land","a_Agri","CHN") = 149091.40625 ;
evfb("Land","a_Agri","LatinAmer") = 63512.58203125 ;
evfb("Land","a_Agri","ROW") = 331111.6875 ;
evfb("UnSkLab","a_Agri","USA") = 11168.4375 ;
evfb("UnSkLab","a_Agri","EU_28") = 82878.4453125 ;
evfb("UnSkLab","a_Agri","CHN") = 316913.96875 ;
evfb("UnSkLab","a_Agri","LatinAmer") = 92216.5390625 ;
evfb("UnSkLab","a_Agri","ROW") = 638206.4375 ;
evfb("UnSkLab","a_Food","USA") = 102375.453125 ;
evfb("UnSkLab","a_Food","EU_28") = 61433.24609375 ;
evfb("UnSkLab","a_Food","CHN") = 122485 ;
evfb("UnSkLab","a_Food","LatinAmer") = 49419.18359375 ;
evfb("UnSkLab","a_Food","ROW") = 170015.359375 ;
evfb("UnSkLab","a_Energy","USA") = 58970.3203125 ;
evfb("UnSkLab","a_Energy","EU_28") = 24401.82421875 ;
evfb("UnSkLab","a_Energy","CHN") = 98969.8828125 ;
evfb("UnSkLab","a_Energy","LatinAmer") = 18207.232421875 ;
evfb("UnSkLab","a_Energy","ROW") = 173845.171875 ;
evfb("UnSkLab","a_Manuf","USA") = 918154.9375 ;
evfb("UnSkLab","a_Manuf","EU_28") = 431899.28125 ;
evfb("UnSkLab","a_Manuf","CHN") = 1050608.25 ;
evfb("UnSkLab","a_Manuf","LatinAmer") = 162231.171875 ;
evfb("UnSkLab","a_Manuf","ROW") = 831463.125 ;
evfb("UnSkLab","a_Svces","USA") = 3165214.25 ;
evfb("UnSkLab","a_Svces","EU_28") = 1626034.25 ;
evfb("UnSkLab","a_Svces","CHN") = 1549836.25 ;
evfb("UnSkLab","a_Svces","LatinAmer") = 913441.875 ;
evfb("UnSkLab","a_Svces","ROW") = 2907223 ;
evfb("SkLab","a_Agri","USA") = 46566.3671875 ;
evfb("SkLab","a_Agri","EU_28") = 25419.0703125 ;
evfb("SkLab","a_Agri","CHN") = 19910.44921875 ;
evfb("SkLab","a_Agri","LatinAmer") = 11637.65625 ;
evfb("SkLab","a_Agri","ROW") = 35292.62890625 ;
evfb("SkLab","a_Food","USA") = 63883.71484375 ;
evfb("SkLab","a_Food","EU_28") = 68902.34375 ;
evfb("SkLab","a_Food","CHN") = 24166.869140625 ;
evfb("SkLab","a_Food","LatinAmer") = 46481.4765625 ;
evfb("SkLab","a_Food","ROW") = 100619.5234375 ;
evfb("SkLab","a_Energy","USA") = 48064.77734375 ;
evfb("SkLab","a_Energy","EU_28") = 30224.072265625 ;
evfb("SkLab","a_Energy","CHN") = 16974.50390625 ;
evfb("SkLab","a_Energy","LatinAmer") = 16087.3115234375 ;
evfb("SkLab","a_Energy","ROW") = 183522.65625 ;
evfb("SkLab","a_Manuf","USA") = 575734.375 ;
evfb("SkLab","a_Manuf","EU_28") = 470635.34375 ;
evfb("SkLab","a_Manuf","CHN") = 201880.96875 ;
evfb("SkLab","a_Manuf","LatinAmer") = 160730.734375 ;
evfb("SkLab","a_Manuf","ROW") = 471704.53125 ;
evfb("SkLab","a_Svces","USA") = 5124419 ;
evfb("SkLab","a_Svces","EU_28") = 2575614.25 ;
evfb("SkLab","a_Svces","CHN") = 683523.3125 ;
evfb("SkLab","a_Svces","LatinAmer") = 899790.6875 ;
evfb("SkLab","a_Svces","ROW") = 3712814.25 ;
evfb("Capital","a_Agri","USA") = 61174.53515625 ;
evfb("Capital","a_Agri","EU_28") = 83922.046875 ;
evfb("Capital","a_Agri","CHN") = 104712.1953125 ;
evfb("Capital","a_Agri","LatinAmer") = 114031.125 ;
evfb("Capital","a_Agri","ROW") = 315433.34375 ;
evfb("Capital","a_Food","USA") = 118939.34375 ;
evfb("Capital","a_Food","EU_28") = 182187.125 ;
evfb("Capital","a_Food","CHN") = 187902.0625 ;
evfb("Capital","a_Food","LatinAmer") = 146306.265625 ;
evfb("Capital","a_Food","ROW") = 385690 ;
evfb("Capital","a_Energy","USA") = 286377.6875 ;
evfb("Capital","a_Energy","EU_28") = 218604 ;
evfb("Capital","a_Energy","CHN") = 160782.671875 ;
evfb("Capital","a_Energy","LatinAmer") = 181625.375 ;
evfb("Capital","a_Energy","ROW") = 1345912.75 ;
evfb("Capital","a_Manuf","USA") = 556253.5 ;
evfb("Capital","a_Manuf","EU_28") = 1057431.5 ;
evfb("Capital","a_Manuf","CHN") = 1217883.5 ;
evfb("Capital","a_Manuf","LatinAmer") = 431042.21875 ;
evfb("Capital","a_Manuf","ROW") = 1796880.875 ;
evfb("Capital","a_Svces","USA") = 3298263.25 ;
evfb("Capital","a_Svces","EU_28") = 6095332 ;
evfb("Capital","a_Svces","CHN") = 2491098.25 ;
evfb("Capital","a_Svces","LatinAmer") = 1872089.75 ;
evfb("Capital","a_Svces","ROW") = 7484442.5 ;
evfb("NatRes","a_Agri","USA") = 3523.19140625 ;
evfb("NatRes","a_Agri","EU_28") = 8274.9306640625 ;
evfb("NatRes","a_Agri","CHN") = 43121.14453125 ;
evfb("NatRes","a_Agri","LatinAmer") = 6691.01220703125 ;
evfb("NatRes","a_Agri","ROW") = 51241.140625 ;
evfb("NatRes","a_Energy","USA") = 95806.875 ;
evfb("NatRes","a_Energy","EU_28") = 23758.05078125 ;
evfb("NatRes","a_Energy","CHN") = 72574.90625 ;
evfb("NatRes","a_Energy","LatinAmer") = 68552.375 ;
evfb("NatRes","a_Energy","ROW") = 607087.125 ;
evfb("NatRes","a_Manuf","USA") = 3596.048828125 ;
evfb("NatRes","a_Manuf","EU_28") = 6885.6171875 ;
evfb("NatRes","a_Manuf","CHN") = 21891.552734375 ;
evfb("NatRes","a_Manuf","LatinAmer") = 9829.2763671875 ;
evfb("NatRes","a_Manuf","ROW") = 29312.359375 ;
parameter evfp(*,*,*) ;
evfp("Land","a_Agri","USA") = 39662.2890625 ;
evfp("Land","a_Agri","EU_28") = 30192.296875 ;
evfp("Land","a_Agri","CHN") = 136147.671875 ;
evfp("Land","a_Agri","LatinAmer") = 63918.20703125 ;
evfp("Land","a_Agri","ROW") = 328012.40625 ;
evfp("UnSkLab","a_Agri","USA") = 11483.345703125 ;
evfp("UnSkLab","a_Agri","EU_28") = 105796.046875 ;
evfp("UnSkLab","a_Agri","CHN") = 321573.4375 ;
evfp("UnSkLab","a_Agri","LatinAmer") = 101809.1796875 ;
evfp("UnSkLab","a_Agri","ROW") = 678625.375 ;
evfp("UnSkLab","a_Food","USA") = 116503.734375 ;
evfp("UnSkLab","a_Food","EU_28") = 93800.9765625 ;
evfp("UnSkLab","a_Food","CHN") = 125494 ;
evfp("UnSkLab","a_Food","LatinAmer") = 54189.45703125 ;
evfp("UnSkLab","a_Food","ROW") = 190579.734375 ;
evfp("UnSkLab","a_Energy","USA") = 67108.4921875 ;
evfp("UnSkLab","a_Energy","EU_28") = 36632.76171875 ;
evfp("UnSkLab","a_Energy","CHN") = 101401.203125 ;
evfp("UnSkLab","a_Energy","LatinAmer") = 20630.75390625 ;
evfp("UnSkLab","a_Energy","ROW") = 198361.125 ;
evfp("UnSkLab","a_Manuf","USA") = 1044864.5 ;
evfp("UnSkLab","a_Manuf","EU_28") = 662407.4375 ;
evfp("UnSkLab","a_Manuf","CHN") = 1076417.75 ;
evfp("UnSkLab","a_Manuf","LatinAmer") = 179609.890625 ;
evfp("UnSkLab","a_Manuf","ROW") = 980000.0625 ;
evfp("UnSkLab","a_Svces","USA") = 3602028.25 ;
evfp("UnSkLab","a_Svces","EU_28") = 2453186.75 ;
evfp("UnSkLab","a_Svces","CHN") = 1587910 ;
evfp("UnSkLab","a_Svces","LatinAmer") = 1032400.9375 ;
evfp("UnSkLab","a_Svces","ROW") = 3386687.75 ;
evfp("SkLab","a_Agri","USA") = 47945.5 ;
evfp("SkLab","a_Agri","EU_28") = 30117.4921875 ;
evfp("SkLab","a_Agri","CHN") = 20202.611328125 ;
evfp("SkLab","a_Agri","LatinAmer") = 12970.2529296875 ;
evfp("SkLab","a_Agri","ROW") = 37512.08203125 ;
evfp("SkLab","a_Food","USA") = 72699.9609375 ;
evfp("SkLab","a_Food","EU_28") = 103517.6875 ;
evfp("SkLab","a_Food","CHN") = 24760.55859375 ;
evfp("SkLab","a_Food","LatinAmer") = 53139.12890625 ;
evfp("SkLab","a_Food","ROW") = 113028.2734375 ;
evfp("SkLab","a_Energy","USA") = 54697.9375 ;
evfp("SkLab","a_Energy","EU_28") = 45028.62890625 ;
evfp("SkLab","a_Energy","CHN") = 17391.50390625 ;
evfp("SkLab","a_Energy","LatinAmer") = 18109.244140625 ;
evfp("SkLab","a_Energy","ROW") = 208842.171875 ;
evfp("SkLab","a_Manuf","USA") = 655188.375 ;
evfp("SkLab","a_Manuf","EU_28") = 711341.125 ;
evfp("SkLab","a_Manuf","CHN") = 206840.421875 ;
evfp("SkLab","a_Manuf","LatinAmer") = 185891.234375 ;
evfp("SkLab","a_Manuf","ROW") = 556716.4375 ;
evfp("SkLab","a_Svces","USA") = 5831612.5 ;
evfp("SkLab","a_Svces","EU_28") = 3909400.75 ;
evfp("SkLab","a_Svces","CHN") = 700314.9375 ;
evfp("SkLab","a_Svces","LatinAmer") = 1021044.9375 ;
evfp("SkLab","a_Svces","ROW") = 4353014.5 ;
evfp("Capital","a_Agri","USA") = 57364.48828125 ;
evfp("Capital","a_Agri","EU_28") = 57358.7890625 ;
evfp("Capital","a_Agri","CHN") = 99893.046875 ;
evfp("Capital","a_Agri","LatinAmer") = 112027.90625 ;
evfp("Capital","a_Agri","ROW") = 312297.28125 ;
evfp("Capital","a_Food","USA") = 122841.203125 ;
evfp("Capital","a_Food","EU_28") = 188030.609375 ;
evfp("Capital","a_Food","CHN") = 192518.109375 ;
evfp("Capital","a_Food","LatinAmer") = 149794.46875 ;
evfp("Capital","a_Food","ROW") = 392483.5 ;
evfp("Capital","a_Energy","USA") = 295772.4375 ;
evfp("Capital","a_Energy","EU_28") = 225029.640625 ;
evfp("Capital","a_Energy","CHN") = 164732.5 ;
evfp("Capital","a_Energy","LatinAmer") = 186936.40625 ;
evfp("Capital","a_Energy","ROW") = 1372551.125 ;
evfp("Capital","a_Manuf","USA") = 574501.6875 ;
evfp("Capital","a_Manuf","EU_28") = 1084497.5 ;
evfp("Capital","a_Manuf","CHN") = 1247802.375 ;
evfp("Capital","a_Manuf","LatinAmer") = 441746.03125 ;
evfp("Capital","a_Manuf","ROW") = 1834095.25 ;
evfp("Capital","a_Svces","USA") = 3406464.25 ;
evfp("Capital","a_Svces","EU_28") = 6279756 ;
evfp("Capital","a_Svces","CHN") = 2552295.25 ;
evfp("Capital","a_Svces","LatinAmer") = 1922843.75 ;
evfp("Capital","a_Svces","ROW") = 7643580 ;
evfp("NatRes","a_Agri","USA") = 3638.77099609375 ;
evfp("NatRes","a_Agri","EU_28") = 8543.3251953125 ;
evfp("NatRes","a_Agri","CHN") = 44180.46875 ;
evfp("NatRes","a_Agri","LatinAmer") = 6822.1728515625 ;
evfp("NatRes","a_Agri","ROW") = 51961.6875 ;
evfp("NatRes","a_Energy","USA") = 98949.859375 ;
evfp("NatRes","a_Energy","EU_28") = 24430.06640625 ;
evfp("NatRes","a_Energy","CHN") = 74357.796875 ;
evfp("NatRes","a_Energy","LatinAmer") = 70560.1875 ;
evfp("NatRes","a_Energy","ROW") = 619501.875 ;
evfp("NatRes","a_Manuf","USA") = 3714.01879882812 ;
evfp("NatRes","a_Manuf","EU_28") = 7102.91796875 ;
evfp("NatRes","a_Manuf","CHN") = 22429.345703125 ;
evfp("NatRes","a_Manuf","LatinAmer") = 10023.03515625 ;
evfp("NatRes","a_Manuf","ROW") = 30056.955078125 ;
parameter evos(*,*,*) ;
evos("Land","a_Agri","USA") = 42769.04296875 ;
evos("Land","a_Agri","EU_28") = 63160.9609375 ;
evos("Land","a_Agri","CHN") = 136783.453125 ;
evos("Land","a_Agri","LatinAmer") = 58062.93359375 ;
evos("Land","a_Agri","ROW") = 308658.40625 ;
evos("UnSkLab","a_Agri","USA") = 9455.083984375 ;
evos("UnSkLab","a_Agri","EU_28") = 57428.41015625 ;
evos("UnSkLab","a_Agri","CHN") = 306626.40625 ;
evos("UnSkLab","a_Agri","LatinAmer") = 85656.7109375 ;
evos("UnSkLab","a_Agri","ROW") = 554351.6875 ;
evos("UnSkLab","a_Food","USA") = 86670 ;
evos("UnSkLab","a_Food","EU_28") = 42568.53125 ;
evos("UnSkLab","a_Food","CHN") = 118508.921875 ;
evos("UnSkLab","a_Food","LatinAmer") = 45903.74609375 ;
evos("UnSkLab","a_Food","ROW") = 147676.8125 ;
evos("UnSkLab","a_Energy","USA") = 49923.6640625 ;
evos("UnSkLab","a_Energy","EU_28") = 16908.595703125 ;
evos("UnSkLab","a_Energy","CHN") = 95757.1484375 ;
evos("UnSkLab","a_Energy","LatinAmer") = 16912.060546875 ;
evos("UnSkLab","a_Energy","ROW") = 151003.421875 ;
evos("UnSkLab","a_Manuf","USA") = 777300.5 ;
evos("UnSkLab","a_Manuf","EU_28") = 299273.125 ;
evos("UnSkLab","a_Manuf","CHN") = 1016503.75 ;
evos("UnSkLab","a_Manuf","LatinAmer") = 150690.84375 ;
evos("UnSkLab","a_Manuf","ROW") = 722216.125 ;
evos("UnSkLab","a_Svces","USA") = 2679637.75 ;
evos("UnSkLab","a_Svces","EU_28") = 1126717.125 ;
evos("UnSkLab","a_Svces","CHN") = 1499525.875 ;
evos("UnSkLab","a_Svces","LatinAmer") = 848464.125 ;
evos("UnSkLab","a_Svces","ROW") = 2525239.25 ;
evos("SkLab","a_Agri","USA") = 39422.609375 ;
evos("SkLab","a_Agri","EU_28") = 17452.755859375 ;
evos("SkLab","a_Agri","CHN") = 19264.12109375 ;
evos("SkLab","a_Agri","LatinAmer") = 10819.4169921875 ;
evos("SkLab","a_Agri","ROW") = 30064.802734375 ;
evos("SkLab","a_Food","USA") = 54083.29296875 ;
evos("SkLab","a_Food","EU_28") = 47308.4140625 ;
evos("SkLab","a_Food","CHN") = 23382.37109375 ;
evos("SkLab","a_Food","LatinAmer") = 43213.3828125 ;
evos("SkLab","a_Food","ROW") = 85714.953125 ;
evos("SkLab","a_Energy","USA") = 40691.1484375 ;
evos("SkLab","a_Energy","EU_28") = 20751.875 ;
evos("SkLab","a_Energy","CHN") = 16423.482421875 ;
evos("SkLab","a_Energy","LatinAmer") = 14956.2197265625 ;
evos("SkLab","a_Energy","ROW") = 156337.8125 ;
evos("SkLab","a_Manuf","USA") = 487410.78125 ;
evos("SkLab","a_Manuf","EU_28") = 323138.65625 ;
evos("SkLab","a_Manuf","CHN") = 195327.5625 ;
evos("SkLab","a_Manuf","LatinAmer") = 149429.8125 ;
evos("SkLab","a_Manuf","ROW") = 401831.90625 ;
evos("SkLab","a_Svces","USA") = 4338280.5 ;
evos("SkLab","a_Svces","EU_28") = 1768419 ;
evos("SkLab","a_Svces","CHN") = 661334.9375 ;
evos("SkLab","a_Svces","LatinAmer") = 836526.75 ;
evos("SkLab","a_Svces","ROW") = 3162842.5 ;
evos("Capital","a_Agri","USA") = 55902.41796875 ;
evos("Capital","a_Agri","EU_28") = 78949.015625 ;
evos("Capital","a_Agri","CHN") = 96067.90625 ;
evos("Capital","a_Agri","LatinAmer") = 104703.59375 ;
evos("Capital","a_Agri","ROW") = 291548.6875 ;
evos("Capital","a_Food","USA") = 108688.9609375 ;
evos("Capital","a_Food","EU_28") = 171391.125 ;
evos("Capital","a_Food","CHN") = 172390.21875 ;
evos("Capital","a_Food","LatinAmer") = 134338.6875 ;
evos("Capital","a_Food","ROW") = 356485.5 ;
evos("Capital","a_Energy","USA") = 261697.203125 ;
evos("Capital","a_Energy","EU_28") = 205650.015625 ;
evos("Capital","a_Energy","CHN") = 147509.609375 ;
evos("Capital","a_Energy","LatinAmer") = 166768.765625 ;
evos("Capital","a_Energy","ROW") = 1244000 ;
evos("Capital","a_Manuf","USA") = 508314.71875 ;
evos("Capital","a_Manuf","EU_28") = 994770.5 ;
evos("Capital","a_Manuf","CHN") = 1117343.75 ;
evos("Capital","a_Manuf","LatinAmer") = 395783.8125 ;
evos("Capital","a_Manuf","ROW") = 1660820.75 ;
evos("Capital","a_Svces","USA") = 3014013.75 ;
evos("Capital","a_Svces","EU_28") = 5734136 ;
evos("Capital","a_Svces","CHN") = 2285451 ;
evos("Capital","a_Svces","LatinAmer") = 1718956.375 ;
evos("Capital","a_Svces","ROW") = 6917719.5 ;
evos("NatRes","a_Agri","USA") = 3219.55810546875 ;
evos("NatRes","a_Agri","EU_28") = 7782.79052734375 ;
evos("NatRes","a_Agri","CHN") = 39561.3671875 ;
evos("NatRes","a_Agri","LatinAmer") = 6089.73974609375 ;
evos("NatRes","a_Agri","ROW") = 47050.6875 ;
evos("NatRes","a_Energy","USA") = 87550.109375 ;
evos("NatRes","a_Energy","EU_28") = 22345.07421875 ;
evos("NatRes","a_Energy","CHN") = 66583.640625 ;
evos("NatRes","a_Energy","LatinAmer") = 62392.07421875 ;
evos("NatRes","a_Energy","ROW") = 557440.0625 ;
evos("NatRes","a_Manuf","USA") = 3286.13647460938 ;
evos("NatRes","a_Manuf","EU_28") = 6476.10498046875 ;
evos("NatRes","a_Manuf","CHN") = 20084.341796875 ;
evos("NatRes","a_Manuf","LatinAmer") = 8945.9912109375 ;
evos("NatRes","a_Manuf","ROW") = 26915.220703125 ;
parameter vdpb(*,*) ;
vdpb("c_Agri","USA") = 58835.50390625 ;
vdpb("c_Agri","EU_28") = 68449.8125 ;
vdpb("c_Agri","CHN") = 260796.96875 ;
vdpb("c_Agri","LatinAmer") = 93696.828125 ;
vdpb("c_Agri","ROW") = 873627.875 ;
vdpb("c_Food","USA") = 546953.25 ;
vdpb("c_Food","EU_28") = 602919.8125 ;
vdpb("c_Food","CHN") = 634187.125 ;
vdpb("c_Food","LatinAmer") = 509400.96875 ;
vdpb("c_Food","ROW") = 1493960.625 ;
vdpb("c_Energy","USA") = 344976.03125 ;
vdpb("c_Energy","EU_28") = 255656.390625 ;
vdpb("c_Energy","CHN") = 152238.53125 ;
vdpb("c_Energy","LatinAmer") = 111255.6796875 ;
vdpb("c_Energy","ROW") = 636128.5625 ;
vdpb("c_Manuf","USA") = 839188.9375 ;
vdpb("c_Manuf","EU_28") = 492077.15625 ;
vdpb("c_Manuf","CHN") = 626467.1875 ;
vdpb("c_Manuf","LatinAmer") = 410011 ;
vdpb("c_Manuf","ROW") = 1029513.0625 ;
vdpb("c_Svces","USA") = 9169337 ;
vdpb("c_Svces","EU_28") = 6824322 ;
vdpb("c_Svces","CHN") = 1666014.125 ;
vdpb("c_Svces","LatinAmer") = 2396370.25 ;
vdpb("c_Svces","ROW") = 8128027.5 ;
parameter vdpp(*,*) ;
vdpp("c_Agri","USA") = 61025.93359375 ;
vdpp("c_Agri","EU_28") = 74002.0703125 ;
vdpp("c_Agri","CHN") = 261397.265625 ;
vdpp("c_Agri","LatinAmer") = 95882.2265625 ;
vdpp("c_Agri","ROW") = 876065.8125 ;
vdpp("c_Food","USA") = 600943.125 ;
vdpp("c_Food","EU_28") = 806683.125 ;
vdpp("c_Food","CHN") = 711700.0625 ;
vdpp("c_Food","LatinAmer") = 562803.9375 ;
vdpp("c_Food","ROW") = 1638465.625 ;
vdpp("c_Energy","USA") = 386517.21875 ;
vdpp("c_Energy","EU_28") = 480323.6875 ;
vdpp("c_Energy","CHN") = 194549.015625 ;
vdpp("c_Energy","LatinAmer") = 153335.75 ;
vdpp("c_Energy","ROW") = 790137.125 ;
vdpp("c_Manuf","USA") = 902908 ;
vdpp("c_Manuf","EU_28") = 619055.625 ;
vdpp("c_Manuf","CHN") = 673844.375 ;
vdpp("c_Manuf","LatinAmer") = 474797.625 ;
vdpp("c_Manuf","ROW") = 1095785.75 ;
vdpp("c_Svces","USA") = 9227999 ;
vdpp("c_Svces","EU_28") = 7085418.5 ;
vdpp("c_Svces","CHN") = 1942950 ;
vdpp("c_Svces","LatinAmer") = 2489392.25 ;
vdpp("c_Svces","ROW") = 8302944.5 ;
parameter vmpb(*,*) ;
vmpb("c_Agri","USA") = 16410.646484375 ;
vmpb("c_Agri","EU_28") = 64583.84765625 ;
vmpb("c_Agri","CHN") = 32144.412109375 ;
vmpb("c_Agri","LatinAmer") = 6808.90087890625 ;
vmpb("c_Agri","ROW") = 81951.546875 ;
vmpb("c_Food","USA") = 56016.5625 ;
vmpb("c_Food","EU_28") = 219972.34375 ;
vmpb("c_Food","CHN") = 15768.7685546875 ;
vmpb("c_Food","LatinAmer") = 47037.06640625 ;
vmpb("c_Food","ROW") = 289368.34375 ;
vmpb("c_Energy","USA") = 19580.837890625 ;
vmpb("c_Energy","EU_28") = 60620.2109375 ;
vmpb("c_Energy","CHN") = 3451.15747070312 ;
vmpb("c_Energy","LatinAmer") = 19278.224609375 ;
vmpb("c_Energy","ROW") = 96995.4765625 ;
vmpb("c_Manuf","USA") = 525678.125 ;
vmpb("c_Manuf","EU_28") = 803863.0625 ;
vmpb("c_Manuf","CHN") = 30808.654296875 ;
vmpb("c_Manuf","LatinAmer") = 167039.703125 ;
vmpb("c_Manuf","ROW") = 942973.0625 ;
vmpb("c_Svces","USA") = 136569.890625 ;
vmpb("c_Svces","EU_28") = 199016.296875 ;
vmpb("c_Svces","CHN") = 31305.65625 ;
vmpb("c_Svces","LatinAmer") = 64595.58203125 ;
vmpb("c_Svces","ROW") = 378310.0625 ;
parameter vmpp(*,*) ;
vmpp("c_Agri","USA") = 17464.177734375 ;
vmpp("c_Agri","EU_28") = 71813.6953125 ;
vmpp("c_Agri","CHN") = 46395.69921875 ;
vmpp("c_Agri","LatinAmer") = 6992.96923828125 ;
vmpp("c_Agri","ROW") = 84141.2734375 ;
vmpp("c_Food","USA") = 59549.90234375 ;
vmpp("c_Food","EU_28") = 297299.9375 ;
vmpp("c_Food","CHN") = 19990.8125 ;
vmpp("c_Food","LatinAmer") = 51469.1171875 ;
vmpp("c_Food","ROW") = 329452.90625 ;
vmpp("c_Energy","USA") = 23167.052734375 ;
vmpp("c_Energy","EU_28") = 122555.7421875 ;
vmpp("c_Energy","CHN") = 5257.80126953125 ;
vmpp("c_Energy","LatinAmer") = 26985.962890625 ;
vmpp("c_Energy","ROW") = 121208.609375 ;
vmpp("c_Manuf","USA") = 568431.0625 ;
vmpp("c_Manuf","EU_28") = 1046360.8125 ;
vmpp("c_Manuf","CHN") = 43193.92578125 ;
vmpp("c_Manuf","LatinAmer") = 193457.421875 ;
vmpp("c_Manuf","ROW") = 1041004.3125 ;
vmpp("c_Svces","USA") = 136582.171875 ;
vmpp("c_Svces","EU_28") = 211741.296875 ;
vmpp("c_Svces","CHN") = 38285.640625 ;
vmpp("c_Svces","LatinAmer") = 67857.59375 ;
vmpp("c_Svces","ROW") = 385477.0625 ;
parameter vdgb(*,*) ;
vdgb("c_Agri","USA") = 286.638397216797 ;
vdgb("c_Agri","EU_28") = 2172.79931640625 ;
vdgb("c_Agri","CHN") = 170.278671264648 ;
vdgb("c_Agri","LatinAmer") = 244.546844482422 ;
vdgb("c_Agri","ROW") = 7451.35595703125 ;
vdgb("c_Food","USA") = 18.2248477935791 ;
vdgb("c_Food","EU_28") = 901.105407714844 ;
vdgb("c_Food","CHN") = 9.87616634368896 ;
vdgb("c_Food","LatinAmer") = 942.526916503906 ;
vdgb("c_Food","ROW") = 9222.5986328125 ;
vdgb("c_Manuf","USA") = 313.901763916016 ;
vdgb("c_Manuf","EU_28") = 39289.27734375 ;
vdgb("c_Manuf","CHN") = 168.569839477539 ;
vdgb("c_Manuf","LatinAmer") = 4742.9375 ;
vdgb("c_Manuf","ROW") = 67379.9296875 ;
vdgb("c_Svces","USA") = 2573501 ;
vdgb("c_Svces","EU_28") = 3830847 ;
vdgb("c_Svces","CHN") = 1371660.125 ;
vdgb("c_Svces","LatinAmer") = 1046766.5625 ;
vdgb("c_Svces","ROW") = 4000369.75 ;
parameter vdgp(*,*) ;
vdgp("c_Agri","USA") = 286.638397216797 ;
vdgp("c_Agri","EU_28") = 2171.869140625 ;
vdgp("c_Agri","CHN") = 170.278671264648 ;
vdgp("c_Agri","LatinAmer") = 244.548904418945 ;
vdgp("c_Agri","ROW") = 6984.4931640625 ;
vdgp("c_Food","USA") = 18.2248477935791 ;
vdgp("c_Food","EU_28") = 995.460388183594 ;
vdgp("c_Food","CHN") = 9.87616634368896 ;
vdgp("c_Food","LatinAmer") = 1023.53369140625 ;
vdgp("c_Food","ROW") = 9129.6298828125 ;
vdgp("c_Manuf","USA") = 313.901763916016 ;
vdgp("c_Manuf","EU_28") = 44677.4375 ;
vdgp("c_Manuf","CHN") = 168.569839477539 ;
vdgp("c_Manuf","LatinAmer") = 4787.7421875 ;
vdgp("c_Manuf","ROW") = 68881.9765625 ;
vdgp("c_Svces","USA") = 2573501 ;
vdgp("c_Svces","EU_28") = 3833597.5 ;
vdgp("c_Svces","CHN") = 1378454.625 ;
vdgp("c_Svces","LatinAmer") = 1050244.625 ;
vdgp("c_Svces","ROW") = 4011516.75 ;
parameter vmgb(*,*) ;
vmgb("c_Agri","USA") = 0.480618745088577 ;
vmgb("c_Agri","EU_28") = 4.86544275283813 ;
vmgb("c_Agri","CHN") = 0.266159921884537 ;
vmgb("c_Agri","LatinAmer") = 1.04656302928925 ;
vmgb("c_Agri","ROW") = 506.711944580078 ;
vmgb("c_Food","USA") = 2.21445298194885 ;
vmgb("c_Food","EU_28") = 233.976440429688 ;
vmgb("c_Food","CHN") = 0.635184109210968 ;
vmgb("c_Food","LatinAmer") = 34.6630973815918 ;
vmgb("c_Food","ROW") = 3557.31127929688 ;
vmgb("c_Manuf","USA") = 224.3232421875 ;
vmgb("c_Manuf","EU_28") = 71097.0390625 ;
vmgb("c_Manuf","CHN") = 111.864715576172 ;
vmgb("c_Manuf","LatinAmer") = 1087.2431640625 ;
vmgb("c_Manuf","ROW") = 75069.3671875 ;
vmgb("c_Svces","USA") = 93.2864379882812 ;
vmgb("c_Svces","EU_28") = 16579.259765625 ;
vmgb("c_Svces","CHN") = 21311.8203125 ;
vmgb("c_Svces","LatinAmer") = 5262.02978515625 ;
vmgb("c_Svces","ROW") = 57387.75390625 ;
parameter vmgp(*,*) ;
vmgp("c_Agri","USA") = 0.480618745088577 ;
vmgp("c_Agri","EU_28") = 4.91606140136719 ;
vmgp("c_Agri","CHN") = 0.266159921884537 ;
vmgp("c_Agri","LatinAmer") = 1.06512296199799 ;
vmgp("c_Agri","ROW") = 509.564727783203 ;
vmgp("c_Food","USA") = 2.21445298194885 ;
vmgp("c_Food","EU_28") = 258.498565673828 ;
vmgp("c_Food","CHN") = 0.635184109210968 ;
vmgp("c_Food","LatinAmer") = 34.9237861633301 ;
vmgp("c_Food","ROW") = 3577.74829101562 ;
vmgp("c_Manuf","USA") = 224.3232421875 ;
vmgp("c_Manuf","EU_28") = 80789.9296875 ;
vmgp("c_Manuf","CHN") = 111.864715576172 ;
vmgp("c_Manuf","LatinAmer") = 1101.06066894531 ;
vmgp("c_Manuf","ROW") = 74948.4375 ;
vmgp("c_Svces","USA") = 93.2864379882812 ;
vmgp("c_Svces","EU_28") = 16658.74609375 ;
vmgp("c_Svces","CHN") = 23520.27734375 ;
vmgp("c_Svces","LatinAmer") = 5264.16015625 ;
vmgp("c_Svces","ROW") = 58628.36328125 ;
parameter vdib(*,*) ;
vdib("c_Agri","USA") = 470.685333251953 ;
vdib("c_Agri","EU_28") = 4529.22314453125 ;
vdib("c_Agri","CHN") = 37978.96484375 ;
vdib("c_Agri","LatinAmer") = 20210.478515625 ;
vdib("c_Agri","ROW") = 34132.4921875 ;
vdib("c_Food","USA") = 25.8837051391602 ;
vdib("c_Food","EU_28") = 72.8909301757812 ;
vdib("c_Food","CHN") = 33.7277145385742 ;
vdib("c_Food","LatinAmer") = 2451.458984375 ;
vdib("c_Food","ROW") = 9007.892578125 ;
vdib("c_Manuf","USA") = 973131.5625 ;
vdib("c_Manuf","EU_28") = 506702.84375 ;
vdib("c_Manuf","CHN") = 1200969.25 ;
vdib("c_Manuf","LatinAmer") = 233846.5 ;
vdib("c_Manuf","ROW") = 952322.5625 ;
vdib("c_Svces","USA") = 2046067.375 ;
vdib("c_Svces","EU_28") = 2320778.25 ;
vdib("c_Svces","CHN") = 2807276.5 ;
vdib("c_Svces","LatinAmer") = 798336 ;
vdib("c_Svces","ROW") = 4145729.5 ;
parameter vdip(*,*) ;
vdip("c_Agri","USA") = 470.685333251953 ;
vdip("c_Agri","EU_28") = 4381.54931640625 ;
vdip("c_Agri","CHN") = 37978.96484375 ;
vdip("c_Agri","LatinAmer") = 21108.498046875 ;
vdip("c_Agri","ROW") = 34464.41796875 ;
vdip("c_Food","USA") = 25.8837051391602 ;
vdip("c_Food","EU_28") = 72.8315811157227 ;
vdip("c_Food","CHN") = 33.7277145385742 ;
vdip("c_Food","LatinAmer") = 2487.861328125 ;
vdip("c_Food","ROW") = 9061.5302734375 ;
vdip("c_Manuf","USA") = 988719.125 ;
vdip("c_Manuf","EU_28") = 524895.875 ;
vdip("c_Manuf","CHN") = 1240123.75 ;
vdip("c_Manuf","LatinAmer") = 257539.828125 ;
vdip("c_Manuf","ROW") = 993611.9375 ;
vdip("c_Svces","USA") = 2047126.25 ;
vdip("c_Svces","EU_28") = 2500042.75 ;
vdip("c_Svces","CHN") = 2928893.5 ;
vdip("c_Svces","LatinAmer") = 810543.4375 ;
vdip("c_Svces","ROW") = 4266472 ;
parameter vmib(*,*) ;
vmib("c_Agri","USA") = 35.344108581543 ;
vmib("c_Agri","EU_28") = 2432.56420898438 ;
vmib("c_Agri","CHN") = 1844.45166015625 ;
vmib("c_Agri","LatinAmer") = 953.473571777344 ;
vmib("c_Agri","ROW") = 4519.974609375 ;
vmib("c_Food","USA") = 1.49879729747772 ;
vmib("c_Food","EU_28") = 172.500762939453 ;
vmib("c_Food","CHN") = 1.08258938789368 ;
vmib("c_Food","LatinAmer") = 50.8238372802734 ;
vmib("c_Food","ROW") = 6073.01220703125 ;
vmib("c_Manuf","USA") = 349989 ;
vmib("c_Manuf","EU_28") = 541234.4375 ;
vmib("c_Manuf","CHN") = 287473.40625 ;
vmib("c_Manuf","LatinAmer") = 243560.375 ;
vmib("c_Manuf","ROW") = 967767.3125 ;
vmib("c_Svces","USA") = 9748.8876953125 ;
vmib("c_Svces","EU_28") = 89180.8203125 ;
vmib("c_Svces","CHN") = 28731.619140625 ;
vmib("c_Svces","LatinAmer") = 3830.08520507812 ;
vmib("c_Svces","ROW") = 106254.1171875 ;
parameter vmip(*,*) ;
vmip("c_Agri","USA") = 35.344108581543 ;
vmip("c_Agri","EU_28") = 2465.82983398438 ;
vmip("c_Agri","CHN") = 2036.89343261719 ;
vmip("c_Agri","LatinAmer") = 966.761901855469 ;
vmip("c_Agri","ROW") = 4572.47216796875 ;
vmip("c_Food","USA") = 1.49879729747772 ;
vmip("c_Food","EU_28") = 172.597396850586 ;
vmip("c_Food","CHN") = 1.08258938789368 ;
vmip("c_Food","LatinAmer") = 51.2324485778809 ;
vmip("c_Food","ROW") = 6106.3232421875 ;
vmip("c_Manuf","USA") = 356602.125 ;
vmip("c_Manuf","EU_28") = 570352.1875 ;
vmip("c_Manuf","CHN") = 324051.0625 ;
vmip("c_Manuf","LatinAmer") = 256058.078125 ;
vmip("c_Manuf","ROW") = 1007185.25 ;
vmip("c_Svces","USA") = 9750.0234375 ;
vmip("c_Svces","EU_28") = 96032.9921875 ;
vmip("c_Svces","CHN") = 31899.203125 ;
vmip("c_Svces","LatinAmer") = 3913.22314453125 ;
vmip("c_Svces","ROW") = 107831.296875 ;
parameter vst(*,*) ;
vst("c_Svces","USA") = 33505.671875 ;
vst("c_Svces","EU_28") = 243248.96875 ;
vst("c_Svces","CHN") = 50928.82421875 ;
vst("c_Svces","LatinAmer") = 12975.80078125 ;
vst("c_Svces","ROW") = 279600 ;
parameter vxsb(*,*,*) ;
vxsb("c_Agri","USA","USA") = 1.40000001920271E-5 ;
vxsb("c_Agri","USA","EU_28") = 7042.6298828125 ;
vxsb("c_Agri","USA","CHN") = 22167.208984375 ;
vxsb("c_Agri","USA","LatinAmer") = 14324.5888671875 ;
vxsb("c_Agri","USA","ROW") = 34835.6640625 ;
vxsb("c_Agri","EU_28","USA") = 1833.68957519531 ;
vxsb("c_Agri","EU_28","EU_28") = 101727.21875 ;
vxsb("c_Agri","EU_28","CHN") = 4009.95678710938 ;
vxsb("c_Agri","EU_28","LatinAmer") = 1054.64599609375 ;
vxsb("c_Agri","EU_28","ROW") = 27361.869140625 ;
vxsb("c_Agri","CHN","USA") = 1405.20629882812 ;
vxsb("c_Agri","CHN","EU_28") = 3319.52490234375 ;
vxsb("c_Agri","CHN","CHN") = 1.40000001920271E-5 ;
vxsb("c_Agri","CHN","LatinAmer") = 507.193176269531 ;
vxsb("c_Agri","CHN","ROW") = 15062.19140625 ;
vxsb("c_Agri","LatinAmer","USA") = 22616.314453125 ;
vxsb("c_Agri","LatinAmer","EU_28") = 18932.140625 ;
vxsb("c_Agri","LatinAmer","CHN") = 23774.78515625 ;
vxsb("c_Agri","LatinAmer","LatinAmer") = 9278.6845703125 ;
vxsb("c_Agri","LatinAmer","ROW") = 25347.60546875 ;
vxsb("c_Agri","ROW","USA") = 16022.2626953125 ;
vxsb("c_Agri","ROW","EU_28") = 36923.97265625 ;
vxsb("c_Agri","ROW","CHN") = 31881.53125 ;
vxsb("c_Agri","ROW","LatinAmer") = 4487.7744140625 ;
vxsb("c_Agri","ROW","ROW") = 97759.5390625 ;
vxsb("c_Food","USA","USA") = 7.99999997980194E-6 ;
vxsb("c_Food","USA","EU_28") = 7400.50244140625 ;
vxsb("c_Food","USA","CHN") = 5689.052734375 ;
vxsb("c_Food","USA","LatinAmer") = 21272.16796875 ;
vxsb("c_Food","USA","ROW") = 45535.87890625 ;
vxsb("c_Food","EU_28","USA") = 20293.494140625 ;
vxsb("c_Food","EU_28","EU_28") = 296879.03125 ;
vxsb("c_Food","EU_28","CHN") = 8301.697265625 ;
vxsb("c_Food","EU_28","LatinAmer") = 7356.83056640625 ;
vxsb("c_Food","EU_28","ROW") = 87884.09375 ;
vxsb("c_Food","CHN","USA") = 5813.90234375 ;
vxsb("c_Food","CHN","EU_28") = 6058.96484375 ;
vxsb("c_Food","CHN","CHN") = 7.99999997980194E-6 ;
vxsb("c_Food","CHN","LatinAmer") = 1640.58459472656 ;
vxsb("c_Food","CHN","ROW") = 29489.671875 ;
vxsb("c_Food","LatinAmer","USA") = 21425.626953125 ;
vxsb("c_Food","LatinAmer","EU_28") = 23665.984375 ;
vxsb("c_Food","LatinAmer","CHN") = 6338.00146484375 ;
vxsb("c_Food","LatinAmer","LatinAmer") = 28065.54296875 ;
vxsb("c_Food","LatinAmer","ROW") = 50476.46875 ;
vxsb("c_Food","ROW","USA") = 44571.3828125 ;
vxsb("c_Food","ROW","EU_28") = 52636.05078125 ;
vxsb("c_Food","ROW","CHN") = 26438.23828125 ;
vxsb("c_Food","ROW","LatinAmer") = 6236.63427734375 ;
vxsb("c_Food","ROW","ROW") = 196770.453125 ;
vxsb("c_Energy","USA","USA") = 6.00000021222513E-6 ;
vxsb("c_Energy","USA","EU_28") = 33117.82421875 ;
vxsb("c_Energy","USA","CHN") = 2875.66088867188 ;
vxsb("c_Energy","USA","LatinAmer") = 74780.7109375 ;
vxsb("c_Energy","USA","ROW") = 59032.7265625 ;
vxsb("c_Energy","EU_28","USA") = 11430.3583984375 ;
vxsb("c_Energy","EU_28","EU_28") = 153798.828125 ;
vxsb("c_Energy","EU_28","CHN") = 1222.89233398438 ;
vxsb("c_Energy","EU_28","LatinAmer") = 4687.0693359375 ;
vxsb("c_Energy","EU_28","ROW") = 57137.203125 ;
vxsb("c_Energy","CHN","USA") = 713.289184570312 ;
vxsb("c_Energy","CHN","EU_28") = 2409.93994140625 ;
vxsb("c_Energy","CHN","CHN") = 6.00000021222513E-6 ;
vxsb("c_Energy","CHN","LatinAmer") = 2532.00390625 ;
vxsb("c_Energy","CHN","ROW") = 31017.6953125 ;
vxsb("c_Energy","LatinAmer","USA") = 84610.4140625 ;
vxsb("c_Energy","LatinAmer","EU_28") = 23548.10546875 ;
vxsb("c_Energy","LatinAmer","CHN") = 14680.7109375 ;
vxsb("c_Energy","LatinAmer","LatinAmer") = 46611.62890625 ;
vxsb("c_Energy","LatinAmer","ROW") = 29897.04296875 ;
vxsb("c_Energy","ROW","USA") = 233004.71875 ;
vxsb("c_Energy","ROW","EU_28") = 476226.96875 ;
vxsb("c_Energy","ROW","CHN") = 251192.328125 ;
vxsb("c_Energy","ROW","LatinAmer") = 30759.33984375 ;
vxsb("c_Energy","ROW","ROW") = 985660.75 ;
vxsb("c_Manuf","USA","USA") = 1.89999991562217E-5 ;
vxsb("c_Manuf","USA","EU_28") = 210168.015625 ;
vxsb("c_Manuf","USA","CHN") = 113683.859375 ;
vxsb("c_Manuf","USA","LatinAmer") = 258142.328125 ;
vxsb("c_Manuf","USA","ROW") = 535907.9375 ;
vxsb("c_Manuf","EU_28","USA") = 324424.34375 ;
vxsb("c_Manuf","EU_28","EU_28") = 2631857.25 ;
vxsb("c_Manuf","EU_28","CHN") = 226928.609375 ;
vxsb("c_Manuf","EU_28","LatinAmer") = 132934.25 ;
vxsb("c_Manuf","EU_28","ROW") = 1143474 ;
vxsb("c_Manuf","CHN","USA") = 423036.8125 ;
vxsb("c_Manuf","CHN","EU_28") = 400261.78125 ;
vxsb("c_Manuf","CHN","CHN") = 1.89999991562217E-5 ;
vxsb("c_Manuf","CHN","LatinAmer") = 194533.671875 ;
vxsb("c_Manuf","CHN","ROW") = 1152014.875 ;
vxsb("c_Manuf","LatinAmer","USA") = 275386.78125 ;
vxsb("c_Manuf","LatinAmer","EU_28") = 54791.78125 ;
vxsb("c_Manuf","LatinAmer","CHN") = 58327.3359375 ;
vxsb("c_Manuf","LatinAmer","LatinAmer") = 114245.671875 ;
vxsb("c_Manuf","LatinAmer","ROW") = 119758.9375 ;
vxsb("c_Manuf","ROW","USA") = 633377.4375 ;
vxsb("c_Manuf","ROW","EU_28") = 730812.0625 ;
vxsb("c_Manuf","ROW","CHN") = 894769.375 ;
vxsb("c_Manuf","ROW","LatinAmer") = 166143.5625 ;
vxsb("c_Manuf","ROW","ROW") = 1807100.625 ;
vxsb("c_Svces","USA","USA") = 1.80000006366754E-5 ;
vxsb("c_Svces","USA","EU_28") = 220246.625 ;
vxsb("c_Svces","USA","CHN") = 37329.23828125 ;
vxsb("c_Svces","USA","LatinAmer") = 32036.29296875 ;
vxsb("c_Svces","USA","ROW") = 221354.046875 ;
vxsb("c_Svces","EU_28","USA") = 177800.328125 ;
vxsb("c_Svces","EU_28","EU_28") = 725869.1875 ;
vxsb("c_Svces","EU_28","CHN") = 109730.6484375 ;
vxsb("c_Svces","EU_28","LatinAmer") = 77714.0390625 ;
vxsb("c_Svces","EU_28","ROW") = 516688.53125 ;
vxsb("c_Svces","CHN","USA") = 18553.939453125 ;
vxsb("c_Svces","CHN","EU_28") = 56274.5625 ;
vxsb("c_Svces","CHN","CHN") = 1.80000006366754E-5 ;
vxsb("c_Svces","CHN","LatinAmer") = 6373.3251953125 ;
vxsb("c_Svces","CHN","ROW") = 65746.6875 ;
vxsb("c_Svces","LatinAmer","USA") = 20691.724609375 ;
vxsb("c_Svces","LatinAmer","EU_28") = 50957.7890625 ;
vxsb("c_Svces","LatinAmer","CHN") = 11245.1025390625 ;
vxsb("c_Svces","LatinAmer","LatinAmer") = 6472.8994140625 ;
vxsb("c_Svces","LatinAmer","ROW") = 54405.11328125 ;
vxsb("c_Svces","ROW","USA") = 186039 ;
vxsb("c_Svces","ROW","EU_28") = 475846.53125 ;
vxsb("c_Svces","ROW","CHN") = 142197.84375 ;
vxsb("c_Svces","ROW","LatinAmer") = 61534.37109375 ;
vxsb("c_Svces","ROW","ROW") = 439611.40625 ;
parameter vfob(*,*,*) ;
vfob("c_Agri","USA","USA") = 1.40000001920271E-5 ;
vfob("c_Agri","USA","EU_28") = 7045.86962890625 ;
vfob("c_Agri","USA","CHN") = 22189.81640625 ;
vfob("c_Agri","USA","LatinAmer") = 14328.078125 ;
vfob("c_Agri","USA","ROW") = 34844.46484375 ;
vfob("c_Agri","EU_28","USA") = 1833.55847167969 ;
vfob("c_Agri","EU_28","EU_28") = 101727.21875 ;
vfob("c_Agri","EU_28","CHN") = 4007.328125 ;
vfob("c_Agri","EU_28","LatinAmer") = 1054.40368652344 ;
vfob("c_Agri","EU_28","ROW") = 27361.71484375 ;
vfob("c_Agri","CHN","USA") = 1405.29125976562 ;
vfob("c_Agri","CHN","EU_28") = 3319.73608398438 ;
vfob("c_Agri","CHN","CHN") = 1.40000001920271E-5 ;
vfob("c_Agri","CHN","LatinAmer") = 507.226623535156 ;
vfob("c_Agri","CHN","ROW") = 15062.5126953125 ;
vfob("c_Agri","LatinAmer","USA") = 22630.833984375 ;
vfob("c_Agri","LatinAmer","EU_28") = 19012.814453125 ;
vfob("c_Agri","LatinAmer","CHN") = 24257.603515625 ;
vfob("c_Agri","LatinAmer","LatinAmer") = 9281.9873046875 ;
vfob("c_Agri","LatinAmer","ROW") = 25440.064453125 ;
vfob("c_Agri","ROW","USA") = 16155.5810546875 ;
vfob("c_Agri","ROW","EU_28") = 37026.97265625 ;
vfob("c_Agri","ROW","CHN") = 32437.59765625 ;
vfob("c_Agri","ROW","LatinAmer") = 4584.83837890625 ;
vfob("c_Agri","ROW","ROW") = 98128.8671875 ;
vfob("c_Food","USA","USA") = 7.99999997980194E-6 ;
vfob("c_Food","USA","EU_28") = 7400.50244140625 ;
vfob("c_Food","USA","CHN") = 5689.052734375 ;
vfob("c_Food","USA","LatinAmer") = 21272.16796875 ;
vfob("c_Food","USA","ROW") = 45535.87890625 ;
vfob("c_Food","EU_28","USA") = 20293.494140625 ;
vfob("c_Food","EU_28","EU_28") = 296879.03125 ;
vfob("c_Food","EU_28","CHN") = 8301.697265625 ;
vfob("c_Food","EU_28","LatinAmer") = 7356.83056640625 ;
vfob("c_Food","EU_28","ROW") = 87884.09375 ;
vfob("c_Food","CHN","USA") = 5813.90234375 ;
vfob("c_Food","CHN","EU_28") = 6058.96484375 ;
vfob("c_Food","CHN","CHN") = 7.99999997980194E-6 ;
vfob("c_Food","CHN","LatinAmer") = 1640.58459472656 ;
vfob("c_Food","CHN","ROW") = 29489.671875 ;
vfob("c_Food","LatinAmer","USA") = 21425.626953125 ;
vfob("c_Food","LatinAmer","EU_28") = 23665.984375 ;
vfob("c_Food","LatinAmer","CHN") = 6338.00146484375 ;
vfob("c_Food","LatinAmer","LatinAmer") = 28065.54296875 ;
vfob("c_Food","LatinAmer","ROW") = 50476.46875 ;
vfob("c_Food","ROW","USA") = 44525.3515625 ;
vfob("c_Food","ROW","EU_28") = 52553.26171875 ;
vfob("c_Food","ROW","CHN") = 26432.07421875 ;
vfob("c_Food","ROW","LatinAmer") = 6221.2080078125 ;
vfob("c_Food","ROW","ROW") = 196406.953125 ;
vfob("c_Energy","USA","USA") = 6.00000021222513E-6 ;
vfob("c_Energy","USA","EU_28") = 33251.67578125 ;
vfob("c_Energy","USA","CHN") = 2889.93481445312 ;
vfob("c_Energy","USA","LatinAmer") = 75031.6796875 ;
vfob("c_Energy","USA","ROW") = 59182.12109375 ;
vfob("c_Energy","EU_28","USA") = 12452.3154296875 ;
vfob("c_Energy","EU_28","EU_28") = 153798.828125 ;
vfob("c_Energy","EU_28","CHN") = 1274.58422851562 ;
vfob("c_Energy","EU_28","LatinAmer") = 4770.4453125 ;
vfob("c_Energy","EU_28","ROW") = 59278.99609375 ;
vfob("c_Energy","CHN","USA") = 783.830261230469 ;
vfob("c_Energy","CHN","EU_28") = 2649.86962890625 ;
vfob("c_Energy","CHN","CHN") = 6.00000021222513E-6 ;
vfob("c_Energy","CHN","LatinAmer") = 2794.37036132812 ;
vfob("c_Energy","CHN","ROW") = 34278.765625 ;
vfob("c_Energy","LatinAmer","USA") = 84677.8046875 ;
vfob("c_Energy","LatinAmer","EU_28") = 23590.974609375 ;
vfob("c_Energy","LatinAmer","CHN") = 14695.07421875 ;
vfob("c_Energy","LatinAmer","LatinAmer") = 46562.88671875 ;
vfob("c_Energy","LatinAmer","ROW") = 30006.826171875 ;
vfob("c_Energy","ROW","USA") = 235952.640625 ;
vfob("c_Energy","ROW","EU_28") = 548479.5 ;
vfob("c_Energy","ROW","CHN") = 257617.84375 ;
vfob("c_Energy","ROW","LatinAmer") = 32009.884765625 ;
vfob("c_Energy","ROW","ROW") = 1045175.125 ;
vfob("c_Manuf","USA","USA") = 1.89999991562217E-5 ;
vfob("c_Manuf","USA","EU_28") = 211109.828125 ;
vfob("c_Manuf","USA","CHN") = 114144.8203125 ;
vfob("c_Manuf","USA","LatinAmer") = 258600.359375 ;
vfob("c_Manuf","USA","ROW") = 537332.4375 ;
vfob("c_Manuf","EU_28","USA") = 324678.96875 ;
vfob("c_Manuf","EU_28","EU_28") = 2631857.25 ;
vfob("c_Manuf","EU_28","CHN") = 227051.984375 ;
vfob("c_Manuf","EU_28","LatinAmer") = 133028.515625 ;
vfob("c_Manuf","EU_28","ROW") = 1144081.625 ;
vfob("c_Manuf","CHN","USA") = 432818.46875 ;
vfob("c_Manuf","CHN","EU_28") = 409499.28125 ;
vfob("c_Manuf","CHN","CHN") = 1.89999991562217E-5 ;
vfob("c_Manuf","CHN","LatinAmer") = 199188.859375 ;
vfob("c_Manuf","CHN","ROW") = 1180156.875 ;
vfob("c_Manuf","LatinAmer","USA") = 276191.9375 ;
vfob("c_Manuf","LatinAmer","EU_28") = 55476.30078125 ;
vfob("c_Manuf","LatinAmer","CHN") = 59063.265625 ;
vfob("c_Manuf","LatinAmer","LatinAmer") = 115833.8203125 ;
vfob("c_Manuf","LatinAmer","ROW") = 120825.90625 ;
vfob("c_Manuf","ROW","USA") = 635936.75 ;
vfob("c_Manuf","ROW","EU_28") = 736784.5625 ;
vfob("c_Manuf","ROW","CHN") = 897987.3125 ;
vfob("c_Manuf","ROW","LatinAmer") = 167328.65625 ;
vfob("c_Manuf","ROW","ROW") = 1820874.125 ;
vfob("c_Svces","USA","USA") = 1.80000006366754E-5 ;
vfob("c_Svces","USA","EU_28") = 220246.625 ;
vfob("c_Svces","USA","CHN") = 37329.23828125 ;
vfob("c_Svces","USA","LatinAmer") = 32036.29296875 ;
vfob("c_Svces","USA","ROW") = 221354.046875 ;
vfob("c_Svces","EU_28","USA") = 177800.328125 ;
vfob("c_Svces","EU_28","EU_28") = 725869.1875 ;
vfob("c_Svces","EU_28","CHN") = 109730.6484375 ;
vfob("c_Svces","EU_28","LatinAmer") = 77714.0390625 ;
vfob("c_Svces","EU_28","ROW") = 516688.53125 ;
vfob("c_Svces","CHN","USA") = 18553.939453125 ;
vfob("c_Svces","CHN","EU_28") = 56274.5625 ;
vfob("c_Svces","CHN","CHN") = 1.80000006366754E-5 ;
vfob("c_Svces","CHN","LatinAmer") = 6373.3251953125 ;
vfob("c_Svces","CHN","ROW") = 65746.6875 ;
vfob("c_Svces","LatinAmer","USA") = 20691.724609375 ;
vfob("c_Svces","LatinAmer","EU_28") = 50957.7890625 ;
vfob("c_Svces","LatinAmer","CHN") = 11245.1025390625 ;
vfob("c_Svces","LatinAmer","LatinAmer") = 6472.8994140625 ;
vfob("c_Svces","LatinAmer","ROW") = 54405.11328125 ;
vfob("c_Svces","ROW","USA") = 186039 ;
vfob("c_Svces","ROW","EU_28") = 475846.53125 ;
vfob("c_Svces","ROW","CHN") = 142197.84375 ;
vfob("c_Svces","ROW","LatinAmer") = 61534.37109375 ;
vfob("c_Svces","ROW","ROW") = 439611.40625 ;
parameter vcif(*,*,*) ;
vcif("c_Agri","USA","USA") = 1.40000001920271E-5 ;
vcif("c_Agri","USA","EU_28") = 7450.072265625 ;
vcif("c_Agri","USA","CHN") = 24058.056640625 ;
vcif("c_Agri","USA","LatinAmer") = 15230.0615234375 ;
vcif("c_Agri","USA","ROW") = 37813.3671875 ;
vcif("c_Agri","EU_28","USA") = 1994.96215820312 ;
vcif("c_Agri","EU_28","EU_28") = 112050.2734375 ;
vcif("c_Agri","EU_28","CHN") = 4246.3203125 ;
vcif("c_Agri","EU_28","LatinAmer") = 1157.43798828125 ;
vcif("c_Agri","EU_28","ROW") = 31068.33203125 ;
vcif("c_Agri","CHN","USA") = 1494.87194824219 ;
vcif("c_Agri","CHN","EU_28") = 3476.0224609375 ;
vcif("c_Agri","CHN","CHN") = 1.40000001920271E-5 ;
vcif("c_Agri","CHN","LatinAmer") = 541.937194824219 ;
vcif("c_Agri","CHN","ROW") = 17103.73046875 ;
vcif("c_Agri","LatinAmer","USA") = 24574.48046875 ;
vcif("c_Agri","LatinAmer","EU_28") = 20885.080078125 ;
vcif("c_Agri","LatinAmer","CHN") = 26414.4140625 ;
vcif("c_Agri","LatinAmer","LatinAmer") = 10955.130859375 ;
vcif("c_Agri","LatinAmer","ROW") = 28094.259765625 ;
vcif("c_Agri","ROW","USA") = 16746.400390625 ;
vcif("c_Agri","ROW","EU_28") = 40424.125 ;
vcif("c_Agri","ROW","CHN") = 35849.63671875 ;
vcif("c_Agri","ROW","LatinAmer") = 4897.5263671875 ;
vcif("c_Agri","ROW","ROW") = 109929.5703125 ;
vcif("c_Food","USA","USA") = 7.99999997980194E-6 ;
vcif("c_Food","USA","EU_28") = 7789.43115234375 ;
vcif("c_Food","USA","CHN") = 6026.02880859375 ;
vcif("c_Food","USA","LatinAmer") = 22034.59765625 ;
vcif("c_Food","USA","ROW") = 47439.546875 ;
vcif("c_Food","EU_28","USA") = 21386.228515625 ;
vcif("c_Food","EU_28","EU_28") = 307134 ;
vcif("c_Food","EU_28","CHN") = 8692.9892578125 ;
vcif("c_Food","EU_28","LatinAmer") = 7769.9931640625 ;
vcif("c_Food","EU_28","ROW") = 92411.6015625 ;
vcif("c_Food","CHN","USA") = 6181.36279296875 ;
vcif("c_Food","CHN","EU_28") = 6374.13330078125 ;
vcif("c_Food","CHN","CHN") = 7.99999997980194E-6 ;
vcif("c_Food","CHN","LatinAmer") = 1731.51916503906 ;
vcif("c_Food","CHN","ROW") = 31270.6796875 ;
vcif("c_Food","LatinAmer","USA") = 22253.744140625 ;
vcif("c_Food","LatinAmer","EU_28") = 25016.9296875 ;
vcif("c_Food","LatinAmer","CHN") = 6648.3134765625 ;
vcif("c_Food","LatinAmer","LatinAmer") = 29780.16796875 ;
vcif("c_Food","LatinAmer","ROW") = 53055.5 ;
vcif("c_Food","ROW","USA") = 46162.49609375 ;
vcif("c_Food","ROW","EU_28") = 55082.16796875 ;
vcif("c_Food","ROW","CHN") = 27894.228515625 ;
vcif("c_Food","ROW","LatinAmer") = 6498.4228515625 ;
vcif("c_Food","ROW","ROW") = 207707.890625 ;
vcif("c_Energy","USA","USA") = 6.00000021222513E-6 ;
vcif("c_Energy","USA","EU_28") = 34718.6328125 ;
vcif("c_Energy","USA","CHN") = 3051.19970703125 ;
vcif("c_Energy","USA","LatinAmer") = 79034.0859375 ;
vcif("c_Energy","USA","ROW") = 62397.46875 ;
vcif("c_Energy","EU_28","USA") = 12906.9951171875 ;
vcif("c_Energy","EU_28","EU_28") = 159004.109375 ;
vcif("c_Energy","EU_28","CHN") = 1305.38330078125 ;
vcif("c_Energy","EU_28","LatinAmer") = 4884.52392578125 ;
vcif("c_Energy","EU_28","ROW") = 61342.61328125 ;
vcif("c_Energy","CHN","USA") = 812.997985839844 ;
vcif("c_Energy","CHN","EU_28") = 2803.01342773438 ;
vcif("c_Energy","CHN","CHN") = 6.00000021222513E-6 ;
vcif("c_Energy","CHN","LatinAmer") = 2937.1064453125 ;
vcif("c_Energy","CHN","ROW") = 36074.91015625 ;
vcif("c_Energy","LatinAmer","USA") = 88075.0234375 ;
vcif("c_Energy","LatinAmer","EU_28") = 24711.1015625 ;
vcif("c_Energy","LatinAmer","CHN") = 15261.435546875 ;
vcif("c_Energy","LatinAmer","LatinAmer") = 48499.9453125 ;
vcif("c_Energy","LatinAmer","ROW") = 31180.0546875 ;
vcif("c_Energy","ROW","USA") = 247676.671875 ;
vcif("c_Energy","ROW","EU_28") = 572545.9375 ;
vcif("c_Energy","ROW","CHN") = 269970.09375 ;
vcif("c_Energy","ROW","LatinAmer") = 33342.12890625 ;
vcif("c_Energy","ROW","ROW") = 1091489.625 ;
vcif("c_Manuf","USA","USA") = 1.89999991562217E-5 ;
vcif("c_Manuf","USA","EU_28") = 216482.265625 ;
vcif("c_Manuf","USA","CHN") = 117586.125 ;
vcif("c_Manuf","USA","LatinAmer") = 264092.4375 ;
vcif("c_Manuf","USA","ROW") = 548358.375 ;
vcif("c_Manuf","EU_28","USA") = 333532.15625 ;
vcif("c_Manuf","EU_28","EU_28") = 2692590 ;
vcif("c_Manuf","EU_28","CHN") = 234010.5625 ;
vcif("c_Manuf","EU_28","LatinAmer") = 137758.25 ;
vcif("c_Manuf","EU_28","ROW") = 1179408 ;
vcif("c_Manuf","CHN","USA") = 448807.4375 ;
vcif("c_Manuf","CHN","EU_28") = 424279.90625 ;
vcif("c_Manuf","CHN","CHN") = 1.89999991562217E-5 ;
vcif("c_Manuf","CHN","LatinAmer") = 206155.328125 ;
vcif("c_Manuf","CHN","ROW") = 1226311.625 ;
vcif("c_Manuf","LatinAmer","USA") = 279964.375 ;
vcif("c_Manuf","LatinAmer","EU_28") = 58200.1875 ;
vcif("c_Manuf","LatinAmer","CHN") = 63407.81640625 ;
vcif("c_Manuf","LatinAmer","LatinAmer") = 121437.9140625 ;
vcif("c_Manuf","LatinAmer","ROW") = 125948.1875 ;
vcif("c_Manuf","ROW","USA") = 652317.375 ;
vcif("c_Manuf","ROW","EU_28") = 760004 ;
vcif("c_Manuf","ROW","CHN") = 932334.1875 ;
vcif("c_Manuf","ROW","LatinAmer") = 173058.78125 ;
vcif("c_Manuf","ROW","ROW") = 1891819.375 ;
vcif("c_Svces","USA","USA") = 1.80000006366754E-5 ;
vcif("c_Svces","USA","EU_28") = 220246.625 ;
vcif("c_Svces","USA","CHN") = 37329.23828125 ;
vcif("c_Svces","USA","LatinAmer") = 32036.29296875 ;
vcif("c_Svces","USA","ROW") = 221354.046875 ;
vcif("c_Svces","EU_28","USA") = 177800.328125 ;
vcif("c_Svces","EU_28","EU_28") = 725869.1875 ;
vcif("c_Svces","EU_28","CHN") = 109730.6484375 ;
vcif("c_Svces","EU_28","LatinAmer") = 77714.0390625 ;
vcif("c_Svces","EU_28","ROW") = 516688.53125 ;
vcif("c_Svces","CHN","USA") = 18553.939453125 ;
vcif("c_Svces","CHN","EU_28") = 56274.5625 ;
vcif("c_Svces","CHN","CHN") = 1.80000006366754E-5 ;
vcif("c_Svces","CHN","LatinAmer") = 6373.3251953125 ;
vcif("c_Svces","CHN","ROW") = 65746.6875 ;
vcif("c_Svces","LatinAmer","USA") = 20691.724609375 ;
vcif("c_Svces","LatinAmer","EU_28") = 50957.7890625 ;
vcif("c_Svces","LatinAmer","CHN") = 11245.1025390625 ;
vcif("c_Svces","LatinAmer","LatinAmer") = 6472.8994140625 ;
vcif("c_Svces","LatinAmer","ROW") = 54405.11328125 ;
vcif("c_Svces","ROW","USA") = 186039 ;
vcif("c_Svces","ROW","EU_28") = 475846.53125 ;
vcif("c_Svces","ROW","CHN") = 142197.84375 ;
vcif("c_Svces","ROW","LatinAmer") = 61534.37109375 ;
vcif("c_Svces","ROW","ROW") = 439611.40625 ;
parameter vmsb(*,*,*) ;
vmsb("c_Agri","USA","USA") = 1.40000001920271E-5 ;
vmsb("c_Agri","USA","EU_28") = 7586.44921875 ;
vmsb("c_Agri","USA","CHN") = 24804.6875 ;
vmsb("c_Agri","USA","LatinAmer") = 15767.740234375 ;
vmsb("c_Agri","USA","ROW") = 44083.09765625 ;
vmsb("c_Agri","EU_28","USA") = 2014.14123535156 ;
vmsb("c_Agri","EU_28","EU_28") = 112050.2734375 ;
vmsb("c_Agri","EU_28","CHN") = 4533.6083984375 ;
vmsb("c_Agri","EU_28","LatinAmer") = 1212.93188476562 ;
vmsb("c_Agri","EU_28","ROW") = 33625.328125 ;
vmsb("c_Agri","CHN","USA") = 1505.20043945312 ;
vmsb("c_Agri","CHN","EU_28") = 3639.80249023438 ;
vmsb("c_Agri","CHN","CHN") = 1.40000001920271E-5 ;
vmsb("c_Agri","CHN","LatinAmer") = 589.253234863281 ;
vmsb("c_Agri","CHN","ROW") = 19110.4375 ;
vmsb("c_Agri","LatinAmer","USA") = 24609.64453125 ;
vmsb("c_Agri","LatinAmer","EU_28") = 21442.369140625 ;
vmsb("c_Agri","LatinAmer","CHN") = 27178.8828125 ;
vmsb("c_Agri","LatinAmer","LatinAmer") = 11128.3984375 ;
vmsb("c_Agri","LatinAmer","ROW") = 33955.328125 ;
vmsb("c_Agri","ROW","USA") = 16765.345703125 ;
vmsb("c_Agri","ROW","EU_28") = 41112.625 ;
vmsb("c_Agri","ROW","CHN") = 36552.8984375 ;
vmsb("c_Agri","ROW","LatinAmer") = 5188.32275390625 ;
vmsb("c_Agri","ROW","ROW") = 120933.15625 ;
vmsb("c_Food","USA","USA") = 7.99999997980194E-6 ;
vmsb("c_Food","USA","EU_28") = 8529.837890625 ;
vmsb("c_Food","USA","CHN") = 6557.82275390625 ;
vmsb("c_Food","USA","LatinAmer") = 23014.4140625 ;
vmsb("c_Food","USA","ROW") = 52600.44140625 ;
vmsb("c_Food","EU_28","USA") = 21867.482421875 ;
vmsb("c_Food","EU_28","EU_28") = 307134 ;
vmsb("c_Food","EU_28","CHN") = 9659.1455078125 ;
vmsb("c_Food","EU_28","LatinAmer") = 8725.1953125 ;
vmsb("c_Food","EU_28","ROW") = 105171.1875 ;
vmsb("c_Food","CHN","USA") = 6347.08740234375 ;
vmsb("c_Food","CHN","EU_28") = 7099.08740234375 ;
vmsb("c_Food","CHN","CHN") = 7.99999997980194E-6 ;
vmsb("c_Food","CHN","LatinAmer") = 1952.66931152344 ;
vmsb("c_Food","CHN","ROW") = 34326.1796875 ;
vmsb("c_Food","LatinAmer","USA") = 22585.150390625 ;
vmsb("c_Food","LatinAmer","EU_28") = 27778.630859375 ;
vmsb("c_Food","LatinAmer","CHN") = 7188.98583984375 ;
vmsb("c_Food","LatinAmer","LatinAmer") = 30738.32421875 ;
vmsb("c_Food","LatinAmer","ROW") = 58158.56640625 ;
vmsb("c_Food","ROW","USA") = 46812.9453125 ;
vmsb("c_Food","ROW","EU_28") = 59227.64453125 ;
vmsb("c_Food","ROW","CHN") = 29695.767578125 ;
vmsb("c_Food","ROW","LatinAmer") = 7151.14111328125 ;
vmsb("c_Food","ROW","ROW") = 230608 ;
vmsb("c_Energy","USA","USA") = 6.00000021222513E-6 ;
vmsb("c_Energy","USA","EU_28") = 35046.9765625 ;
vmsb("c_Energy","USA","CHN") = 3134.26196289062 ;
vmsb("c_Energy","USA","LatinAmer") = 79715.75 ;
vmsb("c_Energy","USA","ROW") = 63126.75 ;
vmsb("c_Energy","EU_28","USA") = 13077.244140625 ;
vmsb("c_Energy","EU_28","EU_28") = 159004.109375 ;
vmsb("c_Energy","EU_28","CHN") = 1345.90698242188 ;
vmsb("c_Energy","EU_28","LatinAmer") = 4902.41796875 ;
vmsb("c_Energy","EU_28","ROW") = 62636.2734375 ;
vmsb("c_Energy","CHN","USA") = 817.528930664062 ;
vmsb("c_Energy","CHN","EU_28") = 2803.14135742188 ;
vmsb("c_Energy","CHN","CHN") = 6.00000021222513E-6 ;
vmsb("c_Energy","CHN","LatinAmer") = 2975.04736328125 ;
vmsb("c_Energy","CHN","ROW") = 36928.0625 ;
vmsb("c_Energy","LatinAmer","USA") = 88133.421875 ;
vmsb("c_Energy","LatinAmer","EU_28") = 24736.904296875 ;
vmsb("c_Energy","LatinAmer","CHN") = 15439.134765625 ;
vmsb("c_Energy","LatinAmer","LatinAmer") = 48858.94921875 ;
vmsb("c_Energy","LatinAmer","ROW") = 31390.69921875 ;
vmsb("c_Energy","ROW","USA") = 247893.625 ;
vmsb("c_Energy","ROW","EU_28") = 573914.3125 ;
vmsb("c_Energy","ROW","CHN") = 270992.46875 ;
vmsb("c_Energy","ROW","LatinAmer") = 33420.15625 ;
vmsb("c_Energy","ROW","ROW") = 1103366.375 ;
vmsb("c_Manuf","USA","USA") = 1.89999991562217E-5 ;
vmsb("c_Manuf","USA","EU_28") = 220698.4375 ;
vmsb("c_Manuf","USA","CHN") = 124764.984375 ;
vmsb("c_Manuf","USA","LatinAmer") = 270493.09375 ;
vmsb("c_Manuf","USA","ROW") = 557246.75 ;
vmsb("c_Manuf","EU_28","USA") = 337606.8125 ;
vmsb("c_Manuf","EU_28","EU_28") = 2692590 ;
vmsb("c_Manuf","EU_28","CHN") = 254148.84375 ;
vmsb("c_Manuf","EU_28","LatinAmer") = 145967.703125 ;
vmsb("c_Manuf","EU_28","ROW") = 1217299.75 ;
vmsb("c_Manuf","CHN","USA") = 461464.96875 ;
vmsb("c_Manuf","CHN","EU_28") = 439451.09375 ;
vmsb("c_Manuf","CHN","CHN") = 1.89999991562217E-5 ;
vmsb("c_Manuf","CHN","LatinAmer") = 219865.75 ;
vmsb("c_Manuf","CHN","ROW") = 1285270.875 ;
vmsb("c_Manuf","LatinAmer","USA") = 280164.21875 ;
vmsb("c_Manuf","LatinAmer","EU_28") = 58654.0234375 ;
vmsb("c_Manuf","LatinAmer","CHN") = 64453.5 ;
vmsb("c_Manuf","LatinAmer","LatinAmer") = 123207.0703125 ;
vmsb("c_Manuf","LatinAmer","ROW") = 128051.46875 ;
vmsb("c_Manuf","ROW","USA") = 661437.9375 ;
vmsb("c_Manuf","ROW","EU_28") = 769066.9375 ;
vmsb("c_Manuf","ROW","CHN") = 960407 ;
vmsb("c_Manuf","ROW","LatinAmer") = 183594.734375 ;
vmsb("c_Manuf","ROW","ROW") = 1954930.125 ;
vmsb("c_Svces","USA","USA") = 1.80000006366754E-5 ;
vmsb("c_Svces","USA","EU_28") = 220246.625 ;
vmsb("c_Svces","USA","CHN") = 37329.23828125 ;
vmsb("c_Svces","USA","LatinAmer") = 32036.29296875 ;
vmsb("c_Svces","USA","ROW") = 221354.046875 ;
vmsb("c_Svces","EU_28","USA") = 177800.328125 ;
vmsb("c_Svces","EU_28","EU_28") = 725869.1875 ;
vmsb("c_Svces","EU_28","CHN") = 109730.6484375 ;
vmsb("c_Svces","EU_28","LatinAmer") = 77714.0390625 ;
vmsb("c_Svces","EU_28","ROW") = 516688.53125 ;
vmsb("c_Svces","CHN","USA") = 18553.939453125 ;
vmsb("c_Svces","CHN","EU_28") = 56274.5625 ;
vmsb("c_Svces","CHN","CHN") = 1.80000006366754E-5 ;
vmsb("c_Svces","CHN","LatinAmer") = 6373.3251953125 ;
vmsb("c_Svces","CHN","ROW") = 65746.6875 ;
vmsb("c_Svces","LatinAmer","USA") = 20691.724609375 ;
vmsb("c_Svces","LatinAmer","EU_28") = 50957.7890625 ;
vmsb("c_Svces","LatinAmer","CHN") = 11245.1025390625 ;
vmsb("c_Svces","LatinAmer","LatinAmer") = 6472.8994140625 ;
vmsb("c_Svces","LatinAmer","ROW") = 54405.11328125 ;
vmsb("c_Svces","ROW","USA") = 186039 ;
vmsb("c_Svces","ROW","EU_28") = 475846.53125 ;
vmsb("c_Svces","ROW","CHN") = 142197.84375 ;
vmsb("c_Svces","ROW","LatinAmer") = 61534.37109375 ;
vmsb("c_Svces","ROW","ROW") = 439611.40625 ;
parameter vtwr(*,*,*,*) ;
vtwr("c_Svces","c_Agri","USA","EU_28") = 404.201904296875 ;
vtwr("c_Svces","c_Agri","USA","CHN") = 1868.23937988281 ;
vtwr("c_Svces","c_Agri","USA","LatinAmer") = 901.982788085938 ;
vtwr("c_Svces","c_Agri","USA","ROW") = 2968.89697265625 ;
vtwr("c_Svces","c_Agri","EU_28","USA") = 161.403747558594 ;
vtwr("c_Svces","c_Agri","EU_28","EU_28") = 10323.05859375 ;
vtwr("c_Svces","c_Agri","EU_28","CHN") = 238.992111206055 ;
vtwr("c_Svces","c_Agri","EU_28","LatinAmer") = 103.034271240234 ;
vtwr("c_Svces","c_Agri","EU_28","ROW") = 3706.61669921875 ;
vtwr("c_Svces","c_Agri","CHN","USA") = 89.5807418823242 ;
vtwr("c_Svces","c_Agri","CHN","EU_28") = 156.287185668945 ;
vtwr("c_Svces","c_Agri","CHN","LatinAmer") = 34.7106056213379 ;
vtwr("c_Svces","c_Agri","CHN","ROW") = 2041.21911621094 ;
vtwr("c_Svces","c_Agri","LatinAmer","USA") = 1943.64624023438 ;
vtwr("c_Svces","c_Agri","LatinAmer","EU_28") = 1872.26745605469 ;
vtwr("c_Svces","c_Agri","LatinAmer","CHN") = 2156.81079101562 ;
vtwr("c_Svces","c_Agri","LatinAmer","LatinAmer") = 1673.14270019531 ;
vtwr("c_Svces","c_Agri","LatinAmer","ROW") = 2654.19506835938 ;
vtwr("c_Svces","c_Agri","ROW","USA") = 590.819396972656 ;
vtwr("c_Svces","c_Agri","ROW","EU_28") = 3397.15307617188 ;
vtwr("c_Svces","c_Agri","ROW","CHN") = 3412.04052734375 ;
vtwr("c_Svces","c_Agri","ROW","LatinAmer") = 312.688171386719 ;
vtwr("c_Svces","c_Agri","ROW","ROW") = 11800.7041015625 ;
vtwr("c_Svces","c_Food","USA","EU_28") = 388.928833007812 ;
vtwr("c_Svces","c_Food","USA","CHN") = 336.975463867188 ;
vtwr("c_Svces","c_Food","USA","LatinAmer") = 762.430114746094 ;
vtwr("c_Svces","c_Food","USA","ROW") = 1903.66784667969 ;
vtwr("c_Svces","c_Food","EU_28","USA") = 1092.73510742188 ;
vtwr("c_Svces","c_Food","EU_28","EU_28") = 10254.955078125 ;
vtwr("c_Svces","c_Food","EU_28","CHN") = 391.291473388672 ;
vtwr("c_Svces","c_Food","EU_28","LatinAmer") = 413.162994384766 ;
vtwr("c_Svces","c_Food","EU_28","ROW") = 4527.50830078125 ;
vtwr("c_Svces","c_Food","CHN","USA") = 367.460205078125 ;
vtwr("c_Svces","c_Food","CHN","EU_28") = 315.171264648438 ;
vtwr("c_Svces","c_Food","CHN","LatinAmer") = 90.9346160888672 ;
vtwr("c_Svces","c_Food","CHN","ROW") = 1781.01293945312 ;
vtwr("c_Svces","c_Food","LatinAmer","USA") = 828.1181640625 ;
vtwr("c_Svces","c_Food","LatinAmer","EU_28") = 1350.94445800781 ;
vtwr("c_Svces","c_Food","LatinAmer","CHN") = 310.312286376953 ;
vtwr("c_Svces","c_Food","LatinAmer","LatinAmer") = 1714.62585449219 ;
vtwr("c_Svces","c_Food","LatinAmer","ROW") = 2579.029296875 ;
vtwr("c_Svces","c_Food","ROW","USA") = 1637.14306640625 ;
vtwr("c_Svces","c_Food","ROW","EU_28") = 2528.90795898438 ;
vtwr("c_Svces","c_Food","ROW","CHN") = 1462.15417480469 ;
vtwr("c_Svces","c_Food","ROW","LatinAmer") = 277.214813232422 ;
vtwr("c_Svces","c_Food","ROW","ROW") = 11300.9345703125 ;
vtwr("c_Svces","c_Energy","USA","EU_28") = 1466.95593261719 ;
vtwr("c_Svces","c_Energy","USA","CHN") = 161.26496887207 ;
vtwr("c_Svces","c_Energy","USA","LatinAmer") = 4002.40942382812 ;
vtwr("c_Svces","c_Energy","USA","ROW") = 3215.34790039062 ;
vtwr("c_Svces","c_Energy","EU_28","USA") = 454.679290771484 ;
vtwr("c_Svces","c_Energy","EU_28","EU_28") = 5205.2822265625 ;
vtwr("c_Svces","c_Energy","EU_28","CHN") = 30.7991161346436 ;
vtwr("c_Svces","c_Energy","EU_28","LatinAmer") = 114.078399658203 ;
vtwr("c_Svces","c_Energy","EU_28","ROW") = 2063.61743164062 ;
vtwr("c_Svces","c_Energy","CHN","USA") = 29.1677074432373 ;
vtwr("c_Svces","c_Energy","CHN","EU_28") = 153.143859863281 ;
vtwr("c_Svces","c_Energy","CHN","LatinAmer") = 142.736343383789 ;
vtwr("c_Svces","c_Energy","CHN","ROW") = 1796.14501953125 ;
vtwr("c_Svces","c_Energy","LatinAmer","USA") = 3397.22119140625 ;
vtwr("c_Svces","c_Energy","LatinAmer","EU_28") = 1120.126953125 ;
vtwr("c_Svces","c_Energy","LatinAmer","CHN") = 566.361511230469 ;
vtwr("c_Svces","c_Energy","LatinAmer","LatinAmer") = 1937.05810546875 ;
vtwr("c_Svces","c_Energy","LatinAmer","ROW") = 1173.2275390625 ;
vtwr("c_Svces","c_Energy","ROW","USA") = 11724.03515625 ;
vtwr("c_Svces","c_Energy","ROW","EU_28") = 24066.3828125 ;
vtwr("c_Svces","c_Energy","ROW","CHN") = 12352.2314453125 ;
vtwr("c_Svces","c_Energy","ROW","LatinAmer") = 1332.24438476562 ;
vtwr("c_Svces","c_Energy","ROW","ROW") = 46314.41015625 ;
vtwr("c_Svces","c_Manuf","USA","EU_28") = 5372.419921875 ;
vtwr("c_Svces","c_Manuf","USA","CHN") = 3441.30029296875 ;
vtwr("c_Svces","c_Manuf","USA","LatinAmer") = 5492.11328125 ;
vtwr("c_Svces","c_Manuf","USA","ROW") = 11025.9892578125 ;
vtwr("c_Svces","c_Manuf","EU_28","USA") = 8853.1904296875 ;
vtwr("c_Svces","c_Manuf","EU_28","EU_28") = 60732.97265625 ;
vtwr("c_Svces","c_Manuf","EU_28","CHN") = 6958.580078125 ;
vtwr("c_Svces","c_Manuf","EU_28","LatinAmer") = 4729.73828125 ;
vtwr("c_Svces","c_Manuf","EU_28","ROW") = 35326.40625 ;
vtwr("c_Svces","c_Manuf","CHN","USA") = 15988.9951171875 ;
vtwr("c_Svces","c_Manuf","CHN","EU_28") = 14780.7138671875 ;
vtwr("c_Svces","c_Manuf","CHN","LatinAmer") = 6966.47314453125 ;
vtwr("c_Svces","c_Manuf","CHN","ROW") = 46154.75 ;
vtwr("c_Svces","c_Manuf","LatinAmer","USA") = 3772.43286132812 ;
vtwr("c_Svces","c_Manuf","LatinAmer","EU_28") = 2723.888671875 ;
vtwr("c_Svces","c_Manuf","LatinAmer","CHN") = 4344.55322265625 ;
vtwr("c_Svces","c_Manuf","LatinAmer","LatinAmer") = 5604.08984375 ;
vtwr("c_Svces","c_Manuf","LatinAmer","ROW") = 5122.28369140625 ;
vtwr("c_Svces","c_Manuf","ROW","USA") = 16380.611328125 ;
vtwr("c_Svces","c_Manuf","ROW","EU_28") = 23219.462890625 ;
vtwr("c_Svces","c_Manuf","ROW","CHN") = 34346.89453125 ;
vtwr("c_Svces","c_Manuf","ROW","LatinAmer") = 5730.13671875 ;
vtwr("c_Svces","c_Manuf","ROW","ROW") = 70945.3515625 ;
parameter save(*) ;
save("USA") = 635141 ;
save("EU_28") = 1197948.875 ;
save("CHN") = 3379357.5 ;
save("LatinAmer") = 475398.8125 ;
save("ROW") = 3504858.5 ;
parameter vdep(*) ;
vdep("USA") = 2153940 ;
vdep("EU_28") = 2540275.75 ;
vdep("CHN") = 1631747.375 ;
vdep("LatinAmer") = 735610.0625 ;
vdep("ROW") = 3193865.25 ;
parameter vkb(*) ;
vkb("USA") = 53848504 ;
vkb("EU_28") = 63506900 ;
vkb("CHN") = 40793684 ;
vkb("LatinAmer") = 18390252 ;
vkb("ROW") = 79846632 ;
parameter pop0(*) ;
pop0("USA") = 318.907409667969 ;
pop0("EU_28") = 507.420837402344 ;
pop0("CHN") = 1364.27001953125 ;
pop0("LatinAmer") = 626.346374511719 ;
pop0("ROW") = 4431.345703125 ;
parameter esubva(*,*) ;
esubva("a_Agri","USA") = 0.243030950427055 ;
esubva("a_Agri","EU_28") = 0.243030950427055 ;
esubva("a_Agri","CHN") = 0.243030950427055 ;
esubva("a_Agri","LatinAmer") = 0.243030950427055 ;
esubva("a_Agri","ROW") = 0.243030950427055 ;
esubva("a_Food","USA") = 1.12000012397766 ;
esubva("a_Food","EU_28") = 1.12000012397766 ;
esubva("a_Food","CHN") = 1.12000012397766 ;
esubva("a_Food","LatinAmer") = 1.12000012397766 ;
esubva("a_Food","ROW") = 1.12000012397766 ;
esubva("a_Energy","USA") = 0.57475757598877 ;
esubva("a_Energy","EU_28") = 0.57475757598877 ;
esubva("a_Energy","CHN") = 0.57475757598877 ;
esubva("a_Energy","LatinAmer") = 0.57475757598877 ;
esubva("a_Energy","ROW") = 0.57475757598877 ;
esubva("a_Manuf","USA") = 1.21272158622742 ;
esubva("a_Manuf","EU_28") = 1.21272158622742 ;
esubva("a_Manuf","CHN") = 1.21272158622742 ;
esubva("a_Manuf","LatinAmer") = 1.21272158622742 ;
esubva("a_Manuf","ROW") = 1.21272158622742 ;
esubva("a_Svces","USA") = 1.37506186962128 ;
esubva("a_Svces","EU_28") = 1.37506186962128 ;
esubva("a_Svces","CHN") = 1.37506186962128 ;
esubva("a_Svces","LatinAmer") = 1.37506186962128 ;
esubva("a_Svces","ROW") = 1.37506186962128 ;
parameter etraq(*,*) ;
etraq("a_Agri","USA") = -9.99999997475243E-7 ;
etraq("a_Agri","EU_28") = -9.99999997475243E-7 ;
etraq("a_Agri","CHN") = -9.99999997475243E-7 ;
etraq("a_Agri","LatinAmer") = -9.99999997475243E-7 ;
etraq("a_Agri","ROW") = -9.99999997475243E-7 ;
etraq("a_Food","USA") = -9.99999997475243E-7 ;
etraq("a_Food","EU_28") = -9.99999997475243E-7 ;
etraq("a_Food","CHN") = -9.99999997475243E-7 ;
etraq("a_Food","LatinAmer") = -9.99999997475243E-7 ;
etraq("a_Food","ROW") = -9.99999997475243E-7 ;
etraq("a_Energy","USA") = -9.99999997475243E-7 ;
etraq("a_Energy","EU_28") = -9.99999997475243E-7 ;
etraq("a_Energy","CHN") = -9.99999997475243E-7 ;
etraq("a_Energy","LatinAmer") = -9.99999997475243E-7 ;
etraq("a_Energy","ROW") = -9.99999997475243E-7 ;
etraq("a_Manuf","USA") = -9.99999997475243E-7 ;
etraq("a_Manuf","EU_28") = -9.99999997475243E-7 ;
etraq("a_Manuf","CHN") = -9.99999997475243E-7 ;
etraq("a_Manuf","LatinAmer") = -9.99999997475243E-7 ;
etraq("a_Manuf","ROW") = -9.99999997475243E-7 ;
etraq("a_Svces","USA") = -9.99999997475243E-7 ;
etraq("a_Svces","EU_28") = -9.99999997475243E-7 ;
etraq("a_Svces","CHN") = -9.99999997475243E-7 ;
etraq("a_Svces","LatinAmer") = -9.99999997475243E-7 ;
etraq("a_Svces","ROW") = -9.99999997475243E-7 ;
parameter esubd(*,*) ;
esubd("c_Agri","USA") = 2.41495132446289 ;
esubd("c_Agri","EU_28") = 2.41495132446289 ;
esubd("c_Agri","CHN") = 2.41495132446289 ;
esubd("c_Agri","LatinAmer") = 2.41495132446289 ;
esubd("c_Agri","ROW") = 2.41495132446289 ;
esubd("c_Food","USA") = 2.48213028907776 ;
esubd("c_Food","EU_28") = 2.48213028907776 ;
esubd("c_Food","CHN") = 2.48213028907776 ;
esubd("c_Food","LatinAmer") = 2.48213028907776 ;
esubd("c_Food","ROW") = 2.48213028907776 ;
esubd("c_Energy","USA") = 3.87314772605896 ;
esubd("c_Energy","EU_28") = 3.87314772605896 ;
esubd("c_Energy","CHN") = 3.87314772605896 ;
esubd("c_Energy","LatinAmer") = 3.87314772605896 ;
esubd("c_Energy","ROW") = 3.87314772605896 ;
esubd("c_Manuf","USA") = 3.53461575508118 ;
esubd("c_Manuf","EU_28") = 3.53461575508118 ;
esubd("c_Manuf","CHN") = 3.53461575508118 ;
esubd("c_Manuf","LatinAmer") = 3.53461575508118 ;
esubd("c_Manuf","ROW") = 3.53461575508118 ;
esubd("c_Svces","USA") = 1.91368103027344 ;
esubd("c_Svces","EU_28") = 1.91368103027344 ;
esubd("c_Svces","CHN") = 1.91368103027344 ;
esubd("c_Svces","LatinAmer") = 1.91368103027344 ;
esubd("c_Svces","ROW") = 1.91368103027344 ;
parameter esubm(*,*) ;
esubm("c_Agri","USA") = 4.8073935508728 ;
esubm("c_Agri","EU_28") = 4.8073935508728 ;
esubm("c_Agri","CHN") = 4.8073935508728 ;
esubm("c_Agri","LatinAmer") = 4.8073935508728 ;
esubm("c_Agri","ROW") = 4.8073935508728 ;
esubm("c_Food","USA") = 4.9669017791748 ;
esubm("c_Food","EU_28") = 4.9669017791748 ;
esubm("c_Food","CHN") = 4.9669017791748 ;
esubm("c_Food","LatinAmer") = 4.9669017791748 ;
esubm("c_Food","ROW") = 4.9669017791748 ;
esubm("c_Energy","USA") = 11.0923280715942 ;
esubm("c_Energy","EU_28") = 11.0923280715942 ;
esubm("c_Energy","CHN") = 11.0923280715942 ;
esubm("c_Energy","LatinAmer") = 11.0923280715942 ;
esubm("c_Energy","ROW") = 11.0923280715942 ;
esubm("c_Manuf","USA") = 7.30202007293701 ;
esubm("c_Manuf","EU_28") = 7.30202007293701 ;
esubm("c_Manuf","CHN") = 7.30202007293701 ;
esubm("c_Manuf","LatinAmer") = 7.30202007293701 ;
esubm("c_Manuf","ROW") = 7.30202007293701 ;
esubm("c_Svces","USA") = 3.80360436439514 ;
esubm("c_Svces","EU_28") = 3.80360436439514 ;
esubm("c_Svces","CHN") = 3.80360436439514 ;
esubm("c_Svces","LatinAmer") = 3.80360436439514 ;
esubm("c_Svces","ROW") = 3.80360436439514 ;
parameter incpar(*,*) ;
incpar("c_Agri","USA") = 0.228443413972855 ;
incpar("c_Agri","EU_28") = 0.214982435107231 ;
incpar("c_Agri","CHN") = 0.359901815652847 ;
incpar("c_Agri","LatinAmer") = 0.318966656923294 ;
incpar("c_Agri","ROW") = 0.491977959871292 ;
incpar("c_Food","USA") = 0.463534116744995 ;
incpar("c_Food","EU_28") = 0.465817868709564 ;
incpar("c_Food","CHN") = 0.363267570734024 ;
incpar("c_Food","LatinAmer") = 0.442344605922699 ;
incpar("c_Food","ROW") = 0.506887793540955 ;
incpar("c_Energy","USA") = 0.925560355186462 ;
incpar("c_Energy","EU_28") = 0.985745191574097 ;
incpar("c_Energy","CHN") = 0.992083847522736 ;
incpar("c_Energy","LatinAmer") = 0.989890992641449 ;
incpar("c_Energy","ROW") = 0.995723962783813 ;
incpar("c_Manuf","USA") = 0.879258275032043 ;
incpar("c_Manuf","EU_28") = 0.897405385971069 ;
incpar("c_Manuf","CHN") = 0.852417409420013 ;
incpar("c_Manuf","LatinAmer") = 0.928052246570587 ;
incpar("c_Manuf","ROW") = 0.899799168109894 ;
incpar("c_Svces","USA") = 1.06653153896332 ;
incpar("c_Svces","EU_28") = 1.12109529972076 ;
incpar("c_Svces","CHN") = 1.38880395889282 ;
incpar("c_Svces","LatinAmer") = 1.18086469173431 ;
incpar("c_Svces","ROW") = 1.19292521476746 ;
parameter subpar(*,*) ;
subpar("c_Agri","USA") = 0.704878151416779 ;
subpar("c_Agri","EU_28") = 0.779769062995911 ;
subpar("c_Agri","CHN") = 0.752401053905487 ;
subpar("c_Agri","LatinAmer") = 0.796995282173157 ;
subpar("c_Agri","ROW") = 0.827260375022888 ;
subpar("c_Food","USA") = 0.227116093039513 ;
subpar("c_Food","EU_28") = 0.369979083538055 ;
subpar("c_Food","CHN") = 0.747729897499084 ;
subpar("c_Food","LatinAmer") = 0.68549644947052 ;
subpar("c_Food","ROW") = 0.633741199970245 ;
subpar("c_Energy","USA") = 0.124360524117947 ;
subpar("c_Energy","EU_28") = 0.214735597372055 ;
subpar("c_Energy","CHN") = 0.526404500007629 ;
subpar("c_Energy","LatinAmer") = 0.491313755512238 ;
subpar("c_Energy","ROW") = 0.442606121301651 ;
subpar("c_Manuf","USA") = 0.135634750127792 ;
subpar("c_Manuf","EU_28") = 0.228119611740112 ;
subpar("c_Manuf","CHN") = 0.571496844291687 ;
subpar("c_Manuf","LatinAmer") = 0.511655449867249 ;
subpar("c_Manuf","ROW") = 0.444102257490158 ;
subpar("c_Svces","USA") = 0.120267875492573 ;
subpar("c_Svces","EU_28") = 0.187432020902634 ;
subpar("c_Svces","CHN") = 0.459456413984299 ;
subpar("c_Svces","LatinAmer") = 0.442376971244812 ;
subpar("c_Svces","ROW") = 0.32139328122139 ;
parameter esubc(*,*) ;
parameter esubt(*,*) ;
parameter esubq(*,*) ;
parameter etrae(*,*) ;
etrae("Land","USA") = -1 ;
etrae("Land","EU_28") = -1 ;
etrae("Land","CHN") = -1 ;
etrae("Land","LatinAmer") = -1 ;
etrae("Land","ROW") = -1 ;
parameter esubg(*) ;
esubg("USA") = 1 ;
esubg("EU_28") = 1 ;
esubg("CHN") = 1 ;
esubg("LatinAmer") = 1 ;
esubg("ROW") = 1 ;
parameter rorFlex0(*) ;
rorFlex0("USA") = 10 ;
rorFlex0("EU_28") = 10 ;
rorFlex0("CHN") = 10 ;
rorFlex0("LatinAmer") = 10 ;
rorFlex0("ROW") = 10 ;
parameter esubi(*) ;
parameter esubs(*) ;
esubs("c_Svces") = 1 ;

parameter esubd(*,*) ;
esubd("c_Agri","USA") = 2.4149513244628906 ;
esubd("c_Food","USA") = 2.482130289077759 ;
esubd("c_Energy","USA") = 3.87314772605896 ;
esubd("c_Manuf","USA") = 3.5346157550811768 ;
esubd("c_Svces","USA") = 1.9136810302734375 ;
esubd("c_Agri","EU_28") = 2.4149513244628906 ;
esubd("c_Food","EU_28") = 2.482130289077759 ;
esubd("c_Energy","EU_28") = 3.87314772605896 ;
esubd("c_Manuf","EU_28") = 3.5346157550811768 ;
esubd("c_Svces","EU_28") = 1.9136810302734375 ;
esubd("c_Agri","CHN") = 2.4149513244628906 ;
esubd("c_Food","CHN") = 2.482130289077759 ;
esubd("c_Energy","CHN") = 3.87314772605896 ;
esubd("c_Manuf","CHN") = 3.5346157550811768 ;
esubd("c_Svces","CHN") = 1.9136810302734375 ;
esubd("c_Agri","LatinAmer") = 2.4149513244628906 ;
esubd("c_Food","LatinAmer") = 2.482130289077759 ;
esubd("c_Energy","LatinAmer") = 3.87314772605896 ;
esubd("c_Manuf","LatinAmer") = 3.5346157550811768 ;
esubd("c_Svces","LatinAmer") = 1.9136810302734375 ;
esubd("c_Agri","ROW") = 2.4149513244628906 ;
esubd("c_Food","ROW") = 2.482130289077759 ;
esubd("c_Energy","ROW") = 3.87314772605896 ;
esubd("c_Manuf","ROW") = 3.5346157550811768 ;
esubd("c_Svces","ROW") = 1.9136810302734375 ;
parameter esubm(*,*) ;
esubm("c_Agri","USA") = 4.807393550872803 ;
esubm("c_Food","USA") = 4.966901779174805 ;
esubm("c_Energy","USA") = 11.092328071594238 ;
esubm("c_Manuf","USA") = 7.302020072937012 ;
esubm("c_Svces","USA") = 3.8036043643951416 ;
esubm("c_Agri","EU_28") = 4.807393550872803 ;
esubm("c_Food","EU_28") = 4.966901779174805 ;
esubm("c_Energy","EU_28") = 11.092328071594238 ;
esubm("c_Manuf","EU_28") = 7.302020072937012 ;
esubm("c_Svces","EU_28") = 3.8036043643951416 ;
esubm("c_Agri","CHN") = 4.807393550872803 ;
esubm("c_Food","CHN") = 4.966901779174805 ;
esubm("c_Energy","CHN") = 11.092328071594238 ;
esubm("c_Manuf","CHN") = 7.302020072937012 ;
esubm("c_Svces","CHN") = 3.8036043643951416 ;
esubm("c_Agri","LatinAmer") = 4.807393550872803 ;
esubm("c_Food","LatinAmer") = 4.966901779174805 ;
esubm("c_Energy","LatinAmer") = 11.092328071594238 ;
esubm("c_Manuf","LatinAmer") = 7.302020072937012 ;
esubm("c_Svces","LatinAmer") = 3.8036043643951416 ;
esubm("c_Agri","ROW") = 4.807393550872803 ;
esubm("c_Food","ROW") = 4.966901779174805 ;
esubm("c_Energy","ROW") = 11.092328071594238 ;
esubm("c_Manuf","ROW") = 7.302020072937012 ;
esubm("c_Svces","ROW") = 3.8036043643951416 ;
parameter esubt(*,*) ;
parameter esubc(*,*) ;
parameter esubva(*,*) ;
esubva("a_Agri","USA") = 0.24303095042705536 ;
esubva("a_Food","USA") = 1.1200001239776611 ;
esubva("a_Energy","USA") = 0.5747575759887695 ;
esubva("a_Manuf","USA") = 1.212721586227417 ;
esubva("a_Svces","USA") = 1.3750618696212769 ;
esubva("a_Agri","EU_28") = 0.24303095042705536 ;
esubva("a_Food","EU_28") = 1.1200001239776611 ;
esubva("a_Energy","EU_28") = 0.5747575759887695 ;
esubva("a_Manuf","EU_28") = 1.212721586227417 ;
esubva("a_Svces","EU_28") = 1.3750618696212769 ;
esubva("a_Agri","CHN") = 0.24303095042705536 ;
esubva("a_Food","CHN") = 1.1200001239776611 ;
esubva("a_Energy","CHN") = 0.5747575759887695 ;
esubva("a_Manuf","CHN") = 1.212721586227417 ;
esubva("a_Svces","CHN") = 1.3750618696212769 ;
esubva("a_Agri","LatinAmer") = 0.24303095042705536 ;
esubva("a_Food","LatinAmer") = 1.1200001239776611 ;
esubva("a_Energy","LatinAmer") = 0.5747575759887695 ;
esubva("a_Manuf","LatinAmer") = 1.212721586227417 ;
esubva("a_Svces","LatinAmer") = 1.3750618696212769 ;
esubva("a_Agri","ROW") = 0.24303095042705536 ;
esubva("a_Food","ROW") = 1.1200001239776611 ;
esubva("a_Energy","ROW") = 0.5747575759887695 ;
esubva("a_Manuf","ROW") = 1.212721586227417 ;
esubva("a_Svces","ROW") = 1.3750618696212769 ;
parameter esubq(*,*) ;
parameter esubg(*) ;
esubg("USA") = 1.0 ;
esubg("EU_28") = 1.0 ;
esubg("CHN") = 1.0 ;
esubg("LatinAmer") = 1.0 ;
esubg("ROW") = 1.0 ;
parameter esubi(*) ;
parameter esubs(*) ;
esubs("c_Svces") = 1.0 ;
parameter etraq(*,*) ;
etraq("a_Agri","USA") = -9.999999974752427e-07 ;
etraq("a_Food","USA") = -9.999999974752427e-07 ;
etraq("a_Energy","USA") = -9.999999974752427e-07 ;
etraq("a_Manuf","USA") = -9.999999974752427e-07 ;
etraq("a_Svces","USA") = -9.999999974752427e-07 ;
etraq("a_Agri","EU_28") = -9.999999974752427e-07 ;
etraq("a_Food","EU_28") = -9.999999974752427e-07 ;
etraq("a_Energy","EU_28") = -9.999999974752427e-07 ;
etraq("a_Manuf","EU_28") = -9.999999974752427e-07 ;
etraq("a_Svces","EU_28") = -9.999999974752427e-07 ;
etraq("a_Agri","CHN") = -9.999999974752427e-07 ;
etraq("a_Food","CHN") = -9.999999974752427e-07 ;
etraq("a_Energy","CHN") = -9.999999974752427e-07 ;
etraq("a_Manuf","CHN") = -9.999999974752427e-07 ;
etraq("a_Svces","CHN") = -9.999999974752427e-07 ;
etraq("a_Agri","LatinAmer") = -9.999999974752427e-07 ;
etraq("a_Food","LatinAmer") = -9.999999974752427e-07 ;
etraq("a_Energy","LatinAmer") = -9.999999974752427e-07 ;
etraq("a_Manuf","LatinAmer") = -9.999999974752427e-07 ;
etraq("a_Svces","LatinAmer") = -9.999999974752427e-07 ;
etraq("a_Agri","ROW") = -9.999999974752427e-07 ;
etraq("a_Food","ROW") = -9.999999974752427e-07 ;
etraq("a_Energy","ROW") = -9.999999974752427e-07 ;
etraq("a_Manuf","ROW") = -9.999999974752427e-07 ;
etraq("a_Svces","ROW") = -9.999999974752427e-07 ;
parameter etrae(*,*) ;
etrae("Land","USA") = -1.0 ;
etrae("Land","EU_28") = -1.0 ;
etrae("Land","CHN") = -1.0 ;
etrae("Land","LatinAmer") = -1.0 ;
etrae("Land","ROW") = -1.0 ;
parameter incpar(*,*) ;
incpar("c_Agri","USA") = 0.22844341397285461 ;
incpar("c_Food","USA") = 0.4635341167449951 ;
incpar("c_Energy","USA") = 0.9255603551864624 ;
incpar("c_Manuf","USA") = 0.8792582750320435 ;
incpar("c_Svces","USA") = 1.0665315389633179 ;
incpar("c_Agri","EU_28") = 0.21498243510723114 ;
incpar("c_Food","EU_28") = 0.4658178687095642 ;
incpar("c_Energy","EU_28") = 0.9857451915740967 ;
incpar("c_Manuf","EU_28") = 0.8974053859710693 ;
incpar("c_Svces","EU_28") = 1.1210952997207642 ;
incpar("c_Agri","CHN") = 0.3599018156528473 ;
incpar("c_Food","CHN") = 0.36326757073402405 ;
incpar("c_Energy","CHN") = 0.9920838475227356 ;
incpar("c_Manuf","CHN") = 0.8524174094200134 ;
incpar("c_Svces","CHN") = 1.3888039588928223 ;
incpar("c_Agri","LatinAmer") = 0.31896665692329407 ;
incpar("c_Food","LatinAmer") = 0.442344605922699 ;
incpar("c_Energy","LatinAmer") = 0.989890992641449 ;
incpar("c_Manuf","LatinAmer") = 0.9280522465705872 ;
incpar("c_Svces","LatinAmer") = 1.180864691734314 ;
incpar("c_Agri","ROW") = 0.4919779598712921 ;
incpar("c_Food","ROW") = 0.5068877935409546 ;
incpar("c_Energy","ROW") = 0.9957239627838135 ;
incpar("c_Manuf","ROW") = 0.8997991681098938 ;
incpar("c_Svces","ROW") = 1.192925214767456 ;
parameter subpar(*,*) ;
subpar("c_Agri","USA") = 0.7048781514167786 ;
subpar("c_Food","USA") = 0.22711609303951263 ;
subpar("c_Energy","USA") = 0.12436052411794662 ;
subpar("c_Manuf","USA") = 0.13563475012779236 ;
subpar("c_Svces","USA") = 0.12026787549257278 ;
subpar("c_Agri","EU_28") = 0.7797690629959106 ;
subpar("c_Food","EU_28") = 0.3699790835380554 ;
subpar("c_Energy","EU_28") = 0.21473559737205505 ;
subpar("c_Manuf","EU_28") = 0.2281196117401123 ;
subpar("c_Svces","EU_28") = 0.18743202090263367 ;
subpar("c_Agri","CHN") = 0.7524010539054871 ;
subpar("c_Food","CHN") = 0.7477298974990845 ;
subpar("c_Energy","CHN") = 0.5264045000076294 ;
subpar("c_Manuf","CHN") = 0.571496844291687 ;
subpar("c_Svces","CHN") = 0.4594564139842987 ;
subpar("c_Agri","LatinAmer") = 0.7969952821731567 ;
subpar("c_Food","LatinAmer") = 0.68549644947052 ;
subpar("c_Energy","LatinAmer") = 0.49131375551223755 ;
subpar("c_Manuf","LatinAmer") = 0.5116554498672485 ;
subpar("c_Svces","LatinAmer") = 0.442376971244812 ;
subpar("c_Agri","ROW") = 0.8272603750228882 ;
subpar("c_Food","ROW") = 0.6337411999702454 ;
subpar("c_Energy","ROW") = 0.442606121301651 ;
subpar("c_Manuf","ROW") = 0.4441022574901581 ;
subpar("c_Svces","ROW") = 0.32139328122138977 ;
parameter rorFlex0(*) ;
rorFlex0("USA") = 10.0 ;
rorFlex0("EU_28") = 10.0 ;
rorFlex0("CHN") = 10.0 ;
rorFlex0("LatinAmer") = 10.0 ;
rorFlex0("ROW") = 10.0 ;
parameter fbep(*,*,*) ; fbep(fp,a0,r) = 0 ;
parameter ftrv(*,*,*) ; ftrv(fp,a0,r) = evfp(fp,a0,r) - evfb(fp,a0,r) ;
* FBEP data (injected from basedata.har)
FBEP('Land','a_Agri','USA') = 8675.647461 ;
FBEP('Land','a_Agri','EU_28') = 37518.33984 ;
FBEP('Land','a_Agri','CHN') = 16606.35742 ;
FBEP('Land','a_Agri','LatinAmer') = 1118.446289 ;
FBEP('Land','a_Agri','ROW') = 6640.384766 ;
FBEP('UnSkLab','a_Agri','USA') = 1226.388184 ;
FBEP('UnSkLab','a_Agri','EU_28') = 23223.0625 ;
FBEP('UnSkLab','a_Agri','CHN') = 3125.939453 ;
FBEP('UnSkLab','a_Agri','LatinAmer') = 373.3983154 ;
FBEP('UnSkLab','a_Agri','ROW') = 3085.996094 ;
FBEP('SkLab','a_Agri','USA') = 5047.236816 ;
FBEP('SkLab','a_Agri','EU_28') = 8937.46875 ;
FBEP('SkLab','a_Agri','CHN') = 196.9638824 ;
FBEP('SkLab','a_Agri','LatinAmer') = 14.0426836 ;
FBEP('SkLab','a_Agri','ROW') = 420.5841064 ;
FBEP('Capital','a_Agri','USA') = 5816.904297 ;
FBEP('Capital','a_Agri','EU_28') = 28891.24609 ;
FBEP('Capital','a_Agri','CHN') = 7391.536621 ;
FBEP('Capital','a_Agri','LatinAmer') = 5062.097656 ;
FBEP('Capital','a_Agri','ROW') = 7757.289062 ;
* FTRV data (injected from basedata.har)
FTRV('Land','a_Agri','USA') = 1535.378174 ;
FTRV('Land','a_Agri','EU_28') = 1227.572021 ;
FTRV('Land','a_Agri','CHN') = 3662.620605 ;
FTRV('Land','a_Agri','LatinAmer') = 1524.072998 ;
FTRV('Land','a_Agri','ROW') = 3541.095947 ;
FTRV('UnSkLab','a_Agri','USA') = 1541.29541 ;
FTRV('UnSkLab','a_Agri','EU_28') = 46140.66797 ;
FTRV('UnSkLab','a_Agri','CHN') = 7785.396484 ;
FTRV('UnSkLab','a_Agri','LatinAmer') = 9966.03418 ;
FTRV('UnSkLab','a_Agri','ROW') = 43504.92188 ;
FTRV('UnSkLab','a_Food','USA') = 14128.28027 ;
FTRV('UnSkLab','a_Food','EU_28') = 32367.73047 ;
FTRV('UnSkLab','a_Food','CHN') = 3009.000244 ;
FTRV('UnSkLab','a_Food','LatinAmer') = 4770.271484 ;
FTRV('UnSkLab','a_Food','ROW') = 20564.36523 ;
FTRV('UnSkLab','a_Energy','USA') = 8138.17334 ;
FTRV('UnSkLab','a_Energy','EU_28') = 12230.9375 ;
FTRV('UnSkLab','a_Energy','CHN') = 2431.321533 ;
FTRV('UnSkLab','a_Energy','LatinAmer') = 2423.521729 ;
FTRV('UnSkLab','a_Energy','ROW') = 24515.95703 ;
FTRV('UnSkLab','a_Manuf','USA') = 126709.5781 ;
FTRV('UnSkLab','a_Manuf','EU_28') = 230508.1719 ;
FTRV('UnSkLab','a_Manuf','CHN') = 25809.5332 ;
FTRV('UnSkLab','a_Manuf','LatinAmer') = 17378.71875 ;
FTRV('UnSkLab','a_Manuf','ROW') = 148536.9375 ;
FTRV('UnSkLab','a_Svces','USA') = 436814.0312 ;
FTRV('UnSkLab','a_Svces','EU_28') = 827152.5 ;
FTRV('UnSkLab','a_Svces','CHN') = 38073.70312 ;
FTRV('UnSkLab','a_Svces','LatinAmer') = 118959.0547 ;
FTRV('UnSkLab','a_Svces','ROW') = 479464.8438 ;
FTRV('SkLab','a_Agri','USA') = 6426.371094 ;
FTRV('SkLab','a_Agri','EU_28') = 13635.8916 ;
FTRV('SkLab','a_Agri','CHN') = 489.1256104 ;
FTRV('SkLab','a_Agri','LatinAmer') = 1346.639038 ;
FTRV('SkLab','a_Agri','ROW') = 2640.036865 ;
FTRV('SkLab','a_Food','USA') = 8816.244141 ;
FTRV('SkLab','a_Food','EU_28') = 34615.34375 ;
FTRV('SkLab','a_Food','CHN') = 593.6899414 ;
FTRV('SkLab','a_Food','LatinAmer') = 6657.651367 ;
FTRV('SkLab','a_Food','ROW') = 12408.75391 ;
FTRV('SkLab','a_Energy','USA') = 6633.158691 ;
FTRV('SkLab','a_Energy','EU_28') = 14804.55566 ;
FTRV('SkLab','a_Energy','CHN') = 417.0003357 ;
FTRV('SkLab','a_Energy','LatinAmer') = 2021.93396 ;
FTRV('SkLab','a_Energy','ROW') = 25319.51562 ;
FTRV('SkLab','a_Manuf','USA') = 79453.97656 ;
FTRV('SkLab','a_Manuf','EU_28') = 240705.7969 ;
FTRV('SkLab','a_Manuf','CHN') = 4959.463379 ;
FTRV('SkLab','a_Manuf','LatinAmer') = 25160.50391 ;
FTRV('SkLab','a_Manuf','ROW') = 85011.92188 ;
FTRV('SkLab','a_Svces','USA') = 707193.25 ;
FTRV('SkLab','a_Svces','EU_28') = 1333786.75 ;
FTRV('SkLab','a_Svces','CHN') = 16791.62109 ;
FTRV('SkLab','a_Svces','LatinAmer') = 121254.2969 ;
FTRV('SkLab','a_Svces','ROW') = 640200.0625 ;
FTRV('Capital','a_Agri','USA') = 2006.857056 ;
FTRV('Capital','a_Agri','EU_28') = 2327.988037 ;
FTRV('Capital','a_Agri','CHN') = 2572.388672 ;
FTRV('Capital','a_Agri','LatinAmer') = 3058.877441 ;
FTRV('Capital','a_Agri','ROW') = 4621.209961 ;
FTRV('Capital','a_Food','USA') = 3901.856689 ;
FTRV('Capital','a_Food','EU_28') = 5843.486328 ;
FTRV('Capital','a_Food','CHN') = 4616.053711 ;
FTRV('Capital','a_Food','LatinAmer') = 3488.210693 ;
FTRV('Capital','a_Food','ROW') = 6793.50293 ;
FTRV('Capital','a_Energy','USA') = 9394.744141 ;
FTRV('Capital','a_Energy','EU_28') = 6425.637695 ;
FTRV('Capital','a_Energy','CHN') = 3949.831543 ;
FTRV('Capital','a_Energy','LatinAmer') = 5311.024414 ;
FTRV('Capital','a_Energy','ROW') = 26638.30859 ;
FTRV('Capital','a_Manuf','USA') = 18248.13672 ;
FTRV('Capital','a_Manuf','EU_28') = 27066.04297 ;
FTRV('Capital','a_Manuf','CHN') = 29918.86328 ;
FTRV('Capital','a_Manuf','LatinAmer') = 10703.79297 ;
FTRV('Capital','a_Manuf','ROW') = 37214.39453 ;
FTRV('Capital','a_Svces','USA') = 108200.9531 ;
FTRV('Capital','a_Svces','EU_28') = 184424.25 ;
FTRV('Capital','a_Svces','CHN') = 61197.00781 ;
FTRV('Capital','a_Svces','LatinAmer') = 50754.01562 ;
FTRV('Capital','a_Svces','ROW') = 159137.9062 ;
FTRV('NatRes','a_Agri','USA') = 115.5798187 ;
FTRV('NatRes','a_Agri','EU_28') = 268.3947449 ;
FTRV('NatRes','a_Agri','CHN') = 1059.325928 ;
FTRV('NatRes','a_Agri','LatinAmer') = 131.1608734 ;
FTRV('NatRes','a_Agri','ROW') = 720.5469971 ;
FTRV('NatRes','a_Energy','USA') = 3142.986084 ;
FTRV('NatRes','a_Energy','EU_28') = 672.0161743 ;
FTRV('NatRes','a_Energy','CHN') = 1782.895142 ;
FTRV('NatRes','a_Energy','LatinAmer') = 2007.813477 ;
FTRV('NatRes','a_Energy','ROW') = 12414.75684 ;
FTRV('NatRes','a_Manuf','USA') = 117.9699402 ;
FTRV('NatRes','a_Manuf','EU_28') = 217.3004608 ;
FTRV('NatRes','a_Manuf','CHN') = 537.7938843 ;
FTRV('NatRes','a_Manuf','LatinAmer') = 193.7583313 ;
FTRV('NatRes','a_Manuf','ROW') = 744.5971069 ;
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
* CONVERT-mode solve (CHECK period): write gtap.nl — Layer 6 diagnostic
* Altertax check period: CD elasticities + mobile factors, NO tm shock.
* This is the compStat betaCal→check transition: same closure as altertax
* but tariffs unchanged (base period values). Mirrors Python altertax_check.
* Use NLP mode (ifMCP=0) — GAMS CONVERT cannot write .nl for MCP.
* ============================================================
rs(r) = yes ;
ts('base') = yes ;
ts('check') = yes ;

* Apply altertax elasticity overrides (parameter_altertax.gms equivalent)
esubva(a,r)  = 1 ;
esubd(i,r)   = 0.95 ;
esubm(i,r)   = 0.95 ;
etrae(fp,r)  = 1 ;
omegaf(r,fp) = 1 ;

* Recalibrate derived elasticities from the overrides
sigmav(r,a)$(va.l(r,a,'base')) = 1 ;
sigmam(r,i,aa)$(xa.l(r,i,aa,'base')) = 0.95 ;
sigmaw(r,i)$(xmt.l(r,i,'base')) = 0.95 ;

* Solve base first, then write check .nl (no tariff shock applied)
option limrow = 0, limcol = 0, solprint = off ;
option NLP = CONVERT;
gtap.optfile = 1 ;
solve gtap using nlp maximizing walras ;
