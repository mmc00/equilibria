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
   acts           "Activities"      / a_Rice, a_Crops, a_Livestock, a_FoodProc, a_Energy, a_Textiles, a_Chem, a_Manuf, a_ForestFish, a_Svces /
   comm           "Commodities"     / c_Rice, c_Crops, c_Livestock, c_FoodProc, c_Energy, c_Textiles, c_Chem, c_Manuf, c_ForestFish, c_Svces /
   marg(comm)     "Margin comm"     / c_Svces /
   reg            "Regions"         / USA, EU_28, CHN, JPN, IND, SSA, ROW /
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
   a_Rice, a_Crops, a_Livestock, a_FoodProc, a_Energy, a_Textiles, a_Chem, a_Manuf, a_ForestFish, a_Svces, c_Rice, c_Crops, c_Livestock, c_FoodProc,
   c_Energy, c_Textiles, c_Chem, c_Manuf, c_ForestFish, c_Svces, Land, UnSkLab, SkLab, Capital, NatRes, TRD, hhd, gov, inv, deprY, tmg, itax, ptax,
   mtax, etax, vtax, vsub, dtax, ctax, bop, tot, USA, EU_28, CHN, JPN, IND, SSA, ROW
/ ;
alias(is, js) ;

set aa(is) "Armington agents" / a_Rice, a_Crops, a_Livestock, a_FoodProc, a_Energy, a_Textiles, a_Chem, a_Manuf, a_ForestFish, a_Svces, hhd, gov, inv, tmg / ;
set a(aa)  "Activities"       / a_Rice, a_Crops, a_Livestock, a_FoodProc, a_Energy, a_Textiles, a_Chem, a_Manuf, a_ForestFish, a_Svces / ;
set i(is)  "Commodities"      / c_Rice, c_Crops, c_Livestock, c_FoodProc, c_Energy, c_Textiles, c_Chem, c_Manuf, c_ForestFish, c_Svces / ;
alias(i, j) ;

set r(is)  "Regions" / USA, EU_28, CHN, JPN, IND, SSA, ROW / ;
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
vdfb("c_Rice","a_Rice","USA") = 292.288513183594 ;
vdfb("c_Rice","a_Rice","EU_28") = 567.387878417969 ;
vdfb("c_Rice","a_Rice","CHN") = 76866.234375 ;
vdfb("c_Rice","a_Rice","JPN") = 14505.1396484375 ;
vdfb("c_Rice","a_Rice","IND") = 37692.1171875 ;
vdfb("c_Rice","a_Rice","SSA") = 5252.10986328125 ;
vdfb("c_Rice","a_Rice","ROW") = 107726.8515625 ;
vdfb("c_Rice","a_Crops","USA") = 76.6897888183594 ;
vdfb("c_Rice","a_Crops","EU_28") = 126.645408630371 ;
vdfb("c_Rice","a_Crops","CHN") = 75.5257720947266 ;
vdfb("c_Rice","a_Crops","JPN") = 66.0117340087891 ;
vdfb("c_Rice","a_Crops","IND") = 3170.62158203125 ;
vdfb("c_Rice","a_Crops","SSA") = 25.1693344116211 ;
vdfb("c_Rice","a_Crops","ROW") = 1338.36901855469 ;
vdfb("c_Rice","a_Livestock","USA") = 342.7880859375 ;
vdfb("c_Rice","a_Livestock","EU_28") = 36.3681526184082 ;
vdfb("c_Rice","a_Livestock","CHN") = 4458.75537109375 ;
vdfb("c_Rice","a_Livestock","JPN") = 162.964828491211 ;
vdfb("c_Rice","a_Livestock","IND") = 964.690795898438 ;
vdfb("c_Rice","a_Livestock","SSA") = 175.908630371094 ;
vdfb("c_Rice","a_Livestock","ROW") = 6143.97802734375 ;
vdfb("c_Rice","a_FoodProc","USA") = 1805.21813964844 ;
vdfb("c_Rice","a_FoodProc","EU_28") = 336.118011474609 ;
vdfb("c_Rice","a_FoodProc","CHN") = 49814.796875 ;
vdfb("c_Rice","a_FoodProc","JPN") = 3719.6298828125 ;
vdfb("c_Rice","a_FoodProc","IND") = 4003.26391601562 ;
vdfb("c_Rice","a_FoodProc","SSA") = 827.31201171875 ;
vdfb("c_Rice","a_FoodProc","ROW") = 12066.6064453125 ;
vdfb("c_Rice","a_Energy","USA") = 0.445573210716248 ;
vdfb("c_Rice","a_Energy","EU_28") = 0.874742984771729 ;
vdfb("c_Rice","a_Energy","CHN") = 7.55492830276489 ;
vdfb("c_Rice","a_Energy","JPN") = 0.0297960638999939 ;
vdfb("c_Rice","a_Energy","IND") = 1.8790522813797 ;
vdfb("c_Rice","a_Energy","SSA") = 2.87550044059753 ;
vdfb("c_Rice","a_Energy","ROW") = 36.8468208312988 ;
vdfb("c_Rice","a_Textiles","USA") = 1.67062473297119 ;
vdfb("c_Rice","a_Textiles","EU_28") = 1.72089290618896 ;
vdfb("c_Rice","a_Textiles","CHN") = 828.521545410156 ;
vdfb("c_Rice","a_Textiles","JPN") = 0.134247869253159 ;
vdfb("c_Rice","a_Textiles","IND") = 1.77904284000397 ;
vdfb("c_Rice","a_Textiles","SSA") = 5.45556545257568 ;
vdfb("c_Rice","a_Textiles","ROW") = 1253.42907714844 ;
vdfb("c_Rice","a_Chem","USA") = 63.5588455200195 ;
vdfb("c_Rice","a_Chem","EU_28") = 5.5972204208374 ;
vdfb("c_Rice","a_Chem","CHN") = 5394.63330078125 ;
vdfb("c_Rice","a_Chem","JPN") = 12.6708745956421 ;
vdfb("c_Rice","a_Chem","IND") = 19.0244922637939 ;
vdfb("c_Rice","a_Chem","SSA") = 4.49620246887207 ;
vdfb("c_Rice","a_Chem","ROW") = 280.264526367188 ;
vdfb("c_Rice","a_Manuf","USA") = 2.77316856384277 ;
vdfb("c_Rice","a_Manuf","EU_28") = 3.1539089679718 ;
vdfb("c_Rice","a_Manuf","CHN") = 2606.23217773438 ;
vdfb("c_Rice","a_Manuf","JPN") = 46.3559303283691 ;
vdfb("c_Rice","a_Manuf","IND") = 7.16424083709717 ;
vdfb("c_Rice","a_Manuf","SSA") = 11.6831111907959 ;
vdfb("c_Rice","a_Manuf","ROW") = 1003.29565429688 ;
vdfb("c_Rice","a_ForestFish","USA") = 3.15755176544189 ;
vdfb("c_Rice","a_ForestFish","EU_28") = 2.2858555316925 ;
vdfb("c_Rice","a_ForestFish","CHN") = 2706.3486328125 ;
vdfb("c_Rice","a_ForestFish","JPN") = 19.9607620239258 ;
vdfb("c_Rice","a_ForestFish","IND") = 0.58220636844635 ;
vdfb("c_Rice","a_ForestFish","SSA") = 1.4058940410614 ;
vdfb("c_Rice","a_ForestFish","ROW") = 672.229675292969 ;
vdfb("c_Rice","a_Svces","USA") = 366.946350097656 ;
vdfb("c_Rice","a_Svces","EU_28") = 520.717834472656 ;
vdfb("c_Rice","a_Svces","CHN") = 12814.4853515625 ;
vdfb("c_Rice","a_Svces","JPN") = 3741.30737304688 ;
vdfb("c_Rice","a_Svces","IND") = 2583.3193359375 ;
vdfb("c_Rice","a_Svces","SSA") = 271.236846923828 ;
vdfb("c_Rice","a_Svces","ROW") = 13513.2509765625 ;
vdfb("c_Crops","a_Rice","USA") = 300.816009521484 ;
vdfb("c_Crops","a_Rice","EU_28") = 8.72725391387939 ;
vdfb("c_Crops","a_Rice","CHN") = 675.514343261719 ;
vdfb("c_Crops","a_Rice","JPN") = 10.6544218063354 ;
vdfb("c_Crops","a_Rice","IND") = 289.460998535156 ;
vdfb("c_Crops","a_Rice","SSA") = 338.973541259766 ;
vdfb("c_Crops","a_Rice","ROW") = 2455.23779296875 ;
vdfb("c_Crops","a_Crops","USA") = 2639.91967773438 ;
vdfb("c_Crops","a_Crops","EU_28") = 7127.53173828125 ;
vdfb("c_Crops","a_Crops","CHN") = 31299.552734375 ;
vdfb("c_Crops","a_Crops","JPN") = 237.3291015625 ;
vdfb("c_Crops","a_Crops","IND") = 3973.53662109375 ;
vdfb("c_Crops","a_Crops","SSA") = 11823.8916015625 ;
vdfb("c_Crops","a_Crops","ROW") = 56528.1171875 ;
vdfb("c_Crops","a_Livestock","USA") = 25995.578125 ;
vdfb("c_Crops","a_Livestock","EU_28") = 11561.4404296875 ;
vdfb("c_Crops","a_Livestock","CHN") = 14550.0869140625 ;
vdfb("c_Crops","a_Livestock","JPN") = 806.946716308594 ;
vdfb("c_Crops","a_Livestock","IND") = 13293.498046875 ;
vdfb("c_Crops","a_Livestock","SSA") = 2279.34130859375 ;
vdfb("c_Crops","a_Livestock","ROW") = 46696.90625 ;
vdfb("c_Crops","a_FoodProc","USA") = 39531.484375 ;
vdfb("c_Crops","a_FoodProc","EU_28") = 39528.34765625 ;
vdfb("c_Crops","a_FoodProc","CHN") = 143458.03125 ;
vdfb("c_Crops","a_FoodProc","JPN") = 3700.23168945312 ;
vdfb("c_Crops","a_FoodProc","IND") = 50480.96875 ;
vdfb("c_Crops","a_FoodProc","SSA") = 20295.30078125 ;
vdfb("c_Crops","a_FoodProc","ROW") = 215203.53125 ;
vdfb("c_Crops","a_Energy","USA") = 7.17054176330566 ;
vdfb("c_Crops","a_Energy","EU_28") = 85.4394302368164 ;
vdfb("c_Crops","a_Energy","CHN") = 19.5574760437012 ;
vdfb("c_Crops","a_Energy","JPN") = 0.217278733849525 ;
vdfb("c_Crops","a_Energy","IND") = 142.119201660156 ;
vdfb("c_Crops","a_Energy","SSA") = 40.9327163696289 ;
vdfb("c_Crops","a_Energy","ROW") = 282.165374755859 ;
vdfb("c_Crops","a_Textiles","USA") = 1359.34936523438 ;
vdfb("c_Crops","a_Textiles","EU_28") = 958.091735839844 ;
vdfb("c_Crops","a_Textiles","CHN") = 20660.046875 ;
vdfb("c_Crops","a_Textiles","JPN") = 143.424774169922 ;
vdfb("c_Crops","a_Textiles","IND") = 6775.74755859375 ;
vdfb("c_Crops","a_Textiles","SSA") = 2414.76806640625 ;
vdfb("c_Crops","a_Textiles","ROW") = 21774.2890625 ;
vdfb("c_Crops","a_Chem","USA") = 1003.06640625 ;
vdfb("c_Crops","a_Chem","EU_28") = 995.576538085938 ;
vdfb("c_Crops","a_Chem","CHN") = 12434.48828125 ;
vdfb("c_Crops","a_Chem","JPN") = 1393.63598632812 ;
vdfb("c_Crops","a_Chem","IND") = 2502.58203125 ;
vdfb("c_Crops","a_Chem","SSA") = 628.66259765625 ;
vdfb("c_Crops","a_Chem","ROW") = 9474.4638671875 ;
vdfb("c_Crops","a_Manuf","USA") = 63.819221496582 ;
vdfb("c_Crops","a_Manuf","EU_28") = 209.994979858398 ;
vdfb("c_Crops","a_Manuf","CHN") = 6541.4306640625 ;
vdfb("c_Crops","a_Manuf","JPN") = 35.5438003540039 ;
vdfb("c_Crops","a_Manuf","IND") = 301.049346923828 ;
vdfb("c_Crops","a_Manuf","SSA") = 1970.8095703125 ;
vdfb("c_Crops","a_Manuf","ROW") = 2981.28735351562 ;
vdfb("c_Crops","a_ForestFish","USA") = 77.788932800293 ;
vdfb("c_Crops","a_ForestFish","EU_28") = 288.463806152344 ;
vdfb("c_Crops","a_ForestFish","CHN") = 1739.68029785156 ;
vdfb("c_Crops","a_ForestFish","JPN") = 0.490724116563797 ;
vdfb("c_Crops","a_ForestFish","IND") = 9.72801971435547 ;
vdfb("c_Crops","a_ForestFish","SSA") = 127.920562744141 ;
vdfb("c_Crops","a_ForestFish","ROW") = 2731.20458984375 ;
vdfb("c_Crops","a_Svces","USA") = 11882.1767578125 ;
vdfb("c_Crops","a_Svces","EU_28") = 7198.7236328125 ;
vdfb("c_Crops","a_Svces","CHN") = 18298.08984375 ;
vdfb("c_Crops","a_Svces","JPN") = 2611.24267578125 ;
vdfb("c_Crops","a_Svces","IND") = 11297.0849609375 ;
vdfb("c_Crops","a_Svces","SSA") = 3093.57666015625 ;
vdfb("c_Crops","a_Svces","ROW") = 31391.62890625 ;
vdfb("c_Livestock","a_Rice","USA") = 4.72896003723145 ;
vdfb("c_Livestock","a_Rice","EU_28") = 13.3696041107178 ;
vdfb("c_Livestock","a_Rice","CHN") = 5199.50537109375 ;
vdfb("c_Livestock","a_Rice","JPN") = 70.9442672729492 ;
vdfb("c_Livestock","a_Rice","IND") = 3340.0322265625 ;
vdfb("c_Livestock","a_Rice","SSA") = 199.956619262695 ;
vdfb("c_Livestock","a_Rice","ROW") = 2268.89233398438 ;
vdfb("c_Livestock","a_Crops","USA") = 79.8609008789062 ;
vdfb("c_Livestock","a_Crops","EU_28") = 1029.75671386719 ;
vdfb("c_Livestock","a_Crops","CHN") = 129.193344116211 ;
vdfb("c_Livestock","a_Crops","JPN") = 104.606132507324 ;
vdfb("c_Livestock","a_Crops","IND") = 4637.63916015625 ;
vdfb("c_Livestock","a_Crops","SSA") = 197.914993286133 ;
vdfb("c_Livestock","a_Crops","ROW") = 9879.623046875 ;
vdfb("c_Livestock","a_Livestock","USA") = 6773.24072265625 ;
vdfb("c_Livestock","a_Livestock","EU_28") = 2443.73461914062 ;
vdfb("c_Livestock","a_Livestock","CHN") = 29926.1484375 ;
vdfb("c_Livestock","a_Livestock","JPN") = 611.748474121094 ;
vdfb("c_Livestock","a_Livestock","IND") = 231.369995117188 ;
vdfb("c_Livestock","a_Livestock","SSA") = 1502.35559082031 ;
vdfb("c_Livestock","a_Livestock","ROW") = 49149.3828125 ;
vdfb("c_Livestock","a_FoodProc","USA") = 137061.625 ;
vdfb("c_Livestock","a_FoodProc","EU_28") = 116913.53125 ;
vdfb("c_Livestock","a_FoodProc","CHN") = 119278.6328125 ;
vdfb("c_Livestock","a_FoodProc","JPN") = 17200.318359375 ;
vdfb("c_Livestock","a_FoodProc","IND") = 7360.51513671875 ;
vdfb("c_Livestock","a_FoodProc","SSA") = 27136 ;
vdfb("c_Livestock","a_FoodProc","ROW") = 275305.09375 ;
vdfb("c_Livestock","a_Energy","USA") = 0.711327493190765 ;
vdfb("c_Livestock","a_Energy","EU_28") = 45.4733047485352 ;
vdfb("c_Livestock","a_Energy","CHN") = 0.592834830284119 ;
vdfb("c_Livestock","a_Energy","JPN") = 0.275604754686356 ;
vdfb("c_Livestock","a_Energy","IND") = 16.8388214111328 ;
vdfb("c_Livestock","a_Energy","SSA") = 0.313537865877151 ;
vdfb("c_Livestock","a_Energy","ROW") = 132.585372924805 ;
vdfb("c_Livestock","a_Textiles","USA") = 1313.34875488281 ;
vdfb("c_Livestock","a_Textiles","EU_28") = 286.695983886719 ;
vdfb("c_Livestock","a_Textiles","CHN") = 20738.642578125 ;
vdfb("c_Livestock","a_Textiles","JPN") = 14.9766998291016 ;
vdfb("c_Livestock","a_Textiles","IND") = 1996.46594238281 ;
vdfb("c_Livestock","a_Textiles","SSA") = 461.813049316406 ;
vdfb("c_Livestock","a_Textiles","ROW") = 7501.4345703125 ;
vdfb("c_Livestock","a_Chem","USA") = 290.288482666016 ;
vdfb("c_Livestock","a_Chem","EU_28") = 956.359802246094 ;
vdfb("c_Livestock","a_Chem","CHN") = 21243.28125 ;
vdfb("c_Livestock","a_Chem","JPN") = 18.2219944000244 ;
vdfb("c_Livestock","a_Chem","IND") = 528.102233886719 ;
vdfb("c_Livestock","a_Chem","SSA") = 92.1300201416016 ;
vdfb("c_Livestock","a_Chem","ROW") = 1771.65637207031 ;
vdfb("c_Livestock","a_Manuf","USA") = 31.2945938110352 ;
vdfb("c_Livestock","a_Manuf","EU_28") = 109.065589904785 ;
vdfb("c_Livestock","a_Manuf","CHN") = 2787.24536132812 ;
vdfb("c_Livestock","a_Manuf","JPN") = 1.67884683609009 ;
vdfb("c_Livestock","a_Manuf","IND") = 104.034172058105 ;
vdfb("c_Livestock","a_Manuf","SSA") = 100.859931945801 ;
vdfb("c_Livestock","a_Manuf","ROW") = 2401.63500976562 ;
vdfb("c_Livestock","a_ForestFish","USA") = 252.353363037109 ;
vdfb("c_Livestock","a_ForestFish","EU_28") = 93.1681213378906 ;
vdfb("c_Livestock","a_ForestFish","CHN") = 146.292907714844 ;
vdfb("c_Livestock","a_ForestFish","JPN") = 0.404030323028564 ;
vdfb("c_Livestock","a_ForestFish","IND") = 0.676277160644531 ;
vdfb("c_Livestock","a_ForestFish","SSA") = 108.344512939453 ;
vdfb("c_Livestock","a_ForestFish","ROW") = 564.539916992188 ;
vdfb("c_Livestock","a_Svces","USA") = 8172.75 ;
vdfb("c_Livestock","a_Svces","EU_28") = 5109.1611328125 ;
vdfb("c_Livestock","a_Svces","CHN") = 17576.525390625 ;
vdfb("c_Livestock","a_Svces","JPN") = 1677.99011230469 ;
vdfb("c_Livestock","a_Svces","IND") = 8828.47265625 ;
vdfb("c_Livestock","a_Svces","SSA") = 1893.96154785156 ;
vdfb("c_Livestock","a_Svces","ROW") = 24762.09375 ;
vdfb("c_FoodProc","a_Rice","USA") = 5.85400247573853 ;
vdfb("c_FoodProc","a_Rice","EU_28") = 24.1073608398438 ;
vdfb("c_FoodProc","a_Rice","CHN") = 1365.32202148438 ;
vdfb("c_FoodProc","a_Rice","JPN") = 2.25879526138306 ;
vdfb("c_FoodProc","a_Rice","IND") = 83.4713363647461 ;
vdfb("c_FoodProc","a_Rice","SSA") = 210.167343139648 ;
vdfb("c_FoodProc","a_Rice","ROW") = 843.44287109375 ;
vdfb("c_FoodProc","a_Crops","USA") = 2.97670888900757 ;
vdfb("c_FoodProc","a_Crops","EU_28") = 2191.62646484375 ;
vdfb("c_FoodProc","a_Crops","CHN") = 743.004211425781 ;
vdfb("c_FoodProc","a_Crops","JPN") = 25.4316463470459 ;
vdfb("c_FoodProc","a_Crops","IND") = 108.093193054199 ;
vdfb("c_FoodProc","a_Crops","SSA") = 1567.01647949219 ;
vdfb("c_FoodProc","a_Crops","ROW") = 4915.46923828125 ;
vdfb("c_FoodProc","a_Livestock","USA") = 43382.89453125 ;
vdfb("c_FoodProc","a_Livestock","EU_28") = 33100.3671875 ;
vdfb("c_FoodProc","a_Livestock","CHN") = 107221.6171875 ;
vdfb("c_FoodProc","a_Livestock","JPN") = 7924.39599609375 ;
vdfb("c_FoodProc","a_Livestock","IND") = 1555.65112304688 ;
vdfb("c_FoodProc","a_Livestock","SSA") = 4226.76953125 ;
vdfb("c_FoodProc","a_Livestock","ROW") = 72610.0546875 ;
vdfb("c_FoodProc","a_FoodProc","USA") = 138389.921875 ;
vdfb("c_FoodProc","a_FoodProc","EU_28") = 238437.875 ;
vdfb("c_FoodProc","a_FoodProc","CHN") = 351970.28125 ;
vdfb("c_FoodProc","a_FoodProc","JPN") = 45215.12890625 ;
vdfb("c_FoodProc","a_FoodProc","IND") = 21756.369140625 ;
vdfb("c_FoodProc","a_FoodProc","SSA") = 27906.185546875 ;
vdfb("c_FoodProc","a_FoodProc","ROW") = 360027.65625 ;
vdfb("c_FoodProc","a_Energy","USA") = 100.225257873535 ;
vdfb("c_FoodProc","a_Energy","EU_28") = 739.296020507812 ;
vdfb("c_FoodProc","a_Energy","CHN") = 3803.92651367188 ;
vdfb("c_FoodProc","a_Energy","JPN") = 2.5785961151123 ;
vdfb("c_FoodProc","a_Energy","IND") = 140.703063964844 ;
vdfb("c_FoodProc","a_Energy","SSA") = 43.8633613586426 ;
vdfb("c_FoodProc","a_Energy","ROW") = 1301.82214355469 ;
vdfb("c_FoodProc","a_Textiles","USA") = 1243.205078125 ;
vdfb("c_FoodProc","a_Textiles","EU_28") = 2895.45141601562 ;
vdfb("c_FoodProc","a_Textiles","CHN") = 24867.34765625 ;
vdfb("c_FoodProc","a_Textiles","JPN") = 134.589660644531 ;
vdfb("c_FoodProc","a_Textiles","IND") = 182.079223632812 ;
vdfb("c_FoodProc","a_Textiles","SSA") = 1093.017578125 ;
vdfb("c_FoodProc","a_Textiles","ROW") = 7401.28564453125 ;
vdfb("c_FoodProc","a_Chem","USA") = 2910.55541992188 ;
vdfb("c_FoodProc","a_Chem","EU_28") = 13697.2373046875 ;
vdfb("c_FoodProc","a_Chem","CHN") = 49899.06640625 ;
vdfb("c_FoodProc","a_Chem","JPN") = 1192.71850585938 ;
vdfb("c_FoodProc","a_Chem","IND") = 1805.91882324219 ;
vdfb("c_FoodProc","a_Chem","SSA") = 939.439697265625 ;
vdfb("c_FoodProc","a_Chem","ROW") = 11701.791015625 ;
vdfb("c_FoodProc","a_Manuf","USA") = 1531.35656738281 ;
vdfb("c_FoodProc","a_Manuf","EU_28") = 4123.10107421875 ;
vdfb("c_FoodProc","a_Manuf","CHN") = 33056.41796875 ;
vdfb("c_FoodProc","a_Manuf","JPN") = 242.369781494141 ;
vdfb("c_FoodProc","a_Manuf","IND") = 495.534820556641 ;
vdfb("c_FoodProc","a_Manuf","SSA") = 901.9443359375 ;
vdfb("c_FoodProc","a_Manuf","ROW") = 8764.4931640625 ;
vdfb("c_FoodProc","a_ForestFish","USA") = 926.465148925781 ;
vdfb("c_FoodProc","a_ForestFish","EU_28") = 588.010803222656 ;
vdfb("c_FoodProc","a_ForestFish","CHN") = 24817.2578125 ;
vdfb("c_FoodProc","a_ForestFish","JPN") = 1014.61187744141 ;
vdfb("c_FoodProc","a_ForestFish","IND") = 55.580451965332 ;
vdfb("c_FoodProc","a_ForestFish","SSA") = 353.064453125 ;
vdfb("c_FoodProc","a_ForestFish","ROW") = 8676.916015625 ;
vdfb("c_FoodProc","a_Svces","USA") = 192517.4375 ;
vdfb("c_FoodProc","a_Svces","EU_28") = 195043.375 ;
vdfb("c_FoodProc","a_Svces","CHN") = 203744.75 ;
vdfb("c_FoodProc","a_Svces","JPN") = 48686.96484375 ;
vdfb("c_FoodProc","a_Svces","IND") = 11460.513671875 ;
vdfb("c_FoodProc","a_Svces","SSA") = 16255.7451171875 ;
vdfb("c_FoodProc","a_Svces","ROW") = 250107.0625 ;
vdfb("c_Energy","a_Rice","USA") = 310.0693359375 ;
vdfb("c_Energy","a_Rice","EU_28") = 130.981430053711 ;
vdfb("c_Energy","a_Rice","CHN") = 6050.53369140625 ;
vdfb("c_Energy","a_Rice","JPN") = 424.984069824219 ;
vdfb("c_Energy","a_Rice","IND") = 7833.310546875 ;
vdfb("c_Energy","a_Rice","SSA") = 25.2025032043457 ;
vdfb("c_Energy","a_Rice","ROW") = 3314.763671875 ;
vdfb("c_Energy","a_Crops","USA") = 7978.5556640625 ;
vdfb("c_Energy","a_Crops","EU_28") = 10321.4580078125 ;
vdfb("c_Energy","a_Crops","CHN") = 10135.6240234375 ;
vdfb("c_Energy","a_Crops","JPN") = 639.626831054688 ;
vdfb("c_Energy","a_Crops","IND") = 31814.892578125 ;
vdfb("c_Energy","a_Crops","SSA") = 908.866821289062 ;
vdfb("c_Energy","a_Crops","ROW") = 29865.283203125 ;
vdfb("c_Energy","a_Livestock","USA") = 5322.669921875 ;
vdfb("c_Energy","a_Livestock","EU_28") = 3529.27075195312 ;
vdfb("c_Energy","a_Livestock","CHN") = 2633.30688476562 ;
vdfb("c_Energy","a_Livestock","JPN") = 361.08837890625 ;
vdfb("c_Energy","a_Livestock","IND") = 1130.66076660156 ;
vdfb("c_Energy","a_Livestock","SSA") = 647.585266113281 ;
vdfb("c_Energy","a_Livestock","ROW") = 15409.2939453125 ;
vdfb("c_Energy","a_FoodProc","USA") = 13815.876953125 ;
vdfb("c_Energy","a_FoodProc","EU_28") = 22811.71484375 ;
vdfb("c_Energy","a_FoodProc","CHN") = 12144.0703125 ;
vdfb("c_Energy","a_FoodProc","JPN") = 6894.22216796875 ;
vdfb("c_Energy","a_FoodProc","IND") = 5174.1953125 ;
vdfb("c_Energy","a_FoodProc","SSA") = 1214.86962890625 ;
vdfb("c_Energy","a_FoodProc","ROW") = 37112.58203125 ;
vdfb("c_Energy","a_Energy","USA") = 501829.9375 ;
vdfb("c_Energy","a_Energy","EU_28") = 209299.15625 ;
vdfb("c_Energy","a_Energy","CHN") = 510010.46875 ;
vdfb("c_Energy","a_Energy","JPN") = 79580.9921875 ;
vdfb("c_Energy","a_Energy","IND") = 126928.546875 ;
vdfb("c_Energy","a_Energy","SSA") = 30808.734375 ;
vdfb("c_Energy","a_Energy","ROW") = 1290283 ;
vdfb("c_Energy","a_Textiles","USA") = 2977.29711914062 ;
vdfb("c_Energy","a_Textiles","EU_28") = 4810.75732421875 ;
vdfb("c_Energy","a_Textiles","CHN") = 21585.619140625 ;
vdfb("c_Energy","a_Textiles","JPN") = 1755.32263183594 ;
vdfb("c_Energy","a_Textiles","IND") = 9920.833984375 ;
vdfb("c_Energy","a_Textiles","SSA") = 463.663970947266 ;
vdfb("c_Energy","a_Textiles","ROW") = 15875.498046875 ;
vdfb("c_Energy","a_Chem","USA") = 61399.7421875 ;
vdfb("c_Energy","a_Chem","EU_28") = 84256.1484375 ;
vdfb("c_Energy","a_Chem","CHN") = 143153.265625 ;
vdfb("c_Energy","a_Chem","JPN") = 52388.81640625 ;
vdfb("c_Energy","a_Chem","IND") = 33765.3359375 ;
vdfb("c_Energy","a_Chem","SSA") = 4381.8203125 ;
vdfb("c_Energy","a_Chem","ROW") = 252195.921875 ;
vdfb("c_Energy","a_Manuf","USA") = 79729.59375 ;
vdfb("c_Energy","a_Manuf","EU_28") = 113463.8671875 ;
vdfb("c_Energy","a_Manuf","CHN") = 318664.6875 ;
vdfb("c_Energy","a_Manuf","JPN") = 59104.04296875 ;
vdfb("c_Energy","a_Manuf","IND") = 77224.71875 ;
vdfb("c_Energy","a_Manuf","SSA") = 16327.9501953125 ;
vdfb("c_Energy","a_Manuf","ROW") = 312810 ;
vdfb("c_Energy","a_ForestFish","USA") = 1194.81372070312 ;
vdfb("c_Energy","a_ForestFish","EU_28") = 3289.57055664062 ;
vdfb("c_Energy","a_ForestFish","CHN") = 5852.24609375 ;
vdfb("c_Energy","a_ForestFish","JPN") = 1616.04211425781 ;
vdfb("c_Energy","a_ForestFish","IND") = 3962.734375 ;
vdfb("c_Energy","a_ForestFish","SSA") = 411.080108642578 ;
vdfb("c_Energy","a_ForestFish","ROW") = 12161.212890625 ;
vdfb("c_Energy","a_Svces","USA") = 452420.21875 ;
vdfb("c_Energy","a_Svces","EU_28") = 350163.28125 ;
vdfb("c_Energy","a_Svces","CHN") = 218726.671875 ;
vdfb("c_Energy","a_Svces","JPN") = 155776.53125 ;
vdfb("c_Energy","a_Svces","IND") = 103612.3828125 ;
vdfb("c_Energy","a_Svces","SSA") = 25745.52734375 ;
vdfb("c_Energy","a_Svces","ROW") = 648652.3125 ;
vdfb("c_Textiles","a_Rice","USA") = 53.4386711120605 ;
vdfb("c_Textiles","a_Rice","EU_28") = 8.8310375213623 ;
vdfb("c_Textiles","a_Rice","CHN") = 723.335388183594 ;
vdfb("c_Textiles","a_Rice","JPN") = 29.8166942596436 ;
vdfb("c_Textiles","a_Rice","IND") = 316.803375244141 ;
vdfb("c_Textiles","a_Rice","SSA") = 28.3822441101074 ;
vdfb("c_Textiles","a_Rice","ROW") = 221.317413330078 ;
vdfb("c_Textiles","a_Crops","USA") = 842.790405273438 ;
vdfb("c_Textiles","a_Crops","EU_28") = 309.727478027344 ;
vdfb("c_Textiles","a_Crops","CHN") = 9.48355102539062 ;
vdfb("c_Textiles","a_Crops","JPN") = 23.177095413208 ;
vdfb("c_Textiles","a_Crops","IND") = 204.672454833984 ;
vdfb("c_Textiles","a_Crops","SSA") = 930.400146484375 ;
vdfb("c_Textiles","a_Crops","ROW") = 921.136779785156 ;
vdfb("c_Textiles","a_Livestock","USA") = 333.882598876953 ;
vdfb("c_Textiles","a_Livestock","EU_28") = 127.93212890625 ;
vdfb("c_Textiles","a_Livestock","CHN") = 47.2977867126465 ;
vdfb("c_Textiles","a_Livestock","JPN") = 7.09254360198975 ;
vdfb("c_Textiles","a_Livestock","IND") = 587.458862304688 ;
vdfb("c_Textiles","a_Livestock","SSA") = 215.689346313477 ;
vdfb("c_Textiles","a_Livestock","ROW") = 822.413208007812 ;
vdfb("c_Textiles","a_FoodProc","USA") = 349.408935546875 ;
vdfb("c_Textiles","a_FoodProc","EU_28") = 2067.34399414062 ;
vdfb("c_Textiles","a_FoodProc","CHN") = 2509.02319335938 ;
vdfb("c_Textiles","a_FoodProc","JPN") = 136.940063476562 ;
vdfb("c_Textiles","a_FoodProc","IND") = 450.176055908203 ;
vdfb("c_Textiles","a_FoodProc","SSA") = 274.914215087891 ;
vdfb("c_Textiles","a_FoodProc","ROW") = 4095.76098632812 ;
vdfb("c_Textiles","a_Energy","USA") = 327.306671142578 ;
vdfb("c_Textiles","a_Energy","EU_28") = 296.971527099609 ;
vdfb("c_Textiles","a_Energy","CHN") = 1683.03210449219 ;
vdfb("c_Textiles","a_Energy","JPN") = 23.3834018707275 ;
vdfb("c_Textiles","a_Energy","IND") = 547.671020507812 ;
vdfb("c_Textiles","a_Energy","SSA") = 831.92138671875 ;
vdfb("c_Textiles","a_Energy","ROW") = 1897.57971191406 ;
vdfb("c_Textiles","a_Textiles","USA") = 84646.0859375 ;
vdfb("c_Textiles","a_Textiles","EU_28") = 61314.2421875 ;
vdfb("c_Textiles","a_Textiles","CHN") = 616551.3125 ;
vdfb("c_Textiles","a_Textiles","JPN") = 5913.09423828125 ;
vdfb("c_Textiles","a_Textiles","IND") = 37171.390625 ;
vdfb("c_Textiles","a_Textiles","SSA") = 5990.55078125 ;
vdfb("c_Textiles","a_Textiles","ROW") = 176545.34375 ;
vdfb("c_Textiles","a_Chem","USA") = 5674.07763671875 ;
vdfb("c_Textiles","a_Chem","EU_28") = 5789.7587890625 ;
vdfb("c_Textiles","a_Chem","CHN") = 32511.498046875 ;
vdfb("c_Textiles","a_Chem","JPN") = 518.105346679688 ;
vdfb("c_Textiles","a_Chem","IND") = 2012.09521484375 ;
vdfb("c_Textiles","a_Chem","SSA") = 256.204406738281 ;
vdfb("c_Textiles","a_Chem","ROW") = 8694.67578125 ;
vdfb("c_Textiles","a_Manuf","USA") = 26001.1796875 ;
vdfb("c_Textiles","a_Manuf","EU_28") = 17110.517578125 ;
vdfb("c_Textiles","a_Manuf","CHN") = 70307.0546875 ;
vdfb("c_Textiles","a_Manuf","JPN") = 2177.33935546875 ;
vdfb("c_Textiles","a_Manuf","IND") = 2667.728515625 ;
vdfb("c_Textiles","a_Manuf","SSA") = 1880.28002929688 ;
vdfb("c_Textiles","a_Manuf","ROW") = 24119.783203125 ;
vdfb("c_Textiles","a_ForestFish","USA") = 90.958122253418 ;
vdfb("c_Textiles","a_ForestFish","EU_28") = 282.276184082031 ;
vdfb("c_Textiles","a_ForestFish","CHN") = 84.3198471069336 ;
vdfb("c_Textiles","a_ForestFish","JPN") = 144.944717407227 ;
vdfb("c_Textiles","a_ForestFish","IND") = 832.439575195312 ;
vdfb("c_Textiles","a_ForestFish","SSA") = 320.994171142578 ;
vdfb("c_Textiles","a_ForestFish","ROW") = 668.196533203125 ;
vdfb("c_Textiles","a_Svces","USA") = 25298.251953125 ;
vdfb("c_Textiles","a_Svces","EU_28") = 24017.05859375 ;
vdfb("c_Textiles","a_Svces","CHN") = 75424.03125 ;
vdfb("c_Textiles","a_Svces","JPN") = 6133.576171875 ;
vdfb("c_Textiles","a_Svces","IND") = 7399.29052734375 ;
vdfb("c_Textiles","a_Svces","SSA") = 5337.22802734375 ;
vdfb("c_Textiles","a_Svces","ROW") = 63031.22265625 ;
vdfb("c_Chem","a_Rice","USA") = 473.922729492188 ;
vdfb("c_Chem","a_Rice","EU_28") = 99.9095916748047 ;
vdfb("c_Chem","a_Rice","CHN") = 16640.171875 ;
vdfb("c_Chem","a_Rice","JPN") = 1225.10083007812 ;
vdfb("c_Chem","a_Rice","IND") = 2779.79760742188 ;
vdfb("c_Chem","a_Rice","SSA") = 109.350914001465 ;
vdfb("c_Chem","a_Rice","ROW") = 6531.6611328125 ;
vdfb("c_Chem","a_Crops","USA") = 13677.595703125 ;
vdfb("c_Chem","a_Crops","EU_28") = 7320.46044921875 ;
vdfb("c_Chem","a_Crops","CHN") = 41171.5234375 ;
vdfb("c_Chem","a_Crops","JPN") = 1712.47265625 ;
vdfb("c_Chem","a_Crops","IND") = 4906.8994140625 ;
vdfb("c_Chem","a_Crops","SSA") = 2520.20751953125 ;
vdfb("c_Chem","a_Crops","ROW") = 43593.10546875 ;
vdfb("c_Chem","a_Livestock","USA") = 2833.04663085938 ;
vdfb("c_Chem","a_Livestock","EU_28") = 1169.45568847656 ;
vdfb("c_Chem","a_Livestock","CHN") = 4338.8974609375 ;
vdfb("c_Chem","a_Livestock","JPN") = 368.775726318359 ;
vdfb("c_Chem","a_Livestock","IND") = 142.217956542969 ;
vdfb("c_Chem","a_Livestock","SSA") = 652.405029296875 ;
vdfb("c_Chem","a_Livestock","ROW") = 9420.03125 ;
vdfb("c_Chem","a_FoodProc","USA") = 27378.12109375 ;
vdfb("c_Chem","a_FoodProc","EU_28") = 21052.955078125 ;
vdfb("c_Chem","a_FoodProc","CHN") = 28683.259765625 ;
vdfb("c_Chem","a_FoodProc","JPN") = 8213.138671875 ;
vdfb("c_Chem","a_FoodProc","IND") = 3327.74682617188 ;
vdfb("c_Chem","a_FoodProc","SSA") = 2261.92822265625 ;
vdfb("c_Chem","a_FoodProc","ROW") = 42447.93359375 ;
vdfb("c_Chem","a_Energy","USA") = 10335.3974609375 ;
vdfb("c_Chem","a_Energy","EU_28") = 9434.24609375 ;
vdfb("c_Chem","a_Energy","CHN") = 16061.3466796875 ;
vdfb("c_Chem","a_Energy","JPN") = 632.362060546875 ;
vdfb("c_Chem","a_Energy","IND") = 6646.091796875 ;
vdfb("c_Chem","a_Energy","SSA") = 2915.92993164062 ;
vdfb("c_Chem","a_Energy","ROW") = 26230.109375 ;
vdfb("c_Chem","a_Textiles","USA") = 29137.46875 ;
vdfb("c_Chem","a_Textiles","EU_28") = 16127.736328125 ;
vdfb("c_Chem","a_Textiles","CHN") = 111253.2578125 ;
vdfb("c_Chem","a_Textiles","JPN") = 3810.212890625 ;
vdfb("c_Chem","a_Textiles","IND") = 8425.1669921875 ;
vdfb("c_Chem","a_Textiles","SSA") = 1556.9990234375 ;
vdfb("c_Chem","a_Textiles","ROW") = 32612.439453125 ;
vdfb("c_Chem","a_Chem","USA") = 219150.484375 ;
vdfb("c_Chem","a_Chem","EU_28") = 182805.15625 ;
vdfb("c_Chem","a_Chem","CHN") = 887818.5625 ;
vdfb("c_Chem","a_Chem","JPN") = 120629.3203125 ;
vdfb("c_Chem","a_Chem","IND") = 35473.953125 ;
vdfb("c_Chem","a_Chem","SSA") = 14551.6162109375 ;
vdfb("c_Chem","a_Chem","ROW") = 366633.5 ;
vdfb("c_Chem","a_Manuf","USA") = 177251.40625 ;
vdfb("c_Chem","a_Manuf","EU_28") = 139240.859375 ;
vdfb("c_Chem","a_Manuf","CHN") = 484261.90625 ;
vdfb("c_Chem","a_Manuf","JPN") = 65819.703125 ;
vdfb("c_Chem","a_Manuf","IND") = 17454.390625 ;
vdfb("c_Chem","a_Manuf","SSA") = 10376.0732421875 ;
vdfb("c_Chem","a_Manuf","ROW") = 209154.140625 ;
vdfb("c_Chem","a_ForestFish","USA") = 282.787780761719 ;
vdfb("c_Chem","a_ForestFish","EU_28") = 633.868713378906 ;
vdfb("c_Chem","a_ForestFish","CHN") = 4725.79833984375 ;
vdfb("c_Chem","a_ForestFish","JPN") = 412.789825439453 ;
vdfb("c_Chem","a_ForestFish","IND") = 171.91780090332 ;
vdfb("c_Chem","a_ForestFish","SSA") = 523.070678710938 ;
vdfb("c_Chem","a_ForestFish","ROW") = 3887.556640625 ;
vdfb("c_Chem","a_Svces","USA") = 212686.59375 ;
vdfb("c_Chem","a_Svces","EU_28") = 154612.203125 ;
vdfb("c_Chem","a_Svces","CHN") = 338004.6875 ;
vdfb("c_Chem","a_Svces","JPN") = 93428.875 ;
vdfb("c_Chem","a_Svces","IND") = 23701.126953125 ;
vdfb("c_Chem","a_Svces","SSA") = 13317.048828125 ;
vdfb("c_Chem","a_Svces","ROW") = 278544.09375 ;
vdfb("c_Manuf","a_Rice","USA") = 129.455383300781 ;
vdfb("c_Manuf","a_Rice","EU_28") = 147.450180053711 ;
vdfb("c_Manuf","a_Rice","CHN") = 6388.8681640625 ;
vdfb("c_Manuf","a_Rice","JPN") = 257.097839355469 ;
vdfb("c_Manuf","a_Rice","IND") = 182.748123168945 ;
vdfb("c_Manuf","a_Rice","SSA") = 90.1529083251953 ;
vdfb("c_Manuf","a_Rice","ROW") = 2002.17993164062 ;
vdfb("c_Manuf","a_Crops","USA") = 7301.95654296875 ;
vdfb("c_Manuf","a_Crops","EU_28") = 8639.5068359375 ;
vdfb("c_Manuf","a_Crops","CHN") = 2850.99389648438 ;
vdfb("c_Manuf","a_Crops","JPN") = 752.421630859375 ;
vdfb("c_Manuf","a_Crops","IND") = 367.274658203125 ;
vdfb("c_Manuf","a_Crops","SSA") = 2414.95434570312 ;
vdfb("c_Manuf","a_Crops","ROW") = 11075.158203125 ;
vdfb("c_Manuf","a_Livestock","USA") = 2402.068359375 ;
vdfb("c_Manuf","a_Livestock","EU_28") = 2163.1259765625 ;
vdfb("c_Manuf","a_Livestock","CHN") = 1683.87329101562 ;
vdfb("c_Manuf","a_Livestock","JPN") = 184.346725463867 ;
vdfb("c_Manuf","a_Livestock","IND") = 81.8304214477539 ;
vdfb("c_Manuf","a_Livestock","SSA") = 505.296264648438 ;
vdfb("c_Manuf","a_Livestock","ROW") = 5218.72705078125 ;
vdfb("c_Manuf","a_FoodProc","USA") = 66666.5078125 ;
vdfb("c_Manuf","a_FoodProc","EU_28") = 55330.421875 ;
vdfb("c_Manuf","a_FoodProc","CHN") = 35832.1953125 ;
vdfb("c_Manuf","a_FoodProc","JPN") = 11810.2578125 ;
vdfb("c_Manuf","a_FoodProc","IND") = 3838.55786132812 ;
vdfb("c_Manuf","a_FoodProc","SSA") = 4583.26318359375 ;
vdfb("c_Manuf","a_FoodProc","ROW") = 70040.7265625 ;
vdfb("c_Manuf","a_Energy","USA") = 23605.3671875 ;
vdfb("c_Manuf","a_Energy","EU_28") = 34703.37109375 ;
vdfb("c_Manuf","a_Energy","CHN") = 94827.0078125 ;
vdfb("c_Manuf","a_Energy","JPN") = 1386.30859375 ;
vdfb("c_Manuf","a_Energy","IND") = 13787.640625 ;
vdfb("c_Manuf","a_Energy","SSA") = 9804.966796875 ;
vdfb("c_Manuf","a_Energy","ROW") = 129970.1484375 ;
vdfb("c_Manuf","a_Textiles","USA") = 4806.580078125 ;
vdfb("c_Manuf","a_Textiles","EU_28") = 13847.228515625 ;
vdfb("c_Manuf","a_Textiles","CHN") = 24605.544921875 ;
vdfb("c_Manuf","a_Textiles","JPN") = 689.377197265625 ;
vdfb("c_Manuf","a_Textiles","IND") = 3342.52099609375 ;
vdfb("c_Manuf","a_Textiles","SSA") = 1629.77514648438 ;
vdfb("c_Manuf","a_Textiles","ROW") = 19070.80078125 ;
vdfb("c_Manuf","a_Chem","USA") = 48779.45703125 ;
vdfb("c_Manuf","a_Chem","EU_28") = 56110.68359375 ;
vdfb("c_Manuf","a_Chem","CHN") = 110778.40625 ;
vdfb("c_Manuf","a_Chem","JPN") = 10849.2568359375 ;
vdfb("c_Manuf","a_Chem","IND") = 4462.6474609375 ;
vdfb("c_Manuf","a_Chem","SSA") = 2930.82397460938 ;
vdfb("c_Manuf","a_Chem","ROW") = 65672.9453125 ;
vdfb("c_Manuf","a_Manuf","USA") = 1396362.125 ;
vdfb("c_Manuf","a_Manuf","EU_28") = 1329845 ;
vdfb("c_Manuf","a_Manuf","CHN") = 4410127.5 ;
vdfb("c_Manuf","a_Manuf","JPN") = 854354.875 ;
vdfb("c_Manuf","a_Manuf","IND") = 210240.3125 ;
vdfb("c_Manuf","a_Manuf","SSA") = 65764.6875 ;
vdfb("c_Manuf","a_Manuf","ROW") = 1747222.75 ;
vdfb("c_Manuf","a_ForestFish","USA") = 634.7861328125 ;
vdfb("c_Manuf","a_ForestFish","EU_28") = 3429.84838867188 ;
vdfb("c_Manuf","a_ForestFish","CHN") = 5381.52685546875 ;
vdfb("c_Manuf","a_ForestFish","JPN") = 738.285034179688 ;
vdfb("c_Manuf","a_ForestFish","IND") = 618.275817871094 ;
vdfb("c_Manuf","a_ForestFish","SSA") = 973.352172851562 ;
vdfb("c_Manuf","a_ForestFish","ROW") = 6693.142578125 ;
vdfb("c_Manuf","a_Svces","USA") = 1053511.75 ;
vdfb("c_Manuf","a_Svces","EU_28") = 846127.0625 ;
vdfb("c_Manuf","a_Svces","CHN") = 1791282.25 ;
vdfb("c_Manuf","a_Svces","JPN") = 261310.671875 ;
vdfb("c_Manuf","a_Svces","IND") = 149663.6875 ;
vdfb("c_Manuf","a_Svces","SSA") = 69491.859375 ;
vdfb("c_Manuf","a_Svces","ROW") = 1365004 ;
vdfb("c_ForestFish","a_Rice","USA") = 0.310334920883179 ;
vdfb("c_ForestFish","a_Rice","EU_28") = 10.8062305450439 ;
vdfb("c_ForestFish","a_Rice","CHN") = 24420.822265625 ;
vdfb("c_ForestFish","a_Rice","JPN") = 1.95341742038727 ;
vdfb("c_ForestFish","a_Rice","IND") = 9.1100606918335 ;
vdfb("c_ForestFish","a_Rice","SSA") = 11.1626529693604 ;
vdfb("c_ForestFish","a_Rice","ROW") = 2128.89990234375 ;
vdfb("c_ForestFish","a_Crops","USA") = 2.25587558746338 ;
vdfb("c_ForestFish","a_Crops","EU_28") = 115.503280639648 ;
vdfb("c_ForestFish","a_Crops","CHN") = 8.41880130767822 ;
vdfb("c_ForestFish","a_Crops","JPN") = 4.34464359283447 ;
vdfb("c_ForestFish","a_Crops","IND") = 18.1713962554932 ;
vdfb("c_ForestFish","a_Crops","SSA") = 471.070709228516 ;
vdfb("c_ForestFish","a_Crops","ROW") = 1557.47729492188 ;
vdfb("c_ForestFish","a_Livestock","USA") = 26.8825531005859 ;
vdfb("c_ForestFish","a_Livestock","EU_28") = 101.966979980469 ;
vdfb("c_ForestFish","a_Livestock","CHN") = 111.070701599121 ;
vdfb("c_ForestFish","a_Livestock","JPN") = 2.6344633102417 ;
vdfb("c_ForestFish","a_Livestock","IND") = 36.5760841369629 ;
vdfb("c_ForestFish","a_Livestock","SSA") = 476.977416992188 ;
vdfb("c_ForestFish","a_Livestock","ROW") = 2371.7099609375 ;
vdfb("c_ForestFish","a_FoodProc","USA") = 2530.13525390625 ;
vdfb("c_ForestFish","a_FoodProc","EU_28") = 4640.36962890625 ;
vdfb("c_ForestFish","a_FoodProc","CHN") = 35060.546875 ;
vdfb("c_ForestFish","a_FoodProc","JPN") = 7120.0546875 ;
vdfb("c_ForestFish","a_FoodProc","IND") = 4597.53662109375 ;
vdfb("c_ForestFish","a_FoodProc","SSA") = 8890.2080078125 ;
vdfb("c_ForestFish","a_FoodProc","ROW") = 39067.98046875 ;
vdfb("c_ForestFish","a_Energy","USA") = 25.4498538970947 ;
vdfb("c_ForestFish","a_Energy","EU_28") = 628.307189941406 ;
vdfb("c_ForestFish","a_Energy","CHN") = 239.221343994141 ;
vdfb("c_ForestFish","a_Energy","JPN") = 1.08040225505829 ;
vdfb("c_ForestFish","a_Energy","IND") = 92.5662841796875 ;
vdfb("c_ForestFish","a_Energy","SSA") = 36.5171585083008 ;
vdfb("c_ForestFish","a_Energy","ROW") = 935.179565429688 ;
vdfb("c_ForestFish","a_Textiles","USA") = 329.819854736328 ;
vdfb("c_ForestFish","a_Textiles","EU_28") = 487.290985107422 ;
vdfb("c_ForestFish","a_Textiles","CHN") = 989.121215820312 ;
vdfb("c_ForestFish","a_Textiles","JPN") = 9.09656715393066 ;
vdfb("c_ForestFish","a_Textiles","IND") = 55.5190620422363 ;
vdfb("c_ForestFish","a_Textiles","SSA") = 145.357452392578 ;
vdfb("c_ForestFish","a_Textiles","ROW") = 1299.25036621094 ;
vdfb("c_ForestFish","a_Chem","USA") = 248.217300415039 ;
vdfb("c_ForestFish","a_Chem","EU_28") = 696.150939941406 ;
vdfb("c_ForestFish","a_Chem","CHN") = 16601.12890625 ;
vdfb("c_ForestFish","a_Chem","JPN") = 56.5361289978027 ;
vdfb("c_ForestFish","a_Chem","IND") = 476.046936035156 ;
vdfb("c_ForestFish","a_Chem","SSA") = 351.167297363281 ;
vdfb("c_ForestFish","a_Chem","ROW") = 2862.02026367188 ;
vdfb("c_ForestFish","a_Manuf","USA") = 20384.33984375 ;
vdfb("c_ForestFish","a_Manuf","EU_28") = 23638.5625 ;
vdfb("c_ForestFish","a_Manuf","CHN") = 36153.4140625 ;
vdfb("c_ForestFish","a_Manuf","JPN") = 2951.6875 ;
vdfb("c_ForestFish","a_Manuf","IND") = 8729.51171875 ;
vdfb("c_ForestFish","a_Manuf","SSA") = 4460.51416015625 ;
vdfb("c_ForestFish","a_Manuf","ROW") = 50676.39453125 ;
vdfb("c_ForestFish","a_ForestFish","USA") = 833.450500488281 ;
vdfb("c_ForestFish","a_ForestFish","EU_28") = 10116.216796875 ;
vdfb("c_ForestFish","a_ForestFish","CHN") = 12007.5458984375 ;
vdfb("c_ForestFish","a_ForestFish","JPN") = 991.666809082031 ;
vdfb("c_ForestFish","a_ForestFish","IND") = 962.907531738281 ;
vdfb("c_ForestFish","a_ForestFish","SSA") = 520.668212890625 ;
vdfb("c_ForestFish","a_ForestFish","ROW") = 21619.5703125 ;
vdfb("c_ForestFish","a_Svces","USA") = 2923.1484375 ;
vdfb("c_ForestFish","a_Svces","EU_28") = 8025.8974609375 ;
vdfb("c_ForestFish","a_Svces","CHN") = 38925.55078125 ;
vdfb("c_ForestFish","a_Svces","JPN") = 3165.3935546875 ;
vdfb("c_ForestFish","a_Svces","IND") = 10758.3916015625 ;
vdfb("c_ForestFish","a_Svces","SSA") = 4567.02490234375 ;
vdfb("c_ForestFish","a_Svces","ROW") = 29708.15234375 ;
vdfb("c_Svces","a_Rice","USA") = 2006.36083984375 ;
vdfb("c_Svces","a_Rice","EU_28") = 1190.2734375 ;
vdfb("c_Svces","a_Rice","CHN") = 43063.55859375 ;
vdfb("c_Svces","a_Rice","JPN") = 6070.34033203125 ;
vdfb("c_Svces","a_Rice","IND") = 6847.98779296875 ;
vdfb("c_Svces","a_Rice","SSA") = 2300.64770507812 ;
vdfb("c_Svces","a_Rice","ROW") = 23546.650390625 ;
vdfb("c_Svces","a_Crops","USA") = 49918.50390625 ;
vdfb("c_Svces","a_Crops","EU_28") = 37114.28515625 ;
vdfb("c_Svces","a_Crops","CHN") = 15859.544921875 ;
vdfb("c_Svces","a_Crops","JPN") = 3678.79956054688 ;
vdfb("c_Svces","a_Crops","IND") = 8650.04296875 ;
vdfb("c_Svces","a_Crops","SSA") = 25605.25390625 ;
vdfb("c_Svces","a_Crops","ROW") = 83489.234375 ;
vdfb("c_Svces","a_Livestock","USA") = 46412.2265625 ;
vdfb("c_Svces","a_Livestock","EU_28") = 17841.26171875 ;
vdfb("c_Svces","a_Livestock","CHN") = 18919.712890625 ;
vdfb("c_Svces","a_Livestock","JPN") = 5392.28466796875 ;
vdfb("c_Svces","a_Livestock","IND") = 11958.78515625 ;
vdfb("c_Svces","a_Livestock","SSA") = 5442.01708984375 ;
vdfb("c_Svces","a_Livestock","ROW") = 54192.41796875 ;
vdfb("c_Svces","a_FoodProc","USA") = 200828.78125 ;
vdfb("c_Svces","a_FoodProc","EU_28") = 325746 ;
vdfb("c_Svces","a_FoodProc","CHN") = 173563.5 ;
vdfb("c_Svces","a_FoodProc","JPN") = 54343.3359375 ;
vdfb("c_Svces","a_FoodProc","IND") = 47598.86328125 ;
vdfb("c_Svces","a_FoodProc","SSA") = 54182.98046875 ;
vdfb("c_Svces","a_FoodProc","ROW") = 378875.71875 ;
vdfb("c_Svces","a_Energy","USA") = 233655.296875 ;
vdfb("c_Svces","a_Energy","EU_28") = 140294.734375 ;
vdfb("c_Svces","a_Energy","CHN") = 144137.5 ;
vdfb("c_Svces","a_Energy","JPN") = 71626.4765625 ;
vdfb("c_Svces","a_Energy","IND") = 55008.75 ;
vdfb("c_Svces","a_Energy","SSA") = 34993.18359375 ;
vdfb("c_Svces","a_Energy","ROW") = 464112.59375 ;
vdfb("c_Svces","a_Textiles","USA") = 56692.55078125 ;
vdfb("c_Svces","a_Textiles","EU_28") = 89219.875 ;
vdfb("c_Svces","a_Textiles","CHN") = 166683.375 ;
vdfb("c_Svces","a_Textiles","JPN") = 7351.48046875 ;
vdfb("c_Svces","a_Textiles","IND") = 43133.671875 ;
vdfb("c_Svces","a_Textiles","SSA") = 17649.9921875 ;
vdfb("c_Svces","a_Textiles","ROW") = 122702.765625 ;
vdfb("c_Svces","a_Chem","USA") = 234508.4375 ;
vdfb("c_Svces","a_Chem","EU_28") = 283047.4375 ;
vdfb("c_Svces","a_Chem","CHN") = 269158.46875 ;
vdfb("c_Svces","a_Chem","JPN") = 82129.6328125 ;
vdfb("c_Svces","a_Chem","IND") = 23410.615234375 ;
vdfb("c_Svces","a_Chem","SSA") = 24243.947265625 ;
vdfb("c_Svces","a_Chem","ROW") = 256399.90625 ;
vdfb("c_Svces","a_Manuf","USA") = 962668.9375 ;
vdfb("c_Svces","a_Manuf","EU_28") = 1138083.875 ;
vdfb("c_Svces","a_Manuf","CHN") = 1170782.75 ;
vdfb("c_Svces","a_Manuf","JPN") = 353197.65625 ;
vdfb("c_Svces","a_Manuf","IND") = 114309.421875 ;
vdfb("c_Svces","a_Manuf","SSA") = 95549.8515625 ;
vdfb("c_Svces","a_Manuf","ROW") = 1076334 ;
vdfb("c_Svces","a_ForestFish","USA") = 12423.1376953125 ;
vdfb("c_Svces","a_ForestFish","EU_28") = 10908.1650390625 ;
vdfb("c_Svces","a_ForestFish","CHN") = 22381.59765625 ;
vdfb("c_Svces","a_ForestFish","JPN") = 2615.59594726562 ;
vdfb("c_Svces","a_ForestFish","IND") = 3889.69995117188 ;
vdfb("c_Svces","a_ForestFish","SSA") = 8101.6611328125 ;
vdfb("c_Svces","a_ForestFish","ROW") = 33165.234375 ;
vdfb("c_Svces","a_Svces","USA") = 5598527.5 ;
vdfb("c_Svces","a_Svces","EU_28") = 7073943 ;
vdfb("c_Svces","a_Svces","CHN") = 2479411.75 ;
vdfb("c_Svces","a_Svces","JPN") = 1480931.75 ;
vdfb("c_Svces","a_Svces","IND") = 342274.09375 ;
vdfb("c_Svces","a_Svces","SSA") = 304258.0625 ;
vdfb("c_Svces","a_Svces","ROW") = 5825014.5 ;
parameter vdfp(*,*,*) ;
vdfp("c_Rice","a_Rice","USA") = 291.976745605469 ;
vdfp("c_Rice","a_Rice","EU_28") = 558.667236328125 ;
vdfp("c_Rice","a_Rice","CHN") = 77196.2265625 ;
vdfp("c_Rice","a_Rice","JPN") = 14504.4462890625 ;
vdfp("c_Rice","a_Rice","IND") = 34313.68359375 ;
vdfp("c_Rice","a_Rice","SSA") = 5253.83984375 ;
vdfp("c_Rice","a_Rice","ROW") = 108225.7265625 ;
vdfp("c_Rice","a_Crops","USA") = 73.7741775512695 ;
vdfp("c_Rice","a_Crops","EU_28") = 122.018196105957 ;
vdfp("c_Rice","a_Crops","CHN") = 74.2559814453125 ;
vdfp("c_Rice","a_Crops","JPN") = 65.4972152709961 ;
vdfp("c_Rice","a_Crops","IND") = 2133.75927734375 ;
vdfp("c_Rice","a_Crops","SSA") = 25.6211929321289 ;
vdfp("c_Rice","a_Crops","ROW") = 1307.203125 ;
vdfp("c_Rice","a_Livestock","USA") = 335.159393310547 ;
vdfp("c_Rice","a_Livestock","EU_28") = 34.5060958862305 ;
vdfp("c_Rice","a_Livestock","CHN") = 4393.64599609375 ;
vdfp("c_Rice","a_Livestock","JPN") = 161.775924682617 ;
vdfp("c_Rice","a_Livestock","IND") = 905.013549804688 ;
vdfp("c_Rice","a_Livestock","SSA") = 176.197830200195 ;
vdfp("c_Rice","a_Livestock","ROW") = 6131.45947265625 ;
vdfp("c_Rice","a_FoodProc","USA") = 1809.90185546875 ;
vdfp("c_Rice","a_FoodProc","EU_28") = 335.100769042969 ;
vdfp("c_Rice","a_FoodProc","CHN") = 50616.48046875 ;
vdfp("c_Rice","a_FoodProc","JPN") = 3719.6298828125 ;
vdfp("c_Rice","a_FoodProc","IND") = 3680.60205078125 ;
vdfp("c_Rice","a_FoodProc","SSA") = 831.731079101562 ;
vdfp("c_Rice","a_FoodProc","ROW") = 12184.11328125 ;
vdfp("c_Rice","a_Energy","USA") = 0.445573210716248 ;
vdfp("c_Rice","a_Energy","EU_28") = 0.879396319389343 ;
vdfp("c_Rice","a_Energy","CHN") = 7.55492830276489 ;
vdfp("c_Rice","a_Energy","JPN") = 0.0297960638999939 ;
vdfp("c_Rice","a_Energy","IND") = 1.8790522813797 ;
vdfp("c_Rice","a_Energy","SSA") = 2.85542678833008 ;
vdfp("c_Rice","a_Energy","ROW") = 37.3050003051758 ;
vdfp("c_Rice","a_Textiles","USA") = 1.67062473297119 ;
vdfp("c_Rice","a_Textiles","EU_28") = 1.71110105514526 ;
vdfp("c_Rice","a_Textiles","CHN") = 828.521545410156 ;
vdfp("c_Rice","a_Textiles","JPN") = 0.134247869253159 ;
vdfp("c_Rice","a_Textiles","IND") = 1.77904284000397 ;
vdfp("c_Rice","a_Textiles","SSA") = 5.67010450363159 ;
vdfp("c_Rice","a_Textiles","ROW") = 1256.15930175781 ;
vdfp("c_Rice","a_Chem","USA") = 63.5612754821777 ;
vdfp("c_Rice","a_Chem","EU_28") = 5.54858255386353 ;
vdfp("c_Rice","a_Chem","CHN") = 5403.2509765625 ;
vdfp("c_Rice","a_Chem","JPN") = 12.6708745956421 ;
vdfp("c_Rice","a_Chem","IND") = 18.1634082794189 ;
vdfp("c_Rice","a_Chem","SSA") = 4.68609523773193 ;
vdfp("c_Rice","a_Chem","ROW") = 281.464599609375 ;
vdfp("c_Rice","a_Manuf","USA") = 2.77316856384277 ;
vdfp("c_Rice","a_Manuf","EU_28") = 3.15392351150513 ;
vdfp("c_Rice","a_Manuf","CHN") = 2606.23217773438 ;
vdfp("c_Rice","a_Manuf","JPN") = 46.3559303283691 ;
vdfp("c_Rice","a_Manuf","IND") = 7.16424083709717 ;
vdfp("c_Rice","a_Manuf","SSA") = 11.8058633804321 ;
vdfp("c_Rice","a_Manuf","ROW") = 1015.46374511719 ;
vdfp("c_Rice","a_ForestFish","USA") = 3.15755176544189 ;
vdfp("c_Rice","a_ForestFish","EU_28") = 2.30093145370483 ;
vdfp("c_Rice","a_ForestFish","CHN") = 2776.86767578125 ;
vdfp("c_Rice","a_ForestFish","JPN") = 19.9607620239258 ;
vdfp("c_Rice","a_ForestFish","IND") = 0.58220636844635 ;
vdfp("c_Rice","a_ForestFish","SSA") = 1.42236387729645 ;
vdfp("c_Rice","a_ForestFish","ROW") = 674.221557617188 ;
vdfp("c_Rice","a_Svces","USA") = 367.657379150391 ;
vdfp("c_Rice","a_Svces","EU_28") = 526.064208984375 ;
vdfp("c_Rice","a_Svces","CHN") = 12902.056640625 ;
vdfp("c_Rice","a_Svces","JPN") = 3741.30737304688 ;
vdfp("c_Rice","a_Svces","IND") = 2375.26196289062 ;
vdfp("c_Rice","a_Svces","SSA") = 275.361419677734 ;
vdfp("c_Rice","a_Svces","ROW") = 13773.123046875 ;
vdfp("c_Crops","a_Rice","USA") = 300.485107421875 ;
vdfp("c_Crops","a_Rice","EU_28") = 8.63582324981689 ;
vdfp("c_Crops","a_Rice","CHN") = 675.337463378906 ;
vdfp("c_Crops","a_Rice","JPN") = 10.6544218063354 ;
vdfp("c_Crops","a_Rice","IND") = 246.437377929688 ;
vdfp("c_Crops","a_Rice","SSA") = 333.690490722656 ;
vdfp("c_Crops","a_Rice","ROW") = 2396.63208007812 ;
vdfp("c_Crops","a_Crops","USA") = 2547.16088867188 ;
vdfp("c_Crops","a_Crops","EU_28") = 6906.77001953125 ;
vdfp("c_Crops","a_Crops","CHN") = 30817.208984375 ;
vdfp("c_Crops","a_Crops","JPN") = 235.510864257812 ;
vdfp("c_Crops","a_Crops","IND") = 2556.55810546875 ;
vdfp("c_Crops","a_Crops","SSA") = 11998.2509765625 ;
vdfp("c_Crops","a_Crops","ROW") = 55710.69140625 ;
vdfp("c_Crops","a_Livestock","USA") = 25267.8515625 ;
vdfp("c_Crops","a_Livestock","EU_28") = 11152.3955078125 ;
vdfp("c_Crops","a_Livestock","CHN") = 14339.119140625 ;
vdfp("c_Crops","a_Livestock","JPN") = 801.112487792969 ;
vdfp("c_Crops","a_Livestock","IND") = 12472.666015625 ;
vdfp("c_Crops","a_Livestock","SSA") = 2260.359375 ;
vdfp("c_Crops","a_Livestock","ROW") = 46104.765625 ;
vdfp("c_Crops","a_FoodProc","USA") = 39593.10546875 ;
vdfp("c_Crops","a_FoodProc","EU_28") = 38882.69921875 ;
vdfp("c_Crops","a_FoodProc","CHN") = 143458.03125 ;
vdfp("c_Crops","a_FoodProc","JPN") = 3700.23168945312 ;
vdfp("c_Crops","a_FoodProc","IND") = 45603.40625 ;
vdfp("c_Crops","a_FoodProc","SSA") = 20513.240234375 ;
vdfp("c_Crops","a_FoodProc","ROW") = 217364.984375 ;
vdfp("c_Crops","a_Energy","USA") = 7.17054176330566 ;
vdfp("c_Crops","a_Energy","EU_28") = 85.4076309204102 ;
vdfp("c_Crops","a_Energy","CHN") = 19.5574760437012 ;
vdfp("c_Crops","a_Energy","JPN") = 0.217278733849525 ;
vdfp("c_Crops","a_Energy","IND") = 129.841827392578 ;
vdfp("c_Crops","a_Energy","SSA") = 40.5141296386719 ;
vdfp("c_Crops","a_Energy","ROW") = 283.534881591797 ;
vdfp("c_Crops","a_Textiles","USA") = 1361.23425292969 ;
vdfp("c_Crops","a_Textiles","EU_28") = 940.94677734375 ;
vdfp("c_Crops","a_Textiles","CHN") = 20660.046875 ;
vdfp("c_Crops","a_Textiles","JPN") = 143.424774169922 ;
vdfp("c_Crops","a_Textiles","IND") = 5606.455078125 ;
vdfp("c_Crops","a_Textiles","SSA") = 2420.34814453125 ;
vdfp("c_Crops","a_Textiles","ROW") = 21803.7734375 ;
vdfp("c_Crops","a_Chem","USA") = 1007.86920166016 ;
vdfp("c_Crops","a_Chem","EU_28") = 960.132934570312 ;
vdfp("c_Crops","a_Chem","CHN") = 12434.4892578125 ;
vdfp("c_Crops","a_Chem","JPN") = 1393.63598632812 ;
vdfp("c_Crops","a_Chem","IND") = 2412.509765625 ;
vdfp("c_Crops","a_Chem","SSA") = 626.201416015625 ;
vdfp("c_Crops","a_Chem","ROW") = 9727.5283203125 ;
vdfp("c_Crops","a_Manuf","USA") = 63.8493423461914 ;
vdfp("c_Crops","a_Manuf","EU_28") = 206.72785949707 ;
vdfp("c_Crops","a_Manuf","CHN") = 6541.43017578125 ;
vdfp("c_Crops","a_Manuf","JPN") = 35.5438003540039 ;
vdfp("c_Crops","a_Manuf","IND") = 281.795440673828 ;
vdfp("c_Crops","a_Manuf","SSA") = 1977.14379882812 ;
vdfp("c_Crops","a_Manuf","ROW") = 3015.91821289062 ;
vdfp("c_Crops","a_ForestFish","USA") = 77.9287338256836 ;
vdfp("c_Crops","a_ForestFish","EU_28") = 285.102386474609 ;
vdfp("c_Crops","a_ForestFish","CHN") = 1739.68029785156 ;
vdfp("c_Crops","a_ForestFish","JPN") = 0.490724116563797 ;
vdfp("c_Crops","a_ForestFish","IND") = 8.63023471832275 ;
vdfp("c_Crops","a_ForestFish","SSA") = 127.979225158691 ;
vdfp("c_Crops","a_ForestFish","ROW") = 2747.17749023438 ;
vdfp("c_Crops","a_Svces","USA") = 11943.1572265625 ;
vdfp("c_Crops","a_Svces","EU_28") = 7203.857421875 ;
vdfp("c_Crops","a_Svces","CHN") = 18298.087890625 ;
vdfp("c_Crops","a_Svces","JPN") = 2611.24267578125 ;
vdfp("c_Crops","a_Svces","IND") = 10180.9111328125 ;
vdfp("c_Crops","a_Svces","SSA") = 3094.90893554688 ;
vdfp("c_Crops","a_Svces","ROW") = 31850.775390625 ;
vdfp("c_Livestock","a_Rice","USA") = 4.72896003723145 ;
vdfp("c_Livestock","a_Rice","EU_28") = 13.1807928085327 ;
vdfp("c_Livestock","a_Rice","CHN") = 5198.8232421875 ;
vdfp("c_Livestock","a_Rice","JPN") = 70.4898300170898 ;
vdfp("c_Livestock","a_Rice","IND") = 2386.46508789062 ;
vdfp("c_Livestock","a_Rice","SSA") = 199.969024658203 ;
vdfp("c_Livestock","a_Rice","ROW") = 2256.91259765625 ;
vdfp("c_Livestock","a_Crops","USA") = 77.1852798461914 ;
vdfp("c_Livestock","a_Crops","EU_28") = 1005.91009521484 ;
vdfp("c_Livestock","a_Crops","CHN") = 126.745498657227 ;
vdfp("c_Livestock","a_Crops","JPN") = 103.820869445801 ;
vdfp("c_Livestock","a_Crops","IND") = 3044.58056640625 ;
vdfp("c_Livestock","a_Crops","SSA") = 197.954147338867 ;
vdfp("c_Livestock","a_Crops","ROW") = 9809.498046875 ;
vdfp("c_Livestock","a_Livestock","USA") = 6590.32861328125 ;
vdfp("c_Livestock","a_Livestock","EU_28") = 2361.1298828125 ;
vdfp("c_Livestock","a_Livestock","CHN") = 29498.431640625 ;
vdfp("c_Livestock","a_Livestock","JPN") = 607.28515625 ;
vdfp("c_Livestock","a_Livestock","IND") = 217.237731933594 ;
vdfp("c_Livestock","a_Livestock","SSA") = 1515.71569824219 ;
vdfp("c_Livestock","a_Livestock","ROW") = 48689.3359375 ;
vdfp("c_Livestock","a_FoodProc","USA") = 137083.09375 ;
vdfp("c_Livestock","a_FoodProc","EU_28") = 114779.7421875 ;
vdfp("c_Livestock","a_FoodProc","CHN") = 119395.734375 ;
vdfp("c_Livestock","a_FoodProc","JPN") = 17200.318359375 ;
vdfp("c_Livestock","a_FoodProc","IND") = 7387.53271484375 ;
vdfp("c_Livestock","a_FoodProc","SSA") = 27313.9921875 ;
vdfp("c_Livestock","a_FoodProc","ROW") = 279689.15625 ;
vdfp("c_Livestock","a_Energy","USA") = 0.711327493190765 ;
vdfp("c_Livestock","a_Energy","EU_28") = 46.0766067504883 ;
vdfp("c_Livestock","a_Energy","CHN") = 0.592834830284119 ;
vdfp("c_Livestock","a_Energy","JPN") = 0.275604754686356 ;
vdfp("c_Livestock","a_Energy","IND") = 16.8853645324707 ;
vdfp("c_Livestock","a_Energy","SSA") = 0.309465229511261 ;
vdfp("c_Livestock","a_Energy","ROW") = 134.015777587891 ;
vdfp("c_Livestock","a_Textiles","USA") = 1313.37133789062 ;
vdfp("c_Livestock","a_Textiles","EU_28") = 278.255645751953 ;
vdfp("c_Livestock","a_Textiles","CHN") = 20738.642578125 ;
vdfp("c_Livestock","a_Textiles","JPN") = 14.9766998291016 ;
vdfp("c_Livestock","a_Textiles","IND") = 2009.53503417969 ;
vdfp("c_Livestock","a_Textiles","SSA") = 463.310424804688 ;
vdfp("c_Livestock","a_Textiles","ROW") = 7555.9208984375 ;
vdfp("c_Livestock","a_Chem","USA") = 290.324768066406 ;
vdfp("c_Livestock","a_Chem","EU_28") = 930.78955078125 ;
vdfp("c_Livestock","a_Chem","CHN") = 21243.712890625 ;
vdfp("c_Livestock","a_Chem","JPN") = 18.2219944000244 ;
vdfp("c_Livestock","a_Chem","IND") = 531.569519042969 ;
vdfp("c_Livestock","a_Chem","SSA") = 94.0389862060547 ;
vdfp("c_Livestock","a_Chem","ROW") = 1787.52172851562 ;
vdfp("c_Livestock","a_Manuf","USA") = 31.296314239502 ;
vdfp("c_Livestock","a_Manuf","EU_28") = 107.857765197754 ;
vdfp("c_Livestock","a_Manuf","CHN") = 2787.24536132812 ;
vdfp("c_Livestock","a_Manuf","JPN") = 1.67884683609009 ;
vdfp("c_Livestock","a_Manuf","IND") = 104.539588928223 ;
vdfp("c_Livestock","a_Manuf","SSA") = 101.331436157227 ;
vdfp("c_Livestock","a_Manuf","ROW") = 2410.55883789062 ;
vdfp("c_Livestock","a_ForestFish","USA") = 252.353363037109 ;
vdfp("c_Livestock","a_ForestFish","EU_28") = 91.6229019165039 ;
vdfp("c_Livestock","a_ForestFish","CHN") = 146.292907714844 ;
vdfp("c_Livestock","a_ForestFish","JPN") = 0.404030323028564 ;
vdfp("c_Livestock","a_ForestFish","IND") = 0.676277160644531 ;
vdfp("c_Livestock","a_ForestFish","SSA") = 109.318031311035 ;
vdfp("c_Livestock","a_ForestFish","ROW") = 574.411987304688 ;
vdfp("c_Livestock","a_Svces","USA") = 8182.48974609375 ;
vdfp("c_Livestock","a_Svces","EU_28") = 5049.26513671875 ;
vdfp("c_Livestock","a_Svces","CHN") = 17587.2421875 ;
vdfp("c_Livestock","a_Svces","JPN") = 1677.99011230469 ;
vdfp("c_Livestock","a_Svces","IND") = 8855.3955078125 ;
vdfp("c_Livestock","a_Svces","SSA") = 1887.83898925781 ;
vdfp("c_Livestock","a_Svces","ROW") = 25074.994140625 ;
vdfp("c_FoodProc","a_Rice","USA") = 5.85541915893555 ;
vdfp("c_FoodProc","a_Rice","EU_28") = 24.0926380157471 ;
vdfp("c_FoodProc","a_Rice","CHN") = 1527.63537597656 ;
vdfp("c_FoodProc","a_Rice","JPN") = 2.25879526138306 ;
vdfp("c_FoodProc","a_Rice","IND") = 75.9545364379883 ;
vdfp("c_FoodProc","a_Rice","SSA") = 210.321243286133 ;
vdfp("c_FoodProc","a_Rice","ROW") = 861.881896972656 ;
vdfp("c_FoodProc","a_Crops","USA") = 2.97670888900757 ;
vdfp("c_FoodProc","a_Crops","EU_28") = 2126.82202148438 ;
vdfp("c_FoodProc","a_Crops","CHN") = 727.882019042969 ;
vdfp("c_FoodProc","a_Crops","JPN") = 25.2454566955566 ;
vdfp("c_FoodProc","a_Crops","IND") = 71.6179122924805 ;
vdfp("c_FoodProc","a_Crops","SSA") = 1640.25756835938 ;
vdfp("c_FoodProc","a_Crops","ROW") = 4879.93798828125 ;
vdfp("c_FoodProc","a_Livestock","USA") = 42437.25 ;
vdfp("c_FoodProc","a_Livestock","EU_28") = 32036.458984375 ;
vdfp("c_FoodProc","a_Livestock","CHN") = 105661.515625 ;
vdfp("c_FoodProc","a_Livestock","JPN") = 7865.005859375 ;
vdfp("c_FoodProc","a_Livestock","IND") = 1459.84594726562 ;
vdfp("c_FoodProc","a_Livestock","SSA") = 4257.25048828125 ;
vdfp("c_FoodProc","a_Livestock","ROW") = 71524.046875 ;
vdfp("c_FoodProc","a_FoodProc","USA") = 139186.6875 ;
vdfp("c_FoodProc","a_FoodProc","EU_28") = 241736.0625 ;
vdfp("c_FoodProc","a_FoodProc","CHN") = 363598.71875 ;
vdfp("c_FoodProc","a_FoodProc","JPN") = 45215.12890625 ;
vdfp("c_FoodProc","a_FoodProc","IND") = 22185.619140625 ;
vdfp("c_FoodProc","a_FoodProc","SSA") = 29149.427734375 ;
vdfp("c_FoodProc","a_FoodProc","ROW") = 373474.21875 ;
vdfp("c_FoodProc","a_Energy","USA") = 100.225257873535 ;
vdfp("c_FoodProc","a_Energy","EU_28") = 752.604370117188 ;
vdfp("c_FoodProc","a_Energy","CHN") = 4924.93798828125 ;
vdfp("c_FoodProc","a_Energy","JPN") = 2.5785961151123 ;
vdfp("c_FoodProc","a_Energy","IND") = 142.281753540039 ;
vdfp("c_FoodProc","a_Energy","SSA") = 45.5220336914062 ;
vdfp("c_FoodProc","a_Energy","ROW") = 1329.05493164062 ;
vdfp("c_FoodProc","a_Textiles","USA") = 1244.53662109375 ;
vdfp("c_FoodProc","a_Textiles","EU_28") = 2937.82080078125 ;
vdfp("c_FoodProc","a_Textiles","CHN") = 26146.36328125 ;
vdfp("c_FoodProc","a_Textiles","JPN") = 134.589660644531 ;
vdfp("c_FoodProc","a_Textiles","IND") = 179.614181518555 ;
vdfp("c_FoodProc","a_Textiles","SSA") = 1146.28771972656 ;
vdfp("c_FoodProc","a_Textiles","ROW") = 7634.0302734375 ;
vdfp("c_FoodProc","a_Chem","USA") = 2910.88232421875 ;
vdfp("c_FoodProc","a_Chem","EU_28") = 14116.318359375 ;
vdfp("c_FoodProc","a_Chem","CHN") = 53087.8984375 ;
vdfp("c_FoodProc","a_Chem","JPN") = 1192.71850585938 ;
vdfp("c_FoodProc","a_Chem","IND") = 1812.25122070312 ;
vdfp("c_FoodProc","a_Chem","SSA") = 979.837829589844 ;
vdfp("c_FoodProc","a_Chem","ROW") = 12003.654296875 ;
vdfp("c_FoodProc","a_Manuf","USA") = 1534.20849609375 ;
vdfp("c_FoodProc","a_Manuf","EU_28") = 4283.8740234375 ;
vdfp("c_FoodProc","a_Manuf","CHN") = 41779.9453125 ;
vdfp("c_FoodProc","a_Manuf","JPN") = 242.369781494141 ;
vdfp("c_FoodProc","a_Manuf","IND") = 489.899566650391 ;
vdfp("c_FoodProc","a_Manuf","SSA") = 941.531921386719 ;
vdfp("c_FoodProc","a_Manuf","ROW") = 8863.9619140625 ;
vdfp("c_FoodProc","a_ForestFish","USA") = 927.618530273438 ;
vdfp("c_FoodProc","a_ForestFish","EU_28") = 605.660278320312 ;
vdfp("c_FoodProc","a_ForestFish","CHN") = 25680.732421875 ;
vdfp("c_FoodProc","a_ForestFish","JPN") = 1014.61187744141 ;
vdfp("c_FoodProc","a_ForestFish","IND") = 54.5558815002441 ;
vdfp("c_FoodProc","a_ForestFish","SSA") = 355.872985839844 ;
vdfp("c_FoodProc","a_ForestFish","ROW") = 8836.6123046875 ;
vdfp("c_FoodProc","a_Svces","USA") = 204377.5 ;
vdfp("c_FoodProc","a_Svces","EU_28") = 213650.5 ;
vdfp("c_FoodProc","a_Svces","CHN") = 214839.78125 ;
vdfp("c_FoodProc","a_Svces","JPN") = 48686.96484375 ;
vdfp("c_FoodProc","a_Svces","IND") = 11649.4755859375 ;
vdfp("c_FoodProc","a_Svces","SSA") = 17048.244140625 ;
vdfp("c_FoodProc","a_Svces","ROW") = 268345.3125 ;
vdfp("c_Energy","a_Rice","USA") = 353.029693603516 ;
vdfp("c_Energy","a_Rice","EU_28") = 183.81982421875 ;
vdfp("c_Energy","a_Rice","CHN") = 6444.44189453125 ;
vdfp("c_Energy","a_Rice","JPN") = 491.597351074219 ;
vdfp("c_Energy","a_Rice","IND") = 7303.482421875 ;
vdfp("c_Energy","a_Rice","SSA") = 25.7527694702148 ;
vdfp("c_Energy","a_Rice","ROW") = 3619.20288085938 ;
vdfp("c_Energy","a_Crops","USA") = 9267.3525390625 ;
vdfp("c_Energy","a_Crops","EU_28") = 14295.2607421875 ;
vdfp("c_Energy","a_Crops","CHN") = 10943.3095703125 ;
vdfp("c_Energy","a_Crops","JPN") = 770.403747558594 ;
vdfp("c_Energy","a_Crops","IND") = 30664.12890625 ;
vdfp("c_Energy","a_Crops","SSA") = 1020.46636962891 ;
vdfp("c_Energy","a_Crops","ROW") = 34712.32421875 ;
vdfp("c_Energy","a_Livestock","USA") = 5963.826171875 ;
vdfp("c_Energy","a_Livestock","EU_28") = 5023.53466796875 ;
vdfp("c_Energy","a_Livestock","CHN") = 2857.46020507812 ;
vdfp("c_Energy","a_Livestock","JPN") = 404.676239013672 ;
vdfp("c_Energy","a_Livestock","IND") = 1071.64147949219 ;
vdfp("c_Energy","a_Livestock","SSA") = 719.368041992188 ;
vdfp("c_Energy","a_Livestock","ROW") = 17583.09765625 ;
vdfp("c_Energy","a_FoodProc","USA") = 14320.6396484375 ;
vdfp("c_Energy","a_FoodProc","EU_28") = 28831.70703125 ;
vdfp("c_Energy","a_FoodProc","CHN") = 12788.4833984375 ;
vdfp("c_Energy","a_FoodProc","JPN") = 7764.08447265625 ;
vdfp("c_Energy","a_FoodProc","IND") = 4773.74658203125 ;
vdfp("c_Energy","a_FoodProc","SSA") = 1258.82971191406 ;
vdfp("c_Energy","a_FoodProc","ROW") = 40363.2109375 ;
vdfp("c_Energy","a_Energy","USA") = 504419.6875 ;
vdfp("c_Energy","a_Energy","EU_28") = 214474.734375 ;
vdfp("c_Energy","a_Energy","CHN") = 525769.0625 ;
vdfp("c_Energy","a_Energy","JPN") = 79980.140625 ;
vdfp("c_Energy","a_Energy","IND") = 129041.0390625 ;
vdfp("c_Energy","a_Energy","SSA") = 31562.98828125 ;
vdfp("c_Energy","a_Energy","ROW") = 1321885.875 ;
vdfp("c_Energy","a_Textiles","USA") = 3102.69458007812 ;
vdfp("c_Energy","a_Textiles","EU_28") = 6116.12744140625 ;
vdfp("c_Energy","a_Textiles","CHN") = 22501.439453125 ;
vdfp("c_Energy","a_Textiles","JPN") = 2057.04931640625 ;
vdfp("c_Energy","a_Textiles","IND") = 9175.125 ;
vdfp("c_Energy","a_Textiles","SSA") = 480.257873535156 ;
vdfp("c_Energy","a_Textiles","ROW") = 17172.73828125 ;
vdfp("c_Energy","a_Chem","USA") = 69033.2578125 ;
vdfp("c_Energy","a_Chem","EU_28") = 122714.1015625 ;
vdfp("c_Energy","a_Chem","CHN") = 153984.28125 ;
vdfp("c_Energy","a_Chem","JPN") = 63438.7578125 ;
vdfp("c_Energy","a_Chem","IND") = 36592.734375 ;
vdfp("c_Energy","a_Chem","SSA") = 4583.12109375 ;
vdfp("c_Energy","a_Chem","ROW") = 279623.65625 ;
vdfp("c_Energy","a_Manuf","USA") = 83820.7421875 ;
vdfp("c_Energy","a_Manuf","EU_28") = 149337.609375 ;
vdfp("c_Energy","a_Manuf","CHN") = 336896.21875 ;
vdfp("c_Energy","a_Manuf","JPN") = 66148.1015625 ;
vdfp("c_Energy","a_Manuf","IND") = 77708.1484375 ;
vdfp("c_Energy","a_Manuf","SSA") = 17064.19921875 ;
vdfp("c_Energy","a_Manuf","ROW") = 339566.15625 ;
vdfp("c_Energy","a_ForestFish","USA") = 1403.31079101562 ;
vdfp("c_Energy","a_ForestFish","EU_28") = 4670.8876953125 ;
vdfp("c_Energy","a_ForestFish","CHN") = 6395.48779296875 ;
vdfp("c_Energy","a_ForestFish","JPN") = 1993.43298339844 ;
vdfp("c_Energy","a_ForestFish","IND") = 4488.111328125 ;
vdfp("c_Energy","a_ForestFish","SSA") = 463.337371826172 ;
vdfp("c_Energy","a_ForestFish","ROW") = 13846.8681640625 ;
vdfp("c_Energy","a_Svces","USA") = 506446.875 ;
vdfp("c_Energy","a_Svces","EU_28") = 507086.4375 ;
vdfp("c_Energy","a_Svces","CHN") = 237557.15625 ;
vdfp("c_Energy","a_Svces","JPN") = 180125.25 ;
vdfp("c_Energy","a_Svces","IND") = 115977.046875 ;
vdfp("c_Energy","a_Svces","SSA") = 29151.630859375 ;
vdfp("c_Energy","a_Svces","ROW") = 721774 ;
vdfp("c_Textiles","a_Rice","USA") = 53.2339744567871 ;
vdfp("c_Textiles","a_Rice","EU_28") = 8.76307201385498 ;
vdfp("c_Textiles","a_Rice","CHN") = 739.074157714844 ;
vdfp("c_Textiles","a_Rice","JPN") = 29.632999420166 ;
vdfp("c_Textiles","a_Rice","IND") = 316.238586425781 ;
vdfp("c_Textiles","a_Rice","SSA") = 28.542387008667 ;
vdfp("c_Textiles","a_Rice","ROW") = 222.103332519531 ;
vdfp("c_Textiles","a_Crops","USA") = 812.823608398438 ;
vdfp("c_Textiles","a_Crops","EU_28") = 294.135894775391 ;
vdfp("c_Textiles","a_Crops","CHN") = 9.48355102539062 ;
vdfp("c_Textiles","a_Crops","JPN") = 23.0150604248047 ;
vdfp("c_Textiles","a_Crops","IND") = 134.888565063477 ;
vdfp("c_Textiles","a_Crops","SSA") = 974.509338378906 ;
vdfp("c_Textiles","a_Crops","ROW") = 901.230224609375 ;
vdfp("c_Textiles","a_Livestock","USA") = 326.145355224609 ;
vdfp("c_Textiles","a_Livestock","EU_28") = 121.348655700684 ;
vdfp("c_Textiles","a_Livestock","CHN") = 47.0049018859863 ;
vdfp("c_Textiles","a_Livestock","JPN") = 7.0492525100708 ;
vdfp("c_Textiles","a_Livestock","IND") = 551.390441894531 ;
vdfp("c_Textiles","a_Livestock","SSA") = 219.648239135742 ;
vdfp("c_Textiles","a_Livestock","ROW") = 816.248596191406 ;
vdfp("c_Textiles","a_FoodProc","USA") = 349.589660644531 ;
vdfp("c_Textiles","a_FoodProc","EU_28") = 2074.99853515625 ;
vdfp("c_Textiles","a_FoodProc","CHN") = 2560.10034179688 ;
vdfp("c_Textiles","a_FoodProc","JPN") = 136.940063476562 ;
vdfp("c_Textiles","a_FoodProc","IND") = 466.716400146484 ;
vdfp("c_Textiles","a_FoodProc","SSA") = 283.959106445312 ;
vdfp("c_Textiles","a_FoodProc","ROW") = 4228.61083984375 ;
vdfp("c_Textiles","a_Energy","USA") = 327.368194580078 ;
vdfp("c_Textiles","a_Energy","EU_28") = 299.435852050781 ;
vdfp("c_Textiles","a_Energy","CHN") = 1708.62133789062 ;
vdfp("c_Textiles","a_Energy","JPN") = 23.3834018707275 ;
vdfp("c_Textiles","a_Energy","IND") = 552.076293945312 ;
vdfp("c_Textiles","a_Energy","SSA") = 838.31787109375 ;
vdfp("c_Textiles","a_Energy","ROW") = 1927.271484375 ;
vdfp("c_Textiles","a_Textiles","USA") = 84711.25 ;
vdfp("c_Textiles","a_Textiles","EU_28") = 61489.91015625 ;
vdfp("c_Textiles","a_Textiles","CHN") = 632720.125 ;
vdfp("c_Textiles","a_Textiles","JPN") = 5913.09423828125 ;
vdfp("c_Textiles","a_Textiles","IND") = 37159.21484375 ;
vdfp("c_Textiles","a_Textiles","SSA") = 6203.404296875 ;
vdfp("c_Textiles","a_Textiles","ROW") = 180206.78125 ;
vdfp("c_Textiles","a_Chem","USA") = 5677.4140625 ;
vdfp("c_Textiles","a_Chem","EU_28") = 5825.177734375 ;
vdfp("c_Textiles","a_Chem","CHN") = 33359.25390625 ;
vdfp("c_Textiles","a_Chem","JPN") = 518.105346679688 ;
vdfp("c_Textiles","a_Chem","IND") = 2045.38830566406 ;
vdfp("c_Textiles","a_Chem","SSA") = 264.318756103516 ;
vdfp("c_Textiles","a_Chem","ROW") = 8837.9775390625 ;
vdfp("c_Textiles","a_Manuf","USA") = 26040.494140625 ;
vdfp("c_Textiles","a_Manuf","EU_28") = 17190.626953125 ;
vdfp("c_Textiles","a_Manuf","CHN") = 71935.2421875 ;
vdfp("c_Textiles","a_Manuf","JPN") = 2177.33935546875 ;
vdfp("c_Textiles","a_Manuf","IND") = 2714.1044921875 ;
vdfp("c_Textiles","a_Manuf","SSA") = 1937.48864746094 ;
vdfp("c_Textiles","a_Manuf","ROW") = 24553.685546875 ;
vdfp("c_Textiles","a_ForestFish","USA") = 91.0356826782227 ;
vdfp("c_Textiles","a_ForestFish","EU_28") = 288.498199462891 ;
vdfp("c_Textiles","a_ForestFish","CHN") = 85.619499206543 ;
vdfp("c_Textiles","a_ForestFish","JPN") = 144.944717407227 ;
vdfp("c_Textiles","a_ForestFish","IND") = 860.777526855469 ;
vdfp("c_Textiles","a_ForestFish","SSA") = 338.682312011719 ;
vdfp("c_Textiles","a_ForestFish","ROW") = 683.054565429688 ;
vdfp("c_Textiles","a_Svces","USA") = 25505.728515625 ;
vdfp("c_Textiles","a_Svces","EU_28") = 25215.740234375 ;
vdfp("c_Textiles","a_Svces","CHN") = 76770.5390625 ;
vdfp("c_Textiles","a_Svces","JPN") = 6133.576171875 ;
vdfp("c_Textiles","a_Svces","IND") = 7594.4462890625 ;
vdfp("c_Textiles","a_Svces","SSA") = 5459.09375 ;
vdfp("c_Textiles","a_Svces","ROW") = 64943.10546875 ;
vdfp("c_Chem","a_Rice","USA") = 470.929901123047 ;
vdfp("c_Chem","a_Rice","EU_28") = 94.8201751708984 ;
vdfp("c_Chem","a_Rice","CHN") = 16718.552734375 ;
vdfp("c_Chem","a_Rice","JPN") = 1216.24353027344 ;
vdfp("c_Chem","a_Rice","IND") = 1723.01098632812 ;
vdfp("c_Chem","a_Rice","SSA") = 113.655258178711 ;
vdfp("c_Chem","a_Rice","ROW") = 6243.45947265625 ;
vdfp("c_Chem","a_Crops","USA") = 13197.3505859375 ;
vdfp("c_Chem","a_Crops","EU_28") = 6980.4150390625 ;
vdfp("c_Chem","a_Crops","CHN") = 40312.18359375 ;
vdfp("c_Chem","a_Crops","JPN") = 1699.61437988281 ;
vdfp("c_Chem","a_Crops","IND") = 3178.53442382812 ;
vdfp("c_Chem","a_Crops","SSA") = 2616.31713867188 ;
vdfp("c_Chem","a_Crops","ROW") = 42289.390625 ;
vdfp("c_Chem","a_Livestock","USA") = 2769.43286132812 ;
vdfp("c_Chem","a_Livestock","EU_28") = 1127.43298339844 ;
vdfp("c_Chem","a_Livestock","CHN") = 4278.408203125 ;
vdfp("c_Chem","a_Livestock","JPN") = 366.011505126953 ;
vdfp("c_Chem","a_Livestock","IND") = 133.636123657227 ;
vdfp("c_Chem","a_Livestock","SSA") = 651.0556640625 ;
vdfp("c_Chem","a_Livestock","ROW") = 9279.4033203125 ;
vdfp("c_Chem","a_FoodProc","USA") = 27764.458984375 ;
vdfp("c_Chem","a_FoodProc","EU_28") = 21111.619140625 ;
vdfp("c_Chem","a_FoodProc","CHN") = 29597.908203125 ;
vdfp("c_Chem","a_FoodProc","JPN") = 8213.138671875 ;
vdfp("c_Chem","a_FoodProc","IND") = 3417.53515625 ;
vdfp("c_Chem","a_FoodProc","SSA") = 2332.8271484375 ;
vdfp("c_Chem","a_FoodProc","ROW") = 43656.72265625 ;
vdfp("c_Chem","a_Energy","USA") = 10405.6025390625 ;
vdfp("c_Chem","a_Energy","EU_28") = 9455.5185546875 ;
vdfp("c_Chem","a_Energy","CHN") = 16513.099609375 ;
vdfp("c_Chem","a_Energy","JPN") = 632.362060546875 ;
vdfp("c_Chem","a_Energy","IND") = 5923.75634765625 ;
vdfp("c_Chem","a_Energy","SSA") = 2957.36572265625 ;
vdfp("c_Chem","a_Energy","ROW") = 26733.361328125 ;
vdfp("c_Chem","a_Textiles","USA") = 29205.50390625 ;
vdfp("c_Chem","a_Textiles","EU_28") = 16156.4638671875 ;
vdfp("c_Chem","a_Textiles","CHN") = 114046.609375 ;
vdfp("c_Chem","a_Textiles","JPN") = 3810.212890625 ;
vdfp("c_Chem","a_Textiles","IND") = 8811.6201171875 ;
vdfp("c_Chem","a_Textiles","SSA") = 1600.02075195312 ;
vdfp("c_Chem","a_Textiles","ROW") = 33160.0078125 ;
vdfp("c_Chem","a_Chem","USA") = 220777.6875 ;
vdfp("c_Chem","a_Chem","EU_28") = 183290.53125 ;
vdfp("c_Chem","a_Chem","CHN") = 915599.75 ;
vdfp("c_Chem","a_Chem","JPN") = 120629.3203125 ;
vdfp("c_Chem","a_Chem","IND") = 35456.72265625 ;
vdfp("c_Chem","a_Chem","SSA") = 14831.8779296875 ;
vdfp("c_Chem","a_Chem","ROW") = 371828.0625 ;
vdfp("c_Chem","a_Manuf","USA") = 178559.5 ;
vdfp("c_Chem","a_Manuf","EU_28") = 139565.96875 ;
vdfp("c_Chem","a_Manuf","CHN") = 498885 ;
vdfp("c_Chem","a_Manuf","JPN") = 65819.703125 ;
vdfp("c_Chem","a_Manuf","IND") = 18361.76171875 ;
vdfp("c_Chem","a_Manuf","SSA") = 10597.560546875 ;
vdfp("c_Chem","a_Manuf","ROW") = 213204.765625 ;
vdfp("c_Chem","a_ForestFish","USA") = 286.200653076172 ;
vdfp("c_Chem","a_ForestFish","EU_28") = 640.38623046875 ;
vdfp("c_Chem","a_ForestFish","CHN") = 4835.0185546875 ;
vdfp("c_Chem","a_ForestFish","JPN") = 412.789825439453 ;
vdfp("c_Chem","a_ForestFish","IND") = 176.941024780273 ;
vdfp("c_Chem","a_ForestFish","SSA") = 537.858459472656 ;
vdfp("c_Chem","a_ForestFish","ROW") = 4017.33520507812 ;
vdfp("c_Chem","a_Svces","USA") = 216321.34375 ;
vdfp("c_Chem","a_Svces","EU_28") = 160545.765625 ;
vdfp("c_Chem","a_Svces","CHN") = 348294.5 ;
vdfp("c_Chem","a_Svces","JPN") = 93428.875 ;
vdfp("c_Chem","a_Svces","IND") = 25386.919921875 ;
vdfp("c_Chem","a_Svces","SSA") = 13704.08203125 ;
vdfp("c_Chem","a_Svces","ROW") = 289543.4375 ;
vdfp("c_Manuf","a_Rice","USA") = 127.126449584961 ;
vdfp("c_Manuf","a_Rice","EU_28") = 145.41096496582 ;
vdfp("c_Manuf","a_Rice","CHN") = 6596.419921875 ;
vdfp("c_Manuf","a_Rice","JPN") = 256.463592529297 ;
vdfp("c_Manuf","a_Rice","IND") = 186.553573608398 ;
vdfp("c_Manuf","a_Rice","SSA") = 91.0701065063477 ;
vdfp("c_Manuf","a_Rice","ROW") = 2051.97241210938 ;
vdfp("c_Manuf","a_Crops","USA") = 7047.35205078125 ;
vdfp("c_Manuf","a_Crops","EU_28") = 8377.6904296875 ;
vdfp("c_Manuf","a_Crops","CHN") = 2795.4931640625 ;
vdfp("c_Manuf","a_Crops","JPN") = 746.808654785156 ;
vdfp("c_Manuf","a_Crops","IND") = 264.271545410156 ;
vdfp("c_Manuf","a_Crops","SSA") = 2518.60400390625 ;
vdfp("c_Manuf","a_Crops","ROW") = 10857.3515625 ;
vdfp("c_Manuf","a_Livestock","USA") = 2350.2353515625 ;
vdfp("c_Manuf","a_Livestock","EU_28") = 2087.73950195312 ;
vdfp("c_Manuf","a_Livestock","CHN") = 1666.35534667969 ;
vdfp("c_Manuf","a_Livestock","JPN") = 183.053176879883 ;
vdfp("c_Manuf","a_Livestock","IND") = 79.4335708618164 ;
vdfp("c_Manuf","a_Livestock","SSA") = 511.454895019531 ;
vdfp("c_Manuf","a_Livestock","ROW") = 5180.70166015625 ;
vdfp("c_Manuf","a_FoodProc","USA") = 66889.2109375 ;
vdfp("c_Manuf","a_FoodProc","EU_28") = 55495.31640625 ;
vdfp("c_Manuf","a_FoodProc","CHN") = 37181.5703125 ;
vdfp("c_Manuf","a_FoodProc","JPN") = 11810.2578125 ;
vdfp("c_Manuf","a_FoodProc","IND") = 4107.3798828125 ;
vdfp("c_Manuf","a_FoodProc","SSA") = 4753.72119140625 ;
vdfp("c_Manuf","a_FoodProc","ROW") = 72045.078125 ;
vdfp("c_Manuf","a_Energy","USA") = 23795.060546875 ;
vdfp("c_Manuf","a_Energy","EU_28") = 34630.2265625 ;
vdfp("c_Manuf","a_Energy","CHN") = 97795.953125 ;
vdfp("c_Manuf","a_Energy","JPN") = 1386.30859375 ;
vdfp("c_Manuf","a_Energy","IND") = 14327.134765625 ;
vdfp("c_Manuf","a_Energy","SSA") = 9976.9638671875 ;
vdfp("c_Manuf","a_Energy","ROW") = 131871.703125 ;
vdfp("c_Manuf","a_Textiles","USA") = 4819.1259765625 ;
vdfp("c_Manuf","a_Textiles","EU_28") = 13881.6201171875 ;
vdfp("c_Manuf","a_Textiles","CHN") = 25459.40625 ;
vdfp("c_Manuf","a_Textiles","JPN") = 689.377197265625 ;
vdfp("c_Manuf","a_Textiles","IND") = 3532.11450195312 ;
vdfp("c_Manuf","a_Textiles","SSA") = 1686.69653320312 ;
vdfp("c_Manuf","a_Textiles","ROW") = 19461.9765625 ;
vdfp("c_Manuf","a_Chem","USA") = 49022.5859375 ;
vdfp("c_Manuf","a_Chem","EU_28") = 56253.453125 ;
vdfp("c_Manuf","a_Chem","CHN") = 116714.9609375 ;
vdfp("c_Manuf","a_Chem","JPN") = 10849.2568359375 ;
vdfp("c_Manuf","a_Chem","IND") = 4734.5751953125 ;
vdfp("c_Manuf","a_Chem","SSA") = 3007.94702148438 ;
vdfp("c_Manuf","a_Chem","ROW") = 67454.4296875 ;
vdfp("c_Manuf","a_Manuf","USA") = 1401831.5 ;
vdfp("c_Manuf","a_Manuf","EU_28") = 1332427.75 ;
vdfp("c_Manuf","a_Manuf","CHN") = 4568914.5 ;
vdfp("c_Manuf","a_Manuf","JPN") = 854354.875 ;
vdfp("c_Manuf","a_Manuf","IND") = 223860.296875 ;
vdfp("c_Manuf","a_Manuf","SSA") = 67380.46875 ;
vdfp("c_Manuf","a_Manuf","ROW") = 1774730.625 ;
vdfp("c_Manuf","a_ForestFish","USA") = 642.349609375 ;
vdfp("c_Manuf","a_ForestFish","EU_28") = 3464.17041015625 ;
vdfp("c_Manuf","a_ForestFish","CHN") = 5546.85546875 ;
vdfp("c_Manuf","a_ForestFish","JPN") = 738.285034179688 ;
vdfp("c_Manuf","a_ForestFish","IND") = 638.422180175781 ;
vdfp("c_Manuf","a_ForestFish","SSA") = 1029.40026855469 ;
vdfp("c_Manuf","a_ForestFish","ROW") = 6835.52587890625 ;
vdfp("c_Manuf","a_Svces","USA") = 1068594.75 ;
vdfp("c_Manuf","a_Svces","EU_28") = 874673.875 ;
vdfp("c_Manuf","a_Svces","CHN") = 1858115 ;
vdfp("c_Manuf","a_Svces","JPN") = 261310.671875 ;
vdfp("c_Manuf","a_Svces","IND") = 158959.65625 ;
vdfp("c_Manuf","a_Svces","SSA") = 72140.234375 ;
vdfp("c_Manuf","a_Svces","ROW") = 1404814.75 ;
vdfp("c_ForestFish","a_Rice","USA") = 0.310334920883179 ;
vdfp("c_ForestFish","a_Rice","EU_28") = 10.8213548660278 ;
vdfp("c_ForestFish","a_Rice","CHN") = 24420.794921875 ;
vdfp("c_ForestFish","a_Rice","JPN") = 1.94920301437378 ;
vdfp("c_ForestFish","a_Rice","IND") = 8.69998931884766 ;
vdfp("c_ForestFish","a_Rice","SSA") = 11.2020359039307 ;
vdfp("c_ForestFish","a_Rice","ROW") = 2125.93701171875 ;
vdfp("c_ForestFish","a_Crops","USA") = 2.25587558746338 ;
vdfp("c_ForestFish","a_Crops","EU_28") = 113.385231018066 ;
vdfp("c_ForestFish","a_Crops","CHN") = 8.41880130767822 ;
vdfp("c_ForestFish","a_Crops","JPN") = 4.31243181228638 ;
vdfp("c_ForestFish","a_Crops","IND") = 11.7938365936279 ;
vdfp("c_ForestFish","a_Crops","SSA") = 480.922485351562 ;
vdfp("c_ForestFish","a_Crops","ROW") = 1526.38659667969 ;
vdfp("c_ForestFish","a_Livestock","USA") = 26.2095260620117 ;
vdfp("c_ForestFish","a_Livestock","EU_28") = 98.9785003662109 ;
vdfp("c_ForestFish","a_Livestock","CHN") = 110.102645874023 ;
vdfp("c_ForestFish","a_Livestock","JPN") = 2.61832594871521 ;
vdfp("c_ForestFish","a_Livestock","IND") = 34.355396270752 ;
vdfp("c_ForestFish","a_Livestock","SSA") = 477.867004394531 ;
vdfp("c_ForestFish","a_Livestock","ROW") = 2361.77587890625 ;
vdfp("c_ForestFish","a_FoodProc","USA") = 2531.80688476562 ;
vdfp("c_ForestFish","a_FoodProc","EU_28") = 4643.77392578125 ;
vdfp("c_ForestFish","a_FoodProc","CHN") = 35060.5234375 ;
vdfp("c_ForestFish","a_FoodProc","JPN") = 7120.0546875 ;
vdfp("c_ForestFish","a_FoodProc","IND") = 4549.14306640625 ;
vdfp("c_ForestFish","a_FoodProc","SSA") = 8895.65625 ;
vdfp("c_ForestFish","a_FoodProc","ROW") = 39427.78515625 ;
vdfp("c_ForestFish","a_Energy","USA") = 25.4498538970947 ;
vdfp("c_ForestFish","a_Energy","EU_28") = 625.827941894531 ;
vdfp("c_ForestFish","a_Energy","CHN") = 239.221343994141 ;
vdfp("c_ForestFish","a_Energy","JPN") = 1.08040225505829 ;
vdfp("c_ForestFish","a_Energy","IND") = 92.5610198974609 ;
vdfp("c_ForestFish","a_Energy","SSA") = 36.7504806518555 ;
vdfp("c_ForestFish","a_Energy","ROW") = 956.291015625 ;
vdfp("c_ForestFish","a_Textiles","USA") = 329.819854736328 ;
vdfp("c_ForestFish","a_Textiles","EU_28") = 486.028869628906 ;
vdfp("c_ForestFish","a_Textiles","CHN") = 989.121215820312 ;
vdfp("c_ForestFish","a_Textiles","JPN") = 9.09656715393066 ;
vdfp("c_ForestFish","a_Textiles","IND") = 55.5152816772461 ;
vdfp("c_ForestFish","a_Textiles","SSA") = 145.314407348633 ;
vdfp("c_ForestFish","a_Textiles","ROW") = 1316.50158691406 ;
vdfp("c_ForestFish","a_Chem","USA") = 248.237197875977 ;
vdfp("c_ForestFish","a_Chem","EU_28") = 689.709533691406 ;
vdfp("c_ForestFish","a_Chem","CHN") = 16601.12890625 ;
vdfp("c_ForestFish","a_Chem","JPN") = 56.5361289978027 ;
vdfp("c_ForestFish","a_Chem","IND") = 474.814025878906 ;
vdfp("c_ForestFish","a_Chem","SSA") = 351.536743164062 ;
vdfp("c_ForestFish","a_Chem","ROW") = 2918.01245117188 ;
vdfp("c_ForestFish","a_Manuf","USA") = 20384.359375 ;
vdfp("c_ForestFish","a_Manuf","EU_28") = 23482.6953125 ;
vdfp("c_ForestFish","a_Manuf","CHN") = 36153.4140625 ;
vdfp("c_ForestFish","a_Manuf","JPN") = 2951.6875 ;
vdfp("c_ForestFish","a_Manuf","IND") = 8724.5546875 ;
vdfp("c_ForestFish","a_Manuf","SSA") = 4488.12255859375 ;
vdfp("c_ForestFish","a_Manuf","ROW") = 51714.00390625 ;
vdfp("c_ForestFish","a_ForestFish","USA") = 833.450500488281 ;
vdfp("c_ForestFish","a_ForestFish","EU_28") = 10048.318359375 ;
vdfp("c_ForestFish","a_ForestFish","CHN") = 12007.546875 ;
vdfp("c_ForestFish","a_ForestFish","JPN") = 991.666809082031 ;
vdfp("c_ForestFish","a_ForestFish","IND") = 955.709899902344 ;
vdfp("c_ForestFish","a_ForestFish","SSA") = 522.952331542969 ;
vdfp("c_ForestFish","a_ForestFish","ROW") = 21740.23046875 ;
vdfp("c_ForestFish","a_Svces","USA") = 2929.40795898438 ;
vdfp("c_ForestFish","a_Svces","EU_28") = 8051.69921875 ;
vdfp("c_ForestFish","a_Svces","CHN") = 38925.55078125 ;
vdfp("c_ForestFish","a_Svces","JPN") = 3165.3935546875 ;
vdfp("c_ForestFish","a_Svces","IND") = 10757.7587890625 ;
vdfp("c_ForestFish","a_Svces","SSA") = 4590.46044921875 ;
vdfp("c_ForestFish","a_Svces","ROW") = 30927.365234375 ;
vdfp("c_Svces","a_Rice","USA") = 1985.27844238281 ;
vdfp("c_Svces","a_Rice","EU_28") = 1181.20959472656 ;
vdfp("c_Svces","a_Rice","CHN") = 46357.01171875 ;
vdfp("c_Svces","a_Rice","JPN") = 6045.34814453125 ;
vdfp("c_Svces","a_Rice","IND") = 6460.59619140625 ;
vdfp("c_Svces","a_Rice","SSA") = 2315.1513671875 ;
vdfp("c_Svces","a_Rice","ROW") = 23590.9375 ;
vdfp("c_Svces","a_Crops","USA") = 48167.8125 ;
vdfp("c_Svces","a_Crops","EU_28") = 35880.91015625 ;
vdfp("c_Svces","a_Crops","CHN") = 15530.916015625 ;
vdfp("c_Svces","a_Crops","JPN") = 3651.09106445312 ;
vdfp("c_Svces","a_Crops","IND") = 5646.0302734375 ;
vdfp("c_Svces","a_Crops","SSA") = 25849.6796875 ;
vdfp("c_Svces","a_Crops","ROW") = 82621.9765625 ;
vdfp("c_Svces","a_Livestock","USA") = 45267 ;
vdfp("c_Svces","a_Livestock","EU_28") = 17305.046875 ;
vdfp("c_Svces","a_Livestock","CHN") = 18656.236328125 ;
vdfp("c_Svces","a_Livestock","JPN") = 5352.00439453125 ;
vdfp("c_Svces","a_Livestock","IND") = 11222.572265625 ;
vdfp("c_Svces","a_Livestock","SSA") = 5459.63623046875 ;
vdfp("c_Svces","a_Livestock","ROW") = 53682.44921875 ;
vdfp("c_Svces","a_FoodProc","USA") = 201982.515625 ;
vdfp("c_Svces","a_FoodProc","EU_28") = 326606.59375 ;
vdfp("c_Svces","a_FoodProc","CHN") = 190068.34375 ;
vdfp("c_Svces","a_FoodProc","JPN") = 54343.3359375 ;
vdfp("c_Svces","a_FoodProc","IND") = 48032.33984375 ;
vdfp("c_Svces","a_FoodProc","SSA") = 54727.82421875 ;
vdfp("c_Svces","a_FoodProc","ROW") = 383562.6875 ;
vdfp("c_Svces","a_Energy","USA") = 234648.59375 ;
vdfp("c_Svces","a_Energy","EU_28") = 140957.46875 ;
vdfp("c_Svces","a_Energy","CHN") = 152498.640625 ;
vdfp("c_Svces","a_Energy","JPN") = 71626.4765625 ;
vdfp("c_Svces","a_Energy","IND") = 55813.05078125 ;
vdfp("c_Svces","a_Energy","SSA") = 35449.23046875 ;
vdfp("c_Svces","a_Energy","ROW") = 468509.84375 ;
vdfp("c_Svces","a_Textiles","USA") = 57165.75 ;
vdfp("c_Svces","a_Textiles","EU_28") = 89715.1796875 ;
vdfp("c_Svces","a_Textiles","CHN") = 181720.859375 ;
vdfp("c_Svces","a_Textiles","JPN") = 7351.48046875 ;
vdfp("c_Svces","a_Textiles","IND") = 43632.1015625 ;
vdfp("c_Svces","a_Textiles","SSA") = 17837.302734375 ;
vdfp("c_Svces","a_Textiles","ROW") = 123922.1875 ;
vdfp("c_Svces","a_Chem","USA") = 235885.578125 ;
vdfp("c_Svces","a_Chem","EU_28") = 284276.4375 ;
vdfp("c_Svces","a_Chem","CHN") = 287237.21875 ;
vdfp("c_Svces","a_Chem","JPN") = 82129.6328125 ;
vdfp("c_Svces","a_Chem","IND") = 23669.802734375 ;
vdfp("c_Svces","a_Chem","SSA") = 24620.55859375 ;
vdfp("c_Svces","a_Chem","ROW") = 259796.21875 ;
vdfp("c_Svces","a_Manuf","USA") = 968906 ;
vdfp("c_Svces","a_Manuf","EU_28") = 1142998.125 ;
vdfp("c_Svces","a_Manuf","CHN") = 1245610.625 ;
vdfp("c_Svces","a_Manuf","JPN") = 353197.65625 ;
vdfp("c_Svces","a_Manuf","IND") = 115942.1484375 ;
vdfp("c_Svces","a_Manuf","SSA") = 96819.265625 ;
vdfp("c_Svces","a_Manuf","ROW") = 1087689 ;
vdfp("c_Svces","a_ForestFish","USA") = 12463.064453125 ;
vdfp("c_Svces","a_ForestFish","EU_28") = 11055.0654296875 ;
vdfp("c_Svces","a_ForestFish","CHN") = 23370.083984375 ;
vdfp("c_Svces","a_ForestFish","JPN") = 2615.59594726562 ;
vdfp("c_Svces","a_ForestFish","IND") = 3951.84545898438 ;
vdfp("c_Svces","a_ForestFish","SSA") = 8187.2119140625 ;
vdfp("c_Svces","a_ForestFish","ROW") = 33466.39453125 ;
vdfp("c_Svces","a_Svces","USA") = 5659876.5 ;
vdfp("c_Svces","a_Svces","EU_28") = 7286490.5 ;
vdfp("c_Svces","a_Svces","CHN") = 2602381.75 ;
vdfp("c_Svces","a_Svces","JPN") = 1480931.75 ;
vdfp("c_Svces","a_Svces","IND") = 348012.5625 ;
vdfp("c_Svces","a_Svces","SSA") = 309793.875 ;
vdfp("c_Svces","a_Svces","ROW") = 5953603 ;
parameter vmfb(*,*,*) ;
vmfb("c_Rice","a_Rice","USA") = 0.706555128097534 ;
vmfb("c_Rice","a_Rice","EU_28") = 51.9304122924805 ;
vmfb("c_Rice","a_Rice","CHN") = 96.8638076782227 ;
vmfb("c_Rice","a_Rice","JPN") = 8.35175704956055 ;
vmfb("c_Rice","a_Rice","IND") = 4.70395612716675 ;
vmfb("c_Rice","a_Rice","SSA") = 101.50431060791 ;
vmfb("c_Rice","a_Rice","ROW") = 1025.80151367188 ;
vmfb("c_Rice","a_Crops","USA") = 0.637500822544098 ;
vmfb("c_Rice","a_Crops","EU_28") = 84.342903137207 ;
vmfb("c_Rice","a_Crops","CHN") = 0.720377266407013 ;
vmfb("c_Rice","a_Crops","JPN") = 0.0291290450841188 ;
vmfb("c_Rice","a_Crops","IND") = 0.0665310025215149 ;
vmfb("c_Rice","a_Crops","SSA") = 42.9218101501465 ;
vmfb("c_Rice","a_Crops","ROW") = 135.789703369141 ;
vmfb("c_Rice","a_Livestock","USA") = 1.8718147277832 ;
vmfb("c_Rice","a_Livestock","EU_28") = 12.0132246017456 ;
vmfb("c_Rice","a_Livestock","CHN") = 1.67799544334412 ;
vmfb("c_Rice","a_Livestock","JPN") = 0.24100749194622 ;
vmfb("c_Rice","a_Livestock","IND") = 0.0701385661959648 ;
vmfb("c_Rice","a_Livestock","SSA") = 22.6258277893066 ;
vmfb("c_Rice","a_Livestock","ROW") = 242.559204101562 ;
vmfb("c_Rice","a_FoodProc","USA") = 90.1987686157227 ;
vmfb("c_Rice","a_FoodProc","EU_28") = 837.494262695312 ;
vmfb("c_Rice","a_FoodProc","CHN") = 1198.81274414062 ;
vmfb("c_Rice","a_FoodProc","JPN") = 197.46858215332 ;
vmfb("c_Rice","a_FoodProc","IND") = 4.29333353042603 ;
vmfb("c_Rice","a_FoodProc","SSA") = 766.210876464844 ;
vmfb("c_Rice","a_FoodProc","ROW") = 4878.99462890625 ;
vmfb("c_Rice","a_Energy","USA") = 0.291282176971436 ;
vmfb("c_Rice","a_Energy","EU_28") = 1.01502287387848 ;
vmfb("c_Rice","a_Energy","CHN") = 0.352354824542999 ;
vmfb("c_Rice","a_Energy","JPN") = 0.0397806987166405 ;
vmfb("c_Rice","a_Energy","IND") = 0.0401608012616634 ;
vmfb("c_Rice","a_Energy","SSA") = 0.152259781956673 ;
vmfb("c_Rice","a_Energy","ROW") = 6.66088151931763 ;
vmfb("c_Rice","a_Textiles","USA") = 0.136291652917862 ;
vmfb("c_Rice","a_Textiles","EU_28") = 2.47844529151917 ;
vmfb("c_Rice","a_Textiles","CHN") = 2.63205456733704 ;
vmfb("c_Rice","a_Textiles","JPN") = 0.0164283215999603 ;
vmfb("c_Rice","a_Textiles","IND") = 0.0380892865359783 ;
vmfb("c_Rice","a_Textiles","SSA") = 11.1829538345337 ;
vmfb("c_Rice","a_Textiles","ROW") = 26.61741065979 ;
vmfb("c_Rice","a_Chem","USA") = 1.46732068061829 ;
vmfb("c_Rice","a_Chem","EU_28") = 10.1235189437866 ;
vmfb("c_Rice","a_Chem","CHN") = 5.85680198669434 ;
vmfb("c_Rice","a_Chem","JPN") = 0.399110734462738 ;
vmfb("c_Rice","a_Chem","IND") = 0.059806440025568 ;
vmfb("c_Rice","a_Chem","SSA") = 11.5132789611816 ;
vmfb("c_Rice","a_Chem","ROW") = 35.2133255004883 ;
vmfb("c_Rice","a_Manuf","USA") = 1.66549623012543 ;
vmfb("c_Rice","a_Manuf","EU_28") = 14.889121055603 ;
vmfb("c_Rice","a_Manuf","CHN") = 3.32137584686279 ;
vmfb("c_Rice","a_Manuf","JPN") = 0.488808244466782 ;
vmfb("c_Rice","a_Manuf","IND") = 0.113636821508408 ;
vmfb("c_Rice","a_Manuf","SSA") = 14.3008718490601 ;
vmfb("c_Rice","a_Manuf","ROW") = 28.1234264373779 ;
vmfb("c_Rice","a_ForestFish","USA") = 0.0536093860864639 ;
vmfb("c_Rice","a_ForestFish","EU_28") = 3.00360465049744 ;
vmfb("c_Rice","a_ForestFish","CHN") = 3.37975740432739 ;
vmfb("c_Rice","a_ForestFish","JPN") = 0.545475602149963 ;
vmfb("c_Rice","a_ForestFish","IND") = 0.0636090040206909 ;
vmfb("c_Rice","a_ForestFish","SSA") = 2.9047839641571 ;
vmfb("c_Rice","a_ForestFish","ROW") = 27.5348358154297 ;
vmfb("c_Rice","a_Svces","USA") = 174.440582275391 ;
vmfb("c_Rice","a_Svces","EU_28") = 744.689819335938 ;
vmfb("c_Rice","a_Svces","CHN") = 48.6342430114746 ;
vmfb("c_Rice","a_Svces","JPN") = 194.594055175781 ;
vmfb("c_Rice","a_Svces","IND") = 1.48924541473389 ;
vmfb("c_Rice","a_Svces","SSA") = 314.943725585938 ;
vmfb("c_Rice","a_Svces","ROW") = 1322.830078125 ;
vmfb("c_Crops","a_Rice","USA") = 61.8334121704102 ;
vmfb("c_Crops","a_Rice","EU_28") = 31.650318145752 ;
vmfb("c_Crops","a_Rice","CHN") = 3310.93920898438 ;
vmfb("c_Crops","a_Rice","JPN") = 326.677886962891 ;
vmfb("c_Crops","a_Rice","IND") = 34.302375793457 ;
vmfb("c_Crops","a_Rice","SSA") = 41.4420738220215 ;
vmfb("c_Crops","a_Rice","ROW") = 2319.33056640625 ;
vmfb("c_Crops","a_Crops","USA") = 595.665466308594 ;
vmfb("c_Crops","a_Crops","EU_28") = 3380.28759765625 ;
vmfb("c_Crops","a_Crops","CHN") = 1254.0166015625 ;
vmfb("c_Crops","a_Crops","JPN") = 238.873962402344 ;
vmfb("c_Crops","a_Crops","IND") = 370.535308837891 ;
vmfb("c_Crops","a_Crops","SSA") = 431.454284667969 ;
vmfb("c_Crops","a_Crops","ROW") = 5823.45361328125 ;
vmfb("c_Crops","a_Livestock","USA") = 892.141845703125 ;
vmfb("c_Crops","a_Livestock","EU_28") = 4209.87548828125 ;
vmfb("c_Crops","a_Livestock","CHN") = 1558.53820800781 ;
vmfb("c_Crops","a_Livestock","JPN") = 691.887878417969 ;
vmfb("c_Crops","a_Livestock","IND") = 349.290863037109 ;
vmfb("c_Crops","a_Livestock","SSA") = 526.359741210938 ;
vmfb("c_Crops","a_Livestock","ROW") = 13661.3134765625 ;
vmfb("c_Crops","a_FoodProc","USA") = 13351.6943359375 ;
vmfb("c_Crops","a_FoodProc","EU_28") = 61616.3203125 ;
vmfb("c_Crops","a_FoodProc","CHN") = 23406.109375 ;
vmfb("c_Crops","a_FoodProc","JPN") = 12933.7509765625 ;
vmfb("c_Crops","a_FoodProc","IND") = 2293.48364257812 ;
vmfb("c_Crops","a_FoodProc","SSA") = 4178.1259765625 ;
vmfb("c_Crops","a_FoodProc","ROW") = 87938.0390625 ;
vmfb("c_Crops","a_Energy","USA") = 1.86891627311707 ;
vmfb("c_Crops","a_Energy","EU_28") = 82.8467483520508 ;
vmfb("c_Crops","a_Energy","CHN") = 1.85608339309692 ;
vmfb("c_Crops","a_Energy","JPN") = 0.0610022284090519 ;
vmfb("c_Crops","a_Energy","IND") = 3.14749479293823 ;
vmfb("c_Crops","a_Energy","SSA") = 2.54507946968079 ;
vmfb("c_Crops","a_Energy","ROW") = 72.937873840332 ;
vmfb("c_Crops","a_Textiles","USA") = 131.034927368164 ;
vmfb("c_Crops","a_Textiles","EU_28") = 498.463134765625 ;
vmfb("c_Crops","a_Textiles","CHN") = 4689.18994140625 ;
vmfb("c_Crops","a_Textiles","JPN") = 130.301040649414 ;
vmfb("c_Crops","a_Textiles","IND") = 558.134582519531 ;
vmfb("c_Crops","a_Textiles","SSA") = 158.428146362305 ;
vmfb("c_Crops","a_Textiles","ROW") = 7732.37451171875 ;
vmfb("c_Crops","a_Chem","USA") = 296.668426513672 ;
vmfb("c_Crops","a_Chem","EU_28") = 2380.5888671875 ;
vmfb("c_Crops","a_Chem","CHN") = 1213.4951171875 ;
vmfb("c_Crops","a_Chem","JPN") = 1036.02038574219 ;
vmfb("c_Crops","a_Chem","IND") = 363.324462890625 ;
vmfb("c_Crops","a_Chem","SSA") = 43.5022659301758 ;
vmfb("c_Crops","a_Chem","ROW") = 2812.34423828125 ;
vmfb("c_Crops","a_Manuf","USA") = 69.2379608154297 ;
vmfb("c_Crops","a_Manuf","EU_28") = 518.327697753906 ;
vmfb("c_Crops","a_Manuf","CHN") = 628.487854003906 ;
vmfb("c_Crops","a_Manuf","JPN") = 27.0230579376221 ;
vmfb("c_Crops","a_Manuf","IND") = 28.8557510375977 ;
vmfb("c_Crops","a_Manuf","SSA") = 77.3711853027344 ;
vmfb("c_Crops","a_Manuf","ROW") = 834.683959960938 ;
vmfb("c_Crops","a_ForestFish","USA") = 24.8786811828613 ;
vmfb("c_Crops","a_ForestFish","EU_28") = 286.117797851562 ;
vmfb("c_Crops","a_ForestFish","CHN") = 168.142852783203 ;
vmfb("c_Crops","a_ForestFish","JPN") = 0.146656960248947 ;
vmfb("c_Crops","a_ForestFish","IND") = 0.397847801446915 ;
vmfb("c_Crops","a_ForestFish","SSA") = 30.4325313568115 ;
vmfb("c_Crops","a_ForestFish","ROW") = 301.851654052734 ;
vmfb("c_Crops","a_Svces","USA") = 5333.74951171875 ;
vmfb("c_Crops","a_Svces","EU_28") = 9682.068359375 ;
vmfb("c_Crops","a_Svces","CHN") = 1779.7255859375 ;
vmfb("c_Crops","a_Svces","JPN") = 1406.64282226562 ;
vmfb("c_Crops","a_Svces","IND") = 583.001892089844 ;
vmfb("c_Crops","a_Svces","SSA") = 296.489654541016 ;
vmfb("c_Crops","a_Svces","ROW") = 13054.4462890625 ;
vmfb("c_Livestock","a_Rice","USA") = 0.331335127353668 ;
vmfb("c_Livestock","a_Rice","EU_28") = 19.9562454223633 ;
vmfb("c_Livestock","a_Rice","CHN") = 183.584228515625 ;
vmfb("c_Livestock","a_Rice","JPN") = 2.77851986885071 ;
vmfb("c_Livestock","a_Rice","IND") = 31.7734394073486 ;
vmfb("c_Livestock","a_Rice","SSA") = 1.4715678691864 ;
vmfb("c_Livestock","a_Rice","ROW") = 73.9458465576172 ;
vmfb("c_Livestock","a_Crops","USA") = 7.0416693687439 ;
vmfb("c_Livestock","a_Crops","EU_28") = 705.165405273438 ;
vmfb("c_Livestock","a_Crops","CHN") = 10.5347833633423 ;
vmfb("c_Livestock","a_Crops","JPN") = 2.19929718971252 ;
vmfb("c_Livestock","a_Crops","IND") = 77.3708038330078 ;
vmfb("c_Livestock","a_Crops","SSA") = 7.70059061050415 ;
vmfb("c_Livestock","a_Crops","ROW") = 160.694229125977 ;
vmfb("c_Livestock","a_Livestock","USA") = 504.370269775391 ;
vmfb("c_Livestock","a_Livestock","EU_28") = 177.913070678711 ;
vmfb("c_Livestock","a_Livestock","CHN") = 873.666015625 ;
vmfb("c_Livestock","a_Livestock","JPN") = 29.0139694213867 ;
vmfb("c_Livestock","a_Livestock","IND") = 1.84508609771729 ;
vmfb("c_Livestock","a_Livestock","SSA") = 61.7460021972656 ;
vmfb("c_Livestock","a_Livestock","ROW") = 1369.81530761719 ;
vmfb("c_Livestock","a_FoodProc","USA") = 3565.38232421875 ;
vmfb("c_Livestock","a_FoodProc","EU_28") = 17673.642578125 ;
vmfb("c_Livestock","a_FoodProc","CHN") = 3474.95141601562 ;
vmfb("c_Livestock","a_FoodProc","JPN") = 764.285461425781 ;
vmfb("c_Livestock","a_FoodProc","IND") = 69.1908721923828 ;
vmfb("c_Livestock","a_FoodProc","SSA") = 400.920745849609 ;
vmfb("c_Livestock","a_FoodProc","ROW") = 5892.24169921875 ;
vmfb("c_Livestock","a_Energy","USA") = 0.0326341912150383 ;
vmfb("c_Livestock","a_Energy","EU_28") = 15.0523843765259 ;
vmfb("c_Livestock","a_Energy","CHN") = 0.00974959321320057 ;
vmfb("c_Livestock","a_Energy","JPN") = 0.00430402113124728 ;
vmfb("c_Livestock","a_Energy","IND") = 0.968859195709229 ;
vmfb("c_Livestock","a_Energy","SSA") = 0.656052350997925 ;
vmfb("c_Livestock","a_Energy","ROW") = 7.32521438598633 ;
vmfb("c_Livestock","a_Textiles","USA") = 503.461486816406 ;
vmfb("c_Livestock","a_Textiles","EU_28") = 768.275451660156 ;
vmfb("c_Livestock","a_Textiles","CHN") = 1813.21740722656 ;
vmfb("c_Livestock","a_Textiles","JPN") = 53.6861915588379 ;
vmfb("c_Livestock","a_Textiles","IND") = 165.465621948242 ;
vmfb("c_Livestock","a_Textiles","SSA") = 100.376922607422 ;
vmfb("c_Livestock","a_Textiles","ROW") = 2638.90551757812 ;
vmfb("c_Livestock","a_Chem","USA") = 56.0044288635254 ;
vmfb("c_Livestock","a_Chem","EU_28") = 1680.6630859375 ;
vmfb("c_Livestock","a_Chem","CHN") = 743.866821289062 ;
vmfb("c_Livestock","a_Chem","JPN") = 4.64984750747681 ;
vmfb("c_Livestock","a_Chem","IND") = 70.5330047607422 ;
vmfb("c_Livestock","a_Chem","SSA") = 1.5820324420929 ;
vmfb("c_Livestock","a_Chem","ROW") = 271.714141845703 ;
vmfb("c_Livestock","a_Manuf","USA") = 6.02353096008301 ;
vmfb("c_Livestock","a_Manuf","EU_28") = 50.4064102172852 ;
vmfb("c_Livestock","a_Manuf","CHN") = 93.6435394287109 ;
vmfb("c_Livestock","a_Manuf","JPN") = 3.50043272972107 ;
vmfb("c_Livestock","a_Manuf","IND") = 7.77734136581421 ;
vmfb("c_Livestock","a_Manuf","SSA") = 8.48594570159912 ;
vmfb("c_Livestock","a_Manuf","ROW") = 73.4926834106445 ;
vmfb("c_Livestock","a_ForestFish","USA") = 55.6795616149902 ;
vmfb("c_Livestock","a_ForestFish","EU_28") = 24.0526008605957 ;
vmfb("c_Livestock","a_ForestFish","CHN") = 7.16065216064453 ;
vmfb("c_Livestock","a_ForestFish","JPN") = 1.6725537776947 ;
vmfb("c_Livestock","a_ForestFish","IND") = 0.584209680557251 ;
vmfb("c_Livestock","a_ForestFish","SSA") = 6.82868623733521 ;
vmfb("c_Livestock","a_ForestFish","ROW") = 121.470252990723 ;
vmfb("c_Livestock","a_Svces","USA") = 168.955612182617 ;
vmfb("c_Livestock","a_Svces","EU_28") = 1702.65161132812 ;
vmfb("c_Livestock","a_Svces","CHN") = 559.26025390625 ;
vmfb("c_Livestock","a_Svces","JPN") = 186.65168762207 ;
vmfb("c_Livestock","a_Svces","IND") = 113.157920837402 ;
vmfb("c_Livestock","a_Svces","SSA") = 120.45556640625 ;
vmfb("c_Livestock","a_Svces","ROW") = 2435.91723632812 ;
vmfb("c_FoodProc","a_Rice","USA") = 1.56576013565063 ;
vmfb("c_FoodProc","a_Rice","EU_28") = 20.7982063293457 ;
vmfb("c_FoodProc","a_Rice","CHN") = 1250.45971679688 ;
vmfb("c_FoodProc","a_Rice","JPN") = 0.375479727983475 ;
vmfb("c_FoodProc","a_Rice","IND") = 4.20122766494751 ;
vmfb("c_FoodProc","a_Rice","SSA") = 23.9613552093506 ;
vmfb("c_FoodProc","a_Rice","ROW") = 547.561828613281 ;
vmfb("c_FoodProc","a_Crops","USA") = 1.33848333358765 ;
vmfb("c_FoodProc","a_Crops","EU_28") = 822.375244140625 ;
vmfb("c_FoodProc","a_Crops","CHN") = 6.19370126724243 ;
vmfb("c_FoodProc","a_Crops","JPN") = 10.6959781646729 ;
vmfb("c_FoodProc","a_Crops","IND") = 34.2547302246094 ;
vmfb("c_FoodProc","a_Crops","SSA") = 257.4931640625 ;
vmfb("c_FoodProc","a_Crops","ROW") = 1740.18737792969 ;
vmfb("c_FoodProc","a_Livestock","USA") = 990.85888671875 ;
vmfb("c_FoodProc","a_Livestock","EU_28") = 6954.9580078125 ;
vmfb("c_FoodProc","a_Livestock","CHN") = 1018.80615234375 ;
vmfb("c_FoodProc","a_Livestock","JPN") = 1262.26843261719 ;
vmfb("c_FoodProc","a_Livestock","IND") = 790.540588378906 ;
vmfb("c_FoodProc","a_Livestock","SSA") = 469.626861572266 ;
vmfb("c_FoodProc","a_Livestock","ROW") = 10098.5625 ;
vmfb("c_FoodProc","a_FoodProc","USA") = 21951.17578125 ;
vmfb("c_FoodProc","a_FoodProc","EU_28") = 103471.453125 ;
vmfb("c_FoodProc","a_FoodProc","CHN") = 19420.2734375 ;
vmfb("c_FoodProc","a_FoodProc","JPN") = 10384.7919921875 ;
vmfb("c_FoodProc","a_FoodProc","IND") = 4776.18798828125 ;
vmfb("c_FoodProc","a_FoodProc","SSA") = 5280.5478515625 ;
vmfb("c_FoodProc","a_FoodProc","ROW") = 85606.3828125 ;
vmfb("c_FoodProc","a_Energy","USA") = 179.783798217773 ;
vmfb("c_FoodProc","a_Energy","EU_28") = 330.4482421875 ;
vmfb("c_FoodProc","a_Energy","CHN") = 82.5707702636719 ;
vmfb("c_FoodProc","a_Energy","JPN") = 0.623940348625183 ;
vmfb("c_FoodProc","a_Energy","IND") = 13.2970151901245 ;
vmfb("c_FoodProc","a_Energy","SSA") = 10.2514390945435 ;
vmfb("c_FoodProc","a_Energy","ROW") = 207.278228759766 ;
vmfb("c_FoodProc","a_Textiles","USA") = 132.472244262695 ;
vmfb("c_FoodProc","a_Textiles","EU_28") = 2161.29418945312 ;
vmfb("c_FoodProc","a_Textiles","CHN") = 1050.84619140625 ;
vmfb("c_FoodProc","a_Textiles","JPN") = 122.038200378418 ;
vmfb("c_FoodProc","a_Textiles","IND") = 5.40484952926636 ;
vmfb("c_FoodProc","a_Textiles","SSA") = 171.285522460938 ;
vmfb("c_FoodProc","a_Textiles","ROW") = 2462.20141601562 ;
vmfb("c_FoodProc","a_Chem","USA") = 2172.63037109375 ;
vmfb("c_FoodProc","a_Chem","EU_28") = 13794.1044921875 ;
vmfb("c_FoodProc","a_Chem","CHN") = 2644.3720703125 ;
vmfb("c_FoodProc","a_Chem","JPN") = 380.152709960938 ;
vmfb("c_FoodProc","a_Chem","IND") = 144.307510375977 ;
vmfb("c_FoodProc","a_Chem","SSA") = 308.051116943359 ;
vmfb("c_FoodProc","a_Chem","ROW") = 3268.34008789062 ;
vmfb("c_FoodProc","a_Manuf","USA") = 326.292388916016 ;
vmfb("c_FoodProc","a_Manuf","EU_28") = 1842.49096679688 ;
vmfb("c_FoodProc","a_Manuf","CHN") = 697.986755371094 ;
vmfb("c_FoodProc","a_Manuf","JPN") = 72.6921234130859 ;
vmfb("c_FoodProc","a_Manuf","IND") = 21.8541030883789 ;
vmfb("c_FoodProc","a_Manuf","SSA") = 252.461837768555 ;
vmfb("c_FoodProc","a_Manuf","ROW") = 1304.10205078125 ;
vmfb("c_FoodProc","a_ForestFish","USA") = 21.6770477294922 ;
vmfb("c_FoodProc","a_ForestFish","EU_28") = 290.760131835938 ;
vmfb("c_FoodProc","a_ForestFish","CHN") = 142.146377563477 ;
vmfb("c_FoodProc","a_ForestFish","JPN") = 155.326477050781 ;
vmfb("c_FoodProc","a_ForestFish","IND") = 3.33424615859985 ;
vmfb("c_FoodProc","a_ForestFish","SSA") = 52.8228721618652 ;
vmfb("c_FoodProc","a_ForestFish","ROW") = 1314.47302246094 ;
vmfb("c_FoodProc","a_Svces","USA") = 15561.5087890625 ;
vmfb("c_FoodProc","a_Svces","EU_28") = 58026.23046875 ;
vmfb("c_FoodProc","a_Svces","CHN") = 9670.125 ;
vmfb("c_FoodProc","a_Svces","JPN") = 11742.5078125 ;
vmfb("c_FoodProc","a_Svces","IND") = 1030.05578613281 ;
vmfb("c_FoodProc","a_Svces","SSA") = 3500.06909179688 ;
vmfb("c_FoodProc","a_Svces","ROW") = 50242.1875 ;
vmfb("c_Energy","a_Rice","USA") = 18.3225650787354 ;
vmfb("c_Energy","a_Rice","EU_28") = 37.6658325195312 ;
vmfb("c_Energy","a_Rice","CHN") = 192.787719726562 ;
vmfb("c_Energy","a_Rice","JPN") = 29.9437503814697 ;
vmfb("c_Energy","a_Rice","IND") = 108.628723144531 ;
vmfb("c_Energy","a_Rice","SSA") = 15.7792568206787 ;
vmfb("c_Energy","a_Rice","ROW") = 499.309997558594 ;
vmfb("c_Energy","a_Crops","USA") = 588.556213378906 ;
vmfb("c_Energy","a_Crops","EU_28") = 2288.71142578125 ;
vmfb("c_Energy","a_Crops","CHN") = 461.106231689453 ;
vmfb("c_Energy","a_Crops","JPN") = 68.8841171264648 ;
vmfb("c_Energy","a_Crops","IND") = 339.253723144531 ;
vmfb("c_Energy","a_Crops","SSA") = 433.750701904297 ;
vmfb("c_Energy","a_Crops","ROW") = 5837.9912109375 ;
vmfb("c_Energy","a_Livestock","USA") = 249.869750976562 ;
vmfb("c_Energy","a_Livestock","EU_28") = 684.109008789062 ;
vmfb("c_Energy","a_Livestock","CHN") = 169.065460205078 ;
vmfb("c_Energy","a_Livestock","JPN") = 11.8040027618408 ;
vmfb("c_Energy","a_Livestock","IND") = 48.638500213623 ;
vmfb("c_Energy","a_Livestock","SSA") = 136.157791137695 ;
vmfb("c_Energy","a_Livestock","ROW") = 1392.26867675781 ;
vmfb("c_Energy","a_FoodProc","USA") = 185.002792358398 ;
vmfb("c_Energy","a_FoodProc","EU_28") = 6916.439453125 ;
vmfb("c_Energy","a_FoodProc","CHN") = 484.643798828125 ;
vmfb("c_Energy","a_FoodProc","JPN") = 1955.79553222656 ;
vmfb("c_Energy","a_FoodProc","IND") = 98.5245895385742 ;
vmfb("c_Energy","a_FoodProc","SSA") = 328.700561523438 ;
vmfb("c_Energy","a_FoodProc","ROW") = 4448.7041015625 ;
vmfb("c_Energy","a_Energy","USA") = 272951.15625 ;
vmfb("c_Energy","a_Energy","EU_28") = 499649.5625 ;
vmfb("c_Energy","a_Energy","CHN") = 254478.234375 ;
vmfb("c_Energy","a_Energy","JPN") = 203121.21875 ;
vmfb("c_Energy","a_Energy","IND") = 155567.59375 ;
vmfb("c_Energy","a_Energy","SSA") = 24589.994140625 ;
vmfb("c_Energy","a_Energy","ROW") = 573705.3125 ;
vmfb("c_Energy","a_Textiles","USA") = 50.1070594787598 ;
vmfb("c_Energy","a_Textiles","EU_28") = 1339.92761230469 ;
vmfb("c_Energy","a_Textiles","CHN") = 302.390441894531 ;
vmfb("c_Energy","a_Textiles","JPN") = 538.541748046875 ;
vmfb("c_Energy","a_Textiles","IND") = 151.287414550781 ;
vmfb("c_Energy","a_Textiles","SSA") = 104.385917663574 ;
vmfb("c_Energy","a_Textiles","ROW") = 2196.11303710938 ;
vmfb("c_Energy","a_Chem","USA") = 19683.8125 ;
vmfb("c_Energy","a_Chem","EU_28") = 40114.79296875 ;
vmfb("c_Energy","a_Chem","CHN") = 9476.0205078125 ;
vmfb("c_Energy","a_Chem","JPN") = 8437.296875 ;
vmfb("c_Energy","a_Chem","IND") = 6956.361328125 ;
vmfb("c_Energy","a_Chem","SSA") = 1542.17492675781 ;
vmfb("c_Energy","a_Chem","ROW") = 56008.58203125 ;
vmfb("c_Energy","a_Manuf","USA") = 1959.27197265625 ;
vmfb("c_Energy","a_Manuf","EU_28") = 33160.33984375 ;
vmfb("c_Energy","a_Manuf","CHN") = 9979.984375 ;
vmfb("c_Energy","a_Manuf","JPN") = 8743.9404296875 ;
vmfb("c_Energy","a_Manuf","IND") = 7091.7119140625 ;
vmfb("c_Energy","a_Manuf","SSA") = 3880.15771484375 ;
vmfb("c_Energy","a_Manuf","ROW") = 40227.6484375 ;
vmfb("c_Energy","a_ForestFish","USA") = 46.1496696472168 ;
vmfb("c_Energy","a_ForestFish","EU_28") = 1127.61645507812 ;
vmfb("c_Energy","a_ForestFish","CHN") = 370.949920654297 ;
vmfb("c_Energy","a_ForestFish","JPN") = 211.472351074219 ;
vmfb("c_Energy","a_ForestFish","IND") = 155.701995849609 ;
vmfb("c_Energy","a_ForestFish","SSA") = 388.656127929688 ;
vmfb("c_Energy","a_ForestFish","ROW") = 4424.07568359375 ;
vmfb("c_Energy","a_Svces","USA") = 34608.7109375 ;
vmfb("c_Energy","a_Svces","EU_28") = 149566.015625 ;
vmfb("c_Energy","a_Svces","CHN") = 11545.4716796875 ;
vmfb("c_Energy","a_Svces","JPN") = 13739.1767578125 ;
vmfb("c_Energy","a_Svces","IND") = 4192.1962890625 ;
vmfb("c_Energy","a_Svces","SSA") = 22644.5546875 ;
vmfb("c_Energy","a_Svces","ROW") = 196674.40625 ;
vmfb("c_Textiles","a_Rice","USA") = 20.2947978973389 ;
vmfb("c_Textiles","a_Rice","EU_28") = 4.91576719284058 ;
vmfb("c_Textiles","a_Rice","CHN") = 25.5926780700684 ;
vmfb("c_Textiles","a_Rice","JPN") = 46.0344047546387 ;
vmfb("c_Textiles","a_Rice","IND") = 19.2032623291016 ;
vmfb("c_Textiles","a_Rice","SSA") = 21.1742820739746 ;
vmfb("c_Textiles","a_Rice","ROW") = 88.0997924804688 ;
vmfb("c_Textiles","a_Crops","USA") = 208.968490600586 ;
vmfb("c_Textiles","a_Crops","EU_28") = 465.283966064453 ;
vmfb("c_Textiles","a_Crops","CHN") = 1.42271983623505 ;
vmfb("c_Textiles","a_Crops","JPN") = 43.1891899108887 ;
vmfb("c_Textiles","a_Crops","IND") = 10.9158906936646 ;
vmfb("c_Textiles","a_Crops","SSA") = 925.459533691406 ;
vmfb("c_Textiles","a_Crops","ROW") = 1003.81170654297 ;
vmfb("c_Textiles","a_Livestock","USA") = 153.906875610352 ;
vmfb("c_Textiles","a_Livestock","EU_28") = 148.669387817383 ;
vmfb("c_Textiles","a_Livestock","CHN") = 4.12682294845581 ;
vmfb("c_Textiles","a_Livestock","JPN") = 11.4214582443237 ;
vmfb("c_Textiles","a_Livestock","IND") = 10.1493968963623 ;
vmfb("c_Textiles","a_Livestock","SSA") = 86.0048675537109 ;
vmfb("c_Textiles","a_Livestock","ROW") = 338.491912841797 ;
vmfb("c_Textiles","a_FoodProc","USA") = 62.7563171386719 ;
vmfb("c_Textiles","a_FoodProc","EU_28") = 1500.90637207031 ;
vmfb("c_Textiles","a_FoodProc","CHN") = 134.818725585938 ;
vmfb("c_Textiles","a_FoodProc","JPN") = 229.35481262207 ;
vmfb("c_Textiles","a_FoodProc","IND") = 33.1143684387207 ;
vmfb("c_Textiles","a_FoodProc","SSA") = 279.661285400391 ;
vmfb("c_Textiles","a_FoodProc","ROW") = 1880.78942871094 ;
vmfb("c_Textiles","a_Energy","USA") = 80.2283020019531 ;
vmfb("c_Textiles","a_Energy","EU_28") = 414.32177734375 ;
vmfb("c_Textiles","a_Energy","CHN") = 91.4542770385742 ;
vmfb("c_Textiles","a_Energy","JPN") = 47.526554107666 ;
vmfb("c_Textiles","a_Energy","IND") = 17.3582191467285 ;
vmfb("c_Textiles","a_Energy","SSA") = 223.795761108398 ;
vmfb("c_Textiles","a_Energy","ROW") = 1096.54162597656 ;
vmfb("c_Textiles","a_Textiles","USA") = 14978.4873046875 ;
vmfb("c_Textiles","a_Textiles","EU_28") = 75321.5390625 ;
vmfb("c_Textiles","a_Textiles","CHN") = 24360.6328125 ;
vmfb("c_Textiles","a_Textiles","JPN") = 6578.58154296875 ;
vmfb("c_Textiles","a_Textiles","IND") = 2834.12353515625 ;
vmfb("c_Textiles","a_Textiles","SSA") = 4102.33984375 ;
vmfb("c_Textiles","a_Textiles","ROW") = 108530.4375 ;
vmfb("c_Textiles","a_Chem","USA") = 1175.65319824219 ;
vmfb("c_Textiles","a_Chem","EU_28") = 10291.66015625 ;
vmfb("c_Textiles","a_Chem","CHN") = 1420.92419433594 ;
vmfb("c_Textiles","a_Chem","JPN") = 615.876831054688 ;
vmfb("c_Textiles","a_Chem","IND") = 153.10334777832 ;
vmfb("c_Textiles","a_Chem","SSA") = 146.906936645508 ;
vmfb("c_Textiles","a_Chem","ROW") = 4597.23486328125 ;
vmfb("c_Textiles","a_Manuf","USA") = 6945.9658203125 ;
vmfb("c_Textiles","a_Manuf","EU_28") = 19785.103515625 ;
vmfb("c_Textiles","a_Manuf","CHN") = 3883.8671875 ;
vmfb("c_Textiles","a_Manuf","JPN") = 3283.08935546875 ;
vmfb("c_Textiles","a_Manuf","IND") = 248.33837890625 ;
vmfb("c_Textiles","a_Manuf","SSA") = 1112.40612792969 ;
vmfb("c_Textiles","a_Manuf","ROW") = 15067.1552734375 ;
vmfb("c_Textiles","a_ForestFish","USA") = 68.2127227783203 ;
vmfb("c_Textiles","a_ForestFish","EU_28") = 394.379089355469 ;
vmfb("c_Textiles","a_ForestFish","CHN") = 11.2386322021484 ;
vmfb("c_Textiles","a_ForestFish","JPN") = 180.685440063477 ;
vmfb("c_Textiles","a_ForestFish","IND") = 58.649242401123 ;
vmfb("c_Textiles","a_ForestFish","SSA") = 258.237701416016 ;
vmfb("c_Textiles","a_ForestFish","ROW") = 627.951110839844 ;
vmfb("c_Textiles","a_Svces","USA") = 7790.779296875 ;
vmfb("c_Textiles","a_Svces","EU_28") = 31213.09375 ;
vmfb("c_Textiles","a_Svces","CHN") = 4468.146484375 ;
vmfb("c_Textiles","a_Svces","JPN") = 10582.1259765625 ;
vmfb("c_Textiles","a_Svces","IND") = 466.895904541016 ;
vmfb("c_Textiles","a_Svces","SSA") = 3504.5966796875 ;
vmfb("c_Textiles","a_Svces","ROW") = 29657.08203125 ;
vmfb("c_Chem","a_Rice","USA") = 336.256256103516 ;
vmfb("c_Chem","a_Rice","EU_28") = 78.5113983154297 ;
vmfb("c_Chem","a_Rice","CHN") = 874.179260253906 ;
vmfb("c_Chem","a_Rice","JPN") = 337.000640869141 ;
vmfb("c_Chem","a_Rice","IND") = 1452.7177734375 ;
vmfb("c_Chem","a_Rice","SSA") = 482.510925292969 ;
vmfb("c_Chem","a_Rice","ROW") = 5471.0634765625 ;
vmfb("c_Chem","a_Crops","USA") = 3499.20336914062 ;
vmfb("c_Chem","a_Crops","EU_28") = 8561.431640625 ;
vmfb("c_Chem","a_Crops","CHN") = 1808.45788574219 ;
vmfb("c_Chem","a_Crops","JPN") = 435.807281494141 ;
vmfb("c_Chem","a_Crops","IND") = 2769.43725585938 ;
vmfb("c_Chem","a_Crops","SSA") = 5955.1572265625 ;
vmfb("c_Chem","a_Crops","ROW") = 25949.765625 ;
vmfb("c_Chem","a_Livestock","USA") = 977.950134277344 ;
vmfb("c_Chem","a_Livestock","EU_28") = 2962.92211914062 ;
vmfb("c_Chem","a_Livestock","CHN") = 307.203643798828 ;
vmfb("c_Chem","a_Livestock","JPN") = 97.1916580200195 ;
vmfb("c_Chem","a_Livestock","IND") = 23.8188323974609 ;
vmfb("c_Chem","a_Livestock","SSA") = 495.320190429688 ;
vmfb("c_Chem","a_Livestock","ROW") = 6393.37646484375 ;
vmfb("c_Chem","a_FoodProc","USA") = 5918.02490234375 ;
vmfb("c_Chem","a_FoodProc","EU_28") = 25676.94140625 ;
vmfb("c_Chem","a_FoodProc","CHN") = 3020.66821289062 ;
vmfb("c_Chem","a_FoodProc","JPN") = 1509.85485839844 ;
vmfb("c_Chem","a_FoodProc","IND") = 1512.08264160156 ;
vmfb("c_Chem","a_FoodProc","SSA") = 1778.94152832031 ;
vmfb("c_Chem","a_FoodProc","ROW") = 27190.259765625 ;
vmfb("c_Chem","a_Energy","USA") = 3361.4951171875 ;
vmfb("c_Chem","a_Energy","EU_28") = 10652.884765625 ;
vmfb("c_Chem","a_Energy","CHN") = 2189.80810546875 ;
vmfb("c_Chem","a_Energy","JPN") = 277.488830566406 ;
vmfb("c_Chem","a_Energy","IND") = 4291.701171875 ;
vmfb("c_Chem","a_Energy","SSA") = 2220.34545898438 ;
vmfb("c_Chem","a_Energy","ROW") = 24721.3828125 ;
vmfb("c_Chem","a_Textiles","USA") = 4881.47216796875 ;
vmfb("c_Chem","a_Textiles","EU_28") = 19646.373046875 ;
vmfb("c_Chem","a_Textiles","CHN") = 7451.26123046875 ;
vmfb("c_Chem","a_Textiles","JPN") = 975.252319335938 ;
vmfb("c_Chem","a_Textiles","IND") = 6873.8466796875 ;
vmfb("c_Chem","a_Textiles","SSA") = 1018.01043701172 ;
vmfb("c_Chem","a_Textiles","ROW") = 25575.537109375 ;
vmfb("c_Chem","a_Chem","USA") = 62522.203125 ;
vmfb("c_Chem","a_Chem","EU_28") = 298168.46875 ;
vmfb("c_Chem","a_Chem","CHN") = 126523.9453125 ;
vmfb("c_Chem","a_Chem","JPN") = 29270.759765625 ;
vmfb("c_Chem","a_Chem","IND") = 24828.85546875 ;
vmfb("c_Chem","a_Chem","SSA") = 7950.75537109375 ;
vmfb("c_Chem","a_Chem","ROW") = 248521.765625 ;
vmfb("c_Chem","a_Manuf","USA") = 32815.58203125 ;
vmfb("c_Chem","a_Manuf","EU_28") = 115286.359375 ;
vmfb("c_Chem","a_Manuf","CHN") = 54956.5859375 ;
vmfb("c_Chem","a_Manuf","JPN") = 11991.7802734375 ;
vmfb("c_Chem","a_Manuf","IND") = 6795.3505859375 ;
vmfb("c_Chem","a_Manuf","SSA") = 5862.4970703125 ;
vmfb("c_Chem","a_Manuf","ROW") = 135011.375 ;
vmfb("c_Chem","a_ForestFish","USA") = 81.0532836914062 ;
vmfb("c_Chem","a_ForestFish","EU_28") = 931.353149414062 ;
vmfb("c_Chem","a_ForestFish","CHN") = 222.408660888672 ;
vmfb("c_Chem","a_ForestFish","JPN") = 68.338493347168 ;
vmfb("c_Chem","a_ForestFish","IND") = 36.8709564208984 ;
vmfb("c_Chem","a_ForestFish","SSA") = 339.099151611328 ;
vmfb("c_Chem","a_ForestFish","ROW") = 1960.42309570312 ;
vmfb("c_Chem","a_Svces","USA") = 68209.1640625 ;
vmfb("c_Chem","a_Svces","EU_28") = 219728.796875 ;
vmfb("c_Chem","a_Svces","CHN") = 29939.66015625 ;
vmfb("c_Chem","a_Svces","JPN") = 22922.3515625 ;
vmfb("c_Chem","a_Svces","IND") = 4269.57373046875 ;
vmfb("c_Chem","a_Svces","SSA") = 10201.04296875 ;
vmfb("c_Chem","a_Svces","ROW") = 173757.453125 ;
vmfb("c_Manuf","a_Rice","USA") = 20.1103191375732 ;
vmfb("c_Manuf","a_Rice","EU_28") = 64.2129058837891 ;
vmfb("c_Manuf","a_Rice","CHN") = 381.101165771484 ;
vmfb("c_Manuf","a_Rice","JPN") = 19.2247638702393 ;
vmfb("c_Manuf","a_Rice","IND") = 41.4170570373535 ;
vmfb("c_Manuf","a_Rice","SSA") = 127.240341186523 ;
vmfb("c_Manuf","a_Rice","ROW") = 1244.3984375 ;
vmfb("c_Manuf","a_Crops","USA") = 1311.69470214844 ;
vmfb("c_Manuf","a_Crops","EU_28") = 2980.20263671875 ;
vmfb("c_Manuf","a_Crops","CHN") = 117.253700256348 ;
vmfb("c_Manuf","a_Crops","JPN") = 46.9631614685059 ;
vmfb("c_Manuf","a_Crops","IND") = 38.6453094482422 ;
vmfb("c_Manuf","a_Crops","SSA") = 3815.34912109375 ;
vmfb("c_Manuf","a_Crops","ROW") = 5243.52685546875 ;
vmfb("c_Manuf","a_Livestock","USA") = 809.351684570312 ;
vmfb("c_Manuf","a_Livestock","EU_28") = 1215.09204101562 ;
vmfb("c_Manuf","a_Livestock","CHN") = 145.132431030273 ;
vmfb("c_Manuf","a_Livestock","JPN") = 30.0148849487305 ;
vmfb("c_Manuf","a_Livestock","IND") = 26.2641315460205 ;
vmfb("c_Manuf","a_Livestock","SSA") = 478.744262695312 ;
vmfb("c_Manuf","a_Livestock","ROW") = 3133.21020507812 ;
vmfb("c_Manuf","a_FoodProc","USA") = 3333.51123046875 ;
vmfb("c_Manuf","a_FoodProc","EU_28") = 25038.70703125 ;
vmfb("c_Manuf","a_FoodProc","CHN") = 3251.40161132812 ;
vmfb("c_Manuf","a_FoodProc","JPN") = 1122.09851074219 ;
vmfb("c_Manuf","a_FoodProc","IND") = 986.878356933594 ;
vmfb("c_Manuf","a_FoodProc","SSA") = 3769.46484375 ;
vmfb("c_Manuf","a_FoodProc","ROW") = 28327.232421875 ;
vmfb("c_Manuf","a_Energy","USA") = 10298.84375 ;
vmfb("c_Manuf","a_Energy","EU_28") = 22295.453125 ;
vmfb("c_Manuf","a_Energy","CHN") = 12090.1474609375 ;
vmfb("c_Manuf","a_Energy","JPN") = 415.475982666016 ;
vmfb("c_Manuf","a_Energy","IND") = 3880.18359375 ;
vmfb("c_Manuf","a_Energy","SSA") = 9165.57421875 ;
vmfb("c_Manuf","a_Energy","ROW") = 99231.0859375 ;
vmfb("c_Manuf","a_Textiles","USA") = 1881.35607910156 ;
vmfb("c_Manuf","a_Textiles","EU_28") = 10124.7216796875 ;
vmfb("c_Manuf","a_Textiles","CHN") = 2826.78979492188 ;
vmfb("c_Manuf","a_Textiles","JPN") = 133.351943969727 ;
vmfb("c_Manuf","a_Textiles","IND") = 1146.22741699219 ;
vmfb("c_Manuf","a_Textiles","SSA") = 982.229187011719 ;
vmfb("c_Manuf","a_Textiles","ROW") = 8989.20703125 ;
vmfb("c_Manuf","a_Chem","USA") = 8435.60546875 ;
vmfb("c_Manuf","a_Chem","EU_28") = 42994.828125 ;
vmfb("c_Manuf","a_Chem","CHN") = 11495.833984375 ;
vmfb("c_Manuf","a_Chem","JPN") = 1721.37805175781 ;
vmfb("c_Manuf","a_Chem","IND") = 2053.82666015625 ;
vmfb("c_Manuf","a_Chem","SSA") = 2092.62866210938 ;
vmfb("c_Manuf","a_Chem","ROW") = 36320.0625 ;
vmfb("c_Manuf","a_Manuf","USA") = 402664.4375 ;
vmfb("c_Manuf","a_Manuf","EU_28") = 1327404.625 ;
vmfb("c_Manuf","a_Manuf","CHN") = 689625.1875 ;
vmfb("c_Manuf","a_Manuf","JPN") = 171939.796875 ;
vmfb("c_Manuf","a_Manuf","IND") = 104589.0625 ;
vmfb("c_Manuf","a_Manuf","SSA") = 36822.12890625 ;
vmfb("c_Manuf","a_Manuf","ROW") = 1293633.875 ;
vmfb("c_Manuf","a_ForestFish","USA") = 169.435348510742 ;
vmfb("c_Manuf","a_ForestFish","EU_28") = 2005.83288574219 ;
vmfb("c_Manuf","a_ForestFish","CHN") = 323.909606933594 ;
vmfb("c_Manuf","a_ForestFish","JPN") = 136.238525390625 ;
vmfb("c_Manuf","a_ForestFish","IND") = 560.278503417969 ;
vmfb("c_Manuf","a_ForestFish","SSA") = 1745.87902832031 ;
vmfb("c_Manuf","a_ForestFish","ROW") = 4586.98974609375 ;
vmfb("c_Manuf","a_Svces","USA") = 221770.59375 ;
vmfb("c_Manuf","a_Svces","EU_28") = 488908.34375 ;
vmfb("c_Manuf","a_Svces","CHN") = 103427.5 ;
vmfb("c_Manuf","a_Svces","JPN") = 49196.83203125 ;
vmfb("c_Manuf","a_Svces","IND") = 40041.47265625 ;
vmfb("c_Manuf","a_Svces","SSA") = 51459.10546875 ;
vmfb("c_Manuf","a_Svces","ROW") = 688522.5 ;
vmfb("c_ForestFish","a_Rice","USA") = 0.000516519299708307 ;
vmfb("c_ForestFish","a_Rice","EU_28") = 5.42722034454346 ;
vmfb("c_ForestFish","a_Rice","CHN") = 382.945281982422 ;
vmfb("c_ForestFish","a_Rice","JPN") = 0.0345414578914642 ;
vmfb("c_ForestFish","a_Rice","IND") = 0.0666260868310928 ;
vmfb("c_ForestFish","a_Rice","SSA") = 0.0719611123204231 ;
vmfb("c_ForestFish","a_Rice","ROW") = 12.7036561965942 ;
vmfb("c_ForestFish","a_Crops","USA") = 0.00210910197347403 ;
vmfb("c_ForestFish","a_Crops","EU_28") = 15.9181280136108 ;
vmfb("c_ForestFish","a_Crops","CHN") = 0.854096949100494 ;
vmfb("c_ForestFish","a_Crops","JPN") = 1.06434607505798 ;
vmfb("c_ForestFish","a_Crops","IND") = 0.0879000425338745 ;
vmfb("c_ForestFish","a_Crops","SSA") = 2.99829387664795 ;
vmfb("c_ForestFish","a_Crops","ROW") = 17.1201095581055 ;
vmfb("c_ForestFish","a_Livestock","USA") = 0.00525129493325949 ;
vmfb("c_ForestFish","a_Livestock","EU_28") = 9.77484130859375 ;
vmfb("c_ForestFish","a_Livestock","CHN") = 3.90350365638733 ;
vmfb("c_ForestFish","a_Livestock","JPN") = 0.00688979495316744 ;
vmfb("c_ForestFish","a_Livestock","IND") = 1.66604006290436 ;
vmfb("c_ForestFish","a_Livestock","SSA") = 1.01743829250336 ;
vmfb("c_ForestFish","a_Livestock","ROW") = 64.2416763305664 ;
vmfb("c_ForestFish","a_FoodProc","USA") = 1618.54956054688 ;
vmfb("c_ForestFish","a_FoodProc","EU_28") = 5035.79296875 ;
vmfb("c_ForestFish","a_FoodProc","CHN") = 930.513610839844 ;
vmfb("c_ForestFish","a_FoodProc","JPN") = 1428.75366210938 ;
vmfb("c_ForestFish","a_FoodProc","IND") = 42.0829544067383 ;
vmfb("c_ForestFish","a_FoodProc","SSA") = 90.6483688354492 ;
vmfb("c_ForestFish","a_FoodProc","ROW") = 2854.18432617188 ;
vmfb("c_ForestFish","a_Energy","USA") = 0.221308067440987 ;
vmfb("c_ForestFish","a_Energy","EU_28") = 61.9907608032227 ;
vmfb("c_ForestFish","a_Energy","CHN") = 29.1070556640625 ;
vmfb("c_ForestFish","a_Energy","JPN") = 0.0482977330684662 ;
vmfb("c_ForestFish","a_Energy","IND") = 5.29918813705444 ;
vmfb("c_ForestFish","a_Energy","SSA") = 0.811533570289612 ;
vmfb("c_ForestFish","a_Energy","ROW") = 44.4896278381348 ;
vmfb("c_ForestFish","a_Textiles","USA") = 16.2832469940186 ;
vmfb("c_ForestFish","a_Textiles","EU_28") = 115.541763305664 ;
vmfb("c_ForestFish","a_Textiles","CHN") = 85.7846145629883 ;
vmfb("c_ForestFish","a_Textiles","JPN") = 2.21394038200378 ;
vmfb("c_ForestFish","a_Textiles","IND") = 4.08374261856079 ;
vmfb("c_ForestFish","a_Textiles","SSA") = 0.72073358297348 ;
vmfb("c_ForestFish","a_Textiles","ROW") = 14.0299978256226 ;
vmfb("c_ForestFish","a_Chem","USA") = 337.98681640625 ;
vmfb("c_ForestFish","a_Chem","EU_28") = 379.121887207031 ;
vmfb("c_ForestFish","a_Chem","CHN") = 2843.56982421875 ;
vmfb("c_ForestFish","a_Chem","JPN") = 18.8869514465332 ;
vmfb("c_ForestFish","a_Chem","IND") = 27.8359642028809 ;
vmfb("c_ForestFish","a_Chem","SSA") = 3.61896920204163 ;
vmfb("c_ForestFish","a_Chem","ROW") = 320.905395507812 ;
vmfb("c_ForestFish","a_Manuf","USA") = 27.3647727966309 ;
vmfb("c_ForestFish","a_Manuf","EU_28") = 4094.9658203125 ;
vmfb("c_ForestFish","a_Manuf","CHN") = 5650.58935546875 ;
vmfb("c_ForestFish","a_Manuf","JPN") = 593.278015136719 ;
vmfb("c_ForestFish","a_Manuf","IND") = 586.443786621094 ;
vmfb("c_ForestFish","a_Manuf","SSA") = 46.6202583312988 ;
vmfb("c_ForestFish","a_Manuf","ROW") = 2173.76196289062 ;
vmfb("c_ForestFish","a_ForestFish","USA") = 11.0379991531372 ;
vmfb("c_ForestFish","a_ForestFish","EU_28") = 903.454406738281 ;
vmfb("c_ForestFish","a_ForestFish","CHN") = 885.725158691406 ;
vmfb("c_ForestFish","a_ForestFish","JPN") = 206.510101318359 ;
vmfb("c_ForestFish","a_ForestFish","IND") = 24.3824825286865 ;
vmfb("c_ForestFish","a_ForestFish","SSA") = 8.47243785858154 ;
vmfb("c_ForestFish","a_ForestFish","ROW") = 943.237548828125 ;
vmfb("c_ForestFish","a_Svces","USA") = 791.931640625 ;
vmfb("c_ForestFish","a_Svces","EU_28") = 2597.39038085938 ;
vmfb("c_ForestFish","a_Svces","CHN") = 2482.73681640625 ;
vmfb("c_ForestFish","a_Svces","JPN") = 582.663513183594 ;
vmfb("c_ForestFish","a_Svces","IND") = 696.639831542969 ;
vmfb("c_ForestFish","a_Svces","SSA") = 8.40602779388428 ;
vmfb("c_ForestFish","a_Svces","ROW") = 1787.19714355469 ;
vmfb("c_Svces","a_Rice","USA") = 85.674430847168 ;
vmfb("c_Svces","a_Rice","EU_28") = 87.7612457275391 ;
vmfb("c_Svces","a_Rice","CHN") = 1433.78759765625 ;
vmfb("c_Svces","a_Rice","JPN") = 150.218215942383 ;
vmfb("c_Svces","a_Rice","IND") = 137.449905395508 ;
vmfb("c_Svces","a_Rice","SSA") = 105.752006530762 ;
vmfb("c_Svces","a_Rice","ROW") = 674.609497070312 ;
vmfb("c_Svces","a_Crops","USA") = 522.748901367188 ;
vmfb("c_Svces","a_Crops","EU_28") = 2901.72338867188 ;
vmfb("c_Svces","a_Crops","CHN") = 342.2568359375 ;
vmfb("c_Svces","a_Crops","JPN") = 83.3237991333008 ;
vmfb("c_Svces","a_Crops","IND") = 114.751281738281 ;
vmfb("c_Svces","a_Crops","SSA") = 916.368347167969 ;
vmfb("c_Svces","a_Crops","ROW") = 3172.06518554688 ;
vmfb("c_Svces","a_Livestock","USA") = 304.044494628906 ;
vmfb("c_Svces","a_Livestock","EU_28") = 1552.22314453125 ;
vmfb("c_Svces","a_Livestock","CHN") = 620.156921386719 ;
vmfb("c_Svces","a_Livestock","JPN") = 123.142486572266 ;
vmfb("c_Svces","a_Livestock","IND") = 121.746276855469 ;
vmfb("c_Svces","a_Livestock","SSA") = 388.288146972656 ;
vmfb("c_Svces","a_Livestock","ROW") = 1701.64404296875 ;
vmfb("c_Svces","a_FoodProc","USA") = 3781.22412109375 ;
vmfb("c_Svces","a_FoodProc","EU_28") = 40634.24609375 ;
vmfb("c_Svces","a_FoodProc","CHN") = 9207.2666015625 ;
vmfb("c_Svces","a_FoodProc","JPN") = 1507.55017089844 ;
vmfb("c_Svces","a_FoodProc","IND") = 1215.5341796875 ;
vmfb("c_Svces","a_FoodProc","SSA") = 2425.79736328125 ;
vmfb("c_Svces","a_FoodProc","ROW") = 15957.2705078125 ;
vmfb("c_Svces","a_Energy","USA") = 5807.34375 ;
vmfb("c_Svces","a_Energy","EU_28") = 12724.193359375 ;
vmfb("c_Svces","a_Energy","CHN") = 6266.91796875 ;
vmfb("c_Svces","a_Energy","JPN") = 3038.3955078125 ;
vmfb("c_Svces","a_Energy","IND") = 1494.13024902344 ;
vmfb("c_Svces","a_Energy","SSA") = 4639.87109375 ;
vmfb("c_Svces","a_Energy","ROW") = 37208.8046875 ;
vmfb("c_Svces","a_Textiles","USA") = 639.780090332031 ;
vmfb("c_Svces","a_Textiles","EU_28") = 11591.6171875 ;
vmfb("c_Svces","a_Textiles","CHN") = 8195.265625 ;
vmfb("c_Svces","a_Textiles","JPN") = 214.019424438477 ;
vmfb("c_Svces","a_Textiles","IND") = 1621.03967285156 ;
vmfb("c_Svces","a_Textiles","SSA") = 774.8310546875 ;
vmfb("c_Svces","a_Textiles","ROW") = 7962.80908203125 ;
vmfb("c_Svces","a_Chem","USA") = 7133.40185546875 ;
vmfb("c_Svces","a_Chem","EU_28") = 64703.67578125 ;
vmfb("c_Svces","a_Chem","CHN") = 17251.2578125 ;
vmfb("c_Svces","a_Chem","JPN") = 2287.09399414062 ;
vmfb("c_Svces","a_Chem","IND") = 802.887878417969 ;
vmfb("c_Svces","a_Chem","SSA") = 1067.64685058594 ;
vmfb("c_Svces","a_Chem","ROW") = 23961.54296875 ;
vmfb("c_Svces","a_Manuf","USA") = 20322.466796875 ;
vmfb("c_Svces","a_Manuf","EU_28") = 188260.03125 ;
vmfb("c_Svces","a_Manuf","CHN") = 61344.69921875 ;
vmfb("c_Svces","a_Manuf","JPN") = 11280.939453125 ;
vmfb("c_Svces","a_Manuf","IND") = 5413.53173828125 ;
vmfb("c_Svces","a_Manuf","SSA") = 6236.35693359375 ;
vmfb("c_Svces","a_Manuf","ROW") = 86306.265625 ;
vmfb("c_Svces","a_ForestFish","USA") = 62.2280693054199 ;
vmfb("c_Svces","a_ForestFish","EU_28") = 1177.48461914062 ;
vmfb("c_Svces","a_ForestFish","CHN") = 822.152282714844 ;
vmfb("c_Svces","a_ForestFish","JPN") = 98.8945922851562 ;
vmfb("c_Svces","a_ForestFish","IND") = 145.191711425781 ;
vmfb("c_Svces","a_ForestFish","SSA") = 975.370422363281 ;
vmfb("c_Svces","a_ForestFish","ROW") = 2712.5693359375 ;
vmfb("c_Svces","a_Svces","USA") = 218014.03125 ;
vmfb("c_Svces","a_Svces","EU_28") = 900785.3125 ;
vmfb("c_Svces","a_Svces","CHN") = 113669.9453125 ;
vmfb("c_Svces","a_Svces","JPN") = 63960.15625 ;
vmfb("c_Svces","a_Svces","IND") = 19290.59765625 ;
vmfb("c_Svces","a_Svces","SSA") = 32529.9140625 ;
vmfb("c_Svces","a_Svces","ROW") = 523478.75 ;
parameter vmfp(*,*,*) ;
vmfp("c_Rice","a_Rice","USA") = 0.706555128097534 ;
vmfp("c_Rice","a_Rice","EU_28") = 52.8543319702148 ;
vmfp("c_Rice","a_Rice","CHN") = 105.066184997559 ;
vmfp("c_Rice","a_Rice","JPN") = 8.62018966674805 ;
vmfp("c_Rice","a_Rice","IND") = 4.67905330657959 ;
vmfp("c_Rice","a_Rice","SSA") = 102.558059692383 ;
vmfp("c_Rice","a_Rice","ROW") = 987.479248046875 ;
vmfp("c_Rice","a_Crops","USA") = 0.613999307155609 ;
vmfp("c_Rice","a_Crops","EU_28") = 82.2246704101562 ;
vmfp("c_Rice","a_Crops","CHN") = 0.720377266407013 ;
vmfp("c_Rice","a_Crops","JPN") = 0.0291290450841188 ;
vmfp("c_Rice","a_Crops","IND") = 0.0665310025215149 ;
vmfp("c_Rice","a_Crops","SSA") = 44.7559814453125 ;
vmfp("c_Rice","a_Crops","ROW") = 132.476623535156 ;
vmfp("c_Rice","a_Livestock","USA") = 1.83720195293427 ;
vmfp("c_Rice","a_Livestock","EU_28") = 11.4778165817261 ;
vmfp("c_Rice","a_Livestock","CHN") = 1.65955448150635 ;
vmfp("c_Rice","a_Livestock","JPN") = 0.240080326795578 ;
vmfp("c_Rice","a_Livestock","IND") = 0.0701385661959648 ;
vmfp("c_Rice","a_Livestock","SSA") = 23.0372314453125 ;
vmfp("c_Rice","a_Livestock","ROW") = 213.593215942383 ;
vmfp("c_Rice","a_FoodProc","USA") = 90.2612838745117 ;
vmfp("c_Rice","a_FoodProc","EU_28") = 847.082824707031 ;
vmfp("c_Rice","a_FoodProc","CHN") = 1287.50231933594 ;
vmfp("c_Rice","a_FoodProc","JPN") = 203.304916381836 ;
vmfp("c_Rice","a_FoodProc","IND") = 4.29333353042603 ;
vmfp("c_Rice","a_FoodProc","SSA") = 795.242248535156 ;
vmfp("c_Rice","a_FoodProc","ROW") = 4932.0859375 ;
vmfp("c_Rice","a_Energy","USA") = 0.291282176971436 ;
vmfp("c_Rice","a_Energy","EU_28") = 1.01857125759125 ;
vmfp("c_Rice","a_Energy","CHN") = 0.352354824542999 ;
vmfp("c_Rice","a_Energy","JPN") = 0.0397806987166405 ;
vmfp("c_Rice","a_Energy","IND") = 0.0401608012616634 ;
vmfp("c_Rice","a_Energy","SSA") = 0.161852404475212 ;
vmfp("c_Rice","a_Energy","ROW") = 6.47841835021973 ;
vmfp("c_Rice","a_Textiles","USA") = 0.136291652917862 ;
vmfp("c_Rice","a_Textiles","EU_28") = 2.47844552993774 ;
vmfp("c_Rice","a_Textiles","CHN") = 2.83284854888916 ;
vmfp("c_Rice","a_Textiles","JPN") = 0.0164283215999603 ;
vmfp("c_Rice","a_Textiles","IND") = 0.0380892865359783 ;
vmfp("c_Rice","a_Textiles","SSA") = 11.6116218566895 ;
vmfp("c_Rice","a_Textiles","ROW") = 26.1370334625244 ;
vmfp("c_Rice","a_Chem","USA") = 1.46749210357666 ;
vmfp("c_Rice","a_Chem","EU_28") = 10.4004001617432 ;
vmfp("c_Rice","a_Chem","CHN") = 6.28980922698975 ;
vmfp("c_Rice","a_Chem","JPN") = 0.399110734462738 ;
vmfp("c_Rice","a_Chem","IND") = 0.059806440025568 ;
vmfp("c_Rice","a_Chem","SSA") = 12.3702039718628 ;
vmfp("c_Rice","a_Chem","ROW") = 35.7990951538086 ;
vmfp("c_Rice","a_Manuf","USA") = 1.66545939445496 ;
vmfp("c_Rice","a_Manuf","EU_28") = 14.9468727111816 ;
vmfp("c_Rice","a_Manuf","CHN") = 3.38683247566223 ;
vmfp("c_Rice","a_Manuf","JPN") = 0.488808244466782 ;
vmfp("c_Rice","a_Manuf","IND") = 0.113636828958988 ;
vmfp("c_Rice","a_Manuf","SSA") = 14.9048280715942 ;
vmfp("c_Rice","a_Manuf","ROW") = 28.428638458252 ;
vmfp("c_Rice","a_ForestFish","USA") = 0.0536093860864639 ;
vmfp("c_Rice","a_ForestFish","EU_28") = 3.10471606254578 ;
vmfp("c_Rice","a_ForestFish","CHN") = 3.70061922073364 ;
vmfp("c_Rice","a_ForestFish","JPN") = 0.560047328472137 ;
vmfp("c_Rice","a_ForestFish","IND") = 0.0636090040206909 ;
vmfp("c_Rice","a_ForestFish","SSA") = 2.98385524749756 ;
vmfp("c_Rice","a_ForestFish","ROW") = 26.8313465118408 ;
vmfp("c_Rice","a_Svces","USA") = 174.946746826172 ;
vmfp("c_Rice","a_Svces","EU_28") = 768.330749511719 ;
vmfp("c_Rice","a_Svces","CHN") = 52.5831871032715 ;
vmfp("c_Rice","a_Svces","JPN") = 200.328918457031 ;
vmfp("c_Rice","a_Svces","IND") = 1.48907256126404 ;
vmfp("c_Rice","a_Svces","SSA") = 332.92724609375 ;
vmfp("c_Rice","a_Svces","ROW") = 1376.22094726562 ;
vmfp("c_Crops","a_Rice","USA") = 61.6806907653809 ;
vmfp("c_Crops","a_Rice","EU_28") = 31.7012996673584 ;
vmfp("c_Crops","a_Rice","CHN") = 3657.98413085938 ;
vmfp("c_Crops","a_Rice","JPN") = 344.178558349609 ;
vmfp("c_Crops","a_Rice","IND") = 31.8972053527832 ;
vmfp("c_Crops","a_Rice","SSA") = 41.8672485351562 ;
vmfp("c_Crops","a_Rice","ROW") = 2329.25463867188 ;
vmfp("c_Crops","a_Crops","USA") = 574.266784667969 ;
vmfp("c_Crops","a_Crops","EU_28") = 3280.21508789062 ;
vmfp("c_Crops","a_Crops","CHN") = 1228.35998535156 ;
vmfp("c_Crops","a_Crops","JPN") = 237.168685913086 ;
vmfp("c_Crops","a_Crops","IND") = 237.604293823242 ;
vmfp("c_Crops","a_Crops","SSA") = 444.759521484375 ;
vmfp("c_Crops","a_Crops","ROW") = 5695.24951171875 ;
vmfp("c_Crops","a_Livestock","USA") = 869.3125 ;
vmfp("c_Crops","a_Livestock","EU_28") = 4062.38525390625 ;
vmfp("c_Crops","a_Livestock","CHN") = 1535.7587890625 ;
vmfp("c_Crops","a_Livestock","JPN") = 686.87353515625 ;
vmfp("c_Crops","a_Livestock","IND") = 327.744506835938 ;
vmfp("c_Crops","a_Livestock","SSA") = 544.327880859375 ;
vmfp("c_Crops","a_Livestock","ROW") = 13505.4287109375 ;
vmfp("c_Crops","a_FoodProc","USA") = 13406.5927734375 ;
vmfp("c_Crops","a_FoodProc","EU_28") = 62253.50390625 ;
vmfp("c_Crops","a_FoodProc","CHN") = 26102.072265625 ;
vmfp("c_Crops","a_FoodProc","JPN") = 13591.845703125 ;
vmfp("c_Crops","a_FoodProc","IND") = 2293.484375 ;
vmfp("c_Crops","a_FoodProc","SSA") = 4209.642578125 ;
vmfp("c_Crops","a_FoodProc","ROW") = 88680.421875 ;
vmfp("c_Crops","a_Energy","USA") = 1.86891627311707 ;
vmfp("c_Crops","a_Energy","EU_28") = 83.193359375 ;
vmfp("c_Crops","a_Energy","CHN") = 1.85608339309692 ;
vmfp("c_Crops","a_Energy","JPN") = 0.0610022284090519 ;
vmfp("c_Crops","a_Energy","IND") = 3.14749479293823 ;
vmfp("c_Crops","a_Energy","SSA") = 2.7949275970459 ;
vmfp("c_Crops","a_Energy","ROW") = 73.9005584716797 ;
vmfp("c_Crops","a_Textiles","USA") = 131.127014160156 ;
vmfp("c_Crops","a_Textiles","EU_28") = 504.965362548828 ;
vmfp("c_Crops","a_Textiles","CHN") = 5229.65869140625 ;
vmfp("c_Crops","a_Textiles","JPN") = 134.613006591797 ;
vmfp("c_Crops","a_Textiles","IND") = 558.134582519531 ;
vmfp("c_Crops","a_Textiles","SSA") = 159.433547973633 ;
vmfp("c_Crops","a_Textiles","ROW") = 7816.7568359375 ;
vmfp("c_Crops","a_Chem","USA") = 297.162017822266 ;
vmfp("c_Crops","a_Chem","EU_28") = 2400.3935546875 ;
vmfp("c_Crops","a_Chem","CHN") = 1352.12536621094 ;
vmfp("c_Crops","a_Chem","JPN") = 1079.193359375 ;
vmfp("c_Crops","a_Chem","IND") = 363.2119140625 ;
vmfp("c_Crops","a_Chem","SSA") = 44.0930442810059 ;
vmfp("c_Crops","a_Chem","ROW") = 2843.25122070312 ;
vmfp("c_Crops","a_Manuf","USA") = 69.2546768188477 ;
vmfp("c_Crops","a_Manuf","EU_28") = 526.130187988281 ;
vmfp("c_Crops","a_Manuf","CHN") = 699.818908691406 ;
vmfp("c_Crops","a_Manuf","JPN") = 27.9895572662354 ;
vmfp("c_Crops","a_Manuf","IND") = 28.8558979034424 ;
vmfp("c_Crops","a_Manuf","SSA") = 78.6627578735352 ;
vmfp("c_Crops","a_Manuf","ROW") = 840.709228515625 ;
vmfp("c_Crops","a_ForestFish","USA") = 24.950777053833 ;
vmfp("c_Crops","a_ForestFish","EU_28") = 288.074554443359 ;
vmfp("c_Crops","a_ForestFish","CHN") = 187.516189575195 ;
vmfp("c_Crops","a_ForestFish","JPN") = 0.146656960248947 ;
vmfp("c_Crops","a_ForestFish","IND") = 0.397847771644592 ;
vmfp("c_Crops","a_ForestFish","SSA") = 31.2782115936279 ;
vmfp("c_Crops","a_ForestFish","ROW") = 307.848236083984 ;
vmfp("c_Crops","a_Svces","USA") = 5379.783203125 ;
vmfp("c_Crops","a_Svces","EU_28") = 9938.57421875 ;
vmfp("c_Crops","a_Svces","CHN") = 1983.95031738281 ;
vmfp("c_Crops","a_Svces","JPN") = 1453.03930664062 ;
vmfp("c_Crops","a_Svces","IND") = 583.080688476562 ;
vmfp("c_Crops","a_Svces","SSA") = 302.434967041016 ;
vmfp("c_Crops","a_Svces","ROW") = 13309.7490234375 ;
vmfp("c_Livestock","a_Rice","USA") = 0.331335127353668 ;
vmfp("c_Livestock","a_Rice","EU_28") = 19.9546489715576 ;
vmfp("c_Livestock","a_Rice","CHN") = 202.941680908203 ;
vmfp("c_Livestock","a_Rice","JPN") = 2.76556038856506 ;
vmfp("c_Livestock","a_Rice","IND") = 29.1308364868164 ;
vmfp("c_Livestock","a_Rice","SSA") = 1.49125528335571 ;
vmfp("c_Livestock","a_Rice","ROW") = 73.7988662719727 ;
vmfp("c_Livestock","a_Crops","USA") = 6.79267072677612 ;
vmfp("c_Livestock","a_Crops","EU_28") = 694.434631347656 ;
vmfp("c_Livestock","a_Crops","CHN") = 10.3629455566406 ;
vmfp("c_Livestock","a_Crops","JPN") = 2.18482756614685 ;
vmfp("c_Livestock","a_Crops","IND") = 51.1252136230469 ;
vmfp("c_Livestock","a_Crops","SSA") = 7.80770492553711 ;
vmfp("c_Livestock","a_Crops","ROW") = 161.388748168945 ;
vmfp("c_Livestock","a_Livestock","USA") = 491.727905273438 ;
vmfp("c_Livestock","a_Livestock","EU_28") = 171.847717285156 ;
vmfp("c_Livestock","a_Livestock","CHN") = 861.675170898438 ;
vmfp("c_Livestock","a_Livestock","JPN") = 28.7995090484619 ;
vmfp("c_Livestock","a_Livestock","IND") = 1.73765909671783 ;
vmfp("c_Livestock","a_Livestock","SSA") = 62.2988243103027 ;
vmfp("c_Livestock","a_Livestock","ROW") = 1370.30444335938 ;
vmfp("c_Livestock","a_FoodProc","USA") = 3566.43725585938 ;
vmfp("c_Livestock","a_FoodProc","EU_28") = 17854.66796875 ;
vmfp("c_Livestock","a_FoodProc","CHN") = 3845.03344726562 ;
vmfp("c_Livestock","a_FoodProc","JPN") = 796.319152832031 ;
vmfp("c_Livestock","a_FoodProc","IND") = 69.1908569335938 ;
vmfp("c_Livestock","a_FoodProc","SSA") = 405.764709472656 ;
vmfp("c_Livestock","a_FoodProc","ROW") = 5942.25244140625 ;
vmfp("c_Livestock","a_Energy","USA") = 0.0326341912150383 ;
vmfp("c_Livestock","a_Energy","EU_28") = 15.1013765335083 ;
vmfp("c_Livestock","a_Energy","CHN") = 0.00974959321320057 ;
vmfp("c_Livestock","a_Energy","JPN") = 0.00430402113124728 ;
vmfp("c_Livestock","a_Energy","IND") = 0.968859195709229 ;
vmfp("c_Livestock","a_Energy","SSA") = 0.661222219467163 ;
vmfp("c_Livestock","a_Energy","ROW") = 7.36770677566528 ;
vmfp("c_Livestock","a_Textiles","USA") = 503.531402587891 ;
vmfp("c_Livestock","a_Textiles","EU_28") = 781.842224121094 ;
vmfp("c_Livestock","a_Textiles","CHN") = 2006.83239746094 ;
vmfp("c_Livestock","a_Textiles","JPN") = 55.3851127624512 ;
vmfp("c_Livestock","a_Textiles","IND") = 165.465698242188 ;
vmfp("c_Livestock","a_Textiles","SSA") = 100.413360595703 ;
vmfp("c_Livestock","a_Textiles","ROW") = 2682.92822265625 ;
vmfp("c_Livestock","a_Chem","USA") = 56.023250579834 ;
vmfp("c_Livestock","a_Chem","EU_28") = 1698.40637207031 ;
vmfp("c_Livestock","a_Chem","CHN") = 823.293090820312 ;
vmfp("c_Livestock","a_Chem","JPN") = 4.77704000473022 ;
vmfp("c_Livestock","a_Chem","IND") = 70.5476226806641 ;
vmfp("c_Livestock","a_Chem","SSA") = 1.58868622779846 ;
vmfp("c_Livestock","a_Chem","ROW") = 276.244445800781 ;
vmfp("c_Livestock","a_Manuf","USA") = 6.0256667137146 ;
vmfp("c_Livestock","a_Manuf","EU_28") = 51.0179290771484 ;
vmfp("c_Livestock","a_Manuf","CHN") = 102.948417663574 ;
vmfp("c_Livestock","a_Manuf","JPN") = 3.58497166633606 ;
vmfp("c_Livestock","a_Manuf","IND") = 7.77738428115845 ;
vmfp("c_Livestock","a_Manuf","SSA") = 8.58872032165527 ;
vmfp("c_Livestock","a_Manuf","ROW") = 73.7867660522461 ;
vmfp("c_Livestock","a_ForestFish","USA") = 55.6870994567871 ;
vmfp("c_Livestock","a_ForestFish","EU_28") = 24.2064075469971 ;
vmfp("c_Livestock","a_ForestFish","CHN") = 7.9143443107605 ;
vmfp("c_Livestock","a_ForestFish","JPN") = 1.6725537776947 ;
vmfp("c_Livestock","a_ForestFish","IND") = 0.584209680557251 ;
vmfp("c_Livestock","a_ForestFish","SSA") = 6.95042943954468 ;
vmfp("c_Livestock","a_ForestFish","ROW") = 121.83325958252 ;
vmfp("c_Livestock","a_Svces","USA") = 169.087814331055 ;
vmfp("c_Livestock","a_Svces","EU_28") = 1750.74011230469 ;
vmfp("c_Livestock","a_Svces","CHN") = 618.526733398438 ;
vmfp("c_Livestock","a_Svces","JPN") = 193.179565429688 ;
vmfp("c_Livestock","a_Svces","IND") = 113.163307189941 ;
vmfp("c_Livestock","a_Svces","SSA") = 123.055595397949 ;
vmfp("c_Livestock","a_Svces","ROW") = 2462.9560546875 ;
vmfp("c_FoodProc","a_Rice","USA") = 1.56653261184692 ;
vmfp("c_FoodProc","a_Rice","EU_28") = 20.784797668457 ;
vmfp("c_FoodProc","a_Rice","CHN") = 1367.24255371094 ;
vmfp("c_FoodProc","a_Rice","JPN") = 0.375479727983475 ;
vmfp("c_FoodProc","a_Rice","IND") = 4.06137323379517 ;
vmfp("c_FoodProc","a_Rice","SSA") = 24.1648921966553 ;
vmfp("c_FoodProc","a_Rice","ROW") = 560.195617675781 ;
vmfp("c_FoodProc","a_Crops","USA") = 1.32286214828491 ;
vmfp("c_FoodProc","a_Crops","EU_28") = 810.51904296875 ;
vmfp("c_FoodProc","a_Crops","CHN") = 6.08879995346069 ;
vmfp("c_FoodProc","a_Crops","JPN") = 10.6169633865356 ;
vmfp("c_FoodProc","a_Crops","IND") = 22.8605403900146 ;
vmfp("c_FoodProc","a_Crops","SSA") = 269.229553222656 ;
vmfp("c_FoodProc","a_Crops","ROW") = 1711.51232910156 ;
vmfp("c_FoodProc","a_Livestock","USA") = 965.920288085938 ;
vmfp("c_FoodProc","a_Livestock","EU_28") = 6761.60498046875 ;
vmfp("c_FoodProc","a_Livestock","CHN") = 1006.85681152344 ;
vmfp("c_FoodProc","a_Livestock","JPN") = 1252.81030273438 ;
vmfp("c_FoodProc","a_Livestock","IND") = 741.814453125 ;
vmfp("c_FoodProc","a_Livestock","SSA") = 483.523193359375 ;
vmfp("c_FoodProc","a_Livestock","ROW") = 9787.2890625 ;
vmfp("c_FoodProc","a_FoodProc","USA") = 21985.693359375 ;
vmfp("c_FoodProc","a_FoodProc","EU_28") = 105415.984375 ;
vmfp("c_FoodProc","a_FoodProc","CHN") = 21111.775390625 ;
vmfp("c_FoodProc","a_FoodProc","JPN") = 10906.625 ;
vmfp("c_FoodProc","a_FoodProc","IND") = 4776.18994140625 ;
vmfp("c_FoodProc","a_FoodProc","SSA") = 5497.01171875 ;
vmfp("c_FoodProc","a_FoodProc","ROW") = 88003.8671875 ;
vmfp("c_FoodProc","a_Energy","USA") = 179.807373046875 ;
vmfp("c_FoodProc","a_Energy","EU_28") = 336.599395751953 ;
vmfp("c_FoodProc","a_Energy","CHN") = 88.0655746459961 ;
vmfp("c_FoodProc","a_Energy","JPN") = 0.623940348625183 ;
vmfp("c_FoodProc","a_Energy","IND") = 13.2970151901245 ;
vmfp("c_FoodProc","a_Energy","SSA") = 10.9953422546387 ;
vmfp("c_FoodProc","a_Energy","ROW") = 210.182006835938 ;
vmfp("c_FoodProc","a_Textiles","USA") = 132.622161865234 ;
vmfp("c_FoodProc","a_Textiles","EU_28") = 2182.6162109375 ;
vmfp("c_FoodProc","a_Textiles","CHN") = 1127.00659179688 ;
vmfp("c_FoodProc","a_Textiles","JPN") = 126.291152954102 ;
vmfp("c_FoodProc","a_Textiles","IND") = 5.40484952926636 ;
vmfp("c_FoodProc","a_Textiles","SSA") = 176.156951904297 ;
vmfp("c_FoodProc","a_Textiles","ROW") = 2495.53076171875 ;
vmfp("c_FoodProc","a_Chem","USA") = 2173.51953125 ;
vmfp("c_FoodProc","a_Chem","EU_28") = 14325.68359375 ;
vmfp("c_FoodProc","a_Chem","CHN") = 2887.79907226562 ;
vmfp("c_FoodProc","a_Chem","JPN") = 396.327514648438 ;
vmfp("c_FoodProc","a_Chem","IND") = 144.53727722168 ;
vmfp("c_FoodProc","a_Chem","SSA") = 331.487976074219 ;
vmfp("c_FoodProc","a_Chem","ROW") = 3341.01000976562 ;
vmfp("c_FoodProc","a_Manuf","USA") = 326.449554443359 ;
vmfp("c_FoodProc","a_Manuf","EU_28") = 1918.86584472656 ;
vmfp("c_FoodProc","a_Manuf","CHN") = 758.107116699219 ;
vmfp("c_FoodProc","a_Manuf","JPN") = 75.2042846679688 ;
vmfp("c_FoodProc","a_Manuf","IND") = 21.8586311340332 ;
vmfp("c_FoodProc","a_Manuf","SSA") = 265.51611328125 ;
vmfp("c_FoodProc","a_Manuf","ROW") = 1333.99877929688 ;
vmfp("c_FoodProc","a_ForestFish","USA") = 21.6798667907715 ;
vmfp("c_FoodProc","a_ForestFish","EU_28") = 297.070037841797 ;
vmfp("c_FoodProc","a_ForestFish","CHN") = 156.433517456055 ;
vmfp("c_FoodProc","a_ForestFish","JPN") = 164.64616394043 ;
vmfp("c_FoodProc","a_ForestFish","IND") = 3.33424687385559 ;
vmfp("c_FoodProc","a_ForestFish","SSA") = 54.9751968383789 ;
vmfp("c_FoodProc","a_ForestFish","ROW") = 1326.56604003906 ;
vmfp("c_FoodProc","a_Svces","USA") = 16120.5634765625 ;
vmfp("c_FoodProc","a_Svces","EU_28") = 63757.25 ;
vmfp("c_FoodProc","a_Svces","CHN") = 10490.5341796875 ;
vmfp("c_FoodProc","a_Svces","JPN") = 12804.6796875 ;
vmfp("c_FoodProc","a_Svces","IND") = 1030.1728515625 ;
vmfp("c_FoodProc","a_Svces","SSA") = 3676.12524414062 ;
vmfp("c_FoodProc","a_Svces","ROW") = 52950.85546875 ;
vmfp("c_Energy","a_Rice","USA") = 21.6375579833984 ;
vmfp("c_Energy","a_Rice","EU_28") = 41.9514389038086 ;
vmfp("c_Energy","a_Rice","CHN") = 218.028625488281 ;
vmfp("c_Energy","a_Rice","JPN") = 36.9138679504395 ;
vmfp("c_Energy","a_Rice","IND") = 108.492279052734 ;
vmfp("c_Energy","a_Rice","SSA") = 16.1351146697998 ;
vmfp("c_Energy","a_Rice","ROW") = 532.975280761719 ;
vmfp("c_Energy","a_Crops","USA") = 694.226318359375 ;
vmfp("c_Energy","a_Crops","EU_28") = 3350.36254882812 ;
vmfp("c_Energy","a_Crops","CHN") = 520.63671875 ;
vmfp("c_Energy","a_Crops","JPN") = 85.7303161621094 ;
vmfp("c_Energy","a_Crops","IND") = 339.142974853516 ;
vmfp("c_Energy","a_Crops","SSA") = 441.083251953125 ;
vmfp("c_Energy","a_Crops","ROW") = 7084.41259765625 ;
vmfp("c_Energy","a_Livestock","USA") = 290.278656005859 ;
vmfp("c_Energy","a_Livestock","EU_28") = 1028.8896484375 ;
vmfp("c_Energy","a_Livestock","CHN") = 191.425735473633 ;
vmfp("c_Energy","a_Livestock","JPN") = 14.6957902908325 ;
vmfp("c_Energy","a_Livestock","IND") = 48.632137298584 ;
vmfp("c_Energy","a_Livestock","SSA") = 138.246002197266 ;
vmfp("c_Energy","a_Livestock","ROW") = 1703.02941894531 ;
vmfp("c_Energy","a_FoodProc","USA") = 197.980865478516 ;
vmfp("c_Energy","a_FoodProc","EU_28") = 7888.33935546875 ;
vmfp("c_Energy","a_FoodProc","CHN") = 544.534973144531 ;
vmfp("c_Energy","a_FoodProc","JPN") = 2226.8095703125 ;
vmfp("c_Energy","a_FoodProc","IND") = 98.489387512207 ;
vmfp("c_Energy","a_FoodProc","SSA") = 336.189727783203 ;
vmfp("c_Energy","a_FoodProc","ROW") = 4905.42333984375 ;
vmfp("c_Energy","a_Energy","USA") = 273041.5625 ;
vmfp("c_Energy","a_Energy","EU_28") = 501439.21875 ;
vmfp("c_Energy","a_Energy","CHN") = 257357.375 ;
vmfp("c_Energy","a_Energy","JPN") = 204606.5 ;
vmfp("c_Energy","a_Energy","IND") = 155567.875 ;
vmfp("c_Energy","a_Energy","SSA") = 24921.861328125 ;
vmfp("c_Energy","a_Energy","ROW") = 577215.9375 ;
vmfp("c_Energy","a_Textiles","USA") = 55.0902709960938 ;
vmfp("c_Energy","a_Textiles","EU_28") = 1507.28039550781 ;
vmfp("c_Energy","a_Textiles","CHN") = 338.321655273438 ;
vmfp("c_Energy","a_Textiles","JPN") = 621.027587890625 ;
vmfp("c_Energy","a_Textiles","IND") = 151.290496826172 ;
vmfp("c_Energy","a_Textiles","SSA") = 107.019081115723 ;
vmfp("c_Energy","a_Textiles","ROW") = 2364.00024414062 ;
vmfp("c_Energy","a_Chem","USA") = 21581.181640625 ;
vmfp("c_Energy","a_Chem","EU_28") = 56914.125 ;
vmfp("c_Energy","a_Chem","CHN") = 10739.5869140625 ;
vmfp("c_Energy","a_Chem","JPN") = 10188.6337890625 ;
vmfp("c_Energy","a_Chem","IND") = 6955.3369140625 ;
vmfp("c_Energy","a_Chem","SSA") = 1568.05041503906 ;
vmfp("c_Energy","a_Chem","ROW") = 60127.921875 ;
vmfp("c_Energy","a_Manuf","USA") = 2149.42797851562 ;
vmfp("c_Energy","a_Manuf","EU_28") = 40033.453125 ;
vmfp("c_Energy","a_Manuf","CHN") = 11288.7314453125 ;
vmfp("c_Energy","a_Manuf","JPN") = 10053.4755859375 ;
vmfp("c_Energy","a_Manuf","IND") = 7087.3583984375 ;
vmfp("c_Energy","a_Manuf","SSA") = 3926.99853515625 ;
vmfp("c_Energy","a_Manuf","ROW") = 43634.4765625 ;
vmfp("c_Energy","a_ForestFish","USA") = 53.8746910095215 ;
vmfp("c_Energy","a_ForestFish","EU_28") = 1558.1552734375 ;
vmfp("c_Energy","a_ForestFish","CHN") = 419.017761230469 ;
vmfp("c_Energy","a_ForestFish","JPN") = 263.181976318359 ;
vmfp("c_Energy","a_ForestFish","IND") = 155.617263793945 ;
vmfp("c_Energy","a_ForestFish","SSA") = 401.978881835938 ;
vmfp("c_Energy","a_ForestFish","ROW") = 4713.79345703125 ;
vmfp("c_Energy","a_Svces","USA") = 40024.53515625 ;
vmfp("c_Energy","a_Svces","EU_28") = 229311.453125 ;
vmfp("c_Energy","a_Svces","CHN") = 13028.48046875 ;
vmfp("c_Energy","a_Svces","JPN") = 16663 ;
vmfp("c_Energy","a_Svces","IND") = 4199.6826171875 ;
vmfp("c_Energy","a_Svces","SSA") = 23300.390625 ;
vmfp("c_Energy","a_Svces","ROW") = 220746.75 ;
vmfp("c_Textiles","a_Rice","USA") = 19.7984371185303 ;
vmfp("c_Textiles","a_Rice","EU_28") = 4.9335355758667 ;
vmfp("c_Textiles","a_Rice","CHN") = 28.0123958587646 ;
vmfp("c_Textiles","a_Rice","JPN") = 45.7958717346191 ;
vmfp("c_Textiles","a_Rice","IND") = 15.9212350845337 ;
vmfp("c_Textiles","a_Rice","SSA") = 23.3013343811035 ;
vmfp("c_Textiles","a_Rice","ROW") = 87.7482223510742 ;
vmfp("c_Textiles","a_Crops","USA") = 201.347854614258 ;
vmfp("c_Textiles","a_Crops","EU_28") = 455.143981933594 ;
vmfp("c_Textiles","a_Crops","CHN") = 1.4121036529541 ;
vmfp("c_Textiles","a_Crops","JPN") = 42.8697547912598 ;
vmfp("c_Textiles","a_Crops","IND") = 7.24315977096558 ;
vmfp("c_Textiles","a_Crops","SSA") = 999.932739257812 ;
vmfp("c_Textiles","a_Crops","ROW") = 1010.30499267578 ;
vmfp("c_Textiles","a_Livestock","USA") = 150.520446777344 ;
vmfp("c_Textiles","a_Livestock","EU_28") = 145.032836914062 ;
vmfp("c_Textiles","a_Livestock","CHN") = 4.07877731323242 ;
vmfp("c_Textiles","a_Livestock","JPN") = 11.3382329940796 ;
vmfp("c_Textiles","a_Livestock","IND") = 9.53163051605225 ;
vmfp("c_Textiles","a_Livestock","SSA") = 88.7379913330078 ;
vmfp("c_Textiles","a_Livestock","ROW") = 340.13330078125 ;
vmfp("c_Textiles","a_FoodProc","USA") = 62.8239402770996 ;
vmfp("c_Textiles","a_FoodProc","EU_28") = 1537.29125976562 ;
vmfp("c_Textiles","a_FoodProc","CHN") = 147.70703125 ;
vmfp("c_Textiles","a_FoodProc","JPN") = 235.777587890625 ;
vmfp("c_Textiles","a_FoodProc","IND") = 33.1143684387207 ;
vmfp("c_Textiles","a_FoodProc","SSA") = 304.666259765625 ;
vmfp("c_Textiles","a_FoodProc","ROW") = 1929.5966796875 ;
vmfp("c_Textiles","a_Energy","USA") = 80.2383728027344 ;
vmfp("c_Textiles","a_Energy","EU_28") = 418.449249267578 ;
vmfp("c_Textiles","a_Energy","CHN") = 98.0837631225586 ;
vmfp("c_Textiles","a_Energy","JPN") = 48.0212554931641 ;
vmfp("c_Textiles","a_Energy","IND") = 17.3548469543457 ;
vmfp("c_Textiles","a_Energy","SSA") = 224.35612487793 ;
vmfp("c_Textiles","a_Energy","ROW") = 1110.64025878906 ;
vmfp("c_Textiles","a_Textiles","USA") = 14995.9013671875 ;
vmfp("c_Textiles","a_Textiles","EU_28") = 77182.21875 ;
vmfp("c_Textiles","a_Textiles","CHN") = 27399.021484375 ;
vmfp("c_Textiles","a_Textiles","JPN") = 6862.69482421875 ;
vmfp("c_Textiles","a_Textiles","IND") = 2834.12353515625 ;
vmfp("c_Textiles","a_Textiles","SSA") = 4306.4140625 ;
vmfp("c_Textiles","a_Textiles","ROW") = 110684.625 ;
vmfp("c_Textiles","a_Chem","USA") = 1175.87890625 ;
vmfp("c_Textiles","a_Chem","EU_28") = 10440.6376953125 ;
vmfp("c_Textiles","a_Chem","CHN") = 1589.36083984375 ;
vmfp("c_Textiles","a_Chem","JPN") = 640.535949707031 ;
vmfp("c_Textiles","a_Chem","IND") = 153.107833862305 ;
vmfp("c_Textiles","a_Chem","SSA") = 151.26936340332 ;
vmfp("c_Textiles","a_Chem","ROW") = 4700.33837890625 ;
vmfp("c_Textiles","a_Manuf","USA") = 6975.8203125 ;
vmfp("c_Textiles","a_Manuf","EU_28") = 20124.49609375 ;
vmfp("c_Textiles","a_Manuf","CHN") = 4286.54931640625 ;
vmfp("c_Textiles","a_Manuf","JPN") = 3393.06030273438 ;
vmfp("c_Textiles","a_Manuf","IND") = 248.37158203125 ;
vmfp("c_Textiles","a_Manuf","SSA") = 1168.65844726562 ;
vmfp("c_Textiles","a_Manuf","ROW") = 15371.1494140625 ;
vmfp("c_Textiles","a_ForestFish","USA") = 68.2812271118164 ;
vmfp("c_Textiles","a_ForestFish","EU_28") = 405.043182373047 ;
vmfp("c_Textiles","a_ForestFish","CHN") = 12.2707862854004 ;
vmfp("c_Textiles","a_ForestFish","JPN") = 187.747863769531 ;
vmfp("c_Textiles","a_ForestFish","IND") = 58.6492347717285 ;
vmfp("c_Textiles","a_ForestFish","SSA") = 268.871337890625 ;
vmfp("c_Textiles","a_ForestFish","ROW") = 637.169189453125 ;
vmfp("c_Textiles","a_Svces","USA") = 7950.01953125 ;
vmfp("c_Textiles","a_Svces","EU_28") = 34070.87890625 ;
vmfp("c_Textiles","a_Svces","CHN") = 4864.751953125 ;
vmfp("c_Textiles","a_Svces","JPN") = 10892.91796875 ;
vmfp("c_Textiles","a_Svces","IND") = 466.914276123047 ;
vmfp("c_Textiles","a_Svces","SSA") = 3716.25073242188 ;
vmfp("c_Textiles","a_Svces","ROW") = 30338.625 ;
vmfp("c_Chem","a_Rice","USA") = 335.728302001953 ;
vmfp("c_Chem","a_Rice","EU_28") = 77.506103515625 ;
vmfp("c_Chem","a_Rice","CHN") = 922.538330078125 ;
vmfp("c_Chem","a_Rice","JPN") = 335.097991943359 ;
vmfp("c_Chem","a_Rice","IND") = 1156.02001953125 ;
vmfp("c_Chem","a_Rice","SSA") = 485.884063720703 ;
vmfp("c_Chem","a_Rice","ROW") = 5287.07421875 ;
vmfp("c_Chem","a_Crops","USA") = 3376.38354492188 ;
vmfp("c_Chem","a_Crops","EU_28") = 8311.8203125 ;
vmfp("c_Chem","a_Crops","CHN") = 1770.30017089844 ;
vmfp("c_Chem","a_Crops","JPN") = 432.547241210938 ;
vmfp("c_Chem","a_Crops","IND") = 1788.60021972656 ;
vmfp("c_Chem","a_Crops","SSA") = 6093.32470703125 ;
vmfp("c_Chem","a_Crops","ROW") = 25587.28125 ;
vmfp("c_Chem","a_Livestock","USA") = 954.741577148438 ;
vmfp("c_Chem","a_Livestock","EU_28") = 2879.2431640625 ;
vmfp("c_Chem","a_Livestock","CHN") = 302.869995117188 ;
vmfp("c_Chem","a_Livestock","JPN") = 96.4629440307617 ;
vmfp("c_Chem","a_Livestock","IND") = 22.3652591705322 ;
vmfp("c_Chem","a_Livestock","SSA") = 502.304138183594 ;
vmfp("c_Chem","a_Livestock","ROW") = 6385.81787109375 ;
vmfp("c_Chem","a_FoodProc","USA") = 5979.22314453125 ;
vmfp("c_Chem","a_FoodProc","EU_28") = 25944.986328125 ;
vmfp("c_Chem","a_FoodProc","CHN") = 3413.02880859375 ;
vmfp("c_Chem","a_FoodProc","JPN") = 1579.16223144531 ;
vmfp("c_Chem","a_FoodProc","IND") = 1511.47290039062 ;
vmfp("c_Chem","a_FoodProc","SSA") = 1831.89086914062 ;
vmfp("c_Chem","a_FoodProc","ROW") = 27847.416015625 ;
vmfp("c_Chem","a_Energy","USA") = 3368.5546875 ;
vmfp("c_Chem","a_Energy","EU_28") = 10745.5791015625 ;
vmfp("c_Chem","a_Energy","CHN") = 2478.4267578125 ;
vmfp("c_Chem","a_Energy","JPN") = 283.250335693359 ;
vmfp("c_Chem","a_Energy","IND") = 4288.4765625 ;
vmfp("c_Chem","a_Energy","SSA") = 2293.62255859375 ;
vmfp("c_Chem","a_Energy","ROW") = 25138.083984375 ;
vmfp("c_Chem","a_Textiles","USA") = 4888.3046875 ;
vmfp("c_Chem","a_Textiles","EU_28") = 19861.228515625 ;
vmfp("c_Chem","a_Textiles","CHN") = 8466.138671875 ;
vmfp("c_Chem","a_Textiles","JPN") = 1019.02722167969 ;
vmfp("c_Chem","a_Textiles","IND") = 6873.92333984375 ;
vmfp("c_Chem","a_Textiles","SSA") = 1061.03955078125 ;
vmfp("c_Chem","a_Textiles","ROW") = 26282.974609375 ;
vmfp("c_Chem","a_Chem","USA") = 62717.7109375 ;
vmfp("c_Chem","a_Chem","EU_28") = 300269.96875 ;
vmfp("c_Chem","a_Chem","CHN") = 143511.875 ;
vmfp("c_Chem","a_Chem","JPN") = 30589.931640625 ;
vmfp("c_Chem","a_Chem","IND") = 24837.486328125 ;
vmfp("c_Chem","a_Chem","SSA") = 8126.5166015625 ;
vmfp("c_Chem","a_Chem","ROW") = 252854.875 ;
vmfp("c_Chem","a_Manuf","USA") = 33016.171875 ;
vmfp("c_Chem","a_Manuf","EU_28") = 116994.921875 ;
vmfp("c_Chem","a_Manuf","CHN") = 62379.51171875 ;
vmfp("c_Chem","a_Manuf","JPN") = 12543.4853515625 ;
vmfp("c_Chem","a_Manuf","IND") = 6792.94677734375 ;
vmfp("c_Chem","a_Manuf","SSA") = 5971.34228515625 ;
vmfp("c_Chem","a_Manuf","ROW") = 137538.484375 ;
vmfp("c_Chem","a_ForestFish","USA") = 82.3350524902344 ;
vmfp("c_Chem","a_ForestFish","EU_28") = 945.648559570312 ;
vmfp("c_Chem","a_ForestFish","CHN") = 251.496292114258 ;
vmfp("c_Chem","a_ForestFish","JPN") = 71.5281066894531 ;
vmfp("c_Chem","a_ForestFish","IND") = 36.8302993774414 ;
vmfp("c_Chem","a_ForestFish","SSA") = 348.845855712891 ;
vmfp("c_Chem","a_ForestFish","ROW") = 2012.47668457031 ;
vmfp("c_Chem","a_Svces","USA") = 68710.2109375 ;
vmfp("c_Chem","a_Svces","EU_28") = 240720.546875 ;
vmfp("c_Chem","a_Svces","CHN") = 33608.41796875 ;
vmfp("c_Chem","a_Svces","JPN") = 23981.50390625 ;
vmfp("c_Chem","a_Svces","IND") = 4270.94287109375 ;
vmfp("c_Chem","a_Svces","SSA") = 10436.564453125 ;
vmfp("c_Chem","a_Svces","ROW") = 179706.421875 ;
vmfp("c_Manuf","a_Rice","USA") = 19.3350620269775 ;
vmfp("c_Manuf","a_Rice","EU_28") = 64.3194808959961 ;
vmfp("c_Manuf","a_Rice","CHN") = 423.754913330078 ;
vmfp("c_Manuf","a_Rice","JPN") = 19.5637836456299 ;
vmfp("c_Manuf","a_Rice","IND") = 38.4301300048828 ;
vmfp("c_Manuf","a_Rice","SSA") = 129.932769775391 ;
vmfp("c_Manuf","a_Rice","ROW") = 1269.92529296875 ;
vmfp("c_Manuf","a_Crops","USA") = 1265.57263183594 ;
vmfp("c_Manuf","a_Crops","EU_28") = 2901.2548828125 ;
vmfp("c_Manuf","a_Crops","CHN") = 114.885284423828 ;
vmfp("c_Manuf","a_Crops","JPN") = 46.6216926574707 ;
vmfp("c_Manuf","a_Crops","IND") = 28.1036243438721 ;
vmfp("c_Manuf","a_Crops","SSA") = 3967.24829101562 ;
vmfp("c_Manuf","a_Crops","ROW") = 5175.17431640625 ;
vmfp("c_Manuf","a_Livestock","USA") = 789.43310546875 ;
vmfp("c_Manuf","a_Livestock","EU_28") = 1180.52001953125 ;
vmfp("c_Manuf","a_Livestock","CHN") = 143.420074462891 ;
vmfp("c_Manuf","a_Livestock","JPN") = 29.8241329193115 ;
vmfp("c_Manuf","a_Livestock","IND") = 24.8064575195312 ;
vmfp("c_Manuf","a_Livestock","SSA") = 494.241821289062 ;
vmfp("c_Manuf","a_Livestock","ROW") = 3088.23217773438 ;
vmfp("c_Manuf","a_FoodProc","USA") = 3357.52734375 ;
vmfp("c_Manuf","a_FoodProc","EU_28") = 25233.00390625 ;
vmfp("c_Manuf","a_FoodProc","CHN") = 3653.70971679688 ;
vmfp("c_Manuf","a_FoodProc","JPN") = 1172.97607421875 ;
vmfp("c_Manuf","a_FoodProc","IND") = 986.505981445312 ;
vmfp("c_Manuf","a_FoodProc","SSA") = 3919.99853515625 ;
vmfp("c_Manuf","a_FoodProc","ROW") = 28978.673828125 ;
vmfp("c_Manuf","a_Energy","USA") = 10438.53515625 ;
vmfp("c_Manuf","a_Energy","EU_28") = 22418.546875 ;
vmfp("c_Manuf","a_Energy","CHN") = 13645.3134765625 ;
vmfp("c_Manuf","a_Energy","JPN") = 422.471038818359 ;
vmfp("c_Manuf","a_Energy","IND") = 3880.3095703125 ;
vmfp("c_Manuf","a_Energy","SSA") = 9240.0185546875 ;
vmfp("c_Manuf","a_Energy","ROW") = 99939.3046875 ;
vmfp("c_Manuf","a_Textiles","USA") = 1891.10290527344 ;
vmfp("c_Manuf","a_Textiles","EU_28") = 10170.4375 ;
vmfp("c_Manuf","a_Textiles","CHN") = 3171.51245117188 ;
vmfp("c_Manuf","a_Textiles","JPN") = 137.50358581543 ;
vmfp("c_Manuf","a_Textiles","IND") = 1146.65197753906 ;
vmfp("c_Manuf","a_Textiles","SSA") = 1007.84100341797 ;
vmfp("c_Manuf","a_Textiles","ROW") = 9137.5205078125 ;
vmfp("c_Manuf","a_Chem","USA") = 8498.107421875 ;
vmfp("c_Manuf","a_Chem","EU_28") = 43358.0546875 ;
vmfp("c_Manuf","a_Chem","CHN") = 12924.11328125 ;
vmfp("c_Manuf","a_Chem","JPN") = 1798.767578125 ;
vmfp("c_Manuf","a_Chem","IND") = 2055.21655273438 ;
vmfp("c_Manuf","a_Chem","SSA") = 2141.38403320312 ;
vmfp("c_Manuf","a_Chem","ROW") = 36752.640625 ;
vmfp("c_Manuf","a_Manuf","USA") = 404617.3125 ;
vmfp("c_Manuf","a_Manuf","EU_28") = 1336243 ;
vmfp("c_Manuf","a_Manuf","CHN") = 782783.8125 ;
vmfp("c_Manuf","a_Manuf","JPN") = 178963.578125 ;
vmfp("c_Manuf","a_Manuf","IND") = 104617.0546875 ;
vmfp("c_Manuf","a_Manuf","SSA") = 37640.33203125 ;
vmfp("c_Manuf","a_Manuf","ROW") = 1314239.375 ;
vmfp("c_Manuf","a_ForestFish","USA") = 172.364074707031 ;
vmfp("c_Manuf","a_ForestFish","EU_28") = 2037.34338378906 ;
vmfp("c_Manuf","a_ForestFish","CHN") = 364.848907470703 ;
vmfp("c_Manuf","a_ForestFish","JPN") = 140.591293334961 ;
vmfp("c_Manuf","a_ForestFish","IND") = 560.326904296875 ;
vmfp("c_Manuf","a_ForestFish","SSA") = 1800.47717285156 ;
vmfp("c_Manuf","a_ForestFish","ROW") = 4640.4423828125 ;
vmfp("c_Manuf","a_Svces","USA") = 226161.703125 ;
vmfp("c_Manuf","a_Svces","EU_28") = 507189.875 ;
vmfp("c_Manuf","a_Svces","CHN") = 116770.8359375 ;
vmfp("c_Manuf","a_Svces","JPN") = 51156.8515625 ;
vmfp("c_Manuf","a_Svces","IND") = 40025.89453125 ;
vmfp("c_Manuf","a_Svces","SSA") = 53617.703125 ;
vmfp("c_Manuf","a_Svces","ROW") = 703439.3125 ;
vmfp("c_ForestFish","a_Rice","USA") = 0.000516519299708307 ;
vmfp("c_ForestFish","a_Rice","EU_28") = 5.42607116699219 ;
vmfp("c_ForestFish","a_Rice","CHN") = 420.911437988281 ;
vmfp("c_ForestFish","a_Rice","JPN") = 0.0345414578914642 ;
vmfp("c_ForestFish","a_Rice","IND") = 0.0666260868310928 ;
vmfp("c_ForestFish","a_Rice","SSA") = 0.0750774219632149 ;
vmfp("c_ForestFish","a_Rice","ROW") = 12.5911045074463 ;
vmfp("c_ForestFish","a_Crops","USA") = 0.00210910197347403 ;
vmfp("c_ForestFish","a_Crops","EU_28") = 15.6388187408447 ;
vmfp("c_ForestFish","a_Crops","CHN") = 0.844703674316406 ;
vmfp("c_ForestFish","a_Crops","JPN") = 1.0563827753067 ;
vmfp("c_ForestFish","a_Crops","IND") = 0.0879000425338745 ;
vmfp("c_ForestFish","a_Crops","SSA") = 2.99958729743958 ;
vmfp("c_ForestFish","a_Crops","ROW") = 16.8385028839111 ;
vmfp("c_ForestFish","a_Livestock","USA") = 0.00525129493325949 ;
vmfp("c_ForestFish","a_Livestock","EU_28") = 9.59701919555664 ;
vmfp("c_ForestFish","a_Livestock","CHN") = 3.86265683174133 ;
vmfp("c_ForestFish","a_Livestock","JPN") = 0.00688979495316744 ;
vmfp("c_ForestFish","a_Livestock","IND") = 1.56433653831482 ;
vmfp("c_ForestFish","a_Livestock","SSA") = 1.04582941532135 ;
vmfp("c_ForestFish","a_Livestock","ROW") = 64.0292739868164 ;
vmfp("c_ForestFish","a_FoodProc","USA") = 1619.87915039062 ;
vmfp("c_ForestFish","a_FoodProc","EU_28") = 5060.3203125 ;
vmfp("c_ForestFish","a_FoodProc","CHN") = 1024.43957519531 ;
vmfp("c_ForestFish","a_FoodProc","JPN") = 1488.96984863281 ;
vmfp("c_ForestFish","a_FoodProc","IND") = 42.082950592041 ;
vmfp("c_ForestFish","a_FoodProc","SSA") = 91.466667175293 ;
vmfp("c_ForestFish","a_FoodProc","ROW") = 2876.7744140625 ;
vmfp("c_ForestFish","a_Energy","USA") = 0.221308067440987 ;
vmfp("c_ForestFish","a_Energy","EU_28") = 62.0537185668945 ;
vmfp("c_ForestFish","a_Energy","CHN") = 32.4005928039551 ;
vmfp("c_ForestFish","a_Energy","JPN") = 0.0482977330684662 ;
vmfp("c_ForestFish","a_Energy","IND") = 5.29918813705444 ;
vmfp("c_ForestFish","a_Energy","SSA") = 0.813643872737885 ;
vmfp("c_ForestFish","a_Energy","ROW") = 44.5183639526367 ;
vmfp("c_ForestFish","a_Textiles","USA") = 16.2854156494141 ;
vmfp("c_ForestFish","a_Textiles","EU_28") = 115.737327575684 ;
vmfp("c_ForestFish","a_Textiles","CHN") = 96.5015335083008 ;
vmfp("c_ForestFish","a_Textiles","JPN") = 2.33980941772461 ;
vmfp("c_ForestFish","a_Textiles","IND") = 4.08374261856079 ;
vmfp("c_ForestFish","a_Textiles","SSA") = 0.724427103996277 ;
vmfp("c_ForestFish","a_Textiles","ROW") = 14.1452302932739 ;
vmfp("c_ForestFish","a_Chem","USA") = 337.747772216797 ;
vmfp("c_ForestFish","a_Chem","EU_28") = 381.725463867188 ;
vmfp("c_ForestFish","a_Chem","CHN") = 3217.99462890625 ;
vmfp("c_ForestFish","a_Chem","JPN") = 19.716516494751 ;
vmfp("c_ForestFish","a_Chem","IND") = 27.7389297485352 ;
vmfp("c_ForestFish","a_Chem","SSA") = 3.62893915176392 ;
vmfp("c_ForestFish","a_Chem","ROW") = 323.731597900391 ;
vmfp("c_ForestFish","a_Manuf","USA") = 27.3726501464844 ;
vmfp("c_ForestFish","a_Manuf","EU_28") = 4103.43359375 ;
vmfp("c_ForestFish","a_Manuf","CHN") = 6390.52490234375 ;
vmfp("c_ForestFish","a_Manuf","JPN") = 626.271240234375 ;
vmfp("c_ForestFish","a_Manuf","IND") = 586.651916503906 ;
vmfp("c_ForestFish","a_Manuf","SSA") = 47.0105285644531 ;
vmfp("c_ForestFish","a_Manuf","ROW") = 2201.1337890625 ;
vmfp("c_ForestFish","a_ForestFish","USA") = 11.0394830703735 ;
vmfp("c_ForestFish","a_ForestFish","EU_28") = 911.420349121094 ;
vmfp("c_ForestFish","a_ForestFish","CHN") = 998.071594238281 ;
vmfp("c_ForestFish","a_ForestFish","JPN") = 217.067001342773 ;
vmfp("c_ForestFish","a_ForestFish","IND") = 24.3824806213379 ;
vmfp("c_ForestFish","a_ForestFish","SSA") = 8.55963897705078 ;
vmfp("c_ForestFish","a_ForestFish","ROW") = 949.097351074219 ;
vmfp("c_ForestFish","a_Svces","USA") = 793.079956054688 ;
vmfp("c_ForestFish","a_Svces","EU_28") = 2651.92358398438 ;
vmfp("c_ForestFish","a_Svces","CHN") = 2791.17333984375 ;
vmfp("c_ForestFish","a_Svces","JPN") = 608.930725097656 ;
vmfp("c_ForestFish","a_Svces","IND") = 696.445068359375 ;
vmfp("c_ForestFish","a_Svces","SSA") = 8.67894172668457 ;
vmfp("c_ForestFish","a_Svces","ROW") = 1867.02612304688 ;
vmfp("c_Svces","a_Rice","USA") = 85.3258056640625 ;
vmfp("c_Svces","a_Rice","EU_28") = 87.5971603393555 ;
vmfp("c_Svces","a_Rice","CHN") = 1523.14440917969 ;
vmfp("c_Svces","a_Rice","JPN") = 149.702362060547 ;
vmfp("c_Svces","a_Rice","IND") = 114.708930969238 ;
vmfp("c_Svces","a_Rice","SSA") = 105.865776062012 ;
vmfp("c_Svces","a_Rice","ROW") = 675.432250976562 ;
vmfp("c_Svces","a_Crops","USA") = 504.447174072266 ;
vmfp("c_Svces","a_Crops","EU_28") = 2807.28100585938 ;
vmfp("c_Svces","a_Crops","CHN") = 335.627960205078 ;
vmfp("c_Svces","a_Crops","JPN") = 82.7002105712891 ;
vmfp("c_Svces","a_Crops","IND") = 75.0680618286133 ;
vmfp("c_Svces","a_Crops","SSA") = 919.010620117188 ;
vmfp("c_Svces","a_Crops","ROW") = 3170.0654296875 ;
vmfp("c_Svces","a_Livestock","USA") = 296.141632080078 ;
vmfp("c_Svces","a_Livestock","EU_28") = 1509.20288085938 ;
vmfp("c_Svces","a_Livestock","CHN") = 611.505737304688 ;
vmfp("c_Svces","a_Livestock","JPN") = 122.228088378906 ;
vmfp("c_Svces","a_Livestock","IND") = 114.30020904541 ;
vmfp("c_Svces","a_Livestock","SSA") = 394.590270996094 ;
vmfp("c_Svces","a_Livestock","ROW") = 1717.11206054688 ;
vmfp("c_Svces","a_FoodProc","USA") = 3784.74267578125 ;
vmfp("c_Svces","a_FoodProc","EU_28") = 40742.8046875 ;
vmfp("c_Svces","a_FoodProc","CHN") = 9750.921875 ;
vmfp("c_Svces","a_FoodProc","JPN") = 1507.68481445312 ;
vmfp("c_Svces","a_FoodProc","IND") = 1213.67456054688 ;
vmfp("c_Svces","a_FoodProc","SSA") = 2468.82202148438 ;
vmfp("c_Svces","a_FoodProc","ROW") = 16185.1376953125 ;
vmfp("c_Svces","a_Energy","USA") = 5808.35107421875 ;
vmfp("c_Svces","a_Energy","EU_28") = 12785.4453125 ;
vmfp("c_Svces","a_Energy","CHN") = 6600.52783203125 ;
vmfp("c_Svces","a_Energy","JPN") = 3038.41430664062 ;
vmfp("c_Svces","a_Energy","IND") = 1493.59375 ;
vmfp("c_Svces","a_Energy","SSA") = 4644.4423828125 ;
vmfp("c_Svces","a_Energy","ROW") = 37767.98046875 ;
vmfp("c_Svces","a_Textiles","USA") = 639.702575683594 ;
vmfp("c_Svces","a_Textiles","EU_28") = 11681.185546875 ;
vmfp("c_Svces","a_Textiles","CHN") = 8531.84375 ;
vmfp("c_Svces","a_Textiles","JPN") = 214.051513671875 ;
vmfp("c_Svces","a_Textiles","IND") = 1620.57861328125 ;
vmfp("c_Svces","a_Textiles","SSA") = 782.936157226562 ;
vmfp("c_Svces","a_Textiles","ROW") = 8039.67041015625 ;
vmfp("c_Svces","a_Chem","USA") = 7133.5361328125 ;
vmfp("c_Svces","a_Chem","EU_28") = 64984.66796875 ;
vmfp("c_Svces","a_Chem","CHN") = 18165.564453125 ;
vmfp("c_Svces","a_Chem","JPN") = 2287.24926757812 ;
vmfp("c_Svces","a_Chem","IND") = 802.8779296875 ;
vmfp("c_Svces","a_Chem","SSA") = 1084.82141113281 ;
vmfp("c_Svces","a_Chem","ROW") = 24180.16015625 ;
vmfp("c_Svces","a_Manuf","USA") = 20321.5859375 ;
vmfp("c_Svces","a_Manuf","EU_28") = 189253.9375 ;
vmfp("c_Svces","a_Manuf","CHN") = 65141.34375 ;
vmfp("c_Svces","a_Manuf","JPN") = 11281.6611328125 ;
vmfp("c_Svces","a_Manuf","IND") = 5413.2802734375 ;
vmfp("c_Svces","a_Manuf","SSA") = 6399.54150390625 ;
vmfp("c_Svces","a_Manuf","ROW") = 87123.609375 ;
vmfp("c_Svces","a_ForestFish","USA") = 62.1824684143066 ;
vmfp("c_Svces","a_ForestFish","EU_28") = 1192.32629394531 ;
vmfp("c_Svces","a_ForestFish","CHN") = 856.755004882812 ;
vmfp("c_Svces","a_ForestFish","JPN") = 98.9008331298828 ;
vmfp("c_Svces","a_ForestFish","IND") = 145.152725219727 ;
vmfp("c_Svces","a_ForestFish","SSA") = 986.915405273438 ;
vmfp("c_Svces","a_ForestFish","ROW") = 2751.603515625 ;
vmfp("c_Svces","a_Svces","USA") = 218249.15625 ;
vmfp("c_Svces","a_Svces","EU_28") = 922340.125 ;
vmfp("c_Svces","a_Svces","CHN") = 123409.65625 ;
vmfp("c_Svces","a_Svces","JPN") = 63969.21875 ;
vmfp("c_Svces","a_Svces","IND") = 19286.693359375 ;
vmfp("c_Svces","a_Svces","SSA") = 33189.7890625 ;
vmfp("c_Svces","a_Svces","ROW") = 531328.25 ;
parameter makb(*,*,*) ;
makb("c_Rice","a_Rice","USA") = 6249.8583984375 ;
makb("c_Rice","a_Rice","EU_28") = 4372.29638671875 ;
makb("c_Rice","a_Rice","CHN") = 304238.625 ;
makb("c_Rice","a_Rice","JPN") = 34355.84375 ;
makb("c_Rice","a_Rice","IND") = 103224.890625 ;
makb("c_Rice","a_Rice","SSA") = 36695.3671875 ;
makb("c_Rice","a_Rice","ROW") = 279730.375 ;
makb("c_Crops","a_Crops","USA") = 184809.328125 ;
makb("c_Crops","a_Crops","EU_28") = 204679.71875 ;
makb("c_Crops","a_Crops","CHN") = 322261.53125 ;
makb("c_Crops","a_Crops","JPN") = 17137.587890625 ;
makb("c_Crops","a_Crops","IND") = 150652.421875 ;
makb("c_Crops","a_Crops","SSA") = 330466.0625 ;
makb("c_Crops","a_Crops","ROW") = 860436.0625 ;
makb("c_Livestock","a_Livestock","USA") = 179028.578125 ;
makb("c_Livestock","a_Livestock","EU_28") = 172209.3125 ;
makb("c_Livestock","a_Livestock","CHN") = 380470.53125 ;
makb("c_Livestock","a_Livestock","JPN") = 23903.1953125 ;
makb("c_Livestock","a_Livestock","IND") = 88858.5 ;
makb("c_Livestock","a_Livestock","SSA") = 58268.76953125 ;
makb("c_Livestock","a_Livestock","ROW") = 552094.8125 ;
makb("c_FoodProc","a_FoodProc","USA") = 1005170.25 ;
makb("c_FoodProc","a_FoodProc","EU_28") = 1512754.5 ;
makb("c_FoodProc","a_FoodProc","CHN") = 1346553.75 ;
makb("c_FoodProc","a_FoodProc","JPN") = 309441.125 ;
makb("c_FoodProc","a_FoodProc","IND") = 192605.1875 ;
makb("c_FoodProc","a_FoodProc","SSA") = 259127.03125 ;
makb("c_FoodProc","a_FoodProc","ROW") = 2446554 ;
makb("c_Energy","a_Energy","USA") = 1641761.625 ;
makb("c_Energy","a_Energy","EU_28") = 1286009 ;
makb("c_Energy","a_Energy","CHN") = 1437867.875 ;
makb("c_Energy","a_Energy","JPN") = 472416.09375 ;
makb("c_Energy","a_Energy","IND") = 532523.75 ;
makb("c_Energy","a_Energy","SSA") = 306452.375 ;
makb("c_Energy","a_Energy","ROW") = 5070708 ;
makb("c_Textiles","a_Textiles","USA") = 311238.125 ;
makb("c_Textiles","a_Textiles","EU_28") = 449541.59375 ;
makb("c_Textiles","a_Textiles","CHN") = 1370497.25 ;
makb("c_Textiles","a_Textiles","JPN") = 41577.00390625 ;
makb("c_Textiles","a_Textiles","IND") = 167304.328125 ;
makb("c_Textiles","a_Textiles","SSA") = 57127.2265625 ;
makb("c_Textiles","a_Textiles","ROW") = 866487.625 ;
makb("c_Chem","a_Chem","USA") = 1138051.625 ;
makb("c_Chem","a_Chem","EU_28") = 1668739.875 ;
makb("c_Chem","a_Chem","CHN") = 2226081.75 ;
makb("c_Chem","a_Chem","JPN") = 430498.78125 ;
makb("c_Chem","a_Chem","IND") = 180179.859375 ;
makb("c_Chem","a_Chem","SSA") = 81490.78125 ;
makb("c_Chem","a_Chem","ROW") = 1957781.375 ;
makb("c_Manuf","a_Manuf","USA") = 4922271 ;
makb("c_Manuf","a_Manuf","EU_28") = 6373571 ;
makb("c_Manuf","a_Manuf","CHN") = 9617441 ;
makb("c_Manuf","a_Manuf","JPN") = 2142986.25 ;
makb("c_Manuf","a_Manuf","IND") = 718617.25 ;
makb("c_Manuf","a_Manuf","SSA") = 384925.3125 ;
makb("c_Manuf","a_Manuf","ROW") = 7464134 ;
makb("c_ForestFish","a_ForestFish","USA") = 37711.75 ;
makb("c_ForestFish","a_ForestFish","EU_28") = 77597.3125 ;
makb("c_ForestFish","a_ForestFish","CHN") = 231231.21875 ;
makb("c_ForestFish","a_ForestFish","JPN") = 18927.412109375 ;
makb("c_ForestFish","a_ForestFish","IND") = 59495.06640625 ;
makb("c_ForestFish","a_ForestFish","SSA") = 55531.9765625 ;
makb("c_ForestFish","a_ForestFish","ROW") = 258668.921875 ;
makb("c_Svces","a_Svces","USA") = 21731020 ;
makb("c_Svces","a_Svces","EU_28") = 23944386 ;
makb("c_Svces","a_Svces","CHN") = 10546791 ;
makb("c_Svces","a_Svces","JPN") = 5762623 ;
makb("c_Svces","a_Svces","IND") = 1990122.5 ;
makb("c_Svces","a_Svces","SSA") = 1384469.875 ;
makb("c_Svces","a_Svces","ROW") = 24734542 ;
parameter maks(*,*,*) ;
maks("c_Rice","a_Rice","USA") = 6230.04833984375 ;
maks("c_Rice","a_Rice","EU_28") = 4303.0517578125 ;
maks("c_Rice","a_Rice","CHN") = 304214.28125 ;
maks("c_Rice","a_Rice","JPN") = 34341.4921875 ;
maks("c_Rice","a_Rice","IND") = 103230.4140625 ;
maks("c_Rice","a_Rice","SSA") = 36693.48046875 ;
maks("c_Rice","a_Rice","ROW") = 280160.0625 ;
maks("c_Crops","a_Crops","USA") = 185202.890625 ;
maks("c_Crops","a_Crops","EU_28") = 205939.75 ;
maks("c_Crops","a_Crops","CHN") = 322655.875 ;
maks("c_Crops","a_Crops","JPN") = 17585.05078125 ;
maks("c_Crops","a_Crops","IND") = 150689.84375 ;
maks("c_Crops","a_Crops","SSA") = 331121.75 ;
maks("c_Crops","a_Crops","ROW") = 858624.5625 ;
maks("c_Livestock","a_Livestock","USA") = 179043.234375 ;
maks("c_Livestock","a_Livestock","EU_28") = 174225.796875 ;
maks("c_Livestock","a_Livestock","CHN") = 380478.15625 ;
maks("c_Livestock","a_Livestock","JPN") = 24286.861328125 ;
maks("c_Livestock","a_Livestock","IND") = 88865.09375 ;
maks("c_Livestock","a_Livestock","SSA") = 57941.94921875 ;
maks("c_Livestock","a_Livestock","ROW") = 552300.5 ;
maks("c_FoodProc","a_FoodProc","USA") = 996885.3125 ;
maks("c_FoodProc","a_FoodProc","EU_28") = 1511506.75 ;
maks("c_FoodProc","a_FoodProc","CHN") = 1346356.25 ;
maks("c_FoodProc","a_FoodProc","JPN") = 281955.03125 ;
maks("c_FoodProc","a_FoodProc","IND") = 192560.796875 ;
maks("c_FoodProc","a_FoodProc","SSA") = 258452.734375 ;
maks("c_FoodProc","a_FoodProc","ROW") = 2432568 ;
maks("c_Energy","a_Energy","USA") = 1583178.5 ;
maks("c_Energy","a_Energy","EU_28") = 1280754.625 ;
maks("c_Energy","a_Energy","CHN") = 1437662.375 ;
maks("c_Energy","a_Energy","JPN") = 411578.125 ;
maks("c_Energy","a_Energy","IND") = 532541.375 ;
maks("c_Energy","a_Energy","SSA") = 305326.40625 ;
maks("c_Energy","a_Energy","ROW") = 4996842.5 ;
maks("c_Textiles","a_Textiles","USA") = 308786.5625 ;
maks("c_Textiles","a_Textiles","EU_28") = 448574.28125 ;
maks("c_Textiles","a_Textiles","CHN") = 1370298.25 ;
maks("c_Textiles","a_Textiles","JPN") = 39920.328125 ;
maks("c_Textiles","a_Textiles","IND") = 167296.265625 ;
maks("c_Textiles","a_Textiles","SSA") = 57071.4140625 ;
maks("c_Textiles","a_Textiles","ROW") = 864002.5625 ;
maks("c_Chem","a_Chem","USA") = 1130641.75 ;
maks("c_Chem","a_Chem","EU_28") = 1663418.5 ;
maks("c_Chem","a_Chem","CHN") = 2225769.75 ;
maks("c_Chem","a_Chem","JPN") = 420812.96875 ;
maks("c_Chem","a_Chem","IND") = 180176.609375 ;
maks("c_Chem","a_Chem","SSA") = 81371.734375 ;
maks("c_Chem","a_Chem","ROW") = 1951499 ;
maks("c_Manuf","a_Manuf","USA") = 4882924.5 ;
maks("c_Manuf","a_Manuf","EU_28") = 6352065.5 ;
maks("c_Manuf","a_Manuf","CHN") = 9616432 ;
maks("c_Manuf","a_Manuf","JPN") = 2120199.5 ;
maks("c_Manuf","a_Manuf","IND") = 718331.875 ;
maks("c_Manuf","a_Manuf","SSA") = 385333.09375 ;
maks("c_Manuf","a_Manuf","ROW") = 7441538.5 ;
maks("c_ForestFish","a_ForestFish","USA") = 35976.28125 ;
maks("c_ForestFish","a_ForestFish","EU_28") = 78028.8125 ;
maks("c_ForestFish","a_ForestFish","CHN") = 238364.75 ;
maks("c_ForestFish","a_ForestFish","JPN") = 18438.328125 ;
maks("c_ForestFish","a_ForestFish","IND") = 59494.8359375 ;
maks("c_ForestFish","a_ForestFish","SSA") = 55049.98046875 ;
maks("c_ForestFish","a_ForestFish","ROW") = 257232.84375 ;
maks("c_Svces","a_Svces","USA") = 21128386 ;
maks("c_Svces","a_Svces","EU_28") = 23743334 ;
maks("c_Svces","a_Svces","CHN") = 10573812 ;
maks("c_Svces","a_Svces","JPN") = 5603045 ;
maks("c_Svces","a_Svces","IND") = 1990432.625 ;
maks("c_Svces","a_Svces","SSA") = 1372334.375 ;
maks("c_Svces","a_Svces","ROW") = 24555948 ;
parameter evfb(*,*,*) ;
evfb("Land","a_Rice","USA") = 459.424530029297 ;
evfb("Land","a_Rice","EU_28") = 82.5741653442383 ;
evfb("Land","a_Rice","CHN") = 19609.251953125 ;
evfb("Land","a_Rice","JPN") = 2545.5107421875 ;
evfb("Land","a_Rice","IND") = 15126.6298828125 ;
evfb("Land","a_Rice","SSA") = 3178.47314453125 ;
evfb("Land","a_Rice","ROW") = 38453.125 ;
evfb("Land","a_Crops","USA") = 33683.65625 ;
evfb("Land","a_Crops","EU_28") = 27376.486328125 ;
evfb("Land","a_Crops","CHN") = 71604.1875 ;
evfb("Land","a_Crops","JPN") = 1902.97241210938 ;
evfb("Land","a_Crops","IND") = 44186.43359375 ;
evfb("Land","a_Crops","SSA") = 32450.78515625 ;
evfb("Land","a_Crops","ROW") = 154410.859375 ;
evfb("Land","a_Livestock","USA") = 12659.4765625 ;
evfb("Land","a_Livestock","EU_28") = 39024.00390625 ;
evfb("Land","a_Livestock","CHN") = 57877.96875 ;
evfb("Land","a_Livestock","JPN") = 1333.67102050781 ;
evfb("Land","a_Livestock","IND") = 26144.263671875 ;
evfb("Land","a_Livestock","SSA") = 4887.48876953125 ;
evfb("Land","a_Livestock","ROW") = 70004.0703125 ;
evfb("UnSkLab","a_Rice","USA") = 339.431304931641 ;
evfb("UnSkLab","a_Rice","EU_28") = 357.219573974609 ;
evfb("UnSkLab","a_Rice","CHN") = 45382.78515625 ;
evfb("UnSkLab","a_Rice","JPN") = 3524.08276367188 ;
evfb("UnSkLab","a_Rice","IND") = 21151.919921875 ;
evfb("UnSkLab","a_Rice","SSA") = 17266.6796875 ;
evfb("UnSkLab","a_Rice","ROW") = 42388.03515625 ;
evfb("UnSkLab","a_Crops","USA") = 7024.9833984375 ;
evfb("UnSkLab","a_Crops","EU_28") = 42447.625 ;
evfb("UnSkLab","a_Crops","CHN") = 119036.75 ;
evfb("UnSkLab","a_Crops","JPN") = 3302.38623046875 ;
evfb("UnSkLab","a_Crops","IND") = 38022.28125 ;
evfb("UnSkLab","a_Crops","SSA") = 177205.15625 ;
evfb("UnSkLab","a_Crops","ROW") = 223108.1875 ;
evfb("UnSkLab","a_Livestock","USA") = 3095.61596679688 ;
evfb("UnSkLab","a_Livestock","EU_28") = 34669.78515625 ;
evfb("UnSkLab","a_Livestock","CHN") = 106572.7421875 ;
evfb("UnSkLab","a_Livestock","JPN") = 2231.884765625 ;
evfb("UnSkLab","a_Livestock","IND") = 22497.052734375 ;
evfb("UnSkLab","a_Livestock","SSA") = 23411.970703125 ;
evfb("UnSkLab","a_Livestock","ROW") = 94056.3046875 ;
evfb("UnSkLab","a_FoodProc","USA") = 102134.8203125 ;
evfb("UnSkLab","a_FoodProc","EU_28") = 61299.828125 ;
evfb("UnSkLab","a_FoodProc","CHN") = 108911.8515625 ;
evfb("UnSkLab","a_FoodProc","JPN") = 15657.453125 ;
evfb("UnSkLab","a_FoodProc","IND") = 16237.2958984375 ;
evfb("UnSkLab","a_FoodProc","SSA") = 18544.802734375 ;
evfb("UnSkLab","a_FoodProc","ROW") = 154834.109375 ;
evfb("UnSkLab","a_Energy","USA") = 58970.3203125 ;
evfb("UnSkLab","a_Energy","EU_28") = 24401.82421875 ;
evfb("UnSkLab","a_Energy","CHN") = 98969.8828125 ;
evfb("UnSkLab","a_Energy","JPN") = 6466.6083984375 ;
evfb("UnSkLab","a_Energy","IND") = 32907.515625 ;
evfb("UnSkLab","a_Energy","SSA") = 11896.7607421875 ;
evfb("UnSkLab","a_Energy","ROW") = 140781.515625 ;
evfb("UnSkLab","a_Textiles","USA") = 44310.28125 ;
evfb("UnSkLab","a_Textiles","EU_28") = 24970.27734375 ;
evfb("UnSkLab","a_Textiles","CHN") = 129377.015625 ;
evfb("UnSkLab","a_Textiles","JPN") = 3975.2900390625 ;
evfb("UnSkLab","a_Textiles","IND") = 21508.478515625 ;
evfb("UnSkLab","a_Textiles","SSA") = 5020.2333984375 ;
evfb("UnSkLab","a_Textiles","ROW") = 77738.0546875 ;
evfb("UnSkLab","a_Chem","USA") = 141871.359375 ;
evfb("UnSkLab","a_Chem","EU_28") = 64299.796875 ;
evfb("UnSkLab","a_Chem","CHN") = 141437.390625 ;
evfb("UnSkLab","a_Chem","JPN") = 17739.794921875 ;
evfb("UnSkLab","a_Chem","IND") = 10907.75390625 ;
evfb("UnSkLab","a_Chem","SSA") = 3758.41162109375 ;
evfb("UnSkLab","a_Chem","ROW") = 113217.6875 ;
evfb("UnSkLab","a_Manuf","USA") = 731973.3125 ;
evfb("UnSkLab","a_Manuf","EU_28") = 342629.21875 ;
evfb("UnSkLab","a_Manuf","CHN") = 779793.875 ;
evfb("UnSkLab","a_Manuf","JPN") = 126188.5625 ;
evfb("UnSkLab","a_Manuf","IND") = 58725.15234375 ;
evfb("UnSkLab","a_Manuf","SSA") = 23931.244140625 ;
evfb("UnSkLab","a_Manuf","ROW") = 530983.6875 ;
evfb("UnSkLab","a_ForestFish","USA") = 949.039916992188 ;
evfb("UnSkLab","a_ForestFish","EU_28") = 5537.236328125 ;
evfb("UnSkLab","a_ForestFish","CHN") = 59494.859375 ;
evfb("UnSkLab","a_ForestFish","JPN") = 1290.0830078125 ;
evfb("UnSkLab","a_ForestFish","IND") = 22055.994140625 ;
evfb("UnSkLab","a_ForestFish","SSA") = 13900.169921875 ;
evfb("UnSkLab","a_ForestFish","ROW") = 39171.65234375 ;
evfb("UnSkLab","a_Svces","USA") = 3165214.25 ;
evfb("UnSkLab","a_Svces","EU_28") = 1626034.25 ;
evfb("UnSkLab","a_Svces","CHN") = 1549836.25 ;
evfb("UnSkLab","a_Svces","JPN") = 442755.15625 ;
evfb("UnSkLab","a_Svces","IND") = 290599.75 ;
evfb("UnSkLab","a_Svces","SSA") = 174418.765625 ;
evfb("UnSkLab","a_Svces","ROW") = 2912891.25 ;
evfb("SkLab","a_Rice","USA") = 561.836059570312 ;
evfb("SkLab","a_Rice","EU_28") = 206.252548217773 ;
evfb("SkLab","a_Rice","CHN") = 4676.57470703125 ;
evfb("SkLab","a_Rice","JPN") = 302.832366943359 ;
evfb("SkLab","a_Rice","IND") = 1462.53527832031 ;
evfb("SkLab","a_Rice","SSA") = 1037.61279296875 ;
evfb("SkLab","a_Rice","ROW") = 5377.25048828125 ;
evfb("SkLab","a_Crops","USA") = 29270.794921875 ;
evfb("SkLab","a_Crops","EU_28") = 12129.6083984375 ;
evfb("SkLab","a_Crops","CHN") = 7478.646484375 ;
evfb("SkLab","a_Crops","JPN") = 203.815567016602 ;
evfb("SkLab","a_Crops","IND") = 138.728546142578 ;
evfb("SkLab","a_Crops","SSA") = 7424.033203125 ;
evfb("SkLab","a_Crops","ROW") = 18110.583984375 ;
evfb("SkLab","a_Livestock","USA") = 12910.763671875 ;
evfb("SkLab","a_Livestock","EU_28") = 11784.5302734375 ;
evfb("SkLab","a_Livestock","CHN") = 6695.55517578125 ;
evfb("SkLab","a_Livestock","JPN") = 137.623321533203 ;
evfb("SkLab","a_Livestock","IND") = 82.0830078125 ;
evfb("SkLab","a_Livestock","SSA") = 1489.3681640625 ;
evfb("SkLab","a_Livestock","ROW") = 11886.041015625 ;
evfb("SkLab","a_FoodProc","USA") = 63733.5546875 ;
evfb("SkLab","a_FoodProc","EU_28") = 68762.78125 ;
evfb("SkLab","a_FoodProc","CHN") = 21488.822265625 ;
evfb("SkLab","a_FoodProc","JPN") = 8311.1962890625 ;
evfb("SkLab","a_FoodProc","IND") = 2824.22338867188 ;
evfb("SkLab","a_FoodProc","SSA") = 23751.640625 ;
evfb("SkLab","a_FoodProc","ROW") = 106603.109375 ;
evfb("SkLab","a_Energy","USA") = 48064.77734375 ;
evfb("SkLab","a_Energy","EU_28") = 30224.072265625 ;
evfb("SkLab","a_Energy","CHN") = 16974.50390625 ;
evfb("SkLab","a_Energy","JPN") = 6714.22998046875 ;
evfb("SkLab","a_Energy","IND") = 51121.390625 ;
evfb("SkLab","a_Energy","SSA") = 7858.8125 ;
evfb("SkLab","a_Energy","ROW") = 133915.546875 ;
evfb("SkLab","a_Textiles","USA") = 27650.23828125 ;
evfb("SkLab","a_Textiles","EU_28") = 25444.26171875 ;
evfb("SkLab","a_Textiles","CHN") = 25526.6953125 ;
evfb("SkLab","a_Textiles","JPN") = 2110.14013671875 ;
evfb("SkLab","a_Textiles","IND") = 3741.06274414062 ;
evfb("SkLab","a_Textiles","SSA") = 4668.38818359375 ;
evfb("SkLab","a_Textiles","ROW") = 53312.25 ;
evfb("SkLab","a_Chem","USA") = 88529.703125 ;
evfb("SkLab","a_Chem","EU_28") = 71350.7109375 ;
evfb("SkLab","a_Chem","CHN") = 27906.265625 ;
evfb("SkLab","a_Chem","JPN") = 9416.533203125 ;
evfb("SkLab","a_Chem","IND") = 1897.23278808594 ;
evfb("SkLab","a_Chem","SSA") = 3030.892578125 ;
evfb("SkLab","a_Chem","ROW") = 82133.7734375 ;
evfb("SkLab","a_Manuf","USA") = 459554.4375 ;
evfb("SkLab","a_Manuf","EU_28") = 373840.375 ;
evfb("SkLab","a_Manuf","CHN") = 148448 ;
evfb("SkLab","a_Manuf","JPN") = 66956.046875 ;
evfb("SkLab","a_Manuf","IND") = 10111.96484375 ;
evfb("SkLab","a_Manuf","SSA") = 19811.09375 ;
evfb("SkLab","a_Manuf","ROW") = 375245.875 ;
evfb("SkLab","a_ForestFish","USA") = 3973.1298828125 ;
evfb("SkLab","a_ForestFish","EU_28") = 1438.24291992188 ;
evfb("SkLab","a_ForestFish","CHN") = 3737.72021484375 ;
evfb("SkLab","a_ForestFish","JPN") = 79.4964370727539 ;
evfb("SkLab","a_ForestFish","IND") = 80.473747253418 ;
evfb("SkLab","a_ForestFish","SSA") = 746.4599609375 ;
evfb("SkLab","a_ForestFish","ROW") = 3982.17407226562 ;
evfb("SkLab","a_Svces","USA") = 5124419 ;
evfb("SkLab","a_Svces","EU_28") = 2575614.25 ;
evfb("SkLab","a_Svces","CHN") = 683523.3125 ;
evfb("SkLab","a_Svces","JPN") = 603858 ;
evfb("SkLab","a_Svces","IND") = 369070.90625 ;
evfb("SkLab","a_Svces","SSA") = 257356.640625 ;
evfb("SkLab","a_Svces","ROW") = 3382319.5 ;
evfb("Capital","a_Rice","USA") = 775.173828125 ;
evfb("Capital","a_Rice","EU_28") = 833.405822753906 ;
evfb("Capital","a_Rice","CHN") = 42266.390625 ;
evfb("Capital","a_Rice","JPN") = 4232.32080078125 ;
evfb("Capital","a_Rice","IND") = 11009.908203125 ;
evfb("Capital","a_Rice","SSA") = 4745.7294921875 ;
evfb("Capital","a_Rice","ROW") = 28013.912109375 ;
evfb("Capital","a_Crops","USA") = 36049.6953125 ;
evfb("Capital","a_Crops","EU_28") = 29595.47265625 ;
evfb("Capital","a_Crops","CHN") = 29196.15234375 ;
evfb("Capital","a_Crops","JPN") = 3256.57885742188 ;
evfb("Capital","a_Crops","IND") = 18220.50390625 ;
evfb("Capital","a_Crops","SSA") = 45426.6484375 ;
evfb("Capital","a_Crops","ROW") = 148455.375 ;
evfb("Capital","a_Livestock","USA") = 15707.025390625 ;
evfb("Capital","a_Livestock","EU_28") = 34588.390625 ;
evfb("Capital","a_Livestock","CHN") = 24871.994140625 ;
evfb("Capital","a_Livestock","JPN") = 2199.88818359375 ;
evfb("Capital","a_Livestock","IND") = 10762.8251953125 ;
evfb("Capital","a_Livestock","SSA") = 8017.02294921875 ;
evfb("Capital","a_Livestock","ROW") = 70166.3203125 ;
evfb("Capital","a_FoodProc","USA") = 118671.171875 ;
evfb("Capital","a_FoodProc","EU_28") = 181505.6875 ;
evfb("Capital","a_FoodProc","CHN") = 153768 ;
evfb("Capital","a_FoodProc","JPN") = 51861.875 ;
evfb("Capital","a_FoodProc","IND") = 18263.068359375 ;
evfb("Capital","a_FoodProc","SSA") = 44017.99609375 ;
evfb("Capital","a_FoodProc","ROW") = 396772.84375 ;
evfb("Capital","a_Energy","USA") = 286377.6875 ;
evfb("Capital","a_Energy","EU_28") = 218604 ;
evfb("Capital","a_Energy","CHN") = 160782.671875 ;
evfb("Capital","a_Energy","JPN") = 28954.5234375 ;
evfb("Capital","a_Energy","IND") = 61076.87109375 ;
evfb("Capital","a_Energy","SSA") = 104417.15625 ;
evfb("Capital","a_Energy","ROW") = 1333089.625 ;
evfb("Capital","a_Textiles","USA") = 19738.8359375 ;
evfb("Capital","a_Textiles","EU_28") = 54498.69140625 ;
evfb("Capital","a_Textiles","CHN") = 106785.265625 ;
evfb("Capital","a_Textiles","JPN") = 1554.05859375 ;
evfb("Capital","a_Textiles","IND") = 18519.57421875 ;
evfb("Capital","a_Textiles","SSA") = 7182.16845703125 ;
evfb("Capital","a_Textiles","ROW") = 132809.828125 ;
evfb("Capital","a_Chem","USA") = 173851.3125 ;
evfb("Capital","a_Chem","EU_28") = 284844.34375 ;
evfb("Capital","a_Chem","CHN") = 235594.40625 ;
evfb("Capital","a_Chem","JPN") = 51688.0078125 ;
evfb("Capital","a_Chem","IND") = 24209.283203125 ;
evfb("Capital","a_Chem","SSA") = 11240.0654296875 ;
evfb("Capital","a_Chem","ROW") = 325499.625 ;
evfb("Capital","a_Manuf","USA") = 362663.375 ;
evfb("Capital","a_Manuf","EU_28") = 718088.4375 ;
evfb("Capital","a_Manuf","CHN") = 875503.875 ;
evfb("Capital","a_Manuf","JPN") = 263171.90625 ;
evfb("Capital","a_Manuf","IND") = 75690.90625 ;
evfb("Capital","a_Manuf","SSA") = 78006.046875 ;
evfb("Capital","a_Manuf","ROW") = 1238351.625 ;
evfb("Capital","a_ForestFish","USA") = 8910.8134765625 ;
evfb("Capital","a_ForestFish","EU_28") = 19586.21484375 ;
evfb("Capital","a_ForestFish","CHN") = 42511.7265625 ;
evfb("Capital","a_ForestFish","JPN") = 4156.86474609375 ;
evfb("Capital","a_ForestFish","IND") = 17179.43359375 ;
evfb("Capital","a_ForestFish","SSA") = 15444.126953125 ;
evfb("Capital","a_ForestFish","ROW") = 59257.5078125 ;
evfb("Capital","a_Svces","USA") = 3298263.25 ;
evfb("Capital","a_Svces","EU_28") = 6095332 ;
evfb("Capital","a_Svces","CHN") = 2491098.25 ;
evfb("Capital","a_Svces","JPN") = 1733347.875 ;
evfb("Capital","a_Svces","IND") = 560215.8125 ;
evfb("Capital","a_Svces","SSA") = 332339.65625 ;
evfb("Capital","a_Svces","ROW") = 6730628.5 ;
evfb("NatRes","a_Energy","USA") = 95806.875 ;
evfb("NatRes","a_Energy","EU_28") = 23758.05078125 ;
evfb("NatRes","a_Energy","CHN") = 72574.90625 ;
evfb("NatRes","a_Energy","JPN") = 118.594299316406 ;
evfb("NatRes","a_Energy","IND") = 16108.4716796875 ;
evfb("NatRes","a_Energy","SSA") = 54014.31640625 ;
evfb("NatRes","a_Energy","ROW") = 605398.125 ;
evfb("NatRes","a_Manuf","USA") = 3596.048828125 ;
evfb("NatRes","a_Manuf","EU_28") = 6885.6171875 ;
evfb("NatRes","a_Manuf","CHN") = 21891.552734375 ;
evfb("NatRes","a_Manuf","JPN") = 481.968597412109 ;
evfb("NatRes","a_Manuf","IND") = 790.527404785156 ;
evfb("NatRes","a_Manuf","SSA") = 3261.53051757812 ;
evfb("NatRes","a_Manuf","ROW") = 34607.609375 ;
evfb("NatRes","a_ForestFish","USA") = 3523.19140625 ;
evfb("NatRes","a_ForestFish","EU_28") = 8274.9306640625 ;
evfb("NatRes","a_ForestFish","CHN") = 43121.14453125 ;
evfb("NatRes","a_ForestFish","JPN") = 2949.69140625 ;
evfb("NatRes","a_ForestFish","IND") = 8052.599609375 ;
evfb("NatRes","a_ForestFish","SSA") = 8409.8837890625 ;
evfb("NatRes","a_ForestFish","ROW") = 38519.9765625 ;
parameter evfp(*,*,*) ;
evfp("Land","a_Rice","USA") = 383.401214599609 ;
evfp("Land","a_Rice","EU_28") = 63.3068618774414 ;
evfp("Land","a_Rice","CHN") = 16775.716796875 ;
evfp("Land","a_Rice","JPN") = 1688.98449707031 ;
evfp("Land","a_Rice","IND") = 15128.1474609375 ;
evfp("Land","a_Rice","SSA") = 3260.50390625 ;
evfp("Land","a_Rice","ROW") = 38548.73046875 ;
evfp("Land","a_Crops","USA") = 27266.921875 ;
evfp("Land","a_Crops","EU_28") = 16797.986328125 ;
evfp("Land","a_Crops","CHN") = 63022.99609375 ;
evfp("Land","a_Crops","JPN") = 1677.27673339844 ;
evfp("Land","a_Crops","IND") = 44190.8671875 ;
evfp("Land","a_Crops","SSA") = 33195.9375 ;
evfp("Land","a_Crops","ROW") = 152535.28125 ;
evfp("Land","a_Livestock","USA") = 12011.9658203125 ;
evfp("Land","a_Livestock","EU_28") = 13331.00390625 ;
evfp("Land","a_Livestock","CHN") = 56348.953125 ;
evfp("Land","a_Livestock","JPN") = 1132.73901367188 ;
evfp("Land","a_Livestock","IND") = 26146.88671875 ;
evfp("Land","a_Livestock","SSA") = 4993.427734375 ;
evfp("Land","a_Livestock","ROW") = 69431.8359375 ;
evfp("UnSkLab","a_Rice","USA") = 374.406585693359 ;
evfp("UnSkLab","a_Rice","EU_28") = 491.263397216797 ;
evfp("UnSkLab","a_Rice","CHN") = 46019.06640625 ;
evfp("UnSkLab","a_Rice","JPN") = 4777.07958984375 ;
evfp("UnSkLab","a_Rice","IND") = 21154.041015625 ;
evfp("UnSkLab","a_Rice","SSA") = 17972.99609375 ;
evfp("UnSkLab","a_Rice","ROW") = 44152.05078125 ;
evfp("UnSkLab","a_Crops","USA") = 7152.05517578125 ;
evfp("UnSkLab","a_Crops","EU_28") = 54628.2265625 ;
evfp("UnSkLab","a_Crops","CHN") = 120640.078125 ;
evfp("UnSkLab","a_Crops","JPN") = 4476.55029296875 ;
evfp("UnSkLab","a_Crops","IND") = 38026.09375 ;
evfp("UnSkLab","a_Crops","SSA") = 183289.171875 ;
evfp("UnSkLab","a_Crops","ROW") = 245667.078125 ;
evfp("UnSkLab","a_Livestock","USA") = 3150.712890625 ;
evfp("UnSkLab","a_Livestock","EU_28") = 42548.01953125 ;
evfp("UnSkLab","a_Livestock","CHN") = 107864.46875 ;
evfp("UnSkLab","a_Livestock","JPN") = 3023.21215820312 ;
evfp("UnSkLab","a_Livestock","IND") = 22499.30859375 ;
evfp("UnSkLab","a_Livestock","SSA") = 24250.509765625 ;
evfp("UnSkLab","a_Livestock","ROW") = 104585.5546875 ;
evfp("UnSkLab","a_FoodProc","USA") = 116229.890625 ;
evfp("UnSkLab","a_FoodProc","EU_28") = 93594.296875 ;
evfp("UnSkLab","a_FoodProc","CHN") = 111587.40625 ;
evfp("UnSkLab","a_FoodProc","JPN") = 23210.6484375 ;
evfp("UnSkLab","a_FoodProc","IND") = 16238.9248046875 ;
evfp("UnSkLab","a_FoodProc","SSA") = 19101.990234375 ;
evfp("UnSkLab","a_FoodProc","ROW") = 171666.84375 ;
evfp("UnSkLab","a_Energy","USA") = 67108.4921875 ;
evfp("UnSkLab","a_Energy","EU_28") = 36632.76171875 ;
evfp("UnSkLab","a_Energy","CHN") = 101401.203125 ;
evfp("UnSkLab","a_Energy","JPN") = 9586.1171875 ;
evfp("UnSkLab","a_Energy","IND") = 32910.81640625 ;
evfp("UnSkLab","a_Energy","SSA") = 12496.833984375 ;
evfp("UnSkLab","a_Energy","ROW") = 163998.109375 ;
evfp("UnSkLab","a_Textiles","USA") = 50425.3046875 ;
evfp("UnSkLab","a_Textiles","EU_28") = 38263.703125 ;
evfp("UnSkLab","a_Textiles","CHN") = 132555.328125 ;
evfp("UnSkLab","a_Textiles","JPN") = 5892.97998046875 ;
evfp("UnSkLab","a_Textiles","IND") = 21510.63671875 ;
evfp("UnSkLab","a_Textiles","SSA") = 5187.83837890625 ;
evfp("UnSkLab","a_Textiles","ROW") = 86277.96875 ;
evfp("UnSkLab","a_Chem","USA") = 161450.265625 ;
evfp("UnSkLab","a_Chem","EU_28") = 98684.71875 ;
evfp("UnSkLab","a_Chem","CHN") = 144911.984375 ;
evfp("UnSkLab","a_Chem","JPN") = 26297.517578125 ;
evfp("UnSkLab","a_Chem","IND") = 10908.84765625 ;
evfp("UnSkLab","a_Chem","SSA") = 3910.6337890625 ;
evfp("UnSkLab","a_Chem","ROW") = 125984.375 ;
evfp("UnSkLab","a_Manuf","USA") = 832988.9375 ;
evfp("UnSkLab","a_Manuf","EU_28") = 525459 ;
evfp("UnSkLab","a_Manuf","CHN") = 798950.5 ;
evfp("UnSkLab","a_Manuf","JPN") = 187062.25 ;
evfp("UnSkLab","a_Manuf","IND") = 58731.04296875 ;
evfp("UnSkLab","a_Manuf","SSA") = 24848.513671875 ;
evfp("UnSkLab","a_Manuf","ROW") = 602997.375 ;
evfp("UnSkLab","a_ForestFish","USA") = 1080.01184082031 ;
evfp("UnSkLab","a_ForestFish","EU_28") = 8335.216796875 ;
evfp("UnSkLab","a_ForestFish","CHN") = 60956.42578125 ;
evfp("UnSkLab","a_ForestFish","JPN") = 1912.42236328125 ;
evfp("UnSkLab","a_ForestFish","IND") = 22058.20703125 ;
evfp("UnSkLab","a_ForestFish","SSA") = 14412.791015625 ;
evfp("UnSkLab","a_ForestFish","ROW") = 42728.2265625 ;
evfp("UnSkLab","a_Svces","USA") = 3602028.25 ;
evfp("UnSkLab","a_Svces","EU_28") = 2453186.75 ;
evfp("UnSkLab","a_Svces","CHN") = 1587910 ;
evfp("UnSkLab","a_Svces","JPN") = 656341.375 ;
evfp("UnSkLab","a_Svces","IND") = 290628.90625 ;
evfp("UnSkLab","a_Svces","SSA") = 180639.671875 ;
evfp("UnSkLab","a_Svces","ROW") = 3291478.75 ;
evfp("SkLab","a_Rice","USA") = 590.645751953125 ;
evfp("SkLab","a_Rice","EU_28") = 300.639801025391 ;
evfp("SkLab","a_Rice","CHN") = 4761.27880859375 ;
evfp("SkLab","a_Rice","JPN") = 420.596588134766 ;
evfp("SkLab","a_Rice","IND") = 1462.68200683594 ;
evfp("SkLab","a_Rice","SSA") = 1079.09436035156 ;
evfp("SkLab","a_Rice","ROW") = 5937.08056640625 ;
evfp("SkLab","a_Crops","USA") = 29853.0546875 ;
evfp("SkLab","a_Crops","EU_28") = 15332.8056640625 ;
evfp("SkLab","a_Crops","CHN") = 7579.123046875 ;
evfp("SkLab","a_Crops","JPN") = 275.733520507812 ;
evfp("SkLab","a_Crops","IND") = 138.742462158203 ;
evfp("SkLab","a_Crops","SSA") = 7681.3486328125 ;
evfp("SkLab","a_Crops","ROW") = 19649.572265625 ;
evfp("SkLab","a_Livestock","USA") = 13151.2412109375 ;
evfp("SkLab","a_Livestock","EU_28") = 12581.3740234375 ;
evfp("SkLab","a_Livestock","CHN") = 6776.50439453125 ;
evfp("SkLab","a_Livestock","JPN") = 186.215042114258 ;
evfp("SkLab","a_Livestock","IND") = 82.0912475585938 ;
evfp("SkLab","a_Livestock","SSA") = 1545.34387207031 ;
evfp("SkLab","a_Livestock","ROW") = 12793 ;
evfp("SkLab","a_FoodProc","USA") = 72529.078125 ;
evfp("SkLab","a_FoodProc","EU_28") = 103303.6640625 ;
evfp("SkLab","a_FoodProc","CHN") = 22016.72265625 ;
evfp("SkLab","a_FoodProc","JPN") = 12320.5380859375 ;
evfp("SkLab","a_FoodProc","IND") = 2824.50659179688 ;
evfp("SkLab","a_FoodProc","SSA") = 24658.0234375 ;
evfp("SkLab","a_FoodProc","ROW") = 120254.0546875 ;
evfp("SkLab","a_Energy","USA") = 54697.9375 ;
evfp("SkLab","a_Energy","EU_28") = 45028.62890625 ;
evfp("SkLab","a_Energy","CHN") = 17391.50390625 ;
evfp("SkLab","a_Energy","JPN") = 9953.19140625 ;
evfp("SkLab","a_Energy","IND") = 51126.515625 ;
evfp("SkLab","a_Energy","SSA") = 8243.8056640625 ;
evfp("SkLab","a_Energy","ROW") = 157627.90625 ;
evfp("SkLab","a_Textiles","USA") = 31466.09765625 ;
evfp("SkLab","a_Textiles","EU_28") = 38622.8046875 ;
evfp("SkLab","a_Textiles","CHN") = 26153.791015625 ;
evfp("SkLab","a_Textiles","JPN") = 3128.07690429688 ;
evfp("SkLab","a_Textiles","IND") = 3741.43798828125 ;
evfp("SkLab","a_Textiles","SSA") = 4845.708984375 ;
evfp("SkLab","a_Textiles","ROW") = 60057.4375 ;
evfp("SkLab","a_Chem","USA") = 100747.2109375 ;
evfp("SkLab","a_Chem","EU_28") = 107907.9140625 ;
evfp("SkLab","a_Chem","CHN") = 28591.818359375 ;
evfp("SkLab","a_Chem","JPN") = 13959.0927734375 ;
evfp("SkLab","a_Chem","IND") = 1897.42309570312 ;
evfp("SkLab","a_Chem","SSA") = 3152.84887695312 ;
evfp("SkLab","a_Chem","ROW") = 93473.8828125 ;
evfp("SkLab","a_Manuf","USA") = 522975.0625 ;
evfp("SkLab","a_Manuf","EU_28") = 564810.4375 ;
evfp("SkLab","a_Manuf","CHN") = 152094.8125 ;
evfp("SkLab","a_Manuf","JPN") = 99255.8203125 ;
evfp("SkLab","a_Manuf","IND") = 10112.9794921875 ;
evfp("SkLab","a_Manuf","SSA") = 20560.2578125 ;
evfp("SkLab","a_Manuf","ROW") = 428422.71875 ;
evfp("SkLab","a_ForestFish","USA") = 4521.43994140625 ;
evfp("SkLab","a_ForestFish","EU_28") = 2116.69995117188 ;
evfp("SkLab","a_ForestFish","CHN") = 3829.5419921875 ;
evfp("SkLab","a_ForestFish","JPN") = 117.845710754395 ;
evfp("SkLab","a_ForestFish","IND") = 80.481819152832 ;
evfp("SkLab","a_ForestFish","SSA") = 773.527709960938 ;
evfp("SkLab","a_ForestFish","ROW") = 4369.2626953125 ;
evfp("SkLab","a_Svces","USA") = 5831612.5 ;
evfp("SkLab","a_Svces","EU_28") = 3909400.75 ;
evfp("SkLab","a_Svces","CHN") = 700314.9375 ;
evfp("SkLab","a_Svces","JPN") = 895160.625 ;
evfp("SkLab","a_Svces","IND") = 369107.90625 ;
evfp("SkLab","a_Svces","SSA") = 266994.40625 ;
evfp("SkLab","a_Svces","ROW") = 3842796.25 ;
evfp("Capital","a_Rice","USA") = 742.528991699219 ;
evfp("Capital","a_Rice","EU_28") = 811.39111328125 ;
evfp("Capital","a_Rice","CHN") = 41914.2890625 ;
evfp("Capital","a_Rice","JPN") = 3882.6982421875 ;
evfp("Capital","a_Rice","IND") = 10961.015625 ;
evfp("Capital","a_Rice","SSA") = 4866.4150390625 ;
evfp("Capital","a_Rice","ROW") = 28110.931640625 ;
evfp("Capital","a_Crops","USA") = 33109.83203125 ;
evfp("Capital","a_Crops","EU_28") = 20368.5234375 ;
evfp("Capital","a_Crops","CHN") = 26078.482421875 ;
evfp("Capital","a_Crops","JPN") = 2888.64331054688 ;
evfp("Capital","a_Crops","IND") = 18078.08203125 ;
evfp("Capital","a_Crops","SSA") = 46442.51953125 ;
evfp("Capital","a_Crops","ROW") = 146411.890625 ;
evfp("Capital","a_Livestock","USA") = 14585.9599609375 ;
evfp("Capital","a_Livestock","EU_28") = 16657.05078125 ;
evfp("Capital","a_Livestock","CHN") = 23316.80859375 ;
evfp("Capital","a_Livestock","JPN") = 1950.82836914062 ;
evfp("Capital","a_Livestock","IND") = 10696.4541015625 ;
evfp("Capital","a_Livestock","SSA") = 8171.7568359375 ;
evfp("Capital","a_Livestock","ROW") = 65961.84375 ;
evfp("Capital","a_FoodProc","USA") = 122564.2265625 ;
evfp("Capital","a_FoodProc","EU_28") = 187333.265625 ;
evfp("Capital","a_FoodProc","CHN") = 157545.5 ;
evfp("Capital","a_FoodProc","JPN") = 53491.2734375 ;
evfp("Capital","a_FoodProc","IND") = 18264.900390625 ;
evfp("Capital","a_FoodProc","SSA") = 44770.828125 ;
evfp("Capital","a_FoodProc","ROW") = 404368.90625 ;
evfp("Capital","a_Energy","USA") = 295772.4375 ;
evfp("Capital","a_Energy","EU_28") = 225029.640625 ;
evfp("Capital","a_Energy","CHN") = 164732.5 ;
evfp("Capital","a_Energy","JPN") = 29864.216796875 ;
evfp("Capital","a_Energy","IND") = 61083 ;
evfp("Capital","a_Energy","SSA") = 107007.1015625 ;
evfp("Capital","a_Energy","ROW") = 1361533.125 ;
evfp("Capital","a_Textiles","USA") = 20386.376953125 ;
evfp("Capital","a_Textiles","EU_28") = 55693.71484375 ;
evfp("Capital","a_Textiles","CHN") = 109408.578125 ;
evfp("Capital","a_Textiles","JPN") = 1602.88415527344 ;
evfp("Capital","a_Textiles","IND") = 18521.431640625 ;
evfp("Capital","a_Textiles","SSA") = 7335.66455078125 ;
evfp("Capital","a_Textiles","ROW") = 134632.828125 ;
evfp("Capital","a_Chem","USA") = 179554.578125 ;
evfp("Capital","a_Chem","EU_28") = 292979.625 ;
evfp("Capital","a_Chem","CHN") = 241382.078125 ;
evfp("Capital","a_Chem","JPN") = 53311.94921875 ;
evfp("Capital","a_Chem","IND") = 24211.7109375 ;
evfp("Capital","a_Chem","SSA") = 11478.91796875 ;
evfp("Capital","a_Chem","ROW") = 332346.28125 ;
evfp("Capital","a_Manuf","USA") = 374560.6875 ;
evfp("Capital","a_Manuf","EU_28") = 735824.25 ;
evfp("Capital","a_Manuf","CHN") = 897011.75 ;
evfp("Capital","a_Manuf","JPN") = 271440.28125 ;
evfp("Capital","a_Manuf","IND") = 75698.5 ;
evfp("Capital","a_Manuf","SSA") = 79748.6875 ;
evfp("Capital","a_Manuf","ROW") = 1265512.125 ;
evfp("Capital","a_ForestFish","USA") = 9203.13671875 ;
evfp("Capital","a_ForestFish","EU_28") = 20219.1640625 ;
evfp("Capital","a_ForestFish","CHN") = 43556.078125 ;
evfp("Capital","a_ForestFish","JPN") = 4287.46533203125 ;
evfp("Capital","a_ForestFish","IND") = 17181.15625 ;
evfp("Capital","a_ForestFish","SSA") = 15700.6318359375 ;
evfp("Capital","a_ForestFish","ROW") = 60114.93359375 ;
evfp("Capital","a_Svces","USA") = 3406464.25 ;
evfp("Capital","a_Svces","EU_28") = 6279756 ;
evfp("Capital","a_Svces","CHN") = 2552295.25 ;
evfp("Capital","a_Svces","JPN") = 1787806.25 ;
evfp("Capital","a_Svces","IND") = 560272 ;
evfp("Capital","a_Svces","SSA") = 338850.65625 ;
evfp("Capital","a_Svces","ROW") = 6879495 ;
evfp("NatRes","a_Energy","USA") = 98949.859375 ;
evfp("NatRes","a_Energy","EU_28") = 24430.06640625 ;
evfp("NatRes","a_Energy","CHN") = 74357.796875 ;
evfp("NatRes","a_Energy","JPN") = 122.320304870605 ;
evfp("NatRes","a_Energy","IND") = 16110.087890625 ;
evfp("NatRes","a_Energy","SSA") = 55328.08203125 ;
evfp("NatRes","a_Energy","ROW") = 618501.5625 ;
evfp("NatRes","a_Manuf","USA") = 3714.01879882812 ;
evfp("NatRes","a_Manuf","EU_28") = 7102.91796875 ;
evfp("NatRes","a_Manuf","CHN") = 22429.345703125 ;
evfp("NatRes","a_Manuf","JPN") = 497.111114501953 ;
evfp("NatRes","a_Manuf","IND") = 790.606689453125 ;
evfp("NatRes","a_Manuf","SSA") = 3335.21630859375 ;
evfp("NatRes","a_Manuf","ROW") = 35457.0546875 ;
evfp("NatRes","a_ForestFish","USA") = 3638.77099609375 ;
evfp("NatRes","a_ForestFish","EU_28") = 8543.3251953125 ;
evfp("NatRes","a_ForestFish","CHN") = 44180.46875 ;
evfp("NatRes","a_ForestFish","JPN") = 3042.36499023438 ;
evfp("NatRes","a_ForestFish","IND") = 8053.4072265625 ;
evfp("NatRes","a_ForestFish","SSA") = 8577.1611328125 ;
evfp("NatRes","a_ForestFish","ROW") = 39110.92578125 ;
parameter evos(*,*,*) ;
evos("Land","a_Rice","USA") = 419.830627441406 ;
evos("Land","a_Rice","EU_28") = 78.4480056762695 ;
evos("Land","a_Rice","CHN") = 17990.447265625 ;
evos("Land","a_Rice","JPN") = 2392.92700195312 ;
evos("Land","a_Rice","IND") = 14020.015625 ;
evos("Land","a_Rice","SSA") = 2964.24731445312 ;
evos("Land","a_Rice","ROW") = 35736.09375 ;
evos("Land","a_Crops","USA") = 30780.74609375 ;
evos("Land","a_Crops","EU_28") = 26008.5078125 ;
evos("Land","a_Crops","CHN") = 65693.0390625 ;
evos("Land","a_Crops","JPN") = 1788.90380859375 ;
evos("Land","a_Crops","IND") = 40953.8984375 ;
evos("Land","a_Crops","SSA") = 30263.638671875 ;
evos("Land","a_Crops","ROW") = 143500.46875 ;
evos("Land","a_Livestock","USA") = 11568.4638671875 ;
evos("Land","a_Livestock","EU_28") = 37074.0078125 ;
evos("Land","a_Livestock","CHN") = 53099.96484375 ;
evos("Land","a_Livestock","JPN") = 1253.72766113281 ;
evos("Land","a_Livestock","IND") = 24231.634765625 ;
evos("Land","a_Livestock","SSA") = 4558.0771484375 ;
evos("Land","a_Livestock","ROW") = 65057.70703125 ;
evos("UnSkLab","a_Rice","USA") = 287.359039306641 ;
evos("UnSkLab","a_Rice","EU_28") = 247.525787353516 ;
evos("UnSkLab","a_Rice","CHN") = 43909.58203125 ;
evos("UnSkLab","a_Rice","JPN") = 2921.25219726562 ;
evos("UnSkLab","a_Rice","IND") = 20467.92578125 ;
evos("UnSkLab","a_Rice","SSA") = 15119.21875 ;
evos("UnSkLab","a_Rice","ROW") = 37238.81640625 ;
evos("UnSkLab","a_Crops","USA") = 5947.2783203125 ;
evos("UnSkLab","a_Crops","EU_28") = 29412.951171875 ;
evos("UnSkLab","a_Crops","CHN") = 115172.609375 ;
evos("UnSkLab","a_Crops","JPN") = 2737.47924804688 ;
evos("UnSkLab","a_Crops","IND") = 36792.74609375 ;
evos("UnSkLab","a_Crops","SSA") = 155166.109375 ;
evos("UnSkLab","a_Crops","ROW") = 196005.40625 ;
evos("UnSkLab","a_Livestock","USA") = 2620.71655273438 ;
evos("UnSkLab","a_Livestock","EU_28") = 24023.50390625 ;
evos("UnSkLab","a_Livestock","CHN") = 103113.2109375 ;
evos("UnSkLab","a_Livestock","JPN") = 1850.09802246094 ;
evos("UnSkLab","a_Livestock","IND") = 21769.5625 ;
evos("UnSkLab","a_Livestock","SSA") = 20500.21875 ;
evos("UnSkLab","a_Livestock","ROW") = 82630.515625 ;
evos("UnSkLab","a_FoodProc","USA") = 86466.2890625 ;
evos("UnSkLab","a_FoodProc","EU_28") = 42476.08203125 ;
evos("UnSkLab","a_FoodProc","CHN") = 105376.390625 ;
evos("UnSkLab","a_FoodProc","JPN") = 12979.0859375 ;
evos("UnSkLab","a_FoodProc","IND") = 15712.228515625 ;
evos("UnSkLab","a_FoodProc","SSA") = 16238.3818359375 ;
evos("UnSkLab","a_FoodProc","ROW") = 136025.140625 ;
evos("UnSkLab","a_Energy","USA") = 49923.6640625 ;
evos("UnSkLab","a_Energy","EU_28") = 16908.595703125 ;
evos("UnSkLab","a_Energy","CHN") = 95757.1484375 ;
evos("UnSkLab","a_Energy","JPN") = 5360.4287109375 ;
evos("UnSkLab","a_Energy","IND") = 31843.380859375 ;
evos("UnSkLab","a_Energy","SSA") = 10417.158203125 ;
evos("UnSkLab","a_Energy","ROW") = 123679.6328125 ;
evos("UnSkLab","a_Textiles","USA") = 37512.625 ;
evos("UnSkLab","a_Textiles","EU_28") = 17302.48828125 ;
evos("UnSkLab","a_Textiles","CHN") = 125177.2109375 ;
evos("UnSkLab","a_Textiles","JPN") = 3295.27587890625 ;
evos("UnSkLab","a_Textiles","IND") = 20812.955078125 ;
evos("UnSkLab","a_Textiles","SSA") = 4395.8662109375 ;
evos("UnSkLab","a_Textiles","ROW") = 68294.578125 ;
evos("UnSkLab","a_Chem","USA") = 120106.8203125 ;
evos("UnSkLab","a_Chem","EU_28") = 44554.83203125 ;
evos("UnSkLab","a_Chem","CHN") = 136846.09375 ;
evos("UnSkLab","a_Chem","JPN") = 14705.2216796875 ;
evos("UnSkLab","a_Chem","IND") = 10555.02734375 ;
evos("UnSkLab","a_Chem","SSA") = 3290.97705078125 ;
evos("UnSkLab","a_Chem","ROW") = 99464.203125 ;
evos("UnSkLab","a_Manuf","USA") = 619681.0625 ;
evos("UnSkLab","a_Manuf","EU_28") = 237415.78125 ;
evos("UnSkLab","a_Manuf","CHN") = 754480.4375 ;
evos("UnSkLab","a_Manuf","JPN") = 104602.71875 ;
evos("UnSkLab","a_Manuf","IND") = 56826.1484375 ;
evos("UnSkLab","a_Manuf","SSA") = 20954.91015625 ;
evos("UnSkLab","a_Manuf","ROW") = 466480.75 ;
evos("UnSkLab","a_ForestFish","USA") = 803.447387695312 ;
evos("UnSkLab","a_ForestFish","EU_28") = 3836.88037109375 ;
evos("UnSkLab","a_ForestFish","CHN") = 57563.5546875 ;
evos("UnSkLab","a_ForestFish","JPN") = 1069.40112304688 ;
evos("UnSkLab","a_ForestFish","IND") = 21342.765625 ;
evos("UnSkLab","a_ForestFish","SSA") = 12171.40234375 ;
evos("UnSkLab","a_ForestFish","ROW") = 34413.15234375 ;
evos("UnSkLab","a_Svces","USA") = 2679637.75 ;
evos("UnSkLab","a_Svces","EU_28") = 1126717.125 ;
evos("UnSkLab","a_Svces","CHN") = 1499525.875 ;
evos("UnSkLab","a_Svces","JPN") = 367017.34375 ;
evos("UnSkLab","a_Svces","IND") = 281202.5625 ;
evos("UnSkLab","a_Svces","SSA") = 152726.265625 ;
evos("UnSkLab","a_Svces","ROW") = 2559038.5 ;
evos("SkLab","a_Rice","USA") = 475.644622802734 ;
evos("SkLab","a_Rice","EU_28") = 141.613189697266 ;
evos("SkLab","a_Rice","CHN") = 4524.76513671875 ;
evos("SkLab","a_Rice","JPN") = 251.029754638672 ;
evos("SkLab","a_Rice","IND") = 1415.24084472656 ;
evos("SkLab","a_Rice","SSA") = 893.609680175781 ;
evos("SkLab","a_Rice","ROW") = 4645.4755859375 ;
evos("SkLab","a_Crops","USA") = 24780.353515625 ;
evos("SkLab","a_Crops","EU_28") = 8328.2001953125 ;
evos("SkLab","a_Crops","CHN") = 7235.8759765625 ;
evos("SkLab","a_Crops","JPN") = 168.950805664062 ;
evos("SkLab","a_Crops","IND") = 134.242446899414 ;
evos("SkLab","a_Crops","SSA") = 6393.703125 ;
evos("SkLab","a_Crops","ROW") = 15645.9658203125 ;
evos("SkLab","a_Livestock","USA") = 10930.1201171875 ;
evos("SkLab","a_Livestock","EU_28") = 8091.26953125 ;
evos("SkLab","a_Livestock","CHN") = 6478.2060546875 ;
evos("SkLab","a_Livestock","JPN") = 114.081428527832 ;
evos("SkLab","a_Livestock","IND") = 79.4286651611328 ;
evos("SkLab","a_Livestock","SSA") = 1282.66906738281 ;
evos("SkLab","a_Livestock","ROW") = 10268.5029296875 ;
evos("SkLab","a_FoodProc","USA") = 53956.171875 ;
evos("SkLab","a_FoodProc","EU_28") = 47212.58984375 ;
evos("SkLab","a_FoodProc","CHN") = 20791.2578125 ;
evos("SkLab","a_FoodProc","JPN") = 6889.47998046875 ;
evos("SkLab","a_FoodProc","IND") = 2732.89575195312 ;
evos("SkLab","a_FoodProc","SSA") = 20455.314453125 ;
evos("SkLab","a_FoodProc","ROW") = 92095.7890625 ;
evos("SkLab","a_Energy","USA") = 40691.1484375 ;
evos("SkLab","a_Energy","EU_28") = 20751.875 ;
evos("SkLab","a_Energy","CHN") = 16423.482421875 ;
evos("SkLab","a_Energy","JPN") = 5565.69140625 ;
evos("SkLab","a_Energy","IND") = 49468.265625 ;
evos("SkLab","a_Energy","SSA") = 6768.142578125 ;
evos("SkLab","a_Energy","ROW") = 115691.359375 ;
evos("SkLab","a_Textiles","USA") = 23408.40625 ;
evos("SkLab","a_Textiles","EU_28") = 17470.0546875 ;
evos("SkLab","a_Textiles","CHN") = 24698.052734375 ;
evos("SkLab","a_Textiles","JPN") = 1749.17883300781 ;
evos("SkLab","a_Textiles","IND") = 3620.0869140625 ;
evos("SkLab","a_Textiles","SSA") = 4020.49487304688 ;
evos("SkLab","a_Textiles","ROW") = 46057.13671875 ;
evos("SkLab","a_Chem","USA") = 74948.3359375 ;
evos("SkLab","a_Chem","EU_28") = 48989.4609375 ;
evos("SkLab","a_Chem","CHN") = 27000.37890625 ;
evos("SkLab","a_Chem","JPN") = 7805.73779296875 ;
evos("SkLab","a_Chem","IND") = 1835.88134765625 ;
evos("SkLab","a_Chem","SSA") = 2610.255859375 ;
evos("SkLab","a_Chem","ROW") = 70956.421875 ;
evos("SkLab","a_Manuf","USA") = 389054.03125 ;
evos("SkLab","a_Manuf","EU_28") = 256679.140625 ;
evos("SkLab","a_Manuf","CHN") = 143629.125 ;
evos("SkLab","a_Manuf","JPN") = 55502.5234375 ;
evos("SkLab","a_Manuf","IND") = 9784.9716796875 ;
evos("SkLab","a_Manuf","SSA") = 17061.6484375 ;
evos("SkLab","a_Manuf","ROW") = 324179.71875 ;
evos("SkLab","a_ForestFish","USA") = 3363.61083984375 ;
evos("SkLab","a_ForestFish","EU_28") = 987.498962402344 ;
evos("SkLab","a_ForestFish","CHN") = 3616.38720703125 ;
evos("SkLab","a_ForestFish","JPN") = 65.8977508544922 ;
evos("SkLab","a_ForestFish","IND") = 77.8714447021484 ;
evos("SkLab","a_ForestFish","SSA") = 642.863952636719 ;
evos("SkLab","a_ForestFish","ROW") = 3440.25122070312 ;
evos("SkLab","a_Svces","USA") = 4338280.5 ;
evos("SkLab","a_Svces","EU_28") = 1768419 ;
evos("SkLab","a_Svces","CHN") = 661334.9375 ;
evos("SkLab","a_Svces","JPN") = 500561.84375 ;
evos("SkLab","a_Svces","IND") = 357136.15625 ;
evos("SkLab","a_Svces","SSA") = 221639.890625 ;
evos("SkLab","a_Svces","ROW") = 2922029.25 ;
evos("Capital","a_Rice","USA") = 708.3681640625 ;
evos("Capital","a_Rice","EU_28") = 784.020080566406 ;
evos("Capital","a_Rice","CHN") = 38777.1796875 ;
evos("Capital","a_Rice","JPN") = 3978.6259765625 ;
evos("Capital","a_Rice","IND") = 10204.4609375 ;
evos("Capital","a_Rice","SSA") = 4378.19287109375 ;
evos("Capital","a_Rice","ROW") = 25754.84765625 ;
evos("Capital","a_Crops","USA") = 32942.875 ;
evos("Capital","a_Crops","EU_28") = 27841.708984375 ;
evos("Capital","a_Crops","CHN") = 26785.927734375 ;
evos("Capital","a_Crops","JPN") = 3061.3720703125 ;
evos("Capital","a_Crops","IND") = 16887.552734375 ;
evos("Capital","a_Crops","SSA") = 41908.546875 ;
evos("Capital","a_Crops","ROW") = 136483.8125 ;
evos("Capital","a_Livestock","USA") = 14353.3701171875 ;
evos("Capital","a_Livestock","EU_28") = 32538.7578125 ;
evos("Capital","a_Livestock","CHN") = 22818.740234375 ;
evos("Capital","a_Livestock","JPN") = 2068.02197265625 ;
evos("Capital","a_Livestock","IND") = 9975.453125 ;
evos("Capital","a_Livestock","SSA") = 7396.1376953125 ;
evos("Capital","a_Livestock","ROW") = 64508.05078125 ;
evos("Capital","a_FoodProc","USA") = 108443.90625 ;
evos("Capital","a_FoodProc","EU_28") = 170750.0625 ;
evos("Capital","a_FoodProc","CHN") = 141074.015625 ;
evos("Capital","a_FoodProc","JPN") = 48753.15625 ;
evos("Capital","a_FoodProc","IND") = 16927.00390625 ;
evos("Capital","a_FoodProc","SSA") = 40608.98828125 ;
evos("Capital","a_FoodProc","ROW") = 364776.78125 ;
evos("Capital","a_Energy","USA") = 261697.203125 ;
evos("Capital","a_Energy","EU_28") = 205650.015625 ;
evos("Capital","a_Energy","CHN") = 147509.609375 ;
evos("Capital","a_Energy","JPN") = 27218.923828125 ;
evos("Capital","a_Energy","IND") = 56608.69140625 ;
evos("Capital","a_Energy","SSA") = 96330.484375 ;
evos("Capital","a_Energy","ROW") = 1225588.25 ;
evos("Capital","a_Textiles","USA") = 18037.7109375 ;
evos("Capital","a_Textiles","EU_28") = 51269.21875 ;
evos("Capital","a_Textiles","CHN") = 97969.8359375 ;
evos("Capital","a_Textiles","JPN") = 1460.90478515625 ;
evos("Capital","a_Textiles","IND") = 17164.744140625 ;
evos("Capital","a_Textiles","SSA") = 6625.939453125 ;
evos("Capital","a_Textiles","ROW") = 122099.9375 ;
evos("Capital","a_Chem","USA") = 158868.53125 ;
evos("Capital","a_Chem","EU_28") = 267965.09375 ;
evos("Capital","a_Chem","CHN") = 216145.421875 ;
evos("Capital","a_Chem","JPN") = 48589.7109375 ;
evos("Capital","a_Chem","IND") = 22438.212890625 ;
evos("Capital","a_Chem","SSA") = 10369.5693359375 ;
evos("Capital","a_Chem","ROW") = 299251.09375 ;
evos("Capital","a_Manuf","USA") = 331408.46875 ;
evos("Capital","a_Manuf","EU_28") = 675536.125 ;
evos("Capital","a_Manuf","CHN") = 803228.5 ;
evos("Capital","a_Manuf","JPN") = 247396.78125 ;
evos("Capital","a_Manuf","IND") = 70153.6171875 ;
evos("Capital","a_Manuf","SSA") = 71964.8046875 ;
evos("Capital","a_Manuf","ROW") = 1138490 ;
evos("Capital","a_ForestFish","USA") = 8142.86572265625 ;
evos("Capital","a_ForestFish","EU_28") = 18425.578125 ;
evos("Capital","a_ForestFish","CHN") = 39002.26171875 ;
evos("Capital","a_ForestFish","JPN") = 3907.69287109375 ;
evos("Capital","a_ForestFish","IND") = 15922.64453125 ;
evos("Capital","a_ForestFish","SSA") = 14248.0439453125 ;
evos("Capital","a_ForestFish","ROW") = 54478.93359375 ;
evos("Capital","a_Svces","USA") = 3014013.75 ;
evos("Capital","a_Svces","EU_28") = 5734136 ;
evos("Capital","a_Svces","CHN") = 2285451 ;
evos("Capital","a_Svces","JPN") = 1629447.125 ;
evos("Capital","a_Svces","IND") = 519232.3125 ;
evos("Capital","a_Svces","SSA") = 306601.34375 ;
evos("Capital","a_Svces","ROW") = 6187865.5 ;
evos("NatRes","a_Energy","USA") = 87550.109375 ;
evos("NatRes","a_Energy","EU_28") = 22345.07421875 ;
evos("NatRes","a_Energy","CHN") = 66583.6328125 ;
evos("NatRes","a_Energy","JPN") = 111.485473632812 ;
evos("NatRes","a_Energy","IND") = 14930.0322265625 ;
evos("NatRes","a_Energy","SSA") = 50030.66796875 ;
evos("NatRes","a_Energy","ROW") = 554544 ;
evos("NatRes","a_Manuf","USA") = 3286.13647460938 ;
evos("NatRes","a_Manuf","EU_28") = 6476.10498046875 ;
evos("NatRes","a_Manuf","CHN") = 20084.33984375 ;
evos("NatRes","a_Manuf","JPN") = 453.078247070312 ;
evos("NatRes","a_Manuf","IND") = 732.695190429688 ;
evos("NatRes","a_Manuf","SSA") = 3020.98706054688 ;
evos("NatRes","a_Manuf","ROW") = 31700.529296875 ;
evos("NatRes","a_ForestFish","USA") = 3219.55810546875 ;
evos("NatRes","a_ForestFish","EU_28") = 7782.79052734375 ;
evos("NatRes","a_ForestFish","CHN") = 39561.36328125 ;
evos("NatRes","a_ForestFish","JPN") = 2772.8798828125 ;
evos("NatRes","a_ForestFish","IND") = 7463.4990234375 ;
evos("NatRes","a_ForestFish","SSA") = 7789.64013671875 ;
evos("NatRes","a_ForestFish","ROW") = 35284.25390625 ;
parameter vdpb(*,*) ;
vdpb("c_Rice","USA") = 1363.25146484375 ;
vdpb("c_Rice","EU_28") = 1098.2275390625 ;
vdpb("c_Rice","CHN") = 147811.140625 ;
vdpb("c_Rice","JPN") = 12046.9423828125 ;
vdpb("c_Rice","IND") = 45789.54296875 ;
vdpb("c_Rice","SSA") = 29868.103515625 ;
vdpb("c_Rice","ROW") = 121431.734375 ;
vdpb("c_Crops","USA") = 32962.296875 ;
vdpb("c_Crops","EU_28") = 36241.76171875 ;
vdpb("c_Crops","CHN") = 59997.8203125 ;
vdpb("c_Crops","JPN") = 7629.57763671875 ;
vdpb("c_Crops","IND") = 47455.16796875 ;
vdpb("c_Crops","SSA") = 261278.0625 ;
vdpb("c_Crops","ROW") = 257613.296875 ;
vdpb("c_Livestock","USA") = 19479.083984375 ;
vdpb("c_Livestock","EU_28") = 17703.56640625 ;
vdpb("c_Livestock","CHN") = 119691.7265625 ;
vdpb("c_Livestock","JPN") = 3182.7802734375 ;
vdpb("c_Livestock","IND") = 60020.62109375 ;
vdpb("c_Livestock","SSA") = 21245.69140625 ;
vdpb("c_Livestock","ROW") = 130007.3515625 ;
vdpb("c_FoodProc","USA") = 545610.6875 ;
vdpb("c_FoodProc","EU_28") = 601827.1875 ;
vdpb("c_FoodProc","CHN") = 502751.46875 ;
vdpb("c_FoodProc","JPN") = 198891.046875 ;
vdpb("c_FoodProc","IND") = 133021 ;
vdpb("c_FoodProc","SSA") = 182730.046875 ;
vdpb("c_FoodProc","ROW") = 1315464.625 ;
vdpb("c_Energy","USA") = 344976.03125 ;
vdpb("c_Energy","EU_28") = 255656.390625 ;
vdpb("c_Energy","CHN") = 152238.53125 ;
vdpb("c_Energy","JPN") = 100151.078125 ;
vdpb("c_Energy","IND") = 93783.5234375 ;
vdpb("c_Energy","SSA") = 20000.779296875 ;
vdpb("c_Energy","ROW") = 533448.875 ;
vdpb("c_Textiles","USA") = 138210.75 ;
vdpb("c_Textiles","EU_28") = 80409.5859375 ;
vdpb("c_Textiles","CHN") = 198441.96875 ;
vdpb("c_Textiles","JPN") = 15519.115234375 ;
vdpb("c_Textiles","IND") = 70109.2421875 ;
vdpb("c_Textiles","SSA") = 34195.1171875 ;
vdpb("c_Textiles","ROW") = 296992.96875 ;
vdpb("c_Chem","USA") = 185331.125 ;
vdpb("c_Chem","EU_28") = 82022.1015625 ;
vdpb("c_Chem","CHN") = 102309.125 ;
vdpb("c_Chem","JPN") = 26836.12109375 ;
vdpb("c_Chem","IND") = 23296.02734375 ;
vdpb("c_Chem","SSA") = 16879.296875 ;
vdpb("c_Chem","ROW") = 221211.703125 ;
vdpb("c_Manuf","USA") = 515647.09375 ;
vdpb("c_Manuf","EU_28") = 329645.46875 ;
vdpb("c_Manuf","CHN") = 325716.09375 ;
vdpb("c_Manuf","JPN") = 111240.7265625 ;
vdpb("c_Manuf","IND") = 42722.90625 ;
vdpb("c_Manuf","SSA") = 38245.15625 ;
vdpb("c_Manuf","ROW") = 542275.6875 ;
vdpb("c_ForestFish","USA") = 6373.44140625 ;
vdpb("c_ForestFish","EU_28") = 14498.85546875 ;
vdpb("c_ForestFish","CHN") = 64731.90234375 ;
vdpb("c_ForestFish","JPN") = 3760.69677734375 ;
vdpb("c_ForestFish","IND") = 32974.6484375 ;
vdpb("c_ForestFish","SSA") = 31034.353515625 ;
vdpb("c_ForestFish","ROW") = 75240.9609375 ;
vdpb("c_Svces","USA") = 9169337 ;
vdpb("c_Svces","EU_28") = 6824322 ;
vdpb("c_Svces","CHN") = 1666014.125 ;
vdpb("c_Svces","JPN") = 2015613.25 ;
vdpb("c_Svces","IND") = 593901.1875 ;
vdpb("c_Svces","SSA") = 336891.5 ;
vdpb("c_Svces","ROW") = 7577991.5 ;
parameter vdpp(*,*) ;
vdpp("c_Rice","USA") = 1403.48486328125 ;
vdpp("c_Rice","EU_28") = 1216.38317871094 ;
vdpp("c_Rice","CHN") = 153886.265625 ;
vdpp("c_Rice","JPN") = 12046.9423828125 ;
vdpp("c_Rice","IND") = 38949.07421875 ;
vdpp("c_Rice","SSA") = 29879.939453125 ;
vdpp("c_Rice","ROW") = 125007.734375 ;
vdpp("c_Crops","USA") = 34536.1640625 ;
vdpp("c_Crops","EU_28") = 38924.171875 ;
vdpp("c_Crops","CHN") = 59997.8203125 ;
vdpp("c_Crops","JPN") = 7629.57763671875 ;
vdpp("c_Crops","IND") = 43613.26171875 ;
vdpp("c_Crops","SSA") = 262050.859375 ;
vdpp("c_Crops","ROW") = 260453.421875 ;
vdpp("c_Livestock","USA") = 19905.13671875 ;
vdpp("c_Livestock","EU_28") = 19100.236328125 ;
vdpp("c_Livestock","CHN") = 120292.0234375 ;
vdpp("c_Livestock","JPN") = 3182.7802734375 ;
vdpp("c_Livestock","IND") = 60354.26171875 ;
vdpp("c_Livestock","SSA") = 21579.998046875 ;
vdpp("c_Livestock","ROW") = 132526.796875 ;
vdpp("c_FoodProc","USA") = 599560.3125 ;
vdpp("c_FoodProc","EU_28") = 805473 ;
vdpp("c_FoodProc","CHN") = 574189.3125 ;
vdpp("c_FoodProc","JPN") = 198891.046875 ;
vdpp("c_FoodProc","IND") = 138778.828125 ;
vdpp("c_FoodProc","SSA") = 195515.09375 ;
vdpp("c_FoodProc","ROW") = 1497242.75 ;
vdpp("c_Energy","USA") = 386517.21875 ;
vdpp("c_Energy","EU_28") = 480323.6875 ;
vdpp("c_Energy","CHN") = 194549.015625 ;
vdpp("c_Energy","JPN") = 132612.171875 ;
vdpp("c_Energy","IND") = 121652.6171875 ;
vdpp("c_Energy","SSA") = 23446.884765625 ;
vdpp("c_Energy","ROW") = 665761.1875 ;
vdpp("c_Textiles","USA") = 151612.1875 ;
vdpp("c_Textiles","EU_28") = 107422.453125 ;
vdpp("c_Textiles","CHN") = 208734.546875 ;
vdpp("c_Textiles","JPN") = 15519.115234375 ;
vdpp("c_Textiles","IND") = 70902.96875 ;
vdpp("c_Textiles","SSA") = 36256.58203125 ;
vdpp("c_Textiles","ROW") = 318109.78125 ;
vdpp("c_Chem","USA") = 196687.59375 ;
vdpp("c_Chem","EU_28") = 104958.4765625 ;
vdpp("c_Chem","CHN") = 112428.65625 ;
vdpp("c_Chem","JPN") = 26836.12109375 ;
vdpp("c_Chem","IND") = 26620.716796875 ;
vdpp("c_Chem","SSA") = 18200.861328125 ;
vdpp("c_Chem","ROW") = 247760.015625 ;
vdpp("c_Manuf","USA") = 554608.25 ;
vdpp("c_Manuf","EU_28") = 406674.6875 ;
vdpp("c_Manuf","CHN") = 352681.15625 ;
vdpp("c_Manuf","JPN") = 111240.7265625 ;
vdpp("c_Manuf","IND") = 46797.953125 ;
vdpp("c_Manuf","SSA") = 40569.015625 ;
vdpp("c_Manuf","ROW") = 611769.5 ;
vdpp("c_ForestFish","USA") = 6563.94775390625 ;
vdpp("c_ForestFish","EU_28") = 15971.3994140625 ;
vdpp("c_ForestFish","CHN") = 64731.90625 ;
vdpp("c_ForestFish","JPN") = 3760.69677734375 ;
vdpp("c_ForestFish","IND") = 32653.38671875 ;
vdpp("c_ForestFish","SSA") = 32152.34375 ;
vdpp("c_ForestFish","ROW") = 76948.8046875 ;
vdpp("c_Svces","USA") = 9227999 ;
vdpp("c_Svces","EU_28") = 7085418.5 ;
vdpp("c_Svces","CHN") = 1942950 ;
vdpp("c_Svces","JPN") = 2015613.25 ;
vdpp("c_Svces","IND") = 603744.1875 ;
vdpp("c_Svces","SSA") = 346793.46875 ;
vdpp("c_Svces","ROW") = 7826186 ;
parameter vmpb(*,*) ;
vmpb("c_Rice","USA") = 720.724792480469 ;
vmpb("c_Rice","EU_28") = 1772.1796875 ;
vmpb("c_Rice","CHN") = 27.9557437896729 ;
vmpb("c_Rice","JPN") = 573.051818847656 ;
vmpb("c_Rice","IND") = 1.90641868114471 ;
vmpb("c_Rice","SSA") = 6694.52685546875 ;
vmpb("c_Rice","ROW") = 8651.2236328125 ;
vmpb("c_Crops","USA") = 14912.0869140625 ;
vmpb("c_Crops","EU_28") = 55127.01953125 ;
vmpb("c_Crops","CHN") = 30605.8359375 ;
vmpb("c_Crops","JPN") = 3787.55639648438 ;
vmpb("c_Crops","IND") = 4367.2373046875 ;
vmpb("c_Crops","SSA") = 5741.0576171875 ;
vmpb("c_Crops","ROW") = 60167.40625 ;
vmpb("c_Livestock","USA") = 1079.42456054688 ;
vmpb("c_Livestock","EU_28") = 2348.11157226562 ;
vmpb("c_Livestock","CHN") = 968.342956542969 ;
vmpb("c_Livestock","JPN") = 138.359359741211 ;
vmpb("c_Livestock","IND") = 297.272003173828 ;
vmpb("c_Livestock","SSA") = 423.850921630859 ;
vmpb("c_Livestock","ROW") = 6848.224609375 ;
vmpb("c_FoodProc","USA") = 55295.83984375 ;
vmpb("c_FoodProc","EU_28") = 218200.171875 ;
vmpb("c_FoodProc","CHN") = 15741 ;
vmpb("c_FoodProc","JPN") = 29722.796875 ;
vmpb("c_FoodProc","IND") = 12629.6015625 ;
vmpb("c_FoodProc","SSA") = 32886.62109375 ;
vmpb("c_FoodProc","ROW") = 245265.734375 ;
vmpb("c_Energy","USA") = 19580.837890625 ;
vmpb("c_Energy","EU_28") = 60620.2109375 ;
vmpb("c_Energy","CHN") = 3451.15747070312 ;
vmpb("c_Energy","JPN") = 8518.7919921875 ;
vmpb("c_Energy","IND") = 4629.2529296875 ;
vmpb("c_Energy","SSA") = 13960.890625 ;
vmpb("c_Energy","ROW") = 89164.765625 ;
vmpb("c_Textiles","USA") = 148479.734375 ;
vmpb("c_Textiles","EU_28") = 252137.078125 ;
vmpb("c_Textiles","CHN") = 7948.78759765625 ;
vmpb("c_Textiles","JPN") = 33180.0390625 ;
vmpb("c_Textiles","IND") = 4990.9970703125 ;
vmpb("c_Textiles","SSA") = 24540.501953125 ;
vmpb("c_Textiles","ROW") = 224206.5 ;
vmpb("c_Chem","USA") = 76205.2421875 ;
vmpb("c_Chem","EU_28") = 126604.828125 ;
vmpb("c_Chem","CHN") = 3983.70068359375 ;
vmpb("c_Chem","JPN") = 6812.69140625 ;
vmpb("c_Chem","IND") = 3283.630859375 ;
vmpb("c_Chem","SSA") = 19553.376953125 ;
vmpb("c_Chem","ROW") = 170826.34375 ;
vmpb("c_Manuf","USA") = 300993.15625 ;
vmpb("c_Manuf","EU_28") = 425121.15625 ;
vmpb("c_Manuf","CHN") = 18876.166015625 ;
vmpb("c_Manuf","JPN") = 39118.36328125 ;
vmpb("c_Manuf","IND") = 8500.626953125 ;
vmpb("c_Manuf","SSA") = 35356.3984375 ;
vmpb("c_Manuf","ROW") = 539643.3125 ;
vmpb("c_ForestFish","USA") = 419.133392333984 ;
vmpb("c_ForestFish","EU_28") = 7108.7099609375 ;
vmpb("c_ForestFish","CHN") = 570.046752929688 ;
vmpb("c_ForestFish","JPN") = 748.1923828125 ;
vmpb("c_ForestFish","IND") = 1333.93640136719 ;
vmpb("c_ForestFish","SSA") = 163.489486694336 ;
vmpb("c_ForestFish","ROW") = 4723.80712890625 ;
vmpb("c_Svces","USA") = 136569.890625 ;
vmpb("c_Svces","EU_28") = 199016.296875 ;
vmpb("c_Svces","CHN") = 31305.65625 ;
vmpb("c_Svces","JPN") = 39032.2109375 ;
vmpb("c_Svces","IND") = 10814.6669921875 ;
vmpb("c_Svces","SSA") = 20989.658203125 ;
vmpb("c_Svces","ROW") = 372069.125 ;
parameter vmpp(*,*) ;
vmpp("c_Rice","USA") = 742.736511230469 ;
vmpp("c_Rice","EU_28") = 2107.46801757812 ;
vmpp("c_Rice","CHN") = 35.3120231628418 ;
vmpp("c_Rice","JPN") = 607.978942871094 ;
vmpp("c_Rice","IND") = 1.90642046928406 ;
vmpp("c_Rice","SSA") = 7498.85595703125 ;
vmpp("c_Rice","ROW") = 7741.60009765625 ;
vmpp("c_Crops","USA") = 15908.7158203125 ;
vmpp("c_Crops","EU_28") = 60944.984375 ;
vmpp("c_Crops","CHN") = 44248.76171875 ;
vmpp("c_Crops","JPN") = 4025.13818359375 ;
vmpp("c_Crops","IND") = 4367.2431640625 ;
vmpp("c_Crops","SSA") = 5977.84228515625 ;
vmpp("c_Crops","ROW") = 61589.78515625 ;
vmpp("c_Livestock","USA") = 1121.83337402344 ;
vmpp("c_Livestock","EU_28") = 2787.27807617188 ;
vmpp("c_Livestock","CHN") = 1359.98510742188 ;
vmpp("c_Livestock","JPN") = 148.094818115234 ;
vmpp("c_Livestock","IND") = 297.271881103516 ;
vmpp("c_Livestock","SSA") = 459.085113525391 ;
vmpp("c_Livestock","ROW") = 7055.57568359375 ;
vmpp("c_FoodProc","USA") = 58807.1640625 ;
vmpp("c_FoodProc","EU_28") = 295192.46875 ;
vmpp("c_FoodProc","CHN") = 19955.7734375 ;
vmpp("c_FoodProc","JPN") = 37347.8203125 ;
vmpp("c_FoodProc","IND") = 12629.599609375 ;
vmpp("c_FoodProc","SSA") = 36164.4375 ;
vmpp("c_FoodProc","ROW") = 278951 ;
vmpp("c_Energy","USA") = 23167.052734375 ;
vmpp("c_Energy","EU_28") = 122555.7421875 ;
vmpp("c_Energy","CHN") = 5257.80126953125 ;
vmpp("c_Energy","JPN") = 12832.220703125 ;
vmpp("c_Energy","IND") = 4631.37646484375 ;
vmpp("c_Energy","SSA") = 14541.5712890625 ;
vmpp("c_Energy","ROW") = 116189.40625 ;
vmpp("c_Textiles","USA") = 163069.640625 ;
vmpp("c_Textiles","EU_28") = 348946.28125 ;
vmpp("c_Textiles","CHN") = 10185.615234375 ;
vmpp("c_Textiles","JPN") = 35044.8203125 ;
vmpp("c_Textiles","IND") = 4990.998046875 ;
vmpp("c_Textiles","SSA") = 28099.82421875 ;
vmpp("c_Textiles","ROW") = 249639.328125 ;
vmpp("c_Chem","USA") = 80951.1875 ;
vmpp("c_Chem","EU_28") = 162351.6875 ;
vmpp("c_Chem","CHN") = 5425.04052734375 ;
vmpp("c_Chem","JPN") = 7460.388671875 ;
vmpp("c_Chem","IND") = 3283.08618164062 ;
vmpp("c_Chem","SSA") = 20888.447265625 ;
vmpp("c_Chem","ROW") = 189248.78125 ;
vmpp("c_Manuf","USA") = 324410.21875 ;
vmpp("c_Manuf","EU_28") = 535062.8125 ;
vmpp("c_Manuf","CHN") = 27583.271484375 ;
vmpp("c_Manuf","JPN") = 41718.71875 ;
vmpp("c_Manuf","IND") = 8511.96484375 ;
vmpp("c_Manuf","SSA") = 38907.90234375 ;
vmpp("c_Manuf","ROW") = 606667.4375 ;
vmpp("c_ForestFish","USA") = 433.628540039062 ;
vmpp("c_ForestFish","EU_28") = 8081.4296875 ;
vmpp("c_ForestFish","CHN") = 786.682006835938 ;
vmpp("c_ForestFish","JPN") = 823.378051757812 ;
vmpp("c_ForestFish","IND") = 1333.93640136719 ;
vmpp("c_ForestFish","SSA") = 173.376037597656 ;
vmpp("c_ForestFish","ROW") = 4862.35498046875 ;
vmpp("c_Svces","USA") = 136582.171875 ;
vmpp("c_Svces","EU_28") = 211741.296875 ;
vmpp("c_Svces","CHN") = 38285.640625 ;
vmpp("c_Svces","JPN") = 39042.03125 ;
vmpp("c_Svces","IND") = 10828.642578125 ;
vmpp("c_Svces","SSA") = 21142.09765625 ;
vmpp("c_Svces","ROW") = 382321.875 ;
parameter vdgb(*,*) ;
vdgb("c_Rice","USA") = 3.30776500701904 ;
vdgb("c_Rice","EU_28") = 6.97251129150391 ;
vdgb("c_Rice","CHN") = 1.80035328865051 ;
vdgb("c_Rice","JPN") = 1.15732598304749 ;
vdgb("c_Rice","IND") = 907.531860351562 ;
vdgb("c_Rice","SSA") = 2.27125358581543 ;
vdgb("c_Rice","ROW") = 181.263214111328 ;
vdgb("c_Crops","USA") = 14.8400249481201 ;
vdgb("c_Crops","EU_28") = 681.089233398438 ;
vdgb("c_Crops","CHN") = 24.6434326171875 ;
vdgb("c_Crops","JPN") = 3.91138672828674 ;
vdgb("c_Crops","IND") = 2106.02685546875 ;
vdgb("c_Crops","SSA") = 3.55242800712585 ;
vdgb("c_Crops","ROW") = 2062.48608398438 ;
vdgb("c_Livestock","USA") = 270.709838867188 ;
vdgb("c_Livestock","EU_28") = 532.849243164062 ;
vdgb("c_Livestock","CHN") = 145.039886474609 ;
vdgb("c_Livestock","JPN") = 69.1458969116211 ;
vdgb("c_Livestock","IND") = 731.587036132812 ;
vdgb("c_Livestock","SSA") = 9.33018207550049 ;
vdgb("c_Livestock","ROW") = 1707.56396484375 ;
vdgb("c_FoodProc","USA") = 15.1779346466064 ;
vdgb("c_FoodProc","EU_28") = 894.261779785156 ;
vdgb("c_FoodProc","CHN") = 8.22227382659912 ;
vdgb("c_FoodProc","JPN") = 1895.40502929688 ;
vdgb("c_FoodProc","IND") = 893.288940429688 ;
vdgb("c_FoodProc","SSA") = 23.3348922729492 ;
vdgb("c_FoodProc","ROW") = 6502.04931640625 ;
vdgb("c_Textiles","USA") = 48.7318153381348 ;
vdgb("c_Textiles","EU_28") = 145.086975097656 ;
vdgb("c_Textiles","CHN") = 26.319091796875 ;
vdgb("c_Textiles","JPN") = 17.6009540557861 ;
vdgb("c_Textiles","IND") = 2486.71264648438 ;
vdgb("c_Textiles","SSA") = 9.88898181915283 ;
vdgb("c_Textiles","ROW") = 2647.31079101562 ;
vdgb("c_Chem","USA") = 148.297790527344 ;
vdgb("c_Chem","EU_28") = 28106.9765625 ;
vdgb("c_Chem","CHN") = 79.1472930908203 ;
vdgb("c_Chem","JPN") = 93.4631729125977 ;
vdgb("c_Chem","IND") = 2460.35693359375 ;
vdgb("c_Chem","SSA") = 39.834659576416 ;
vdgb("c_Chem","ROW") = 11648.416015625 ;
vdgb("c_Manuf","USA") = 116.872169494629 ;
vdgb("c_Manuf","EU_28") = 11037.2138671875 ;
vdgb("c_Manuf","CHN") = 63.1034469604492 ;
vdgb("c_Manuf","JPN") = 60.7192764282227 ;
vdgb("c_Manuf","IND") = 5488.419921875 ;
vdgb("c_Manuf","SSA") = 72.5030136108398 ;
vdgb("c_Manuf","ROW") = 47097.640625 ;
vdgb("c_ForestFish","USA") = 0.827704548835754 ;
vdgb("c_ForestFish","EU_28") = 958.731994628906 ;
vdgb("c_ForestFish","CHN") = 0.448888719081879 ;
vdgb("c_ForestFish","JPN") = 0.297847062349319 ;
vdgb("c_ForestFish","IND") = 0.26441353559494 ;
vdgb("c_ForestFish","SSA") = 4.72806787490845 ;
vdgb("c_ForestFish","ROW") = 755.832153320312 ;
vdgb("c_Svces","USA") = 2573501 ;
vdgb("c_Svces","EU_28") = 3830847 ;
vdgb("c_Svces","CHN") = 1371660.125 ;
vdgb("c_Svces","JPN") = 913742.3125 ;
vdgb("c_Svces","IND") = 206712.515625 ;
vdgb("c_Svces","SSA") = 222227.375 ;
vdgb("c_Svces","ROW") = 3704454 ;
parameter vdgp(*,*) ;
vdgp("c_Rice","USA") = 3.30776500701904 ;
vdgp("c_Rice","EU_28") = 7.0062084197998 ;
vdgp("c_Rice","CHN") = 1.80035328865051 ;
vdgp("c_Rice","JPN") = 1.15732598304749 ;
vdgp("c_Rice","IND") = 771.95849609375 ;
vdgp("c_Rice","SSA") = 2.31587600708008 ;
vdgp("c_Rice","ROW") = 186.216461181641 ;
vdgp("c_Crops","USA") = 14.8400249481201 ;
vdgp("c_Crops","EU_28") = 680.658508300781 ;
vdgp("c_Crops","CHN") = 24.6434326171875 ;
vdgp("c_Crops","JPN") = 3.91138672828674 ;
vdgp("c_Crops","IND") = 1640.35913085938 ;
vdgp("c_Crops","SSA") = 3.72729516029358 ;
vdgp("c_Crops","ROW") = 2067.02734375 ;
vdgp("c_Livestock","USA") = 270.709838867188 ;
vdgp("c_Livestock","EU_28") = 532.412048339844 ;
vdgp("c_Livestock","CHN") = 145.039886474609 ;
vdgp("c_Livestock","JPN") = 69.1458969116211 ;
vdgp("c_Livestock","IND") = 735.078796386719 ;
vdgp("c_Livestock","SSA") = 9.38612461090088 ;
vdgp("c_Livestock","ROW") = 1711.791015625 ;
vdgp("c_FoodProc","USA") = 15.1779346466064 ;
vdgp("c_FoodProc","EU_28") = 988.583068847656 ;
vdgp("c_FoodProc","CHN") = 8.22227382659912 ;
vdgp("c_FoodProc","JPN") = 1895.40502929688 ;
vdgp("c_FoodProc","IND") = 899.015869140625 ;
vdgp("c_FoodProc","SSA") = 23.7735862731934 ;
vdgp("c_FoodProc","ROW") = 6601.0859375 ;
vdgp("c_Textiles","USA") = 48.7318153381348 ;
vdgp("c_Textiles","EU_28") = 165.940673828125 ;
vdgp("c_Textiles","CHN") = 26.319091796875 ;
vdgp("c_Textiles","JPN") = 17.6009540557861 ;
vdgp("c_Textiles","IND") = 2564.05029296875 ;
vdgp("c_Textiles","SSA") = 10.2270460128784 ;
vdgp("c_Textiles","ROW") = 2724.6474609375 ;
vdgp("c_Chem","USA") = 148.297790527344 ;
vdgp("c_Chem","EU_28") = 32895.171875 ;
vdgp("c_Chem","CHN") = 79.1472930908203 ;
vdgp("c_Chem","JPN") = 93.4631729125977 ;
vdgp("c_Chem","IND") = 2849.3134765625 ;
vdgp("c_Chem","SSA") = 40.4971084594727 ;
vdgp("c_Chem","ROW") = 11834.7578125 ;
vdgp("c_Manuf","USA") = 116.872169494629 ;
vdgp("c_Manuf","EU_28") = 11616.326171875 ;
vdgp("c_Manuf","CHN") = 63.1034469604492 ;
vdgp("c_Manuf","JPN") = 60.7192764282227 ;
vdgp("c_Manuf","IND") = 6088.7646484375 ;
vdgp("c_Manuf","SSA") = 74.0996856689453 ;
vdgp("c_Manuf","ROW") = 47311.58203125 ;
vdgp("c_ForestFish","USA") = 0.827704548835754 ;
vdgp("c_ForestFish","EU_28") = 958.669799804688 ;
vdgp("c_ForestFish","CHN") = 0.448888719081879 ;
vdgp("c_ForestFish","JPN") = 0.297847062349319 ;
vdgp("c_ForestFish","IND") = 0.264380306005478 ;
vdgp("c_ForestFish","SSA") = 4.74213457107544 ;
vdgp("c_ForestFish","ROW") = 755.54541015625 ;
vdgp("c_Svces","USA") = 2573501 ;
vdgp("c_Svces","EU_28") = 3833597.5 ;
vdgp("c_Svces","CHN") = 1378454.625 ;
vdgp("c_Svces","JPN") = 913742.3125 ;
vdgp("c_Svces","IND") = 211161.5625 ;
vdgp("c_Svces","SSA") = 222977.796875 ;
vdgp("c_Svces","ROW") = 3713879.75 ;
parameter vmgb(*,*) ;
vmgb("c_Rice","USA") = 0.00219044834375381 ;
vmgb("c_Rice","EU_28") = 1.25938522815704 ;
vmgb("c_Rice","CHN") = 0.00169350241776556 ;
vmgb("c_Rice","JPN") = 0.000800363312009722 ;
vmgb("c_Rice","IND") = 0.0779339671134949 ;
vmgb("c_Rice","SSA") = 1.29164373874664 ;
vmgb("c_Rice","ROW") = 51.4640922546387 ;
vmgb("c_Crops","USA") = 0.2583367228508 ;
vmgb("c_Crops","EU_28") = 1.43847095966339 ;
vmgb("c_Crops","CHN") = 0.156311988830566 ;
vmgb("c_Crops","JPN") = 0.100694172084332 ;
vmgb("c_Crops","IND") = 49.8161354064941 ;
vmgb("c_Crops","SSA") = 1.45738434791565 ;
vmgb("c_Crops","ROW") = 377.949859619141 ;
vmgb("c_Livestock","USA") = 0.221389800310135 ;
vmgb("c_Livestock","EU_28") = 0.15606814622879 ;
vmgb("c_Livestock","CHN") = 0.106924742460251 ;
vmgb("c_Livestock","JPN") = 0.0195056758821011 ;
vmgb("c_Livestock","IND") = 8.58692073822021 ;
vmgb("c_Livestock","SSA") = 1.45910310745239 ;
vmgb("c_Livestock","ROW") = 42.0191192626953 ;
vmgb("c_FoodProc","USA") = 2.21229147911072 ;
vmgb("c_FoodProc","EU_28") = 232.742645263672 ;
vmgb("c_FoodProc","CHN") = 0.633490741252899 ;
vmgb("c_FoodProc","JPN") = 292.709167480469 ;
vmgb("c_FoodProc","IND") = 8.94785404205322 ;
vmgb("c_FoodProc","SSA") = 15.9367218017578 ;
vmgb("c_FoodProc","ROW") = 3222.10375976562 ;
vmgb("c_Textiles","USA") = 22.8555927276611 ;
vmgb("c_Textiles","EU_28") = 269.871398925781 ;
vmgb("c_Textiles","CHN") = 12.7585535049438 ;
vmgb("c_Textiles","JPN") = 19.8708934783936 ;
vmgb("c_Textiles","IND") = 94.900016784668 ;
vmgb("c_Textiles","SSA") = 2.51897120475769 ;
vmgb("c_Textiles","ROW") = 2315.412109375 ;
vmgb("c_Chem","USA") = 182.199600219727 ;
vmgb("c_Chem","EU_28") = 66297.8515625 ;
vmgb("c_Chem","CHN") = 85.4465789794922 ;
vmgb("c_Chem","JPN") = 63.0410614013672 ;
vmgb("c_Chem","IND") = 378.734619140625 ;
vmgb("c_Chem","SSA") = 171.26188659668 ;
vmgb("c_Chem","ROW") = 8353.1015625 ;
vmgb("c_Manuf","USA") = 19.2680606842041 ;
vmgb("c_Manuf","EU_28") = 4529.310546875 ;
vmgb("c_Manuf","CHN") = 13.6595830917358 ;
vmgb("c_Manuf","JPN") = 14.4987888336182 ;
vmgb("c_Manuf","IND") = 2321.13842773438 ;
vmgb("c_Manuf","SSA") = 114.400321960449 ;
vmgb("c_Manuf","ROW") = 62307.734375 ;
vmgb("c_ForestFish","USA") = 0.000863353023305535 ;
vmgb("c_ForestFish","EU_28") = 3.24531269073486 ;
vmgb("c_ForestFish","CHN") = 0.00292309420183301 ;
vmgb("c_ForestFish","JPN") = 0.0041401176713407 ;
vmgb("c_ForestFish","IND") = 0.0131494207307696 ;
vmgb("c_ForestFish","SSA") = 0.0356763377785683 ;
vmgb("c_ForestFish","ROW") = 25.7391452789307 ;
vmgb("c_Svces","USA") = 93.2864379882812 ;
vmgb("c_Svces","EU_28") = 16579.259765625 ;
vmgb("c_Svces","CHN") = 21311.8203125 ;
vmgb("c_Svces","JPN") = 4010.65258789062 ;
vmgb("c_Svces","IND") = 4878.14599609375 ;
vmgb("c_Svces","SSA") = 8633.3837890625 ;
vmgb("c_Svces","ROW") = 45127.6015625 ;
parameter vmgp(*,*) ;
vmgp("c_Rice","USA") = 0.00219044834375381 ;
vmgp("c_Rice","EU_28") = 1.4984096288681 ;
vmgp("c_Rice","CHN") = 0.00169350241776556 ;
vmgp("c_Rice","JPN") = 0.000800363312009722 ;
vmgp("c_Rice","IND") = 0.0779339671134949 ;
vmgp("c_Rice","SSA") = 1.30642735958099 ;
vmgp("c_Rice","ROW") = 51.7260055541992 ;
vmgp("c_Crops","USA") = 0.2583367228508 ;
vmgp("c_Crops","EU_28") = 1.47955441474915 ;
vmgp("c_Crops","CHN") = 0.156311988830566 ;
vmgp("c_Crops","JPN") = 0.100694172084332 ;
vmgp("c_Crops","IND") = 49.8161354064941 ;
vmgp("c_Crops","SSA") = 1.4725604057312 ;
vmgp("c_Crops","ROW") = 379.621673583984 ;
vmgp("c_Livestock","USA") = 0.221389800310135 ;
vmgp("c_Livestock","EU_28") = 0.160525783896446 ;
vmgp("c_Livestock","CHN") = 0.106924742460251 ;
vmgp("c_Livestock","JPN") = 0.0195056758821011 ;
vmgp("c_Livestock","IND") = 8.58692073822021 ;
vmgp("c_Livestock","SSA") = 1.67469310760498 ;
vmgp("c_Livestock","ROW") = 42.4512634277344 ;
vmgp("c_FoodProc","USA") = 2.21229147911072 ;
vmgp("c_FoodProc","EU_28") = 257.027862548828 ;
vmgp("c_FoodProc","CHN") = 0.633490741252899 ;
vmgp("c_FoodProc","JPN") = 310.283752441406 ;
vmgp("c_FoodProc","IND") = 8.94785499572754 ;
vmgp("c_FoodProc","SSA") = 17.1461734771729 ;
vmgp("c_FoodProc","ROW") = 3223.76489257812 ;
vmgp("c_Textiles","USA") = 22.8555927276611 ;
vmgp("c_Textiles","EU_28") = 345.089172363281 ;
vmgp("c_Textiles","CHN") = 12.7585535049438 ;
vmgp("c_Textiles","JPN") = 19.8708934783936 ;
vmgp("c_Textiles","IND") = 94.9000244140625 ;
vmgp("c_Textiles","SSA") = 2.63358998298645 ;
vmgp("c_Textiles","ROW") = 2322.03002929688 ;
vmgp("c_Chem","USA") = 182.199600219727 ;
vmgp("c_Chem","EU_28") = 75306.9921875 ;
vmgp("c_Chem","CHN") = 85.4465789794922 ;
vmgp("c_Chem","JPN") = 65.0643997192383 ;
vmgp("c_Chem","IND") = 375.438720703125 ;
vmgp("c_Chem","SSA") = 176.381591796875 ;
vmgp("c_Chem","ROW") = 8526.1337890625 ;
vmgp("c_Manuf","USA") = 19.2680606842041 ;
vmgp("c_Manuf","EU_28") = 5137.8515625 ;
vmgp("c_Manuf","CHN") = 13.6595830917358 ;
vmgp("c_Manuf","JPN") = 15.1989870071411 ;
vmgp("c_Manuf","IND") = 2311.50952148438 ;
vmgp("c_Manuf","SSA") = 121.951927185059 ;
vmgp("c_Manuf","ROW") = 62018.38671875 ;
vmgp("c_ForestFish","USA") = 0.000863353023305535 ;
vmgp("c_ForestFish","EU_28") = 3.24826407432556 ;
vmgp("c_ForestFish","CHN") = 0.00292309420183301 ;
vmgp("c_ForestFish","JPN") = 0.0041401176713407 ;
vmgp("c_ForestFish","IND") = 0.0131494207307696 ;
vmgp("c_ForestFish","SSA") = 0.0386761836707592 ;
vmgp("c_ForestFish","ROW") = 26.2487201690674 ;
vmgp("c_Svces","USA") = 93.2864379882812 ;
vmgp("c_Svces","EU_28") = 16658.74609375 ;
vmgp("c_Svces","CHN") = 23520.27734375 ;
vmgp("c_Svces","JPN") = 4011.12866210938 ;
vmgp("c_Svces","IND") = 4870.53515625 ;
vmgp("c_Svces","SSA") = 9328.8486328125 ;
vmgp("c_Svces","ROW") = 45682.01171875 ;
parameter vdib(*,*) ;
vdib("c_Rice","USA") = 0.0826000794768333 ;
vdib("c_Rice","EU_28") = 6.4957275390625 ;
vdib("c_Rice","CHN") = 0.113660261034966 ;
vdib("c_Rice","JPN") = 0.017537672072649 ;
vdib("c_Rice","IND") = 0.0245412047952414 ;
vdib("c_Rice","SSA") = 0.824887096881866 ;
vdib("c_Rice","ROW") = 588.433898925781 ;
vdib("c_Crops","USA") = 155.415969848633 ;
vdib("c_Crops","EU_28") = 1655.71203613281 ;
vdib("c_Crops","CHN") = 121.848526000977 ;
vdib("c_Crops","JPN") = 150.224502563477 ;
vdib("c_Crops","IND") = 18.8740386962891 ;
vdib("c_Crops","SSA") = 165.164169311523 ;
vdib("c_Crops","ROW") = 18100.46875 ;
vdib("c_Livestock","USA") = 312.783996582031 ;
vdib("c_Livestock","EU_28") = 2017.64489746094 ;
vdib("c_Livestock","CHN") = 37836.69921875 ;
vdib("c_Livestock","JPN") = 662.922119140625 ;
vdib("c_Livestock","IND") = 420.621826171875 ;
vdib("c_Livestock","SSA") = 2981.49536132812 ;
vdib("c_Livestock","ROW") = 26277.1171875 ;
vdib("c_FoodProc","USA") = 25.8507022857666 ;
vdib("c_FoodProc","EU_28") = 72.8548049926758 ;
vdib("c_FoodProc","CHN") = 33.6832160949707 ;
vdib("c_FoodProc","JPN") = 7.13292598724365 ;
vdib("c_FoodProc","IND") = 5.06334018707275 ;
vdib("c_FoodProc","SSA") = 2119.41796875 ;
vdib("c_FoodProc","ROW") = 8996.7333984375 ;
vdib("c_Textiles","USA") = 5141.2158203125 ;
vdib("c_Textiles","EU_28") = 1186.30627441406 ;
vdib("c_Textiles","CHN") = 34.6647644042969 ;
vdib("c_Textiles","JPN") = 1054.93225097656 ;
vdib("c_Textiles","IND") = 1293.12463378906 ;
vdib("c_Textiles","SSA") = 261.419525146484 ;
vdib("c_Textiles","ROW") = 3610.53759765625 ;
vdib("c_Chem","USA") = 3221.42944335938 ;
vdib("c_Chem","EU_28") = 4920.3427734375 ;
vdib("c_Chem","CHN") = 142.028930664062 ;
vdib("c_Chem","JPN") = 31.1771965026855 ;
vdib("c_Chem","IND") = 8867.8486328125 ;
vdib("c_Chem","SSA") = 817.473388671875 ;
vdib("c_Chem","ROW") = 30649.322265625 ;
vdib("c_Manuf","USA") = 964768.9375 ;
vdib("c_Manuf","EU_28") = 500596.1875 ;
vdib("c_Manuf","CHN") = 1200792.5 ;
vdib("c_Manuf","JPN") = 250146.25 ;
vdib("c_Manuf","IND") = 170477.828125 ;
vdib("c_Manuf","SSA") = 53220.03125 ;
vdib("c_Manuf","ROW") = 665739.125 ;
vdib("c_ForestFish","USA") = 2.43577885627747 ;
vdib("c_ForestFish","EU_28") = 849.406677246094 ;
vdib("c_ForestFish","CHN") = 20.3460464477539 ;
vdib("c_ForestFish","JPN") = 0.687031090259552 ;
vdib("c_ForestFish","IND") = 0.497612595558167 ;
vdib("c_ForestFish","SSA") = 1607.83715820312 ;
vdib("c_ForestFish","ROW") = 3698.76538085938 ;
vdib("c_Svces","USA") = 2046067.375 ;
vdib("c_Svces","EU_28") = 2320778.25 ;
vdib("c_Svces","CHN") = 2807276.5 ;
vdib("c_Svces","JPN") = 622594.1875 ;
vdib("c_Svces","IND") = 390563.03125 ;
vdib("c_Svces","SSA") = 207192.125 ;
vdib("c_Svces","ROW") = 3723716.25 ;
parameter vdip(*,*) ;
vdip("c_Rice","USA") = 0.0826000794768333 ;
vdip("c_Rice","EU_28") = 6.43719816207886 ;
vdip("c_Rice","CHN") = 0.113660261034966 ;
vdip("c_Rice","JPN") = 0.017537672072649 ;
vdip("c_Rice","IND") = 0.0245412047952414 ;
vdip("c_Rice","SSA") = 0.824887096881866 ;
vdip("c_Rice","ROW") = 599.339721679688 ;
vdip("c_Crops","USA") = 155.415969848633 ;
vdip("c_Crops","EU_28") = 1591.17395019531 ;
vdip("c_Crops","CHN") = 121.848526000977 ;
vdip("c_Crops","JPN") = 150.224502563477 ;
vdip("c_Crops","IND") = 18.8740386962891 ;
vdip("c_Crops","SSA") = 152.155288696289 ;
vdip("c_Crops","ROW") = 18276.400390625 ;
vdip("c_Livestock","USA") = 312.783996582031 ;
vdip("c_Livestock","EU_28") = 1948.94091796875 ;
vdip("c_Livestock","CHN") = 37836.69921875 ;
vdip("c_Livestock","JPN") = 662.922119140625 ;
vdip("c_Livestock","IND") = 425.792083740234 ;
vdip("c_Livestock","SSA") = 2982.8876953125 ;
vdip("c_Livestock","ROW") = 27263.18359375 ;
vdip("c_FoodProc","USA") = 25.8507022857666 ;
vdip("c_FoodProc","EU_28") = 72.7954635620117 ;
vdip("c_FoodProc","CHN") = 33.6832160949707 ;
vdip("c_FoodProc","JPN") = 7.13292598724365 ;
vdip("c_FoodProc","IND") = 5.06334018707275 ;
vdip("c_FoodProc","SSA") = 2119.94848632812 ;
vdip("c_FoodProc","ROW") = 9076.71875 ;
vdip("c_Textiles","USA") = 5292.71240234375 ;
vdip("c_Textiles","EU_28") = 1244.22766113281 ;
vdip("c_Textiles","CHN") = 34.6647644042969 ;
vdip("c_Textiles","JPN") = 1054.93225097656 ;
vdip("c_Textiles","IND") = 1278.84973144531 ;
vdip("c_Textiles","SSA") = 281.035888671875 ;
vdip("c_Textiles","ROW") = 3746.53759765625 ;
vdip("c_Chem","USA") = 3239.92700195312 ;
vdip("c_Chem","EU_28") = 5253.5576171875 ;
vdip("c_Chem","CHN") = 142.028930664062 ;
vdip("c_Chem","JPN") = 31.1771965026855 ;
vdip("c_Chem","IND") = 9915.693359375 ;
vdip("c_Chem","SSA") = 885.483642578125 ;
vdip("c_Chem","ROW") = 30912.15234375 ;
vdip("c_Manuf","USA") = 980186.5 ;
vdip("c_Manuf","EU_28") = 518398.09375 ;
vdip("c_Manuf","CHN") = 1239947.125 ;
vdip("c_Manuf","JPN") = 250146.25 ;
vdip("c_Manuf","IND") = 186729.359375 ;
vdip("c_Manuf","SSA") = 57459.6953125 ;
vdip("c_Manuf","ROW") = 708710.5625 ;
vdip("c_ForestFish","USA") = 2.43577885627747 ;
vdip("c_ForestFish","EU_28") = 835.033630371094 ;
vdip("c_ForestFish","CHN") = 20.3460464477539 ;
vdip("c_ForestFish","JPN") = 0.687031090259552 ;
vdip("c_ForestFish","IND") = 0.497612595558167 ;
vdip("c_ForestFish","SSA") = 1607.83337402344 ;
vdip("c_ForestFish","ROW") = 3771.779296875 ;
vdip("c_Svces","USA") = 2047126.25 ;
vdip("c_Svces","EU_28") = 2500042.75 ;
vdip("c_Svces","CHN") = 2928893.5 ;
vdip("c_Svces","JPN") = 622594.1875 ;
vdip("c_Svces","IND") = 399509.71875 ;
vdip("c_Svces","SSA") = 209763.53125 ;
vdip("c_Svces","ROW") = 3845147.75 ;
parameter vmib(*,*) ;
vmib("c_Rice","USA") = 0.0770230069756508 ;
vmib("c_Rice","EU_28") = 3.01545834541321 ;
vmib("c_Rice","CHN") = 0.149563521146774 ;
vmib("c_Rice","JPN") = 0.0223039165139198 ;
vmib("c_Rice","IND") = 0.00742076011374593 ;
vmib("c_Rice","SSA") = 75.4627304077148 ;
vmib("c_Rice","ROW") = 206.15478515625 ;
vmib("c_Crops","USA") = 7.05399608612061 ;
vmib("c_Crops","EU_28") = 1769.46557617188 ;
vmib("c_Crops","CHN") = 40.8257598876953 ;
vmib("c_Crops","JPN") = 78.8478546142578 ;
vmib("c_Crops","IND") = 10.8029470443726 ;
vmib("c_Crops","SSA") = 22.9563026428223 ;
vmib("c_Crops","ROW") = 1971.05334472656 ;
vmib("c_Livestock","USA") = 28.2292423248291 ;
vmib("c_Livestock","EU_28") = 570.116638183594 ;
vmib("c_Livestock","CHN") = 1802.19250488281 ;
vmib("c_Livestock","JPN") = 316.611968994141 ;
vmib("c_Livestock","IND") = 38.730770111084 ;
vmib("c_Livestock","SSA") = 55.8019065856934 ;
vmib("c_Livestock","ROW") = 2605.10888671875 ;
vmib("c_FoodProc","USA") = 1.42193627357483 ;
vmib("c_FoodProc","EU_28") = 171.586517333984 ;
vmib("c_FoodProc","CHN") = 0.933027505874634 ;
vmib("c_FoodProc","JPN") = 0.285774767398834 ;
vmib("c_FoodProc","IND") = 0.848021388053894 ;
vmib("c_FoodProc","SSA") = 189.603469848633 ;
vmib("c_FoodProc","ROW") = 5651.6552734375 ;
vmib("c_Textiles","USA") = 536.534973144531 ;
vmib("c_Textiles","EU_28") = 1889.24230957031 ;
vmib("c_Textiles","CHN") = 9.82866668701172 ;
vmib("c_Textiles","JPN") = 1679.72937011719 ;
vmib("c_Textiles","IND") = 111.028686523438 ;
vmib("c_Textiles","SSA") = 286.276275634766 ;
vmib("c_Textiles","ROW") = 2336.0859375 ;
vmib("c_Chem","USA") = 821.972900390625 ;
vmib("c_Chem","EU_28") = 3374.99682617188 ;
vmib("c_Chem","CHN") = 33.2797775268555 ;
vmib("c_Chem","JPN") = 8.20944976806641 ;
vmib("c_Chem","IND") = 1325.06518554688 ;
vmib("c_Chem","SSA") = 834.867736816406 ;
vmib("c_Chem","ROW") = 26277.267578125 ;
vmib("c_Manuf","USA") = 348630.5 ;
vmib("c_Manuf","EU_28") = 535970.25 ;
vmib("c_Manuf","CHN") = 287430.28125 ;
vmib("c_Manuf","JPN") = 83576.140625 ;
vmib("c_Manuf","IND") = 57408.54296875 ;
vmib("c_Manuf","SSA") = 71874.5546875 ;
vmib("c_Manuf","ROW") = 965609.9375 ;
vmib("c_ForestFish","USA") = 0.0607082284986973 ;
vmib("c_ForestFish","EU_28") = 90.8808212280273 ;
vmib("c_ForestFish","CHN") = 1.43335497379303 ;
vmib("c_ForestFish","JPN") = 0.106399372220039 ;
vmib("c_ForestFish","IND") = 0.0517588928341866 ;
vmib("c_ForestFish","SSA") = 1.99539685249329 ;
vmib("c_ForestFish","ROW") = 371.177398681641 ;
vmib("c_Svces","USA") = 9748.8876953125 ;
vmib("c_Svces","EU_28") = 89180.8203125 ;
vmib("c_Svces","CHN") = 28731.619140625 ;
vmib("c_Svces","JPN") = 15670.7548828125 ;
vmib("c_Svces","IND") = 3198.55834960938 ;
vmib("c_Svces","SSA") = 9502.603515625 ;
vmib("c_Svces","ROW") = 81712.28125 ;
parameter vmip(*,*) ;
vmip("c_Rice","USA") = 0.0770230069756508 ;
vmip("c_Rice","EU_28") = 3.01545834541321 ;
vmip("c_Rice","CHN") = 0.149563521146774 ;
vmip("c_Rice","JPN") = 0.0223039165139198 ;
vmip("c_Rice","IND") = 0.00742076011374593 ;
vmip("c_Rice","SSA") = 87.5879821777344 ;
vmip("c_Rice","ROW") = 206.072113037109 ;
vmip("c_Crops","USA") = 7.05399608612061 ;
vmip("c_Crops","EU_28") = 1795.81921386719 ;
vmip("c_Crops","CHN") = 40.8257598876953 ;
vmip("c_Crops","JPN") = 84.0105590820312 ;
vmip("c_Crops","IND") = 10.8029470443726 ;
vmip("c_Crops","SSA") = 24.016809463501 ;
vmip("c_Crops","ROW") = 1983.55651855469 ;
vmip("c_Livestock","USA") = 28.2292423248291 ;
vmip("c_Livestock","EU_28") = 575.943664550781 ;
vmip("c_Livestock","CHN") = 1994.63427734375 ;
vmip("c_Livestock","JPN") = 333.620971679688 ;
vmip("c_Livestock","IND") = 38.7307929992676 ;
vmip("c_Livestock","SSA") = 56.51708984375 ;
vmip("c_Livestock","ROW") = 2634.17309570312 ;
vmip("c_FoodProc","USA") = 1.42193627357483 ;
vmip("c_FoodProc","EU_28") = 171.683151245117 ;
vmip("c_FoodProc","CHN") = 0.933027505874634 ;
vmip("c_FoodProc","JPN") = 0.285774767398834 ;
vmip("c_FoodProc","IND") = 0.848021388053894 ;
vmip("c_FoodProc","SSA") = 210.626602172852 ;
vmip("c_FoodProc","ROW") = 5652.30908203125 ;
vmip("c_Textiles","USA") = 551.862365722656 ;
vmip("c_Textiles","EU_28") = 1965.84606933594 ;
vmip("c_Textiles","CHN") = 9.82866668701172 ;
vmip("c_Textiles","JPN") = 1787.28686523438 ;
vmip("c_Textiles","IND") = 111.028747558594 ;
vmip("c_Textiles","SSA") = 354.644836425781 ;
vmip("c_Textiles","ROW") = 2387.7958984375 ;
vmip("c_Chem","USA") = 822.430053710938 ;
vmip("c_Chem","EU_28") = 3422.69555664062 ;
vmip("c_Chem","CHN") = 33.2797775268555 ;
vmip("c_Chem","JPN") = 8.20944976806641 ;
vmip("c_Chem","IND") = 1325.06481933594 ;
vmip("c_Chem","SSA") = 974.831787109375 ;
vmip("c_Chem","ROW") = 26399.685546875 ;
vmip("c_Manuf","USA") = 355227.84375 ;
vmip("c_Manuf","EU_28") = 564963.625 ;
vmip("c_Manuf","CHN") = 324007.96875 ;
vmip("c_Manuf","JPN") = 88976.859375 ;
vmip("c_Manuf","IND") = 57451.3359375 ;
vmip("c_Manuf","SSA") = 76674.84375 ;
vmip("c_Manuf","ROW") = 1006791.75 ;
vmip("c_ForestFish","USA") = 0.0607082284986973 ;
vmip("c_ForestFish","EU_28") = 91.9658737182617 ;
vmip("c_ForestFish","CHN") = 1.43335497379303 ;
vmip("c_ForestFish","JPN") = 0.106399372220039 ;
vmip("c_ForestFish","IND") = 0.0517588928341866 ;
vmip("c_ForestFish","SSA") = 1.99883389472961 ;
vmip("c_ForestFish","ROW") = 371.444183349609 ;
vmip("c_Svces","USA") = 9750.0234375 ;
vmip("c_Svces","EU_28") = 96032.9921875 ;
vmip("c_Svces","CHN") = 31899.203125 ;
vmip("c_Svces","JPN") = 15670.7578125 ;
vmip("c_Svces","IND") = 3199.15576171875 ;
vmip("c_Svces","SSA") = 9590.8720703125 ;
vmip("c_Svces","ROW") = 83283.7265625 ;
parameter vst(*,*) ;
vst("c_Svces","USA") = 33505.671875 ;
vst("c_Svces","EU_28") = 243248.96875 ;
vst("c_Svces","CHN") = 50928.82421875 ;
vst("c_Svces","JPN") = 53451.81640625 ;
vst("c_Svces","IND") = 14384.6396484375 ;
vst("c_Svces","SSA") = 3965.5029296875 ;
vst("c_Svces","ROW") = 220773.84375 ;
parameter vxsb(*,*,*) ;
vxsb("c_Rice","USA","USA") = 1.99999999495049E-6 ;
vxsb("c_Rice","USA","EU_28") = 35.4032516479492 ;
vxsb("c_Rice","USA","CHN") = 0.559990167617798 ;
vxsb("c_Rice","USA","JPN") = 235.823837280273 ;
vxsb("c_Rice","USA","IND") = 0.266169488430023 ;
vxsb("c_Rice","USA","SSA") = 47.7688941955566 ;
vxsb("c_Rice","USA","ROW") = 1607.85827636719 ;
vxsb("c_Rice","EU_28","USA") = 20.3826217651367 ;
vxsb("c_Rice","EU_28","EU_28") = 1398.19458007812 ;
vxsb("c_Rice","EU_28","CHN") = 0.665573418140411 ;
vxsb("c_Rice","EU_28","JPN") = 0.490437686443329 ;
vxsb("c_Rice","EU_28","IND") = 1.10840845108032 ;
vxsb("c_Rice","EU_28","SSA") = 7.08730316162109 ;
vxsb("c_Rice","EU_28","ROW") = 231.801818847656 ;
vxsb("c_Rice","CHN","USA") = 67.7572250366211 ;
vxsb("c_Rice","CHN","EU_28") = 158.602523803711 ;
vxsb("c_Rice","CHN","CHN") = 1.99999999495049E-6 ;
vxsb("c_Rice","CHN","JPN") = 26.4983367919922 ;
vxsb("c_Rice","CHN","IND") = 3.05946922302246 ;
vxsb("c_Rice","CHN","SSA") = 48.0688819885254 ;
vxsb("c_Rice","CHN","ROW") = 548.505676269531 ;
vxsb("c_Rice","JPN","USA") = 1.55756890773773 ;
vxsb("c_Rice","JPN","EU_28") = 3.64916586875916 ;
vxsb("c_Rice","JPN","CHN") = 2.10208296775818 ;
vxsb("c_Rice","JPN","JPN") = 1.99999999495049E-6 ;
vxsb("c_Rice","JPN","IND") = 0.0639483258128166 ;
vxsb("c_Rice","JPN","SSA") = 10.6540842056274 ;
vxsb("c_Rice","JPN","ROW") = 15.4965972900391 ;
vxsb("c_Rice","IND","USA") = 180.55549621582 ;
vxsb("c_Rice","IND","EU_28") = 425.998138427734 ;
vxsb("c_Rice","IND","CHN") = 13.8813219070435 ;
vxsb("c_Rice","IND","JPN") = 1.75714910030365 ;
vxsb("c_Rice","IND","IND") = 1.99999999495049E-6 ;
vxsb("c_Rice","IND","SSA") = 1919.67114257812 ;
vxsb("c_Rice","IND","ROW") = 5541.48974609375 ;
vxsb("c_Rice","SSA","USA") = 9.74685382843018 ;
vxsb("c_Rice","SSA","EU_28") = 28.9995250701904 ;
vxsb("c_Rice","SSA","CHN") = 6.79236793518066 ;
vxsb("c_Rice","SSA","JPN") = 2.13292217254639 ;
vxsb("c_Rice","SSA","IND") = 0.65057772397995 ;
vxsb("c_Rice","SSA","SSA") = 167.249588012695 ;
vxsb("c_Rice","SSA","ROW") = 30.9442939758301 ;
vxsb("c_Rice","ROW","USA") = 631.667236328125 ;
vxsb("c_Rice","ROW","EU_28") = 1119.98486328125 ;
vxsb("c_Rice","ROW","CHN") = 1243.07360839844 ;
vxsb("c_Rice","ROW","JPN") = 185.723526000977 ;
vxsb("c_Rice","ROW","IND") = 6.91865491867065 ;
vxsb("c_Rice","ROW","SSA") = 4306.0927734375 ;
vxsb("c_Rice","ROW","ROW") = 6000.34423828125 ;
vxsb("c_Crops","USA","USA") = 7.00000009601354E-6 ;
vxsb("c_Crops","USA","EU_28") = 6131.2568359375 ;
vxsb("c_Crops","USA","CHN") = 18936.751953125 ;
vxsb("c_Crops","USA","JPN") = 6215.5625 ;
vxsb("c_Crops","USA","IND") = 907.080505371094 ;
vxsb("c_Crops","USA","SSA") = 1183.78930664062 ;
vxsb("c_Crops","USA","ROW") = 35441.15234375 ;
vxsb("c_Crops","EU_28","USA") = 1008.96722412109 ;
vxsb("c_Crops","EU_28","EU_28") = 73195.171875 ;
vxsb("c_Crops","EU_28","CHN") = 993.117492675781 ;
vxsb("c_Crops","EU_28","JPN") = 283.162109375 ;
vxsb("c_Crops","EU_28","IND") = 100.089782714844 ;
vxsb("c_Crops","EU_28","SSA") = 1717.90954589844 ;
vxsb("c_Crops","EU_28","ROW") = 20840.400390625 ;
vxsb("c_Crops","CHN","USA") = 799.185791015625 ;
vxsb("c_Crops","CHN","EU_28") = 1501.42333984375 ;
vxsb("c_Crops","CHN","CHN") = 7.00000009601354E-6 ;
vxsb("c_Crops","CHN","JPN") = 1374.21228027344 ;
vxsb("c_Crops","CHN","IND") = 301.448852539062 ;
vxsb("c_Crops","CHN","SSA") = 113.102973937988 ;
vxsb("c_Crops","CHN","ROW") = 8351.33984375 ;
vxsb("c_Crops","JPN","USA") = 23.8570041656494 ;
vxsb("c_Crops","JPN","EU_28") = 33.1055755615234 ;
vxsb("c_Crops","JPN","CHN") = 102.451644897461 ;
vxsb("c_Crops","JPN","JPN") = 7.00000009601354E-6 ;
vxsb("c_Crops","JPN","IND") = 0.88839852809906 ;
vxsb("c_Crops","JPN","SSA") = 3.83661532402039 ;
vxsb("c_Crops","JPN","ROW") = 250.01725769043 ;
vxsb("c_Crops","IND","USA") = 776.761596679688 ;
vxsb("c_Crops","IND","EU_28") = 1405.24182128906 ;
vxsb("c_Crops","IND","CHN") = 1603.77905273438 ;
vxsb("c_Crops","IND","JPN") = 145.528945922852 ;
vxsb("c_Crops","IND","IND") = 7.00000009601354E-6 ;
vxsb("c_Crops","IND","SSA") = 196.165756225586 ;
vxsb("c_Crops","IND","ROW") = 7879.10693359375 ;
vxsb("c_Crops","SSA","USA") = 1537.66125488281 ;
vxsb("c_Crops","SSA","EU_28") = 8751.7314453125 ;
vxsb("c_Crops","SSA","CHN") = 1870.96411132812 ;
vxsb("c_Crops","SSA","JPN") = 609.816040039062 ;
vxsb("c_Crops","SSA","IND") = 1834.39111328125 ;
vxsb("c_Crops","SSA","SSA") = 2878.34252929688 ;
vxsb("c_Crops","SSA","ROW") = 8522.1748046875 ;
vxsb("c_Crops","ROW","USA") = 28941.943359375 ;
vxsb("c_Crops","ROW","EU_28") = 35290.86328125 ;
vxsb("c_Crops","ROW","CHN") = 36837.0390625 ;
vxsb("c_Crops","ROW","JPN") = 7578.2431640625 ;
vxsb("c_Crops","ROW","IND") = 3818.94018554688 ;
vxsb("c_Crops","ROW","SSA") = 3375.18334960938 ;
vxsb("c_Crops","ROW","ROW") = 77298.7265625 ;
vxsb("c_Livestock","USA","USA") = 3.99999998990097E-6 ;
vxsb("c_Livestock","USA","EU_28") = 567.825012207031 ;
vxsb("c_Livestock","USA","CHN") = 1697.65478515625 ;
vxsb("c_Livestock","USA","JPN") = 117.222587585449 ;
vxsb("c_Livestock","USA","IND") = 15.5298156738281 ;
vxsb("c_Livestock","USA","SSA") = 19.4221954345703 ;
vxsb("c_Livestock","USA","ROW") = 2568.13549804688 ;
vxsb("c_Livestock","EU_28","USA") = 582.306030273438 ;
vxsb("c_Livestock","EU_28","EU_28") = 17671.453125 ;
vxsb("c_Livestock","EU_28","CHN") = 2451.810546875 ;
vxsb("c_Livestock","EU_28","JPN") = 149.327026367188 ;
vxsb("c_Livestock","EU_28","IND") = 41.3814582824707 ;
vxsb("c_Livestock","EU_28","SSA") = 156.056762695312 ;
vxsb("c_Livestock","EU_28","ROW") = 3902.61157226562 ;
vxsb("c_Livestock","CHN","USA") = 501.384521484375 ;
vxsb("c_Livestock","CHN","EU_28") = 1578.56420898438 ;
vxsb("c_Livestock","CHN","CHN") = 3.99999998990097E-6 ;
vxsb("c_Livestock","CHN","JPN") = 533.85986328125 ;
vxsb("c_Livestock","CHN","IND") = 309.901519775391 ;
vxsb("c_Livestock","CHN","SSA") = 131.433715820312 ;
vxsb("c_Livestock","CHN","ROW") = 2715.81323242188 ;
vxsb("c_Livestock","JPN","USA") = 4.8692479133606 ;
vxsb("c_Livestock","JPN","EU_28") = 20.2068119049072 ;
vxsb("c_Livestock","JPN","CHN") = 33.5225791931152 ;
vxsb("c_Livestock","JPN","JPN") = 3.99999998990097E-6 ;
vxsb("c_Livestock","JPN","IND") = 0.0256169904023409 ;
vxsb("c_Livestock","JPN","SSA") = 0.283776074647903 ;
vxsb("c_Livestock","JPN","ROW") = 228.274353027344 ;
vxsb("c_Livestock","IND","USA") = 127.845085144043 ;
vxsb("c_Livestock","IND","EU_28") = 177.827026367188 ;
vxsb("c_Livestock","IND","CHN") = 36.309009552002 ;
vxsb("c_Livestock","IND","JPN") = 28.5225734710693 ;
vxsb("c_Livestock","IND","IND") = 3.99999998990097E-6 ;
vxsb("c_Livestock","IND","SSA") = 11.7402114868164 ;
vxsb("c_Livestock","IND","ROW") = 259.287475585938 ;
vxsb("c_Livestock","SSA","USA") = 43.6106262207031 ;
vxsb("c_Livestock","SSA","EU_28") = 292.431793212891 ;
vxsb("c_Livestock","SSA","CHN") = 367.182556152344 ;
vxsb("c_Livestock","SSA","JPN") = 17.0417499542236 ;
vxsb("c_Livestock","SSA","IND") = 30.264217376709 ;
vxsb("c_Livestock","SSA","SSA") = 384.398590087891 ;
vxsb("c_Livestock","SSA","ROW") = 1203.67517089844 ;
vxsb("c_Livestock","ROW","USA") = 4598.654296875 ;
vxsb("c_Livestock","ROW","EU_28") = 2945.82641601562 ;
vxsb("c_Livestock","ROW","CHN") = 4697.9384765625 ;
vxsb("c_Livestock","ROW","JPN") = 510.584167480469 ;
vxsb("c_Livestock","ROW","IND") = 354.375823974609 ;
vxsb("c_Livestock","ROW","SSA") = 137.155548095703 ;
vxsb("c_Livestock","ROW","ROW") = 7121.26904296875 ;
vxsb("c_FoodProc","USA","USA") = 7.00000009601354E-6 ;
vxsb("c_FoodProc","USA","EU_28") = 7365.70703125 ;
vxsb("c_FoodProc","USA","CHN") = 5688.5068359375 ;
vxsb("c_FoodProc","USA","JPN") = 7444.25390625 ;
vxsb("c_FoodProc","USA","IND") = 143.225326538086 ;
vxsb("c_FoodProc","USA","SSA") = 1184.80395507812 ;
vxsb("c_FoodProc","USA","ROW") = 56681.09765625 ;
vxsb("c_FoodProc","EU_28","USA") = 20273.1171875 ;
vxsb("c_FoodProc","EU_28","EU_28") = 295516.46875 ;
vxsb("c_FoodProc","EU_28","CHN") = 8301.0341796875 ;
vxsb("c_FoodProc","EU_28","JPN") = 6569.93798828125 ;
vxsb("c_FoodProc","EU_28","IND") = 529.427124023438 ;
vxsb("c_FoodProc","EU_28","SSA") = 10166.4169921875 ;
vxsb("c_FoodProc","EU_28","ROW") = 77763.390625 ;
vxsb("c_FoodProc","CHN","USA") = 5752.93798828125 ;
vxsb("c_FoodProc","CHN","EU_28") = 5917.23974609375 ;
vxsb("c_FoodProc","CHN","CHN") = 7.00000009601354E-6 ;
vxsb("c_FoodProc","CHN","JPN") = 7402.19091796875 ;
vxsb("c_FoodProc","CHN","IND") = 148.1416015625 ;
vxsb("c_FoodProc","CHN","SSA") = 1754.82348632812 ;
vxsb("c_FoodProc","CHN","ROW") = 21296.06640625 ;
vxsb("c_FoodProc","JPN","USA") = 715.268249511719 ;
vxsb("c_FoodProc","JPN","EU_28") = 277.42431640625 ;
vxsb("c_FoodProc","JPN","CHN") = 433.945892333984 ;
vxsb("c_FoodProc","JPN","JPN") = 7.00000009601354E-6 ;
vxsb("c_FoodProc","JPN","IND") = 6.06305885314941 ;
vxsb("c_FoodProc","JPN","SSA") = 28.7122669219971 ;
vxsb("c_FoodProc","JPN","ROW") = 2745.09887695312 ;
vxsb("c_FoodProc","IND","USA") = 3378.87133789062 ;
vxsb("c_FoodProc","IND","EU_28") = 2562.97680664062 ;
vxsb("c_FoodProc","IND","CHN") = 559.386840820312 ;
vxsb("c_FoodProc","IND","JPN") = 689.619445800781 ;
vxsb("c_FoodProc","IND","IND") = 7.00000009601354E-6 ;
vxsb("c_FoodProc","IND","SSA") = 1422.43933105469 ;
vxsb("c_FoodProc","IND","ROW") = 12428.6376953125 ;
vxsb("c_FoodProc","SSA","USA") = 849.245727539062 ;
vxsb("c_FoodProc","SSA","EU_28") = 7619.982421875 ;
vxsb("c_FoodProc","SSA","CHN") = 976.751159667969 ;
vxsb("c_FoodProc","SSA","JPN") = 346.174987792969 ;
vxsb("c_FoodProc","SSA","IND") = 56.7019844055176 ;
vxsb("c_FoodProc","SSA","SSA") = 7909.90966796875 ;
vxsb("c_FoodProc","SSA","ROW") = 2998.25610351562 ;
vxsb("c_FoodProc","ROW","USA") = 60241.66015625 ;
vxsb("c_FoodProc","ROW","EU_28") = 64294.21484375 ;
vxsb("c_FoodProc","ROW","CHN") = 29554.712890625 ;
vxsb("c_FoodProc","ROW","JPN") = 22645.0625 ;
vxsb("c_FoodProc","ROW","IND") = 11505.3046875 ;
vxsb("c_FoodProc","ROW","SSA") = 14118.19140625 ;
vxsb("c_FoodProc","ROW","ROW") = 186881.578125 ;
vxsb("c_Energy","USA","USA") = 6.00000021222513E-6 ;
vxsb("c_Energy","USA","EU_28") = 33117.82421875 ;
vxsb("c_Energy","USA","CHN") = 2875.66088867188 ;
vxsb("c_Energy","USA","JPN") = 4505.79296875 ;
vxsb("c_Energy","USA","IND") = 1342.35583496094 ;
vxsb("c_Energy","USA","SSA") = 4968.7900390625 ;
vxsb("c_Energy","USA","ROW") = 122996.5 ;
vxsb("c_Energy","EU_28","USA") = 11430.3583984375 ;
vxsb("c_Energy","EU_28","EU_28") = 153798.828125 ;
vxsb("c_Energy","EU_28","CHN") = 1222.89233398438 ;
vxsb("c_Energy","EU_28","JPN") = 253.191757202148 ;
vxsb("c_Energy","EU_28","IND") = 401.470581054688 ;
vxsb("c_Energy","EU_28","SSA") = 8409.677734375 ;
vxsb("c_Energy","EU_28","ROW") = 52759.9296875 ;
vxsb("c_Energy","CHN","USA") = 713.289184570312 ;
vxsb("c_Energy","CHN","EU_28") = 2409.93994140625 ;
vxsb("c_Energy","CHN","CHN") = 6.00000021222513E-6 ;
vxsb("c_Energy","CHN","JPN") = 1634.55261230469 ;
vxsb("c_Energy","CHN","IND") = 1134.96875 ;
vxsb("c_Energy","CHN","SSA") = 1362.63427734375 ;
vxsb("c_Energy","CHN","ROW") = 29417.544921875 ;
vxsb("c_Energy","JPN","USA") = 484.361145019531 ;
vxsb("c_Energy","JPN","EU_28") = 166.402740478516 ;
vxsb("c_Energy","JPN","CHN") = 1649.58459472656 ;
vxsb("c_Energy","JPN","JPN") = 6.00000021222513E-6 ;
vxsb("c_Energy","JPN","IND") = 188.171508789062 ;
vxsb("c_Energy","JPN","SSA") = 52.6216621398926 ;
vxsb("c_Energy","JPN","ROW") = 11182.2060546875 ;
vxsb("c_Energy","IND","USA") = 3760.65258789062 ;
vxsb("c_Energy","IND","EU_28") = 3464.48510742188 ;
vxsb("c_Energy","IND","CHN") = 426.717376708984 ;
vxsb("c_Energy","IND","JPN") = 2506.57202148438 ;
vxsb("c_Energy","IND","IND") = 6.00000021222513E-6 ;
vxsb("c_Energy","IND","SSA") = 6473.99658203125 ;
vxsb("c_Energy","IND","ROW") = 20740.169921875 ;
vxsb("c_Energy","SSA","USA") = 14750.0419921875 ;
vxsb("c_Energy","SSA","EU_28") = 58357.87890625 ;
vxsb("c_Energy","SSA","CHN") = 41665.89453125 ;
vxsb("c_Energy","SSA","JPN") = 5635.21923828125 ;
vxsb("c_Energy","SSA","IND") = 27790.693359375 ;
vxsb("c_Energy","SSA","SSA") = 17912.771484375 ;
vxsb("c_Energy","SSA","ROW") = 39403.796875 ;
vxsb("c_Energy","ROW","USA") = 298620.0625 ;
vxsb("c_Energy","ROW","EU_28") = 437786.3125 ;
vxsb("c_Energy","ROW","CHN") = 222130.84375 ;
vxsb("c_Energy","ROW","JPN") = 202040.046875 ;
vxsb("c_Energy","ROW","IND") = 137853.890625 ;
vxsb("c_Energy","ROW","SSA") = 21346.732421875 ;
vxsb("c_Energy","ROW","ROW") = 599801.875 ;
vxsb("c_Textiles","USA","USA") = 3.00000010611257E-6 ;
vxsb("c_Textiles","USA","EU_28") = 3331.2548828125 ;
vxsb("c_Textiles","USA","CHN") = 2026.54296875 ;
vxsb("c_Textiles","USA","JPN") = 717.283813476562 ;
vxsb("c_Textiles","USA","IND") = 212.62858581543 ;
vxsb("c_Textiles","USA","SSA") = 361.248931884766 ;
vxsb("c_Textiles","USA","ROW") = 17571.06640625 ;
vxsb("c_Textiles","EU_28","USA") = 10031.779296875 ;
vxsb("c_Textiles","EU_28","EU_28") = 176191.59375 ;
vxsb("c_Textiles","EU_28","CHN") = 6656.9921875 ;
vxsb("c_Textiles","EU_28","JPN") = 4261.14990234375 ;
vxsb("c_Textiles","EU_28","IND") = 631.554626464844 ;
vxsb("c_Textiles","EU_28","SSA") = 2618.07275390625 ;
vxsb("c_Textiles","EU_28","ROW") = 56084.8203125 ;
vxsb("c_Textiles","CHN","USA") = 71663.9609375 ;
vxsb("c_Textiles","CHN","EU_28") = 79235.8984375 ;
vxsb("c_Textiles","CHN","CHN") = 3.00000010611257E-6 ;
vxsb("c_Textiles","CHN","JPN") = 32857.1015625 ;
vxsb("c_Textiles","CHN","IND") = 4475.54833984375 ;
vxsb("c_Textiles","CHN","SSA") = 16911.0859375 ;
vxsb("c_Textiles","CHN","ROW") = 167000.40625 ;
vxsb("c_Textiles","JPN","USA") = 706.204284667969 ;
vxsb("c_Textiles","JPN","EU_28") = 900.813537597656 ;
vxsb("c_Textiles","JPN","CHN") = 4220.84765625 ;
vxsb("c_Textiles","JPN","JPN") = 3.00000010611257E-6 ;
vxsb("c_Textiles","JPN","IND") = 139.145980834961 ;
vxsb("c_Textiles","JPN","SSA") = 241.839126586914 ;
vxsb("c_Textiles","JPN","ROW") = 3669.03686523438 ;
vxsb("c_Textiles","IND","USA") = 7962.671875 ;
vxsb("c_Textiles","IND","EU_28") = 14154.8193359375 ;
vxsb("c_Textiles","IND","CHN") = 2621.84716796875 ;
vxsb("c_Textiles","IND","JPN") = 537.259948730469 ;
vxsb("c_Textiles","IND","IND") = 3.00000010611257E-6 ;
vxsb("c_Textiles","IND","SSA") = 2358.802734375 ;
vxsb("c_Textiles","IND","ROW") = 13590.12890625 ;
vxsb("c_Textiles","SSA","USA") = 1173.19067382812 ;
vxsb("c_Textiles","SSA","EU_28") = 1873.10717773438 ;
vxsb("c_Textiles","SSA","CHN") = 322.598449707031 ;
vxsb("c_Textiles","SSA","JPN") = 44.1374855041504 ;
vxsb("c_Textiles","SSA","IND") = 60.955322265625 ;
vxsb("c_Textiles","SSA","SSA") = 2315.02294921875 ;
vxsb("c_Textiles","SSA","ROW") = 805.22265625 ;
vxsb("c_Textiles","ROW","USA") = 65885.5546875 ;
vxsb("c_Textiles","ROW","EU_28") = 92818.828125 ;
vxsb("c_Textiles","ROW","CHN") = 22222.40234375 ;
vxsb("c_Textiles","ROW","JPN") = 11670.1494140625 ;
vxsb("c_Textiles","ROW","IND") = 2114.78442382812 ;
vxsb("c_Textiles","ROW","SSA") = 3002.46435546875 ;
vxsb("c_Textiles","ROW","ROW") = 84505.21875 ;
vxsb("c_Chem","USA","USA") = 3.00000010611257E-6 ;
vxsb("c_Chem","USA","EU_28") = 68939.9453125 ;
vxsb("c_Chem","USA","CHN") = 19056.326171875 ;
vxsb("c_Chem","USA","JPN") = 11966.7412109375 ;
vxsb("c_Chem","USA","IND") = 3802.88940429688 ;
vxsb("c_Chem","USA","SSA") = 2539.37866210938 ;
vxsb("c_Chem","USA","ROW") = 149838.671875 ;
vxsb("c_Chem","EU_28","USA") = 94182.5078125 ;
vxsb("c_Chem","EU_28","EU_28") = 618528.6875 ;
vxsb("c_Chem","EU_28","CHN") = 31234.814453125 ;
vxsb("c_Chem","EU_28","JPN") = 18757.642578125 ;
vxsb("c_Chem","EU_28","IND") = 7508.234375 ;
vxsb("c_Chem","EU_28","SSA") = 14434.638671875 ;
vxsb("c_Chem","EU_28","ROW") = 236547.078125 ;
vxsb("c_Chem","CHN","USA") = 30612.2109375 ;
vxsb("c_Chem","CHN","EU_28") = 28407.892578125 ;
vxsb("c_Chem","CHN","CHN") = 3.00000010611257E-6 ;
vxsb("c_Chem","CHN","JPN") = 13047.7421875 ;
vxsb("c_Chem","CHN","IND") = 13067.568359375 ;
vxsb("c_Chem","CHN","SSA") = 8656.5322265625 ;
vxsb("c_Chem","CHN","ROW") = 96800.3125 ;
vxsb("c_Chem","JPN","USA") = 12443.6748046875 ;
vxsb("c_Chem","JPN","EU_28") = 11612.966796875 ;
vxsb("c_Chem","JPN","CHN") = 30413.853515625 ;
vxsb("c_Chem","JPN","JPN") = 3.00000010611257E-6 ;
vxsb("c_Chem","JPN","IND") = 1572.80163574219 ;
vxsb("c_Chem","JPN","SSA") = 544.616271972656 ;
vxsb("c_Chem","JPN","ROW") = 50697.36328125 ;
vxsb("c_Chem","IND","USA") = 8334.513671875 ;
vxsb("c_Chem","IND","EU_28") = 7887.13427734375 ;
vxsb("c_Chem","IND","CHN") = 1952.02807617188 ;
vxsb("c_Chem","IND","JPN") = 957.295349121094 ;
vxsb("c_Chem","IND","IND") = 3.00000010611257E-6 ;
vxsb("c_Chem","IND","SSA") = 4754.02294921875 ;
vxsb("c_Chem","IND","ROW") = 18641.333984375 ;
vxsb("c_Chem","SSA","USA") = 1183.40197753906 ;
vxsb("c_Chem","SSA","EU_28") = 2912.95092773438 ;
vxsb("c_Chem","SSA","CHN") = 540.794372558594 ;
vxsb("c_Chem","SSA","JPN") = 219.264663696289 ;
vxsb("c_Chem","SSA","IND") = 411.796600341797 ;
vxsb("c_Chem","SSA","SSA") = 7434.32177734375 ;
vxsb("c_Chem","SSA","ROW") = 2267.02026367188 ;
vxsb("c_Chem","ROW","USA") = 100202.8359375 ;
vxsb("c_Chem","ROW","EU_28") = 127274.3125 ;
vxsb("c_Chem","ROW","CHN") = 126144.421875 ;
vxsb("c_Chem","ROW","JPN") = 25626.00390625 ;
vxsb("c_Chem","ROW","IND") = 24167.0859375 ;
vxsb("c_Chem","ROW","SSA") = 11858.1630859375 ;
vxsb("c_Chem","ROW","ROW") = 259944.59375 ;
vxsb("c_Manuf","USA","USA") = 1.29999998534913E-5 ;
vxsb("c_Manuf","USA","EU_28") = 137896.8125 ;
vxsb("c_Manuf","USA","CHN") = 92600.984375 ;
vxsb("c_Manuf","USA","JPN") = 28092.26171875 ;
vxsb("c_Manuf","USA","IND") = 11598.986328125 ;
vxsb("c_Manuf","USA","SSA") = 11066.41015625 ;
vxsb("c_Manuf","USA","ROW") = 556282.6875 ;
vxsb("c_Manuf","EU_28","USA") = 220210.046875 ;
vxsb("c_Manuf","EU_28","EU_28") = 1837136.875 ;
vxsb("c_Manuf","EU_28","CHN") = 189036.796875 ;
vxsb("c_Manuf","EU_28","JPN") = 38630.05078125 ;
vxsb("c_Manuf","EU_28","IND") = 41781.94921875 ;
vxsb("c_Manuf","EU_28","SSA") = 52898.06640625 ;
vxsb("c_Manuf","EU_28","ROW") = 802255.0625 ;
vxsb("c_Manuf","CHN","USA") = 320760.65625 ;
vxsb("c_Manuf","CHN","EU_28") = 292617.96875 ;
vxsb("c_Manuf","CHN","CHN") = 1.29999998534913E-5 ;
vxsb("c_Manuf","CHN","JPN") = 126610.546875 ;
vxsb("c_Manuf","CHN","IND") = 46862.2109375 ;
vxsb("c_Manuf","CHN","SSA") = 51441.19921875 ;
vxsb("c_Manuf","CHN","ROW") = 768818.25 ;
vxsb("c_Manuf","JPN","USA") = 109092.359375 ;
vxsb("c_Manuf","JPN","EU_28") = 66619.9765625 ;
vxsb("c_Manuf","JPN","CHN") = 175118.5 ;
vxsb("c_Manuf","JPN","JPN") = 1.29999998534913E-5 ;
vxsb("c_Manuf","JPN","IND") = 7366.36962890625 ;
vxsb("c_Manuf","JPN","SSA") = 7721.5791015625 ;
vxsb("c_Manuf","JPN","ROW") = 273286.875 ;
vxsb("c_Manuf","IND","USA") = 13202.494140625 ;
vxsb("c_Manuf","IND","EU_28") = 20631.2421875 ;
vxsb("c_Manuf","IND","CHN") = 6945.32666015625 ;
vxsb("c_Manuf","IND","JPN") = 1585.93249511719 ;
vxsb("c_Manuf","IND","IND") = 1.29999998534913E-5 ;
vxsb("c_Manuf","IND","SSA") = 8990.458984375 ;
vxsb("c_Manuf","IND","ROW") = 61987.19140625 ;
vxsb("c_Manuf","SSA","USA") = 6863.59033203125 ;
vxsb("c_Manuf","SSA","EU_28") = 27102.748046875 ;
vxsb("c_Manuf","SSA","CHN") = 23047.634765625 ;
vxsb("c_Manuf","SSA","JPN") = 5534.93798828125 ;
vxsb("c_Manuf","SSA","IND") = 7681.3544921875 ;
vxsb("c_Manuf","SSA","SSA") = 24510.521484375 ;
vxsb("c_Manuf","SSA","ROW") = 40457.7265625 ;
vxsb("c_Manuf","ROW","USA") = 581713.6875 ;
vxsb("c_Manuf","ROW","EU_28") = 411814.9375 ;
vxsb("c_Manuf","ROW","CHN") = 559546.4375 ;
vxsb("c_Manuf","ROW","JPN") = 129080.453125 ;
vxsb("c_Manuf","ROW","IND") = 83896.0859375 ;
vxsb("c_Manuf","ROW","SSA") = 33268.3359375 ;
vxsb("c_Manuf","ROW","ROW") = 987731.125 ;
vxsb("c_ForestFish","USA","USA") = 1.99999999495049E-6 ;
vxsb("c_ForestFish","USA","EU_28") = 342.940368652344 ;
vxsb("c_ForestFish","USA","CHN") = 1532.78833007812 ;
vxsb("c_ForestFish","USA","JPN") = 510.432586669922 ;
vxsb("c_ForestFish","USA","IND") = 47.8997650146484 ;
vxsb("c_ForestFish","USA","SSA") = 14.4448642730713 ;
vxsb("c_ForestFish","USA","ROW") = 1582.52746582031 ;
vxsb("c_ForestFish","EU_28","USA") = 242.410415649414 ;
vxsb("c_ForestFish","EU_28","EU_28") = 10824.978515625 ;
vxsb("c_ForestFish","EU_28","CHN") = 565.02587890625 ;
vxsb("c_ForestFish","EU_28","JPN") = 87.6722717285156 ;
vxsb("c_ForestFish","EU_28","IND") = 46.5164756774902 ;
vxsb("c_ForestFish","EU_28","SSA") = 28.9052219390869 ;
vxsb("c_ForestFish","EU_28","ROW") = 1033.74145507812 ;
vxsb("c_ForestFish","CHN","USA") = 97.8428344726562 ;
vxsb("c_ForestFish","CHN","EU_28") = 222.660018920898 ;
vxsb("c_ForestFish","CHN","CHN") = 1.99999999495049E-6 ;
vxsb("c_ForestFish","CHN","JPN") = 447.470947265625 ;
vxsb("c_ForestFish","CHN","IND") = 29.019681930542 ;
vxsb("c_ForestFish","CHN","SSA") = 10.4517946243286 ;
vxsb("c_ForestFish","CHN","ROW") = 1154.2314453125 ;
vxsb("c_ForestFish","JPN","USA") = 126.547515869141 ;
vxsb("c_ForestFish","JPN","EU_28") = 45.5482559204102 ;
vxsb("c_ForestFish","JPN","CHN") = 168.481460571289 ;
vxsb("c_ForestFish","JPN","JPN") = 1.99999999495049E-6 ;
vxsb("c_ForestFish","JPN","IND") = 4.97509479522705 ;
vxsb("c_ForestFish","JPN","SSA") = 0.342789173126221 ;
vxsb("c_ForestFish","JPN","ROW") = 515.38623046875 ;
vxsb("c_ForestFish","IND","USA") = 66.9348068237305 ;
vxsb("c_ForestFish","IND","EU_28") = 282.161254882812 ;
vxsb("c_ForestFish","IND","CHN") = 59.0119781494141 ;
vxsb("c_ForestFish","IND","JPN") = 10.3225250244141 ;
vxsb("c_ForestFish","IND","IND") = 1.99999999495049E-6 ;
vxsb("c_ForestFish","IND","SSA") = 7.48747110366821 ;
vxsb("c_ForestFish","IND","ROW") = 357.403594970703 ;
vxsb("c_ForestFish","SSA","USA") = 85.6828918457031 ;
vxsb("c_ForestFish","SSA","EU_28") = 497.714569091797 ;
vxsb("c_ForestFish","SSA","CHN") = 1626.59826660156 ;
vxsb("c_ForestFish","SSA","JPN") = 30.0324287414551 ;
vxsb("c_ForestFish","SSA","IND") = 147.948348999023 ;
vxsb("c_ForestFish","SSA","SSA") = 101.715484619141 ;
vxsb("c_ForestFish","SSA","ROW") = 464.697845458984 ;
vxsb("c_ForestFish","ROW","USA") = 2292.64794921875 ;
vxsb("c_ForestFish","ROW","EU_28") = 6082.26025390625 ;
vxsb("c_ForestFish","ROW","CHN") = 8238.6328125 ;
vxsb("c_ForestFish","ROW","JPN") = 1929.888671875 ;
vxsb("c_ForestFish","ROW","IND") = 1991.20678710938 ;
vxsb("c_ForestFish","ROW","SSA") = 102.867431640625 ;
vxsb("c_ForestFish","ROW","ROW") = 6109.22412109375 ;
vxsb("c_Svces","USA","USA") = 1.80000006366754E-5 ;
vxsb("c_Svces","USA","EU_28") = 220246.625 ;
vxsb("c_Svces","USA","CHN") = 37329.23828125 ;
vxsb("c_Svces","USA","JPN") = 28677.2265625 ;
vxsb("c_Svces","USA","IND") = 8458.7158203125 ;
vxsb("c_Svces","USA","SSA") = 14790.28125 ;
vxsb("c_Svces","USA","ROW") = 201464.109375 ;
vxsb("c_Svces","EU_28","USA") = 177800.328125 ;
vxsb("c_Svces","EU_28","EU_28") = 725869.1875 ;
vxsb("c_Svces","EU_28","CHN") = 109730.6484375 ;
vxsb("c_Svces","EU_28","JPN") = 50012.36328125 ;
vxsb("c_Svces","EU_28","IND") = 21207.52734375 ;
vxsb("c_Svces","EU_28","SSA") = 37762.453125 ;
vxsb("c_Svces","EU_28","ROW") = 485420.25 ;
vxsb("c_Svces","CHN","USA") = 18553.939453125 ;
vxsb("c_Svces","CHN","EU_28") = 56274.5625 ;
vxsb("c_Svces","CHN","CHN") = 1.80000006366754E-5 ;
vxsb("c_Svces","CHN","JPN") = 8624.1650390625 ;
vxsb("c_Svces","CHN","IND") = 1598.65637207031 ;
vxsb("c_Svces","CHN","SSA") = 3953.73559570312 ;
vxsb("c_Svces","CHN","ROW") = 57943.45703125 ;
vxsb("c_Svces","JPN","USA") = 11268.4990234375 ;
vxsb("c_Svces","JPN","EU_28") = 29512.2109375 ;
vxsb("c_Svces","JPN","CHN") = 13282.0068359375 ;
vxsb("c_Svces","JPN","JPN") = 1.80000006366754E-5 ;
vxsb("c_Svces","JPN","IND") = 851.380126953125 ;
vxsb("c_Svces","JPN","SSA") = 2480.17553710938 ;
vxsb("c_Svces","JPN","ROW") = 32489.724609375 ;
vxsb("c_Svces","IND","USA") = 17842.03125 ;
vxsb("c_Svces","IND","EU_28") = 51619.51171875 ;
vxsb("c_Svces","IND","CHN") = 10841.4287109375 ;
vxsb("c_Svces","IND","JPN") = 3488.10791015625 ;
vxsb("c_Svces","IND","IND") = 1.80000006366754E-5 ;
vxsb("c_Svces","IND","SSA") = 3180.22045898438 ;
vxsb("c_Svces","IND","ROW") = 40507.91796875 ;
vxsb("c_Svces","SSA","USA") = 6320.0078125 ;
vxsb("c_Svces","SSA","EU_28") = 14414.2568359375 ;
vxsb("c_Svces","SSA","CHN") = 4071.11987304688 ;
vxsb("c_Svces","SSA","JPN") = 1341.14208984375 ;
vxsb("c_Svces","SSA","IND") = 447.081481933594 ;
vxsb("c_Svces","SSA","SSA") = 857.256652832031 ;
vxsb("c_Svces","SSA","ROW") = 14414.876953125 ;
vxsb("c_Svces","ROW","USA") = 171300.171875 ;
vxsb("c_Svces","ROW","EU_28") = 431258.34375 ;
vxsb("c_Svces","ROW","CHN") = 125248.3828125 ;
vxsb("c_Svces","ROW","JPN") = 49314.359375 ;
vxsb("c_Svces","ROW","IND") = 16684.8671875 ;
vxsb("c_Svces","ROW","SSA") = 26161.716796875 ;
vxsb("c_Svces","ROW","ROW") = 369804.96875 ;
parameter vfob(*,*,*) ;
vfob("c_Rice","USA","USA") = 1.99999999495049E-6 ;
vfob("c_Rice","USA","EU_28") = 35.4032516479492 ;
vfob("c_Rice","USA","CHN") = 0.559990167617798 ;
vfob("c_Rice","USA","JPN") = 235.823837280273 ;
vfob("c_Rice","USA","IND") = 0.266169488430023 ;
vfob("c_Rice","USA","SSA") = 47.7688941955566 ;
vfob("c_Rice","USA","ROW") = 1607.85827636719 ;
vfob("c_Rice","EU_28","USA") = 20.3826217651367 ;
vfob("c_Rice","EU_28","EU_28") = 1398.19458007812 ;
vfob("c_Rice","EU_28","CHN") = 0.665573418140411 ;
vfob("c_Rice","EU_28","JPN") = 0.490437686443329 ;
vfob("c_Rice","EU_28","IND") = 1.10840845108032 ;
vfob("c_Rice","EU_28","SSA") = 7.08730316162109 ;
vfob("c_Rice","EU_28","ROW") = 231.801818847656 ;
vfob("c_Rice","CHN","USA") = 67.7572250366211 ;
vfob("c_Rice","CHN","EU_28") = 158.602523803711 ;
vfob("c_Rice","CHN","CHN") = 1.99999999495049E-6 ;
vfob("c_Rice","CHN","JPN") = 26.4983367919922 ;
vfob("c_Rice","CHN","IND") = 3.05946922302246 ;
vfob("c_Rice","CHN","SSA") = 48.0688819885254 ;
vfob("c_Rice","CHN","ROW") = 548.505676269531 ;
vfob("c_Rice","JPN","USA") = 1.55756890773773 ;
vfob("c_Rice","JPN","EU_28") = 3.64916586875916 ;
vfob("c_Rice","JPN","CHN") = 2.10208296775818 ;
vfob("c_Rice","JPN","JPN") = 1.99999999495049E-6 ;
vfob("c_Rice","JPN","IND") = 0.0639483258128166 ;
vfob("c_Rice","JPN","SSA") = 10.6540842056274 ;
vfob("c_Rice","JPN","ROW") = 15.4965972900391 ;
vfob("c_Rice","IND","USA") = 180.55549621582 ;
vfob("c_Rice","IND","EU_28") = 425.998138427734 ;
vfob("c_Rice","IND","CHN") = 13.8813219070435 ;
vfob("c_Rice","IND","JPN") = 1.75714910030365 ;
vfob("c_Rice","IND","IND") = 1.99999999495049E-6 ;
vfob("c_Rice","IND","SSA") = 1919.67114257812 ;
vfob("c_Rice","IND","ROW") = 5541.48974609375 ;
vfob("c_Rice","SSA","USA") = 9.74685382843018 ;
vfob("c_Rice","SSA","EU_28") = 28.9995250701904 ;
vfob("c_Rice","SSA","CHN") = 6.79236793518066 ;
vfob("c_Rice","SSA","JPN") = 2.13292217254639 ;
vfob("c_Rice","SSA","IND") = 0.65057772397995 ;
vfob("c_Rice","SSA","SSA") = 167.249588012695 ;
vfob("c_Rice","SSA","ROW") = 30.9442939758301 ;
vfob("c_Rice","ROW","USA") = 631.667236328125 ;
vfob("c_Rice","ROW","EU_28") = 1119.98486328125 ;
vfob("c_Rice","ROW","CHN") = 1243.07360839844 ;
vfob("c_Rice","ROW","JPN") = 185.723526000977 ;
vfob("c_Rice","ROW","IND") = 6.91865491867065 ;
vfob("c_Rice","ROW","SSA") = 4306.0927734375 ;
vfob("c_Rice","ROW","ROW") = 6000.34423828125 ;
vfob("c_Crops","USA","USA") = 7.00000009601354E-6 ;
vfob("c_Crops","USA","EU_28") = 6134.427734375 ;
vfob("c_Crops","USA","CHN") = 18959.060546875 ;
vfob("c_Crops","USA","JPN") = 6217.07080078125 ;
vfob("c_Crops","USA","IND") = 907.081359863281 ;
vfob("c_Crops","USA","SSA") = 1183.79699707031 ;
vfob("c_Crops","USA","ROW") = 35451.6875 ;
vfob("c_Crops","EU_28","USA") = 1008.91534423828 ;
vfob("c_Crops","EU_28","EU_28") = 73195.171875 ;
vfob("c_Crops","EU_28","CHN") = 993.093200683594 ;
vfob("c_Crops","EU_28","JPN") = 283.218353271484 ;
vfob("c_Crops","EU_28","IND") = 100.092147827148 ;
vfob("c_Crops","EU_28","SSA") = 1717.90539550781 ;
vfob("c_Crops","EU_28","ROW") = 20841.259765625 ;
vfob("c_Crops","CHN","USA") = 799.185791015625 ;
vfob("c_Crops","CHN","EU_28") = 1501.42333984375 ;
vfob("c_Crops","CHN","CHN") = 7.00000009601354E-6 ;
vfob("c_Crops","CHN","JPN") = 1374.21228027344 ;
vfob("c_Crops","CHN","IND") = 301.448852539062 ;
vfob("c_Crops","CHN","SSA") = 113.102973937988 ;
vfob("c_Crops","CHN","ROW") = 8351.33984375 ;
vfob("c_Crops","JPN","USA") = 23.8570041656494 ;
vfob("c_Crops","JPN","EU_28") = 33.1055755615234 ;
vfob("c_Crops","JPN","CHN") = 102.451644897461 ;
vfob("c_Crops","JPN","JPN") = 7.00000009601354E-6 ;
vfob("c_Crops","JPN","IND") = 0.88839852809906 ;
vfob("c_Crops","JPN","SSA") = 3.83661532402039 ;
vfob("c_Crops","JPN","ROW") = 250.01725769043 ;
vfob("c_Crops","IND","USA") = 777.177368164062 ;
vfob("c_Crops","IND","EU_28") = 1405.7265625 ;
vfob("c_Crops","IND","CHN") = 1603.91149902344 ;
vfob("c_Crops","IND","JPN") = 145.531631469727 ;
vfob("c_Crops","IND","IND") = 7.00000009601354E-6 ;
vfob("c_Crops","IND","SSA") = 196.180099487305 ;
vfob("c_Crops","IND","ROW") = 7881.49072265625 ;
vfob("c_Crops","SSA","USA") = 1537.95324707031 ;
vfob("c_Crops","SSA","EU_28") = 8753.033203125 ;
vfob("c_Crops","SSA","CHN") = 1872.10278320312 ;
vfob("c_Crops","SSA","JPN") = 610.12353515625 ;
vfob("c_Crops","SSA","IND") = 1834.4609375 ;
vfob("c_Crops","SSA","SSA") = 2878.80981445312 ;
vfob("c_Crops","SSA","ROW") = 8523.5009765625 ;
vfob("c_Crops","ROW","USA") = 29084.095703125 ;
vfob("c_Crops","ROW","EU_28") = 35439.04296875 ;
vfob("c_Crops","ROW","CHN") = 37703.01953125 ;
vfob("c_Crops","ROW","JPN") = 7767.82568359375 ;
vfob("c_Crops","ROW","IND") = 3819.95458984375 ;
vfob("c_Crops","ROW","SSA") = 3376.84252929688 ;
vfob("c_Crops","ROW","ROW") = 77584.8515625 ;
vfob("c_Livestock","USA","USA") = 3.99999998990097E-6 ;
vfob("c_Livestock","USA","EU_28") = 567.827270507812 ;
vfob("c_Livestock","USA","CHN") = 1697.65637207031 ;
vfob("c_Livestock","USA","JPN") = 117.222793579102 ;
vfob("c_Livestock","USA","IND") = 15.5316781997681 ;
vfob("c_Livestock","USA","SSA") = 19.4229011535645 ;
vfob("c_Livestock","USA","ROW") = 2568.14233398438 ;
vfob("c_Livestock","EU_28","USA") = 581.71435546875 ;
vfob("c_Livestock","EU_28","EU_28") = 17671.453125 ;
vfob("c_Livestock","EU_28","CHN") = 2449.90356445312 ;
vfob("c_Livestock","EU_28","JPN") = 149.181732177734 ;
vfob("c_Livestock","EU_28","IND") = 41.4244041442871 ;
vfob("c_Livestock","EU_28","SSA") = 155.88786315918 ;
vfob("c_Livestock","EU_28","ROW") = 3901.54858398438 ;
vfob("c_Livestock","CHN","USA") = 501.469482421875 ;
vfob("c_Livestock","CHN","EU_28") = 1578.775390625 ;
vfob("c_Livestock","CHN","CHN") = 3.99999998990097E-6 ;
vfob("c_Livestock","CHN","JPN") = 533.894409179688 ;
vfob("c_Livestock","CHN","IND") = 309.905609130859 ;
vfob("c_Livestock","CHN","SSA") = 131.448684692383 ;
vfob("c_Livestock","CHN","ROW") = 2716.1142578125 ;
vfob("c_Livestock","JPN","USA") = 4.8692479133606 ;
vfob("c_Livestock","JPN","EU_28") = 20.2068119049072 ;
vfob("c_Livestock","JPN","CHN") = 33.5225791931152 ;
vfob("c_Livestock","JPN","JPN") = 3.99999998990097E-6 ;
vfob("c_Livestock","JPN","IND") = 0.0256169904023409 ;
vfob("c_Livestock","JPN","SSA") = 0.283776074647903 ;
vfob("c_Livestock","JPN","ROW") = 228.274353027344 ;
vfob("c_Livestock","IND","USA") = 128.106231689453 ;
vfob("c_Livestock","IND","EU_28") = 178.586410522461 ;
vfob("c_Livestock","IND","CHN") = 36.4389038085938 ;
vfob("c_Livestock","IND","JPN") = 28.5719337463379 ;
vfob("c_Livestock","IND","IND") = 3.99999998990097E-6 ;
vfob("c_Livestock","IND","SSA") = 11.7592058181763 ;
vfob("c_Livestock","IND","ROW") = 259.849243164062 ;
vfob("c_Livestock","SSA","USA") = 43.7436790466309 ;
vfob("c_Livestock","SSA","EU_28") = 295.487121582031 ;
vfob("c_Livestock","SSA","CHN") = 372.898773193359 ;
vfob("c_Livestock","SSA","JPN") = 17.1598987579346 ;
vfob("c_Livestock","SSA","IND") = 30.6721153259277 ;
vfob("c_Livestock","SSA","SSA") = 384.476196289062 ;
vfob("c_Livestock","SSA","ROW") = 1204.16186523438 ;
vfob("c_Livestock","ROW","USA") = 4599.9970703125 ;
vfob("c_Livestock","ROW","EU_28") = 2957.4375 ;
vfob("c_Livestock","ROW","CHN") = 4705.6875 ;
vfob("c_Livestock","ROW","JPN") = 511.235565185547 ;
vfob("c_Livestock","ROW","IND") = 355.884613037109 ;
vfob("c_Livestock","ROW","SSA") = 137.29948425293 ;
vfob("c_Livestock","ROW","ROW") = 7127.4365234375 ;
vfob("c_FoodProc","USA","USA") = 7.00000009601354E-6 ;
vfob("c_FoodProc","USA","EU_28") = 7365.70703125 ;
vfob("c_FoodProc","USA","CHN") = 5688.5068359375 ;
vfob("c_FoodProc","USA","JPN") = 7444.25390625 ;
vfob("c_FoodProc","USA","IND") = 143.225326538086 ;
vfob("c_FoodProc","USA","SSA") = 1184.80395507812 ;
vfob("c_FoodProc","USA","ROW") = 56681.09765625 ;
vfob("c_FoodProc","EU_28","USA") = 20273.1171875 ;
vfob("c_FoodProc","EU_28","EU_28") = 295516.46875 ;
vfob("c_FoodProc","EU_28","CHN") = 8301.0341796875 ;
vfob("c_FoodProc","EU_28","JPN") = 6569.93798828125 ;
vfob("c_FoodProc","EU_28","IND") = 529.427124023438 ;
vfob("c_FoodProc","EU_28","SSA") = 10166.4169921875 ;
vfob("c_FoodProc","EU_28","ROW") = 77763.390625 ;
vfob("c_FoodProc","CHN","USA") = 5752.93798828125 ;
vfob("c_FoodProc","CHN","EU_28") = 5917.23974609375 ;
vfob("c_FoodProc","CHN","CHN") = 7.00000009601354E-6 ;
vfob("c_FoodProc","CHN","JPN") = 7402.19091796875 ;
vfob("c_FoodProc","CHN","IND") = 148.1416015625 ;
vfob("c_FoodProc","CHN","SSA") = 1754.82348632812 ;
vfob("c_FoodProc","CHN","ROW") = 21296.06640625 ;
vfob("c_FoodProc","JPN","USA") = 715.268249511719 ;
vfob("c_FoodProc","JPN","EU_28") = 277.42431640625 ;
vfob("c_FoodProc","JPN","CHN") = 433.945892333984 ;
vfob("c_FoodProc","JPN","JPN") = 7.00000009601354E-6 ;
vfob("c_FoodProc","JPN","IND") = 6.06305885314941 ;
vfob("c_FoodProc","JPN","SSA") = 28.7122669219971 ;
vfob("c_FoodProc","JPN","ROW") = 2745.09887695312 ;
vfob("c_FoodProc","IND","USA") = 3375.3662109375 ;
vfob("c_FoodProc","IND","EU_28") = 2543.99267578125 ;
vfob("c_FoodProc","IND","CHN") = 558.0361328125 ;
vfob("c_FoodProc","IND","JPN") = 689.535278320312 ;
vfob("c_FoodProc","IND","IND") = 7.00000009601354E-6 ;
vfob("c_FoodProc","IND","SSA") = 1287.76647949219 ;
vfob("c_FoodProc","IND","ROW") = 12260.2841796875 ;
vfob("c_FoodProc","SSA","USA") = 849.245727539062 ;
vfob("c_FoodProc","SSA","EU_28") = 7619.982421875 ;
vfob("c_FoodProc","SSA","CHN") = 976.751159667969 ;
vfob("c_FoodProc","SSA","JPN") = 346.174987792969 ;
vfob("c_FoodProc","SSA","IND") = 56.7019844055176 ;
vfob("c_FoodProc","SSA","SSA") = 7909.90966796875 ;
vfob("c_FoodProc","SSA","ROW") = 2998.25610351562 ;
vfob("c_FoodProc","ROW","USA") = 60199.1328125 ;
vfob("c_FoodProc","ROW","EU_28") = 64230.41015625 ;
vfob("c_FoodProc","ROW","CHN") = 29549.900390625 ;
vfob("c_FoodProc","ROW","JPN") = 22642.232421875 ;
vfob("c_FoodProc","ROW","IND") = 11504.9345703125 ;
vfob("c_FoodProc","ROW","SSA") = 14115.2802734375 ;
vfob("c_FoodProc","ROW","ROW") = 186811.875 ;
vfob("c_Energy","USA","USA") = 6.00000021222513E-6 ;
vfob("c_Energy","USA","EU_28") = 33251.67578125 ;
vfob("c_Energy","USA","CHN") = 2889.93481445312 ;
vfob("c_Energy","USA","JPN") = 4524.56494140625 ;
vfob("c_Energy","USA","IND") = 1347.41857910156 ;
vfob("c_Energy","USA","SSA") = 4996.21533203125 ;
vfob("c_Energy","USA","ROW") = 123345.6015625 ;
vfob("c_Energy","EU_28","USA") = 12452.3154296875 ;
vfob("c_Energy","EU_28","EU_28") = 153798.828125 ;
vfob("c_Energy","EU_28","CHN") = 1274.58422851562 ;
vfob("c_Energy","EU_28","JPN") = 261.443084716797 ;
vfob("c_Energy","EU_28","IND") = 406.608917236328 ;
vfob("c_Energy","EU_28","SSA") = 8751.7646484375 ;
vfob("c_Energy","EU_28","ROW") = 54629.625 ;
vfob("c_Energy","CHN","USA") = 783.830261230469 ;
vfob("c_Energy","CHN","EU_28") = 2649.86962890625 ;
vfob("c_Energy","CHN","CHN") = 6.00000021222513E-6 ;
vfob("c_Energy","CHN","JPN") = 1809.94470214844 ;
vfob("c_Energy","CHN","IND") = 1255.251953125 ;
vfob("c_Energy","CHN","SSA") = 1508.01879882812 ;
vfob("c_Energy","CHN","ROW") = 32499.921875 ;
vfob("c_Energy","JPN","USA") = 484.361145019531 ;
vfob("c_Energy","JPN","EU_28") = 166.402740478516 ;
vfob("c_Energy","JPN","CHN") = 1649.58459472656 ;
vfob("c_Energy","JPN","JPN") = 6.00000021222513E-6 ;
vfob("c_Energy","JPN","IND") = 188.171508789062 ;
vfob("c_Energy","JPN","SSA") = 52.6216621398926 ;
vfob("c_Energy","JPN","ROW") = 11182.2060546875 ;
vfob("c_Energy","IND","USA") = 4678.9150390625 ;
vfob("c_Energy","IND","EU_28") = 4310.36083984375 ;
vfob("c_Energy","IND","CHN") = 530.904357910156 ;
vfob("c_Energy","IND","JPN") = 3118.6396484375 ;
vfob("c_Energy","IND","IND") = 6.00000021222513E-6 ;
vfob("c_Energy","IND","SSA") = 8054.84716796875 ;
vfob("c_Energy","IND","ROW") = 25792.55078125 ;
vfob("c_Energy","SSA","USA") = 14778.7431640625 ;
vfob("c_Energy","SSA","EU_28") = 58405.9296875 ;
vfob("c_Energy","SSA","CHN") = 41678.17578125 ;
vfob("c_Energy","SSA","JPN") = 5637.6201171875 ;
vfob("c_Energy","SSA","IND") = 27795.248046875 ;
vfob("c_Energy","SSA","SSA") = 18462.01953125 ;
vfob("c_Energy","SSA","ROW") = 39451.4375 ;
vfob("c_Energy","ROW","USA") = 300688.40625 ;
vfob("c_Energy","ROW","EU_28") = 509187.8125 ;
vfob("c_Energy","ROW","CHN") = 228454.265625 ;
vfob("c_Energy","ROW","JPN") = 218906.84375 ;
vfob("c_Energy","ROW","IND") = 138224.28125 ;
vfob("c_Energy","ROW","SSA") = 21473.015625 ;
vfob("c_Energy","ROW","ROW") = 635415.25 ;
vfob("c_Textiles","USA","USA") = 3.00000010611257E-6 ;
vfob("c_Textiles","USA","EU_28") = 3333.27661132812 ;
vfob("c_Textiles","USA","CHN") = 2028.00024414062 ;
vfob("c_Textiles","USA","JPN") = 717.667297363281 ;
vfob("c_Textiles","USA","IND") = 212.805160522461 ;
vfob("c_Textiles","USA","SSA") = 361.529907226562 ;
vfob("c_Textiles","USA","ROW") = 17577.47265625 ;
vfob("c_Textiles","EU_28","USA") = 10052.919921875 ;
vfob("c_Textiles","EU_28","EU_28") = 176191.59375 ;
vfob("c_Textiles","EU_28","CHN") = 6671.19873046875 ;
vfob("c_Textiles","EU_28","JPN") = 4270.06005859375 ;
vfob("c_Textiles","EU_28","IND") = 633.268493652344 ;
vfob("c_Textiles","EU_28","SSA") = 2626.8232421875 ;
vfob("c_Textiles","EU_28","ROW") = 56201.23046875 ;
vfob("c_Textiles","CHN","USA") = 72971.0546875 ;
vfob("c_Textiles","CHN","EU_28") = 80639.34375 ;
vfob("c_Textiles","CHN","CHN") = 3.00000010611257E-6 ;
vfob("c_Textiles","CHN","JPN") = 33424.37890625 ;
vfob("c_Textiles","CHN","IND") = 4574.87451171875 ;
vfob("c_Textiles","CHN","SSA") = 17247.939453125 ;
vfob("c_Textiles","CHN","ROW") = 170276.03125 ;
vfob("c_Textiles","JPN","USA") = 706.204284667969 ;
vfob("c_Textiles","JPN","EU_28") = 900.813537597656 ;
vfob("c_Textiles","JPN","CHN") = 4220.84765625 ;
vfob("c_Textiles","JPN","JPN") = 3.00000010611257E-6 ;
vfob("c_Textiles","JPN","IND") = 139.145980834961 ;
vfob("c_Textiles","JPN","SSA") = 241.839126586914 ;
vfob("c_Textiles","JPN","ROW") = 3669.03686523438 ;
vfob("c_Textiles","IND","USA") = 7983.73681640625 ;
vfob("c_Textiles","IND","EU_28") = 14239.939453125 ;
vfob("c_Textiles","IND","CHN") = 2615.81640625 ;
vfob("c_Textiles","IND","JPN") = 539.338500976562 ;
vfob("c_Textiles","IND","IND") = 3.00000010611257E-6 ;
vfob("c_Textiles","IND","SSA") = 2360.13330078125 ;
vfob("c_Textiles","IND","ROW") = 13597.2763671875 ;
vfob("c_Textiles","SSA","USA") = 1229.26647949219 ;
vfob("c_Textiles","SSA","EU_28") = 1911.57666015625 ;
vfob("c_Textiles","SSA","CHN") = 336.702331542969 ;
vfob("c_Textiles","SSA","JPN") = 46.382568359375 ;
vfob("c_Textiles","SSA","IND") = 63.0272407531738 ;
vfob("c_Textiles","SSA","SSA") = 2393.48168945312 ;
vfob("c_Textiles","SSA","ROW") = 839.395812988281 ;
vfob("c_Textiles","ROW","USA") = 66142.9453125 ;
vfob("c_Textiles","ROW","EU_28") = 93269.8515625 ;
vfob("c_Textiles","ROW","CHN") = 22327.5859375 ;
vfob("c_Textiles","ROW","JPN") = 11707.2705078125 ;
vfob("c_Textiles","ROW","IND") = 2127.53637695312 ;
vfob("c_Textiles","ROW","SSA") = 3015.81518554688 ;
vfob("c_Textiles","ROW","ROW") = 84975.234375 ;
vfob("c_Chem","USA","USA") = 3.00000010611257E-6 ;
vfob("c_Chem","USA","EU_28") = 69340.75 ;
vfob("c_Chem","USA","CHN") = 19167.111328125 ;
vfob("c_Chem","USA","JPN") = 12036.310546875 ;
vfob("c_Chem","USA","IND") = 3824.99731445312 ;
vfob("c_Chem","USA","SSA") = 2554.1416015625 ;
vfob("c_Chem","USA","ROW") = 150266.75 ;
vfob("c_Chem","EU_28","USA") = 94247.7265625 ;
vfob("c_Chem","EU_28","EU_28") = 618528.6875 ;
vfob("c_Chem","EU_28","CHN") = 31257.69921875 ;
vfob("c_Chem","EU_28","JPN") = 18769.98046875 ;
vfob("c_Chem","EU_28","IND") = 7511.35888671875 ;
vfob("c_Chem","EU_28","SSA") = 14448.4873046875 ;
vfob("c_Chem","EU_28","ROW") = 236724.09375 ;
vfob("c_Chem","CHN","USA") = 31546.52734375 ;
vfob("c_Chem","CHN","EU_28") = 29272.021484375 ;
vfob("c_Chem","CHN","CHN") = 3.00000010611257E-6 ;
vfob("c_Chem","CHN","JPN") = 13437.732421875 ;
vfob("c_Chem","CHN","IND") = 13452.146484375 ;
vfob("c_Chem","CHN","SSA") = 8918.546875 ;
vfob("c_Chem","CHN","ROW") = 99692.828125 ;
vfob("c_Chem","JPN","USA") = 12443.6748046875 ;
vfob("c_Chem","JPN","EU_28") = 11612.966796875 ;
vfob("c_Chem","JPN","CHN") = 30413.853515625 ;
vfob("c_Chem","JPN","JPN") = 3.00000010611257E-6 ;
vfob("c_Chem","JPN","IND") = 1572.80163574219 ;
vfob("c_Chem","JPN","SSA") = 544.616271972656 ;
vfob("c_Chem","JPN","ROW") = 50697.36328125 ;
vfob("c_Chem","IND","USA") = 8785.56640625 ;
vfob("c_Chem","IND","EU_28") = 8313.9755859375 ;
vfob("c_Chem","IND","CHN") = 2057.66943359375 ;
vfob("c_Chem","IND","JPN") = 1009.10290527344 ;
vfob("c_Chem","IND","IND") = 3.00000010611257E-6 ;
vfob("c_Chem","IND","SSA") = 5011.3046875 ;
vfob("c_Chem","IND","ROW") = 19650.177734375 ;
vfob("c_Chem","SSA","USA") = 1205.29187011719 ;
vfob("c_Chem","SSA","EU_28") = 2981.4130859375 ;
vfob("c_Chem","SSA","CHN") = 556.061462402344 ;
vfob("c_Chem","SSA","JPN") = 222.915481567383 ;
vfob("c_Chem","SSA","IND") = 420.830505371094 ;
vfob("c_Chem","SSA","SSA") = 7617.60595703125 ;
vfob("c_Chem","SSA","ROW") = 2320.28588867188 ;
vfob("c_Chem","ROW","USA") = 100528.4375 ;
vfob("c_Chem","ROW","EU_28") = 128148.7109375 ;
vfob("c_Chem","ROW","CHN") = 126569.0625 ;
vfob("c_Chem","ROW","JPN") = 25741.12109375 ;
vfob("c_Chem","ROW","IND") = 24295.154296875 ;
vfob("c_Chem","ROW","SSA") = 11937.4091796875 ;
vfob("c_Chem","ROW","ROW") = 261861.109375 ;
vfob("c_Manuf","USA","USA") = 1.29999998534913E-5 ;
vfob("c_Manuf","USA","EU_28") = 138435.8125 ;
vfob("c_Manuf","USA","CHN") = 92949.7109375 ;
vfob("c_Manuf","USA","JPN") = 28228.439453125 ;
vfob("c_Manuf","USA","IND") = 11641.8720703125 ;
vfob("c_Manuf","USA","SSA") = 11113.6484375 ;
vfob("c_Manuf","USA","ROW") = 557397.125 ;
vfob("c_Manuf","EU_28","USA") = 220378.3125 ;
vfob("c_Manuf","EU_28","EU_28") = 1837136.875 ;
vfob("c_Manuf","EU_28","CHN") = 189123.078125 ;
vfob("c_Manuf","EU_28","JPN") = 38651.89453125 ;
vfob("c_Manuf","EU_28","IND") = 41662.15625 ;
vfob("c_Manuf","EU_28","SSA") = 52933.6484375 ;
vfob("c_Manuf","EU_28","ROW") = 802677.125 ;
vfob("c_Manuf","CHN","USA") = 328300.875 ;
vfob("c_Manuf","CHN","EU_28") = 299587.90625 ;
vfob("c_Manuf","CHN","CHN") = 1.29999998534913E-5 ;
vfob("c_Manuf","CHN","JPN") = 129579.96875 ;
vfob("c_Manuf","CHN","IND") = 47999.9609375 ;
vfob("c_Manuf","CHN","SSA") = 52874.37890625 ;
vfob("c_Manuf","CHN","ROW") = 787867 ;
vfob("c_Manuf","JPN","USA") = 109092.359375 ;
vfob("c_Manuf","JPN","EU_28") = 66619.9765625 ;
vfob("c_Manuf","JPN","CHN") = 175118.5 ;
vfob("c_Manuf","JPN","JPN") = 1.29999998534913E-5 ;
vfob("c_Manuf","JPN","IND") = 7366.36962890625 ;
vfob("c_Manuf","JPN","SSA") = 7721.5791015625 ;
vfob("c_Manuf","JPN","ROW") = 273286.875 ;
vfob("c_Manuf","IND","USA") = 13573.78125 ;
vfob("c_Manuf","IND","EU_28") = 21096.462890625 ;
vfob("c_Manuf","IND","CHN") = 7347.3515625 ;
vfob("c_Manuf","IND","JPN") = 1634.8896484375 ;
vfob("c_Manuf","IND","IND") = 1.29999998534913E-5 ;
vfob("c_Manuf","IND","SSA") = 8943.521484375 ;
vfob("c_Manuf","IND","ROW") = 62835.75390625 ;
vfob("c_Manuf","SSA","USA") = 6972.5849609375 ;
vfob("c_Manuf","SSA","EU_28") = 27571.294921875 ;
vfob("c_Manuf","SSA","CHN") = 23467.626953125 ;
vfob("c_Manuf","SSA","JPN") = 5556.1279296875 ;
vfob("c_Manuf","SSA","IND") = 7766.9072265625 ;
vfob("c_Manuf","SSA","SSA") = 25215.98046875 ;
vfob("c_Manuf","SSA","ROW") = 41088.98046875 ;
vfob("c_Manuf","ROW","USA") = 583464.8125 ;
vfob("c_Manuf","ROW","EU_28") = 415593.875 ;
vfob("c_Manuf","ROW","CHN") = 562019.5 ;
vfob("c_Manuf","ROW","JPN") = 130161.953125 ;
vfob("c_Manuf","ROW","IND") = 84272.4453125 ;
vfob("c_Manuf","ROW","SSA") = 33564.3359375 ;
vfob("c_Manuf","ROW","ROW") = 996830.0625 ;
vfob("c_ForestFish","USA","USA") = 1.99999999495049E-6 ;
vfob("c_ForestFish","USA","EU_28") = 343.006713867188 ;
vfob("c_ForestFish","USA","CHN") = 1533.08532714844 ;
vfob("c_ForestFish","USA","JPN") = 510.531524658203 ;
vfob("c_ForestFish","USA","IND") = 47.9090423583984 ;
vfob("c_ForestFish","USA","SSA") = 14.4476652145386 ;
vfob("c_ForestFish","USA","ROW") = 1582.64526367188 ;
vfob("c_ForestFish","EU_28","USA") = 242.922821044922 ;
vfob("c_ForestFish","EU_28","EU_28") = 10824.978515625 ;
vfob("c_ForestFish","EU_28","CHN") = 564.328491210938 ;
vfob("c_ForestFish","EU_28","JPN") = 87.7722778320312 ;
vfob("c_ForestFish","EU_28","IND") = 46.361930847168 ;
vfob("c_ForestFish","EU_28","SSA") = 28.8225021362305 ;
vfob("c_ForestFish","EU_28","ROW") = 1033.90393066406 ;
vfob("c_ForestFish","CHN","USA") = 97.8428344726562 ;
vfob("c_ForestFish","CHN","EU_28") = 222.660018920898 ;
vfob("c_ForestFish","CHN","CHN") = 1.99999999495049E-6 ;
vfob("c_ForestFish","CHN","JPN") = 447.470947265625 ;
vfob("c_ForestFish","CHN","IND") = 29.019681930542 ;
vfob("c_ForestFish","CHN","SSA") = 10.4517946243286 ;
vfob("c_ForestFish","CHN","ROW") = 1154.2314453125 ;
vfob("c_ForestFish","JPN","USA") = 126.547508239746 ;
vfob("c_ForestFish","JPN","EU_28") = 45.5482521057129 ;
vfob("c_ForestFish","JPN","CHN") = 168.4814453125 ;
vfob("c_ForestFish","JPN","JPN") = 1.99999999495049E-6 ;
vfob("c_ForestFish","JPN","IND") = 4.97509431838989 ;
vfob("c_ForestFish","JPN","SSA") = 0.342789173126221 ;
vfob("c_ForestFish","JPN","ROW") = 515.386169433594 ;
vfob("c_ForestFish","IND","USA") = 66.7433319091797 ;
vfob("c_ForestFish","IND","EU_28") = 279.958190917969 ;
vfob("c_ForestFish","IND","CHN") = 58.7637710571289 ;
vfob("c_ForestFish","IND","JPN") = 10.2911224365234 ;
vfob("c_ForestFish","IND","IND") = 1.99999999495049E-6 ;
vfob("c_ForestFish","IND","SSA") = 7.46317100524902 ;
vfob("c_ForestFish","IND","ROW") = 354.956512451172 ;
vfob("c_ForestFish","SSA","USA") = 86.3140411376953 ;
vfob("c_ForestFish","SSA","EU_28") = 500.323669433594 ;
vfob("c_ForestFish","SSA","CHN") = 1627.61169433594 ;
vfob("c_ForestFish","SSA","JPN") = 30.1935539245605 ;
vfob("c_ForestFish","SSA","IND") = 147.698806762695 ;
vfob("c_ForestFish","SSA","SSA") = 101.877784729004 ;
vfob("c_ForestFish","SSA","ROW") = 467.944091796875 ;
vfob("c_ForestFish","ROW","USA") = 2295.44946289062 ;
vfob("c_ForestFish","ROW","EU_28") = 6100.13818359375 ;
vfob("c_ForestFish","ROW","CHN") = 8395.9052734375 ;
vfob("c_ForestFish","ROW","JPN") = 1956.27722167969 ;
vfob("c_ForestFish","ROW","IND") = 1998.96801757812 ;
vfob("c_ForestFish","ROW","SSA") = 103.021354675293 ;
vfob("c_ForestFish","ROW","ROW") = 6143.1064453125 ;
vfob("c_Svces","USA","USA") = 1.80000006366754E-5 ;
vfob("c_Svces","USA","EU_28") = 220246.625 ;
vfob("c_Svces","USA","CHN") = 37329.23828125 ;
vfob("c_Svces","USA","JPN") = 28677.2265625 ;
vfob("c_Svces","USA","IND") = 8458.7158203125 ;
vfob("c_Svces","USA","SSA") = 14790.28125 ;
vfob("c_Svces","USA","ROW") = 201464.109375 ;
vfob("c_Svces","EU_28","USA") = 177800.328125 ;
vfob("c_Svces","EU_28","EU_28") = 725869.1875 ;
vfob("c_Svces","EU_28","CHN") = 109730.6484375 ;
vfob("c_Svces","EU_28","JPN") = 50012.36328125 ;
vfob("c_Svces","EU_28","IND") = 21207.52734375 ;
vfob("c_Svces","EU_28","SSA") = 37762.453125 ;
vfob("c_Svces","EU_28","ROW") = 485420.25 ;
vfob("c_Svces","CHN","USA") = 18553.939453125 ;
vfob("c_Svces","CHN","EU_28") = 56274.5625 ;
vfob("c_Svces","CHN","CHN") = 1.80000006366754E-5 ;
vfob("c_Svces","CHN","JPN") = 8624.1650390625 ;
vfob("c_Svces","CHN","IND") = 1598.65637207031 ;
vfob("c_Svces","CHN","SSA") = 3953.73559570312 ;
vfob("c_Svces","CHN","ROW") = 57943.45703125 ;
vfob("c_Svces","JPN","USA") = 11268.4990234375 ;
vfob("c_Svces","JPN","EU_28") = 29512.2109375 ;
vfob("c_Svces","JPN","CHN") = 13282.0068359375 ;
vfob("c_Svces","JPN","JPN") = 1.80000006366754E-5 ;
vfob("c_Svces","JPN","IND") = 851.380126953125 ;
vfob("c_Svces","JPN","SSA") = 2480.17553710938 ;
vfob("c_Svces","JPN","ROW") = 32489.724609375 ;
vfob("c_Svces","IND","USA") = 17842.03125 ;
vfob("c_Svces","IND","EU_28") = 51619.51171875 ;
vfob("c_Svces","IND","CHN") = 10841.4287109375 ;
vfob("c_Svces","IND","JPN") = 3488.10791015625 ;
vfob("c_Svces","IND","IND") = 1.80000006366754E-5 ;
vfob("c_Svces","IND","SSA") = 3180.22045898438 ;
vfob("c_Svces","IND","ROW") = 40507.91796875 ;
vfob("c_Svces","SSA","USA") = 6320.0078125 ;
vfob("c_Svces","SSA","EU_28") = 14414.2568359375 ;
vfob("c_Svces","SSA","CHN") = 4071.11987304688 ;
vfob("c_Svces","SSA","JPN") = 1341.14208984375 ;
vfob("c_Svces","SSA","IND") = 447.081481933594 ;
vfob("c_Svces","SSA","SSA") = 857.256652832031 ;
vfob("c_Svces","SSA","ROW") = 14414.876953125 ;
vfob("c_Svces","ROW","USA") = 171300.171875 ;
vfob("c_Svces","ROW","EU_28") = 431258.34375 ;
vfob("c_Svces","ROW","CHN") = 125248.3828125 ;
vfob("c_Svces","ROW","JPN") = 49314.359375 ;
vfob("c_Svces","ROW","IND") = 16684.8671875 ;
vfob("c_Svces","ROW","SSA") = 26161.716796875 ;
vfob("c_Svces","ROW","ROW") = 369804.96875 ;
parameter vcif(*,*,*) ;
vcif("c_Rice","USA","USA") = 1.99999999495049E-6 ;
vcif("c_Rice","USA","EU_28") = 38.5764694213867 ;
vcif("c_Rice","USA","CHN") = 0.583338797092438 ;
vcif("c_Rice","USA","JPN") = 257.693878173828 ;
vcif("c_Rice","USA","IND") = 0.285641670227051 ;
vcif("c_Rice","USA","SSA") = 52.1947364807129 ;
vcif("c_Rice","USA","ROW") = 1715.73266601562 ;
vcif("c_Rice","EU_28","USA") = 22.1822891235352 ;
vcif("c_Rice","EU_28","EU_28") = 1460.42211914062 ;
vcif("c_Rice","EU_28","CHN") = 0.678979098796844 ;
vcif("c_Rice","EU_28","JPN") = 0.520293533802032 ;
vcif("c_Rice","EU_28","IND") = 1.20417082309723 ;
vcif("c_Rice","EU_28","SSA") = 7.72581815719604 ;
vcif("c_Rice","EU_28","ROW") = 249.911666870117 ;
vcif("c_Rice","CHN","USA") = 68.1413269042969 ;
vcif("c_Rice","CHN","EU_28") = 158.652908325195 ;
vcif("c_Rice","CHN","CHN") = 1.99999999495049E-6 ;
vcif("c_Rice","CHN","JPN") = 26.555965423584 ;
vcif("c_Rice","CHN","IND") = 3.05946922302246 ;
vcif("c_Rice","CHN","SSA") = 51.4899749755859 ;
vcif("c_Rice","CHN","ROW") = 578.508239746094 ;
vcif("c_Rice","JPN","USA") = 1.59422266483307 ;
vcif("c_Rice","JPN","EU_28") = 3.76696419715881 ;
vcif("c_Rice","JPN","CHN") = 2.14065480232239 ;
vcif("c_Rice","JPN","JPN") = 1.99999999495049E-6 ;
vcif("c_Rice","JPN","IND") = 0.0652073249220848 ;
vcif("c_Rice","JPN","SSA") = 11.6227169036865 ;
vcif("c_Rice","JPN","ROW") = 16.5227890014648 ;
vcif("c_Rice","IND","USA") = 196.2880859375 ;
vcif("c_Rice","IND","EU_28") = 463.463256835938 ;
vcif("c_Rice","IND","CHN") = 13.881495475769 ;
vcif("c_Rice","IND","JPN") = 1.79611217975616 ;
vcif("c_Rice","IND","IND") = 1.99999999495049E-6 ;
vcif("c_Rice","IND","SSA") = 2097.68334960938 ;
vcif("c_Rice","IND","ROW") = 6053.02880859375 ;
vcif("c_Rice","SSA","USA") = 9.88535690307617 ;
vcif("c_Rice","SSA","EU_28") = 29.0170383453369 ;
vcif("c_Rice","SSA","CHN") = 6.79317426681519 ;
vcif("c_Rice","SSA","JPN") = 2.1332802772522 ;
vcif("c_Rice","SSA","IND") = 0.6507368683815 ;
vcif("c_Rice","SSA","SSA") = 182.626647949219 ;
vcif("c_Rice","SSA","ROW") = 30.9758815765381 ;
vcif("c_Rice","ROW","USA") = 682.633361816406 ;
vcif("c_Rice","ROW","EU_28") = 1201.56945800781 ;
vcif("c_Rice","ROW","CHN") = 1352.66333007812 ;
vcif("c_Rice","ROW","JPN") = 201.09196472168 ;
vcif("c_Rice","ROW","IND") = 7.01442956924438 ;
vcif("c_Rice","ROW","SSA") = 4704.515625 ;
vcif("c_Rice","ROW","ROW") = 6536.08642578125 ;
vcif("c_Crops","USA","USA") = 7.00000009601354E-6 ;
vcif("c_Crops","USA","EU_28") = 6482.57470703125 ;
vcif("c_Crops","USA","CHN") = 20580.376953125 ;
vcif("c_Crops","USA","JPN") = 6907.7421875 ;
vcif("c_Crops","USA","IND") = 945.648681640625 ;
vcif("c_Crops","USA","SSA") = 1333.16833496094 ;
vcif("c_Crops","USA","ROW") = 38050.3046875 ;
vcif("c_Crops","EU_28","USA") = 1100.37829589844 ;
vcif("c_Crops","EU_28","EU_28") = 80284.7734375 ;
vcif("c_Crops","EU_28","CHN") = 1065.15454101562 ;
vcif("c_Crops","EU_28","JPN") = 310.048522949219 ;
vcif("c_Crops","EU_28","IND") = 107.319183349609 ;
vcif("c_Crops","EU_28","SSA") = 1930.48400878906 ;
vcif("c_Crops","EU_28","ROW") = 23294.84375 ;
vcif("c_Crops","CHN","USA") = 861.757629394531 ;
vcif("c_Crops","CHN","EU_28") = 1596.44580078125 ;
vcif("c_Crops","CHN","CHN") = 7.00000009601354E-6 ;
vcif("c_Crops","CHN","JPN") = 1540.36962890625 ;
vcif("c_Crops","CHN","IND") = 327.538818359375 ;
vcif("c_Crops","CHN","SSA") = 123.194862365723 ;
vcif("c_Crops","CHN","ROW") = 9555.73046875 ;
vcif("c_Crops","JPN","USA") = 26.6308174133301 ;
vcif("c_Crops","JPN","EU_28") = 35.2412147521973 ;
vcif("c_Crops","JPN","CHN") = 107.48169708252 ;
vcif("c_Crops","JPN","JPN") = 7.00000009601354E-6 ;
vcif("c_Crops","JPN","IND") = 0.920899510383606 ;
vcif("c_Crops","JPN","SSA") = 4.22692728042603 ;
vcif("c_Crops","JPN","ROW") = 279.266448974609 ;
vcif("c_Crops","IND","USA") = 816.810852050781 ;
vcif("c_Crops","IND","EU_28") = 1489.09020996094 ;
vcif("c_Crops","IND","CHN") = 1707.03881835938 ;
vcif("c_Crops","IND","JPN") = 151.346466064453 ;
vcif("c_Crops","IND","IND") = 7.00000009601354E-6 ;
vcif("c_Crops","IND","SSA") = 215.033447265625 ;
vcif("c_Crops","IND","ROW") = 8518.7275390625 ;
vcif("c_Crops","SSA","USA") = 1591.24267578125 ;
vcif("c_Crops","SSA","EU_28") = 9552.3203125 ;
vcif("c_Crops","SSA","CHN") = 1988.63854980469 ;
vcif("c_Crops","SSA","JPN") = 645.728454589844 ;
vcif("c_Crops","SSA","IND") = 1903.11279296875 ;
vcif("c_Crops","SSA","SSA") = 3310.51391601562 ;
vcif("c_Crops","SSA","ROW") = 9086.5947265625 ;
vcif("c_Crops","ROW","USA") = 31212.59765625 ;
vcif("c_Crops","ROW","EU_28") = 38914.0078125 ;
vcif("c_Crops","ROW","CHN") = 41386.59375 ;
vcif("c_Crops","ROW","JPN") = 8670.8359375 ;
vcif("c_Crops","ROW","IND") = 4052.66455078125 ;
vcif("c_Crops","ROW","SSA") = 3782.71826171875 ;
vcif("c_Crops","ROW","ROW") = 86042.6328125 ;
vcif("c_Livestock","USA","USA") = 3.99999998990097E-6 ;
vcif("c_Livestock","USA","EU_28") = 597.469665527344 ;
vcif("c_Livestock","USA","CHN") = 1794.78930664062 ;
vcif("c_Livestock","USA","JPN") = 123.472602844238 ;
vcif("c_Livestock","USA","IND") = 16.1066570281982 ;
vcif("c_Livestock","USA","SSA") = 26.5163192749023 ;
vcif("c_Livestock","USA","ROW") = 2782.43359375 ;
vcif("c_Livestock","EU_28","USA") = 603.511474609375 ;
vcif("c_Livestock","EU_28","EU_28") = 19812.14453125 ;
vcif("c_Livestock","EU_28","CHN") = 2540.39770507812 ;
vcif("c_Livestock","EU_28","JPN") = 157.592010498047 ;
vcif("c_Livestock","EU_28","IND") = 43.6367492675781 ;
vcif("c_Livestock","EU_28","SSA") = 184.66764831543 ;
vcif("c_Livestock","EU_28","ROW") = 4829.86279296875 ;
vcif("c_Livestock","CHN","USA") = 522.112548828125 ;
vcif("c_Livestock","CHN","EU_28") = 1625.14477539062 ;
vcif("c_Livestock","CHN","CHN") = 3.99999998990097E-6 ;
vcif("c_Livestock","CHN","JPN") = 553.412414550781 ;
vcif("c_Livestock","CHN","IND") = 324.779571533203 ;
vcif("c_Livestock","CHN","SSA") = 135.195617675781 ;
vcif("c_Livestock","CHN","ROW") = 3044.6376953125 ;
vcif("c_Livestock","JPN","USA") = 5.05322933197021 ;
vcif("c_Livestock","JPN","EU_28") = 21.2435264587402 ;
vcif("c_Livestock","JPN","CHN") = 35.0300102233887 ;
vcif("c_Livestock","JPN","JPN") = 3.99999998990097E-6 ;
vcif("c_Livestock","JPN","IND") = 0.0261159911751747 ;
vcif("c_Livestock","JPN","SSA") = 0.2911197245121 ;
vcif("c_Livestock","JPN","ROW") = 239.91748046875 ;
vcif("c_Livestock","IND","USA") = 132.582458496094 ;
vcif("c_Livestock","IND","EU_28") = 184.460815429688 ;
vcif("c_Livestock","IND","CHN") = 36.8604278564453 ;
vcif("c_Livestock","IND","JPN") = 30.6715354919434 ;
vcif("c_Livestock","IND","IND") = 3.99999998990097E-6 ;
vcif("c_Livestock","IND","SSA") = 12.4667024612427 ;
vcif("c_Livestock","IND","ROW") = 270.318817138672 ;
vcif("c_Livestock","SSA","USA") = 45.2645072937012 ;
vcif("c_Livestock","SSA","EU_28") = 305.840545654297 ;
vcif("c_Livestock","SSA","CHN") = 385.549652099609 ;
vcif("c_Livestock","SSA","JPN") = 17.694787979126 ;
vcif("c_Livestock","SSA","IND") = 31.7378902435303 ;
vcif("c_Livestock","SSA","SSA") = 631.591430664062 ;
vcif("c_Livestock","SSA","ROW") = 1324.05603027344 ;
vcif("c_Livestock","ROW","USA") = 4654.15576171875 ;
vcif("c_Livestock","ROW","EU_28") = 3050.04028320312 ;
vcif("c_Livestock","ROW","CHN") = 5205.2529296875 ;
vcif("c_Livestock","ROW","JPN") = 545.698364257812 ;
vcif("c_Livestock","ROW","IND") = 366.947448730469 ;
vcif("c_Livestock","ROW","SSA") = 154.722640991211 ;
vcif("c_Livestock","ROW","ROW") = 9506.447265625 ;
vcif("c_FoodProc","USA","USA") = 7.00000009601354E-6 ;
vcif("c_FoodProc","USA","EU_28") = 7751.51708984375 ;
vcif("c_FoodProc","USA","CHN") = 6025.4599609375 ;
vcif("c_FoodProc","USA","JPN") = 7801.40283203125 ;
vcif("c_FoodProc","USA","IND") = 149.980758666992 ;
vcif("c_FoodProc","USA","SSA") = 1239.82238769531 ;
vcif("c_FoodProc","USA","ROW") = 58824.20703125 ;
vcif("c_FoodProc","EU_28","USA") = 21364.052734375 ;
vcif("c_FoodProc","EU_28","EU_28") = 305711.90625 ;
vcif("c_FoodProc","EU_28","CHN") = 8692.3125 ;
vcif("c_FoodProc","EU_28","JPN") = 6905.212890625 ;
vcif("c_FoodProc","EU_28","IND") = 552.269165039062 ;
vcif("c_FoodProc","EU_28","SSA") = 10803.822265625 ;
vcif("c_FoodProc","EU_28","ROW") = 81692.328125 ;
vcif("c_FoodProc","CHN","USA") = 6120.01416015625 ;
vcif("c_FoodProc","CHN","EU_28") = 6232.35791015625 ;
vcif("c_FoodProc","CHN","CHN") = 7.00000009601354E-6 ;
vcif("c_FoodProc","CHN","JPN") = 7822.97900390625 ;
vcif("c_FoodProc","CHN","IND") = 156.90055847168 ;
vcif("c_FoodProc","CHN","SSA") = 1860.28479003906 ;
vcif("c_FoodProc","CHN","ROW") = 22605.900390625 ;
vcif("c_FoodProc","JPN","USA") = 759.230041503906 ;
vcif("c_FoodProc","JPN","EU_28") = 290.824768066406 ;
vcif("c_FoodProc","JPN","CHN") = 453.689086914062 ;
vcif("c_FoodProc","JPN","JPN") = 7.00000009601354E-6 ;
vcif("c_FoodProc","JPN","IND") = 6.36080312728882 ;
vcif("c_FoodProc","JPN","SSA") = 29.7410926818848 ;
vcif("c_FoodProc","JPN","ROW") = 2894.62622070312 ;
vcif("c_FoodProc","IND","USA") = 3496.47265625 ;
vcif("c_FoodProc","IND","EU_28") = 2666.1083984375 ;
vcif("c_FoodProc","IND","CHN") = 588.722229003906 ;
vcif("c_FoodProc","IND","JPN") = 721.496337890625 ;
vcif("c_FoodProc","IND","IND") = 7.00000009601354E-6 ;
vcif("c_FoodProc","IND","SSA") = 1362.32153320312 ;
vcif("c_FoodProc","IND","ROW") = 12828.69921875 ;
vcif("c_FoodProc","SSA","USA") = 881.992004394531 ;
vcif("c_FoodProc","SSA","EU_28") = 7947.53564453125 ;
vcif("c_FoodProc","SSA","CHN") = 1006.900390625 ;
vcif("c_FoodProc","SSA","JPN") = 363.638977050781 ;
vcif("c_FoodProc","SSA","IND") = 59.2830238342285 ;
vcif("c_FoodProc","SSA","SSA") = 8387.224609375 ;
vcif("c_FoodProc","SSA","ROW") = 3126.7392578125 ;
vcif("c_FoodProc","ROW","USA") = 62399.73046875 ;
vcif("c_FoodProc","ROW","EU_28") = 67528.171875 ;
vcif("c_FoodProc","ROW","CHN") = 31132.64453125 ;
vcif("c_FoodProc","ROW","JPN") = 23687.46875 ;
vcif("c_FoodProc","ROW","IND") = 12152.4140625 ;
vcif("c_FoodProc","ROW","SSA") = 14901.9541015625 ;
vcif("c_FoodProc","ROW","ROW") = 197131.5 ;
vcif("c_Energy","USA","USA") = 6.00000021222513E-6 ;
vcif("c_Energy","USA","EU_28") = 34718.6328125 ;
vcif("c_Energy","USA","CHN") = 3051.19970703125 ;
vcif("c_Energy","USA","JPN") = 4765.220703125 ;
vcif("c_Energy","USA","IND") = 1454.63696289062 ;
vcif("c_Energy","USA","SSA") = 5218.21533203125 ;
vcif("c_Energy","USA","ROW") = 129993.484375 ;
vcif("c_Energy","EU_28","USA") = 12906.9951171875 ;
vcif("c_Energy","EU_28","EU_28") = 159004.109375 ;
vcif("c_Energy","EU_28","CHN") = 1305.38330078125 ;
vcif("c_Energy","EU_28","JPN") = 266.149688720703 ;
vcif("c_Energy","EU_28","IND") = 414.734130859375 ;
vcif("c_Energy","EU_28","SSA") = 9105.125 ;
vcif("c_Energy","EU_28","ROW") = 56441.12890625 ;
vcif("c_Energy","CHN","USA") = 812.997985839844 ;
vcif("c_Energy","CHN","EU_28") = 2803.01342773438 ;
vcif("c_Energy","CHN","CHN") = 6.00000021222513E-6 ;
vcif("c_Energy","CHN","JPN") = 1964.03051757812 ;
vcif("c_Energy","CHN","IND") = 1365.2109375 ;
vcif("c_Energy","CHN","SSA") = 1576.25207519531 ;
vcif("c_Energy","CHN","ROW") = 34106.5234375 ;
vcif("c_Energy","JPN","USA") = 504.143585205078 ;
vcif("c_Energy","JPN","EU_28") = 171.384704589844 ;
vcif("c_Energy","JPN","CHN") = 1716.95129394531 ;
vcif("c_Energy","JPN","JPN") = 6.00000021222513E-6 ;
vcif("c_Energy","JPN","IND") = 204.263137817383 ;
vcif("c_Energy","JPN","SSA") = 54.0296897888184 ;
vcif("c_Energy","JPN","ROW") = 11642.9736328125 ;
vcif("c_Energy","IND","USA") = 4868.115234375 ;
vcif("c_Energy","IND","EU_28") = 4477.9794921875 ;
vcif("c_Energy","IND","CHN") = 549.72900390625 ;
vcif("c_Energy","IND","JPN") = 3245.82250976562 ;
vcif("c_Energy","IND","IND") = 6.00000021222513E-6 ;
vcif("c_Energy","IND","SSA") = 8402.87890625 ;
vcif("c_Energy","IND","ROW") = 26931.869140625 ;
vcif("c_Energy","SSA","USA") = 15308.748046875 ;
vcif("c_Energy","SSA","EU_28") = 60601.2890625 ;
vcif("c_Energy","SSA","CHN") = 43291.94921875 ;
vcif("c_Energy","SSA","JPN") = 5846.17626953125 ;
vcif("c_Energy","SSA","IND") = 29049.638671875 ;
vcif("c_Energy","SSA","SSA") = 19130.228515625 ;
vcif("c_Energy","SSA","ROW") = 40963.94921875 ;
vcif("c_Energy","ROW","USA") = 315070.6875 ;
vcif("c_Energy","ROW","EU_28") = 532006.375 ;
vcif("c_Energy","ROW","CHN") = 239672.890625 ;
vcif("c_Energy","ROW","JPN") = 229084.8125 ;
vcif("c_Energy","ROW","IND") = 144791 ;
vcif("c_Energy","ROW","SSA") = 22337.49609375 ;
vcif("c_Energy","ROW","ROW") = 662826.5625 ;
vcif("c_Textiles","USA","USA") = 3.00000010611257E-6 ;
vcif("c_Textiles","USA","EU_28") = 3464.56127929688 ;
vcif("c_Textiles","USA","CHN") = 2114.78295898438 ;
vcif("c_Textiles","USA","JPN") = 747.107116699219 ;
vcif("c_Textiles","USA","IND") = 225.8798828125 ;
vcif("c_Textiles","USA","SSA") = 386.080718994141 ;
vcif("c_Textiles","USA","ROW") = 18090.4140625 ;
vcif("c_Textiles","EU_28","USA") = 10464.0537109375 ;
vcif("c_Textiles","EU_28","EU_28") = 180441.9375 ;
vcif("c_Textiles","EU_28","CHN") = 6945.876953125 ;
vcif("c_Textiles","EU_28","JPN") = 4442.88818359375 ;
vcif("c_Textiles","EU_28","IND") = 661.686462402344 ;
vcif("c_Textiles","EU_28","SSA") = 2782.77368164062 ;
vcif("c_Textiles","EU_28","ROW") = 58236.76171875 ;
vcif("c_Textiles","CHN","USA") = 75981.125 ;
vcif("c_Textiles","CHN","EU_28") = 83847.515625 ;
vcif("c_Textiles","CHN","CHN") = 3.00000010611257E-6 ;
vcif("c_Textiles","CHN","JPN") = 34758.02734375 ;
vcif("c_Textiles","CHN","IND") = 4794.1376953125 ;
vcif("c_Textiles","CHN","SSA") = 18028.275390625 ;
vcif("c_Textiles","CHN","ROW") = 177821.21875 ;
vcif("c_Textiles","JPN","USA") = 744.755859375 ;
vcif("c_Textiles","JPN","EU_28") = 950.960632324219 ;
vcif("c_Textiles","JPN","CHN") = 4458.92578125 ;
vcif("c_Textiles","JPN","JPN") = 3.00000010611257E-6 ;
vcif("c_Textiles","JPN","IND") = 146.099075317383 ;
vcif("c_Textiles","JPN","SSA") = 254.770355224609 ;
vcif("c_Textiles","JPN","ROW") = 3871.34838867188 ;
vcif("c_Textiles","IND","USA") = 8318.5283203125 ;
vcif("c_Textiles","IND","EU_28") = 14797.31640625 ;
vcif("c_Textiles","IND","CHN") = 2718.24267578125 ;
vcif("c_Textiles","IND","JPN") = 560.69873046875 ;
vcif("c_Textiles","IND","IND") = 3.00000010611257E-6 ;
vcif("c_Textiles","IND","SSA") = 2472.23095703125 ;
vcif("c_Textiles","IND","ROW") = 14209.0693359375 ;
vcif("c_Textiles","SSA","USA") = 1266.37841796875 ;
vcif("c_Textiles","SSA","EU_28") = 1963.12524414062 ;
vcif("c_Textiles","SSA","CHN") = 341.786529541016 ;
vcif("c_Textiles","SSA","JPN") = 47.0181159973145 ;
vcif("c_Textiles","SSA","IND") = 64.7302627563477 ;
vcif("c_Textiles","SSA","SSA") = 2503.525390625 ;
vcif("c_Textiles","SSA","ROW") = 854.736450195312 ;
vcif("c_Textiles","ROW","USA") = 68311.8359375 ;
vcif("c_Textiles","ROW","EU_28") = 96599.28125 ;
vcif("c_Textiles","ROW","CHN") = 23253.173828125 ;
vcif("c_Textiles","ROW","JPN") = 12171.7734375 ;
vcif("c_Textiles","ROW","IND") = 2232.25219726562 ;
vcif("c_Textiles","ROW","SSA") = 3172.357421875 ;
vcif("c_Textiles","ROW","ROW") = 88734.7265625 ;
vcif("c_Chem","USA","USA") = 3.00000010611257E-6 ;
vcif("c_Chem","USA","EU_28") = 71267.8359375 ;
vcif("c_Chem","USA","CHN") = 20086.650390625 ;
vcif("c_Chem","USA","JPN") = 12441.8525390625 ;
vcif("c_Chem","USA","IND") = 4004.43212890625 ;
vcif("c_Chem","USA","SSA") = 2661.73974609375 ;
vcif("c_Chem","USA","ROW") = 154476.859375 ;
vcif("c_Chem","EU_28","USA") = 96497.8359375 ;
vcif("c_Chem","EU_28","EU_28") = 634334.6875 ;
vcif("c_Chem","EU_28","CHN") = 32570.947265625 ;
vcif("c_Chem","EU_28","JPN") = 19248.42578125 ;
vcif("c_Chem","EU_28","IND") = 7849.8994140625 ;
vcif("c_Chem","EU_28","SSA") = 15014.015625 ;
vcif("c_Chem","EU_28","ROW") = 244648.75 ;
vcif("c_Chem","CHN","USA") = 33343.171875 ;
vcif("c_Chem","CHN","EU_28") = 30695.015625 ;
vcif("c_Chem","CHN","CHN") = 3.00000010611257E-6 ;
vcif("c_Chem","CHN","JPN") = 14134.873046875 ;
vcif("c_Chem","CHN","IND") = 14085.8681640625 ;
vcif("c_Chem","CHN","SSA") = 9443.7158203125 ;
vcif("c_Chem","CHN","ROW") = 105007.5546875 ;
vcif("c_Chem","JPN","USA") = 12934.0224609375 ;
vcif("c_Chem","JPN","EU_28") = 12039.2548828125 ;
vcif("c_Chem","JPN","CHN") = 32125.31640625 ;
vcif("c_Chem","JPN","JPN") = 3.00000010611257E-6 ;
vcif("c_Chem","JPN","IND") = 1655.18981933594 ;
vcif("c_Chem","JPN","SSA") = 572.94921875 ;
vcif("c_Chem","JPN","ROW") = 53319.94921875 ;
vcif("c_Chem","IND","USA") = 9015.4697265625 ;
vcif("c_Chem","IND","EU_28") = 8597.47265625 ;
vcif("c_Chem","IND","CHN") = 2146.08666992188 ;
vcif("c_Chem","IND","JPN") = 1033.97229003906 ;
vcif("c_Chem","IND","IND") = 3.00000010611257E-6 ;
vcif("c_Chem","IND","SSA") = 5176.18212890625 ;
vcif("c_Chem","IND","ROW") = 20412.576171875 ;
vcif("c_Chem","SSA","USA") = 1273.96337890625 ;
vcif("c_Chem","SSA","EU_28") = 3120.57080078125 ;
vcif("c_Chem","SSA","CHN") = 582.640563964844 ;
vcif("c_Chem","SSA","JPN") = 229.557312011719 ;
vcif("c_Chem","SSA","IND") = 449.950866699219 ;
vcif("c_Chem","SSA","SSA") = 8113.1103515625 ;
vcif("c_Chem","SSA","ROW") = 2445.03442382812 ;
vcif("c_Chem","ROW","USA") = 103651.8671875 ;
vcif("c_Chem","ROW","EU_28") = 132756.015625 ;
vcif("c_Chem","ROW","CHN") = 134134.21875 ;
vcif("c_Chem","ROW","JPN") = 27001.171875 ;
vcif("c_Chem","ROW","IND") = 25754.146484375 ;
vcif("c_Chem","ROW","SSA") = 12602.05078125 ;
vcif("c_Chem","ROW","ROW") = 275515.46875 ;
vcif("c_Manuf","USA","USA") = 1.29999998534913E-5 ;
vcif("c_Manuf","USA","EU_28") = 141749.875 ;
vcif("c_Manuf","USA","CHN") = 95384.6875 ;
vcif("c_Manuf","USA","JPN") = 28995.01953125 ;
vcif("c_Manuf","USA","IND") = 11969.3037109375 ;
vcif("c_Manuf","USA","SSA") = 11460.330078125 ;
vcif("c_Manuf","USA","ROW") = 566991.8125 ;
vcif("c_Manuf","EU_28","USA") = 226570.265625 ;
vcif("c_Manuf","EU_28","EU_28") = 1877813.375 ;
vcif("c_Manuf","EU_28","CHN") = 194493.734375 ;
vcif("c_Manuf","EU_28","JPN") = 39701.6484375 ;
vcif("c_Manuf","EU_28","IND") = 42906.140625 ;
vcif("c_Manuf","EU_28","SSA") = 54947.37890625 ;
vcif("c_Manuf","EU_28","ROW") = 826725.9375 ;
vcif("c_Manuf","CHN","USA") = 339483.15625 ;
vcif("c_Manuf","CHN","EU_28") = 309737.375 ;
vcif("c_Manuf","CHN","CHN") = 1.29999998534913E-5 ;
vcif("c_Manuf","CHN","JPN") = 133930.46875 ;
vcif("c_Manuf","CHN","IND") = 49519.08203125 ;
vcif("c_Manuf","CHN","SSA") = 55475.375 ;
vcif("c_Manuf","CHN","ROW") = 815468.375 ;
vcif("c_Manuf","JPN","USA") = 111826.6875 ;
vcif("c_Manuf","JPN","EU_28") = 68314.4453125 ;
vcif("c_Manuf","JPN","CHN") = 179902.734375 ;
vcif("c_Manuf","JPN","JPN") = 1.29999998534913E-5 ;
vcif("c_Manuf","JPN","IND") = 7642.9521484375 ;
vcif("c_Manuf","JPN","SSA") = 7942.46826171875 ;
vcif("c_Manuf","JPN","ROW") = 281716.5625 ;
vcif("c_Manuf","IND","USA") = 14076.703125 ;
vcif("c_Manuf","IND","EU_28") = 21920.17578125 ;
vcif("c_Manuf","IND","CHN") = 7779.46435546875 ;
vcif("c_Manuf","IND","JPN") = 1719.58923339844 ;
vcif("c_Manuf","IND","IND") = 1.29999998534913E-5 ;
vcif("c_Manuf","IND","SSA") = 9296.2451171875 ;
vcif("c_Manuf","IND","ROW") = 64970.41796875 ;
vcif("c_Manuf","SSA","USA") = 7164.52587890625 ;
vcif("c_Manuf","SSA","EU_28") = 28529.50390625 ;
vcif("c_Manuf","SSA","CHN") = 24833.74609375 ;
vcif("c_Manuf","SSA","JPN") = 5790.64404296875 ;
vcif("c_Manuf","SSA","IND") = 8032.41259765625 ;
vcif("c_Manuf","SSA","SSA") = 26673.814453125 ;
vcif("c_Manuf","SSA","ROW") = 41906.62890625 ;
vcif("c_Manuf","ROW","USA") = 593697 ;
vcif("c_Manuf","ROW","EU_28") = 428616.0625 ;
vcif("c_Manuf","ROW","CHN") = 583465.6875 ;
vcif("c_Manuf","ROW","JPN") = 136752.796875 ;
vcif("c_Manuf","ROW","IND") = 86882.84375 ;
vcif("c_Manuf","ROW","SSA") = 35064.97265625 ;
vcif("c_Manuf","ROW","ROW") = 1032295.3125 ;
vcif("c_ForestFish","USA","USA") = 1.99999999495049E-6 ;
vcif("c_ForestFish","USA","EU_28") = 369.365539550781 ;
vcif("c_ForestFish","USA","CHN") = 1682.87475585938 ;
vcif("c_ForestFish","USA","JPN") = 568.917419433594 ;
vcif("c_ForestFish","USA","IND") = 51.9983825683594 ;
vcif("c_ForestFish","USA","SSA") = 15.9321165084839 ;
vcif("c_ForestFish","USA","ROW") = 1654.01000976562 ;
vcif("c_ForestFish","EU_28","USA") = 291.06640625 ;
vcif("c_ForestFish","EU_28","EU_28") = 11915.025390625 ;
vcif("c_ForestFish","EU_28","CHN") = 640.765197753906 ;
vcif("c_ForestFish","EU_28","JPN") = 108.024459838867 ;
vcif("c_ForestFish","EU_28","IND") = 51.5197372436523 ;
vcif("c_ForestFish","EU_28","SSA") = 32.3065185546875 ;
vcif("c_ForestFish","EU_28","ROW") = 1144.06176757812 ;
vcif("c_ForestFish","CHN","USA") = 104.208633422852 ;
vcif("c_ForestFish","CHN","EU_28") = 237.554641723633 ;
vcif("c_ForestFish","CHN","CHN") = 1.99999999495049E-6 ;
vcif("c_ForestFish","CHN","JPN") = 535.48583984375 ;
vcif("c_ForestFish","CHN","IND") = 30.2451248168945 ;
vcif("c_ForestFish","CHN","SSA") = 10.9846467971802 ;
vcif("c_ForestFish","CHN","ROW") = 1360.61279296875 ;
vcif("c_ForestFish","JPN","USA") = 138.117630004883 ;
vcif("c_ForestFish","JPN","EU_28") = 51.3134765625 ;
vcif("c_ForestFish","JPN","CHN") = 187.778350830078 ;
vcif("c_ForestFish","JPN","JPN") = 1.99999999495049E-6 ;
vcif("c_ForestFish","JPN","IND") = 5.57999324798584 ;
vcif("c_ForestFish","JPN","SSA") = 0.381796449422836 ;
vcif("c_ForestFish","JPN","ROW") = 603.518981933594 ;
vcif("c_ForestFish","IND","USA") = 69.3821411132812 ;
vcif("c_ForestFish","IND","EU_28") = 301.429382324219 ;
vcif("c_ForestFish","IND","CHN") = 60.3927459716797 ;
vcif("c_ForestFish","IND","JPN") = 11.0027084350586 ;
vcif("c_ForestFish","IND","IND") = 1.99999999495049E-6 ;
vcif("c_ForestFish","IND","SSA") = 7.64977359771729 ;
vcif("c_ForestFish","IND","ROW") = 395.278472900391 ;
vcif("c_ForestFish","SSA","USA") = 88.7225723266602 ;
vcif("c_ForestFish","SSA","EU_28") = 549.51025390625 ;
vcif("c_ForestFish","SSA","CHN") = 1798.61938476562 ;
vcif("c_ForestFish","SSA","JPN") = 31.8396396636963 ;
vcif("c_ForestFish","SSA","IND") = 162.048446655273 ;
vcif("c_ForestFish","SSA","SSA") = 121.566146850586 ;
vcif("c_ForestFish","SSA","ROW") = 495.920989990234 ;
vcif("c_ForestFish","ROW","USA") = 2528.736328125 ;
vcif("c_ForestFish","ROW","EU_28") = 6823.341796875 ;
vcif("c_ForestFish","ROW","CHN") = 9349.921875 ;
vcif("c_ForestFish","ROW","JPN") = 2227.16821289062 ;
vcif("c_ForestFish","ROW","IND") = 2212.32275390625 ;
vcif("c_ForestFish","ROW","SSA") = 125.803321838379 ;
vcif("c_ForestFish","ROW","ROW") = 7222.19384765625 ;
vcif("c_Svces","USA","USA") = 1.80000006366754E-5 ;
vcif("c_Svces","USA","EU_28") = 220246.625 ;
vcif("c_Svces","USA","CHN") = 37329.23828125 ;
vcif("c_Svces","USA","JPN") = 28677.2265625 ;
vcif("c_Svces","USA","IND") = 8458.7158203125 ;
vcif("c_Svces","USA","SSA") = 14790.28125 ;
vcif("c_Svces","USA","ROW") = 201464.109375 ;
vcif("c_Svces","EU_28","USA") = 177800.328125 ;
vcif("c_Svces","EU_28","EU_28") = 725869.1875 ;
vcif("c_Svces","EU_28","CHN") = 109730.6484375 ;
vcif("c_Svces","EU_28","JPN") = 50012.36328125 ;
vcif("c_Svces","EU_28","IND") = 21207.52734375 ;
vcif("c_Svces","EU_28","SSA") = 37762.453125 ;
vcif("c_Svces","EU_28","ROW") = 485420.25 ;
vcif("c_Svces","CHN","USA") = 18553.939453125 ;
vcif("c_Svces","CHN","EU_28") = 56274.5625 ;
vcif("c_Svces","CHN","CHN") = 1.80000006366754E-5 ;
vcif("c_Svces","CHN","JPN") = 8624.1650390625 ;
vcif("c_Svces","CHN","IND") = 1598.65637207031 ;
vcif("c_Svces","CHN","SSA") = 3953.73559570312 ;
vcif("c_Svces","CHN","ROW") = 57943.45703125 ;
vcif("c_Svces","JPN","USA") = 11268.4990234375 ;
vcif("c_Svces","JPN","EU_28") = 29512.2109375 ;
vcif("c_Svces","JPN","CHN") = 13282.0068359375 ;
vcif("c_Svces","JPN","JPN") = 1.80000006366754E-5 ;
vcif("c_Svces","JPN","IND") = 851.380126953125 ;
vcif("c_Svces","JPN","SSA") = 2480.17553710938 ;
vcif("c_Svces","JPN","ROW") = 32489.724609375 ;
vcif("c_Svces","IND","USA") = 17842.03125 ;
vcif("c_Svces","IND","EU_28") = 51619.51171875 ;
vcif("c_Svces","IND","CHN") = 10841.4287109375 ;
vcif("c_Svces","IND","JPN") = 3488.10791015625 ;
vcif("c_Svces","IND","IND") = 1.80000006366754E-5 ;
vcif("c_Svces","IND","SSA") = 3180.22045898438 ;
vcif("c_Svces","IND","ROW") = 40507.91796875 ;
vcif("c_Svces","SSA","USA") = 6320.0078125 ;
vcif("c_Svces","SSA","EU_28") = 14414.2568359375 ;
vcif("c_Svces","SSA","CHN") = 4071.11987304688 ;
vcif("c_Svces","SSA","JPN") = 1341.14208984375 ;
vcif("c_Svces","SSA","IND") = 447.081481933594 ;
vcif("c_Svces","SSA","SSA") = 857.256652832031 ;
vcif("c_Svces","SSA","ROW") = 14414.876953125 ;
vcif("c_Svces","ROW","USA") = 171300.171875 ;
vcif("c_Svces","ROW","EU_28") = 431258.34375 ;
vcif("c_Svces","ROW","CHN") = 125248.3828125 ;
vcif("c_Svces","ROW","JPN") = 49314.359375 ;
vcif("c_Svces","ROW","IND") = 16684.8671875 ;
vcif("c_Svces","ROW","SSA") = 26161.716796875 ;
vcif("c_Svces","ROW","ROW") = 369804.96875 ;
parameter vmsb(*,*,*) ;
vmsb("c_Rice","USA","USA") = 1.99999999495049E-6 ;
vmsb("c_Rice","USA","EU_28") = 47.4532585144043 ;
vmsb("c_Rice","USA","CHN") = 0.589172184467316 ;
vmsb("c_Rice","USA","JPN") = 511.474304199219 ;
vmsb("c_Rice","USA","IND") = 0.361682593822479 ;
vmsb("c_Rice","USA","SSA") = 58.1927490234375 ;
vmsb("c_Rice","USA","ROW") = 1783.55017089844 ;
vmsb("c_Rice","EU_28","USA") = 23.4914112091064 ;
vmsb("c_Rice","EU_28","EU_28") = 1460.42211914062 ;
vmsb("c_Rice","EU_28","CHN") = 0.682167649269104 ;
vmsb("c_Rice","EU_28","JPN") = 0.915513098239899 ;
vmsb("c_Rice","EU_28","IND") = 1.23742115497589 ;
vmsb("c_Rice","EU_28","SSA") = 8.86294460296631 ;
vmsb("c_Rice","EU_28","ROW") = 256.016387939453 ;
vmsb("c_Rice","CHN","USA") = 71.3915557861328 ;
vmsb("c_Rice","CHN","EU_28") = 165.220367431641 ;
vmsb("c_Rice","CHN","CHN") = 1.99999999495049E-6 ;
vmsb("c_Rice","CHN","JPN") = 53.0896072387695 ;
vmsb("c_Rice","CHN","IND") = 3.05946922302246 ;
vmsb("c_Rice","CHN","SSA") = 55.0607376098633 ;
vmsb("c_Rice","CHN","ROW") = 601.637573242188 ;
vmsb("c_Rice","JPN","USA") = 1.65671122074127 ;
vmsb("c_Rice","JPN","EU_28") = 4.56745290756226 ;
vmsb("c_Rice","JPN","CHN") = 2.16205763816833 ;
vmsb("c_Rice","JPN","JPN") = 1.99999999495049E-6 ;
vmsb("c_Rice","JPN","IND") = 0.0652073249220848 ;
vmsb("c_Rice","JPN","SSA") = 12.2281770706177 ;
vmsb("c_Rice","JPN","ROW") = 17.0183582305908 ;
vmsb("c_Rice","IND","USA") = 197.617706298828 ;
vmsb("c_Rice","IND","EU_28") = 501.805023193359 ;
vmsb("c_Rice","IND","CHN") = 14.0029802322388 ;
vmsb("c_Rice","IND","JPN") = 3.31445717811584 ;
vmsb("c_Rice","IND","IND") = 1.99999999495049E-6 ;
vmsb("c_Rice","IND","SSA") = 2280.63549804688 ;
vmsb("c_Rice","IND","ROW") = 6826.615234375 ;
vmsb("c_Rice","SSA","USA") = 9.88535690307617 ;
vmsb("c_Rice","SSA","EU_28") = 29.0337867736816 ;
vmsb("c_Rice","SSA","CHN") = 6.79317426681519 ;
vmsb("c_Rice","SSA","JPN") = 2.1332802772522 ;
vmsb("c_Rice","SSA","IND") = 0.652778506278992 ;
vmsb("c_Rice","SSA","SSA") = 183.97297668457 ;
vmsb("c_Rice","SSA","ROW") = 30.976749420166 ;
vmsb("c_Rice","ROW","USA") = 688.230590820312 ;
vmsb("c_Rice","ROW","EU_28") = 1329.93286132812 ;
vmsb("c_Rice","ROW","CHN") = 1366.12890625 ;
vmsb("c_Rice","ROW","JPN") = 404.322387695312 ;
vmsb("c_Rice","ROW","IND") = 7.55372190475464 ;
vmsb("c_Rice","ROW","SSA") = 5460.59033203125 ;
vmsb("c_Rice","ROW","ROW") = 7123.15478515625 ;
vmsb("c_Crops","USA","USA") = 7.00000009601354E-6 ;
vmsb("c_Crops","USA","EU_28") = 6596.9912109375 ;
vmsb("c_Crops","USA","CHN") = 21191.8125 ;
vmsb("c_Crops","USA","JPN") = 8197.55859375 ;
vmsb("c_Crops","USA","IND") = 1164.35229492188 ;
vmsb("c_Crops","USA","SSA") = 1413.31909179688 ;
vmsb("c_Crops","USA","ROW") = 43171.26953125 ;
vmsb("c_Crops","EU_28","USA") = 1115.13830566406 ;
vmsb("c_Crops","EU_28","EU_28") = 80284.7734375 ;
vmsb("c_Crops","EU_28","CHN") = 1099.94750976562 ;
vmsb("c_Crops","EU_28","JPN") = 329.511444091797 ;
vmsb("c_Crops","EU_28","IND") = 126.806930541992 ;
vmsb("c_Crops","EU_28","SSA") = 2110.10009765625 ;
vmsb("c_Crops","EU_28","ROW") = 25443.763671875 ;
vmsb("c_Crops","CHN","USA") = 868.77685546875 ;
vmsb("c_Crops","CHN","EU_28") = 1684.88525390625 ;
vmsb("c_Crops","CHN","CHN") = 7.00000009601354E-6 ;
vmsb("c_Crops","CHN","JPN") = 1613.19604492188 ;
vmsb("c_Crops","CHN","IND") = 410.444915771484 ;
vmsb("c_Crops","CHN","SSA") = 141.792388916016 ;
vmsb("c_Crops","CHN","ROW") = 11099.5322265625 ;
vmsb("c_Crops","JPN","USA") = 27.0134944915771 ;
vmsb("c_Crops","JPN","EU_28") = 36.4136695861816 ;
vmsb("c_Crops","JPN","CHN") = 111.803886413574 ;
vmsb("c_Crops","JPN","JPN") = 7.00000009601354E-6 ;
vmsb("c_Crops","JPN","IND") = 1.14479577541351 ;
vmsb("c_Crops","JPN","SSA") = 4.41443634033203 ;
vmsb("c_Crops","JPN","ROW") = 300.737731933594 ;
vmsb("c_Crops","IND","USA") = 817.507080078125 ;
vmsb("c_Crops","IND","EU_28") = 1505.044921875 ;
vmsb("c_Crops","IND","CHN") = 1725.52954101562 ;
vmsb("c_Crops","IND","JPN") = 153.192001342773 ;
vmsb("c_Crops","IND","IND") = 7.00000009601354E-6 ;
vmsb("c_Crops","IND","SSA") = 239.074340820312 ;
vmsb("c_Crops","IND","ROW") = 9468.24609375 ;
vmsb("c_Crops","SSA","USA") = 1591.25061035156 ;
vmsb("c_Crops","SSA","EU_28") = 9619.8681640625 ;
vmsb("c_Crops","SSA","CHN") = 2019.92492675781 ;
vmsb("c_Crops","SSA","JPN") = 661.046875 ;
vmsb("c_Crops","SSA","IND") = 2079.70947265625 ;
vmsb("c_Crops","SSA","SSA") = 3425.29077148438 ;
vmsb("c_Crops","SSA","ROW") = 9817.29296875 ;
vmsb("c_Crops","ROW","USA") = 31258.501953125 ;
vmsb("c_Crops","ROW","EU_28") = 39856.5 ;
vmsb("c_Crops","ROW","CHN") = 42508.32421875 ;
vmsb("c_Crops","ROW","JPN") = 9703.388671875 ;
vmsb("c_Crops","ROW","IND") = 5229.87158203125 ;
vmsb("c_Crops","ROW","SSA") = 4217.630859375 ;
vmsb("c_Crops","ROW","ROW") = 97766.3515625 ;
vmsb("c_Livestock","USA","USA") = 3.99999998990097E-6 ;
vmsb("c_Livestock","USA","EU_28") = 598.994873046875 ;
vmsb("c_Livestock","USA","CHN") = 1905.23107910156 ;
vmsb("c_Livestock","USA","JPN") = 127.736572265625 ;
vmsb("c_Livestock","USA","IND") = 18.4636859893799 ;
vmsb("c_Livestock","USA","SSA") = 26.7509593963623 ;
vmsb("c_Livestock","USA","ROW") = 2828.43505859375 ;
vmsb("c_Livestock","EU_28","USA") = 607.235290527344 ;
vmsb("c_Livestock","EU_28","EU_28") = 19812.14453125 ;
vmsb("c_Livestock","EU_28","CHN") = 2770.97607421875 ;
vmsb("c_Livestock","EU_28","JPN") = 163.524765014648 ;
vmsb("c_Livestock","EU_28","IND") = 47.3822937011719 ;
vmsb("c_Livestock","EU_28","SSA") = 202.27685546875 ;
vmsb("c_Livestock","EU_28","ROW") = 4986.64892578125 ;
vmsb("c_Livestock","CHN","USA") = 525.246154785156 ;
vmsb("c_Livestock","CHN","EU_28") = 1690.71228027344 ;
vmsb("c_Livestock","CHN","CHN") = 3.99999998990097E-6 ;
vmsb("c_Livestock","CHN","JPN") = 590.928283691406 ;
vmsb("c_Livestock","CHN","IND") = 399.510437011719 ;
vmsb("c_Livestock","CHN","SSA") = 140.907165527344 ;
vmsb("c_Livestock","CHN","ROW") = 3125.14721679688 ;
vmsb("c_Livestock","JPN","USA") = 5.13345766067505 ;
vmsb("c_Livestock","JPN","EU_28") = 21.625862121582 ;
vmsb("c_Livestock","JPN","CHN") = 37.4150428771973 ;
vmsb("c_Livestock","JPN","JPN") = 3.99999998990097E-6 ;
vmsb("c_Livestock","JPN","IND") = 0.0284327547997236 ;
vmsb("c_Livestock","JPN","SSA") = 0.29322212934494 ;
vmsb("c_Livestock","JPN","ROW") = 244.427536010742 ;
vmsb("c_Livestock","IND","USA") = 133.588897705078 ;
vmsb("c_Livestock","IND","EU_28") = 190.324600219727 ;
vmsb("c_Livestock","IND","CHN") = 38.2782974243164 ;
vmsb("c_Livestock","IND","JPN") = 30.701847076416 ;
vmsb("c_Livestock","IND","IND") = 3.99999998990097E-6 ;
vmsb("c_Livestock","IND","SSA") = 13.916130065918 ;
vmsb("c_Livestock","IND","ROW") = 277.064239501953 ;
vmsb("c_Livestock","SSA","USA") = 45.4557991027832 ;
vmsb("c_Livestock","SSA","EU_28") = 305.851867675781 ;
vmsb("c_Livestock","SSA","CHN") = 397.443634033203 ;
vmsb("c_Livestock","SSA","JPN") = 17.6986217498779 ;
vmsb("c_Livestock","SSA","IND") = 32.7357444763184 ;
vmsb("c_Livestock","SSA","SSA") = 643.400268554688 ;
vmsb("c_Livestock","SSA","ROW") = 1328.89282226562 ;
vmsb("c_Livestock","ROW","USA") = 4658.49755859375 ;
vmsb("c_Livestock","ROW","EU_28") = 3116.51171875 ;
vmsb("c_Livestock","ROW","CHN") = 5381.19287109375 ;
vmsb("c_Livestock","ROW","JPN") = 572.842834472656 ;
vmsb("c_Livestock","ROW","IND") = 385.136322021484 ;
vmsb("c_Livestock","ROW","SSA") = 163.791549682617 ;
vmsb("c_Livestock","ROW","ROW") = 9750.2607421875 ;
vmsb("c_FoodProc","USA","USA") = 7.00000009601354E-6 ;
vmsb("c_FoodProc","USA","EU_28") = 8483.3017578125 ;
vmsb("c_FoodProc","USA","CHN") = 6557.24853515625 ;
vmsb("c_FoodProc","USA","JPN") = 9516.5087890625 ;
vmsb("c_FoodProc","USA","IND") = 228.601272583008 ;
vmsb("c_FoodProc","USA","SSA") = 1409.44421386719 ;
vmsb("c_FoodProc","USA","ROW") = 62692.7265625 ;
vmsb("c_FoodProc","EU_28","USA") = 21843.99609375 ;
vmsb("c_FoodProc","EU_28","EU_28") = 305711.90625 ;
vmsb("c_FoodProc","EU_28","CHN") = 9658.466796875 ;
vmsb("c_FoodProc","EU_28","JPN") = 8400.6513671875 ;
vmsb("c_FoodProc","EU_28","IND") = 962.847473144531 ;
vmsb("c_FoodProc","EU_28","SSA") = 12261.1904296875 ;
vmsb("c_FoodProc","EU_28","ROW") = 92036.3359375 ;
vmsb("c_FoodProc","CHN","USA") = 6282.48876953125 ;
vmsb("c_FoodProc","CHN","EU_28") = 6950.74462890625 ;
vmsb("c_FoodProc","CHN","CHN") = 7.00000009601354E-6 ;
vmsb("c_FoodProc","CHN","JPN") = 8531.58203125 ;
vmsb("c_FoodProc","CHN","IND") = 211.515808105469 ;
vmsb("c_FoodProc","CHN","SSA") = 2157.0087890625 ;
vmsb("c_FoodProc","CHN","ROW") = 24773.267578125 ;
vmsb("c_FoodProc","JPN","USA") = 779.903564453125 ;
vmsb("c_FoodProc","JPN","EU_28") = 314.971710205078 ;
vmsb("c_FoodProc","JPN","CHN") = 516.175964355469 ;
vmsb("c_FoodProc","JPN","JPN") = 7.00000009601354E-6 ;
vmsb("c_FoodProc","JPN","IND") = 9.54459190368652 ;
vmsb("c_FoodProc","JPN","SSA") = 31.9624900817871 ;
vmsb("c_FoodProc","JPN","ROW") = 3211.76708984375 ;
vmsb("c_FoodProc","IND","USA") = 3508.13525390625 ;
vmsb("c_FoodProc","IND","EU_28") = 2801.93603515625 ;
vmsb("c_FoodProc","IND","CHN") = 640.067749023438 ;
vmsb("c_FoodProc","IND","JPN") = 738.712707519531 ;
vmsb("c_FoodProc","IND","IND") = 7.00000009601354E-6 ;
vmsb("c_FoodProc","IND","SSA") = 1618.04382324219 ;
vmsb("c_FoodProc","IND","ROW") = 14337.87109375 ;
vmsb("c_FoodProc","SSA","USA") = 896.760620117188 ;
vmsb("c_FoodProc","SSA","EU_28") = 8013.88623046875 ;
vmsb("c_FoodProc","SSA","CHN") = 1094.28100585938 ;
vmsb("c_FoodProc","SSA","JPN") = 385.16796875 ;
vmsb("c_FoodProc","SSA","IND") = 74.595100402832 ;
vmsb("c_FoodProc","SSA","SSA") = 8960.6962890625 ;
vmsb("c_FoodProc","SSA","ROW") = 3494.4111328125 ;
vmsb("c_FoodProc","ROW","USA") = 63327.515625 ;
vmsb("c_FoodProc","ROW","EU_28") = 74042.6796875 ;
vmsb("c_FoodProc","ROW","CHN") = 33260.10546875 ;
vmsb("c_FoodProc","ROW","JPN") = 26574.640625 ;
vmsb("c_FoodProc","ROW","IND") = 17975.736328125 ;
vmsb("c_FoodProc","ROW","SSA") = 16980.390625 ;
vmsb("c_FoodProc","ROW","ROW") = 210384.40625 ;
vmsb("c_Energy","USA","USA") = 6.00000021222513E-6 ;
vmsb("c_Energy","USA","EU_28") = 35046.9765625 ;
vmsb("c_Energy","USA","CHN") = 3134.26196289062 ;
vmsb("c_Energy","USA","JPN") = 4777.02587890625 ;
vmsb("c_Energy","USA","IND") = 1514.28784179688 ;
vmsb("c_Energy","USA","SSA") = 5578.17578125 ;
vmsb("c_Energy","USA","ROW") = 130973.015625 ;
vmsb("c_Energy","EU_28","USA") = 13077.244140625 ;
vmsb("c_Energy","EU_28","EU_28") = 159004.109375 ;
vmsb("c_Energy","EU_28","CHN") = 1345.90698242188 ;
vmsb("c_Energy","EU_28","JPN") = 268.788421630859 ;
vmsb("c_Energy","EU_28","IND") = 425.933898925781 ;
vmsb("c_Energy","EU_28","SSA") = 9713.3154296875 ;
vmsb("c_Energy","EU_28","ROW") = 57130.65234375 ;
vmsb("c_Energy","CHN","USA") = 817.528930664062 ;
vmsb("c_Energy","CHN","EU_28") = 2803.14135742188 ;
vmsb("c_Energy","CHN","CHN") = 6.00000021222513E-6 ;
vmsb("c_Energy","CHN","JPN") = 1968.36755371094 ;
vmsb("c_Energy","CHN","IND") = 1470.48669433594 ;
vmsb("c_Energy","CHN","SSA") = 1704.87182617188 ;
vmsb("c_Energy","CHN","ROW") = 34759.3828125 ;
vmsb("c_Energy","JPN","USA") = 511.453887939453 ;
vmsb("c_Energy","JPN","EU_28") = 172.726898193359 ;
vmsb("c_Energy","JPN","CHN") = 1798.65295410156 ;
vmsb("c_Energy","JPN","JPN") = 6.00000021222513E-6 ;
vmsb("c_Energy","JPN","IND") = 221.503448486328 ;
vmsb("c_Energy","JPN","SSA") = 55.9667053222656 ;
vmsb("c_Energy","JPN","ROW") = 11783.998046875 ;
vmsb("c_Energy","IND","USA") = 4923.98583984375 ;
vmsb("c_Energy","IND","EU_28") = 4540.69140625 ;
vmsb("c_Energy","IND","CHN") = 573.239440917969 ;
vmsb("c_Energy","IND","JPN") = 3263.70727539062 ;
vmsb("c_Energy","IND","IND") = 6.00000021222513E-6 ;
vmsb("c_Energy","IND","SSA") = 8708.75390625 ;
vmsb("c_Energy","IND","ROW") = 28001.814453125 ;
vmsb("c_Energy","SSA","USA") = 15308.748046875 ;
vmsb("c_Energy","SSA","EU_28") = 60601.34765625 ;
vmsb("c_Energy","SSA","CHN") = 43296.90234375 ;
vmsb("c_Energy","SSA","JPN") = 5846.18212890625 ;
vmsb("c_Energy","SSA","IND") = 29178.39453125 ;
vmsb("c_Energy","SSA","SSA") = 19417.703125 ;
vmsb("c_Energy","SSA","ROW") = 41091.04296875 ;
vmsb("c_Energy","ROW","USA") = 315282.84375 ;
vmsb("c_Energy","ROW","EU_28") = 533336.4375 ;
vmsb("c_Energy","ROW","CHN") = 240762.8125 ;
vmsb("c_Energy","ROW","JPN") = 229252.796875 ;
vmsb("c_Energy","ROW","IND") = 146528.546875 ;
vmsb("c_Energy","ROW","SSA") = 22846.419921875 ;
vmsb("c_Energy","ROW","ROW") = 670839.3125 ;
vmsb("c_Textiles","USA","USA") = 3.00000010611257E-6 ;
vmsb("c_Textiles","USA","EU_28") = 3695.5771484375 ;
vmsb("c_Textiles","USA","CHN") = 2274.07080078125 ;
vmsb("c_Textiles","USA","JPN") = 816.252319335938 ;
vmsb("c_Textiles","USA","IND") = 249.937881469727 ;
vmsb("c_Textiles","USA","SSA") = 464.188751220703 ;
vmsb("c_Textiles","USA","ROW") = 18524.5859375 ;
vmsb("c_Textiles","EU_28","USA") = 11266.5322265625 ;
vmsb("c_Textiles","EU_28","EU_28") = 180441.9375 ;
vmsb("c_Textiles","EU_28","CHN") = 7696.15576171875 ;
vmsb("c_Textiles","EU_28","JPN") = 4927.61181640625 ;
vmsb("c_Textiles","EU_28","IND") = 737.233154296875 ;
vmsb("c_Textiles","EU_28","SSA") = 3281.33740234375 ;
vmsb("c_Textiles","EU_28","ROW") = 60548.01171875 ;
vmsb("c_Textiles","CHN","USA") = 84482.96875 ;
vmsb("c_Textiles","CHN","EU_28") = 92498.046875 ;
vmsb("c_Textiles","CHN","CHN") = 3.00000010611257E-6 ;
vmsb("c_Textiles","CHN","JPN") = 37679.52734375 ;
vmsb("c_Textiles","CHN","IND") = 5394.22314453125 ;
vmsb("c_Textiles","CHN","SSA") = 22064.671875 ;
vmsb("c_Textiles","CHN","ROW") = 197723.71875 ;
vmsb("c_Textiles","JPN","USA") = 785.558288574219 ;
vmsb("c_Textiles","JPN","EU_28") = 1007.10705566406 ;
vmsb("c_Textiles","JPN","CHN") = 4866.53857421875 ;
vmsb("c_Textiles","JPN","JPN") = 3.00000010611257E-6 ;
vmsb("c_Textiles","JPN","IND") = 162.008743286133 ;
vmsb("c_Textiles","JPN","SSA") = 272.6591796875 ;
vmsb("c_Textiles","JPN","ROW") = 4069.34375 ;
vmsb("c_Textiles","IND","USA") = 9065.6328125 ;
vmsb("c_Textiles","IND","EU_28") = 15793.2568359375 ;
vmsb("c_Textiles","IND","CHN") = 2850.5126953125 ;
vmsb("c_Textiles","IND","JPN") = 568.46728515625 ;
vmsb("c_Textiles","IND","IND") = 3.00000010611257E-6 ;
vmsb("c_Textiles","IND","SSA") = 3012.73388671875 ;
vmsb("c_Textiles","IND","ROW") = 15438.634765625 ;
vmsb("c_Textiles","SSA","USA") = 1271.03234863281 ;
vmsb("c_Textiles","SSA","EU_28") = 1969.00866699219 ;
vmsb("c_Textiles","SSA","CHN") = 359.916809082031 ;
vmsb("c_Textiles","SSA","JPN") = 48.6513328552246 ;
vmsb("c_Textiles","SSA","IND") = 69.6247100830078 ;
vmsb("c_Textiles","SSA","SSA") = 2594.76342773438 ;
vmsb("c_Textiles","SSA","ROW") = 899.426696777344 ;
vmsb("c_Textiles","ROW","USA") = 73652.6171875 ;
vmsb("c_Textiles","ROW","EU_28") = 98431.1015625 ;
vmsb("c_Textiles","ROW","CHN") = 24326.38671875 ;
vmsb("c_Textiles","ROW","JPN") = 12457.0107421875 ;
vmsb("c_Textiles","ROW","IND") = 2435.74682617188 ;
vmsb("c_Textiles","ROW","SSA") = 3799.525390625 ;
vmsb("c_Textiles","ROW","ROW") = 94541.890625 ;
vmsb("c_Chem","USA","USA") = 3.00000010611257E-6 ;
vmsb("c_Chem","USA","EU_28") = 72721.2265625 ;
vmsb("c_Chem","USA","CHN") = 21277.591796875 ;
vmsb("c_Chem","USA","JPN") = 12616.5263671875 ;
vmsb("c_Chem","USA","IND") = 4319.1318359375 ;
vmsb("c_Chem","USA","SSA") = 2817.98754882812 ;
vmsb("c_Chem","USA","ROW") = 157258.65625 ;
vmsb("c_Chem","EU_28","USA") = 97708.0234375 ;
vmsb("c_Chem","EU_28","EU_28") = 634334.6875 ;
vmsb("c_Chem","EU_28","CHN") = 34489.08203125 ;
vmsb("c_Chem","EU_28","JPN") = 19473.63671875 ;
vmsb("c_Chem","EU_28","IND") = 8512.462890625 ;
vmsb("c_Chem","EU_28","SSA") = 15708.2275390625 ;
vmsb("c_Chem","EU_28","ROW") = 251668.0625 ;
vmsb("c_Chem","CHN","USA") = 34337.84765625 ;
vmsb("c_Chem","CHN","EU_28") = 32113.041015625 ;
vmsb("c_Chem","CHN","CHN") = 3.00000010611257E-6 ;
vmsb("c_Chem","CHN","JPN") = 14157.7548828125 ;
vmsb("c_Chem","CHN","IND") = 15155.4462890625 ;
vmsb("c_Chem","CHN","SSA") = 10452.8447265625 ;
vmsb("c_Chem","CHN","ROW") = 109774.0625 ;
vmsb("c_Chem","JPN","USA") = 13238.966796875 ;
vmsb("c_Chem","JPN","EU_28") = 12496.193359375 ;
vmsb("c_Chem","JPN","CHN") = 34022.609375 ;
vmsb("c_Chem","JPN","JPN") = 3.00000010611257E-6 ;
vmsb("c_Chem","JPN","IND") = 1792.58093261719 ;
vmsb("c_Chem","JPN","SSA") = 617.902648925781 ;
vmsb("c_Chem","JPN","ROW") = 55320.6484375 ;
vmsb("c_Chem","IND","USA") = 9060.3974609375 ;
vmsb("c_Chem","IND","EU_28") = 8867.4599609375 ;
vmsb("c_Chem","IND","CHN") = 2253.84985351562 ;
vmsb("c_Chem","IND","JPN") = 1036.63598632812 ;
vmsb("c_Chem","IND","IND") = 3.00000010611257E-6 ;
vmsb("c_Chem","IND","SSA") = 5485.02001953125 ;
vmsb("c_Chem","IND","ROW") = 21285.97265625 ;
vmsb("c_Chem","SSA","USA") = 1280.34582519531 ;
vmsb("c_Chem","SSA","EU_28") = 3126.21728515625 ;
vmsb("c_Chem","SSA","CHN") = 611.920593261719 ;
vmsb("c_Chem","SSA","JPN") = 229.612503051758 ;
vmsb("c_Chem","SSA","IND") = 487.030853271484 ;
vmsb("c_Chem","SSA","SSA") = 8417.54296875 ;
vmsb("c_Chem","SSA","ROW") = 2539.10961914062 ;
vmsb("c_Chem","ROW","USA") = 104186.15625 ;
vmsb("c_Chem","ROW","EU_28") = 134312.859375 ;
vmsb("c_Chem","ROW","CHN") = 138741.546875 ;
vmsb("c_Chem","ROW","JPN") = 27255.59765625 ;
vmsb("c_Chem","ROW","IND") = 27575.009765625 ;
vmsb("c_Chem","ROW","SSA") = 13363.6591796875 ;
vmsb("c_Chem","ROW","ROW") = 282162.59375 ;
vmsb("c_Manuf","USA","USA") = 1.29999998534913E-5 ;
vmsb("c_Manuf","USA","EU_28") = 144281.625 ;
vmsb("c_Manuf","USA","CHN") = 101213.3203125 ;
vmsb("c_Manuf","USA","JPN") = 29083.876953125 ;
vmsb("c_Manuf","USA","IND") = 12857.2763671875 ;
vmsb("c_Manuf","USA","SSA") = 12461.6884765625 ;
vmsb("c_Manuf","USA","ROW") = 576269.75 ;
vmsb("c_Manuf","EU_28","USA") = 228632.265625 ;
vmsb("c_Manuf","EU_28","EU_28") = 1877813.375 ;
vmsb("c_Manuf","EU_28","CHN") = 211963.609375 ;
vmsb("c_Manuf","EU_28","JPN") = 39808.16796875 ;
vmsb("c_Manuf","EU_28","IND") = 46644.76171875 ;
vmsb("c_Manuf","EU_28","SSA") = 58821.9921875 ;
vmsb("c_Manuf","EU_28","ROW") = 853135.9375 ;
vmsb("c_Manuf","CHN","USA") = 342644.15625 ;
vmsb("c_Manuf","CHN","EU_28") = 314840 ;
vmsb("c_Manuf","CHN","CHN") = 1.29999998534913E-5 ;
vmsb("c_Manuf","CHN","JPN") = 134055.828125 ;
vmsb("c_Manuf","CHN","IND") = 52016.5390625 ;
vmsb("c_Manuf","CHN","SSA") = 61658.78515625 ;
vmsb("c_Manuf","CHN","ROW") = 845003.1875 ;
vmsb("c_Manuf","JPN","USA") = 112965.4921875 ;
vmsb("c_Manuf","JPN","EU_28") = 70265.4765625 ;
vmsb("c_Manuf","JPN","CHN") = 190685.234375 ;
vmsb("c_Manuf","JPN","JPN") = 1.29999998534913E-5 ;
vmsb("c_Manuf","JPN","IND") = 8194.052734375 ;
vmsb("c_Manuf","JPN","SSA") = 8911.548828125 ;
vmsb("c_Manuf","JPN","ROW") = 294776.21875 ;
vmsb("c_Manuf","IND","USA") = 14133.876953125 ;
vmsb("c_Manuf","IND","EU_28") = 22098.41015625 ;
vmsb("c_Manuf","IND","CHN") = 7916.080078125 ;
vmsb("c_Manuf","IND","JPN") = 1722.91516113281 ;
vmsb("c_Manuf","IND","IND") = 1.29999998534913E-5 ;
vmsb("c_Manuf","IND","SSA") = 10290.146484375 ;
vmsb("c_Manuf","IND","ROW") = 67929.46875 ;
vmsb("c_Manuf","SSA","USA") = 7165.6552734375 ;
vmsb("c_Manuf","SSA","EU_28") = 28540.9765625 ;
vmsb("c_Manuf","SSA","CHN") = 24941.39453125 ;
vmsb("c_Manuf","SSA","JPN") = 5796.314453125 ;
vmsb("c_Manuf","SSA","IND") = 8592.7158203125 ;
vmsb("c_Manuf","SSA","SSA") = 27511.978515625 ;
vmsb("c_Manuf","SSA","ROW") = 42579.38671875 ;
vmsb("c_Manuf","ROW","USA") = 594796.4375 ;
vmsb("c_Manuf","ROW","EU_28") = 430812.875 ;
vmsb("c_Manuf","ROW","CHN") = 593284.5 ;
vmsb("c_Manuf","ROW","JPN") = 137003.25 ;
vmsb("c_Manuf","ROW","IND") = 93289.21875 ;
vmsb("c_Manuf","ROW","SSA") = 38147.5625 ;
vmsb("c_Manuf","ROW","ROW") = 1057099.25 ;
vmsb("c_ForestFish","USA","USA") = 1.99999999495049E-6 ;
vmsb("c_ForestFish","USA","EU_28") = 389.545593261719 ;
vmsb("c_ForestFish","USA","CHN") = 1707.62915039062 ;
vmsb("c_ForestFish","USA","JPN") = 571.744995117188 ;
vmsb("c_ForestFish","USA","IND") = 56.5695915222168 ;
vmsb("c_ForestFish","USA","SSA") = 16.1236515045166 ;
vmsb("c_ForestFish","USA","ROW") = 1672.51000976562 ;
vmsb("c_ForestFish","EU_28","USA") = 291.761657714844 ;
vmsb("c_ForestFish","EU_28","EU_28") = 11915.025390625 ;
vmsb("c_ForestFish","EU_28","CHN") = 662.681823730469 ;
vmsb("c_ForestFish","EU_28","JPN") = 111.30216217041 ;
vmsb("c_ForestFish","EU_28","IND") = 56.1709518432617 ;
vmsb("c_ForestFish","EU_28","SSA") = 35.460994720459 ;
vmsb("c_ForestFish","EU_28","ROW") = 1193.62976074219 ;
vmsb("c_ForestFish","CHN","USA") = 104.384262084961 ;
vmsb("c_ForestFish","CHN","EU_28") = 247.327423095703 ;
vmsb("c_ForestFish","CHN","CHN") = 1.99999999495049E-6 ;
vmsb("c_ForestFish","CHN","JPN") = 561.789489746094 ;
vmsb("c_ForestFish","CHN","IND") = 34.6709518432617 ;
vmsb("c_ForestFish","CHN","SSA") = 11.2277708053589 ;
vmsb("c_ForestFish","CHN","ROW") = 1463.169921875 ;
vmsb("c_ForestFish","JPN","USA") = 138.482604980469 ;
vmsb("c_ForestFish","JPN","EU_28") = 51.6713409423828 ;
vmsb("c_ForestFish","JPN","CHN") = 203.01904296875 ;
vmsb("c_ForestFish","JPN","JPN") = 1.99999999495049E-6 ;
vmsb("c_ForestFish","JPN","IND") = 6.39464521408081 ;
vmsb("c_ForestFish","JPN","SSA") = 0.386095494031906 ;
vmsb("c_ForestFish","JPN","ROW") = 623.788879394531 ;
vmsb("c_ForestFish","IND","USA") = 69.4139404296875 ;
vmsb("c_ForestFish","IND","EU_28") = 309.899566650391 ;
vmsb("c_ForestFish","IND","CHN") = 66.3542175292969 ;
vmsb("c_ForestFish","IND","JPN") = 11.2260389328003 ;
vmsb("c_ForestFish","IND","IND") = 1.99999999495049E-6 ;
vmsb("c_ForestFish","IND","SSA") = 7.98062038421631 ;
vmsb("c_ForestFish","IND","ROW") = 425.333953857422 ;
vmsb("c_ForestFish","SSA","USA") = 88.7226715087891 ;
vmsb("c_ForestFish","SSA","EU_28") = 551.710021972656 ;
vmsb("c_ForestFish","SSA","CHN") = 1801.55029296875 ;
vmsb("c_ForestFish","SSA","JPN") = 32.1234550476074 ;
vmsb("c_ForestFish","SSA","IND") = 173.148468017578 ;
vmsb("c_ForestFish","SSA","SSA") = 126.867340087891 ;
vmsb("c_ForestFish","SSA","ROW") = 503.9130859375 ;
vmsb("c_ForestFish","ROW","USA") = 2529.81274414062 ;
vmsb("c_ForestFish","ROW","EU_28") = 6957.03564453125 ;
vmsb("c_ForestFish","ROW","CHN") = 9425.9794921875 ;
vmsb("c_ForestFish","ROW","JPN") = 2293.57666015625 ;
vmsb("c_ForestFish","ROW","IND") = 2395.63525390625 ;
vmsb("c_ForestFish","ROW","SSA") = 130.860122680664 ;
vmsb("c_ForestFish","ROW","ROW") = 7470.25 ;
vmsb("c_Svces","USA","USA") = 1.80000006366754E-5 ;
vmsb("c_Svces","USA","EU_28") = 220246.625 ;
vmsb("c_Svces","USA","CHN") = 37329.23828125 ;
vmsb("c_Svces","USA","JPN") = 28677.2265625 ;
vmsb("c_Svces","USA","IND") = 8458.7158203125 ;
vmsb("c_Svces","USA","SSA") = 14790.28125 ;
vmsb("c_Svces","USA","ROW") = 201464.109375 ;
vmsb("c_Svces","EU_28","USA") = 177800.328125 ;
vmsb("c_Svces","EU_28","EU_28") = 725869.1875 ;
vmsb("c_Svces","EU_28","CHN") = 109730.6484375 ;
vmsb("c_Svces","EU_28","JPN") = 50012.36328125 ;
vmsb("c_Svces","EU_28","IND") = 21207.52734375 ;
vmsb("c_Svces","EU_28","SSA") = 37762.453125 ;
vmsb("c_Svces","EU_28","ROW") = 485420.25 ;
vmsb("c_Svces","CHN","USA") = 18553.939453125 ;
vmsb("c_Svces","CHN","EU_28") = 56274.5625 ;
vmsb("c_Svces","CHN","CHN") = 1.80000006366754E-5 ;
vmsb("c_Svces","CHN","JPN") = 8624.1650390625 ;
vmsb("c_Svces","CHN","IND") = 1598.65637207031 ;
vmsb("c_Svces","CHN","SSA") = 3953.73559570312 ;
vmsb("c_Svces","CHN","ROW") = 57943.45703125 ;
vmsb("c_Svces","JPN","USA") = 11268.4990234375 ;
vmsb("c_Svces","JPN","EU_28") = 29512.2109375 ;
vmsb("c_Svces","JPN","CHN") = 13282.0068359375 ;
vmsb("c_Svces","JPN","JPN") = 1.80000006366754E-5 ;
vmsb("c_Svces","JPN","IND") = 851.380126953125 ;
vmsb("c_Svces","JPN","SSA") = 2480.17553710938 ;
vmsb("c_Svces","JPN","ROW") = 32489.724609375 ;
vmsb("c_Svces","IND","USA") = 17842.03125 ;
vmsb("c_Svces","IND","EU_28") = 51619.51171875 ;
vmsb("c_Svces","IND","CHN") = 10841.4287109375 ;
vmsb("c_Svces","IND","JPN") = 3488.10791015625 ;
vmsb("c_Svces","IND","IND") = 1.80000006366754E-5 ;
vmsb("c_Svces","IND","SSA") = 3180.22045898438 ;
vmsb("c_Svces","IND","ROW") = 40507.91796875 ;
vmsb("c_Svces","SSA","USA") = 6320.0078125 ;
vmsb("c_Svces","SSA","EU_28") = 14414.2568359375 ;
vmsb("c_Svces","SSA","CHN") = 4071.11987304688 ;
vmsb("c_Svces","SSA","JPN") = 1341.14208984375 ;
vmsb("c_Svces","SSA","IND") = 447.081481933594 ;
vmsb("c_Svces","SSA","SSA") = 857.256652832031 ;
vmsb("c_Svces","SSA","ROW") = 14414.876953125 ;
vmsb("c_Svces","ROW","USA") = 171300.171875 ;
vmsb("c_Svces","ROW","EU_28") = 431258.34375 ;
vmsb("c_Svces","ROW","CHN") = 125248.3828125 ;
vmsb("c_Svces","ROW","JPN") = 49314.359375 ;
vmsb("c_Svces","ROW","IND") = 16684.8671875 ;
vmsb("c_Svces","ROW","SSA") = 26161.716796875 ;
vmsb("c_Svces","ROW","ROW") = 369804.96875 ;
parameter vtwr(*,*,*,*) ;
vtwr("c_Svces","c_Rice","USA","EU_28") = 3.17320346832275 ;
vtwr("c_Svces","c_Rice","USA","CHN") = 0.0233486853539944 ;
vtwr("c_Svces","c_Rice","USA","JPN") = 21.870044708252 ;
vtwr("c_Svces","c_Rice","USA","IND") = 0.0194721613079309 ;
vtwr("c_Svces","c_Rice","USA","SSA") = 4.42584276199341 ;
vtwr("c_Svces","c_Rice","USA","ROW") = 107.874382019043 ;
vtwr("c_Svces","c_Rice","EU_28","USA") = 1.79966771602631 ;
vtwr("c_Svces","c_Rice","EU_28","EU_28") = 62.2275543212891 ;
vtwr("c_Svces","c_Rice","EU_28","CHN") = 0.0134056312963367 ;
vtwr("c_Svces","c_Rice","EU_28","JPN") = 0.029855877161026 ;
vtwr("c_Svces","c_Rice","EU_28","IND") = 0.0957623645663261 ;
vtwr("c_Svces","c_Rice","EU_28","SSA") = 0.638514697551727 ;
vtwr("c_Svces","c_Rice","EU_28","ROW") = 18.1098518371582 ;
vtwr("c_Svces","c_Rice","CHN","USA") = 0.38409948348999 ;
vtwr("c_Svces","c_Rice","CHN","EU_28") = 0.0503732673823833 ;
vtwr("c_Svces","c_Rice","CHN","JPN") = 0.05762804672122 ;
vtwr("c_Svces","c_Rice","CHN","SSA") = 3.42109131813049 ;
vtwr("c_Svces","c_Rice","CHN","ROW") = 30.002571105957 ;
vtwr("c_Svces","c_Rice","JPN","USA") = 0.0366537533700466 ;
vtwr("c_Svces","c_Rice","JPN","EU_28") = 0.117797449231148 ;
vtwr("c_Svces","c_Rice","JPN","CHN") = 0.03857197239995 ;
vtwr("c_Svces","c_Rice","JPN","IND") = 0.0012589996913448 ;
vtwr("c_Svces","c_Rice","JPN","SSA") = 0.968632817268372 ;
vtwr("c_Svces","c_Rice","JPN","ROW") = 1.02619087696075 ;
vtwr("c_Svces","c_Rice","IND","USA") = 15.7325944900513 ;
vtwr("c_Svces","c_Rice","IND","EU_28") = 37.4650650024414 ;
vtwr("c_Svces","c_Rice","IND","CHN") = 0.000173000225913711 ;
vtwr("c_Svces","c_Rice","IND","JPN") = 0.0389630012214184 ;
vtwr("c_Svces","c_Rice","IND","SSA") = 178.012222290039 ;
vtwr("c_Svces","c_Rice","IND","ROW") = 511.539154052734 ;
vtwr("c_Svces","c_Rice","SSA","USA") = 0.138503223657608 ;
vtwr("c_Svces","c_Rice","SSA","EU_28") = 0.0175136923789978 ;
vtwr("c_Svces","c_Rice","SSA","CHN") = 0.000806418247520924 ;
vtwr("c_Svces","c_Rice","SSA","JPN") = 0.000358071352820843 ;
vtwr("c_Svces","c_Rice","SSA","IND") = 0.000159119270392694 ;
vtwr("c_Svces","c_Rice","SSA","SSA") = 15.3770704269409 ;
vtwr("c_Svces","c_Rice","SSA","ROW") = 0.0315874069929123 ;
vtwr("c_Svces","c_Rice","ROW","USA") = 50.9661026000977 ;
vtwr("c_Svces","c_Rice","ROW","EU_28") = 81.5845718383789 ;
vtwr("c_Svces","c_Rice","ROW","CHN") = 109.589683532715 ;
vtwr("c_Svces","c_Rice","ROW","JPN") = 15.3684520721436 ;
vtwr("c_Svces","c_Rice","ROW","IND") = 0.0957744494080544 ;
vtwr("c_Svces","c_Rice","ROW","SSA") = 398.422729492188 ;
vtwr("c_Svces","c_Rice","ROW","ROW") = 535.742248535156 ;
vtwr("c_Svces","c_Crops","USA","EU_28") = 348.145874023438 ;
vtwr("c_Svces","c_Crops","USA","CHN") = 1621.31604003906 ;
vtwr("c_Svces","c_Crops","USA","JPN") = 690.671569824219 ;
vtwr("c_Svces","c_Crops","USA","IND") = 38.5673980712891 ;
vtwr("c_Svces","c_Crops","USA","SSA") = 149.371383666992 ;
vtwr("c_Svces","c_Crops","USA","ROW") = 2598.61254882812 ;
vtwr("c_Svces","c_Crops","EU_28","USA") = 91.4629898071289 ;
vtwr("c_Svces","c_Crops","EU_28","EU_28") = 7089.599609375 ;
vtwr("c_Svces","c_Crops","EU_28","CHN") = 72.0612030029297 ;
vtwr("c_Svces","c_Crops","EU_28","JPN") = 26.8301677703857 ;
vtwr("c_Svces","c_Crops","EU_28","IND") = 7.22703313827515 ;
vtwr("c_Svces","c_Crops","EU_28","SSA") = 212.578506469727 ;
vtwr("c_Svces","c_Crops","EU_28","ROW") = 2453.583984375 ;
vtwr("c_Svces","c_Crops","CHN","USA") = 62.5718460083008 ;
vtwr("c_Svces","c_Crops","CHN","EU_28") = 95.0224990844727 ;
vtwr("c_Svces","c_Crops","CHN","JPN") = 166.157302856445 ;
vtwr("c_Svces","c_Crops","CHN","IND") = 26.0902404785156 ;
vtwr("c_Svces","c_Crops","CHN","SSA") = 10.091893196106 ;
vtwr("c_Svces","c_Crops","CHN","ROW") = 1204.39221191406 ;
vtwr("c_Svces","c_Crops","JPN","USA") = 2.77381467819214 ;
vtwr("c_Svces","c_Crops","JPN","EU_28") = 2.13563919067383 ;
vtwr("c_Svces","c_Crops","JPN","CHN") = 5.03004932403564 ;
vtwr("c_Svces","c_Crops","JPN","IND") = 0.0325011163949966 ;
vtwr("c_Svces","c_Crops","JPN","SSA") = 0.390312045812607 ;
vtwr("c_Svces","c_Crops","JPN","ROW") = 29.2492179870605 ;
vtwr("c_Svces","c_Crops","IND","USA") = 39.6334838867188 ;
vtwr("c_Svces","c_Crops","IND","EU_28") = 83.3636932373047 ;
vtwr("c_Svces","c_Crops","IND","CHN") = 103.127227783203 ;
vtwr("c_Svces","c_Crops","IND","JPN") = 5.81482648849487 ;
vtwr("c_Svces","c_Crops","IND","SSA") = 18.8533458709717 ;
vtwr("c_Svces","c_Crops","IND","ROW") = 637.236694335938 ;
vtwr("c_Svces","c_Crops","SSA","USA") = 53.2894515991211 ;
vtwr("c_Svces","c_Crops","SSA","EU_28") = 799.286437988281 ;
vtwr("c_Svces","c_Crops","SSA","CHN") = 116.535758972168 ;
vtwr("c_Svces","c_Crops","SSA","JPN") = 35.6049690246582 ;
vtwr("c_Svces","c_Crops","SSA","IND") = 68.6519393920898 ;
vtwr("c_Svces","c_Crops","SSA","SSA") = 431.7041015625 ;
vtwr("c_Svces","c_Crops","SSA","ROW") = 563.0927734375 ;
vtwr("c_Svces","c_Crops","ROW","USA") = 2128.50244140625 ;
vtwr("c_Svces","c_Crops","ROW","EU_28") = 3474.96826171875 ;
vtwr("c_Svces","c_Crops","ROW","CHN") = 3683.576171875 ;
vtwr("c_Svces","c_Crops","ROW","JPN") = 903.010009765625 ;
vtwr("c_Svces","c_Crops","ROW","IND") = 232.710601806641 ;
vtwr("c_Svces","c_Crops","ROW","SSA") = 405.875885009766 ;
vtwr("c_Svces","c_Crops","ROW","ROW") = 8457.7744140625 ;
vtwr("c_Svces","c_Livestock","USA","EU_28") = 29.642370223999 ;
vtwr("c_Svces","c_Livestock","USA","CHN") = 97.132942199707 ;
vtwr("c_Svces","c_Livestock","USA","JPN") = 6.24981641769409 ;
vtwr("c_Svces","c_Livestock","USA","IND") = 0.574980974197388 ;
vtwr("c_Svces","c_Livestock","USA","SSA") = 7.0933666229248 ;
vtwr("c_Svces","c_Livestock","USA","ROW") = 214.291030883789 ;
vtwr("c_Svces","c_Livestock","EU_28","USA") = 21.7971038818359 ;
vtwr("c_Svces","c_Livestock","EU_28","EU_28") = 2140.69189453125 ;
vtwr("c_Svces","c_Livestock","EU_28","CHN") = 90.4942016601562 ;
vtwr("c_Svces","c_Livestock","EU_28","JPN") = 8.41027927398682 ;
vtwr("c_Svces","c_Livestock","EU_28","IND") = 2.21234774589539 ;
vtwr("c_Svces","c_Livestock","EU_28","SSA") = 28.77956199646 ;
vtwr("c_Svces","c_Livestock","EU_28","ROW") = 928.314453125 ;
vtwr("c_Svces","c_Livestock","CHN","USA") = 20.6430835723877 ;
vtwr("c_Svces","c_Livestock","CHN","EU_28") = 46.3700637817383 ;
vtwr("c_Svces","c_Livestock","CHN","JPN") = 19.5180072784424 ;
vtwr("c_Svces","c_Livestock","CHN","IND") = 14.8740949630737 ;
vtwr("c_Svces","c_Livestock","CHN","SSA") = 3.74693179130554 ;
vtwr("c_Svces","c_Livestock","CHN","ROW") = 328.523468017578 ;
vtwr("c_Svces","c_Livestock","JPN","USA") = 0.183981463313103 ;
vtwr("c_Svces","c_Livestock","JPN","EU_28") = 1.03669416904449 ;
vtwr("c_Svces","c_Livestock","JPN","CHN") = 1.50743401050568 ;
vtwr("c_Svces","c_Livestock","JPN","IND") = 0.00049900496378541 ;
vtwr("c_Svces","c_Livestock","JPN","SSA") = 0.00734365778043866 ;
vtwr("c_Svces","c_Livestock","JPN","ROW") = 11.6431169509888 ;
vtwr("c_Svces","c_Livestock","IND","USA") = 4.47623634338379 ;
vtwr("c_Svces","c_Livestock","IND","EU_28") = 5.87439918518066 ;
vtwr("c_Svces","c_Livestock","IND","CHN") = 0.421524733304977 ;
vtwr("c_Svces","c_Livestock","IND","JPN") = 2.09960246086121 ;
vtwr("c_Svces","c_Livestock","IND","SSA") = 0.70749694108963 ;
vtwr("c_Svces","c_Livestock","IND","ROW") = 10.4695615768433 ;
vtwr("c_Svces","c_Livestock","SSA","USA") = 1.52082931995392 ;
vtwr("c_Svces","c_Livestock","SSA","EU_28") = 10.3534212112427 ;
vtwr("c_Svces","c_Livestock","SSA","CHN") = 12.6508836746216 ;
vtwr("c_Svces","c_Livestock","SSA","JPN") = 0.534889817237854 ;
vtwr("c_Svces","c_Livestock","SSA","IND") = 1.06577706336975 ;
vtwr("c_Svces","c_Livestock","SSA","SSA") = 247.115524291992 ;
vtwr("c_Svces","c_Livestock","SSA","ROW") = 119.894721984863 ;
vtwr("c_Svces","c_Livestock","ROW","USA") = 54.1585578918457 ;
vtwr("c_Svces","c_Livestock","ROW","EU_28") = 92.6028823852539 ;
vtwr("c_Svces","c_Livestock","ROW","CHN") = 499.565216064453 ;
vtwr("c_Svces","c_Livestock","ROW","JPN") = 34.4627952575684 ;
vtwr("c_Svces","c_Livestock","ROW","IND") = 11.0628700256348 ;
vtwr("c_Svces","c_Livestock","ROW","SSA") = 17.4231834411621 ;
vtwr("c_Svces","c_Livestock","ROW","ROW") = 2379.0107421875 ;
vtwr("c_Svces","c_FoodProc","USA","EU_28") = 385.810333251953 ;
vtwr("c_Svces","c_FoodProc","USA","CHN") = 336.952972412109 ;
vtwr("c_Svces","c_FoodProc","USA","JPN") = 357.148834228516 ;
vtwr("c_Svces","c_FoodProc","USA","IND") = 6.75543832778931 ;
vtwr("c_Svces","c_FoodProc","USA","SSA") = 55.0185050964355 ;
vtwr("c_Svces","c_FoodProc","USA","ROW") = 2143.1083984375 ;
vtwr("c_Svces","c_FoodProc","EU_28","USA") = 1090.935546875 ;
vtwr("c_Svces","c_FoodProc","EU_28","EU_28") = 10195.447265625 ;
vtwr("c_Svces","c_FoodProc","EU_28","CHN") = 391.278076171875 ;
vtwr("c_Svces","c_FoodProc","EU_28","JPN") = 335.275146484375 ;
vtwr("c_Svces","c_FoodProc","EU_28","IND") = 22.8420658111572 ;
vtwr("c_Svces","c_FoodProc","EU_28","SSA") = 637.405334472656 ;
vtwr("c_Svces","c_FoodProc","EU_28","ROW") = 3928.9375 ;
vtwr("c_Svces","c_FoodProc","CHN","USA") = 367.076110839844 ;
vtwr("c_Svces","c_FoodProc","CHN","EU_28") = 315.120880126953 ;
vtwr("c_Svces","c_FoodProc","CHN","JPN") = 420.788360595703 ;
vtwr("c_Svces","c_FoodProc","CHN","IND") = 8.75894069671631 ;
vtwr("c_Svces","c_FoodProc","CHN","SSA") = 105.461296081543 ;
vtwr("c_Svces","c_FoodProc","CHN","ROW") = 1309.83935546875 ;
vtwr("c_Svces","c_FoodProc","JPN","USA") = 43.9618225097656 ;
vtwr("c_Svces","c_FoodProc","JPN","EU_28") = 13.4004077911377 ;
vtwr("c_Svces","c_FoodProc","JPN","CHN") = 19.7431888580322 ;
vtwr("c_Svces","c_FoodProc","JPN","IND") = 0.297744184732437 ;
vtwr("c_Svces","c_FoodProc","JPN","SSA") = 1.02882564067841 ;
vtwr("c_Svces","c_FoodProc","JPN","ROW") = 149.527496337891 ;
vtwr("c_Svces","c_FoodProc","IND","USA") = 121.106414794922 ;
vtwr("c_Svces","c_FoodProc","IND","EU_28") = 122.115013122559 ;
vtwr("c_Svces","c_FoodProc","IND","CHN") = 30.6860847473145 ;
vtwr("c_Svces","c_FoodProc","IND","JPN") = 31.9610843658447 ;
vtwr("c_Svces","c_FoodProc","IND","SSA") = 74.5552062988281 ;
vtwr("c_Svces","c_FoodProc","IND","ROW") = 568.415161132812 ;
vtwr("c_Svces","c_FoodProc","SSA","USA") = 32.7462577819824 ;
vtwr("c_Svces","c_FoodProc","SSA","EU_28") = 327.553466796875 ;
vtwr("c_Svces","c_FoodProc","SSA","CHN") = 30.1492614746094 ;
vtwr("c_Svces","c_FoodProc","SSA","JPN") = 17.4640159606934 ;
vtwr("c_Svces","c_FoodProc","SSA","IND") = 2.5810399055481 ;
vtwr("c_Svces","c_FoodProc","SSA","SSA") = 477.314636230469 ;
vtwr("c_Svces","c_FoodProc","SSA","ROW") = 128.483001708984 ;
vtwr("c_Svces","c_FoodProc","ROW","USA") = 2200.595703125 ;
vtwr("c_Svces","c_FoodProc","ROW","EU_28") = 3297.76806640625 ;
vtwr("c_Svces","c_FoodProc","ROW","CHN") = 1582.74475097656 ;
vtwr("c_Svces","c_FoodProc","ROW","JPN") = 1045.23754882812 ;
vtwr("c_Svces","c_FoodProc","ROW","IND") = 647.47998046875 ;
vtwr("c_Svces","c_FoodProc","ROW","SSA") = 786.674255371094 ;
vtwr("c_Svces","c_FoodProc","ROW","ROW") = 10319.615234375 ;
vtwr("c_Svces","c_Energy","USA","EU_28") = 1466.95593261719 ;
vtwr("c_Svces","c_Energy","USA","CHN") = 161.26496887207 ;
vtwr("c_Svces","c_Energy","USA","JPN") = 240.656143188477 ;
vtwr("c_Svces","c_Energy","USA","IND") = 107.218353271484 ;
vtwr("c_Svces","c_Energy","USA","SSA") = 222.000122070312 ;
vtwr("c_Svces","c_Energy","USA","ROW") = 6647.8828125 ;
vtwr("c_Svces","c_Energy","EU_28","USA") = 454.679290771484 ;
vtwr("c_Svces","c_Energy","EU_28","EU_28") = 5205.2822265625 ;
vtwr("c_Svces","c_Energy","EU_28","CHN") = 30.7991161346436 ;
vtwr("c_Svces","c_Energy","EU_28","JPN") = 4.7066068649292 ;
vtwr("c_Svces","c_Energy","EU_28","IND") = 8.12520313262939 ;
vtwr("c_Svces","c_Energy","EU_28","SSA") = 353.360290527344 ;
vtwr("c_Svces","c_Energy","EU_28","ROW") = 1811.50366210938 ;
vtwr("c_Svces","c_Energy","CHN","USA") = 29.1677074432373 ;
vtwr("c_Svces","c_Energy","CHN","EU_28") = 153.143859863281 ;
vtwr("c_Svces","c_Energy","CHN","JPN") = 154.085845947266 ;
vtwr("c_Svces","c_Energy","CHN","IND") = 109.958961486816 ;
vtwr("c_Svces","c_Energy","CHN","SSA") = 68.233283996582 ;
vtwr("c_Svces","c_Energy","CHN","ROW") = 1606.60327148438 ;
vtwr("c_Svces","c_Energy","JPN","USA") = 19.7824363708496 ;
vtwr("c_Svces","c_Energy","JPN","EU_28") = 4.98196220397949 ;
vtwr("c_Svces","c_Energy","JPN","CHN") = 67.3667144775391 ;
vtwr("c_Svces","c_Energy","JPN","IND") = 16.0916347503662 ;
vtwr("c_Svces","c_Energy","JPN","SSA") = 1.40802812576294 ;
vtwr("c_Svces","c_Energy","JPN","ROW") = 460.767517089844 ;
vtwr("c_Svces","c_Energy","IND","USA") = 189.200256347656 ;
vtwr("c_Svces","c_Energy","IND","EU_28") = 167.618438720703 ;
vtwr("c_Svces","c_Energy","IND","CHN") = 18.8246726989746 ;
vtwr("c_Svces","c_Energy","IND","JPN") = 127.182975769043 ;
vtwr("c_Svces","c_Energy","IND","SSA") = 348.031463623047 ;
vtwr("c_Svces","c_Energy","IND","ROW") = 1139.31872558594 ;
vtwr("c_Svces","c_Energy","SSA","USA") = 530.004760742188 ;
vtwr("c_Svces","c_Energy","SSA","EU_28") = 2195.35913085938 ;
vtwr("c_Svces","c_Energy","SSA","CHN") = 1613.77575683594 ;
vtwr("c_Svces","c_Energy","SSA","JPN") = 208.556030273438 ;
vtwr("c_Svces","c_Energy","SSA","IND") = 1254.39038085938 ;
vtwr("c_Svces","c_Energy","SSA","SSA") = 668.209411621094 ;
vtwr("c_Svces","c_Energy","SSA","ROW") = 1512.5146484375 ;
vtwr("c_Svces","c_Energy","ROW","USA") = 14382.26953125 ;
vtwr("c_Svces","c_Energy","ROW","EU_28") = 22818.548828125 ;
vtwr("c_Svces","c_Energy","ROW","CHN") = 11218.6259765625 ;
vtwr("c_Svces","c_Energy","ROW","JPN") = 10177.9609375 ;
vtwr("c_Svces","c_Energy","ROW","IND") = 6566.7158203125 ;
vtwr("c_Svces","c_Energy","ROW","SSA") = 864.479431152344 ;
vtwr("c_Svces","c_Energy","ROW","ROW") = 27411.3125 ;
vtwr("c_Svces","c_Textiles","USA","EU_28") = 131.284912109375 ;
vtwr("c_Svces","c_Textiles","USA","CHN") = 86.7826843261719 ;
vtwr("c_Svces","c_Textiles","USA","JPN") = 29.4398193359375 ;
vtwr("c_Svces","c_Textiles","USA","IND") = 13.0747699737549 ;
vtwr("c_Svces","c_Textiles","USA","SSA") = 24.550802230835 ;
vtwr("c_Svces","c_Textiles","USA","ROW") = 512.944213867188 ;
vtwr("c_Svces","c_Textiles","EU_28","USA") = 411.133972167969 ;
vtwr("c_Svces","c_Textiles","EU_28","EU_28") = 4250.35595703125 ;
vtwr("c_Svces","c_Textiles","EU_28","CHN") = 274.678314208984 ;
vtwr("c_Svces","c_Textiles","EU_28","JPN") = 172.827865600586 ;
vtwr("c_Svces","c_Textiles","EU_28","IND") = 28.4181671142578 ;
vtwr("c_Svces","c_Textiles","EU_28","SSA") = 155.950500488281 ;
vtwr("c_Svces","c_Textiles","EU_28","ROW") = 2035.53015136719 ;
vtwr("c_Svces","c_Textiles","CHN","USA") = 3010.06909179688 ;
vtwr("c_Svces","c_Textiles","CHN","EU_28") = 3208.18920898438 ;
vtwr("c_Svces","c_Textiles","CHN","JPN") = 1333.64807128906 ;
vtwr("c_Svces","c_Textiles","CHN","IND") = 219.264877319336 ;
vtwr("c_Svces","c_Textiles","CHN","SSA") = 780.336364746094 ;
vtwr("c_Svces","c_Textiles","CHN","ROW") = 7545.21142578125 ;
vtwr("c_Svces","c_Textiles","JPN","USA") = 38.5516242980957 ;
vtwr("c_Svces","c_Textiles","JPN","EU_28") = 50.1471977233887 ;
vtwr("c_Svces","c_Textiles","JPN","CHN") = 238.078323364258 ;
vtwr("c_Svces","c_Textiles","JPN","IND") = 6.95310497283936 ;
vtwr("c_Svces","c_Textiles","JPN","SSA") = 12.931224822998 ;
vtwr("c_Svces","c_Textiles","JPN","ROW") = 202.311141967773 ;
vtwr("c_Svces","c_Textiles","IND","USA") = 334.791809082031 ;
vtwr("c_Svces","c_Textiles","IND","EU_28") = 557.376708984375 ;
vtwr("c_Svces","c_Textiles","IND","CHN") = 102.426254272461 ;
vtwr("c_Svces","c_Textiles","IND","JPN") = 21.3602199554443 ;
vtwr("c_Svces","c_Textiles","IND","SSA") = 112.097732543945 ;
vtwr("c_Svces","c_Textiles","IND","ROW") = 611.793762207031 ;
vtwr("c_Svces","c_Textiles","SSA","USA") = 37.1119575500488 ;
vtwr("c_Svces","c_Textiles","SSA","EU_28") = 51.5485992431641 ;
vtwr("c_Svces","c_Textiles","SSA","CHN") = 5.08420562744141 ;
vtwr("c_Svces","c_Textiles","SSA","JPN") = 0.635546207427979 ;
vtwr("c_Svces","c_Textiles","SSA","IND") = 1.7030256986618 ;
vtwr("c_Svces","c_Textiles","SSA","SSA") = 110.043663024902 ;
vtwr("c_Svces","c_Textiles","SSA","ROW") = 15.3406181335449 ;
vtwr("c_Svces","c_Textiles","ROW","USA") = 2168.89819335938 ;
vtwr("c_Svces","c_Textiles","ROW","EU_28") = 3329.43530273438 ;
vtwr("c_Svces","c_Textiles","ROW","CHN") = 925.587341308594 ;
vtwr("c_Svces","c_Textiles","ROW","JPN") = 464.502471923828 ;
vtwr("c_Svces","c_Textiles","ROW","IND") = 104.716300964355 ;
vtwr("c_Svces","c_Textiles","ROW","SSA") = 156.542465209961 ;
vtwr("c_Svces","c_Textiles","ROW","ROW") = 3759.49194335938 ;
vtwr("c_Svces","c_Chem","USA","EU_28") = 1927.08239746094 ;
vtwr("c_Svces","c_Chem","USA","CHN") = 919.537963867188 ;
vtwr("c_Svces","c_Chem","USA","JPN") = 405.541473388672 ;
vtwr("c_Svces","c_Chem","USA","IND") = 179.434829711914 ;
vtwr("c_Svces","c_Chem","USA","SSA") = 107.598220825195 ;
vtwr("c_Svces","c_Chem","USA","ROW") = 4210.1005859375 ;
vtwr("c_Svces","c_Chem","EU_28","USA") = 2250.10888671875 ;
vtwr("c_Svces","c_Chem","EU_28","EU_28") = 15806.0048828125 ;
vtwr("c_Svces","c_Chem","EU_28","CHN") = 1313.24829101562 ;
vtwr("c_Svces","c_Chem","EU_28","JPN") = 478.443572998047 ;
vtwr("c_Svces","c_Chem","EU_28","IND") = 338.540832519531 ;
vtwr("c_Svces","c_Chem","EU_28","SSA") = 565.527709960938 ;
vtwr("c_Svces","c_Chem","EU_28","ROW") = 7924.646484375 ;
vtwr("c_Svces","c_Chem","CHN","USA") = 1796.64611816406 ;
vtwr("c_Svces","c_Chem","CHN","EU_28") = 1423.00769042969 ;
vtwr("c_Svces","c_Chem","CHN","JPN") = 697.140808105469 ;
vtwr("c_Svces","c_Chem","CHN","IND") = 633.717407226562 ;
vtwr("c_Svces","c_Chem","CHN","SSA") = 525.168579101562 ;
vtwr("c_Svces","c_Chem","CHN","ROW") = 5314.73046875 ;
vtwr("c_Svces","c_Chem","JPN","USA") = 490.347961425781 ;
vtwr("c_Svces","c_Chem","JPN","EU_28") = 426.286865234375 ;
vtwr("c_Svces","c_Chem","JPN","CHN") = 1711.4638671875 ;
vtwr("c_Svces","c_Chem","JPN","IND") = 82.38818359375 ;
vtwr("c_Svces","c_Chem","JPN","SSA") = 28.3329772949219 ;
vtwr("c_Svces","c_Chem","JPN","ROW") = 2622.587890625 ;
vtwr("c_Svces","c_Chem","IND","USA") = 229.902770996094 ;
vtwr("c_Svces","c_Chem","IND","EU_28") = 283.497497558594 ;
vtwr("c_Svces","c_Chem","IND","CHN") = 88.4173278808594 ;
vtwr("c_Svces","c_Chem","IND","JPN") = 24.8693752288818 ;
vtwr("c_Svces","c_Chem","IND","SSA") = 164.878051757812 ;
vtwr("c_Svces","c_Chem","IND","ROW") = 762.398559570312 ;
vtwr("c_Svces","c_Chem","SSA","USA") = 68.6715240478516 ;
vtwr("c_Svces","c_Chem","SSA","EU_28") = 139.157485961914 ;
vtwr("c_Svces","c_Chem","SSA","CHN") = 26.5790977478027 ;
vtwr("c_Svces","c_Chem","SSA","JPN") = 6.64182329177856 ;
vtwr("c_Svces","c_Chem","SSA","IND") = 29.1203422546387 ;
vtwr("c_Svces","c_Chem","SSA","SSA") = 495.505157470703 ;
vtwr("c_Svces","c_Chem","SSA","ROW") = 124.748489379883 ;
vtwr("c_Svces","c_Chem","ROW","USA") = 3123.423828125 ;
vtwr("c_Svces","c_Chem","ROW","EU_28") = 4607.3115234375 ;
vtwr("c_Svces","c_Chem","ROW","CHN") = 7565.14892578125 ;
vtwr("c_Svces","c_Chem","ROW","JPN") = 1260.0517578125 ;
vtwr("c_Svces","c_Chem","ROW","IND") = 1458.99145507812 ;
vtwr("c_Svces","c_Chem","ROW","SSA") = 664.642700195312 ;
vtwr("c_Svces","c_Chem","ROW","ROW") = 13654.3681640625 ;
vtwr("c_Svces","c_Manuf","USA","EU_28") = 3314.052734375 ;
vtwr("c_Svces","c_Manuf","USA","CHN") = 2434.9794921875 ;
vtwr("c_Svces","c_Manuf","USA","JPN") = 766.580871582031 ;
vtwr("c_Svces","c_Manuf","USA","IND") = 327.432952880859 ;
vtwr("c_Svces","c_Manuf","USA","SSA") = 346.681396484375 ;
vtwr("c_Svces","c_Manuf","USA","ROW") = 9594.72265625 ;
vtwr("c_Svces","c_Manuf","EU_28","USA") = 6191.947265625 ;
vtwr("c_Svces","c_Manuf","EU_28","EU_28") = 40676.61328125 ;
vtwr("c_Svces","c_Manuf","EU_28","CHN") = 5370.6533203125 ;
vtwr("c_Svces","c_Manuf","EU_28","JPN") = 1049.7548828125 ;
vtwr("c_Svces","c_Manuf","EU_28","IND") = 1243.98779296875 ;
vtwr("c_Svces","c_Manuf","EU_28","SSA") = 2013.73120117188 ;
vtwr("c_Svces","c_Manuf","EU_28","ROW") = 24048.787109375 ;
vtwr("c_Svces","c_Manuf","CHN","USA") = 11182.279296875 ;
vtwr("c_Svces","c_Manuf","CHN","EU_28") = 10149.5166015625 ;
vtwr("c_Svces","c_Manuf","CHN","JPN") = 4350.5009765625 ;
vtwr("c_Svces","c_Manuf","CHN","IND") = 1519.10705566406 ;
vtwr("c_Svces","c_Manuf","CHN","SSA") = 2600.9990234375 ;
vtwr("c_Svces","c_Manuf","CHN","ROW") = 27601.3984375 ;
vtwr("c_Svces","c_Manuf","JPN","USA") = 2734.3232421875 ;
vtwr("c_Svces","c_Manuf","JPN","EU_28") = 1694.47180175781 ;
vtwr("c_Svces","c_Manuf","JPN","CHN") = 4784.22705078125 ;
vtwr("c_Svces","c_Manuf","JPN","IND") = 276.5830078125 ;
vtwr("c_Svces","c_Manuf","JPN","SSA") = 220.88932800293 ;
vtwr("c_Svces","c_Manuf","JPN","ROW") = 8429.66796875 ;
vtwr("c_Svces","c_Manuf","IND","USA") = 502.922668457031 ;
vtwr("c_Svces","c_Manuf","IND","EU_28") = 823.715515136719 ;
vtwr("c_Svces","c_Manuf","IND","CHN") = 432.112579345703 ;
vtwr("c_Svces","c_Manuf","IND","JPN") = 84.6996154785156 ;
vtwr("c_Svces","c_Manuf","IND","SSA") = 352.724060058594 ;
vtwr("c_Svces","c_Manuf","IND","ROW") = 2134.66479492188 ;
vtwr("c_Svces","c_Manuf","SSA","USA") = 191.940811157227 ;
vtwr("c_Svces","c_Manuf","SSA","EU_28") = 958.210876464844 ;
vtwr("c_Svces","c_Manuf","SSA","CHN") = 1366.12084960938 ;
vtwr("c_Svces","c_Manuf","SSA","JPN") = 234.516067504883 ;
vtwr("c_Svces","c_Manuf","SSA","IND") = 265.505493164062 ;
vtwr("c_Svces","c_Manuf","SSA","SSA") = 1457.83520507812 ;
vtwr("c_Svces","c_Manuf","SSA","ROW") = 817.650512695312 ;
vtwr("c_Svces","c_Manuf","ROW","USA") = 10232.1572265625 ;
vtwr("c_Svces","c_Manuf","ROW","EU_28") = 13022.1923828125 ;
vtwr("c_Svces","c_Manuf","ROW","CHN") = 21446.201171875 ;
vtwr("c_Svces","c_Manuf","ROW","JPN") = 6590.8447265625 ;
vtwr("c_Svces","c_Manuf","ROW","IND") = 2610.4033203125 ;
vtwr("c_Svces","c_Manuf","ROW","SSA") = 1500.63830566406 ;
vtwr("c_Svces","c_Manuf","ROW","ROW") = 35465.2890625 ;
vtwr("c_Svces","c_ForestFish","USA","EU_28") = 26.3589763641357 ;
vtwr("c_Svces","c_ForestFish","USA","CHN") = 149.789535522461 ;
vtwr("c_Svces","c_ForestFish","USA","JPN") = 58.3858795166016 ;
vtwr("c_Svces","c_ForestFish","USA","IND") = 4.08935737609863 ;
vtwr("c_Svces","c_ForestFish","USA","SSA") = 1.48445117473602 ;
vtwr("c_Svces","c_ForestFish","USA","ROW") = 71.3650817871094 ;
vtwr("c_Svces","c_ForestFish","EU_28","USA") = 48.1435737609863 ;
vtwr("c_Svces","c_ForestFish","EU_28","EU_28") = 1090.046875 ;
vtwr("c_Svces","c_ForestFish","EU_28","CHN") = 76.4367141723633 ;
vtwr("c_Svces","c_ForestFish","EU_28","JPN") = 20.2521877288818 ;
vtwr("c_Svces","c_ForestFish","EU_28","IND") = 5.15780687332153 ;
vtwr("c_Svces","c_ForestFish","EU_28","SSA") = 3.48401689529419 ;
vtwr("c_Svces","c_ForestFish","EU_28","ROW") = 110.15779876709 ;
vtwr("c_Svces","c_ForestFish","CHN","USA") = 6.36581134796143 ;
vtwr("c_Svces","c_ForestFish","CHN","EU_28") = 14.8946256637573 ;
vtwr("c_Svces","c_ForestFish","CHN","JPN") = 88.014892578125 ;
vtwr("c_Svces","c_ForestFish","CHN","IND") = 1.2254341840744 ;
vtwr("c_Svces","c_ForestFish","CHN","SSA") = 0.532850742340088 ;
vtwr("c_Svces","c_ForestFish","CHN","ROW") = 206.380798339844 ;
vtwr("c_Svces","c_ForestFish","JPN","USA") = 11.5701208114624 ;
vtwr("c_Svces","c_ForestFish","JPN","EU_28") = 5.76521492004395 ;
vtwr("c_Svces","c_ForestFish","JPN","CHN") = 19.2969169616699 ;
vtwr("c_Svces","c_ForestFish","JPN","IND") = 0.604904115200043 ;
vtwr("c_Svces","c_ForestFish","JPN","SSA") = 0.0390071198344231 ;
vtwr("c_Svces","c_ForestFish","JPN","ROW") = 88.1328659057617 ;
vtwr("c_Svces","c_ForestFish","IND","USA") = 2.63880634307861 ;
vtwr("c_Svces","c_ForestFish","IND","EU_28") = 21.4713840484619 ;
vtwr("c_Svces","c_ForestFish","IND","CHN") = 1.62897443771362 ;
vtwr("c_Svces","c_ForestFish","IND","JPN") = 0.71158504486084 ;
vtwr("c_Svces","c_ForestFish","IND","SSA") = 0.186602160334587 ;
vtwr("c_Svces","c_ForestFish","IND","ROW") = 40.3219871520996 ;
vtwr("c_Svces","c_ForestFish","SSA","USA") = 2.40853142738342 ;
vtwr("c_Svces","c_ForestFish","SSA","EU_28") = 49.1865081787109 ;
vtwr("c_Svces","c_ForestFish","SSA","CHN") = 171.007583618164 ;
vtwr("c_Svces","c_ForestFish","SSA","JPN") = 1.64608550071716 ;
vtwr("c_Svces","c_ForestFish","SSA","IND") = 14.3496780395508 ;
vtwr("c_Svces","c_ForestFish","SSA","SSA") = 19.6883907318115 ;
vtwr("c_Svces","c_ForestFish","SSA","ROW") = 27.9769115447998 ;
vtwr("c_Svces","c_ForestFish","ROW","USA") = 233.286743164062 ;
vtwr("c_Svces","c_ForestFish","ROW","EU_28") = 723.206665039062 ;
vtwr("c_Svces","c_ForestFish","ROW","CHN") = 954.017761230469 ;
vtwr("c_Svces","c_ForestFish","ROW","JPN") = 270.891082763672 ;
vtwr("c_Svces","c_ForestFish","ROW","IND") = 213.354278564453 ;
vtwr("c_Svces","c_ForestFish","ROW","SSA") = 22.7819232940674 ;
vtwr("c_Svces","c_ForestFish","ROW","ROW") = 1079.0888671875 ;
parameter save(*) ;
save("USA") = 635141 ;
save("EU_28") = 1197948.875 ;
save("CHN") = 3379357.5 ;
save("JPN") = 260377.75 ;
save("IND") = 323481.5 ;
save("SSA") = 150908.90625 ;
save("ROW") = 3245489 ;
parameter vdep(*) ;
vdep("USA") = 2153940 ;
vdep("EU_28") = 2540275.75 ;
vdep("CHN") = 1631747.375 ;
vdep("JPN") = 709095.5625 ;
vdep("IND") = 249586.15625 ;
vdep("SSA") = 179562.5 ;
vdep("ROW") = 2791231 ;
parameter vkb(*) ;
vkb("USA") = 53848504 ;
vkb("EU_28") = 63506900 ;
vkb("CHN") = 40793684 ;
vkb("JPN") = 17727390 ;
vkb("IND") = 6239654 ;
vkb("SSA") = 4489062.5 ;
vkb("ROW") = 69780776 ;
parameter pop0(*) ;
pop0("USA") = 318.907409667969 ;
pop0("EU_28") = 507.420837402344 ;
pop0("CHN") = 1364.27001953125 ;
pop0("JPN") = 127.131797790527 ;
pop0("IND") = 1295.29150390625 ;
pop0("SSA") = 964.862121582031 ;
pop0("ROW") = 2670.40649414062 ;
parameter esubva(*,*) ;
esubva("a_Rice","USA") = 0.513552725315094 ;
esubva("a_Rice","EU_28") = 0.513552725315094 ;
esubva("a_Rice","CHN") = 0.513552725315094 ;
esubva("a_Rice","JPN") = 0.513552725315094 ;
esubva("a_Rice","IND") = 0.513552725315094 ;
esubva("a_Rice","SSA") = 0.513552725315094 ;
esubva("a_Rice","ROW") = 0.513552725315094 ;
esubva("a_Crops","USA") = 0.251622527837753 ;
esubva("a_Crops","EU_28") = 0.251622527837753 ;
esubva("a_Crops","CHN") = 0.251622527837753 ;
esubva("a_Crops","JPN") = 0.251622527837753 ;
esubva("a_Crops","IND") = 0.251622527837753 ;
esubva("a_Crops","SSA") = 0.251622527837753 ;
esubva("a_Crops","ROW") = 0.251622527837753 ;
esubva("a_Livestock","USA") = 0.251622527837753 ;
esubva("a_Livestock","EU_28") = 0.251622527837753 ;
esubva("a_Livestock","CHN") = 0.251622527837753 ;
esubva("a_Livestock","JPN") = 0.251622527837753 ;
esubva("a_Livestock","IND") = 0.251622527837753 ;
esubva("a_Livestock","SSA") = 0.251622527837753 ;
esubva("a_Livestock","ROW") = 0.251622527837753 ;
esubva("a_FoodProc","USA") = 1.12000000476837 ;
esubva("a_FoodProc","EU_28") = 1.12000000476837 ;
esubva("a_FoodProc","CHN") = 1.12000000476837 ;
esubva("a_FoodProc","JPN") = 1.12000000476837 ;
esubva("a_FoodProc","IND") = 1.12000000476837 ;
esubva("a_FoodProc","SSA") = 1.12000000476837 ;
esubva("a_FoodProc","ROW") = 1.12000000476837 ;
esubva("a_Energy","USA") = 0.57475757598877 ;
esubva("a_Energy","EU_28") = 0.57475757598877 ;
esubva("a_Energy","CHN") = 0.57475757598877 ;
esubva("a_Energy","JPN") = 0.57475757598877 ;
esubva("a_Energy","IND") = 0.57475757598877 ;
esubva("a_Energy","SSA") = 0.57475757598877 ;
esubva("a_Energy","ROW") = 0.57475757598877 ;
esubva("a_Textiles","USA") = 1.25999999046326 ;
esubva("a_Textiles","EU_28") = 1.25999999046326 ;
esubva("a_Textiles","CHN") = 1.25999999046326 ;
esubva("a_Textiles","JPN") = 1.25999999046326 ;
esubva("a_Textiles","IND") = 1.25999999046326 ;
esubva("a_Textiles","SSA") = 1.25999999046326 ;
esubva("a_Textiles","ROW") = 1.25999999046326 ;
esubva("a_Chem","USA") = 1.25999999046326 ;
esubva("a_Chem","EU_28") = 1.25999999046326 ;
esubva("a_Chem","CHN") = 1.25999999046326 ;
esubva("a_Chem","JPN") = 1.25999999046326 ;
esubva("a_Chem","IND") = 1.25999999046326 ;
esubva("a_Chem","SSA") = 1.25999999046326 ;
esubva("a_Chem","ROW") = 1.25999999046326 ;
esubva("a_Manuf","USA") = 1.19671261310577 ;
esubva("a_Manuf","EU_28") = 1.19671261310577 ;
esubva("a_Manuf","CHN") = 1.19671261310577 ;
esubva("a_Manuf","JPN") = 1.19671261310577 ;
esubva("a_Manuf","IND") = 1.19671261310577 ;
esubva("a_Manuf","SSA") = 1.19671261310577 ;
esubva("a_Manuf","ROW") = 1.19671261310577 ;
esubva("a_ForestFish","USA") = 0.200000002980232 ;
esubva("a_ForestFish","EU_28") = 0.200000002980232 ;
esubva("a_ForestFish","CHN") = 0.200000002980232 ;
esubva("a_ForestFish","JPN") = 0.200000002980232 ;
esubva("a_ForestFish","IND") = 0.200000002980232 ;
esubva("a_ForestFish","SSA") = 0.200000002980232 ;
esubva("a_ForestFish","ROW") = 0.200000002980232 ;
esubva("a_Svces","USA") = 1.37506186962128 ;
esubva("a_Svces","EU_28") = 1.37506186962128 ;
esubva("a_Svces","CHN") = 1.37506186962128 ;
esubva("a_Svces","JPN") = 1.37506186962128 ;
esubva("a_Svces","IND") = 1.37506186962128 ;
esubva("a_Svces","SSA") = 1.37506186962128 ;
esubva("a_Svces","ROW") = 1.37506186962128 ;
parameter etraq(*,*) ;
etraq("a_Rice","USA") = -9.99999997475243E-7 ;
etraq("a_Rice","EU_28") = -9.99999997475243E-7 ;
etraq("a_Rice","CHN") = -9.99999997475243E-7 ;
etraq("a_Rice","JPN") = -9.99999997475243E-7 ;
etraq("a_Rice","IND") = -9.99999997475243E-7 ;
etraq("a_Rice","SSA") = -9.99999997475243E-7 ;
etraq("a_Rice","ROW") = -9.99999997475243E-7 ;
etraq("a_Crops","USA") = -9.99999997475243E-7 ;
etraq("a_Crops","EU_28") = -9.99999997475243E-7 ;
etraq("a_Crops","CHN") = -9.99999997475243E-7 ;
etraq("a_Crops","JPN") = -9.99999997475243E-7 ;
etraq("a_Crops","IND") = -9.99999997475243E-7 ;
etraq("a_Crops","SSA") = -9.99999997475243E-7 ;
etraq("a_Crops","ROW") = -9.99999997475243E-7 ;
etraq("a_Livestock","USA") = -9.99999997475243E-7 ;
etraq("a_Livestock","EU_28") = -9.99999997475243E-7 ;
etraq("a_Livestock","CHN") = -9.99999997475243E-7 ;
etraq("a_Livestock","JPN") = -9.99999997475243E-7 ;
etraq("a_Livestock","IND") = -9.99999997475243E-7 ;
etraq("a_Livestock","SSA") = -9.99999997475243E-7 ;
etraq("a_Livestock","ROW") = -9.99999997475243E-7 ;
etraq("a_FoodProc","USA") = -9.99999997475243E-7 ;
etraq("a_FoodProc","EU_28") = -9.99999997475243E-7 ;
etraq("a_FoodProc","CHN") = -9.99999997475243E-7 ;
etraq("a_FoodProc","JPN") = -9.99999997475243E-7 ;
etraq("a_FoodProc","IND") = -9.99999997475243E-7 ;
etraq("a_FoodProc","SSA") = -9.99999997475243E-7 ;
etraq("a_FoodProc","ROW") = -9.99999997475243E-7 ;
etraq("a_Energy","USA") = -9.99999997475243E-7 ;
etraq("a_Energy","EU_28") = -9.99999997475243E-7 ;
etraq("a_Energy","CHN") = -9.99999997475243E-7 ;
etraq("a_Energy","JPN") = -9.99999997475243E-7 ;
etraq("a_Energy","IND") = -9.99999997475243E-7 ;
etraq("a_Energy","SSA") = -9.99999997475243E-7 ;
etraq("a_Energy","ROW") = -9.99999997475243E-7 ;
etraq("a_Textiles","USA") = -9.99999997475243E-7 ;
etraq("a_Textiles","EU_28") = -9.99999997475243E-7 ;
etraq("a_Textiles","CHN") = -9.99999997475243E-7 ;
etraq("a_Textiles","JPN") = -9.99999997475243E-7 ;
etraq("a_Textiles","IND") = -9.99999997475243E-7 ;
etraq("a_Textiles","SSA") = -9.99999997475243E-7 ;
etraq("a_Textiles","ROW") = -9.99999997475243E-7 ;
etraq("a_Chem","USA") = -9.99999997475243E-7 ;
etraq("a_Chem","EU_28") = -9.99999997475243E-7 ;
etraq("a_Chem","CHN") = -9.99999997475243E-7 ;
etraq("a_Chem","JPN") = -9.99999997475243E-7 ;
etraq("a_Chem","IND") = -9.99999997475243E-7 ;
etraq("a_Chem","SSA") = -9.99999997475243E-7 ;
etraq("a_Chem","ROW") = -9.99999997475243E-7 ;
etraq("a_Manuf","USA") = -9.99999997475243E-7 ;
etraq("a_Manuf","EU_28") = -9.99999997475243E-7 ;
etraq("a_Manuf","CHN") = -9.99999997475243E-7 ;
etraq("a_Manuf","JPN") = -9.99999997475243E-7 ;
etraq("a_Manuf","IND") = -9.99999997475243E-7 ;
etraq("a_Manuf","SSA") = -9.99999997475243E-7 ;
etraq("a_Manuf","ROW") = -9.99999997475243E-7 ;
etraq("a_ForestFish","USA") = -9.99999997475243E-7 ;
etraq("a_ForestFish","EU_28") = -9.99999997475243E-7 ;
etraq("a_ForestFish","CHN") = -9.99999997475243E-7 ;
etraq("a_ForestFish","JPN") = -9.99999997475243E-7 ;
etraq("a_ForestFish","IND") = -9.99999997475243E-7 ;
etraq("a_ForestFish","SSA") = -9.99999997475243E-7 ;
etraq("a_ForestFish","ROW") = -9.99999997475243E-7 ;
etraq("a_Svces","USA") = -9.99999997475243E-7 ;
etraq("a_Svces","EU_28") = -9.99999997475243E-7 ;
etraq("a_Svces","CHN") = -9.99999997475243E-7 ;
etraq("a_Svces","JPN") = -9.99999997475243E-7 ;
etraq("a_Svces","IND") = -9.99999997475243E-7 ;
etraq("a_Svces","SSA") = -9.99999997475243E-7 ;
etraq("a_Svces","ROW") = -9.99999997475243E-7 ;
parameter esubd(*,*) ;
esubd("c_Rice","USA") = 3.5701117515564 ;
esubd("c_Rice","EU_28") = 3.5701117515564 ;
esubd("c_Rice","CHN") = 3.5701117515564 ;
esubd("c_Rice","JPN") = 3.5701117515564 ;
esubd("c_Rice","IND") = 3.5701117515564 ;
esubd("c_Rice","SSA") = 3.5701117515564 ;
esubd("c_Rice","ROW") = 3.5701117515564 ;
esubd("c_Crops","USA") = 2.35534691810608 ;
esubd("c_Crops","EU_28") = 2.35534691810608 ;
esubd("c_Crops","CHN") = 2.35534691810608 ;
esubd("c_Crops","JPN") = 2.35534691810608 ;
esubd("c_Crops","IND") = 2.35534691810608 ;
esubd("c_Crops","SSA") = 2.35534691810608 ;
esubd("c_Crops","ROW") = 2.35534691810608 ;
esubd("c_Livestock","USA") = 2.25134873390198 ;
esubd("c_Livestock","EU_28") = 2.25134873390198 ;
esubd("c_Livestock","CHN") = 2.25134873390198 ;
esubd("c_Livestock","JPN") = 2.25134873390198 ;
esubd("c_Livestock","IND") = 2.25134873390198 ;
esubd("c_Livestock","SSA") = 2.25134873390198 ;
esubd("c_Livestock","ROW") = 2.25134873390198 ;
esubd("c_FoodProc","USA") = 2.4752025604248 ;
esubd("c_FoodProc","EU_28") = 2.4752025604248 ;
esubd("c_FoodProc","CHN") = 2.4752025604248 ;
esubd("c_FoodProc","JPN") = 2.4752025604248 ;
esubd("c_FoodProc","IND") = 2.4752025604248 ;
esubd("c_FoodProc","SSA") = 2.4752025604248 ;
esubd("c_FoodProc","ROW") = 2.4752025604248 ;
esubd("c_Energy","USA") = 3.87314772605896 ;
esubd("c_Energy","EU_28") = 3.87314772605896 ;
esubd("c_Energy","CHN") = 3.87314772605896 ;
esubd("c_Energy","JPN") = 3.87314772605896 ;
esubd("c_Energy","IND") = 3.87314772605896 ;
esubd("c_Energy","SSA") = 3.87314772605896 ;
esubd("c_Energy","ROW") = 3.87314772605896 ;
esubd("c_Textiles","USA") = 3.78399634361267 ;
esubd("c_Textiles","EU_28") = 3.78399634361267 ;
esubd("c_Textiles","CHN") = 3.78399634361267 ;
esubd("c_Textiles","JPN") = 3.78399634361267 ;
esubd("c_Textiles","IND") = 3.78399634361267 ;
esubd("c_Textiles","SSA") = 3.78399634361267 ;
esubd("c_Textiles","ROW") = 3.78399634361267 ;
esubd("c_Chem","USA") = 3.29999971389771 ;
esubd("c_Chem","EU_28") = 3.29999971389771 ;
esubd("c_Chem","CHN") = 3.29999971389771 ;
esubd("c_Chem","JPN") = 3.29999971389771 ;
esubd("c_Chem","IND") = 3.29999971389771 ;
esubd("c_Chem","SSA") = 3.29999971389771 ;
esubd("c_Chem","ROW") = 3.29999971389771 ;
esubd("c_Manuf","USA") = 3.56462740898132 ;
esubd("c_Manuf","EU_28") = 3.56462740898132 ;
esubd("c_Manuf","CHN") = 3.56462740898132 ;
esubd("c_Manuf","JPN") = 3.56462740898132 ;
esubd("c_Manuf","IND") = 3.56462740898132 ;
esubd("c_Manuf","SSA") = 3.56462740898132 ;
esubd("c_Manuf","ROW") = 3.56462740898132 ;
esubd("c_ForestFish","USA") = 1.83556067943573 ;
esubd("c_ForestFish","EU_28") = 1.83556067943573 ;
esubd("c_ForestFish","CHN") = 1.83556067943573 ;
esubd("c_ForestFish","JPN") = 1.83556067943573 ;
esubd("c_ForestFish","IND") = 1.83556067943573 ;
esubd("c_ForestFish","SSA") = 1.83556067943573 ;
esubd("c_ForestFish","ROW") = 1.83556067943573 ;
esubd("c_Svces","USA") = 1.91368103027344 ;
esubd("c_Svces","EU_28") = 1.91368103027344 ;
esubd("c_Svces","CHN") = 1.91368103027344 ;
esubd("c_Svces","JPN") = 1.91368103027344 ;
esubd("c_Svces","IND") = 1.91368103027344 ;
esubd("c_Svces","SSA") = 1.91368103027344 ;
esubd("c_Svces","ROW") = 1.91368103027344 ;
parameter esubm(*,*) ;
esubm("c_Rice","USA") = 5.40344476699829 ;
esubm("c_Rice","EU_28") = 5.40344476699829 ;
esubm("c_Rice","CHN") = 5.40344476699829 ;
esubm("c_Rice","JPN") = 5.40344476699829 ;
esubm("c_Rice","IND") = 5.40344476699829 ;
esubm("c_Rice","SSA") = 5.40344476699829 ;
esubm("c_Rice","ROW") = 5.40344476699829 ;
esubm("c_Crops","USA") = 4.90903377532959 ;
esubm("c_Crops","EU_28") = 4.90903377532959 ;
esubm("c_Crops","CHN") = 4.90903377532959 ;
esubm("c_Crops","JPN") = 4.90903377532959 ;
esubm("c_Crops","IND") = 4.90903377532959 ;
esubm("c_Crops","SSA") = 4.90903377532959 ;
esubm("c_Crops","ROW") = 4.90903377532959 ;
esubm("c_Livestock","USA") = 4.99664115905762 ;
esubm("c_Livestock","EU_28") = 4.99664115905762 ;
esubm("c_Livestock","CHN") = 4.99664115905762 ;
esubm("c_Livestock","JPN") = 4.99664115905762 ;
esubm("c_Livestock","IND") = 4.99664115905762 ;
esubm("c_Livestock","SSA") = 4.99664115905762 ;
esubm("c_Livestock","ROW") = 4.99664115905762 ;
esubm("c_FoodProc","USA") = 4.9610652923584 ;
esubm("c_FoodProc","EU_28") = 4.9610652923584 ;
esubm("c_FoodProc","CHN") = 4.9610652923584 ;
esubm("c_FoodProc","JPN") = 4.9610652923584 ;
esubm("c_FoodProc","IND") = 4.9610652923584 ;
esubm("c_FoodProc","SSA") = 4.9610652923584 ;
esubm("c_FoodProc","ROW") = 4.9610652923584 ;
esubm("c_Energy","USA") = 11.0923280715942 ;
esubm("c_Energy","EU_28") = 11.0923280715942 ;
esubm("c_Energy","CHN") = 11.0923280715942 ;
esubm("c_Energy","JPN") = 11.0923280715942 ;
esubm("c_Energy","IND") = 11.0923280715942 ;
esubm("c_Energy","SSA") = 11.0923280715942 ;
esubm("c_Energy","ROW") = 11.0923280715942 ;
esubm("c_Textiles","USA") = 7.58784675598145 ;
esubm("c_Textiles","EU_28") = 7.58784675598145 ;
esubm("c_Textiles","CHN") = 7.58784675598145 ;
esubm("c_Textiles","JPN") = 7.58784675598145 ;
esubm("c_Textiles","IND") = 7.58784675598145 ;
esubm("c_Textiles","SSA") = 7.58784675598145 ;
esubm("c_Textiles","ROW") = 7.58784675598145 ;
esubm("c_Chem","USA") = 6.59999942779541 ;
esubm("c_Chem","EU_28") = 6.59999942779541 ;
esubm("c_Chem","CHN") = 6.59999942779541 ;
esubm("c_Chem","JPN") = 6.59999942779541 ;
esubm("c_Chem","IND") = 6.59999942779541 ;
esubm("c_Chem","SSA") = 6.59999942779541 ;
esubm("c_Chem","ROW") = 6.59999942779541 ;
esubm("c_Manuf","USA") = 7.44317626953125 ;
esubm("c_Manuf","EU_28") = 7.44317626953125 ;
esubm("c_Manuf","CHN") = 7.44317626953125 ;
esubm("c_Manuf","JPN") = 7.44317626953125 ;
esubm("c_Manuf","IND") = 7.44317626953125 ;
esubm("c_Manuf","SSA") = 7.44317626953125 ;
esubm("c_Manuf","ROW") = 7.44317626953125 ;
esubm("c_ForestFish","USA") = 3.62023019790649 ;
esubm("c_ForestFish","EU_28") = 3.62023019790649 ;
esubm("c_ForestFish","CHN") = 3.62023019790649 ;
esubm("c_ForestFish","JPN") = 3.62023019790649 ;
esubm("c_ForestFish","IND") = 3.62023019790649 ;
esubm("c_ForestFish","SSA") = 3.62023019790649 ;
esubm("c_ForestFish","ROW") = 3.62023019790649 ;
esubm("c_Svces","USA") = 3.80360436439514 ;
esubm("c_Svces","EU_28") = 3.80360436439514 ;
esubm("c_Svces","CHN") = 3.80360436439514 ;
esubm("c_Svces","JPN") = 3.80360436439514 ;
esubm("c_Svces","IND") = 3.80360436439514 ;
esubm("c_Svces","SSA") = 3.80360436439514 ;
esubm("c_Svces","ROW") = 3.80360436439514 ;
parameter incpar(*,*) ;
incpar("c_Rice","USA") = 9.99999997475243E-7 ;
incpar("c_Rice","EU_28") = 0.00212964997626841 ;
incpar("c_Rice","CHN") = 0.168995052576065 ;
incpar("c_Rice","JPN") = 9.99999883788405E-7 ;
incpar("c_Rice","IND") = 0.478977084159851 ;
incpar("c_Rice","SSA") = 0.518747627735138 ;
incpar("c_Rice","ROW") = 0.322423279285431 ;
incpar("c_Crops","USA") = 0.00177574146073312 ;
incpar("c_Crops","EU_28") = 0.00823439750820398 ;
incpar("c_Crops","CHN") = 0.169768631458282 ;
incpar("c_Crops","JPN") = 0.00749504053965211 ;
incpar("c_Crops","IND") = 0.479579567909241 ;
incpar("c_Crops","SSA") = 0.50271213054657 ;
incpar("c_Crops","ROW") = 0.22881555557251 ;
incpar("c_Livestock","USA") = 0.553471267223358 ;
incpar("c_Livestock","EU_28") = 0.564892888069153 ;
incpar("c_Livestock","CHN") = 0.47895947098732 ;
incpar("c_Livestock","JPN") = 0.571833848953247 ;
incpar("c_Livestock","IND") = 0.661958754062653 ;
incpar("c_Livestock","SSA") = 0.835914790630341 ;
incpar("c_Livestock","ROW") = 0.590771436691284 ;
incpar("c_FoodProc","USA") = 0.465030610561371 ;
incpar("c_FoodProc","EU_28") = 0.467215448617935 ;
incpar("c_FoodProc","CHN") = 0.408242076635361 ;
incpar("c_FoodProc","JPN") = 0.459637582302094 ;
incpar("c_FoodProc","IND") = 0.61116236448288 ;
incpar("c_FoodProc","SSA") = 0.740738034248352 ;
incpar("c_FoodProc","ROW") = 0.467842251062393 ;
incpar("c_Energy","USA") = 0.925560355186462 ;
incpar("c_Energy","EU_28") = 0.985745191574097 ;
incpar("c_Energy","CHN") = 0.992083847522736 ;
incpar("c_Energy","JPN") = 0.959625899791718 ;
incpar("c_Energy","IND") = 0.912544906139374 ;
incpar("c_Energy","SSA") = 1.12942910194397 ;
incpar("c_Energy","ROW") = 1.00803065299988 ;
incpar("c_Textiles","USA") = 0.540511906147003 ;
incpar("c_Textiles","EU_28") = 0.544694244861603 ;
incpar("c_Textiles","CHN") = 0.46759107708931 ;
incpar("c_Textiles","JPN") = 0.558338642120361 ;
incpar("c_Textiles","IND") = 0.656852900981903 ;
incpar("c_Textiles","SSA") = 0.782267987728119 ;
incpar("c_Textiles","ROW") = 0.541448950767517 ;
incpar("c_Chem","USA") = 0.975913047790527 ;
incpar("c_Chem","EU_28") = 1.03678524494171 ;
incpar("c_Chem","CHN") = 1.03915333747864 ;
incpar("c_Chem","JPN") = 1.00790190696716 ;
incpar("c_Chem","IND") = 0.7550168633461 ;
incpar("c_Chem","SSA") = 1.02981984615326 ;
incpar("c_Chem","ROW") = 1.04758059978485 ;
incpar("c_Manuf","USA") = 0.969998359680176 ;
incpar("c_Manuf","EU_28") = 1.0287674665451 ;
incpar("c_Manuf","CHN") = 1.01608967781067 ;
incpar("c_Manuf","JPN") = 1.00344705581665 ;
incpar("c_Manuf","IND") = 0.759208619594574 ;
incpar("c_Manuf","SSA") = 1.11150145530701 ;
incpar("c_Manuf","ROW") = 1.04068052768707 ;
incpar("c_ForestFish","USA") = 0.886471271514893 ;
incpar("c_ForestFish","EU_28") = 0.75506055355072 ;
incpar("c_ForestFish","CHN") = 0.489077210426331 ;
incpar("c_ForestFish","JPN") = 0.726142466068268 ;
incpar("c_ForestFish","IND") = 0.717169940471649 ;
incpar("c_ForestFish","SSA") = 0.984514534473419 ;
incpar("c_ForestFish","ROW") = 0.683220565319061 ;
incpar("c_Svces","USA") = 1.06653153896332 ;
incpar("c_Svces","EU_28") = 1.12109529972076 ;
incpar("c_Svces","CHN") = 1.38880395889282 ;
incpar("c_Svces","JPN") = 1.08856213092804 ;
incpar("c_Svces","IND") = 1.31238603591919 ;
incpar("c_Svces","SSA") = 1.58306658267975 ;
incpar("c_Svces","ROW") = 1.18885946273804 ;
parameter subpar(*,*) ;
subpar("c_Rice","USA") = 0.999998986721039 ;
subpar("c_Rice","EU_28") = 0.994952976703644 ;
subpar("c_Rice","CHN") = 0.85606187582016 ;
subpar("c_Rice","JPN") = 0.999998986721039 ;
subpar("c_Rice","IND") = 0.83847564458847 ;
subpar("c_Rice","SSA") = 0.886463344097137 ;
subpar("c_Rice","ROW") = 0.886455416679382 ;
subpar("c_Crops","USA") = 0.997361540794373 ;
subpar("c_Crops","EU_28") = 0.98777163028717 ;
subpar("c_Crops","CHN") = 0.855630815029144 ;
subpar("c_Crops","JPN") = 0.991171419620514 ;
subpar("c_Crops","IND") = 0.83831113576889 ;
subpar("c_Crops","SSA") = 0.890851378440857 ;
subpar("c_Crops","ROW") = 0.899836122989655 ;
subpar("c_Livestock","USA") = 0.192813977599144 ;
subpar("c_Livestock","EU_28") = 0.347096025943756 ;
subpar("c_Livestock","CHN") = 0.6868976354599 ;
subpar("c_Livestock","JPN") = 0.33694776892662 ;
subpar("c_Livestock","IND") = 0.789425313472748 ;
subpar("c_Livestock","SSA") = 0.785457670688629 ;
subpar("c_Livestock","ROW") = 0.658966839313507 ;
subpar("c_FoodProc","USA") = 0.224620848894119 ;
subpar("c_FoodProc","EU_28") = 0.368095278739929 ;
subpar("c_FoodProc","CHN") = 0.722650825977325 ;
subpar("c_FoodProc","JPN") = 0.392013520002365 ;
subpar("c_FoodProc","IND") = 0.803322196006775 ;
subpar("c_FoodProc","SSA") = 0.783937275409698 ;
subpar("c_FoodProc","ROW") = 0.623506844043732 ;
subpar("c_Energy","USA") = 0.124360524117947 ;
subpar("c_Energy","EU_28") = 0.214735597372055 ;
subpar("c_Energy","CHN") = 0.526404500007629 ;
subpar("c_Energy","JPN") = 0.235345453023911 ;
subpar("c_Energy","IND") = 0.736893594264984 ;
subpar("c_Energy","SSA") = 0.674771189689636 ;
subpar("c_Energy","ROW") = 0.433583110570908 ;
subpar("c_Textiles","USA") = 0.196741297841072 ;
subpar("c_Textiles","EU_28") = 0.310471475124359 ;
subpar("c_Textiles","CHN") = 0.689689099788666 ;
subpar("c_Textiles","JPN") = 0.342314422130585 ;
subpar("c_Textiles","IND") = 0.78991287946701 ;
subpar("c_Textiles","SSA") = 0.775445580482483 ;
subpar("c_Textiles","ROW") = 0.581531584262848 ;
subpar("c_Chem","USA") = 0.118484117090702 ;
subpar("c_Chem","EU_28") = 0.207583636045456 ;
subpar("c_Chem","CHN") = 0.51543140411377 ;
subpar("c_Chem","JPN") = 0.225642502307892 ;
subpar("c_Chem","IND") = 0.767018735408783 ;
subpar("c_Chem","SSA") = 0.707882165908813 ;
subpar("c_Chem","ROW") = 0.427291929721832 ;
subpar("c_Manuf","USA") = 0.119176082313061 ;
subpar("c_Manuf","EU_28") = 0.19404074549675 ;
subpar("c_Manuf","CHN") = 0.520829260349274 ;
subpar("c_Manuf","JPN") = 0.226507529616356 ;
subpar("c_Manuf","IND") = 0.766286194324493 ;
subpar("c_Manuf","SSA") = 0.688402891159058 ;
subpar("c_Manuf","ROW") = 0.374844014644623 ;
subpar("c_ForestFish","USA") = 0.134220868349075 ;
subpar("c_ForestFish","EU_28") = 0.309792965650558 ;
subpar("c_ForestFish","CHN") = 0.68386697769165 ;
subpar("c_ForestFish","JPN") = 0.297548741102219 ;
subpar("c_ForestFish","IND") = 0.776154339313507 ;
subpar("c_ForestFish","SSA") = 0.755223333835602 ;
subpar("c_ForestFish","ROW") = 0.664041578769684 ;
subpar("c_Svces","USA") = 0.120267875492573 ;
subpar("c_Svces","EU_28") = 0.187432020902634 ;
subpar("c_Svces","CHN") = 0.459456413984299 ;
subpar("c_Svces","JPN") = 0.218742087483406 ;
subpar("c_Svces","IND") = 0.674019038677216 ;
subpar("c_Svces","SSA") = 0.612254023551941 ;
subpar("c_Svces","ROW") = 0.345339864492416 ;
parameter esubc(*,*) ;
parameter esubt(*,*) ;
parameter esubq(*,*) ;
parameter etrae(*,*) ;
etrae("Land","USA") = -1 ;
etrae("Land","EU_28") = -1 ;
etrae("Land","CHN") = -1 ;
etrae("Land","JPN") = -1 ;
etrae("Land","IND") = -1 ;
etrae("Land","SSA") = -1 ;
etrae("Land","ROW") = -1 ;
parameter esubg(*) ;
esubg("USA") = 1 ;
esubg("EU_28") = 1 ;
esubg("CHN") = 1 ;
esubg("JPN") = 1 ;
esubg("IND") = 1 ;
esubg("SSA") = 1 ;
esubg("ROW") = 1 ;
parameter rorFlex0(*) ;
rorFlex0("USA") = 10 ;
rorFlex0("EU_28") = 10 ;
rorFlex0("CHN") = 10 ;
rorFlex0("JPN") = 10 ;
rorFlex0("IND") = 10 ;
rorFlex0("SSA") = 10 ;
rorFlex0("ROW") = 10 ;
parameter esubi(*) ;
parameter esubs(*) ;
esubs("c_Svces") = 1 ;

parameter esubd(*,*) ;
esubd("c_Rice","USA") = 3.5701117515563965 ;
esubd("c_Crops","USA") = 2.355346918106079 ;
esubd("c_Livestock","USA") = 2.2513487339019775 ;
esubd("c_FoodProc","USA") = 2.4752025604248047 ;
esubd("c_Energy","USA") = 3.87314772605896 ;
esubd("c_Textiles","USA") = 3.783996343612671 ;
esubd("c_Chem","USA") = 3.299999713897705 ;
esubd("c_Manuf","USA") = 3.5646274089813232 ;
esubd("c_ForestFish","USA") = 1.83556067943573 ;
esubd("c_Svces","USA") = 1.9136810302734375 ;
esubd("c_Rice","EU_28") = 3.5701117515563965 ;
esubd("c_Crops","EU_28") = 2.355346918106079 ;
esubd("c_Livestock","EU_28") = 2.2513487339019775 ;
esubd("c_FoodProc","EU_28") = 2.4752025604248047 ;
esubd("c_Energy","EU_28") = 3.87314772605896 ;
esubd("c_Textiles","EU_28") = 3.783996343612671 ;
esubd("c_Chem","EU_28") = 3.299999713897705 ;
esubd("c_Manuf","EU_28") = 3.5646274089813232 ;
esubd("c_ForestFish","EU_28") = 1.83556067943573 ;
esubd("c_Svces","EU_28") = 1.9136810302734375 ;
esubd("c_Rice","CHN") = 3.5701117515563965 ;
esubd("c_Crops","CHN") = 2.355346918106079 ;
esubd("c_Livestock","CHN") = 2.2513487339019775 ;
esubd("c_FoodProc","CHN") = 2.4752025604248047 ;
esubd("c_Energy","CHN") = 3.87314772605896 ;
esubd("c_Textiles","CHN") = 3.783996343612671 ;
esubd("c_Chem","CHN") = 3.299999713897705 ;
esubd("c_Manuf","CHN") = 3.5646274089813232 ;
esubd("c_ForestFish","CHN") = 1.83556067943573 ;
esubd("c_Svces","CHN") = 1.9136810302734375 ;
esubd("c_Rice","JPN") = 3.5701117515563965 ;
esubd("c_Crops","JPN") = 2.355346918106079 ;
esubd("c_Livestock","JPN") = 2.2513487339019775 ;
esubd("c_FoodProc","JPN") = 2.4752025604248047 ;
esubd("c_Energy","JPN") = 3.87314772605896 ;
esubd("c_Textiles","JPN") = 3.783996343612671 ;
esubd("c_Chem","JPN") = 3.299999713897705 ;
esubd("c_Manuf","JPN") = 3.5646274089813232 ;
esubd("c_ForestFish","JPN") = 1.83556067943573 ;
esubd("c_Svces","JPN") = 1.9136810302734375 ;
esubd("c_Rice","IND") = 3.5701117515563965 ;
esubd("c_Crops","IND") = 2.355346918106079 ;
esubd("c_Livestock","IND") = 2.2513487339019775 ;
esubd("c_FoodProc","IND") = 2.4752025604248047 ;
esubd("c_Energy","IND") = 3.87314772605896 ;
esubd("c_Textiles","IND") = 3.783996343612671 ;
esubd("c_Chem","IND") = 3.299999713897705 ;
esubd("c_Manuf","IND") = 3.5646274089813232 ;
esubd("c_ForestFish","IND") = 1.83556067943573 ;
esubd("c_Svces","IND") = 1.9136810302734375 ;
esubd("c_Rice","SSA") = 3.5701117515563965 ;
esubd("c_Crops","SSA") = 2.355346918106079 ;
esubd("c_Livestock","SSA") = 2.2513487339019775 ;
esubd("c_FoodProc","SSA") = 2.4752025604248047 ;
esubd("c_Energy","SSA") = 3.87314772605896 ;
esubd("c_Textiles","SSA") = 3.783996343612671 ;
esubd("c_Chem","SSA") = 3.299999713897705 ;
esubd("c_Manuf","SSA") = 3.5646274089813232 ;
esubd("c_ForestFish","SSA") = 1.83556067943573 ;
esubd("c_Svces","SSA") = 1.9136810302734375 ;
esubd("c_Rice","ROW") = 3.5701117515563965 ;
esubd("c_Crops","ROW") = 2.355346918106079 ;
esubd("c_Livestock","ROW") = 2.2513487339019775 ;
esubd("c_FoodProc","ROW") = 2.4752025604248047 ;
esubd("c_Energy","ROW") = 3.87314772605896 ;
esubd("c_Textiles","ROW") = 3.783996343612671 ;
esubd("c_Chem","ROW") = 3.299999713897705 ;
esubd("c_Manuf","ROW") = 3.5646274089813232 ;
esubd("c_ForestFish","ROW") = 1.83556067943573 ;
esubd("c_Svces","ROW") = 1.9136810302734375 ;
parameter esubm(*,*) ;
esubm("c_Rice","USA") = 5.403444766998291 ;
esubm("c_Crops","USA") = 4.90903377532959 ;
esubm("c_Livestock","USA") = 4.996641159057617 ;
esubm("c_FoodProc","USA") = 4.961065292358398 ;
esubm("c_Energy","USA") = 11.092328071594238 ;
esubm("c_Textiles","USA") = 7.587846755981445 ;
esubm("c_Chem","USA") = 6.59999942779541 ;
esubm("c_Manuf","USA") = 7.44317626953125 ;
esubm("c_ForestFish","USA") = 3.620230197906494 ;
esubm("c_Svces","USA") = 3.8036043643951416 ;
esubm("c_Rice","EU_28") = 5.403444766998291 ;
esubm("c_Crops","EU_28") = 4.90903377532959 ;
esubm("c_Livestock","EU_28") = 4.996641159057617 ;
esubm("c_FoodProc","EU_28") = 4.961065292358398 ;
esubm("c_Energy","EU_28") = 11.092328071594238 ;
esubm("c_Textiles","EU_28") = 7.587846755981445 ;
esubm("c_Chem","EU_28") = 6.59999942779541 ;
esubm("c_Manuf","EU_28") = 7.44317626953125 ;
esubm("c_ForestFish","EU_28") = 3.620230197906494 ;
esubm("c_Svces","EU_28") = 3.8036043643951416 ;
esubm("c_Rice","CHN") = 5.403444766998291 ;
esubm("c_Crops","CHN") = 4.90903377532959 ;
esubm("c_Livestock","CHN") = 4.996641159057617 ;
esubm("c_FoodProc","CHN") = 4.961065292358398 ;
esubm("c_Energy","CHN") = 11.092328071594238 ;
esubm("c_Textiles","CHN") = 7.587846755981445 ;
esubm("c_Chem","CHN") = 6.59999942779541 ;
esubm("c_Manuf","CHN") = 7.44317626953125 ;
esubm("c_ForestFish","CHN") = 3.620230197906494 ;
esubm("c_Svces","CHN") = 3.8036043643951416 ;
esubm("c_Rice","JPN") = 5.403444766998291 ;
esubm("c_Crops","JPN") = 4.90903377532959 ;
esubm("c_Livestock","JPN") = 4.996641159057617 ;
esubm("c_FoodProc","JPN") = 4.961065292358398 ;
esubm("c_Energy","JPN") = 11.092328071594238 ;
esubm("c_Textiles","JPN") = 7.587846755981445 ;
esubm("c_Chem","JPN") = 6.59999942779541 ;
esubm("c_Manuf","JPN") = 7.44317626953125 ;
esubm("c_ForestFish","JPN") = 3.620230197906494 ;
esubm("c_Svces","JPN") = 3.8036043643951416 ;
esubm("c_Rice","IND") = 5.403444766998291 ;
esubm("c_Crops","IND") = 4.90903377532959 ;
esubm("c_Livestock","IND") = 4.996641159057617 ;
esubm("c_FoodProc","IND") = 4.961065292358398 ;
esubm("c_Energy","IND") = 11.092328071594238 ;
esubm("c_Textiles","IND") = 7.587846755981445 ;
esubm("c_Chem","IND") = 6.59999942779541 ;
esubm("c_Manuf","IND") = 7.44317626953125 ;
esubm("c_ForestFish","IND") = 3.620230197906494 ;
esubm("c_Svces","IND") = 3.8036043643951416 ;
esubm("c_Rice","SSA") = 5.403444766998291 ;
esubm("c_Crops","SSA") = 4.90903377532959 ;
esubm("c_Livestock","SSA") = 4.996641159057617 ;
esubm("c_FoodProc","SSA") = 4.961065292358398 ;
esubm("c_Energy","SSA") = 11.092328071594238 ;
esubm("c_Textiles","SSA") = 7.587846755981445 ;
esubm("c_Chem","SSA") = 6.59999942779541 ;
esubm("c_Manuf","SSA") = 7.44317626953125 ;
esubm("c_ForestFish","SSA") = 3.620230197906494 ;
esubm("c_Svces","SSA") = 3.8036043643951416 ;
esubm("c_Rice","ROW") = 5.403444766998291 ;
esubm("c_Crops","ROW") = 4.90903377532959 ;
esubm("c_Livestock","ROW") = 4.996641159057617 ;
esubm("c_FoodProc","ROW") = 4.961065292358398 ;
esubm("c_Energy","ROW") = 11.092328071594238 ;
esubm("c_Textiles","ROW") = 7.587846755981445 ;
esubm("c_Chem","ROW") = 6.59999942779541 ;
esubm("c_Manuf","ROW") = 7.44317626953125 ;
esubm("c_ForestFish","ROW") = 3.620230197906494 ;
esubm("c_Svces","ROW") = 3.8036043643951416 ;
parameter esubt(*,*) ;
parameter esubc(*,*) ;
parameter esubva(*,*) ;
esubva("a_Rice","USA") = 0.513552725315094 ;
esubva("a_Crops","USA") = 0.2516225278377533 ;
esubva("a_Livestock","USA") = 0.2516225278377533 ;
esubva("a_FoodProc","USA") = 1.1200000047683716 ;
esubva("a_Energy","USA") = 0.5747575759887695 ;
esubva("a_Textiles","USA") = 1.2599999904632568 ;
esubva("a_Chem","USA") = 1.2599999904632568 ;
esubva("a_Manuf","USA") = 1.196712613105774 ;
esubva("a_ForestFish","USA") = 0.20000000298023224 ;
esubva("a_Svces","USA") = 1.3750618696212769 ;
esubva("a_Rice","EU_28") = 0.513552725315094 ;
esubva("a_Crops","EU_28") = 0.2516225278377533 ;
esubva("a_Livestock","EU_28") = 0.2516225278377533 ;
esubva("a_FoodProc","EU_28") = 1.1200000047683716 ;
esubva("a_Energy","EU_28") = 0.5747575759887695 ;
esubva("a_Textiles","EU_28") = 1.2599999904632568 ;
esubva("a_Chem","EU_28") = 1.2599999904632568 ;
esubva("a_Manuf","EU_28") = 1.196712613105774 ;
esubva("a_ForestFish","EU_28") = 0.20000000298023224 ;
esubva("a_Svces","EU_28") = 1.3750618696212769 ;
esubva("a_Rice","CHN") = 0.513552725315094 ;
esubva("a_Crops","CHN") = 0.2516225278377533 ;
esubva("a_Livestock","CHN") = 0.2516225278377533 ;
esubva("a_FoodProc","CHN") = 1.1200000047683716 ;
esubva("a_Energy","CHN") = 0.5747575759887695 ;
esubva("a_Textiles","CHN") = 1.2599999904632568 ;
esubva("a_Chem","CHN") = 1.2599999904632568 ;
esubva("a_Manuf","CHN") = 1.196712613105774 ;
esubva("a_ForestFish","CHN") = 0.20000000298023224 ;
esubva("a_Svces","CHN") = 1.3750618696212769 ;
esubva("a_Rice","JPN") = 0.513552725315094 ;
esubva("a_Crops","JPN") = 0.2516225278377533 ;
esubva("a_Livestock","JPN") = 0.2516225278377533 ;
esubva("a_FoodProc","JPN") = 1.1200000047683716 ;
esubva("a_Energy","JPN") = 0.5747575759887695 ;
esubva("a_Textiles","JPN") = 1.2599999904632568 ;
esubva("a_Chem","JPN") = 1.2599999904632568 ;
esubva("a_Manuf","JPN") = 1.196712613105774 ;
esubva("a_ForestFish","JPN") = 0.20000000298023224 ;
esubva("a_Svces","JPN") = 1.3750618696212769 ;
esubva("a_Rice","IND") = 0.513552725315094 ;
esubva("a_Crops","IND") = 0.2516225278377533 ;
esubva("a_Livestock","IND") = 0.2516225278377533 ;
esubva("a_FoodProc","IND") = 1.1200000047683716 ;
esubva("a_Energy","IND") = 0.5747575759887695 ;
esubva("a_Textiles","IND") = 1.2599999904632568 ;
esubva("a_Chem","IND") = 1.2599999904632568 ;
esubva("a_Manuf","IND") = 1.196712613105774 ;
esubva("a_ForestFish","IND") = 0.20000000298023224 ;
esubva("a_Svces","IND") = 1.3750618696212769 ;
esubva("a_Rice","SSA") = 0.513552725315094 ;
esubva("a_Crops","SSA") = 0.2516225278377533 ;
esubva("a_Livestock","SSA") = 0.2516225278377533 ;
esubva("a_FoodProc","SSA") = 1.1200000047683716 ;
esubva("a_Energy","SSA") = 0.5747575759887695 ;
esubva("a_Textiles","SSA") = 1.2599999904632568 ;
esubva("a_Chem","SSA") = 1.2599999904632568 ;
esubva("a_Manuf","SSA") = 1.196712613105774 ;
esubva("a_ForestFish","SSA") = 0.20000000298023224 ;
esubva("a_Svces","SSA") = 1.3750618696212769 ;
esubva("a_Rice","ROW") = 0.513552725315094 ;
esubva("a_Crops","ROW") = 0.2516225278377533 ;
esubva("a_Livestock","ROW") = 0.2516225278377533 ;
esubva("a_FoodProc","ROW") = 1.1200000047683716 ;
esubva("a_Energy","ROW") = 0.5747575759887695 ;
esubva("a_Textiles","ROW") = 1.2599999904632568 ;
esubva("a_Chem","ROW") = 1.2599999904632568 ;
esubva("a_Manuf","ROW") = 1.196712613105774 ;
esubva("a_ForestFish","ROW") = 0.20000000298023224 ;
esubva("a_Svces","ROW") = 1.3750618696212769 ;
parameter esubq(*,*) ;
parameter esubg(*) ;
esubg("USA") = 1.0 ;
esubg("EU_28") = 1.0 ;
esubg("CHN") = 1.0 ;
esubg("JPN") = 1.0 ;
esubg("IND") = 1.0 ;
esubg("SSA") = 1.0 ;
esubg("ROW") = 1.0 ;
parameter esubi(*) ;
parameter esubs(*) ;
esubs("c_Svces") = 1.0 ;
parameter etraq(*,*) ;
etraq("a_Rice","USA") = -9.999999974752427e-07 ;
etraq("a_Crops","USA") = -9.999999974752427e-07 ;
etraq("a_Livestock","USA") = -9.999999974752427e-07 ;
etraq("a_FoodProc","USA") = -9.999999974752427e-07 ;
etraq("a_Energy","USA") = -9.999999974752427e-07 ;
etraq("a_Textiles","USA") = -9.999999974752427e-07 ;
etraq("a_Chem","USA") = -9.999999974752427e-07 ;
etraq("a_Manuf","USA") = -9.999999974752427e-07 ;
etraq("a_ForestFish","USA") = -9.999999974752427e-07 ;
etraq("a_Svces","USA") = -9.999999974752427e-07 ;
etraq("a_Rice","EU_28") = -9.999999974752427e-07 ;
etraq("a_Crops","EU_28") = -9.999999974752427e-07 ;
etraq("a_Livestock","EU_28") = -9.999999974752427e-07 ;
etraq("a_FoodProc","EU_28") = -9.999999974752427e-07 ;
etraq("a_Energy","EU_28") = -9.999999974752427e-07 ;
etraq("a_Textiles","EU_28") = -9.999999974752427e-07 ;
etraq("a_Chem","EU_28") = -9.999999974752427e-07 ;
etraq("a_Manuf","EU_28") = -9.999999974752427e-07 ;
etraq("a_ForestFish","EU_28") = -9.999999974752427e-07 ;
etraq("a_Svces","EU_28") = -9.999999974752427e-07 ;
etraq("a_Rice","CHN") = -9.999999974752427e-07 ;
etraq("a_Crops","CHN") = -9.999999974752427e-07 ;
etraq("a_Livestock","CHN") = -9.999999974752427e-07 ;
etraq("a_FoodProc","CHN") = -9.999999974752427e-07 ;
etraq("a_Energy","CHN") = -9.999999974752427e-07 ;
etraq("a_Textiles","CHN") = -9.999999974752427e-07 ;
etraq("a_Chem","CHN") = -9.999999974752427e-07 ;
etraq("a_Manuf","CHN") = -9.999999974752427e-07 ;
etraq("a_ForestFish","CHN") = -9.999999974752427e-07 ;
etraq("a_Svces","CHN") = -9.999999974752427e-07 ;
etraq("a_Rice","JPN") = -9.999999974752427e-07 ;
etraq("a_Crops","JPN") = -9.999999974752427e-07 ;
etraq("a_Livestock","JPN") = -9.999999974752427e-07 ;
etraq("a_FoodProc","JPN") = -9.999999974752427e-07 ;
etraq("a_Energy","JPN") = -9.999999974752427e-07 ;
etraq("a_Textiles","JPN") = -9.999999974752427e-07 ;
etraq("a_Chem","JPN") = -9.999999974752427e-07 ;
etraq("a_Manuf","JPN") = -9.999999974752427e-07 ;
etraq("a_ForestFish","JPN") = -9.999999974752427e-07 ;
etraq("a_Svces","JPN") = -9.999999974752427e-07 ;
etraq("a_Rice","IND") = -9.999999974752427e-07 ;
etraq("a_Crops","IND") = -9.999999974752427e-07 ;
etraq("a_Livestock","IND") = -9.999999974752427e-07 ;
etraq("a_FoodProc","IND") = -9.999999974752427e-07 ;
etraq("a_Energy","IND") = -9.999999974752427e-07 ;
etraq("a_Textiles","IND") = -9.999999974752427e-07 ;
etraq("a_Chem","IND") = -9.999999974752427e-07 ;
etraq("a_Manuf","IND") = -9.999999974752427e-07 ;
etraq("a_ForestFish","IND") = -9.999999974752427e-07 ;
etraq("a_Svces","IND") = -9.999999974752427e-07 ;
etraq("a_Rice","SSA") = -9.999999974752427e-07 ;
etraq("a_Crops","SSA") = -9.999999974752427e-07 ;
etraq("a_Livestock","SSA") = -9.999999974752427e-07 ;
etraq("a_FoodProc","SSA") = -9.999999974752427e-07 ;
etraq("a_Energy","SSA") = -9.999999974752427e-07 ;
etraq("a_Textiles","SSA") = -9.999999974752427e-07 ;
etraq("a_Chem","SSA") = -9.999999974752427e-07 ;
etraq("a_Manuf","SSA") = -9.999999974752427e-07 ;
etraq("a_ForestFish","SSA") = -9.999999974752427e-07 ;
etraq("a_Svces","SSA") = -9.999999974752427e-07 ;
etraq("a_Rice","ROW") = -9.999999974752427e-07 ;
etraq("a_Crops","ROW") = -9.999999974752427e-07 ;
etraq("a_Livestock","ROW") = -9.999999974752427e-07 ;
etraq("a_FoodProc","ROW") = -9.999999974752427e-07 ;
etraq("a_Energy","ROW") = -9.999999974752427e-07 ;
etraq("a_Textiles","ROW") = -9.999999974752427e-07 ;
etraq("a_Chem","ROW") = -9.999999974752427e-07 ;
etraq("a_Manuf","ROW") = -9.999999974752427e-07 ;
etraq("a_ForestFish","ROW") = -9.999999974752427e-07 ;
etraq("a_Svces","ROW") = -9.999999974752427e-07 ;
parameter etrae(*,*) ;
etrae("Land","USA") = -1.0 ;
etrae("Land","EU_28") = -1.0 ;
etrae("Land","CHN") = -1.0 ;
etrae("Land","JPN") = -1.0 ;
etrae("Land","IND") = -1.0 ;
etrae("Land","SSA") = -1.0 ;
etrae("Land","ROW") = -1.0 ;
parameter incpar(*,*) ;
incpar("c_Rice","USA") = 9.999999974752427e-07 ;
incpar("c_Crops","USA") = 0.0017757414607331157 ;
incpar("c_Livestock","USA") = 0.5534712672233582 ;
incpar("c_FoodProc","USA") = 0.46503061056137085 ;
incpar("c_Energy","USA") = 0.9255603551864624 ;
incpar("c_Textiles","USA") = 0.5405119061470032 ;
incpar("c_Chem","USA") = 0.9759130477905273 ;
incpar("c_Manuf","USA") = 0.9699983596801758 ;
incpar("c_ForestFish","USA") = 0.8864712715148926 ;
incpar("c_Svces","USA") = 1.0665315389633179 ;
incpar("c_Rice","EU_28") = 0.0021296499762684107 ;
incpar("c_Crops","EU_28") = 0.008234397508203983 ;
incpar("c_Livestock","EU_28") = 0.5648928880691528 ;
incpar("c_FoodProc","EU_28") = 0.4672154486179352 ;
incpar("c_Energy","EU_28") = 0.9857451915740967 ;
incpar("c_Textiles","EU_28") = 0.5446942448616028 ;
incpar("c_Chem","EU_28") = 1.0367852449417114 ;
incpar("c_Manuf","EU_28") = 1.028767466545105 ;
incpar("c_ForestFish","EU_28") = 0.7550605535507202 ;
incpar("c_Svces","EU_28") = 1.1210952997207642 ;
incpar("c_Rice","CHN") = 0.16899505257606506 ;
incpar("c_Crops","CHN") = 0.16976863145828247 ;
incpar("c_Livestock","CHN") = 0.47895947098731995 ;
incpar("c_FoodProc","CHN") = 0.4082420766353607 ;
incpar("c_Energy","CHN") = 0.9920838475227356 ;
incpar("c_Textiles","CHN") = 0.4675910770893097 ;
incpar("c_Chem","CHN") = 1.0391533374786377 ;
incpar("c_Manuf","CHN") = 1.016089677810669 ;
incpar("c_ForestFish","CHN") = 0.48907721042633057 ;
incpar("c_Svces","CHN") = 1.3888039588928223 ;
incpar("c_Rice","JPN") = 9.99999883788405e-07 ;
incpar("c_Crops","JPN") = 0.007495040539652109 ;
incpar("c_Livestock","JPN") = 0.5718338489532471 ;
incpar("c_FoodProc","JPN") = 0.4596375823020935 ;
incpar("c_Energy","JPN") = 0.9596258997917175 ;
incpar("c_Textiles","JPN") = 0.5583386421203613 ;
incpar("c_Chem","JPN") = 1.007901906967163 ;
incpar("c_Manuf","JPN") = 1.0034470558166504 ;
incpar("c_ForestFish","JPN") = 0.7261424660682678 ;
incpar("c_Svces","JPN") = 1.0885621309280396 ;
incpar("c_Rice","IND") = 0.4789770841598511 ;
incpar("c_Crops","IND") = 0.4795795679092407 ;
incpar("c_Livestock","IND") = 0.6619587540626526 ;
incpar("c_FoodProc","IND") = 0.6111623644828796 ;
incpar("c_Energy","IND") = 0.9125449061393738 ;
incpar("c_Textiles","IND") = 0.6568529009819031 ;
incpar("c_Chem","IND") = 0.7550168633460999 ;
incpar("c_Manuf","IND") = 0.759208619594574 ;
incpar("c_ForestFish","IND") = 0.7171699404716492 ;
incpar("c_Svces","IND") = 1.3123860359191895 ;
incpar("c_Rice","SSA") = 0.5187476277351379 ;
incpar("c_Crops","SSA") = 0.5027121305465698 ;
incpar("c_Livestock","SSA") = 0.8359147906303406 ;
incpar("c_FoodProc","SSA") = 0.740738034248352 ;
incpar("c_Energy","SSA") = 1.1294291019439697 ;
incpar("c_Textiles","SSA") = 0.7822679877281189 ;
incpar("c_Chem","SSA") = 1.0298198461532593 ;
incpar("c_Manuf","SSA") = 1.1115014553070068 ;
incpar("c_ForestFish","SSA") = 0.9845145344734192 ;
incpar("c_Svces","SSA") = 1.5830665826797485 ;
incpar("c_Rice","ROW") = 0.3224232792854309 ;
incpar("c_Crops","ROW") = 0.22881555557250977 ;
incpar("c_Livestock","ROW") = 0.5907714366912842 ;
incpar("c_FoodProc","ROW") = 0.4678422510623932 ;
incpar("c_Energy","ROW") = 1.008030652999878 ;
incpar("c_Textiles","ROW") = 0.5414489507675171 ;
incpar("c_Chem","ROW") = 1.047580599784851 ;
incpar("c_Manuf","ROW") = 1.0406805276870728 ;
incpar("c_ForestFish","ROW") = 0.6832205653190613 ;
incpar("c_Svces","ROW") = 1.188859462738037 ;
parameter subpar(*,*) ;
subpar("c_Rice","USA") = 0.9999989867210388 ;
subpar("c_Crops","USA") = 0.9973615407943726 ;
subpar("c_Livestock","USA") = 0.19281397759914398 ;
subpar("c_FoodProc","USA") = 0.22462084889411926 ;
subpar("c_Energy","USA") = 0.12436052411794662 ;
subpar("c_Textiles","USA") = 0.19674129784107208 ;
subpar("c_Chem","USA") = 0.11848411709070206 ;
subpar("c_Manuf","USA") = 0.11917608231306076 ;
subpar("c_ForestFish","USA") = 0.13422086834907532 ;
subpar("c_Svces","USA") = 0.12026787549257278 ;
subpar("c_Rice","EU_28") = 0.9949529767036438 ;
subpar("c_Crops","EU_28") = 0.9877716302871704 ;
subpar("c_Livestock","EU_28") = 0.3470960259437561 ;
subpar("c_FoodProc","EU_28") = 0.3680952787399292 ;
subpar("c_Energy","EU_28") = 0.21473559737205505 ;
subpar("c_Textiles","EU_28") = 0.31047147512435913 ;
subpar("c_Chem","EU_28") = 0.20758363604545593 ;
subpar("c_Manuf","EU_28") = 0.19404074549674988 ;
subpar("c_ForestFish","EU_28") = 0.30979296565055847 ;
subpar("c_Svces","EU_28") = 0.18743202090263367 ;
subpar("c_Rice","CHN") = 0.8560618758201599 ;
subpar("c_Crops","CHN") = 0.8556308150291443 ;
subpar("c_Livestock","CHN") = 0.6868976354598999 ;
subpar("c_FoodProc","CHN") = 0.7226508259773254 ;
subpar("c_Energy","CHN") = 0.5264045000076294 ;
subpar("c_Textiles","CHN") = 0.6896890997886658 ;
subpar("c_Chem","CHN") = 0.5154314041137695 ;
subpar("c_Manuf","CHN") = 0.5208292603492737 ;
subpar("c_ForestFish","CHN") = 0.6838669776916504 ;
subpar("c_Svces","CHN") = 0.4594564139842987 ;
subpar("c_Rice","JPN") = 0.9999989867210388 ;
subpar("c_Crops","JPN") = 0.9911714196205139 ;
subpar("c_Livestock","JPN") = 0.3369477689266205 ;
subpar("c_FoodProc","JPN") = 0.3920135200023651 ;
subpar("c_Energy","JPN") = 0.23534545302391052 ;
subpar("c_Textiles","JPN") = 0.3423144221305847 ;
subpar("c_Chem","JPN") = 0.22564250230789185 ;
subpar("c_Manuf","JPN") = 0.2265075296163559 ;
subpar("c_ForestFish","JPN") = 0.29754874110221863 ;
subpar("c_Svces","JPN") = 0.21874208748340607 ;
subpar("c_Rice","IND") = 0.8384756445884705 ;
subpar("c_Crops","IND") = 0.8383111357688904 ;
subpar("c_Livestock","IND") = 0.7894253134727478 ;
subpar("c_FoodProc","IND") = 0.8033221960067749 ;
subpar("c_Energy","IND") = 0.7368935942649841 ;
subpar("c_Textiles","IND") = 0.7899128794670105 ;
subpar("c_Chem","IND") = 0.767018735408783 ;
subpar("c_Manuf","IND") = 0.7662861943244934 ;
subpar("c_ForestFish","IND") = 0.7761543393135071 ;
subpar("c_Svces","IND") = 0.6740190386772156 ;
subpar("c_Rice","SSA") = 0.8864633440971375 ;
subpar("c_Crops","SSA") = 0.8908513784408569 ;
subpar("c_Livestock","SSA") = 0.7854576706886292 ;
subpar("c_FoodProc","SSA") = 0.7839372754096985 ;
subpar("c_Energy","SSA") = 0.6747711896896362 ;
subpar("c_Textiles","SSA") = 0.7754455804824829 ;
subpar("c_Chem","SSA") = 0.7078821659088135 ;
subpar("c_Manuf","SSA") = 0.6884028911590576 ;
subpar("c_ForestFish","SSA") = 0.7552233338356018 ;
subpar("c_Svces","SSA") = 0.6122540235519409 ;
subpar("c_Rice","ROW") = 0.8864554166793823 ;
subpar("c_Crops","ROW") = 0.8998361229896545 ;
subpar("c_Livestock","ROW") = 0.6589668393135071 ;
subpar("c_FoodProc","ROW") = 0.6235068440437317 ;
subpar("c_Energy","ROW") = 0.4335831105709076 ;
subpar("c_Textiles","ROW") = 0.5815315842628479 ;
subpar("c_Chem","ROW") = 0.4272919297218323 ;
subpar("c_Manuf","ROW") = 0.3748440146446228 ;
subpar("c_ForestFish","ROW") = 0.6640415787696838 ;
subpar("c_Svces","ROW") = 0.3453398644924164 ;
parameter rorFlex0(*) ;
rorFlex0("USA") = 10.0 ;
rorFlex0("EU_28") = 10.0 ;
rorFlex0("CHN") = 10.0 ;
rorFlex0("JPN") = 10.0 ;
rorFlex0("IND") = 10.0 ;
rorFlex0("SSA") = 10.0 ;
rorFlex0("ROW") = 10.0 ;
parameter fbep(*,*,*) ; fbep(fp,a0,r) = 0 ;
parameter ftrv(*,*,*) ; ftrv(fp,a0,r) = evfp(fp,a0,r) - evfb(fp,a0,r) ;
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
