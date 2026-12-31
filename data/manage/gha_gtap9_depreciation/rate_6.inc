* Depreciation of 6 % from the base year on, in the place of upstream's 4 %
* (equilibria.manage.project(depreciation=6.0)). Capital in 2014 is depreciation over
* the rate (gtapSamV6.gms:1668), so it is 4/6 of upstream's; the rates by activity keep
* their proportions.
  scalar p_ownRate / 0.06 /;
  defPar('capoutRate0')  = defPar('capoutRate0') * defPar('depr0')/p_ownRate;
  actPar(a,"depr","")    = actPar(a,"depr","") * p_ownRate/defPar('depr0');
  defPar('depr0')        = p_ownRate;
