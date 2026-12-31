* Another path of GDP and population for Ghana (equilibria.manage.project), read by
* run_projection.sh in inc/Base.inc after the projections of the bridge file and of the
* UN. A year not named keeps its own growth rate; population grows from 2014.
  parameter p_ownGdp(tf) / 2015 3.0, 2016 5.0, 2017 4.0, 2020 2.5 /;
  p_GDPProj(tf) $ p_ownGdp(tf) = p_ownGdp(tf);

  parameter p_ownPop(tf,age) /
     2016.PLT15 2.0, 2016.P1564 2.0, 2016.P65UP 2.0
     2017.PLT15 1.0, 2017.P1564 3.0, 2017.P65UP 4.0 /;
  parameter p_unGrowth(t,age);
  p_unGrowth(t,age) $ p_popAge0(t-1,age) = p_popAge0(t,age)/p_popAge0(t-1,age);
  p_unGrowth(t,age) $ sum(tf $ (sameas(tf,t) and p_ownPop(tf,age)),1) = 1 + sum(tf $ sameas(tf,t),p_ownPop(tf,age))/100;
  loop(t $ (t.val > %baseYear%), p_popAge0(t,age) = p_popAge0(t-1,age)*p_unGrowth(t,age));
