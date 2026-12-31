* Depreciation that changes after the base year (equilibria.manage.project(
* depreciation={2016: 5.0, 2018: {"a-ely": 8.0}, 2020: 6.0})). Capital in 2014 and the
* years not named stay as upstream has them.
  deprA.fx(a,ttCal) $ sameas(ttCal,"2016") = deprA.l(a,ttCal) * 0.05/0.04;
  deprA.fx("a-ely",ttCal) $ sameas(ttCal,"2018") = 0.08;
  deprA.fx(a,ttCal) $ sameas(ttCal,"2020") = deprA.l(a,ttCal) * 0.06/0.04;
