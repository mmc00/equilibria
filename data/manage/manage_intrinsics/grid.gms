$title GAMS intrinsics ncpVUpow and sigmoid on a grid (equilibria, MANAGE port)
* Evaluates the two intrinsic functions MANAGE-WB's equations use
* (inc/model.inc:2027, 2070, 2079, 2163, 2775) on a grid and unloads the inputs
* and the values to grid.gdx, full double precision. Run in an empty folder:
*   gams ../grid.gms lo=3 o=/dev/null
* ncpVUpow(r, s, mu): the Veelken-Ulbrich smoothed min(r, s); the grid crosses
* the band |r - s| < mu, sits on its edge, and covers mu = 0 (no band).
* sigmoid(x) = 1/(1 + exp(-x)), from x = -1000 to 1000.

set v "ncpVUpow points" / v1*v64 /;
set g "sigmoid points" / g1*g147 /;

parameter r(v), s(v), mu(v), vu(v) "ncpVUpow(r(v), s(v), mu(v))";
parameter x(g), sg(g) "sigmoid(x(g))";

* --- band crossings: r = s + t with s = 0 (so r - s = t exactly) and s = 0.8
set k "offsets as a multiple of mu" / k1*k13 /;
parameter off(k) / k1 0, k2 0.5, k3 -0.5, k4 0.999999, k5 -0.999999, k6 1, k7 -1,
                   k8 1.000001, k9 -1.000001, k10 2, k11 -2, k12 0.123, k13 -0.77 /;
set m "band widths" / m1*m2 /;
parameter mus(m) / m1 1e-7, m2 0.25 /;
set vmap(v,m,k,*) "point v: mu, offset, base s";
scalar n / 0 /;
loop((m,k),
   n = n + 1;
   loop(v $ (ord(v) = n), s(v) = 0;   mu(v) = mus(m); r(v) = s(v) + off(k)*mus(m););
   n = n + 1;
   loop(v $ (ord(v) = n), s(v) = 0.8; mu(v) = mus(m); r(v) = s(v) + off(k)*mus(m););
);
* --- n = 52 here; mu = 0 (no band) and large differences
loop(v $ (ord(v) = 53), r(v) = 1.5;  s(v) = 0.5;  mu(v) = 0;);
loop(v $ (ord(v) = 54), r(v) = -2;   s(v) = 3;    mu(v) = 0;);
loop(v $ (ord(v) = 55), r(v) = 7;    s(v) = 7;    mu(v) = 1;);
loop(v $ (ord(v) = 56), r(v) = 123.4; s(v) = -56.7; mu(v) = 1e-7;);
* --- the arguments of e_xfmSup (model.inc:2775) at p/pgdpmp = 0.5, 0.75, 0.7500001, 1
parameter pr(v) / v57 0.5, v58 0.75, v59 0.7500001, v60 1 /;
r(v) $ (ord(v) > 56 and ord(v) < 61) = (sigmoid((pr(v) - 0.75)*25) - 1.E-4)*10;
s(v) $ (ord(v) > 56 and ord(v) < 61) = pr(v)**0.25;
mu(v) $ (ord(v) > 56 and ord(v) < 61) = 1.E-7;
* --- inside the band away from zero (values above 1)
loop(v $ (ord(v) = 61), r(v) = 3.125;  s(v) = 3;    mu(v) = 0.25;);
loop(v $ (ord(v) = 62), r(v) = 2.9;    s(v) = 3;    mu(v) = 0.25;);
loop(v $ (ord(v) = 63), r(v) = -41.3;  s(v) = -41.25; mu(v) = 0.5;);
loop(v $ (ord(v) = 64), r(v) = 17;     s(v) = 17 + 0.6e-7; mu(v) = 1.E-7;);

vu(v) = ncpVUpow(r(v), s(v), mu(v));

parameter xs(g) / g1 -1000, g2 -745, g3 -720, g4 -700, g5 -50, g6 -36.7, g7 -10,
                  g8 -1, g9 -1e-3, g10 -1e-12, g11 0, g12 1e-12, g13 1e-3, g14 0.5,
                  g15 1, g16 6.25, g17 10, g18 36.7, g19 37, g20 50, g21 700,
                  g22 745, g23 1000, g24 -6.25,
* where GAMS's sigmoid turns to 0 below
                  g25 -100, g26 -200, g27 -300, g28 -400, g29 -500, g30 -600,
                  g31 -650, g32 -680, g33 -690, g34 -695, g35 -699, g36 -699.9,
                  g37 -699.99, g38 -708, g39 -709, g40 -710 /;
x(g) = xs(g);
* --- and every integer from -600 to -500
x(g) $ (ord(g) > 40 and ord(g) < 142) = -600 + (ord(g) - 41);
* --- around -ln(1e250) = -575.6462732485114
parameter xe(g) / g142 -575.6, g143 -575.64, g144 -575.646, g145 -575.6462,
                  g146 -575.64628, g147 -575.65 /;
x(g) $ (ord(g) > 141) = xe(g);
sg(g) = sigmoid(x(g));

* zeros are not written to a GDX: eps marks a true zero
r(v) $ (r(v) = 0) = eps;  s(v) $ (s(v) = 0) = eps;  mu(v) $ (mu(v) = 0) = eps;
vu(v) $ (vu(v) = 0) = eps;  x(g) $ (x(g) = 0) = eps;  sg(g) $ (sg(g) = 0) = eps;
execute_unload 'grid.gdx', r, s, mu, vu, x, sg;
