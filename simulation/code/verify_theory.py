"""
verify_theory.py -- independent numerical checks of every closed-form result.
Run:  python3 verify_theory.py      (must end with ALL CHECKS PASSED)
Writes output/theory.json used by make_figures.py and the manuscript tables.
"""
import json, os
import numpy as np
from scipy.integrate import quad, cumulative_trapezoid
from scipy.special import gamma as Gamma
import hazardlaws as hl

OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)
res, fails = {}, []

def check(name, err, tol):
    ok = bool(err <= tol)
    print(f"[{'ok' if ok else 'FAIL'}] {name}: err = {err:.3e} (tol {tol:.0e})")
    if not ok:
        fails.append(name)
    return float(err)

E = 1.0
dists = {"Weibull m=4": hl.weibull(1.0, 4.0), "Weibull m=1.5": hl.weibull(1.0, 1.5),
         "lognormal s=0.3": hl.lognormal(0.0, 0.3), "gamma a=6": hl.gamma_dist(6.0, 1 / 6),
         "log-logistic b=4": hl.loglogistic(1.0, 4.0)}

# --- Prop. 1: tangent identity dsigma/dkappa = E S (1 - r) ------------------
k = np.linspace(0.05, 2.5, 20001)
for nm, d in dists.items():
    num = np.gradient(d.sigma(k, E), k)
    ana = E * d.S(k) * (1 - d.gfr(k))
    check(f"tangent identity, {nm}", np.max(np.abs(num - ana)[5:-5]), 1e-6)

# --- Prop. 2: peak at r = 1 ---------------------------------------------------
res["peaks"] = {}
for nm, d in dists.items():
    kk = np.linspace(1e-6, 6, 600001)
    kp_num = kk[np.argmax(d.sigma(kk))]
    kp_gfr = hl.peak_by_gfr(d, 6.0)
    check(f"peak at r=1, {nm}", abs(kp_num - kp_gfr), 2e-5)
    r = d.gfr(kk[(d.S(kk) > 1e-12)])
    igfr = bool(np.all(np.diff(r) >= -1e-9))
    res["peaks"][nm] = dict(kp=float(kp_gfr), Sp=float(d.S(kp_gfr)), IGFR=igfr)
# closed form for Weibull: kp = theta m^{-1/m}, Sp = e^{-1/m}
for m in (1.5, 2.0, 4.0, 8.0):
    d = hl.weibull(1.0, m)
    check(f"Weibull closed-form peak m={m}", abs(hl.peak_by_gfr(d, 6.0) - m ** (-1 / m)), 2e-5)

# --- mixture: non-IGFR, two peaks ---------------------------------------------
mix = hl.mixture(hl.weibull(1.0, 12.0), hl.weibull(2.2, 12.0), 0.55)
kk = np.linspace(1e-4, 4, 400001)
s = mix.sigma(kk)
ds = np.diff(s)
nmax = int(np.sum((ds[:-1] > 0) & (ds[1:] <= 0)))
r = mix.gfr(kk)
live = mix.S(kk)[:-1] > 1e-12          # ignore floating-point underflow in the far tail
ncross = int(np.sum((r[:-1] < 1) & (r[1:] >= 1) & live))
print(f"mixture: local maxima of sigma = {nmax}, up-crossings of r=1 = {ncross}")
if not (nmax == 2 and ncross == 2):
    fails.append("mixture two peaks")
res["mixture"] = dict(n_maxima=nmax, n_crossings=ncross)

# --- Prop. 3: dissipation = (E/2) partial second moment ------------------------
for nm, d in dists.items():
    kk = np.linspace(0, 3.0, 300001)
    sig = d.sigma(kk, E)
    work = cumulative_trapezoid(sig, kk, initial=0)
    Wd = work - 0.5 * sig * kk
    idx = [50000, 120000, 200000, 300000]
    err = max(abs(Wd[i] - 0.5 * E * hl.moment2(d, kk[i])) for i in idx)
    check(f"dissipation identity, {nm}", err, 1e-8)
# Weibull closed form g_f = (E/2) theta^2 Gamma(1+2/m)
for m in (1.5, 4.0):
    d = hl.weibull(1.0, m)
    gf_num = quad(lambda x: float(d.sigma(x)), 0, np.inf, limit=400)[0]
    check(f"Weibull g_f closed form m={m}", abs(gf_num - 0.5 * Gamma(1 + 2 / m)), 1e-8)

# --- tail GFR classification (log-logistic, r(inf) = beta) ---------------------
res["loglogistic"] = {}
for beta in (0.8, 1.5, 3.0):
    d = hl.loglogistic(1.0, beta)
    W = [quad(lambda x: float(d.sigma(x)), 0, K, limit=400)[0] for K in (1e2, 1e4)]
    kk = np.logspace(-3, 3, 200001)
    has_peak = bool(np.any(d.gfr(kk) >= 1))
    res["loglogistic"][str(beta)] = dict(has_peak=has_peak, W_1e2=W[0], W_1e4=W[1])
    print(f"log-logistic beta={beta}: peak={has_peak}, work to 1e2={W[0]:.3g}, to 1e4={W[1]:.3g}")
ll = res["loglogistic"]
if not (ll["0.8"]["has_peak"] is False and ll["1.5"]["has_peak"] and ll["3.0"]["has_peak"]
        and ll["1.5"]["W_1e4"] > 5 * ll["1.5"]["W_1e2"]
        and abs(ll["3.0"]["W_1e4"] - ll["3.0"]["W_1e2"]) < 1e-2 * ll["3.0"]["W_1e2"]):
    fails.append("tail classification")

# --- shape factors and optimality ---------------------------------------------
res["zeta"] = {}
for nm in hl.SHAPES:
    a = hl.shape_area(nm)
    z = hl.shape_zeta(nm)
    res["zeta"][nm] = dict(area=a, zeta=z)
    check(f"unit area of shape {nm}", abs(a - 1.0), 2e-6)
    print(f"   zeta[{nm}] = {z:.4f}")
check("zeta linear = 1/2", abs(res["zeta"]["linear"]["zeta"] - 0.5), 1e-6)
check("zeta exponential = 1", abs(res["zeta"]["exponential"]["zeta"] - 1.0), 1e-6)
check("zeta bilinear = 5/6", abs(res["zeta"]["bilinear"]["zeta"] - 5 / 6), 1e-6)
check("zeta Gaussian = sqrt(pi/2) e^-1/2", abs(res["zeta"]["Gaussian"]["zeta"] - np.sqrt(np.pi / 2) * np.exp(-0.5)), 1e-5)

rng = np.random.default_rng(2026)
zmin = np.inf
for trial in range(20000):
    n = rng.integers(2, 12)
    x = np.concatenate([[0], np.sort(rng.random(n - 1)), [1.0]]) * rng.uniform(0.5, 5)
    y = np.concatenate([[1.0], np.sort(rng.random(n - 1))[::-1], [0.0]])
    area = np.trapezoid(y, x)
    slope = np.max(np.abs(np.diff(y) / np.diff(x)))
    zmin = min(zmin, area * slope)
print(f"random monotone softening curves: min zeta = {zmin:.6f} (theorem: >= 0.5)")
if zmin < 0.5 - 1e-12:
    fails.append("optimality")
res["zeta_random_min"] = float(zmin)

# --- hazard decomposition lambda = 1/kappa + mu after the peak ---------------
law = hl.CrackBandLaw("Hordijk", 1.0, 1.0, 1.0, 0.2, "A")
kk = np.linspace(law.k0 * 1.001, law.k0 + 2.0, 200001)
S = 1 - law.damage(kk)
lam = -np.gradient(np.log(S), kk)
sig = law.stress(kk)
mu = -np.gradient(np.log(np.maximum(sig, 1e-300)), kk)
ok = sig > 1e-6
check("lambda = 1/kappa + mu (Hordijk, variant A)", np.max(np.abs(lam - 1 / kk - mu)[ok][5:-5]), 1e-6)

# --- Markov bound h_max <= 2 l_ch S_p for statistical (Weibull) laws ----------
res["weibull_table"] = []
for m in (1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0):
    d = hl.weibull(1.0, m)
    kp = m ** (-1 / m)
    Sp = np.exp(-1 / m)
    sp = kp * Sp                                   # sigma_p with E = theta = 1
    gpre = 0.5 * hl.moment2(d, kp) + 0.5 * kp ** 2 * Sp
    gpre_q = quad(lambda x: float(d.sigma(x)), 0, kp)[0]
    check(f"g_pre closed form Weibull m={m}", abs(gpre - gpre_q), 1e-9)
    gf = 0.5 * Gamma(1 + 2 / m)
    gpost = gf - gpre
    kk = np.linspace(kp, kp + 12 * m ** (-1 / m) + 5, 400001)
    z = hl.zeta_intrinsic(kk, d.sigma(kk), kp)
    ratio_hmax = (1.0 / gpre) / (2.0 * Sp / sp ** 2)   # (G_F/g_pre)/(2 l_ch S_p) with G_F=1
    if ratio_hmax > 1 + 1e-12:
        fails.append(f"Markov bound m={m}")
    res["weibull_table"].append(dict(m=m, kp=kp, Sp=Sp, Egpre_sp2=gpre / sp ** 2,
                                     gf_over_gpre=gf / gpre, zeta=z, hmax_ratio=ratio_hmax))
    print(f"Weibull m={m:5.1f}: S_p={Sp:.4f}  E g_pre/sp^2={gpre/sp**2:.4f}  "
          f"h_max/(2 l_ch S_p)={ratio_hmax:.4f}  zeta={z:.4f}")

with open(os.path.join(OUT, "theory.json"), "w") as fh:
    json.dump(res, fh, indent=1)
print("\nALL CHECKS PASSED" if not fails else f"\nFAILED: {fails}")
