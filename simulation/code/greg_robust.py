"""
greg_robust.py -- robustness of the two conclusions drawn from the curves of Gregoire et al. (2013):
(i) linear softening gives the largest curve error of the five shapes, (ii) the nonlinear shapes give
nearly the same G_F. Each variant changes one choice of greg_fit.py and refits f_t and G_F of every shape.

Variants: base; post-peak part of the curves only; CMOD up to 0.25 mm only; E -10 % and +10 %;
half-notched beams only; short-notched beams only; each of the eight beams left out in turn.
Writes output/greg_robust.json.
"""
import json, os
import numpy as np
from scipy.optimize import minimize
import greg_fit as gf
import hazardlaws as hl

T, R = gf.load_tests(), gf.load_runs()
base = json.load(open(os.path.join(gf.OUT, "greg_fit.json")))
E0 = base["E_fit"]
PH = {(a, s): gf.Phi(R, a, s) for a in gf.NOTCHED for s in gf.SHAPES}
BEAMS = [(a, D) for a in gf.NOTCHED for D in gf.DEPTHS]


def err(ph, a, D, E, ft, GF, mode, npts=120):
    t = T[(a, D)]
    cm, Pm = ph.curve(D, E, ft, GF)
    if cm is None:
        return np.inf
    lo = t["cpk"] if mode == "postpeak" else 0.0
    hi = min(t["c"].max(), 0.25) if mode == "cmod025" else t["c"].max()
    cq = np.linspace(lo, hi, npts + 1)[1:]
    Pt = np.interp(cq, t["c"], t["P"]); Pmod = np.interp(cq, cm, Pm, right=np.nan)
    if np.any(~np.isfinite(Pmod)):
        return np.inf
    return float(np.sqrt(np.mean(((Pmod - Pt) / t["Pmax"]) ** 2)))


def fit(s, beams, E, mode):
    def obj(p):
        ft, GF = np.exp(p)
        e = np.array([err(PH[(a, s)], a, D, E, ft, GF, mode) for a, D in beams])
        return np.inf if np.any(~np.isfinite(e)) else float(np.mean(e ** 2))
    cf = base["shapes"][s]["curvefit"]
    best = None
    for f0, g0 in [(cf["ft"], cf["GF"]), (cf["ft"] * 1.1, cf["GF"] * 0.9), (cf["ft"] * 0.9, cf["GF"] * 1.1)]:
        r = minimize(obj, np.log([f0, g0]), method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-12, maxiter=2000))
        if best is None or r.fun < best.fun:
            best = r
    ft, GF = np.exp(best.x)
    return dict(ft=float(ft), GF=float(GF), rms=float(np.sqrt(best.fun)))


variants = {"base": (BEAMS, E0, "all"), "post-peak only": (BEAMS, E0, "postpeak"),
            "CMOD up to 0.25 mm": (BEAMS, E0, "cmod025"), "E - 10 %": (BEAMS, 0.9 * E0, "all"),
            "E + 10 %": (BEAMS, 1.1 * E0, "all"),
            "a0/D = 0.5 only": ([b for b in BEAMS if b[0] == 0.5], E0, "all"),
            "a0/D = 0.2 only": ([b for b in BEAMS if b[0] == 0.2], E0, "all")}
for b in BEAMS:
    variants[f"without a0/D = {b[0]}, D = {b[1]} mm"] = ([c for c in BEAMS if c != b], E0, "all")

out = {}
for name, (beams, E, mode) in variants.items():
    r = {s: fit(s, beams, E, mode) for s in gf.SHAPES}
    nl = [s for s in gf.SHAPES if s != "linear"]
    worst = max(r, key=lambda s: r[s]["rms"])
    gfs = [r[s]["GF"] for s in nl]
    out[name] = dict(fits=r, linear_worst=worst == "linear",
                     margin=r["linear"]["rms"] / max(r[s]["rms"] for s in nl),
                     GF_nl_min=min(gfs), GF_nl_max=max(gfs))
    print(f"{name:34s} " + " ".join(f"{s[:4]}={100*r[s]['rms']:.1f}" for s in gf.SHAPES) +
          f" | linear worst: {worst == 'linear'} ratio {out[name]['margin']:.2f} | G_F nl {1000*min(gfs):.0f}-{1000*max(gfs):.0f}", flush=True)
json.dump(out, open(os.path.join(gf.OUT, "greg_robust.json"), "w"), indent=1)
