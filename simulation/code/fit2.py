"""Two-parameter refit (f_t, G_F) per shape, exact by dimensional analysis:
sigma_N = c_f f_t Phi_shape(D c_f^2 / c_G, alpha), Phi tabulated at D = 40..500 mm (log-linear interpolation,
linear extrapolation in log D).  Tests the identity G_f = G_F/(2 zeta): if notched-beam peaks are governed by the
initial fracture energy, the fitted G_F/(2 zeta) must be the same for all shapes."""
import json, glob, os
import numpy as np
from scipy.optimize import minimize
import hazardlaws as hl
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
from hoover_data import load
hv, _ = load()
ft, GF = 3.92, 0.070


def phi(s, a, Dq):
    rr = sorted([q for q in hv if q["shape"] == s and q["alpha"] == a], key=lambda q: q["D"])
    x = np.log([q["D"] for q in rr]); y = np.array([q["sN"] / ft for q in rr])
    xq = np.log(Dq)
    if xq < x[0]:
        return y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (xq - x[0])
    if xq > x[-1]:
        return y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (xq - x[-1])
    return np.interp(xq, x, y)


def resid(p, s, notched_only=False):
    cf, cG = np.exp(p)
    rows = [r for r in hv if r["shape"] == s and (r["alpha"] > 0 or not notched_only)]
    return np.array([np.log(cf * ft * phi(s, r["alpha"], r["D"] * cf ** 2 / cG) / r["test"]) for r in rows])


out = {}
for s in ["linear", "Hoover", "bilinear", "exponential", "Hordijk"]:
    z = hl.shape_zeta(s)
    res = {}
    for tag, no in (("all", False), ("notched", True)):
        o = minimize(lambda p: np.sum(resid(p, s, no) ** 2), [0.0, 0.0], method="Nelder-Mead",
                     options=dict(xatol=1e-6, fatol=1e-10, maxiter=4000))
        cf, cG = np.exp(o.x)
        e = np.exp(resid(o.x, s, no)) - 1
        res[tag] = dict(ft=cf * ft, GF=cG * GF * 1000, Gf=cG * GF * 1000 / (2 * z), rms=float(np.sqrt(np.mean(e ** 2))),
                        maxerr=float(np.max(np.abs(e))), scale=float(cf ** 2 / cG))
    out[s] = dict(zeta=z, **res)
    a, n = res["all"], res["notched"]
    print(f"{s:12s} zeta={z:.3f} | all: ft={a['ft']:.2f} GF={a['GF']:.1f} Gf=GF/2z={a['Gf']:.1f} rms={100*a['rms']:.1f}% "
          f"| notched: ft={n['ft']:.2f} GF={n['GF']:.1f} Gf={n['Gf']:.1f} rms={100*n['rms']:.1f}% scale={n['scale']:.2f}")
json.dump(out, open(os.path.join(OUT, "hoover_fit2.json"), "w"), indent=1)
