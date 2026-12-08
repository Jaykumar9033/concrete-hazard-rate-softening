"""
energy_check.py -- fracture-energy accounting (Gate E).
(a) 1D: h * integral of sigma d(kappa) of every regularized table equals G_F (both variants).
(b) 2D: unnotched prism (W = 50 mm, L = 150 mm, b = 2.5 mm, variant B) loaded to a residual
    load of 0.2 % of the peak; the external work per ligament area is compared with
    G_F times the fraction of the softening curve traversed (the analytical tail is subtracted).
Run:  python3 energy_check.py   -> output/energy.json
"""
import json, os
import numpy as np
from scipy.integrate import quad
import hazardlaws as hl
import beam2d as b2

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
res = {"table": [], "prism": []}
# (a) tables
for shape in ["linear", "bilinear", "exponential", "Hordijk", "Gaussian", "Hoover"]:
    for v in "AB":
        for h in (1.0, 10.0, 50.0):
            law = hl.CrackBandLaw(shape, 30000.0, 3.0, 0.06, h, v)
            g = np.trapezoid(law.sig_tab, law.kap_tab)
            res["table"].append(dict(shape=shape, variant=v, h=h, ratio=h * g / 0.06))
print("1D tables: h*g/G_F in [%.6f, %.6f]" % (min(r["ratio"] for r in res["table"]), max(r["ratio"] for r in res["table"])))

# (b) 2D prisms
WEND = {"linear": 2.0, "bilinear": 3.6, "exponential": 9.0, "Hordijk": 5.2}
for nu in (0.0, 0.18):
    b2.set_material(nu=nu)
    for shape in ["linear", "bilinear", "exponential", "Hordijk"]:
        tm = b2.Tension(50.0, 150.0, 2.5, shape, "B")
        h = tm.run(1.1 * WEND[shape] * b2.GF / b2.FT, 3000, stop_frac=0.002)
        P, d = np.array(h["P"]), np.array(h["defl"])
        W = np.trapezoid(P, d)                       # external work, full prism [N mm]
        # band strength is 0.98 f_t; the analytical cohesive energy not yet released at the last state:
        ft_b = 0.98 * b2.FT
        q = hl.SHAPES[shape]["q"]
        s_end = P[-1] / (50.0 * b2.THK)              # band stress at the end [MPa]
        # opening reached: invert q (monotone) for xi_end
        xs = np.linspace(0, hl.SHAPES[shape]["xmax"], 200001)
        xi_end = np.interp(-s_end / ft_b, -q(xs), xs)
        tail = 1.0 - quad(lambda x: float(q(x)), 0, xi_end, limit=400)[0]
        expect = 50.0 * b2.THK * b2.GF * (1.0 - tail) + 0.5 * P[-1] * d[-1]
        res["prism"].append(dict(nu=nu, shape=shape, W=W, expected=expect, ratio=W / expect,
                                 P_end_over_Pmax=P[-1] / P.max()))
        print(f"nu={nu:4.2f} {shape:12s} W={W:8.2f} Nmm  expected={expect:8.2f}  ratio={W/expect:.4f}", flush=True)
json.dump(res, open(os.path.join(OUT, "energy.json"), "w"), indent=1)
