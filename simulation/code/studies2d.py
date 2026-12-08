"""
studies2d.py -- 2D snap-back studies.
  python3 studies2d.py tension    -> output/tension2d.json  (critical prism length L_c, 3 configurations)
  python3 studies2d.py beamsize   -> output/beamsize.json   (critical beam depth D_c, notched 3PB)
Snap-back is detected from the computed path (any decrease of the work-conjugate
displacement after the peak larger than SNAP_TOL of the peak displacement).
"""
import json, os, sys, time
import numpy as np
import beam2d as b2
import hazardlaws as hl

OUT = os.path.join(os.path.dirname(__file__), "output")
SHAPES = ["linear", "bilinear", "exponential", "Hordijk"]
WEND = {"linear": 2.0, "bilinear": 3.6, "exponential": 6.0, "Hordijk": 5.2}   # xi at end of run
SNAP_TOL = 1e-9


def set_nu(nu):
    b2.NU = nu
    b2.Cm = b2.E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])


def tension_run(L, shape, a, W=50.0, b=2.5, n=4000):
    tm = b2.Tension(W, L, b, shape, "B", a=a)
    return tm.run(1.2 * WEND[shape] * b2.GF / b2.FT, n)


def tension_snaps(L, shape, a, W=50.0, b=2.5):
    h = tension_run(L, shape, a, W, b)
    return b2.snapback_measure(h) > SNAP_TOL, h


def Lc_from_path(h, L0, W=50.0):
    """Adding a length dL of uniformly stressed prism adds dL P/(E W t) to the elongation:
    snap-back iff d(delta)/dP > 0 after the peak, hence L_c = L0 + E W t min(-d delta0/dP)."""
    P, d = np.array(h["P"]), np.array(h["defl"])
    ip = np.argmax(P)
    dP, dd = np.diff(P[ip:]), np.diff(d[ip:])
    m = dP < -1e-9 * P[ip]
    return L0 + b2.E * W * b2.THK * np.min(-dd[m] / dP[m])


def beam_snaps(D, shape):
    bm = b2.Beam(D, min(D / 48, 40.0 / hl.shape_zeta(shape)), shape, "B")
    h = bm.run(0.25 + 6e-4 * D, 900)
    return b2.snapback_measure(h) > SNAP_TOL, h


def bisect(fun, lo, hi, n=12):
    """fun(x) -> bool (snaps). Requires fun(lo)=False, fun(hi)=True. Geometric bisection."""
    for _ in range(n):
        mid = np.sqrt(lo * hi)
        if fun(mid):
            hi = mid
        else:
            lo = mid
    return np.sqrt(lo * hi), hi / lo


def bracket(fun, x0):
    lo = hi = x0
    if fun(x0):
        while fun(lo):
            hi = lo; lo /= 1.25
    else:
        while not fun(hi):
            lo = hi; hi *= 1.25
    return lo, hi


if __name__ == "__main__":
    mode = sys.argv[1]
    t0 = time.time()
    res = []
    if mode == "tension":
        for cfg, nu, a in [("unnotched, nu=0", 0.0, 0.0), ("unnotched, nu=0.18", 0.18, 0.0),
                           ("DENT a=W/10, nu=0.18", 0.18, 5.0)]:
            set_nu(nu)
            for shape in SHAPES:
                z = hl.shape_zeta(shape)
                ft_band = b2.FT * (0.98 if a == 0 else 1.0)
                lch = b2.E * b2.GF / ft_band ** 2
                L0 = 100.0
                Lc = Lc_from_path(tension_run(L0, shape, a), L0)
                below = tension_snaps(0.99 * Lc, shape, a)[0]
                above = tension_snaps(1.01 * Lc, shape, a)[0]
                res.append(dict(config=cfg, shape=shape, zeta=z, lch=lch, Lc=Lc,
                                Lc_over_theory=Lc * z / lch, snaps_at_0p99=below, snaps_at_1p01=above))
                print(f"{cfg:22s} {shape:12s} L_c = {Lc:8.2f} mm  L_c zeta / l_ch = {Lc*z/lch:.4f}  "
                      f"brute-force check: 0.99Lc snaps={below}, 1.01Lc snaps={above}  t={time.time()-t0:.0f}s", flush=True)
        # representative curves (unnotched, nu = 0.18, L = 250 mm)
        set_nu(0.18)
        curves = {}
        for shape in SHAPES:
            _, h = tension_snaps(250.0, shape, 0.0)
            curves[shape] = dict(P=h["P"], d=h["defl"])
        json.dump(dict(Lc=res, curves=curves), open(os.path.join(OUT, "tension2d.json"), "w"))
    elif mode == "beamsize":
        set_nu(0.18)
        for shape in SHAPES:
            f = lambda D: beam_snaps(D, shape)[0]
            lo, hi = bracket(f, 1200.0)
            Dc, ratio = bisect(f, lo, hi, n=8)
            z = hl.shape_zeta(shape)
            res.append(dict(shape=shape, zeta=z, Dc=Dc, Dc_zeta_over_lch=Dc * z / b2.LCH, bracket_ratio=ratio))
            print(f"beam {shape:12s} D_c = {Dc:8.1f} mm  D_c zeta/l_ch = {Dc*z/b2.LCH:.3f}  (+-{(ratio-1)*50:.1f}%)  "
                  f"t={time.time()-t0:.0f}s", flush=True)
        curves = {}
        for shape in SHAPES:
            _, h = beam_snaps(2000.0, shape)
            curves[shape] = dict(P=h["P"], d=h["defl"], cmod=h["cmod"])
        json.dump(dict(Dc=res, curves=curves), open(os.path.join(OUT, "beamsize.json"), "w"))
