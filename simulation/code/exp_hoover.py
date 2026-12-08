"""
exp_hoover.py -- comparison with the comprehensive fracture tests of Hoover et al. (2013),
as summarized by Hoover & Bazant (2014, Int. J. Fract. 187:133-143, Table 3):
mean nominal strengths sigma_N = 1.5 P S /(b D^2) of three-point-bend beams,
D = 40, 93, 215, 500 mm, b = 40 mm, S/D = 2.176, a0/D = 0 ... 0.3, one concrete batch.

The series labelled 93 mm has an actual depth of 92.8 mm (Wendner et al. 2015); it is modelled at 92.8 mm.
Material (Hoover & Bazant 2014, Table 2): E = 41.24 GPa, nu = 0.17, f_t = 3.92 MPa,
G_F = 70 N/m (total), G_f = 49.56 N/m (initial)  ->  measured zeta = G_F/(2 G_f) = 0.706.

Every softening shape is calibrated to the SAME f_t and G_F; shapes differ only in zeta.
Peak loads are mesh-extrapolated (Richardson, first order) from b = D/40 and D/80.
Run:  python3 exp_hoover.py      -> output/hoover.json
"""
import json, os, sys, time
import numpy as np
import beam2d as b2
import hazardlaws as hl

OUT = os.path.join(os.path.dirname(__file__), "output")
b2.set_material(E_=41240.0, nu=0.17, ft=3.92, GF_=0.070)
b2.THK = 40.0
TESTS = {  # (D, alpha): mean measured sigma_N [MPa]  (Hoover & Bazant 2014, Table 3)
    (500, 0.3): 1.88, (500, 0.15): 2.93, (500, 0.075): 3.63, (500, 0.025): 4.71, (500, 0.0): 5.96,
    (215, 0.3): 2.55, (215, 0.15): 3.68, (215, 0.075): 4.59, (215, 0.025): 5.32, (215, 0.0): 6.30,
    (93, 0.3): 3.04, (93, 0.15): 4.54, (93, 0.075): 5.49, (93, 0.0): 7.35,
    (40, 0.3): 3.55, (40, 0.15): 5.38, (40, 0.075): 6.69, (40, 0.0): 7.76}
SHAPES = ["Hoover", "linear", "bilinear", "exponential", "Hordijk"]


DEPTH = {40: 40.0, 93: 92.8, 215: 215.0, 500: 500.0}   # actual depths (Wendner et al. 2015, Table 4); 93 is the label


def peak_sigmaN(D, alpha, shape, nrow, full=False):
    D = DEPTH.get(D, float(D))
    bm = b2.Beam(D, D / nrow, shape, "B", alpha=alpha)
    eps0 = b2.FT / b2.E
    if alpha > 0:
        cm, ns = 6 * eps0 * D + 0.12, (240 if full else 160)
    else:   # unnotched: the controlled opening is over a gauge of 2b only, so use finer steps
        cm, ns = 0.15, (500 if full else 300)
    h = bm.run(cmod_max=cm, n_steps=ns, stop_frac=0.3 if full else 0.85)
    P = np.array(h["P"])
    sN = 1.5 * P.max() * 2.176 * D / (b2.THK * D ** 2)
    return sN, h


if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] not in ("refine", "d93")):
    t0 = time.time()
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    keys = sorted(TESTS)
    if part in ("0", "1"):
        keys = keys[int(part)::2]
    res = []
    for (D, alpha) in keys:
        for shape in SHAPES:
            s40, _ = peak_sigmaN(D, alpha, shape, 40)
            s80, h80 = peak_sigmaN(D, alpha, shape, 80, full=True)
            sinf = 2 * s80 - s40
            snap = b2.snapback_measure(h80)
            res.append(dict(D=D, alpha=alpha, shape=shape, zeta=hl.shape_zeta(shape), sN40=s40, sN80=s80,
                            sN=sinf, test=TESTS[(D, alpha)], err=(sinf - TESTS[(D, alpha)]) / TESTS[(D, alpha)],
                            snapback=snap, P=h80["P"], defl=h80["defl"], cmod=h80["cmod"]))
            print(f"D={D:4d} a/D={alpha:5.3f} {shape:12s} sN(D/40)={s40:.3f} sN(D/80)={s80:.3f} "
                  f"extrap={sinf:.3f}  test={TESTS[(D, alpha)]:.2f}  err={100*(sinf/TESTS[(D, alpha)]-1):+6.1f}%  "
                  f"snap={snap:.4f}  t={time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(os.path.join(OUT, f"hoover_{part}.json"), "w"))   # incremental save


def refine():
    """Shallow notches (alpha = 0.025: a0 = 1 element at D/40) are outside the asymptotic range of the
    two-mesh extrapolation; recompute them with D/80 and D/160, and check the convergence order for one
    configuration per notch depth with three meshes."""
    t0 = time.time()
    res = []
    jobs = [((D, 0.025), s) for D in (215, 500) for s in SHAPES] + \
           [((215, a), "Hoover") for a in (0.3, 0.15, 0.075, 0.0)]
    for (D, alpha), shape in jobs:
        s40 = peak_sigmaN(D, alpha, shape, 40)[0]
        s80 = peak_sigmaN(D, alpha, shape, 80)[0]
        s160 = peak_sigmaN(D, alpha, shape, 160)[0]
        order = np.log2(abs(s40 - s80) / max(abs(s80 - s160), 1e-12))
        res.append(dict(D=D, alpha=alpha, shape=shape, sN40=s40, sN80=s80, sN160=s160, sN=2 * s160 - s80,
                        sN_4080=2 * s80 - s40, order=order, test=TESTS[(D, alpha)]))
        print(f"refine D={D} a={alpha} {shape:12s} {s40:.3f} {s80:.3f} {s160:.3f}  R(80,160)={2*s160-s80:.3f} "
              f"R(40,80)={2*s80-s40:.3f}  order={order:.2f}  t={time.time()-t0:.0f}s", flush=True)
        json.dump(res, open(os.path.join(OUT, "hoover_refine.json"), "w"))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "refine":
    refine()


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "d93":
    # recompute the series labelled 93 mm at its actual depth and replace those entries in hoover_[01].json
    t0 = time.time()
    for part in ("0", "1"):
        fn = os.path.join(OUT, f"hoover_{part}.json")
        res = json.load(open(fn))
        for r in res:
            if r["D"] != 93:
                continue
            s40, _ = peak_sigmaN(93, r["alpha"], r["shape"], 40)
            s80, h80 = peak_sigmaN(93, r["alpha"], r["shape"], 80, full=True)
            r.update(sN40=s40, sN80=s80, sN=2 * s80 - s40, err=(2 * s80 - s40 - r["test"]) / r["test"],
                     snapback=b2.snapback_measure(h80), P=h80["P"], defl=h80["defl"], cmod=h80["cmod"], D_actual=92.8)
            print(f"D=92.8 a/D={r['alpha']} {r['shape']:12s} sN={r['sN']:.3f} test={r['test']} t={time.time()-t0:.0f}s", flush=True)
        json.dump(res, open(fn, "w"))
