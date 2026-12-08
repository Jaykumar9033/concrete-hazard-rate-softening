"""
greg_runs.py -- dimensionless load-CMOD curves of the beams of Gregoire et al. (2013) for five softening
shapes, on a grid of D/l_ch, so that any (E, f_t, G_F) can be compared with the tests without new runs.

Geometry (Gregoire et al. 2013; Grassl et al. 2012, Fig. 3): span 2.5 D, length 3.5 D, thickness 50 mm,
notch depths a0/D = 0.5, 0.2 and 0 (unnotched). CMOD: notch-mouth opening (notched); opening over a
gauge of length D centred on the crack plane at the bottom face (unnotched).

The crack-band model has one material length, l_ch = E G_F / f_t^2, so for a given shape, nu and a0/D
    P / (b D f_t) = Phi( CMOD E / (f_t D) ; D / l_ch ).
Each grid point is run with a reference material at the depth D = x l_ch,ref, with b = D/40 and D/80,
and the curves are stored in dimensionless form.

Run:  python3 greg_runs.py 0   and   python3 greg_runs.py 1   (two processes; writes output/greg_<part>.json)
"""
import glob, json, os, sys, time
import numpy as np
import scipy.sparse.linalg as spla
import beam2d as b2
import hazardlaws as hl

OUT = b2.OUT
E_R, NU_R, FT_R, GF_R, THK_R = 35000.0, 0.2, 3.5, 0.10, 50.0     # reference material (MPa, -, MPa, N/mm, mm)
LCH_R = E_R * GF_R / FT_R ** 2
SHAPES = ["linear", "Hoover", "bilinear", "exponential", "Hordijk"]
ALPHAS = [0.5, 0.2, 0.0]
XGRID = list(np.round(np.geomspace(0.06, 5.0, 12), 5))
XMAX = float(os.environ.get("XMAX", "10"))   # skip grid points beyond the range the fits need
XMIN = float(os.environ.get("XMIN", "0"))
NROWS = (40, 60)          # b = D/40 and D/60 (band widths D/20 and D/30); a few early runs used D/80


def ctilde_max(x):
    """Largest dimensionless CMOD needed: 0.5 mm in the tests, E/f_t <= 14000, l_ch >= 80 mm, D >= 50 mm."""
    return 7000.0 / max(50.0, 80.0 * x)


def run_targets(bm, targets, stop_frac=0.005):
    """Beam.run with a prescribed (non-uniform) sequence of control values; same Newton scheme."""
    u = np.zeros(bm.ndof); lam = 0.0; fr = bm.free; c = bm.cvec
    hist = dict(ctrl=[0.0], cmod=[0.0], gauge=[0.0], P=[0.0])
    k = 0; target = 0.0
    while k < len(targets):
        t_goal = targets[k] / bm.cfac
        dt_full = t_goal - target; dt = dt_full; sub_ok = False
        while not sub_ok:
            t_try = target + dt
            u_try, lam_try = u.copy(), lam
            secant = dt < dt_full * 1e-2
            ok = False
            for it in range(100 if secant else 25):
                f, K, kap, D = bm.assemble(u_try, bm.kap, secant)
                R = f - lam_try * bm.fref
                g = c @ u_try - t_try
                nr = np.linalg.norm(R[fr]) / (1e-12 + max(1.0, abs(lam_try)))
                if it > 0 and nr < 1e-7 and abs(g) < 1e-12 * bm.D:
                    ok = True; break
                lu = spla.splu(K[fr][:, fr].tocsc())
                a1 = lu.solve(-R[fr]); a2 = lu.solve(bm.fref[fr])
                dlam = (-g - c[fr] @ a1) / (c[fr] @ a2)
                u_try[fr] += a1 + dlam * a2; lam_try += dlam
            if ok:
                u, lam, target = u_try, lam_try, t_try; bm.kap = kap
                P = bm.Pfac * lam
                hist["ctrl"].append(bm.cfac * target); hist["P"].append(P)
                hist["cmod"].append(2.0 * u[bm.dof_C])
                hist["gauge"].append(float(bm.gvec @ u) if bm.gvec is not None else 0.0)
                if abs(target - t_goal) < 1e-14 * max(1.0, t_goal):
                    sub_ok = True
                else:
                    dt = min(2 * dt, t_goal - target)
            else:
                dt *= 0.5
                if dt < dt_full * 1e-4:
                    if len(hist["P"]) > 3 and np.argmax(hist["P"]) < len(hist["P"]) - 3:
                        hist["stopped_no_convergence"] = True     # post-peak: keep the path computed so far
                        return hist
                    raise RuntimeError("step too small")
        k += 1
        if hist["P"][-1] < stop_frac * max(hist["P"]) and np.argmax(hist["P"]) < len(hist["P"]) - 1:
            hist["stopped_in_tail"] = True
            break
    return hist


def one(alpha, shape, x, nrow, nsteps=250):
    b2.set_material(E_=E_R, nu=NU_R, ft=FT_R, GF_=GF_R, thk=THK_R)
    D = x * LCH_R
    bm = b2.Beam(D, D / nrow, shape, "B", alpha=alpha, Lh_r=1.75, xs_r=1.25,
                 gauge=(D if alpha == 0 else None))
    cmax = ctilde_max(x) * FT_R * D / E_R
    s = np.linspace(0, 1, nsteps + 1)[1:]
    h = run_targets(bm, list(cmax * s ** 2))
    norm_c = E_R / (FT_R * D)
    meas = h["gauge"] if alpha == 0 else h["cmod"]
    return dict(c=[v * norm_c for v in meas], P=[v / (THK_R * D * FT_R) for v in h["P"]],
                tail=bool(h.get("stopped_in_tail", False)), nonconv=bool(h.get("stopped_no_convergence", False)))


if __name__ == "__main__":
    part = int(sys.argv[1]); nparts = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    worker = os.environ.get("WORKER", str(part))      # a helper worker may take the jobs of a part in reverse order
    fn = os.path.join(OUT, f"greg_{worker}.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    done = {}
    for f_ in glob.glob(os.path.join(OUT, "greg_[0-9].json")):
        done.update(json.load(open(f_)))
    jobs = [(a, s, x) for a in ALPHAS for s in SHAPES for x in XGRID]
    order = list(enumerate(jobs))
    if os.environ.get("REVERSE"):
        order = order[::-1]
    t0 = time.time()
    for i, (a, s, x) in order:
        if i % nparts != part or x > XMAX or x < XMIN:
            continue
        key = f"{a}|{s}|{x}"
        others = {}
        for f_ in glob.glob(os.path.join(OUT, "greg_[0-9].json")):
            if f_ != fn:
                others.update(json.load(open(f_)))
        if key in res or key in others:
            continue
        entry = {}
        for nrow in NROWS:
            entry[str(nrow)] = one(a, s, x, nrow)
        res[key] = entry
        json.dump(res, open(fn, "w"))
        pk = [max(entry[str(n)]["P"]) for n in NROWS]
        print(f"{key:28s} Pt40={pk[0]:.4f} Pt60={pk[1]:.4f} extrap={3*pk[1]-2*pk[0]:.4f} t={time.time()-t0:.0f}s", flush=True)
    print("DONE", flush=True)
