"""
bar1d.py -- 1D crack-band finite element bar, Newton method with indirect
displacement control (de Borst 1987) on the elongation of the weakest element.
The solver does not know which element localizes or whether the global response
snaps back; snap-back is detected from the computed load-displacement path.

Units: E = f_t = G_F = 1, so l_ch = E G_F / f_t^2 = 1.
Run:  python3 bar1d.py      -> output/bar1d.json
"""
import json, os, time
import numpy as np
from scipy.optimize import brentq
import hazardlaws as hl

OUT = os.path.join(os.path.dirname(__file__), "output")
E, FT, GF = 1.0, 1.0, 1.0
DELTA = 2e-2            # strength imperfection of the weak element (bulk stays elastic)


def solve_bar(L, N, shape, variant, n_steps=400, return_path=False):
    h = L / N
    weak = N // 2
    law_n = hl.CrackBandLaw(shape, E, FT, GF, h, variant)
    law_w = hl.CrackBandLaw(shape, E, FT * (1 - DELTA), GF, h, variant)
    laws = [law_w if e == weak else law_n for e in range(N)]
    isw = np.arange(N) == weak
    Dfun = lambda k: np.where(isw, law_w.damage(k), law_n.damage(k))
    dDfun = lambda k: np.where(isw, law_w.ddamage(k), law_n.ddamage(k))
    kap = np.where(isw, law_w.k0, law_n.k0)          # history variables
    u = np.zeros(N + 1)
    lam = 0.0
    # control: elongation of the weak element, from elastic limit to full softening
    # stop when the band stress has dropped to 0.1 % of the strength
    i_end = np.argmax((law_w.sig_tab[1:] < 1e-3 * law_w.ft)) + 1
    t_end = law_w.kap_tab[i_end] * h
    t0 = laws[weak].k0 * h
    taus = np.concatenate([np.linspace(0, t0, 11)[1:],
                           t0 + (t_end - t0) * np.linspace(0, 1, n_steps + 1)[1:] ** 2])
    path_u, path_s = [0.0], [0.0]
    c = np.zeros(N + 1); c[weak + 1], c[weak] = 1.0, -1.0
    for tau in taus:
        for it in range(60):
            eps = np.diff(u) / h
            kt = np.maximum(kap, eps)
            D = Dfun(kt)
            sig = (1 - D) * E * eps
            loading = eps >= kap
            Et = (1 - D) * E - np.where(loading, E * eps * dDfun(kt), 0.0)
            # residual: internal - external (load lam at node N), node 0 fixed
            fint = np.zeros(N + 1)
            fint[:-1] -= sig; fint[1:] += sig
            fext = np.zeros(N + 1); fext[-1] = 1.0
            R = fint - lam * fext
            g = c @ u - tau
            K = np.zeros((N + 1, N + 1))
            ke = Et / h
            idx = np.arange(N)
            K[idx, idx] += ke; K[idx + 1, idx + 1] += ke
            K[idx, idx + 1] -= ke; K[idx + 1, idx] -= ke
            free = np.arange(1, N + 1)
            # bordered system [K -fext; c 0] [du dlam] = [-R; -g]
            A = np.zeros((N + 1, N + 1))
            A[:N, :N] = K[np.ix_(free, free)]
            A[:N, N] = -fext[free]
            A[N, :N] = c[free]
            rhs = -np.concatenate([R[free], [g]])
            if np.linalg.norm(rhs) < 1e-12 * (1.0 + abs(tau)):
                break
            sol = np.linalg.solve(A, rhs)
            u[free] += sol[:N]
            lam += sol[N]
        else:
            raise RuntimeError(f"no convergence: {shape} {variant} L={L} N={N} tau={tau}")
        eps = np.diff(u) / h
        kap = np.maximum(kap, eps)
        path_u.append(u[-1]); path_s.append(lam)
    path_u, path_s = np.array(path_u), np.array(path_s)
    ipk = np.argmax(path_s)
    du = np.diff(path_u[ipk:])
    snap = bool(np.any(du < -1e-12 * max(1.0, abs(path_u).max())))
    nonlocalized = int(np.sum(kap > laws[0].k0 * (1 + 1e-6))) - 1   # elements other than weak that damaged
    if return_path:
        return path_u, path_s, snap, nonlocalized
    return snap, nonlocalized


def Lc_theory(shape, variant, N):
    z = hl.shape_zeta(shape)
    sp = FT * (1 - DELTA)
    lch = E * GF / sp ** 2
    if variant == "B":
        return lch / z
    # variant A with h = L/N:  L = h + (lch - h/2)/z
    return (lch / z) / (1 - 1 / N + 1 / (2 * N * z))


def Lc_numeric(shape, variant, N):
    Lt = Lc_theory(shape, variant, N)
    f = lambda L: (0.5 if solve_bar(L, N, shape, variant)[0] else -0.5)
    lo, hi = 0.95 * Lt, 1.05 * Lt
    assert f(lo) < 0 < f(hi), "bracket"
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    t0 = time.time()
    out = {"Lc": [], "paths": {}}
    for shape in ["linear", "bilinear", "Gaussian", "exponential", "Hordijk"]:
        for variant in ["A", "B"]:
            for N in [5, 10, 20, 40]:
                Ln = Lc_numeric(shape, variant, N)
                Lt = Lc_theory(shape, variant, N)
                out["Lc"].append(dict(shape=shape, variant=variant, N=N, Lc_fe=Ln, Lc_th=Lt,
                                      relerr=abs(Ln - Lt) / Lt))
                print(f"{shape:12s} {variant} N={N:3d}  Lc FE={Ln:.6f}  theory={Lt:.6f}  rel.err={abs(Ln-Lt)/Lt:.2e}")
    # representative paths, L = 1.1 l_ch, variant B, N = 20
    for shape in ["linear", "bilinear", "Gaussian", "exponential", "Hordijk"]:
        pu, ps, snap, nl = solve_bar(1.1, 20, shape, "B", n_steps=600, return_path=True)
        out["paths"][shape] = dict(u=pu.tolist(), s=ps.tolist(), snap=snap, extra_damaged=nl)
        print(f"path {shape}: snap-back={snap}, other damaged elements={nl}")
    # mesh study, variant A vs B: Hordijk, L = 0.8 l_ch (> L_c for B on every mesh; A depends on N)
    for variant in ["A", "B"]:
        for N in [4, 8, 32]:
            pu, ps, snap, nl = solve_bar(0.8, N, "Hordijk", variant, n_steps=600, return_path=True)
            out["paths"][f"Hordijk_{variant}_N{N}"] = dict(u=pu.tolist(), s=ps.tolist(), snap=snap)
            print(f"Hordijk {variant} N={N}: snap={snap}")
    with open(os.path.join(OUT, "bar1d.json"), "w") as fh:
        json.dump(out, fh)
    print(f"max rel. error of L_c: {max(d['relerr'] for d in out['Lc']):.2e}; time {time.time()-t0:.0f} s")
