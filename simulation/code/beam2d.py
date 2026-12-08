"""
beam2d.py -- plane-stress crack-band analysis of a notched three-point-bending
beam (half model, symmetry plane = crack plane), CMOD control.

* elastic region: Wilson-Taylor incompatible-mode Q6 rectangles (no shear locking)
* damage confined to the column of square Q4 elements on the symmetry (crack)
  plane (known mode-I path), 2x2 Gauss, isotropic damage,
  Rankine equivalent strain eps_eq = <max principal effective stress>/E
* crack-band law from hazardlaws.CrackBandLaw with band width h = 2 b
  (b = element width of the half model; the band is mirrored)
* Newton-Raphson with consistent tangent; CMOD imposed by a bordered system
  (indirect displacement control), automatic step cutting.

Run:  python3 beam2d.py objectivity | size | AB     (writes output/beam_*.json)
"""
import json, os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import hazardlaws as hl

OUT = os.path.join(os.path.dirname(__file__), "output")
# material (normal-strength concrete, typical values)
E, NU, FT, GF, THK = 30000.0, 0.18, 3.0, 0.06, 40.0       # MPa, -, MPa, N/mm, mm
LCH = E * GF / FT ** 2                                     # 200 mm
Cm = E / (1 - NU ** 2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])


def set_material(E_=None, nu=None, ft=None, GF_=None, thk=None):
    """Change the (module-wide) material and thickness; used by the experimental comparisons."""
    global E, NU, FT, GF, LCH, Cm, THK
    THK = THK if thk is None else thk
    E = E if E_ is None else E_
    NU = NU if nu is None else nu
    FT = FT if ft is None else ft
    GF = GF if GF_ is None else GF_
    LCH = E * GF / FT ** 2
    Cm = E / (1 - NU ** 2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])


def grid_x(D, b, Lh_r=1.2, xs_r=1.088, extra=()):
    """x grid of the half model. Lh_r: half length / D; xs_r: support position / D (defaults: Hoover
    et al. 2013 beams, span 2.176 D, length 2.4 D); extra: x positions that must be nodes."""
    Lh = Lh_r * D                   # half length
    xs = xs_r * D                   # support
    ws = max(6 * b, 0.10 * D)
    x = list(np.arange(0, ws + 1e-9, b))
    dx = b
    while x[-1] < Lh - 1e-9:
        dx = min(dx * 1.3, max(10 * b, D / 10))
        x.append(min(x[-1] + dx, Lh))
    x = np.array(x)
    j = np.argmin(abs(x - xs)); x[j] = xs          # node exactly at the support
    for xe in extra:                               # further nodes required exactly (gauge points)
        j = np.argmin(abs(x - xe))
        if xe > ws and abs(x[j] - xs) > 1e-9:
            x[j] = xe
    return np.unique(x), ws


def q4_B(a, c, xi, eta):
    """B (3x8) of a rectangle a x c (half sizes a/2,c/2 mapped), natural coords."""
    dN_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
    dN_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
    dNx, dNy = dN_dxi * 2 / a, dN_deta * 2 / c
    B = np.zeros((3, 8))
    B[0, 0::2] = dNx; B[1, 1::2] = dNy; B[2, 0::2] = dNy; B[2, 1::2] = dNx
    return B


GP = [(-1 / np.sqrt(3), -1 / np.sqrt(3)), (1 / np.sqrt(3), -1 / np.sqrt(3)),
      (1 / np.sqrt(3), 1 / np.sqrt(3)), (-1 / np.sqrt(3), 1 / np.sqrt(3))]


def q6_K(a, c):
    """Wilson-Taylor incompatible-mode element (exact in pure bending for rectangles)."""
    Kuu = np.zeros((8, 8)); Kua = np.zeros((8, 4)); Kaa = np.zeros((4, 4))
    w = a * c / 4
    for xi, eta in GP:
        B = q4_B(a, c, xi, eta)
        # columns: a1 -> ux (1-xi^2); a2 -> uy (1-eta^2); a3 -> uy (1-xi^2); a4 -> ux (1-eta^2)
        Ba = np.array([[-4 * xi / a, 0, 0, 0],
                       [0, -4 * eta / c, 0, 0],
                       [0, 0, -4 * xi / a, -4 * eta / c]])
        Kuu += B.T @ Cm @ B * w; Kua += B.T @ Cm @ Ba * w; Kaa += Ba.T @ Cm @ Ba * w
    return Kuu - Kua @ np.linalg.solve(Kaa, Kua.T)


class Beam:
    def __init__(self, D, b, shape, variant="B", alpha=0.3, Lh_r=1.2, xs_r=1.088, gauge=None):
        self.D, self.b, self.shape, self.variant, self.alpha = D, b, shape, variant, alpha
        self.xs_r, self.gauge = xs_r, gauge
        x, ws = grid_x(D, b, Lh_r, xs_r, () if gauge is None else (gauge / 2,))
        ny = int(round(D / b))
        y = np.linspace(0, D, ny + 1)
        nx = len(x) - 1
        self.x, self.y = x, y
        X, Y = np.meshgrid(x, y, indexing="ij")
        self.coords = np.c_[X.ravel(), Y.ravel()]
        nid = lambda i, j: i * (ny + 1) + j
        conn, dmg, sizes = [], [], []
        for i in range(nx):
            for j in range(ny):
                conn.append([nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])
                sizes.append((x[i + 1] - x[i], y[j + 1] - y[j]))
                dmg.append(x[i + 1] <= b * (1 + 1e-9))   # damage confined to the column on the crack plane
        self.conn, self.sizes, self.dmg = np.array(conn), np.array(sizes), np.array(dmg)
        self.nn = len(self.coords); self.ndof = 2 * self.nn
        edofs = np.zeros((len(conn), 8), int)
        edofs[:, 0::2] = 2 * self.conn; edofs[:, 1::2] = 2 * self.conn + 1
        self.edofs = edofs
        # elastic stiffness (Q6), assembled once
        el = np.where(~self.dmg)[0]
        rows, cols, vals = [], [], []
        cache = {}
        for e in el:
            key = (round(self.sizes[e, 0], 9), round(self.sizes[e, 1], 9))
            if key not in cache:
                cache[key] = q6_K(*key)
            ke = cache[key]
            rows.append(np.repeat(edofs[e], 8)); cols.append(np.tile(edofs[e], 8)); vals.append(ke.ravel())
        self.Kel = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(self.ndof, self.ndof))
        # damage elements: all squares b x b
        self.de = np.where(self.dmg)[0]
        self.Bg = np.array([q4_B(b, b, xi, eta) for xi, eta in GP])   # (4,3,8)
        self.B0 = q4_B(b, b, 0.0, 0.0)
        self.wg = b * b / 4 * THK
        self.Kel = self.Kel * THK
        self.law = hl.CrackBandLaw(shape, E, FT, GF, 2 * b, variant)
        self.kap = np.full(len(self.de), self.law.k0)
        # boundary conditions
        tol = 1e-9 * D
        sym = np.where((abs(self.coords[:, 0]) < tol) & (self.coords[:, 1] >= alpha * D - tol))[0]
        sup = np.where((abs(self.coords[:, 0] - xs_r * D) < tol) & (abs(self.coords[:, 1]) < tol))[0]
        self.fixed = np.unique(np.r_[2 * sym, 2 * sup + 1])
        self.free = np.setdiff1d(np.arange(self.ndof), self.fixed)
        top = np.where((abs(self.coords[:, 0]) < tol) & (abs(self.coords[:, 1] - D) < tol))[0][0]
        mouth = np.where((abs(self.coords[:, 0]) < tol) & (abs(self.coords[:, 1]) < tol))[0][0]
        self.dof_P, self.dof_C = 2 * top + 1, 2 * mouth
        self.dof_d = 2 * mouth + 1      # net deflection measured at the mid-span bottom (no load-point indentation)
        self.fref = np.zeros(self.ndof); self.fref[self.dof_P] = -1.0     # half load, downwards
        self.cvec = np.zeros(self.ndof); self.cvec[self.dof_C] = 1.0       # control: u_x mouth = CMOD/2
        if alpha == 0:      # unnotched: control the opening of the band at the bottom face (gauge 2b)
            gb = np.where((abs(self.coords[:, 0] - b) < tol) & (abs(self.coords[:, 1]) < tol))[0][0]
            self.cvec[:] = 0.0; self.cvec[2 * gb] = 1.0
        self.dvec = np.zeros(self.ndof); self.dvec[self.dof_d] = -1.0      # reported displacement
        self.gvec = None
        if gauge is not None:     # opening over a gauge length centred on the crack plane (bottom face)
            gn = np.where((abs(self.coords[:, 0] - gauge / 2) < tol) & (abs(self.coords[:, 1]) < tol))[0][0]
            self.gvec = np.zeros(self.ndof); self.gvec[2 * gn] = 2.0
        self.pvec = self.fref.copy()                                      # work conjugate of lam (= -u_y top)
        self.Pfac, self.dfac, self.cfac, self.wfac = 2.0, 1.0, 2.0, 1.0
        # sparsity pattern for damage elements
        ed = self.edofs[self.de]
        self.drows = np.repeat(ed, 8, axis=1).ravel()
        self.dcols = np.tile(ed, (1, 8)).ravel()

    def damage_response(self, u, kap_old, secant=False):
        """One damage variable per element, driven by the equivalent strain at the
        element centre (avoids stress locking between Gauss points of a band element)."""
        ue = u[self.edofs[self.de]]                       # (n,8)
        eps = np.einsum("gij,nj->ngi", self.Bg, ue)       # (n,4,3) Gauss-point strains
        epc = ue @ self.B0.T                              # (n,3) centre strain
        sc = epc @ Cm.T
        sxx, syy, txy = sc[:, 0], sc[:, 1], sc[:, 2]
        R = np.sqrt(0.25 * (sxx - syy) ** 2 + txy ** 2)
        s1 = 0.5 * (sxx + syy) + R
        eeq = np.maximum(s1, 0) / E
        kap = np.maximum(kap_old, eeq)
        load = (eeq >= kap_old) & (eeq > self.law.k0) & (not secant)
        D = self.law.damage(kap)
        dD = np.where(load, self.law.ddamage(kap), 0.0)
        Rs = np.where(R > 1e-14, R, 1e-14)
        n = np.stack([0.5 + 0.25 * (sxx - syy) / Rs, 0.5 - 0.25 * (sxx - syy) / Rs, txy / Rs], -1)
        n = np.where((s1 > 0)[:, None], n, 0.0)
        deq = (n @ Cm) / E @ self.B0                      # (n,8): d eps_eq / d u_e
        sb = eps @ Cm.T                                   # (n,4,3) effective stress at GPs
        fe = (1 - D)[:, None] * np.einsum("gik,ngi->nk", self.Bg, sb) * self.wg
        Ke0 = np.einsum("gik,ij,gjl->kl", self.Bg, Cm, self.Bg) * self.wg      # same for all squares
        ke = (1 - D)[:, None, None] * Ke0[None] - dD[:, None, None] * \
            np.einsum("nk,nl->nkl", np.einsum("gik,ngi->nk", self.Bg, sb) * self.wg, deq)
        return fe, ke, kap, D

    def assemble(self, u, kap_old, secant=False):
        fe, ke, kap, D = self.damage_response(u, kap_old, secant)
        f = self.Kel @ u
        np.add.at(f, self.edofs[self.de].ravel(), fe.ravel())
        K = self.Kel + sp.csr_matrix((ke.ravel(), (self.drows, self.dcols)), shape=(self.ndof, self.ndof))
        return f, K, kap, D

    def run(self, cmod_max, n_steps=160, verbose=False, stop_frac=0.03):
        u = np.zeros(self.ndof); lam = 0.0
        fr = self.free
        c = self.cvec
        hist = dict(cmod=[0.0], P=[0.0], defl=[0.0], Wd=[0.0], iters=[], gauge=[0.0])
        target = 0.0
        W = 0.0
        tmax = cmod_max / self.cfac
        dt0 = tmax / n_steps
        dt = dt0
        while target < tmax - 1e-14:
            t_try = min(target + dt, tmax)
            u_try, lam_try = u.copy(), lam
            ok = False
            secant = dt < dt0 * 1e-2           # fall back to secant iterations on tiny steps
            for it in range(100 if secant else 25):
                f, K, kap, D = self.assemble(u_try, self.kap, secant)
                R = f - lam_try * self.fref
                g = c @ u_try - t_try
                nr = np.linalg.norm(R[fr]) / (1e-12 + max(1.0, abs(lam_try)))
                if it > 0 and nr < 1e-8 and abs(g) < 1e-12 * self.D:
                    ok = True
                    break
                Kff = K[fr][:, fr].tocsc()
                lu = spla.splu(Kff)
                a1 = lu.solve(-R[fr]); a2 = lu.solve(self.fref[fr])
                cf = c[fr]
                dlam = (-g - cf @ a1) / (cf @ a2)
                u_try[fr] += a1 + dlam * a2
                lam_try += dlam
            if not ok:
                dt *= 0.5
                if dt < dt0 * 1e-4:
                    if len(hist["P"]) > 2 and hist["P"][-1] < 0.05 * max(hist["P"]):
                        hist["stopped_in_tail"] = True      # crack through the depth; end of path
                        break
                    raise RuntimeError("step too small")
                continue
            # accept
            P_old, d_old = hist["P"][-1], hist["defl"][-1]
            u, lam, target = u_try, lam_try, t_try
            self.kap = kap
            Ptot = self.Pfac * lam
            defl = self.dfac * (self.dvec @ u)
            dP = self.wfac * (self.pvec @ u)      # full-model work conjugate of P
            W += 0.5 * (Ptot + P_old) * (dP - hist.get("_dP", 0.0))
            hist["_dP"] = dP
            hist["cmod"].append(self.cfac * target); hist["P"].append(Ptot); hist["defl"].append(defl)
            hist["gauge"].append(float(self.gvec @ u) if self.gvec is not None else 0.0)
            hist["Wd"].append(W - 0.5 * Ptot * dP)
            hist["iters"].append(it)
            if it <= 4 or secant:          # let the step grow back after a secant fallback
                dt = min(dt * (2.0 if secant else 1.5), dt0)
            if Ptot < stop_frac * max(hist["P"]) and np.argmax(hist["P"]) < len(hist["P"]) - 1:
                break                           # far enough into the tail
            if verbose and len(hist["P"]) % 20 == 0:
                print(f"  CMOD={2*target:.4f} P={Ptot:.1f} it={it}")
        self.u = u
        hist["D_final"] = np.asarray(D).tolist()
        return hist


class Tension(Beam):
    """Quarter model of a W x L prism in uniaxial tension (plane stress).
    Crack plane y = 0 (one row of damaging squares, band h = 2b); symmetry x = 0;
    uniform traction on y = L/2.  Edge notches of depth a (a = 0: weakened row).
    Control: opening at the crack mouth x = W/2 (indirect displacement control)."""
    def __init__(self, W, L, b, shape, variant="B", a=0.0, weak=0.02):
        self.D, self.b, self.shape, self.variant = W, b, shape, variant
        nx = int(round(W / 2 / b))
        x = np.linspace(0, W / 2, nx + 1)
        y = list(np.arange(0, min(0.1 * W, L / 2) + 1e-9, b))
        dy = b
        while y[-1] < L / 2 - 1e-9:
            dy = min(dy * 1.3, max(8 * b, W / 8))
            y.append(min(y[-1] + dy, L / 2))
        y = np.unique(np.array(y)); ny = len(y) - 1
        X, Y = np.meshgrid(x, y, indexing="ij")
        self.coords = np.c_[X.ravel(), Y.ravel()]
        nid = lambda i, j: i * (ny + 1) + j
        conn, dmg, sizes = [], [], []
        for i in range(nx):
            for j in range(ny):
                if j == 0 and x[i] >= W / 2 - a - 1e-9:
                    continue                      # notch of width 2b: void, faces at y = b
                conn.append([nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])
                sizes.append((x[i + 1] - x[i], y[j + 1] - y[j]))
                dmg.append(j == 0)
        self.conn, self.sizes, self.dmg = np.array(conn), np.array(sizes), np.array(dmg)
        self.nn = len(self.coords); self.ndof = 2 * self.nn
        edofs = np.zeros((len(conn), 8), int)
        edofs[:, 0::2] = 2 * self.conn; edofs[:, 1::2] = 2 * self.conn + 1
        self.edofs = edofs
        el = np.where(~self.dmg)[0]
        rows, cols, vals, cache = [], [], [], {}
        for e in el:
            key = (round(self.sizes[e, 0], 9), round(self.sizes[e, 1], 9))
            if key not in cache:
                cache[key] = q6_K(*key)
            rows.append(np.repeat(edofs[e], 8)); cols.append(np.tile(edofs[e], 8)); vals.append(cache[key].ravel())
        self.Kel = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(self.ndof, self.ndof)) * THK
        self.de = np.where(self.dmg)[0]
        self.Bg = np.array([q4_B(b, b, xi, eta) for xi, eta in GP])
        self.B0 = q4_B(b, b, 0.0, 0.0)
        self.wg = b * b / 4 * THK
        # weakened crack-plane row only when unnotched (fixes the band; bulk stays elastic)
        ft_band = FT * (1 - weak) if a == 0 else FT
        self.law = hl.CrackBandLaw(shape, E, ft_band, GF, 2 * b, variant)
        self.kap = np.full(len(self.de), self.law.k0)
        tol = 1e-9 * W
        c = self.coords
        bot = np.where((abs(c[:, 1]) < tol) & (c[:, 0] <= W / 2 - a + tol))[0]   # ligament nodes
        left = np.where(abs(c[:, 0]) < tol)[0]
        top = np.where(abs(c[:, 1] - L / 2) < tol)[0]
        used = np.unique(self.conn)
        orphan = np.setdiff1d(np.arange(self.nn), used)
        self.fixed = np.unique(np.r_[2 * bot + 1, 2 * left, 2 * orphan, 2 * orphan + 1])
        self.free = np.setdiff1d(np.arange(self.ndof), self.fixed)
        # uniform traction on top: consistent nodal forces summing to 1
        xt = c[top, 0]; order = np.argsort(xt); top = top[order]; xt = xt[order]
        wts = np.zeros(len(top)); dx = np.diff(xt)
        wts[:-1] += dx / 2; wts[1:] += dx / 2; wts /= wts.sum()
        self.fref = np.zeros(self.ndof); self.fref[2 * top + 1] = wts
        # control point: notch mouth (notched) or edge node on top of the band row (unnotched)
        yc = y[1]
        mouth = np.where((abs(c[:, 1] - yc) < tol) & (abs(c[:, 0] - W / 2) < tol))[0][0]
        self.cvec = np.zeros(self.ndof); self.cvec[2 * mouth + 1] = 1.0    # half opening at the mouth
        self.pvec = self.fref.copy()                                       # mean top displacement
        self.dvec = self.fref.copy()
        self.Pfac, self.dfac, self.cfac, self.wfac = 2.0, 2.0, 2.0, 2.0     # full load, full elongation
        self.dof_P = 2 * top[0] + 1
        ed = self.edofs[self.de]
        self.drows = np.repeat(ed, 8, axis=1).ravel()
        self.dcols = np.tile(ed, (1, 8)).ravel()


def snapback_measure(hist):
    """Largest decrease of deflection after the peak (normalized by peak deflection)."""
    P, d = np.array(hist["P"]), np.array(hist["defl"])
    ip = np.argmax(P)
    run_max = np.maximum.accumulate(d[ip:])
    return float(np.max(run_max - d[ip:]) / d[ip])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "objectivity"
    t0 = time.time()
    shapes = ["linear", "bilinear", "exponential", "Hordijk"]
    if mode == "objectivity":
        D = 100.0
        fn = os.path.join(OUT, "beam_objectivity.json")
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        for shape in shapes:
            for b in (0.625, 1.25, 2.5, 5.0):
                if f"{shape}_b{b}" in out and len(sys.argv) < 3:
                    continue
                bm = Beam(D, b, shape, "B")
                hst = bm.run(cmod_max=0.5, n_steps=160)
                out[f"{shape}_b{b}"] = hst
                print(f"{shape:12s} b={b:5.2f} h=2b={2*b:5.2f}  Pmax={max(hst['P']):8.1f} N  "
                      f"Wd(end)={hst['Wd'][-1]:7.2f} Nmm  "
                      f"ndof={bm.ndof}  maxit={max(hst['iters'])}  t={time.time()-t0:.0f}s", flush=True)
                json.dump(out, open(fn, "w"))       # incremental save
    elif mode == "size":
        out = {}
        for shape in shapes:
            for D in (250.0, 500.0, 1000.0, 2000.0, 4000.0):
                bm = Beam(D, D / 40, shape, "B")
                hst = bm.run(cmod_max=0.5 * (D / 100) ** 0.5 * 1.5, n_steps=200)
                sb = snapback_measure(hst)
                out[f"{shape}_D{int(D)}"] = dict(hist=hst, snap=sb)
                print(f"{shape:12s} D={D:6.0f}  Pmax={max(hst['P']):9.1f}  snap-back={sb:.4f}  t={time.time()-t0:.0f}s", flush=True)
        json.dump(out, open(os.path.join(OUT, "beam_size.json"), "w"))
