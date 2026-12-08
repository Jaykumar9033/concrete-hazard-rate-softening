"""
greg_fit.py -- comparison of the five softening shapes with the full load-CMOD curves of Gregoire et al. (2013).

Input : data/gregoire2013_curves.csv (greg_extract.py), output/greg_[01].json (greg_runs.py)
Output: output/greg_fit.json

Steps
1. E from the initial slopes of the eight notched curves (shape-independent elastic compliance).
2. Peak fit: f_t and G_F of each shape fitted to the eight notched peak loads.
3. Curve fit: f_t and G_F of each shape fitted to the eight complete notched load-CMOD curves.
4. Prediction of the four unnotched beams with the parameters of step 3 (not used in any fit).
Model curves for any (E, f_t, G_F) follow from the dimensionless runs by
    P = b D f_t Phi(CMOD E/(f_t D); D/l_ch),   l_ch = E G_F / f_t^2,
with the two meshes (b = D/40 and D/60, a few D/80) combined by first-order Richardson extrapolation and linear interpolation in log(D/l_ch).
"""
import json, os, glob
import numpy as np
from scipy.optimize import minimize
import hazardlaws as hl
from greg_runs import SHAPES, ALPHAS, XGRID, NROWS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
DATA = os.path.join(HERE, "..", "data", "gregoire2013_curves.csv")
B = 50.0                       # thickness (mm)
DEPTHS = [50, 100, 200, 400]
NOTCHED = [0.5, 0.2]
NU = 0.2


def load_tests():
    lines = [l for l in open(DATA) if not l.startswith("#")]
    arr = np.array([list(map(float, l.split(","))) for l in lines[1:]])
    raw = {k: arr[:, i] for i, k in enumerate(lines[0].strip().split(","))}
    T = {}
    for a in ALPHAS:
        for D in DEPTHS:
            m = (np.isclose(raw["a0_over_D"], a)) & (raw["D_mm"] == D)
            c, P = raw["CMOD_mm"][m], raw["P_kN"][m] * 1000.0          # N
            o = np.argsort(c, kind="stable"); c, P = c[o], P[o]
            T[(a, D)] = dict(c=c, P=P, Pmax=P.max(), cpk=c[np.argmax(P)])
    return T


def load_runs():
    R = {}
    for fn in sorted(glob.glob(os.path.join(OUT, "greg_[0-9].json"))):
        R.update(json.load(open(fn)))
    return R


class Phi:
    """Mesh-extrapolated dimensionless curves for one (alpha, shape) on the x grid."""
    def __init__(self, R, a, s):
        self.x, self.curves = [], []
        cg = np.r_[0.0, np.geomspace(1e-3, 200.0, 1200)]
        self.cg = cg
        for x in XGRID:
            key = f"{a}|{s}|{x}"
            if key not in R:
                continue
            P = {}
            for n, r in R[key].items():
                c, p = np.array(r["c"]), np.array(r["P"])
                o = np.argsort(c, kind="stable")
                P[n] = np.interp(cg, c[o], p[o], right=np.nan)
            fine = "80" if "80" in P else "60"
            q = int(fine) / 40.0                         # mesh ratio
            Pinf = (q * P[fine] - P["40"]) / (q - 1)     # first-order Richardson extrapolation
            self.x.append(x); self.curves.append(Pinf)
        self.x = np.array(self.x); self.lx = np.log(self.x); self.curves = np.array(self.curves)

    def at(self, x):
        if len(self.x) < 2:
            return None
        lx = np.log(x)
        if not (self.lx[0] <= lx <= self.lx[-1]):
            return None
        j = min(np.searchsorted(self.lx, lx) - 1, len(self.lx) - 2); j = max(j, 0)
        w = (lx - self.lx[j]) / (self.lx[j + 1] - self.lx[j])
        return (1 - w) * self.curves[j] + w * self.curves[j + 1]

    def curve(self, D, E, ft, GF):
        """Physical model curve (CMOD in mm, P in N) for depth D and material (E, ft, GF)."""
        lch = E * GF / ft ** 2
        P = self.at(D / lch)
        if P is None:
            return None, None
        return self.cg * ft * D / E, P * B * D * ft


def initial_slope_tests(T, a, D, frac=0.4):
    t = T[(a, D)]
    m = (t["c"] <= t["cpk"]) & (t["P"] <= frac * t["Pmax"]) & (t["c"] > 0)
    c, P = t["c"][m], t["P"][m]
    return float(np.sum(c * P) / np.sum(c * c))          # least squares through the origin (N/mm)


def model_slope(ph):
    """Dimensionless initial slope dPhi/dc (elastic, shape- and x-independent)."""
    vals = []
    for Pc in ph.curves:
        m = (ph.cg > 0) & (ph.cg < 0.05) & np.isfinite(Pc)
        vals.append(np.sum(ph.cg[m] * Pc[m]) / np.sum(ph.cg[m] ** 2))
    return float(np.median(vals)), float(np.std(vals))


def curve_error(ph, T, a, D, E, ft, GF, npts=120):
    """RMS difference of the load (relative to the measured peak) on CMOD points of the measured curve."""
    t = T[(a, D)]
    cm, Pm = ph.curve(D, E, ft, GF)
    if cm is None:
        return np.inf
    cq = np.linspace(0, t["c"].max(), npts + 1)[1:]
    Pt = np.interp(cq, t["c"], t["P"])
    Pmod = np.interp(cq, cm, Pm, right=np.nan)
    if np.any(~np.isfinite(Pmod)):
        return np.inf
    return float(np.sqrt(np.mean(((Pmod - Pt) / t["Pmax"]) ** 2)))


def peak_model(ph, D, E, ft, GF):
    cm, Pm = ph.curve(D, E, ft, GF)
    return np.nan if cm is None else float(np.nanmax(Pm))


def main():
    T, R = load_tests(), load_runs()
    res = dict(E={}, shapes={})
    # 1. elastic modulus from the notched curves
    PH = {(a, s): Phi(R, a, s) for a in ALPHAS for s in SHAPES}
    Es = []
    for a in NOTCHED:
        st, sd = model_slope(PH[(a, "linear")])
        for D in DEPTHS:
            k = initial_slope_tests(T, a, D)
            Es.append(k / (B * st))
            res["E"][f"{a}_{D}"] = dict(k_test=k, slope_model=st, slope_model_sd=sd, E=k / (B * st))
    E = float(np.median(Es)); res["E_fit"] = E; res["E_values"] = Es
    for s in SHAPES:
        z = hl.shape_zeta(s)
        out = dict(zeta=z)
        # 2. peak fit (log errors of the 8 notched peaks)
        def obj_peak(p):
            ft, GF = np.exp(p)
            e = [np.log(peak_model(PH[(a, s)], D, E, ft, GF) / T[(a, D)]["Pmax"]) for a in NOTCHED for D in DEPTHS]
            e = np.array(e)
            return np.inf if np.any(~np.isfinite(e)) else float(np.sum(e ** 2))
        best = None
        for ft0 in (2.5, 3.5, 4.5):
            for GF0 in (0.05, 0.09, 0.15):
                r = minimize(obj_peak, np.log([ft0, GF0]), method="Nelder-Mead",
                             options=dict(xatol=1e-5, fatol=1e-10, maxiter=2000))
                if best is None or r.fun < best.fun:
                    best = r
        ft, GF = np.exp(best.x)
        pk_err = {f"{a}_{D}": peak_model(PH[(a, s)], D, E, ft, GF) / T[(a, D)]["Pmax"] - 1 for a in NOTCHED for D in DEPTHS}
        crv_at_peakfit = {f"{a}_{D}": curve_error(PH[(a, s)], T, a, D, E, ft, GF) for a in NOTCHED for D in DEPTHS}
        out["peakfit"] = dict(ft=float(ft), GF=float(GF), Gf=float(GF / (2 * z)), lch=float(E * GF / ft ** 2),
                              rms_peak=float(np.sqrt(np.mean(np.array(list(pk_err.values())) ** 2))), peak_err=pk_err,
                              curve_rms=float(np.sqrt(np.mean(np.array(list(crv_at_peakfit.values())) ** 2))),
                              curve_err=crv_at_peakfit)
        # 3. complete-curve fit
        def obj_curve(p):
            ft, GF = np.exp(p)
            e = np.array([curve_error(PH[(a, s)], T, a, D, E, ft, GF) for a in NOTCHED for D in DEPTHS])
            return np.inf if np.any(~np.isfinite(e)) else float(np.mean(e ** 2))
        best = None
        for p0 in (np.log([ft, GF]), np.log([ft * 0.9, GF * 1.2]), np.log([ft * 1.1, GF * 0.8])):
            r = minimize(obj_curve, p0, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-12, maxiter=2000))
            if best is None or r.fun < best.fun:
                best = r
        ft2, GF2 = np.exp(best.x)
        ce = {f"{a}_{D}": curve_error(PH[(a, s)], T, a, D, E, ft2, GF2) for a in NOTCHED for D in DEPTHS}
        pe = {f"{a}_{D}": peak_model(PH[(a, s)], D, E, ft2, GF2) / T[(a, D)]["Pmax"] - 1 for a in NOTCHED for D in DEPTHS}
        out["curvefit"] = dict(ft=float(ft2), GF=float(GF2), Gf=float(GF2 / (2 * z)), lch=float(E * GF2 / ft2 ** 2),
                               curve_rms=float(np.sqrt(np.mean(np.array(list(ce.values())) ** 2))), curve_err=ce,
                               rms_peak=float(np.sqrt(np.mean(np.array(list(pe.values())) ** 2))), peak_err=pe,
                               Lc_tension=float(E * GF2 / ft2 ** 2 / z))
        # 3b. joint fit: complete curves and peak loads with equal weight
        def obj_joint(p):
            ft, GF = np.exp(p)
            e = np.array([curve_error(PH[(a, s)], T, a, D, E, ft, GF) for a in NOTCHED for D in DEPTHS])
            q = np.array([np.log(peak_model(PH[(a, s)], D, E, ft, GF) / T[(a, D)]["Pmax"]) for a in NOTCHED for D in DEPTHS])
            if np.any(~np.isfinite(e)) or np.any(~np.isfinite(q)):
                return np.inf
            return float(np.mean(e ** 2) + np.mean(q ** 2))
        best = None
        for p0 in (np.log([ft, GF]), np.log([ft2, GF2]), np.log([0.5 * (ft + ft2), 0.5 * (GF + GF2)])):
            r = minimize(obj_joint, p0, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-12, maxiter=2000))
            if best is None or r.fun < best.fun:
                best = r
        ft3, GF3 = np.exp(best.x)
        ce3 = [curve_error(PH[(a, s)], T, a, D, E, ft3, GF3) for a in NOTCHED for D in DEPTHS]
        pe3 = [peak_model(PH[(a, s)], D, E, ft3, GF3) / T[(a, D)]["Pmax"] - 1 for a in NOTCHED for D in DEPTHS]
        out["jointfit"] = dict(ft=float(ft3), GF=float(GF3), Gf=float(GF3 / (2 * z)), lch=float(E * GF3 / ft3 ** 2),
                               curve_rms=float(np.sqrt(np.mean(np.square(ce3)))), rms_peak=float(np.sqrt(np.mean(np.square(pe3)))),
                               total=float(np.sqrt(best.fun)))
        # 4. unnotched beams predicted with the curve-fit parameters
        un = {}
        for D in DEPTHS:
            un[str(D)] = dict(peak_err=peak_model(PH[(0.0, s)], D, E, ft2, GF2) / T[(0.0, D)]["Pmax"] - 1,
                              curve_err=curve_error(PH[(0.0, s)], T, 0.0, D, E, ft2, GF2))
        out["unnotched_prediction"] = un
        res["shapes"][s] = out
        print(f"{s:12s} zeta={z:.3f} | peak fit: ft={ft:.2f} GF={1000*GF:.0f} Gf={1000*GF/(2*z):.0f} rms_pk={100*out['peakfit']['rms_peak']:.1f}% "
              f"curve={100*out['peakfit']['curve_rms']:.1f}% | curve fit: ft={ft2:.2f} GF={1000*GF2:.0f} "
              f"curve={100*out['curvefit']['curve_rms']:.1f}% pk={100*out['curvefit']['rms_peak']:.1f}% "
              f"| joint: ft={ft3:.2f} GF={1000*GF3:.0f} curve={100*out['jointfit']['curve_rms']:.1f}% pk={100*out['jointfit']['rms_peak']:.1f}% "
              f"tot={100*out['jointfit']['total']:.1f}% | unnotched pk err " + " ".join(f"{100*un[str(D)]['peak_err']:+.0f}" for D in DEPTHS), flush=True)
    res["tests"] = {f"{a}_{D}": dict(Pmax=float(T[(a, D)]["Pmax"]), cmod_peak=float(T[(a, D)]["cpk"])) for a in ALPHAS for D in DEPTHS}
    json.dump(res, open(os.path.join(OUT, "greg_fit.json"), "w"), indent=1)
    print(f"E fit = {E:.0f} MPa from slopes {np.round(Es, -2)}")


if __name__ == "__main__":
    main()
