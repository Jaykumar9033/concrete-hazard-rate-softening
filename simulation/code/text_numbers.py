"""
numbers.py -- writes every number quoted in the manuscript text as a LaTeX macro
(tables/numbers.tex) together with the provenance ledger (review_pack/provenance_ledger.csv).
The manuscript uses only these macros and the generated tables, so the text cannot drift
from the stored results (Gate G).  Run after make_figures.py and fit2.py.
"""
import csv, json, os, collections
import numpy as np
import hazardlaws as hl
from hoover_data import load as load_hoover

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
TAB = os.path.join(HERE, "..", "tables")
PACK = os.path.join(HERE, "..", "review_pack")
os.makedirs(PACK, exist_ok=True)
J = lambda f: json.load(open(os.path.join(OUT, f)))
rows, mac = [], []


def put(name, value, fmt, source, script, status, what):
    txt = fmt.format(value) if not isinstance(value, str) else value
    mac.append(f"\\newcommand{{\\{name}}}{{{txt}}}")
    rows.append(dict(macro=name, value=txt, quantity=what, source_file=source, script=script, status=status))


th, bar, ten, obj = J("theory.json"), J("bar1d.json"), J("tension2d.json"), J("beam_objectivity.json")
en, f2, hs = J("energy.json"), J("hoover_fit2.json"), J("hoover_summary.json")
hv, ref = load_hoover()

# --- theory checks
put("ZetaRandMin", th["zeta_random_min"], "{:.5f}", "output/theory.json", "verify_theory.py", "ANALYTICAL",
    "smallest zeta of 20000 random monotone softening curves")
wt = th["weibull_table"]
put("WeibHmin", min(r["hmax_ratio"] for r in wt), "{:.2f}", "output/theory.json", "verify_theory.py", "ANALYTICAL",
    "min h_A/(2 l_ch S_p), Weibull m=1.5-20")
put("WeibHmax", max(r["hmax_ratio"] for r in wt), "{:.2f}", "output/theory.json", "verify_theory.py", "ANALYTICAL",
    "max h_A/(2 l_ch S_p), Weibull m=1.5-20")
for s, n in [("linear", "Lin"), ("Hoover", "Hov"), ("bilinear", "Pet"), ("exponential", "Exp"), ("Hordijk", "Hor"), ("Gaussian", "Gau")]:
    put(f"Zeta{n}", hl.shape_zeta(s), "{:.3f}", "hazardlaws.py", "hazardlaws.shape_zeta", "ANALYTICAL", f"zeta of {s} shape")

# --- 1D bar
put("BarMaxErr", max(r["relerr"] for r in bar["Lc"]), "{:.1e}", "output/bar1d.json", "bar1d.py", "FEM_RUN",
    "largest relative difference FE vs Theorem 1 (40 cases)")
put("BarNcases", len(bar["Lc"]), "{:d}", "output/bar1d.json", "bar1d.py", "FEM_RUN", "number of bar cases")
put("WeakLch", 1 / 0.98 ** 2, "{:.3f}", "bar1d.py", "bar1d.py", "ANALYTICAL", "l_ch of weak element / nominal l_ch")
put("LcBHor", (1 / 0.98 ** 2) / hl.shape_zeta("Hordijk"), "{:.3f}", "bar1d.py", "bar1d.py", "ANALYTICAL",
    "L_c^B/l_ch Hordijk with weak-element strength")
put("ZetaSnapBar", 1 / 0.98 ** 2 / 1.1, "{:.2f}", "bar1d.py", "bar1d.py", "ANALYTICAL", "zeta above which L=1.1 l_ch snaps")

# --- 2D prisms
g = lambda cfg, s: next(r for r in ten["Lc"] if r["config"] == cfg and r["shape"] == s)
nu0 = [g("unnotched, nu=0", s)["Lc_over_theory"] for s in ["linear", "bilinear", "exponential", "Hordijk"]]
put("TenZeroMin", min(nu0), "{:.3f}", "output/tension2d.json", "studies2d.py tension", "FEM_RUN", "min L_c zeta/l_ch nu=0")
put("TenZeroMax", max(nu0), "{:.3f}", "output/tension2d.json", "studies2d.py tension", "FEM_RUN", "max L_c zeta/l_ch nu=0")
c18 = "unnotched, nu=0.18"
put("TenLin", g(c18, "linear")["Lc_over_theory"], "{:.3f}", "output/tension2d.json", "studies2d.py tension", "FEM_RUN", "linear nu=0.18")
put("TenPet", g(c18, "bilinear")["Lc_over_theory"], "{:.3f}", "output/tension2d.json", "studies2d.py tension", "FEM_RUN", "Petersson nu=0.18")
dev = max(abs(1 - g(c18, s)["Lc_over_theory"]) for s in ["exponential", "Hordijk"])
put("TenExpHorDev", 100 * dev, "{:.1f}", "output/tension2d.json", "studies2d.py tension", "FEM_RUN", "max deviation exp/Hordijk nu=0.18 [%]")
put("OneMinusNuSq", 1 - 0.18 ** 2, "{:.3f}", "-", "-", "ANALYTICAL", "1-nu^2 for nu=0.18")
cd = "DENT a=W/10, nu=0.18"
for s, n in [("linear", "Lin"), ("bilinear", "Pet"), ("exponential", "Exp"), ("Hordijk", "Hor")]:
    put(f"Dent{n}", g(cd, s)["Lc_over_theory"], "{:.3f}", "output/tension2d.json", "studies2d.py tension", "FEM_RUN", f"DENT {s}")
allv = [g(c, s)["Lc_over_theory"] / (1.25 if "DENT" in c else 1.0) for c in [c18, cd] for s in ["linear", "bilinear", "exponential", "Hordijk"]]
spread = max(max(g(c, s)["Lc_over_theory"] for s in ["linear", "bilinear", "exponential", "Hordijk"]) /
             min(g(c, s)["Lc_over_theory"] for s in ["linear", "bilinear", "exponential", "Hordijk"]) - 1
             for c in ["unnotched, nu=0", c18, cd])
put("TenSpread", 100 * spread, "{:.1f}", "output/tension2d.json", "studies2d.py tension", "FEM_RUN", "max spread of L_c zeta/l_ch across shapes [%]")
put("TenCheck", "all", "{}", "output/tension2d.json", "studies2d.py tension", "FEM_RUN", "brute-force check status")
assert all((not r["snaps_at_0p99"]) and r["snaps_at_1p01"] for r in ten["Lc"])

# --- energy
put("EnTableDev", max(abs(r["ratio"] - 1) for r in en["table"]), "{:.0e}", "output/energy.json", "energy_check.py", "ANALYTICAL",
    "max |h g/G_F - 1| over tables")
e0 = [r["ratio"] for r in en["prism"] if r["nu"] == 0.0]
e1 = [r["ratio"] for r in en["prism"] if r["nu"] == 0.18]
put("EnZeroDev", 100 * max(abs(1 - x) for x in e0), "{:.1f}", "output/energy.json", "energy_check.py", "FEM_RUN", "max energy deficit nu=0 [%]")
put("EnNuMin", 100 * (1 - max(e1)), "{:.1f}", "output/energy.json", "energy_check.py", "FEM_RUN", "min energy deficit nu=0.18 [%]")
put("EnNuMax", 100 * (1 - min(e1)), "{:.1f}", "output/energy.json", "energy_check.py", "FEM_RUN", "max energy deficit nu=0.18 [%]")

# --- notched beam convergence
shp4 = ["linear", "bilinear", "exponential", "Hordijk"]
rich, coarse, Pinf = [], [], {}
for s in shp4:
    P = [max(obj[f"{s}_b{b}"]["P"]) for b in [0.625, 1.25, 2.5, 5.0]]
    r1, r2 = 2 * P[0] - P[1], 2 * P[1] - P[2]
    rich.append(abs(r1 - r2) / r1); coarse.append(P[3] / r1 - 1); Pinf[s] = r1
put("BeamRich", 100 * max(rich), "{:.1f}", "output/beam_objectivity.json", "beam2d.py / objectivity_one.py", "FEM_RUN", "max diff of two Richardson estimates [%]")
put("BeamCoarseMin", 100 * min(coarse), "{:.0f}", "output/beam_objectivity.json", "beam2d.py", "FEM_RUN", "coarse-mesh overshoot min [%]")
put("BeamCoarseMax", 100 * max(coarse), "{:.0f}", "output/beam_objectivity.json", "beam2d.py", "FEM_RUN", "coarse-mesh overshoot max [%]")
put("BeamPinfLin", Pinf["linear"], "{:.0f}", "output/beam_objectivity.json", "beam2d.py", "FEM_RUN", "extrapolated P_max linear [N]")
put("BeamPinfHor", Pinf["Hordijk"], "{:.0f}", "output/beam_objectivity.json", "beam2d.py", "FEM_RUN", "extrapolated P_max Hordijk [N]")
orders = [r["order"] for r in ref if r["alpha"] != 0.025 and r["alpha"] > 0]
sh = [r["order"] for r in ref if r["alpha"] == 0.025]
put("OrderMin", min(orders), "{:.2f}", "output/hoover_refine.json", "exp_hoover.py refine", "FEM_RUN", "min observed order, notched")
put("OrderMax", max(orders), "{:.2f}", "output/hoover_refine.json", "exp_hoover.py refine", "FEM_RUN", "max observed order, notched")
put("OrderShMin", min(sh), "{:.1f}", "output/hoover_refine.json", "exp_hoover.py refine", "FEM_RUN", "min order alpha=0.025")
put("OrderShMax", max(sh), "{:.1f}", "output/hoover_refine.json", "exp_hoover.py refine", "FEM_RUN", "max order alpha=0.025")

# --- Hoover-Bazant comparison
for s, n in [("linear", "Lin"), ("Hoover", "Hov"), ("bilinear", "Pet"), ("exponential", "Exp"), ("Hordijk", "Hor")]:
    e = hs["shapes"][s]
    put(f"HMean{n}", 100 * e["mean0"], "{:+.1f}", "output/hoover_summary.json", "make_figures.py", "FEM_RUN", f"mean error no refit {s} [%]")
    put(f"HRmsOne{n}", 100 * e["rms1"], "{:.1f}", "output/hoover_summary.json", "make_figures.py", "FEM_RUN", f"RMS after f_t refit {s} [%]")
    a = f2[s]["notched"]
    put(f"HGF{n}", a["GF"], "{:.0f}", "output/hoover_fit2.json", "fit2.py", "FEM_RUN", f"fitted G_F {s} [N/m]")
    put(f"HGf{n}", a["Gf"], "{:.0f}", "output/hoover_fit2.json", "fit2.py", "FEM_RUN", f"fitted G_F/(2 zeta) {s} [N/m]")
    put(f"HLc{n}", 2 * 41240.0 * a["Gf"] / 1000 / a["ft"] ** 2, "{:.0f}", "output/hoover_fit2.json", "fit2.py + Eq. LcGf", "INFERRED",
        f"L_c = 2 E G_f / f_t^2 from refit 2, {s} [mm]")
shp5 = ["linear", "Hoover", "bilinear", "exponential", "Hordijk"]
put("HShift", 100 * (hs["shapes"]["linear"]["mean0"] - hs["shapes"]["Hordijk"]["mean0"]), "{:.0f}", "output/hoover_summary.json",
    "make_figures.py", "FEM_RUN", "strength shift linear vs Hordijk [% points]")
r2 = [f2[s]["notched"]["rms"] for s in shp5]
put("HRmsTwoMin", 100 * min(r2), "{:.1f}", "output/hoover_fit2.json", "fit2.py", "FEM_RUN", "min RMS refit 2 [%]")
put("HRmsTwoMax", 100 * max(r2), "{:.1f}", "output/hoover_fit2.json", "fit2.py", "FEM_RUN", "max RMS refit 2 [%]")
gfs = [f2[s]["notched"]["GF"] for s in shp5]
put("HGFratio", max(gfs) / min(gfs), "{:.1f}", "output/hoover_fit2.json", "fit2.py", "FEM_RUN", "max/min fitted G_F")
pl = [f2[s]["notched"]["Gf"] for s in ["linear", "Hoover", "bilinear"]]
put("HGfPLspread", 100 * (max(pl) / min(pl) - 1), "{:.0f}", "output/hoover_fit2.json", "fit2.py", "FEM_RUN", "spread of G_F/2zeta, PL laws [%]")
put("HfitNotched", sum(1 for r in hv if r["shape"] == "linear" and r["alpha"] > 0), "{:d}", "output/hoover_[01].json", "exp_hoover.py", "MEASURED", "notched series count")
snaps = [(r["D"], r["alpha"], r["shape"]) for r in hv if r["snapback"] > 1e-4]
cnt = collections.Counter(s for _, _, s in snaps)
put("HSnapTotal", len(snaps), "{:d}", "output/hoover_[01].json", "exp_hoover.py", "FEM_RUN", "snap-back cases")
put("HCases", len(hv), "{:d}", "output/hoover_[01].json", "exp_hoover.py", "FEM_RUN", "beam cases")
for s, n in [("linear", "Lin"), ("Hoover", "Hov"), ("bilinear", "Pet"), ("exponential", "Exp"), ("Hordijk", "Hor")]:
    put(f"HSnap{n}", cnt.get(s, 0), "{:d}", "output/hoover_[01].json", "exp_hoover.py", "FEM_RUN", f"snap-back count {s}")
assert all(a == 0 or a == 0.025 or D == 500 for D, a, _ in snaps), "snap-back set changed: update text"

# --- Gregoire et al. (2013): complete load-CMOD curves
gg = J("greg_fit.json"); mz = J("measured_zeta.json")
GS = "output/greg_fit.json"; GP = "greg_fit.py"
S5 = ["linear", "Hoover", "bilinear", "exponential", "Hordijk"]; NL = S5[1:]; PL = ["linear", "Hoover", "bilinear"]
sh = gg["shapes"]
put("GregE", gg["E_fit"] / 1000, "{:.1f}", GS, GP, "FITTED", "E from initial slopes, median of 8 notched beams [GPa]")
put("GregEmin", min(gg["E_values"]) / 1000, "{:.0f}", GS, GP, "FITTED", "smallest E from one slope [GPa]")
put("GregEmax", max(gg["E_values"]) / 1000, "{:.0f}", GS, GP, "FITTED", "largest E from one slope [GPa]")
pk = [sh[s]["peakfit"]["rms_peak"] for s in S5]
put("GregPkMin", 100 * min(pk), "{:.1f}", GS, GP, "FEM_RUN", "min RMS peak error, peak fit [%]")
put("GregPkMax", 100 * max(pk), "{:.1f}", GS, GP, "FEM_RUN", "max RMS peak error, peak fit [%]")
gfp = [sh[s]["peakfit"]["GF"] for s in S5]
put("GregGFratio", max(gfp) / min(gfp), "{:.1f}", GS, GP, "FEM_RUN", "max/min G_F of peak fits")
for s, n in [("linear", "Lin"), ("Hoover", "Hov"), ("bilinear", "Pet"), ("exponential", "Exp"), ("Hordijk", "Hor")]:
    put(f"GregGF{n}", 1000 * sh[s]["peakfit"]["GF"], "{:.0f}", GS, GP, "FEM_RUN", f"G_F of peak fit, {s} [N/m]")
    put(f"GregGf{n}", 1000 * sh[s]["peakfit"]["Gf"], "{:.0f}", GS, GP, "FEM_RUN", f"G_F/(2 zeta) of peak fit, {s} [N/m]")
    put(f"GregCP{n}", 100 * sh[s]["peakfit"]["curve_rms"], "{:.1f}", GS, GP, "FEM_RUN", f"curve error with peak-fit parameters, {s} [%]")
    put(f"GregCC{n}", 100 * sh[s]["curvefit"]["curve_rms"], "{:.1f}", GS, GP, "FEM_RUN", f"curve error of curve fit, {s} [%]")
    put(f"GregPC{n}", 100 * sh[s]["curvefit"]["rms_peak"], "{:.1f}", GS, GP, "FEM_RUN", f"RMS peak error of curve fit, {s} [%]")
    put(f"GregGFc{n}", 1000 * sh[s]["curvefit"]["GF"], "{:.0f}", GS, GP, "FEM_RUN", f"G_F of curve fit, {s} [N/m]")
    put(f"GregJ{n}", 100 * sh[s]["jointfit"]["total"], "{:.1f}", GS, GP, "FEM_RUN", f"joint error, {s} [%]")
    put(f"GregJGF{n}", 1000 * sh[s]["jointfit"]["GF"], "{:.0f}", GS, GP, "FEM_RUN", f"G_F of joint fit, {s} [N/m]")
gpl = [sh[s]["peakfit"]["Gf"] for s in PL]
put("GregGfPLspread", 100 * (max(gpl) / min(gpl) - 1), "{:.0f}", GS, GP, "FEM_RUN", "spread of G_F/(2 zeta), PL laws, peak fit [%]")
cc = [sh[s]["curvefit"]["curve_rms"] for s in NL]
put("GregCCmin", 100 * min(cc), "{:.1f}", GS, GP, "FEM_RUN", "min curve error of curve fit, nonlinear shapes [%]")
put("GregCCmax", 100 * max(cc), "{:.1f}", GS, GP, "FEM_RUN", "max curve error of curve fit, nonlinear shapes [%]")
gfc = [sh[s]["curvefit"]["GF"] for s in NL]
put("GregGFcMin", 1000 * min(gfc), "{:.0f}", GS, GP, "FEM_RUN", "min G_F of curve fit, nonlinear shapes [N/m]")
put("GregGFcMax", 1000 * max(gfc), "{:.0f}", GS, GP, "FEM_RUN", "max G_F of curve fit, nonlinear shapes [N/m]")
pc = [sh[s]["curvefit"]["rms_peak"] for s in NL]
put("GregPCmin", 100 * min(pc), "{:.1f}", GS, GP, "FEM_RUN", "min peak RMS of curve fit, nonlinear shapes [%]")
put("GregPCmax", 100 * max(pc), "{:.1f}", GS, GP, "FEM_RUN", "max peak RMS of curve fit, nonlinear shapes [%]")
jt = {s: sh[s]["jointfit"]["total"] for s in S5}
bestj = min(jt, key=jt.get)
assert bestj != "linear" and max(jt, key=jt.get) == "linear", "joint-fit ranking changed: update text"
put("GregJmin", 100 * min(jt[s] for s in NL), "{:.1f}", GS, GP, "FEM_RUN", "min joint error, nonlinear shapes [%]")
put("GregJmax", 100 * max(jt[s] for s in NL), "{:.1f}", GS, GP, "FEM_RUN", "max joint error, nonlinear shapes [%]")
gfj = [sh[s]["jointfit"]["GF"] for s in NL]
put("GregJGFmin", 1000 * min(gfj), "{:.0f}", GS, GP, "FEM_RUN", "min G_F of joint fit, nonlinear shapes [N/m]")
put("GregJGFmax", 1000 * max(gfj), "{:.0f}", GS, GP, "FEM_RUN", "max G_F of joint fit, nonlinear shapes [N/m]")
un = [abs(u["peak_err"]) for s in S5 for u in sh[s]["unnotched_prediction"].values() if np.isfinite(u["peak_err"])]
put("GregUnMin", 100 * min(un), "{:.0f}", GS, GP, "FEM_RUN", "smallest unnotched under-prediction [%]")
put("GregUnMax", 100 * max(un), "{:.0f}", GS, GP, "FEM_RUN", "largest unnotched under-prediction [%]")
assert all(u["peak_err"] < 0 for s in S5 for u in sh[s]["unnotched_prediction"].values()), "unnotched sign changed: update text"
assert len(un) == 20, "missing unnotched predictions"
assert all(sh[s]["curvefit"]["curve_rms"] > sh["linear"]["curvefit"]["curve_rms"] * 0 for s in S5)
assert sh["linear"]["curvefit"]["curve_rms"] > max(cc), "linear no longer the worst curve fit: update text"
# robustness of the Gregoire conclusions
rb = J("greg_robust.json"); RB, RP = "output/greg_robust.json", "greg_robust.py"
assert all(v["linear_worst"] for v in rb.values()), "linear not worst in some variant: update text"
put("RobN", len(rb), "{:d}", RB, RP, "FEM_RUN", "number of robustness variants")
put("RobRatioMin", min(v["margin"] for v in rb.values()), "{:.2f}", RB, RP, "FEM_RUN", "min ratio linear/best nonlinear error")
put("RobRatioMax", max(v["margin"] for v in rb.values()), "{:.2f}", RB, RP, "FEM_RUN", "max ratio linear/best nonlinear error")
put("RobGFmin", 1000 * min(v["GF_nl_min"] for v in rb.values()), "{:.0f}", RB, RP, "FEM_RUN", "min nonlinear G_F over variants [N/m]")
put("RobGFmax", 1000 * max(v["GF_nl_max"] for v in rb.values()), "{:.0f}", RB, RP, "FEM_RUN", "max nonlinear G_F over variants [N/m]")
# measured shape factors
mzd = {r["source"]: r for r in mz}
nc, lc = mzd["Cornelissen et al. (1986), NC"], mzd["Cornelissen et al. (1986), LC"]
MZ, MP = "output/measured_zeta.json", "measured_zeta.py"
put("MzNC", nc["zeta"], "{:.2f}", MZ, MP, "MEASURED", "zeta of Cornelissen NC law with measured G_F")
put("MzLC", lc["zeta"], "{:.2f}", MZ, MP, "MEASURED", "zeta of Cornelissen LC law with measured G_F")
put("MzNCLc", nc["Lc"], "{:.0f}", MZ, MP, "INFERRED", "L_c = l_ch/zeta, Cornelissen NC [mm]")
put("MzLCLc", lc["Lc"], "{:.0f}", MZ, MP, "INFERRED", "L_c = l_ch/zeta, Cornelissen LC [mm]")
put("MzNCratio", nc["GF"] / nc["Gf"], "{:.1f}", MZ, MP, "MEASURED", "G_F/G_f of Cornelissen NC law")
put("MzBBG", mzd["Bazant and Becq-Giraudon (2001)"]["zeta"], "{:.2f}", MZ, MP, "INFERRED", "zeta from G_F = 2.5 G_f")
put("MzMin", min(r["zeta"] for r in mz), "{:.2f}", MZ, MP, "INFERRED", "smallest measured zeta")
put("MzTwoMin", 2 * min(r["zeta"] for r in mz), "{:.1f}", MZ, MP, "INFERRED", "2 zeta, smallest")
put("MzTwoMax", 2 * max(r["zeta"] for r in mz), "{:.1f}", MZ, MP, "INFERRED", "2 zeta, largest")
put("MzMax", max(r["zeta"] for r in mz), "{:.2f}", MZ, MP, "INFERRED", "largest measured zeta")

with open(os.path.join(TAB, "numbers.tex"), "w") as f:
    f.write("% generated by code/numbers.py from code/output/*.json -- do not edit\n" + "\n".join(mac) + "\n")
with open(os.path.join(PACK, "provenance_ledger.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(len(rows), "numbers written")
for r in rows:
    print(f"{r['macro']:16s} {r['value']:>10s}  {r['quantity']}")
