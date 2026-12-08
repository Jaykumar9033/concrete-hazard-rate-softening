"""
make_figures.py -- all figures (PDF + PNG) and LaTeX table bodies from output/*.json.
Run after verify_theory.py, bar1d.py, studies2d.py tension, beam2d.py objectivity, exp_hoover.py.
"""
import json, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy.optimize import minimize_scalar
import hazardlaws as hl

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, FIG, TAB = (os.path.join(HERE, "output"), os.path.join(HERE, "..", "figures"), os.path.join(HERE, "..", "tables"))
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

# validated categorical palette (dataviz skill; CVD-checked) + line styles/markers as secondary encoding
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#5b5b5b"]
LS = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (1, 1))]
MK = ["o", "s", "^", "D", "v", "x"]
INK, GRID = "#1f1f1f", "#d9d9d9"
SHAPE_ORDER = ["linear", "Hoover", "bilinear", "Gaussian", "exponential", "Hordijk"]
SHAPE_LABEL = {"linear": "linear", "Hoover": "bilinear (Hoover-Bažant)", "bilinear": "bilinear (Petersson)",
               "Gaussian": "Gaussian", "exponential": "exponential", "Hordijk": "Hordijk"}
SC = {s: (COL[i], LS[i], MK[i]) for i, s in enumerate(SHAPE_ORDER)}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#7a7a7a", "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.6, "savefig.dpi": 300, "font.family": "serif",
                     "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)


def load(name):
    p = os.path.join(OUT, name)
    return json.load(open(p)) if os.path.exists(p) else None


th = load("theory.json")

# ---------------- Fig 1: GFR and peak; mixture -------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
k = np.linspace(1e-4, 2.2, 3000)
for i, m in enumerate([2.0, 4.0, 10.0]):
    d = hl.weibull(1.0, m)
    kp = m ** (-1 / m)
    ax[0].plot(k, d.sigma(k), color=COL[i], ls=LS[i], label=f"$m={m:g}$")
    ax[0].plot([kp], [d.sigma(kp)], marker="o", color=COL[i], ms=4)
    ax[1].plot(k, np.where(d.S(k) > 1e-12, d.gfr(k), np.nan), color=COL[i], ls=LS[i], label=f"$m={m:g}$")
ax[1].axhline(1.0, color=INK, lw=0.8)
ax[1].set_ylim(0, 4); ax[1].text(1.6, 1.12, "$r=1$: peak", fontsize=8)
ax[0].set_xlabel(r"$\kappa/\theta$"); ax[0].set_ylabel(r"$\sigma/(E\theta)$"); ax[0].legend(title="Weibull")
ax[1].set_xlabel(r"$\kappa/\theta$"); ax[1].set_ylabel(r"GFR $r(\kappa)=\kappa\lambda(\kappa)$")
mix = hl.mixture(hl.weibull(1.0, 12.0), hl.weibull(2.2, 12.0), 0.55)
k2 = np.linspace(1e-4, 3.0, 4000)
a2 = ax[2]; a2.plot(k2, mix.sigma(k2), color=COL[0], label=r"$\sigma/(E\theta)$")
r2 = np.where(mix.S(k2) > 1e-12, mix.gfr(k2), np.nan)
a2.plot(k2, r2 / 3, color=COL[1], ls="--", label=r"$r/3$")
a2.axhline(1 / 3, color=INK, lw=0.8); a2.set_ylim(0, 1.0)
a2.set_xlabel(r"$\kappa/\theta$"); a2.legend(title="two-family mixture", loc="upper right", fontsize=7, title_fontsize=7)
for a, t in zip(ax, "abc"):
    a.set_title(f"({t})", loc="left", fontsize=8)
save(fig, "fig1_gfr_peak")

# ---------------- Fig 2: dissipation identity and tail classes -----------------------------
from scipy.integrate import cumulative_trapezoid
fig, ax = plt.subplots(2, 1, figsize=(3.45, 3.6))
for i, (nm, d) in enumerate([("Weibull $m=4$", hl.weibull(1, 4)), ("lognormal $s=0.3$", hl.lognormal(0, 0.3)),
                             ("gamma $a=6$", hl.gamma_dist(6, 1 / 6))]):
    kk = np.linspace(0, 2.5, 5001)
    sg = d.sigma(kk)
    Wd = cumulative_trapezoid(sg, kk, initial=0) - 0.5 * sg * kk
    ax[0].plot(kk, Wd, color=COL[i], ls=LS[i], label=nm)
    kq = np.linspace(0.05, 2.5, 12)
    ax[0].plot(kq, [0.5 * hl.moment2(d, x) for x in kq], ls="none", marker=MK[i], color=COL[i], ms=4, mfc="white")
ax[0].set_xlabel(r"$\kappa$"); ax[0].set_ylabel(r"$W_d/E$")
ax[0].legend(loc="upper left", fontsize=7)
KK = np.logspace(0, 4, 60)
from scipy.integrate import quad
for i, beta in enumerate([1.5, 2.0, 3.0]):
    d = hl.loglogistic(1.0, beta)
    W = [quad(lambda x: float(d.sigma(x)), 0, K, limit=400)[0] for K in KK]
    ax[1].loglog(KK, W, color=COL[i], ls=LS[i], label=fr"$r_\infty=\beta={beta:g}$")
ax[1].set_xlabel(r"$\kappa$"); ax[1].set_ylabel(r"work $\int_0^\kappa\sigma\,d\kappa'$ ($E=1$)")
ax[1].legend(title="log-logistic thresholds", fontsize=7, title_fontsize=7, loc="upper left")
ax[1].set_ylim(0.2, 3e4)
for a, t in zip(ax, "ab"):
    a.set_title(f"({t})", loc="left", fontsize=8)
save(fig, "fig2_dissipation")

# ---------------- Fig 3: softening shapes ---------------------------------------------------
fig, ax = plt.subplots(2, 1, figsize=(3.45, 3.9))
xi = np.linspace(0, 6, 3000)
for s in SHAPE_ORDER:
    c, l, m = SC[s]; z = hl.shape_zeta(s)
    ax[0].plot(xi, hl.SHAPES[s]["q"](xi), color=c, ls=l, label=f"{SHAPE_LABEL[s]}, $\\zeta={z:.3f}$")
    ax[1].plot(xi, -hl.SHAPES[s]["dq"](xi), color=c, ls=l)
ax[0].set_xlabel(r"$\xi = w f_t/G_F$"); ax[0].set_ylabel(r"$q=\sigma/f_t$"); ax[0].legend(fontsize=6.5, loc="upper right")
ax[1].set_xlabel(r"$\xi$"); ax[1].set_ylabel(r"$-q'(\xi)$  (max $=\zeta$)"); ax[1].set_ylim(0, 1.5)
ax[1].axhline(0.5, color=INK, lw=0.8); ax[1].text(3.0, 0.56, r"lower bound $\zeta\geq 1/2$", fontsize=7)
for a, t in zip(ax, "ab"):
    a.set_title(f"({t})", loc="left", fontsize=8)
save(fig, "fig3_shapes")

# ---------------- Fig 4/5: 1D bar ----------------------------------------------------------
bar = load("bar1d.json")
if bar:
    fig, ax = plt.subplots(2, 1, figsize=(3.45, 4.1))
    for s in ["linear", "bilinear", "Gaussian", "exponential", "Hordijk"]:
        p = bar["paths"][s]; c, l, m = SC[s]
        ax[0].plot(p["u"], p["s"], color=c, ls=l, label=f"{SHAPE_LABEL[s]}" + (" (snap-back)" if p["snap"] else ""))
    ax[0].set_xlabel(r"elongation $u$ ($l_{ch}$ units)"); ax[0].set_ylabel(r"$\sigma/f_t$")
    ax[0].set_xlim(0, 2.6); ax[0].set_ylim(0, 1.75)
    ax[0].legend(fontsize=6.5, ncol=2, loc="upper center", title=r"$L=1.1\,l_{ch}$, variant B", title_fontsize=6.5)
    for s in ["linear", "bilinear", "Gaussian", "exponential", "Hordijk"]:
        c, l, m = SC[s]
        for v, fill in (("A", c), ("B", "white")):
            rows = [r for r in bar["Lc"] if r["shape"] == s and r["variant"] == v]
            N = [r["N"] for r in rows]
            ax[1].plot(N, [r["Lc_fe"] for r in rows], ls="none", marker=m, color=c, mfc=fill, ms=5)
            NN = np.linspace(4, 45, 100)
            z = hl.shape_zeta(s); lch = 1 / 0.98 ** 2
            th_ = (lch / z) / (1 - 1 / NN + 1 / (2 * NN * z)) if v == "A" else np.full_like(NN, lch / z)
            ax[1].plot(NN, th_, color=c, ls="-" if v == "A" else ":", lw=1.0)
    ax[1].set_xscale("log"); ax[1].set_xticks([5, 10, 20, 40]); ax[1].set_xticklabels(["5", "10", "20", "40"])
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[1].set_ylim(0.6, 2.75)
    ax[1].set_xlabel("number of elements $N$ ($h=L/N$)"); ax[1].set_ylabel(r"$L_c/l_{ch}$")
    from matplotlib.lines import Line2D as _L2
    ax[1].legend(handles=[_L2([], [], color=INK, ls="-", marker="o", ms=4, label="variant A (filled, solid)"),
                          _L2([], [], color=INK, ls=":", marker="o", mfc="white", ms=4, label="variant B (open, dotted)")],
                 fontsize=6.5, ncol=2, loc="upper center")
    for a, t in zip(ax, "ab"):
        a.set_title(f"({t})", loc="left", fontsize=8)
    save(fig, "fig4_bar1d")

    fig, ax = plt.subplots(2, 1, figsize=(3.45, 3.4), sharex=True)
    for j, v in enumerate("AB"):
        for i, N in enumerate([4, 8, 32]):
            p = bar["paths"][f"Hordijk_{v}_N{N}"]
            ax[j].plot(p["u"], p["s"], color=COL[i], ls=LS[i], label=f"$N={N}$" + (" snaps" if p["snap"] else ""))
        ax[j].set_ylabel(r"$\sigma/f_t$"); ax[j].legend(fontsize=7)
        ax[j].set_title(f"({'ab'[j]}) variant {v}, Hordijk, $L=0.8\\,l_{{ch}}$", loc="left", fontsize=8)
        ax[j].set_xlim(0, 2.2)
    ax[1].set_xlabel(r"$u/l_{ch}$")
    save(fig, "fig5_variantAB")

# ---------------- Fig 6: 2D tension -------------------------------------------------------------
ten = load("tension2d.json")
if ten:
    fig, ax = plt.subplots(2, 1, figsize=(3.45, 4.0))
    cfgs = ["unnotched, nu=0", "unnotched, nu=0.18", "DENT a=W/10, nu=0.18"]
    names = ["unnotched\n" + r"$\nu=0$", "unnotched\n" + r"$\nu=0.18$", "DENT\n" + r"$\nu=0.18$"]
    shp = ["linear", "bilinear", "exponential", "Hordijk"]
    w = 0.2
    for i, s in enumerate(shp):
        c, l, m = SC[s]
        vals = [next(r["Lc_over_theory"] for r in ten["Lc"] if r["config"] == cf and r["shape"] == s) for cf in cfgs]
        ax[0].bar(np.arange(3) + (i - 1.5) * w, vals, width=w * 0.9, color=c, label=SHAPE_LABEL[s],
                  edgecolor="white", linewidth=0.5, hatch=["", "//", "..", "xx"][i])
    ax[0].axhline(1.0, color=INK, lw=0.8)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(names, fontsize=7)
    ax[0].set_ylabel(r"$L_c\,\zeta/l_{ch}$ (2D FE)"); ax[0].set_ylim(0.8, 1.42); ax[0].legend(fontsize=6.5, ncol=2, loc="upper left")
    for s in shp:
        c, l, m = SC[s]; cv = ten["curves"][s]
        ax[1].plot(cv["d"], np.array(cv["P"]) / 1000, color=c, ls=l, label=SHAPE_LABEL[s])
    ax[1].set_xlabel("elongation $\\delta$ [mm]"); ax[1].set_ylabel("$P$ [kN]")
    ax[1].legend(fontsize=6.5, title="$L=250$ mm, $\\nu=0.18$", title_fontsize=6.5)
    for a, t in zip(ax, "ab"):
        a.set_title(f"({t})", loc="left", fontsize=8)
    save(fig, "fig6_tension2d")

# ---------------- Fig 7: beam mesh convergence -------------------------------------------
obj = load("beam_objectivity.json")
if obj and not all(f"{s_}_b{b}" in obj for s_ in ["linear", "bilinear", "exponential", "Hordijk"] for b in [0.625, 1.25, 2.5, 5.0]):
    obj = None                                   # incomplete mesh study: skip figure and table
if obj:
    fig, ax = plt.subplots(2, 1, figsize=(3.45, 3.7))
    shp = ["linear", "bilinear", "exponential", "Hordijk"]
    for s in shp:
        c, l, m = SC[s]
        h = obj[f"{s}_b0.625"]
        ax[0].plot(h["cmod"], np.array(h["P"]) / 1000, color=c, ls=l, label=SHAPE_LABEL[s])
        h5 = obj[f"{s}_b5.0"]
        ax[0].plot(h5["cmod"], np.array(h5["P"]) / 1000, color=c, ls=l, lw=0.7, alpha=0.6)
        bs = [0.625, 1.25, 2.5, 5.0]
        P = [max(obj[f"{s}_b{b}"]["P"]) for b in bs]
        Pinf = 2 * P[0] - P[1]
        ax[1].plot([2 * b for b in bs], np.array(P) / Pinf, marker=m, color=c, ls=l)
    ax[0].set_xlabel("CMOD [mm]"); ax[0].set_ylabel("$P$ [kN]"); ax[0].set_xlim(0, 0.3); ax[0].legend(fontsize=6.5)
    ax[1].set_xlabel("band width $h=2b$ [mm]"); ax[1].set_ylabel(r"$P_{max}/P_{max}^{h\to 0}$")
    for a, t in zip(ax, "ab"):
        a.set_title(f"({t})", loc="left", fontsize=8)
    save(fig, "fig7_beam_mesh")

# ---------------- Fig 8: Hoover-Bazant experiments -----------------------------------------
from hoover_data import load as load_hoover
hv, hv_refine = load_hoover() if glob.glob(os.path.join(OUT, "hoover_[01].json")) else ([], [])
EXP = None
if hv:
    E_, ft, GF = 41240.0, 3.92, 0.070
    lch = E_ * GF / ft ** 2
    shp = ["Hoover", "linear", "bilinear", "exponential", "Hordijk"]
    alphas = [0.3, 0.15, 0.075, 0.025, 0.0]
    EXP = {"shapes": {}}
    def phi_interp(s, a, Dq):
        rows = sorted([r for r in hv if r["shape"] == s and r["alpha"] == a], key=lambda r: r["D"])
        x = np.log([r["D"] / lch for r in rows]); y = [r["sN"] / ft for r in rows]
        return np.interp(np.log(Dq / lch), x, y, left=np.nan, right=np.nan), x, y
    for s in shp:
        rows = [r for r in hv if r["shape"] == s]
        if len(rows) < 18:
            continue
        e0 = np.array([r["err"] for r in rows])
        # one-parameter refit of f_t (c f_t), exact by dimensional analysis: sigma_N = c f_t Phi(D c^2 / l_ch)
        def obj_c(c):
            errs = []
            for r in rows:
                rr = sorted([q for q in hv if q["shape"] == s and q["alpha"] == r["alpha"]], key=lambda q: q["D"])
                x = np.log([q["D"] for q in rr]); y = [q["sN"] / ft for q in rr]
                xq = np.log(r["D"] * c ** 2)
                yq = np.interp(xq, x, y) if x[0] <= xq <= x[-1] else \
                    (y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (xq - x[0]) if xq < x[0] else
                     y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (xq - x[-1]))
                errs.append(np.log(c * ft * yq / r["test"]))
            return np.array(errs)
        opt = minimize_scalar(lambda c: np.sum(obj_c(c) ** 2), bounds=(0.8, 1.4), method="bounded")
        e1 = np.exp(obj_c(opt.x)) - 1
        EXP["shapes"][s] = dict(zeta=hl.shape_zeta(s), rms0=float(np.sqrt(np.mean(e0 ** 2))), mean0=float(np.mean(e0)),
                                c=float(opt.x), rms1=float(np.sqrt(np.mean(e1 ** 2))), max1=float(np.max(np.abs(e1))),
                                notched_rms1=float(np.sqrt(np.mean([e for e, r in zip(e1, rows) if r["alpha"] > 0] ** np.array(2.0)))),
                                errs1={f"{r['D']}_{r['alpha']}": float(e) for e, r in zip(e1, rows)})
    json.dump(EXP, open(os.path.join(OUT, "hoover_summary.json"), "w"), indent=1)
    F2 = json.load(open(os.path.join(OUT, "hoover_fit2.json")))
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.2))
    for j, a in enumerate([0.3, 0.075, 0.0]):
        tests = sorted([(r["D"], r["test"]) for r in hv if r["shape"] == "Hoover" and r["alpha"] == a])
        ax[0].plot([t[0] for t in tests], [t[1] for t in tests], ls="none", marker=["o", "s", "^"][j], color=INK,
                   mfc="white", ms=5, label=fr"tests, $\alpha={a:g}$")
        for s_ in ["linear", "Hoover", "Hordijk"]:
            cc, l, m = SC[s_]
            rows = sorted([r for r in hv if r["shape"] == s_ and r["alpha"] == a], key=lambda r: r["D"])
            ax[0].plot([r["D"] for r in rows], [r["sN"] for r in rows], color=cc, ls=l, lw=1.1)
    ax[0].set_xscale("log"); ax[0].set_xlabel("$D$ [mm]"); ax[0].set_ylabel(r"$\sigma_N$ [MPa]")
    ax[0].set_xticks([40, 93, 215, 500]); ax[0].set_xticklabels(["40", "93", "215", "500"])
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    test_handles = ax[0].get_legend_handles_labels()[0]
    ax[0].set_title("(a) published $f_t$, $G_F$; no refit", loc="left", fontsize=8.5)
    for s_ in shp:
        cc, l, m = SC[s_]; e = EXP["shapes"][s_]; f2 = F2[s_]["notched"]
        ax[1].plot([e["zeta"]], [-100 * e["mean0"]], marker=m, color=cc, ls="none", ms=6, mfc="white")
        ax[1].plot([e["zeta"]], [100 * f2["rms"]], marker=m, color=cc, ls="none", ms=6)
        ax[2].plot([e["zeta"]], [f2["GF"]], marker=m, color=cc, ls="none", ms=6, mfc="white")
        ax[2].plot([e["zeta"]], [f2["Gf"]], marker=m, color=cc, ls="none", ms=6)
    ax[1].set_xlabel(r"$\zeta$"); ax[1].set_ylabel("error vs tests [%]"); ax[1].set_ylim(bottom=0)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=SC[s_][0], ls=SC[s_][1], marker=SC[s_][2], ms=5, label=SHAPE_LABEL[s_])
                        for s_ in shp] + test_handles, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    ax[1].set_title("(b) accuracy", loc="left", fontsize=8.5)
    ax[2].set_xlabel(r"$\zeta$"); ax[2].set_ylabel("fitted energy [N/m]")
    ax[2].set_title("(c) what the peaks fix", loc="left", fontsize=8.5); ax[2].set_ylim(30, 125)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(FIG, "fig8_hoover.pdf")); fig.savefig(os.path.join(FIG, "fig8_hoover.png")); plt.close(fig)

# ---------------- Fig 9: Gregoire et al. complete curves --------------------------------------
GF_FIT = load("greg_fit.json")
if GF_FIT:
    import greg_fit as gfit
    Tg, Rg = gfit.load_tests(), gfit.load_runs()
    Eg = GF_FIT["E_fit"]
    shp_g = list(GF_FIT["shapes"])
    best_g = min(shp_g, key=lambda s_: GF_FIT["shapes"][s_]["curvefit"]["curve_rms"])
    fig, ax = plt.subplots(2, 2, figsize=(7.4, 5.6))
    ax = ax.ravel()
    for j, a in enumerate([0.5, 0.2, 0.0]):
        for D in gfit.DEPTHS:
            t = Tg[(a, D)]
            ax[j].plot(t["c"], t["P"] / 1000, color=INK, lw=1.0)
            for s_, ls_, lw_ in ([best_g, "--", 1.4], ["linear", ":", 1.4]) if a > 0 else ([best_g, "--", 1.4],):
                cf = GF_FIT["shapes"][s_]["curvefit"]
                cm, Pm = gfit.Phi(Rg, a, s_).curve(D, Eg, cf["ft"], cf["GF"])
                if cm is not None:
                    m = cm <= 0.5
                    ax[j].plot(cm[m], Pm[m] / 1000, color=SC[s_][0], ls=ls_, lw=lw_)
        ax[j].set_xlim(0, 0.5); ax[j].set_ylim(bottom=0)
        ax[j].set_xlabel("CMOD [mm]"); ax[j].set_ylabel("$P$ [kN]")
        ttl = {0.5: "(a) $a_0/D=0.5$ (fitted)", 0.2: "(b) $a_0/D=0.2$ (fitted)", 0.0: "(c) unnotched (predicted)"}[a]
        ax[j].set_title(ttl, loc="left", fontsize=8)
    from matplotlib.lines import Line2D
    ax[0].legend(handles=[Line2D([], [], color=INK, lw=1.0, label="tests, $D$ = 50, 100, 200, 400 mm"),
                          Line2D([], [], color=SC[best_g][0], ls="--", lw=1.4, label=SHAPE_LABEL[best_g] + ", curve fit"),
                          Line2D([], [], color=SC["linear"][0], ls=":", lw=1.4, label="linear, curve fit")],
                 fontsize=6.5, loc="upper right")
    for s_ in shp_g:
        v = GF_FIT["shapes"][s_]; c_, l_, m_ = SC[s_]
        ax[3].plot([v["zeta"]], [100 * v["curvefit"]["curve_rms"]], marker=m_, color=c_, ls="none", ms=6)
        ax[3].plot([v["zeta"]], [100 * v["peakfit"]["curve_rms"]], marker=m_, color=c_, ls="none", ms=6, mfc="white")
    ax[3].set_xlabel(r"$\zeta$"); ax[3].set_ylabel("curve error, notched beams [%]"); ax[3].set_ylim(bottom=0)
    ax[3].set_title("(d) error of the complete curves", loc="left", fontsize=8)
    fig.legend(handles=[Line2D([], [], color=SC[s_][0], marker=SC[s_][2], ls="none", ms=5, label=SHAPE_LABEL[s_])
                        for s_ in shp_g], loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(FIG, "fig9_gregoire.pdf")); fig.savefig(os.path.join(FIG, "fig9_gregoire.png")); plt.close(fig)
    with open(os.path.join(TAB, "greg_table.tex"), "w") as f:
        for s_ in shp_g:
            v = GF_FIT["shapes"][s_]; pf, cf = v["peakfit"], v["curvefit"]
            un = [abs(u["peak_err"]) for u in v["unnotched_prediction"].values()]
            f.write(f"{SHAPE_LABEL[s_]} & {v['zeta']:.3f} & {pf['ft']:.2f} & {1000*pf['GF']:.0f} & {1000*pf['Gf']:.0f} & "
                    f"{100*pf['rms_peak']:.1f} & {100*pf['curve_rms']:.1f} & {cf['ft']:.2f} & {1000*cf['GF']:.0f} & "
                    f"{100*cf['curve_rms']:.1f} & {100*cf['rms_peak']:.1f} & {100*np.sqrt(np.mean(np.square(un))):.0f} \\\\\n")
RBJ = load("greg_robust.json")
if RBJ:
    with open(os.path.join(TAB, "robust_table.tex"), "w") as f:
        for name, v in RBJ.items():
            r = v["fits"]
            nm = name.replace("a0/D", "$a_0/D$").replace("%", "\\%").replace("E -", "$E$ $-$").replace("E +", "$E$ $+$")
            f.write(nm + " & " + " & ".join(f"{100*r[s_]['rms']:.1f}" for s_ in ["linear", "Hoover", "bilinear", "exponential", "Hordijk"])
                    + f" & {v['margin']:.2f} & {1000*v['GF_nl_min']:.0f}--{1000*v['GF_nl_max']:.0f} \\\\\n")
MZ = load("measured_zeta.json")
if MZ:
    with open(os.path.join(TAB, "measzeta_table.tex"), "w") as f:
        for r in MZ:
            src = r["cite"]
            lc = f"{r['lch']:.0f}" if "lch" in r else "--"
            Lc = f"{r['Lc']:.0f}" if "Lc" in r else "--"
            f.write(f"{src} & {r['kind']} & {r['zeta']:.2f} & {lc} & {Lc} \\\\\n")

# ---------------- tables --------------------------------------------------------------------
with open(os.path.join(TAB, "zeta_table.tex"), "w") as f:
    for s in ["linear", "Hoover", "Gaussian", "bilinear", "exponential", "Hordijk"]:
        z = hl.shape_zeta(s)
        gg = f"{2*z:.3f}" if s != "Gaussian" else "--"        # G_F/G_f = 2 zeta when the steepest slope is at the peak
        f.write(f"{SHAPE_LABEL[s]} & {z:.4f} & {1/z:.3f} & {1 - 1/(2*z):+.3f} & {gg} \\\\\n")
with open(os.path.join(TAB, "weibull_table.tex"), "w") as f:
    for r in th["weibull_table"]:
        f.write(f"{r['m']:g} & {r['Sp']:.4f} & {r['Egpre_sp2']:.4f} & {r['hmax_ratio']:.4f} & {r['zeta']:.4f} \\\\\n")
if bar:
    with open(os.path.join(TAB, "bar_table.tex"), "w") as f:
        for s in ["linear", "bilinear", "Gaussian", "exponential", "Hordijk"]:
            for v in "AB":
                rr = [r for r in bar["Lc"] if r["shape"] == s and r["variant"] == v]
                cells = " & ".join(f"{r['Lc_fe']:.4f}" for r in rr)
                f.write(f"{SHAPE_LABEL[s]} & {v} & {cells} & {max(r['relerr'] for r in rr):.1e} \\\\\n")
if ten:
    with open(os.path.join(TAB, "tension_table.tex"), "w") as f:
        for s in ["linear", "bilinear", "exponential", "Hordijk"]:
            vals = [next(r for r in ten["Lc"] if r["config"] == cf and r["shape"] == s)
                    for cf in ["unnotched, nu=0", "unnotched, nu=0.18", "DENT a=W/10, nu=0.18"]]
            f.write(f"{SHAPE_LABEL[s]} & {hl.shape_zeta(s):.3f} & " +
                    " & ".join(f"{v['Lc']:.1f} & {v['Lc_over_theory']:.4f}" for v in vals) + " \\\\\n")
if obj:
    rich, coarse = [], []
    for s_ in ["linear", "bilinear", "exponential", "Hordijk"]:
        P = [max(obj[f"{s_}_b{b}"]["P"]) for b in [0.625, 1.25, 2.5, 5.0]]
        r1, r2 = 2 * P[0] - P[1], 2 * P[1] - P[2]
        rich.append(abs(r1 - r2) / r1); coarse.append(P[3] / r1 - 1)
    with open(os.path.join(TAB, "beam_numbers.tex"), "w") as f:
        f.write(f"\\newcommand{{\\BEAMRICH}}{{{100*max(rich):.1f}\\%}}\n")
        f.write(f"\\newcommand{{\\BEAMCOARSE}}{{{100*min(coarse):.0f}--{100*max(coarse):.0f}\\%}}\n")
    with open(os.path.join(TAB, "beam_table.tex"), "w") as f:
        for s in ["linear", "bilinear", "exponential", "Hordijk"]:
            P = [max(obj[f"{s}_b{b}"]["P"]) for b in [0.625, 1.25, 2.5, 5.0]]
            f.write(f"{SHAPE_LABEL[s]} & " + " & ".join(f"{p:.0f}" for p in P) +
                    f" & {2*P[0]-P[1]:.0f} & {2*P[1]-P[2]:.0f} \\\\\n")
if EXP:
    F2 = json.load(open(os.path.join(OUT, "hoover_fit2.json")))
    with open(os.path.join(TAB, "hoover_table.tex"), "w") as f:
        for s in ["linear", "Hoover", "bilinear", "exponential", "Hordijk"]:
            e = EXP["shapes"][s]; g = F2[s]["notched"]
            f.write(f"{SHAPE_LABEL[s]} & {e['zeta']:.3f} & {100*e['mean0']:+.1f} & {100*e['rms0']:.1f} & "
                    f"{100*e['rms1']:.1f} & {g['ft']:.2f} & {g['GF']:.0f} & {g['Gf']:.0f} & {100*g['rms']:.1f} \\\\\n")
    with open(os.path.join(TAB, "hoover_full.tex"), "w") as f:
        keys = sorted({(r["D"], r["alpha"]) for r in hv}, key=lambda t: (-t[1], t[0]))
        for (D, a) in keys:
            row = [r for r in hv if r["D"] == D and r["alpha"] == a]
            t = row[0]["test"]
            cells = []
            for s in ["linear", "Hoover", "bilinear", "exponential", "Hordijk"]:
                rr = next((r for r in row if r["shape"] == s), None)
                cells.append(f"{rr['sN']:.2f}" if rr else "--")
            Dlab = "92.8" if D == 93 else str(D)       # the 93 mm series has an actual depth of 92.8 mm
            f.write(f"{a:g} & {Dlab} & {t:.2f} & " + " & ".join(cells) + " \\\\\n")
print("figures and tables written")
