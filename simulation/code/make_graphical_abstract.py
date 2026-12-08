"""
make_graphical_abstract.py -- graphical abstract (13 x 5 cm, 300 dpi PNG and PDF) for the IJSS submission.
(a) five softening shapes and their shape factor zeta; (b) critical bar length L_c = l_ch / zeta;
(c) measured load-CMOD curves of Gregoire et al. (2013), D = 400 mm, a0/D = 0.5, with the curve fits of the
best nonlinear shape and of linear softening. Writes ../submission/graphical_abstract.{png,pdf}.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hazardlaws as hl
import greg_fit as gf

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SUB = os.path.join(ROOT, "submission"); os.makedirs(SUB, exist_ok=True)
plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
COL = {"linear": "#2a6fdb", "Hoover": "#e07b00", "bilinear": "#1b9e77", "exponential": "#7b3294", "Hordijk": "#444444"}
LAB = {"linear": "linear", "Hoover": "Hoover-Bažant", "bilinear": "Petersson", "exponential": "exponential", "Hordijk": "Hordijk"}

fig, ax = plt.subplots(1, 3, figsize=(13 / 2.54, 5 / 2.54))
xi = np.linspace(0, 5, 2001)
for s in COL:
    q = hl.SHAPES[s]["q"](xi)
    ax[0].plot(xi, q, color=COL[s], lw=1.1, label=f"{LAB[s]}, $\\zeta$={hl.shape_zeta(s):.2f}")
ax[0].set_xlim(0, 4); ax[0].set_ylim(0, 1.05)
ax[0].set_xlabel(r"$w f_t/G_F$"); ax[0].set_ylabel(r"$\sigma/f_t$")
ax[0].legend(fontsize=4.8, frameon=False, loc="upper right")
ax[0].set_title(r"$\zeta = G_F\,\max|\sigma'|/f_t^2$", fontsize=7)

z = np.linspace(0.5, 1.5, 100)
ax[1].plot(z, 1 / z, color="k", lw=1.2)
for s in COL:
    ax[1].plot([hl.shape_zeta(s)], [1 / hl.shape_zeta(s)], "o", color=COL[s], ms=3.5)
ax[1].axvspan(0.71, 1.36, color="0.85", zorder=0)
ax[1].text(1.03, 1.75, "measured\nconcretes", fontsize=5.5, ha="center")
ax[1].set_xlabel(r"$\zeta$"); ax[1].set_ylabel(r"snap-back length $L_c/l_{ch}$")
ax[1].set_ylim(0, 2.1)
ax[1].set_title(r"$L_c = l_{ch}/\zeta$, $\zeta\geq 1/2$", fontsize=7)

g = json.load(open(os.path.join(gf.OUT, "greg_fit.json")))
T, R = gf.load_tests(), gf.load_runs()
t = T[(0.5, 400)]
ax[2].plot(t["c"], t["P"] / 1000, color="k", lw=1.2, label="test, D = 400 mm")
best = min([s for s in g["shapes"] if s != "linear"], key=lambda s: g["shapes"][s]["curvefit"]["curve_rms"])
for s, ls in ((best, "--"), ("linear", ":")):
    cf = g["shapes"][s]["curvefit"]
    cm, Pm = gf.Phi(R, 0.5, s).curve(400, g["E_fit"], cf["ft"], cf["GF"])
    m = cm <= 0.5
    ax[2].plot(cm[m], Pm[m] / 1000, color=COL[s], ls=ls, lw=1.3, label=f"{LAB[s]}, fit")
ax[2].set_xlim(0, 0.5); ax[2].set_ylim(0, 6)
ax[2].set_xlabel("CMOD [mm]"); ax[2].set_ylabel("P [kN]")
ax[2].legend(fontsize=5, frameon=False)
ax[2].set_title("full curves: linear rejected", fontsize=7)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(SUB, "graphical_abstract.png"), dpi=300)
fig.savefig(os.path.join(SUB, "graphical_abstract.pdf"))
print("graphical abstract written")
