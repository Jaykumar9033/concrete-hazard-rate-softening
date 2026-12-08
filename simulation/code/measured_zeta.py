"""
measured_zeta.py -- shape factor zeta = G_F max|d sigma/dw| / f_t^2 of softening laws measured or calibrated
for real concretes, with the critical length L_c = l_ch/zeta and the largest admissible band h_B = l_ch/zeta.

Sources (values as published):
* Cornelissen, Hordijk and Reinhardt (1986), direct tension, normal-weight (NC) and lightweight (LC) concrete:
  E, f_t, G_F of their Table 1 and text; fitted law
      sigma/f_t = (1 + (c1 w/wc)^3) exp(-c2 w/wc) - (w/wc)(1 + c1^3) exp(-c2)
  with c1 = 3, c2 = 6.93, wc = 160 um (NC) and c1 = 1, c2 = 5.64, wc = 140 um (LC).
* Hoover and Bazant (2014): bilinear law calibrated on the beam tests (E, f_t, G_F, G_f).
* Bazant and Becq-Giraudon (2001): G_F = 2.5 G_f from 238 test series, i.e. zeta = 1.25 by Eq. (zetaGf).
* Petersson (1981): bilinear law fitted to direct tension tests (shape only).
Writes output/measured_zeta.json.
"""
import json, os
import numpy as np
import hazardlaws as hl

LABEL = {"linear": "linear", "Hoover": "Hoover--Ba\\v{z}ant", "bilinear": "Petersson", "exponential": "exponential", "Hordijk": "Hordijk"}

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def cornelissen(c1, c2, wc, ft, GF):
    w = np.linspace(0, wc, 200001)
    q = (1 + (c1 * w / wc) ** 3) * np.exp(-c2 * w / wc) - (w / wc) * (1 + c1 ** 3) * np.exp(-c2)
    area = np.trapezoid(q, w) * ft                   # N/mm, energy of the fitted curve
    slope = np.max(-np.gradient(q, w)) * ft          # MPa/mm
    zeta_measuredGF = GF * slope / ft ** 2           # with the measured G_F
    zeta_curve = area * slope / ft ** 2              # with the area of the fitted curve
    Gf = ft ** 2 / (2 * (-np.gradient(q, w)[0] * ft))
    return dict(zeta=float(zeta_measuredGF), zeta_curve_area=float(zeta_curve), area=float(area), Gf=float(Gf))


rows = []
for name, E, ft, GF, c1, c2, wc in [("Cornelissen et al. (1986), NC", 39270.0, 3.20, 0.100, 3.0, 6.93, 0.160),
                                     ("Cornelissen et al. (1986), LC", 22420.0, 2.43, 0.061, 1.0, 5.64, 0.140)]:
    r = cornelissen(c1, c2, wc, ft, GF)
    lch = E * GF / ft ** 2
    rows.append(dict(source=name, cite="\\citet{Cornelissen1986}, " + name.split(", ")[1], kind="direct tension, fitted curve", E=E, ft=ft, GF=GF, lch=lch,
                     zeta=r["zeta"], zeta_curve_area=r["zeta_curve_area"], Gf=r["Gf"], Lc=lch / r["zeta"]))

E, ft, GF, Gf = 41240.0, 3.92, 0.070, 0.04956
z = hl.shape_zeta("Hoover"); lch = E * GF / ft ** 2
rows.append(dict(source="Hoover and Bazant (2014)", cite="\\citet{HooverBazant2014}", kind="bilinear law calibrated on beam tests", E=E, ft=ft, GF=GF,
                 lch=lch, zeta=z, zeta_from_ratio=GF / (2 * Gf), Gf=Gf, Lc=lch / z))
rows.append(dict(source="Petersson (1981)", cite="\\citet{Petersson1981}", kind="bilinear law fitted to direct tension tests",
                 zeta=hl.shape_zeta("bilinear")))
rows.append(dict(source="Bazant and Becq-Giraudon (2001)", cite="\\citet{BazantBecqGiraudon2001}", kind="$G_F=2.5\\,G_f$ from 238 test series",
                 zeta=2.5 / 2))
for r in rows:
    print(f"{r['source']:38s} zeta={r['zeta']:.3f}" + (f"  l_ch={r['lch']:.0f} mm  L_c={r['Lc']:.0f} mm" if "Lc" in r else ""))
json.dump(rows, open(os.path.join(OUT, "measured_zeta.json"), "w"), indent=1)
