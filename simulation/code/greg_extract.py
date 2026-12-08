"""
greg_extract.py -- mean load-CMOD curves of the beam tests of Gregoire et al. (2013), taken from the vector
graphics of Figs. 4-6 of Grassl et al. (2012), arXiv:1107.2311v2 (the curves labelled "experiments").

The figures are gnuplot vector plots. Each curve is a set of stroked paths with its own dash pattern; the
legend sample gives the pattern of each curve. The axis frame and the tick marks give the calibration
(x: 0-0.5 mm; y: 0-6, 0-14 and 0-35 kN). Experimental curves are the continuous dense polylines of the
pattern; the model curves of the same pattern (markers, error bars, coarse polylines) are excluded.

Run: python3 greg_extract.py   (downloads the arXiv PDF if needed; needs pdftocairo)
Writes data/gregoire2013_curves.csv with columns a0_over_D, D_mm, CMOD_mm, P_kN.
"""
import os, re, subprocess, urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CACHE = os.path.join(HERE, "..", ".cache")
PDF = os.path.join(CACHE, "arXiv_1107.2311v2.pdf")
NS = "{http://www.w3.org/2000/svg}"


def get_pdf():
    os.makedirs(CACHE, exist_ok=True)
    if not os.path.exists(PDF):
        req = urllib.request.Request("https://arxiv.org/pdf/1107.2311v2", headers={"User-Agent": "Mozilla/5.0"})
        open(PDF, "wb").write(urllib.request.urlopen(req, timeout=60).read())
    return PDF


def svg_paths(page):
    svg = os.path.join(CACHE, f"p{page}.svg")
    subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), get_pdf(), svg], check=True,
                   capture_output=True)
    recs = []

    def walk(el, style):
        st = dict(style)
        for k in ["stroke", "stroke-width", "stroke-dasharray"]:
            if el.get(k) is not None:
                st[k] = el.get(k)
        if el.get("style"):
            for kv in el.get("style").split(";"):
                if ":" in kv:
                    a, b = kv.split(":", 1); st[a.strip()] = b.strip()
        if el.tag == NS + "path" and el.get("d") and st.get("stroke", "none") != "none":
            recs.append((st.get("stroke-dasharray"), st.get("stroke-width"), el.get("transform", ""), el.get("d")))
        for ch in el:
            if ch.tag != NS + "defs":
                walk(ch, st)
    walk(ET.parse(svg).getroot(), {})
    return recs


def subpaths(d):
    out = []
    for sp in re.split(r"(?=M )", d.strip()):
        nums = re.findall(r"[-\d.]+", sp)
        if len(nums) >= 2:
            out.append(np.array(list(map(float, nums))).reshape(-1, 2))
    return out


def extract(recs, tkey, ymax):
    mine = [r for r in recs if tkey in r[2]]
    frame = [subpaths(d)[0] for (da, w, tr, d) in mine if w == "5" and " Z" in d][0]
    x0, x1, y0, y1 = frame[:, 0].min(), frame[:, 0].max(), frame[:, 1].min(), frame[:, 1].max()
    legend = sorted({(float(m.group(1)), da) for (da, w, tr, d) in mine
                     for m in re.finditer(r"M 3058\.5\d* ([\d.]+) L 3329\.99\d* [\d.]+", d)}, reverse=True)
    styles = {D: legend[2 * i + 1][1] for i, D in enumerate([50, 100, 200, 400])}   # model, experiment, ...
    out = {}
    for D, dash in styles.items():
        allS = [a for (da, w, tr, d) in mine if da == dash and w == "2.5" for a in subpaths(d)
                if len(a) >= 2 and not (a[:, 0].min() > 3000 and a[:, 1].min() > 1500)]   # drop legend sample
        core = {i for i, a in enumerate(allS) if len(a) >= 10 and np.median(np.hypot(*np.diff(a, axis=0).T)) < 3}
        changed = True
        while changed:            # add pieces that continue the dense experimental polyline
            changed = False
            ends = [allS[i][-1] for i in core]; starts = [allS[i][0] for i in core]
            for i, a in enumerate(allS):
                if i not in core and (any(np.allclose(a[0], e, atol=1e-3) for e in ends) or
                                      any(np.allclose(a[-1], s, atol=1e-3) for s in starts)):
                    core.add(i); changed = True
        pts = np.vstack(sorted([allS[i] for i in core], key=lambda a: a[0, 0]))
        pts = pts[np.r_[True, np.any(np.abs(np.diff(pts, axis=0)) > 1e-6, axis=1)]]
        out[D] = ((pts[:, 0] - x0) / (x1 - x0) * 0.5, (pts[:, 1] - y0) / (y1 - y0) * ymax)
    return out


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    r16, r17 = svg_paths(16), svg_paths(17)
    figs = {0.5: extract(r16, "344.195346", 6.0), 0.2: extract(r16, "669.096188", 14.0),
            0.0: extract(r17, "327.273927", 35.0)}
    with open(os.path.join(DATA, "gregoire2013_curves.csv"), "w") as f:
        f.write("# Mean load-CMOD curves of Gregoire et al. (2013), doi:10.1002/nag.2180, extracted from the vector\n"
                "# graphics of Figs. 4-6 of Grassl et al. (2012), arXiv:1107.2311v2, by code/greg_extract.py.\n"
                "# CMOD: notch-mouth opening (notched); opening over a gauge of length D at the bottom face (a0/D = 0).\n")
        f.write("a0_over_D,D_mm,CMOD_mm,P_kN\n")
        for a, fig in figs.items():
            for D, (c, P) in fig.items():
                for ci, Pi in zip(c, P):
                    f.write(f"{a:g},{D},{ci:.6f},{Pi:.5f}\n")
                print(f"a0/D={a:g} D={D:3d} mm: {len(c)} points, CMOD to {c.max():.3f} mm, Pmax = {P.max():.3f} kN "
                      f"at CMOD = {c[np.argmax(P)]:.4f} mm")
