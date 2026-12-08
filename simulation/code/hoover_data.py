"""Loads the beam results for the Hoover-Bazant comparison and applies the mesh extrapolation:
first-order Richardson from b = D/40 and D/80 (observed order 0.99-1.05 for a0/D >= 0.075, see
hoover_refine.json), and, for the shallow notch a0/D = 0.025, three-mesh extrapolation with the
observed order (about 1.6) from D/40, D/80, D/160."""
import json, glob, os
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def load():
    hv = []
    for f in sorted(glob.glob(os.path.join(OUT, "hoover_[01].json"))):
        hv += json.load(open(f))
    ref = os.path.join(OUT, "hoover_refine.json")
    refine = json.load(open(ref)) if os.path.exists(ref) else []
    for r in refine:
        if r["alpha"] != 0.025:
            continue
        p = np.log2(abs(r["sN40"] - r["sN80"]) / abs(r["sN80"] - r["sN160"]))
        s_inf = r["sN160"] + (r["sN160"] - r["sN80"]) / (2 ** p - 1)
        for q in hv:
            if q["D"] == r["D"] and q["alpha"] == 0.025 and q["shape"] == r["shape"]:
                q["sN"], q["order"] = s_inf, p
                q["err"] = (s_inf - q["test"]) / q["test"]
    return hv, refine
