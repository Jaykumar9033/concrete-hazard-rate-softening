"""Mesh study of the notched beam (D = 100 mm) for one shape; writes output/beam_obj_<shape>.json.
Runs stop at 10% of the peak load after the peak (enough for P_max and the softening branch)."""
import json, os, sys, time
import numpy as np
import beam2d as b2
shape = sys.argv[1]
fn = os.path.join(b2.OUT, f"beam_obj_{shape}.json")
out = json.load(open(fn)) if os.path.exists(fn) else {}
t0 = time.time()
for b in (5.0, 2.5, 1.25, 0.625):
    key = f"{shape}_b{b}"
    if key in out:
        continue
    bm = b2.Beam(100.0, b, shape, "B")
    h = bm.run(cmod_max=0.5, n_steps=160, stop_frac=0.10)
    out[key] = h
    json.dump(out, open(fn, "w"))
    print(f"{shape:12s} b={b:5.3f} Pmax={max(h['P']):8.1f} steps={len(h['P'])} maxit={max(h['iters'])} t={time.time()-t0:.0f}s", flush=True)
