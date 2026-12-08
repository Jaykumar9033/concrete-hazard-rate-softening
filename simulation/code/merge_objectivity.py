"""Merge output/beam_obj_<shape>.json (from objectivity_one.py) into output/beam_objectivity.json."""
import json, os, glob
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
fn = os.path.join(OUT, "beam_objectivity.json")
out = json.load(open(fn)) if os.path.exists(fn) else {}
for p in sorted(glob.glob(os.path.join(OUT, "beam_obj_*.json"))):
    out.update(json.load(open(p)))
json.dump(out, open(fn, "w"))
print("merged keys:", len(out))
