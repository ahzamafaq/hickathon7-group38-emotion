"""Check the notebook's push-2 x0 functions against src/push2_ext.py on the 10,000-row sample.

    cd notebooks && python ../analysis/push2/f4_nb_x0_check.py [push2 params dir] [src dir]

Runs the notebook source (hickathon7_group38.py, FULL_RUN = False) up to the F method cell, then scores the sample
with every push-2 x0 function of the notebook and with the matching push2_ext function, and prints max |difference|.
Default params: ../../shared/artifacts/push2/params; default src: ../src (the push2_ext of this checkout).
"""
import sys
import time
import types
from pathlib import Path

HERE = Path.cwd()
P2 = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "shared/artifacts/push2/params"
SRC = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "src"
code = (HERE / "hickathon7_group38.py").read_text()
code = code[:code.index('METHODS["F"] = Method(')]
ns = {"__name__": "nbcheck"}
sys.modules["IPython.display"] = types.SimpleNamespace(display=lambda *a, **k: None)
t = time.time()
exec(compile(code, "hickathon7_group38.py", "exec"), ns)
print(f"notebook source run to the F cell in {time.time() - t:.0f} s")

import json  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(SRC))
import final_model as fm  # noqa: E402
sys.modules.setdefault("final_model", fm)
import push2_ext as p2  # noqa: E402

df = ns["data"]
fr = df["source"].isin(ns["FR_SOURCES"]).to_numpy()
pl_spec = json.loads((ns["FINAL_DIR"] / "perlang_spec.json").read_text())
inp = ns["FInputs"](fr, ns["known_shapes"](df, fr, ns["score_t4c"](df, ns["params"]["T4c"]), pl_spec), {})
raw = fm.read_raw(str(ns["DEV_CSV"])).set_index("id").loc[df["id"].to_numpy()].reset_index()
PAIRS = {"sit_V": "sitting_V", "sit_A": "sitting_A", "stu_A": "student_A_skel", "stu2_V": "student_V_full",
         "stu2_A": "student_A_full", "V_shrink": "cue_V_shrink", "A_conflict": "cue_A_conflict", "A_proc": "cue_A_proc",
         "A_mourn": "cue_A_mourn", "V_verdict": "cue_V_verdict", "V_mourn": "cue_V_mourn", "V_mask": "student_V_mask",
         "A_mask": "student_A_mask", "V_char": "student_V_char"}
for name, fn in PAIRS.items():
    if not hasattr(p2, fn):
        print(f"{name:11s} push2_ext has no {fn} (skipped)")
        continue
    a = np.asarray(ns["EXTERNAL_SCORES"][name](df, P2, inp), float)
    b = np.asarray(getattr(p2, fn)(raw, P2), float)
    print(f"{name:11s} max |notebook - push2_ext| {np.abs(a - b).max():.2e}  (sd {b.std():.3f}, non-zero {np.mean(b != 0):.2f})")
