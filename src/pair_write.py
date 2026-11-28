"""Pair one valence direction with one arousal direction into an upload CSV, at the pinned target scales.

    python src/pair_write.py --v features/valence_ship/V_S.json --a features/arousal_next/A_L.json   # paths in $HK_OUT
    python src/pair_write.py --v en_frame_split --a A_negV            # our family / arousal_next short names

V column = 0.485 + 0.0825 z(u_V), A column = 0.520 + 0.085 z(u_A) (the scales the solver pinned with F1/F2; each probe
JSON records its own mean / sd and probe_solve.py reads them). A .json argument = an external-direction recipe
(the format of valence_ship.py and arousal_next.py); a bare name = our family / group spec (see probe_write.py) or an arousal_next direction.
Writes $HK_OUT/submissions/group38_P<k>_<V>_<A>.csv + .json (template order, 372,812 rows). Nothing is uploaded.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_write as pw  # noqa: E402

HK = pw.OUT_DIR                            # recipe paths are relative to $HK_OUT
ANEXT = "features/arousal_next"
VSHIP = "features/valence_ship"


def spec(x):
    """'A+B+C' (or '-A+B') = a bundle of external directions; a .json path or a short name = one direction."""
    if "+" in x[1:] or (x.startswith("-") and len(x) > 1 and not x[1:].isdigit()):
        parts = [p for p in x.replace("+", " +").replace("-", " -").split()]
        items = []
        for p_ in parts:
            sg = "-" if p_.startswith("-") else ""
            r = spec(p_.lstrip("+-"))
            assert r.startswith("ext:"), f"bundle member {p_} is not an external direction"
            items.append(sg + r[4:])
        return "bundle:" + ",".join(items)
    if x.endswith(".json"):
        return "ext:" + os.path.relpath(os.path.abspath(x) if os.path.exists(x) else os.path.join(HK, x), HK)
    for d in (ANEXT, VSHIP):
        if os.path.exists(os.path.join(HK, d, f"{x}.json")):
            return f"ext:{d}/{x}.json"
    return x


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", required=True); ap.add_argument("--a", required=True); ap.add_argument("--k", type=int)
    ap.add_argument("--vms", default="0.485,0.0825"); ap.add_argument("--ams", default="0.520,0.085")
    ap.add_argument("--out-dir", default=None, help="write somewhere else (tests); default $HK_OUT/submissions")
    ap.add_argument("--prefix", default="P", help="P = probe, B = bundle upload")
    a = ap.parse_args()
    if a.out_dir:
        pw.SUB = a.out_dir
    sys.argv = [sys.argv[0], "--v", spec(a.v), "--a", spec(a.a), "--vms", a.vms, "--ams", a.ams, "--prefix", a.prefix] + (["--k", str(a.k)] if a.k else [])
    pw.main()
