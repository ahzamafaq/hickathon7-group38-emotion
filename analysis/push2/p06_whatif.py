"""What-if F4: probe_solve.py with the M1-M3 scores set to low / mid / high scenario values (temporary scores files,
nothing written to shared/submissions). Usage: p06_whatif.py  (needs the M files and their JSONs in shared/submissions)."""
import json, os, subprocess, sys, tempfile
HK = os.environ.get("HK_WORK", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
base = json.load(open(f"{HK}/shared/artifacts/features/probe_scores.json"))
SCEN = json.load(open(f"{HK}/shared/artifacts/push2/scenarios.json"))
for nm, sc in SCEN.items():
    s = dict(base); s.update(sc)
    fd, p = tempfile.mkstemp(suffix=".json"); json.dump(s, open(p, "w"))
    r = subprocess.run([sys.executable, "src/probe_solve.py", "--drop", "LX", "--subs", "../shared/artifacts/features", "--scores", p],
                       cwd=f"{HK}/repo", capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if "CCC 5/10/50/90/95%" in l or l.startswith(("V", "A")) and "out" in l]
    print(f"== {nm}: {sc}"); print("\n".join(lines[-6:]) if lines else r.stdout[-1500:] + r.stderr[-1500:])
    os.remove(p)
