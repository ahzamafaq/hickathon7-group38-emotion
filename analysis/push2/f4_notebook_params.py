"""Turn a final_model export into the notebook's params/final_features/ (only the files F reads).

    python analysis/push2/f4_notebook_params.py <export dir> <solver json> <notebook params/final_features>

Copies final.json, the "!" models and the x0 subfolders that final.json names; for the push2 subfolder only the
files of the push2_ext functions that final.json uses (the export copies the whole push2 params folder, 100+ MB).
Writes probe_weights.json from the solver JSON and perlang_spec.json from src/params. An unknown push2 function stops
the script: add its files to NEED.
"""
import json
import shutil
import sys
from pathlib import Path

NEED = {
    "sitting_V": ["sitting_V.json"], "sitting_A": ["sitting_A.json"],
    "student_A_skel": ["stu_A_skel_fr.npz", "stu_A_skel_en.npz"],
    "student_V_full": ["stu_V_full_fr.npz", "stu_V_full_en.npz"],
    "student_A_full": ["stu_A_full_fr.npz", "stu_A_full_en.npz"],
    "student_V_mask": ["stu_V_mask_fr.npz", "stu_V_mask_en.npz", "lexmask_hashes.npz"],
    "student_A_mask": ["stu_A_mask_fr.npz", "stu_A_mask_en.npz", "lexmask_hashes.npz"],
    "student_V_char": ["stu_V_char_fr.npz", "stu_V_char_en.npz"],
    **{f"cue_{n}": ["cue_v2.json"] for n in ("V_shrink", "V_verdict", "V_mourn", "A_conflict", "A_proc", "A_mourn")},
}


def main(export: Path, solver_json: Path, dst: Path) -> None:
    P = json.loads((export / "final.json").read_text())
    src_root = Path(__file__).resolve().parents[2] / "src"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in export.iterdir():
        if f.is_file():
            shutil.copy(f, dst / f.name)
    subdirs, push2 = set(), set()
    for t in ("V", "A"):
        for name, ex in P[t]["externals"].items():
            if ex["module"] == "push2_ext":
                if ex["function"] not in NEED:
                    raise SystemExit(f"unknown push2 function {ex['function']} ({name}): add its files to NEED")
                push2.update((ex["params_subdir"], f) for f in NEED[ex["function"]])
            else:
                subdirs.add(ex["params_subdir"])
    for s in sorted(subdirs):
        shutil.copytree(export / s, dst / s)
    for s, f in sorted(push2):
        (dst / s).mkdir(exist_ok=True)
        shutil.copy(export / s / f, dst / s / f)
    shutil.copy(src_root / "params" / "perlang_spec.json", dst / "perlang_spec.json")
    sj = json.loads(solver_json.read_text())
    (dst / "probe_weights.json").write_text(json.dumps(
        {"source_file": solver_json.name, "V": sj["V"]["weights_probe"], "A": sj["A"]["weights_probe"]}, indent=1))
    size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file())
    print(f"wrote {dst} ({size / 2**20:.1f} MB): subfolders {sorted(subdirs)}, push2 files {sorted(f for _, f in push2)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
