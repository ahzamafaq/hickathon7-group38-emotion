"""Copy the full-data tables from figures/data/ into docs/data/ for the website (group38).

Nothing is recomputed. Files are copied byte for byte, except the specification curve, whose unused columns are
dropped to keep the page light (all 4,536 rows are kept).
Run from anywhere: python docs/build_web_data.py
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "figures" / "data"
DST = ROOT / "docs" / "data"
COPY = [
    "F1_full_year_means.json",          # finding 1: emotion by year, adjusted
    "F1_full_slopes.json",              # finding 1: slope labels (M4, full span)
    "F9_full_assemblee_years.json",     # finding 2: Assemblee raw yearly means, no era terms (T0, T1, T4c x)
    "F2_full_gelbach.json",             # finding 3: how much of the trend is topic / length / coverage / era
    "F7_spec_curve_summary.json",       # finding 4: robustness badges (T0 + T1 columns)
    "F4_full_theme_gaps.json",          # finding 5: theme x parliament gaps
    "F3_full_reaction_quintiles.json",  # finding 6: theatricality
    "F8_llm_style_marker_share.json",   # finding 7: LLM-style language
    "F4_full_theme_year_parliament.json",  # explorer: theme x year x parliament
    "F4_full_theme_slopes.json",        # explorer: within-theme trend badges
]
SPEC_KEEP = ["source", "version", "outcome", "window", "sample", "controls", "slope_sd", "sd_lo", "sd_hi"]


def main():
    """Copy the tables, write the trimmed spec curve, remove stale files, print sizes."""
    DST.mkdir(parents=True, exist_ok=True)
    for name in COPY:
        shutil.copyfile(SRC / name, DST / name)
    spec = json.loads((SRC / "F7_spec_curve.json").read_text())
    spec["rows"] = [{k: r[k] for k in SPEC_KEEP} for r in spec["rows"]]
    spec["name"] = "F7_spec_curve_web"
    spec["note"] = (spec.get("note") or "") + " | web copy: columns trimmed to " + ", ".join(SPEC_KEEP) + "; all rows kept"
    (DST / "F7_spec_curve_web.json").write_text(json.dumps(spec, ensure_ascii=False, separators=(",", ":")))
    for stale in ["demo.json"]:
        (DST / stale).unlink(missing_ok=True)
    total = 0
    for f in sorted(DST.glob("*.json")):
        total += f.stat().st_size
        print(f"{f.stat().st_size:>10,}  {f.name}")
    print(f"{total:>10,}  total")


if __name__ == "__main__":
    main()
