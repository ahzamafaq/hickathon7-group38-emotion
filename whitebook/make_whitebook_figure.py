"""White Book figure for group38.

Re-plots the full-data slope tables for a broad audience; it computes nothing new.
Inputs (../figures/data/): F1_full_slopes.json (M0 raw and M4 slopes), F7_spec_curve_summary.json ("_t0t1" columns:
the specifications with the two Task 2 scores T0 and T1 only).
Output: whitebook/fig_wb_group38.svg (+ .png preview).
Run: python whitebook/make_whitebook_figure.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "figures" / "data"
ORDER = ["uk_commons", "assemblee", "us_congress", "senat"]
LABEL = {"assemblee": "Assemblée (France)", "senat": "Sénat (France)", "uk_commons": "Commons (UK)",
         "us_congress": "Congress (US)"}
COLOR = {"assemblee": "#0072B2", "senat": "#009E73", "uk_commons": "#D55E00", "us_congress": "#CC79A7"}


def rows(name):
    """Return the 'rows' list of one figures/data JSON table."""
    return json.loads((DATA / name).read_text())["rows"]


def main():
    """Raw vs controlled arousal slope per parliament, with the share of robust specifications."""
    plt.rcParams.update({"font.size": 7.4, "font.family": "DejaVu Sans", "svg.fonttype": "path", "axes.linewidth": 0.6})
    sl = {(r["source"], r["model"][:2]): r for r in rows("F1_full_slopes.json")
          if r["version"] == "T0" and r["outcome"] == "A" and r["window"] == "full span"}
    spec = {r["source"]: r for r in rows("F7_spec_curve_summary.json") if r["outcome"] == "A"}
    fig, ax = plt.subplots(figsize=(6.9, 1.75))
    for i, s in enumerate(ORDER):
        raw, adj = sl[(s, "M0")], sl[(s, "M4")]
        ax.barh(i - 0.19, raw["slope_sd"], height=0.34, color="white", edgecolor=COLOR[s], hatch="////", lw=0.8)
        ax.barh(i + 0.19, adj["slope_sd"], height=0.34, color=COLOR[s], edgecolor="black", lw=0.5)
        ax.errorbar(adj["slope_sd"], i + 0.19, xerr=[[adj["slope_sd"] - adj["sd_lo"]], [adj["sd_hi"] - adj["slope_sd"]]],
                    fmt="none", ecolor="black", elinewidth=0.7, capsize=1.5)
        share, n = spec[s]["share_pos_sig_t0t1"], spec[s]["n_specs_t0t1"]
        pct = int(100 * share + 0.5)  # round half up, as the paper prints it (0.625 -> 63 %)
        ax.text(0.198, i, f"rise clearly above 0 in {pct} % of {n} analyses",
                va="center", fontsize=7, fontweight="bold" if share == 1 else "normal")
    ax.set_yticks(range(len(ORDER)), [LABEL[s] for s in ORDER])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.33)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("change in emotional intensity (arousal), standard deviations per decade")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="white", edgecolor="0.3", hatch="////", label="raw"),
                       Patch(facecolor="0.45", edgecolor="black", label="after length, topic, transcript controls (95 % CI)")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=6.8, frameon=False, borderaxespad=0.1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "fig_wb_group38.svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / "fig_wb_group38.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", HERE / "fig_wb_group38.svg")


if __name__ == "__main__":
    main()
