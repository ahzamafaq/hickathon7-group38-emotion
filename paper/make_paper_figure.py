"""Paper figure for group38.

Re-plots the full-data Task 2 tables at paper size; it computes nothing new.
Inputs (in ../figures/data/): F1_full_year_means.json, F1_full_slopes.json, F7_spec_curve_summary.json
(panel b reads the "_t0t1" columns: the two Task 2 scores T0 and T1 only).
Output: paper/fig1_group38.svg (vector) and .png (preview).
Run: python paper/make_paper_figure.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "figures" / "data"

ORDER = ["assemblee", "senat", "uk_commons", "us_congress", "italy"]
LABEL = {"assemblee": "Assemblée (FR)", "senat": "Sénat (FR)", "uk_commons": "Commons (UK)",
         "us_congress": "Congress (US)", "italy": "Italy (IT)*"}
# Same colours as the figures/ PNGs and the website; line style + marker keep it readable in black and white.
STYLE = {"assemblee": ("#0072B2", "-", "o"), "senat": ("#009E73", "--", "s"),
         "uk_commons": ("#D55E00", ":", "D"), "us_congress": ("#CC79A7", "-.", "^"),
         "italy": ("#8C6D1F", (0, (6, 2)), "x")}
M4 = "M4 +length+topic+coverage+format era"


def rows(name):
    """Return the 'rows' list of one figures/data JSON table."""
    return json.loads((DATA / name).read_text())["rows"]


def main():
    """Draw panel (a) adjusted arousal by year and panel (b) specification-curve shares (T0 + T1 basis)."""
    plt.rcParams.update({"font.size": 6.6, "font.family": "DejaVu Sans", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "svg.fonttype": "path"})
    means = [r for r in rows("F1_full_year_means.json") if r["version"] == "T0" and r["outcome"] == "A"]
    slopes = {r["source"]: r for r in rows("F1_full_slopes.json")
              if r["version"] == "T0" and r["outcome"] == "A" and r["window"] == "full span" and r["model"] == M4}
    spec = {(r["source"], r["outcome"]): r for r in rows("F7_spec_curve_summary.json")}

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.08, 2.34), gridspec_kw={"width_ratios": [1.55, 1]})
    # (a) arousal by year, adjusted for length, topic, coverage and format era (z on own parliament's scale)
    for s in ORDER:
        col, ls, mk = STYLE[s]
        pts = sorted((r["year"], r["z_adj"]) for r in means if r["source"] == s and r["n"] >= 200)
        sl = slopes[s]
        lab = f"{LABEL[s]}  {sl['slope_sd']:+.3f} [{sl['sd_lo']:+.3f}, {sl['sd_hi']:+.3f}]"
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, lw=1.3 if s != "italy" else 0.9,
                marker=mk, ms=2.2, alpha=1.0 if s != "italy" else 0.55, label=lab)
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_ylabel("arousal, SD of own parliament")
    ax.set_xlim(1987.5, 2026.5)
    ax.set_title("(a) Arousal (T0) by year after length, topic, coverage, format-era controls", fontsize=6.6, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=5.4, frameon=False, handlelength=2.6,
              columnspacing=1.0, labelspacing=0.2, title="slope in SD per decade [95 % CI, clustered by year]", title_fontsize=5.4)
    ax.grid(axis="y", lw=0.3, color="0.85")
    ax.spines[["top", "right"]].set_visible(False)

    # (b) share of specifications whose 95 % CI is above 0 / below 0, arousal and valence
    ylab, y = [], 0.0
    for s in ORDER:
        for out, name in (("A", "arousal"), ("V", "valence")):
            r = spec[(s, out)]
            pos, neg = 100 * r["share_pos_sig_t0t1"], 100 * r["share_neg_sig_t0t1"]
            bx.barh(y, pos, color="0.15", height=0.72)
            bx.barh(y, 100 - pos - neg, left=pos, color="0.82", height=0.72)
            bx.barh(y, neg, left=100 - neg, color="white", edgecolor="0.15", hatch="//////", lw=0.4, height=0.72)
            bx.text(101.5, y, f"{r['n_specs_t0t1']}", va="center", fontsize=5.3, color="0.3")
            # Commons valence: the whole rise is after 2010 (F9 sensitivity checks), flagged in the label
            ylab.append((y, f"{LABEL[s]} {name}" + (" (post-2010)" if (s, out) == ("uk_commons", "V") else "")))
            y += 0.85
        y += 0.45
    bx.set_yticks([t for t, _ in ylab], [lab for _, lab in ylab], fontsize=5.5)
    bx.invert_yaxis()
    bx.set_xlim(0, 100)
    bx.set_xlabel("% of specifications (n at right)")
    bx.set_title("(b) Robustness: specifications with T0 and T1, by CI sign", fontsize=6.6, loc="right")
    from matplotlib.patches import Patch
    bx.legend(handles=[Patch(color="0.15", label="CI > 0"), Patch(color="0.82", label="CI includes 0"),
                       Patch(facecolor="white", edgecolor="0.15", hatch="//////", lw=0.4, label="CI < 0")],
              loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=3, fontsize=5.4, frameon=False)
    bx.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(HERE / "fig1_group38.svg")
    fig.savefig(HERE / "fig1_group38.png", dpi=220)
    print("wrote", HERE / "fig1_group38.svg")


if __name__ == "__main__":
    main()
