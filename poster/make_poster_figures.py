"""Poster versions of the report figures (run from the repository root after make_figures.py).

Figures are drawn at report size and placed on the poster at about 3x, so 7-8 pt figure text prints at
about 21-24 pt. Originals are re-rendered at 800 dpi; three compact variants fit the 30 cm side panels.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "scripts"))  # make_figures.py lives in scripts/

os.environ["ZT_FIGURES"] = "poster/figures"
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import make_figures as M  # noqa: E402

plt.rcParams["savefig.dpi"] = 800
OUT = Path("poster/figures"); OUT.mkdir(parents=True, exist_ok=True)
M.FIG = OUT


def p_fuzzers():
    """2x2 version of fig19 for a 30 cm panel."""
    f = M.nd[(M.nd.model == "XGBoost") & (M.nd.heldout == "Fuzzers")]
    rec = M.te.loc[f.test_row]; miss = (f.prob < .5).to_numpy()
    groups = [("Fuzzers missed", rec[miss], "#f47230"), ("Fuzzers detected", rec[~miss], "#00b894"),
              ("Normal (test)", M.te[M.te[M.CATEGORY] == "Normal"], "#257de0")]
    fig, axes = plt.subplots(2, 2, figsize=(3.6, 2.85))
    for ax, title, fn in [(axes[0, 0], "sttl = 254", lambda g: (g.sttl == 254).mean()),
                          (axes[0, 1], "Server replied", lambda g: (g.dpkts > 0).mean())]:
        v = [fn(g) for _, g, _ in groups]
        ax.bar(range(3), v, .62, color=[c for *_, c in groups])
        for i, s in enumerate(v):
            ax.text(i, s + .03, f"{100 * s:.0f}%", ha="center", fontsize=6.5)
        ax.set_xticks(range(3), ["Missed", "Detected", "Normal"], fontsize=6.3); ax.set_ylim(0, 1.18)
        ax.set_yticks([0, .5, 1], ["0", "50%", "100%"]); M.ygrid_only(ax); ax.set_title(title, loc="left", fontsize=7.2)
    for ax, feat, title, lt in [(axes[1, 0], "rate", "Packets per second", 1), (axes[1, 1], "dur", "Duration (s)", .01)]:
        for lab, g, c in groups:
            v = np.sort(g[feat].to_numpy()); ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=c, lw=1.3, label=lab)
        ax.set_xscale("symlog", linthresh=lt); ax.set_title(title + " (ECDF)", loc="left", fontsize=7.2); ax.set_ylim(0, 1)
    fig.legend(*axes[1, 1].get_legend_handles_labels(), ncol=3, fontsize=6.2, loc="lower center",
               bbox_to_anchor=(.5, -0.02), handlelength=1.2, columnspacing=.8)
    fig.tight_layout(rect=(0, .06, 1, 1), h_pad=.6)
    M.save(fig, "p_fuzzers_2x2")


def p_threshold_roc():
    y = M.te[M.TARGET].to_numpy()
    fig, ax = plt.subplots(figsize=(3.6, 2.35))
    for m in M.MODELS:
        p = M.pvec("E1", m, "All", M.te.index)
        fpr, tpr, _ = M.roc_curve(y, p)
        ax.plot(fpr, tpr, color=M.COL[m], lw=1.4, label=M.SHORT[m])
        for rule, mk in [("default_0.5", "o"), ("val_FPR_1pct", "s")]:
            r = M.th[(M.th.model == m) & (M.th.heldout == "All") & (M.th.rule == rule)].iloc[0]
            ax.scatter(r.test_fpr, r.test_recall, marker=mk, s=26, color=M.COL[m], edgecolor=M.INK, lw=.5, zorder=4)
    ax.scatter([], [], marker="o", s=26, color="white", edgecolor=M.INK, lw=.6, label="t = 0.5")
    ax.scatter([], [], marker="s", s=26, color="white", edgecolor=M.INK, lw=.6, label="val. FPR ≤ 1%")
    ax.set_xscale("log"); ax.set_xlim(1e-3, 1); ax.set_ylim(.5, 1.005)
    ax.set_xlabel("False-positive rate on normal test flows (log)"); ax.set_ylabel("Attack recall")
    ax.legend(fontsize=6.2, loc="lower right", ncol=2)
    M.save(fig, "p_threshold_roc")


def p_classes():
    cls = M.pd.DataFrame(M.E["classes"]).set_index("class")
    order = list(cls.index); y = np.arange(len(order)); h = .4
    fig, ax = plt.subplots(figsize=(3.6, 2.2))
    ax.barh(y - h / 2, cls.loc[order, "train"], h * .92, color="#257de0", label="Train (175,341)")
    ax.barh(y + h / 2, cls.loc[order, "test"], h * .92, color="#00b894", label="Test (82,332)")
    ax.set_xscale("log"); ax.set_yticks(y, [M.CAT_LABEL.get(c, c) for c in order], fontsize=6.6); ax.invert_yaxis()
    ax.set_xlabel("Records (log scale)"); ax.grid(axis="y", visible=False); ax.legend(loc="lower right", fontsize=6.3)
    M.save(fig, "p_class_balance")


if __name__ == "__main__":
    for fn in [M.fig_workflow, M.fig_sttl, M.fig_e2_recall, M.fig_nn, M.fig_duplicates]:
        fn()
    p_fuzzers(); p_threshold_roc(); p_classes()
