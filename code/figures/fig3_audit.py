"""Redraw Figure 3 (the shortcut audit) from the raw run records.

Reads results/pad_frozen/rev2/audit/runs.jsonl (Table 2) and results/pad_frozen/shortcut_controlled/runs.jsonl
(Table S6) and writes fig3_audit.png next to this script. Values are means over the five folds; error bars are one
standard deviation (pandas default, ddof = 1).
Usage: python fig3_audit.py
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "results" / "pad_frozen"
audit = pd.read_json(RES / "rev2" / "audit" / "runs.jsonl", lines=True)
ctrl = pd.read_json(RES / "shortcut_controlled" / "runs.jsonl", lines=True)

GREY, ORANGE = "#5f5f5f", "#d55e00"
COL = {"nat": GREY, "lbma": ORANGE}
MODELS = [("clin", "Clinical only"), ("concat", "Late concat."), ("film", "FiLM"), ("metablock", "MetaBlock")]
g = audit.groupby(["method", "regime"])
img_only = g.reversed_cancer_auc.mean()[("img", "nat")]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left"})
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
y = np.arange(len(MODELS))[::-1]; off = {"nat": 0.16, "lbma": -0.16}

ax = axs[0, 0]
for r in ["nat", "lbma"]:
    m = np.array([g.flip.mean()[(k, r)] for k, _ in MODELS]); sd = np.array([g.flip.std()[(k, r)] for k, _ in MODELS])
    ax.barh(y + off[r], m, height=0.3, color=COL[r], xerr=sd, error_kw=dict(lw=0.8, capsize=2, ecolor="0.2"))
    for yi, v, e in zip(y + off[r], m, sd):
        ax.text(v + e + 0.03, yi, f"{v:.2f}", va="center", fontsize=7)
ax.set_yticks(y, [n for _, n in MODELS]); ax.set_xlim(0, 1.18); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_ylim(-.5, 3.5)
ax.set_xlabel("Flip rate (detected cancers turned benign)"); ax.set_title("Hiding history flips most cancers")
ax.tick_params(axis="y", length=0)

ax = axs[0, 1]
for r in ["nat", "lbma"]:
    for yi, (k, _) in zip(y + off[r], MODELS):
        a0, a1 = g.natural_cancer_auc.mean()[(k, r)], g.reversed_cancer_auc.mean()[(k, r)]
        ax.annotate("", xy=(a1, yi), xytext=(a0, yi),
                    arrowprops=dict(arrowstyle="-|>", color=COL[r], lw=1.3, shrinkA=3, shrinkB=0, mutation_scale=8))
        ax.plot(a0, yi, "o", mfc="white", mec=COL[r], ms=4.5, mew=1.2)
ax.axvline(0.5, color="0.6", ls=":", lw=0.9); ax.axvline(img_only, color="0.6", ls="--", lw=0.9)
ax.text(0.49, -0.42, "chance", ha="right", va="bottom", fontsize=7, color="0.35")
ax.text(img_only - 0.01, -0.42, "image only", ha="right", va="bottom", fontsize=7, color="0.35")
ax.set_yticks(y, [n for _, n in MODELS]); ax.set_xlim(0, 1); ax.set_ylim(-.5, 4.25)
ax.set_xlabel("Cancer AUC"); ax.set_title("Reversed availability: below chance")
ax.legend([Line2D([], [], ls="", marker="o", mfc="white", mec="0.3", ms=4.5), Line2D([], [], ls="", marker=">", color="0.3", ms=4.5)],
          ["natural test data", "reversed availability"], loc="upper left", ncol=2, fontsize=7, handletextpad=0.3,
          borderaxespad=0.1, columnspacing=1.0)
ax.tick_params(axis="y", length=0)

c = ctrl[ctrl.method == "film"].groupby(["regime", "strength"])
for ax, col, lab, ttl in [(axs[1, 0], "flip", "Flip rate", "Shortcut learned already at s = 0.25"),
                          (axs[1, 1], "indepmask_cancer_auc", "Cancer AUC, history hidden at random", "LBMA holds accuracy as s grows")]:
    for r in ["nat", "lbma"]:
        m = c[col].mean()[r]; sd = c[col].std()[r]
        ax.errorbar(m.index, m.values, yerr=sd.values, color=COL[r], marker="o", ms=4, lw=1.4, capsize=2, elinewidth=0.8)
    ax.set_xlabel("Benign history hidden in training, s"); ax.set_ylabel(lab); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_title(ttl)
axs[1, 0].set_ylim(-0.03, 1.08); axs[1, 1].set_ylim(0.45, 0.92); axs[1, 1].axhline(0.5, color="0.6", ls=":", lw=0.9)
fig.legend([plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
           ["Standard training", "Label-balanced masking (LBMA)"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=8)
fig.tight_layout(w_pad=1.5, h_pad=1.8, rect=(0, 0, 1, 0.95))
for a, l in zip(axs.flat, "abcd"):
    fig.text(0.01 if l in "ac" else 0.5, a.get_position().y1 + 0.03, l, fontsize=10, fontweight="bold", va="bottom")
fig.savefig(HERE / "fig3_audit.png", dpi=400, bbox_inches="tight")
print("saved", HERE / "fig3_audit.png")
