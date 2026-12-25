"""Tables + figure for the missingness-shortcut experiments."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats

R = "../../results/pad_frozen"
NAMES = {"img": "Image only", "clin": "Clinical only", "concat": "Late concat", "film": "FiLM", "metablock": "MetaBlock"}
COLS = ["natural_bacc", "complete_bacc", "indepmask_bacc", "natural_cancer_auc", "complete_cancer_auc",
        "indepmask_cancer_auc", "hidden_all_cancer_auc", "flip", "dp_cancer", "dp_benign"]


def pm(s): return f"{s.mean():.3f} ± {s.std():.3f}"


def paired(a, b):
    d = a.values - b.values; t = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return f"{d.mean():+.3f} [{d.mean() - t:+.3f}, {d.mean() + t:+.3f}]"


out = []
A = pd.read_json(f"{R}/shortcut_audit/runs.jsonl", lines=True)
out.append("## A. Shortcut audit — natural PAD-UFES-20 (2,298 images, 5-fold patient-grouped CV, mean ± SD)\n")
out.append("| Method | Training | Cancer AUC natural | complete-case | label-indep. masking | all history hidden | Flip rate | ΔP(cancer) cancer / benign when history hidden |\n|---|---|---|---|---|---|---|---|")
for m in ["img", "clin", "concat", "film", "metablock"]:
    for reg in ["nat", "lbma"]:
        s = A[(A.method == m) & (A.regime == reg)].sort_values("fold")
        if s.empty: continue
        out.append(f"| {NAMES[m]} | {'standard' if reg == 'nat' else 'LBMA'} | {pm(s.natural_cancer_auc)} | {pm(s.complete_cancer_auc)} | "
                   f"{pm(s.indepmask_cancer_auc)} | {pm(s.hidden_all_cancer_auc)} | {pm(s.flip)} | {s.dp_cancer.mean():+.3f} / {s.dp_benign.mean():+.3f} |")
out.append("\n| Method | Training | BACC natural | BACC complete-case | BACC label-indep. masking |\n|---|---|---|---|---|")
for m in ["img", "clin", "concat", "film", "metablock"]:
    for reg in ["nat", "lbma"]:
        s = A[(A.method == m) & (A.regime == reg)]
        if not s.empty: out.append(f"| {NAMES[m]} | {'standard' if reg == 'nat' else 'LBMA'} | {pm(s.natural_bacc)} | {pm(s.complete_bacc)} | {pm(s.indepmask_bacc)} |")
out.append("\n**Fold-paired difference LBMA − standard (mean [95% t-CI], n=5 folds)**\n\n| Method | Δ natural AUC | Δ complete AUC | Δ label-indep. AUC | Δ flip rate |\n|---|---|---|---|---|")
for m in ["clin", "concat", "film", "metablock"]:
    n = A[(A.method == m) & (A.regime == "nat")].sort_values("fold"); l = A[(A.method == m) & (A.regime == "lbma")].sort_values("fold")
    if len(n) == len(l) == 5:
        out.append(f"| {NAMES[m]} | {paired(l.natural_cancer_auc, n.natural_cancer_auc)} | {paired(l.complete_cancer_auc, n.complete_cancer_auc)} | "
                   f"{paired(l.indepmask_cancer_auc, n.indepmask_cancer_auc)} | {paired(l.flip, n.flip)} |")

try:
    C = pd.read_json(f"{R}/shortcut_controlled/runs.jsonl", lines=True)
    g = C.groupby(["regime", "strength"]).agg(**{k: (k, "mean") for k in COLS}, **{k + "_sd": (k, "std") for k in ["indepmask_cancer_auc", "flip", "complete_bacc"]}).reset_index()
    out.append("\n## B. Controlled label-dependent missingness (complete subset; benign rows' history hidden with prob s in training only; FiLM)\n")
    out.append("| s | Training | Cancer AUC complete test | label-indep. masking | all history hidden | Flip rate | BACC complete |\n|---|---|---|---|---|---|---|")
    for _, r in g.sort_values(["strength", "regime"]).iterrows():
        out.append(f"| {r.strength:.2f} | {'standard' if r.regime == 'nat' else 'LBMA'} | {r.complete_cancer_auc:.3f} | {r.indepmask_cancer_auc:.3f} | "
                   f"{r.hidden_all_cancer_auc:.3f} | {r.flip:.3f} | {r.complete_bacc:.3f} |")
except (FileNotFoundError, ValueError): C = None
open(f"{R}/shortcut_results.md", "w").write("\n".join(out)); print("\n".join(out))

# ---- figure
fig, axs = plt.subplots(1, 3 if C is not None else 1, figsize=(15 if C is not None else 6, 5.0)); axs = np.atleast_1d(axs)
ax = axs[0]; ms = ["clin", "concat", "film", "metablock"]; conds = [("natural_cancer_auc", "natural"), ("complete_cancer_auc", "complete-case"),
                                                                    ("hidden_all_cancer_auc", "history hidden")]
x = np.arange(len(ms)); wd = 0.13
for j, (c, lab) in enumerate(conds):
    for k, reg in enumerate(["nat", "lbma"]):
        v = [A[(A.method == m) & (A.regime == reg)][c].mean() for m in ms]
        ax.bar(x + (j * 2 + k - 2.5) * wd, v, wd, label=f"{lab} · {'standard' if reg == 'nat' else 'LBMA'}",
               color=plt.cm.Blues(0.4 + 0.25 * j) if reg == "nat" else plt.cm.Oranges(0.4 + 0.25 * j))
im = A[A.method == "img"].natural_cancer_auc.mean(); ax.axhline(im, ls="--", c="gray", lw=1); ax.text(-0.45, im + 0.004, "image only (natural test)", fontsize=8, c="gray")
ax.set_xticks(x); ax.set_xticklabels([NAMES[m] for m in ms]); ax.set_ylim(0.6, 1.0); ax.set_ylabel("Cancer vs. benign AUC")
ax.set_title("A. Natural PAD-UFES-20: test condition × training"); ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
if C is not None:
    for ax, met, lab in [(axs[1], "indepmask_cancer_auc", "Cancer AUC, label-independent missingness at test"), (axs[2], "flip", "Flip rate (cancer → benign when history hidden)")]:
        for reg, col in [("nat", "C0"), ("lbma", "C1")]:
            s = g[g.regime == reg].sort_values("strength")
            ax.errorbar(s.strength, s[met], yerr=s[met + "_sd"], marker="o", capsize=3, c=col, label="standard" if reg == "nat" else "LBMA")
        ax.set_xlabel("Injected label–missingness dependence s (training)"); ax.set_ylabel(lab); ax.grid(alpha=.3); ax.legend()
    axs[1].set_title("B. Controlled shortcut strength (FiLM)"); axs[2].set_title("C. Shortcut reliance")
fig.tight_layout(); fig.savefig(f"{R}/shortcut_figure.png", dpi=160)
