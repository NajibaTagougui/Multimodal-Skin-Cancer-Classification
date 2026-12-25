"""Aggregate pilot results: tables, scarcity curves, paired bootstrap CIs on pooled out-of-fold predictions."""
import glob, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

R = "../../results/pad_frozen"; CANCER = [1, 2, 4]
NAMES = {"img": "Image only", "clin": "Clinical only (MLP)", "concat": "Late concat", "film": "FiLM",
         "metablock": "MetaBlock", "gate": "Channel gate σ(Wg)", "cag_paper": "CAG (as in manuscript)",
         "cag_spatial": "CAG-spatial (fixed)", "xattn": "Token cross-attention",
         "clin_logreg": "Clinical only (LogReg)", "clin_xgb": "Clinical only (XGBoost)"}


def load(d): return pd.read_json(f"{R}/{d}/runs.jsonl", lines=True)


def pooled(d, m, frac, seed=0):
    """Concatenate the 5 out-of-fold test predictions -> one prediction per sample."""
    P, Y, I = [], [], []
    for k in range(5):
        z = np.load(f"{R}/{d}/pred_{m}_f{frac}_k{k}_s{seed}.npz"); P.append(z["prob"]); Y.append(z["y"]); I.append(z["te"])
    o = np.argsort(np.concatenate(I)); return np.concatenate(P)[o], np.concatenate(Y)[o]


def boot_diff(pa, pb, y, B=int(__import__("os").environ.get("NBOOT", 1000)), seed=0):
    """Paired bootstrap over samples: (metric_a - metric_b) for BACC and cancer AUC."""
    rng = np.random.default_rng(seed); yc = np.isin(y, CANCER)
    def f(p, i): return balanced_accuracy_score(y[i], p[i].argmax(1)), roc_auc_score(yc[i], p[i][:, CANCER].sum(1))
    base = np.subtract(f(pa, np.arange(len(y))), f(pb, np.arange(len(y))))
    ds = np.array([np.subtract(f(pa, i), f(pb, i)) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))])
    lo, hi = np.percentile(ds, [2.5, 97.5], 0)
    return base, lo, hi


def main():
    main_ = load("main"); out = []
    agg = main_.groupby(["method", "frac"]).agg(bacc=("bacc", "mean"), bacc_sd=("bacc", "std"), mauc=("mauc", "mean"),
                                                 cancer_auc=("cancer_auc", "mean"), ece=("ece", "mean"), n=("fold", "count")).reset_index()
    tab = load("tabular"); tab = tab[tab.complete_only & ~tab.method.str.contains("missingonly")]
    agg = pd.concat([agg, tab.groupby(["method", "frac"]).agg(bacc=("bacc", "mean"), bacc_sd=("bacc", "std"), mauc=("mauc", "mean"),
                     cancer_auc=("cancer_auc", "mean"), ece=("ece", "mean"), n=("fold", "count")).reset_index()])
    agg["name"] = agg.method.map(NAMES); agg.to_csv(f"{R}/summary_main.csv", index=False)
    out.append("## Main grid (complete-metadata subset, 5-fold patient-grouped CV; mean ± SD over folds)\n")
    for frac in sorted(agg.frac.unique()):
        s = agg[agg.frac == frac].sort_values("bacc", ascending=False)
        out.append(f"\n### Training fraction {frac:.0%}\n| Method | BACC | macro-AUC | Cancer AUC | ECE |\n|---|---|---|---|---|")
        out += [f"| {r['name']} | {r.bacc:.3f} ± {r.bacc_sd:.3f} | {r.mauc:.3f} | {r.cancer_auc:.3f} | {r.ece:.3f} |" for _, r in s.iterrows()]

    # paired bootstrap at 100% vs image-only and vs late concat
    out.append("\n## Paired bootstrap (pooled out-of-fold predictions, resampled over samples)\n"
               "| Comparison | ΔBACC [95% CI] | ΔCancer-AUC [95% CI] |\n|---|---|---|")
    for frac in [1.0, 0.1]:
        for ref in ["img", "clin", "concat"]:
            pr, y = pooled("main", ref, frac)
            for m in ["concat", "film", "metablock", "gate", "cag_paper", "cag_spatial", "xattn"]:
                if m == ref or (ref == "concat" and m in ("gate",)): continue
                pm, _ = pooled("main", m, frac); b, lo, hi = boot_diff(pm, pr, y)
                out.append(f"| [{frac:.0%}] {NAMES[m]} − {NAMES[ref]} | {b[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}] | {b[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}] |")

    # shuffled guide control
    try:
        sh = load("shuffled").groupby("method")[["bacc", "cancer_auc"]].mean()
        tr = main_[main_.frac == 1.0].groupby("method")[["bacc", "cancer_auc"]].mean()
        im = tr.loc["img"]
        out.append("\n## Shuffled-guide control (clinical rows permuted across patients; 100%)\n"
                   f"| Method | BACC true guide | BACC shuffled | Cancer-AUC true | Cancer-AUC shuffled |\n|---|---|---|---|---|\n"
                   f"| Image only (reference) | {im.bacc:.3f} | — | {im.cancer_auc:.3f} | — |")
        out += [f"| {NAMES[m]} | {tr.loc[m].bacc:.3f} | {sh.loc[m].bacc:.3f} | {tr.loc[m].cancer_auc:.3f} | {sh.loc[m].cancer_auc:.3f} |" for m in sh.index]
    except FileNotFoundError: pass

    # missingness confound
    t = load("tabular"); t = t[(t.frac == 1.0) & ~t.complete_only].groupby("method")[["bacc", "cancer_auc"]].mean()
    out.append("\n## Missingness confound (all 2,298 rows, 100%)\n| Model | BACC | Cancer AUC |\n|---|---|---|")
    out += [f"| {m} | {r.bacc:.3f} | {r.cancer_auc:.3f} |" for m, r in t.iterrows()]
    try:
        fd = load("fulldata").groupby("method")[["bacc", "cancer_auc"]].mean()
        out += [f"| {NAMES[m]} (all rows, missing flags included) | {r.bacc:.3f} | {r.cancer_auc:.3f} |" for m, r in fd.iterrows()]
    except FileNotFoundError: pass
    open(f"{R}/results.md", "w").write("\n".join(out)); print("\n".join(out))

    # scarcity curve
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    show = ["img", "clin_logreg", "concat", "film", "metablock", "cag_paper", "cag_spatial", "xattn"]
    for ax, met, lab in [(axs[0], "bacc", "Balanced accuracy"), (axs[1], "cancer_auc", "Cancer vs. benign AUC")]:
        for m in show:
            s = agg[agg.method == m].sort_values("frac")
            if s.empty: continue
            sty = dict(lw=2.4) if m.startswith("cag") else dict(lw=1.4, alpha=.85)
            ax.plot(s.frac * 100, s[met], marker="o", label=NAMES[m], ls="--" if m in ("img", "clin_logreg") else "-", **sty)
        ax.set_xscale("log"); ax.set_xticks([10, 25, 100]); ax.set_xticklabels(["10%", "25%", "100%"])
        ax.set_xlabel("Training patients used"); ax.set_ylabel(lab); ax.grid(alpha=.3)
    axs[0].legend(fontsize=8, loc="upper left"); fig.suptitle("PAD-UFES-20 (complete-metadata subset): fusion vs. training-set size")
    fig.tight_layout(); fig.savefig(f"{R}/scarcity_curve.png", dpi=160)


if __name__ == "__main__":
    main()
