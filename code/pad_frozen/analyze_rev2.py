"""Summaries for the revision batch (results/rev2): calibrated audit, ablation, robust selection, two-sided injection, seeds."""
import json, numpy as np, pandas as pd
from scipy import stats

R = "../../results/pad_frozen/rev2"
NAME = {'nat': 'Standard', 'flags': 'Explicit availability flag', 'noflag': 'Imputation, no indicators',
        'drop0.1': 'Modality dropout 10%', 'drop0.3': 'Modality dropout 30%', 'drop0.5': 'Modality dropout 50%',
        'drop0.8': 'Modality dropout 80%', 'cc': 'Complete-case training', 'gdro': 'Group DRO (Y, M)',
        'adv': 'Conditional adversary', 'lbma': 'LBMA', 'lbma_anneal': 'LBMA, annealed', 'lbma_adv': 'LBMA + adversary'}
MNAME = {'img': 'Image only', 'clin': 'Clinical only', 'concat': 'Late concatenation', 'film': 'FiLM', 'metablock': 'MetaBlock'}


def load(sub):
    try: return pd.read_json(f"{R}/{sub}/runs.jsonl", lines=True)
    except (FileNotFoundError, ValueError): return pd.DataFrame()


def pm(s, d=3): return f"{s.mean():.{d}f} ± {s.std():.{d}f}"


def paired(a, b):
    x = a.values - b.values; h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():+.3f} [{x.mean() - h:+.3f}, {x.mean() + h:+.3f}]"


out = []
A = load("audit")
if len(A):
    out += ["## Calibrated audit (all 2,298 images, seed 0, mean ± SD over 5 folds)", "",
            "| Model | Training | AUC natural | AUC label-indep. | AUC reversed | Flip | Brier natural | Brier label-indep. | ECE label-indep. | Brier reversed |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for m in ['img', 'clin', 'concat', 'metablock', 'film']:
        for reg in NAME:
            s = A[(A.method == m) & (A.regime == reg)]
            if len(s) == 0: continue
            out.append(f"| {MNAME[m]} | {NAME[reg]} (n={len(s)}) | {pm(s.natural_cancer_auc)} | {pm(s.indepmask_cancer_auc)} | {pm(s.reversed_cancer_auc)} | "
                       f"{pm(s.flip, 2)} | {pm(s.natural_brier)} | {pm(s.indepmask_brier)} | {pm(s.indepmask_ece)} | {pm(s.reversed_brier)} |")
    out += ["", "**FiLM, fold-paired difference vs LBMA (mean [95% t-CI])**", "",
            "| Training | Δ AUC label-indep. | Δ AUC reversed | Δ flip | Δ Brier label-indep. | Δ AUC complete |", "|---|---|---|---|---|---|"]
    ref = A[(A.method == 'film') & (A.regime == 'lbma')].sort_values('fold')
    for reg in NAME:
        s = A[(A.method == 'film') & (A.regime == reg)].sort_values('fold')
        if reg == 'lbma' or len(s) != 5 or len(ref) != 5: continue
        out.append(f"| {NAME[reg]} | {paired(s.indepmask_cancer_auc, ref.indepmask_cancer_auc)} | {paired(s.reversed_cancer_auc, ref.reversed_cancer_auc)} | "
                   f"{paired(s.flip, ref.flip)} | {paired(s.indepmask_brier, ref.indepmask_brier)} | {paired(s.complete_cancer_auc, ref.complete_cancer_auc)} |")

Rb = load("robust_select")
if len(Rb) and len(A):
    out += ["", "## Model selection on natural vs masked validation (FiLM)", "",
            "| Training | Selection | AUC label-indep. | Flip | AUC complete | Brier label-indep. |", "|---|---|---|---|---|---|"]
    for reg in ['nat', 'drop0.5', 'lbma']:
        for tag, D in [('natural', A[A.method == 'film']), ('masked', Rb)]:
            s = D[D.regime == reg]
            if len(s): out.append(f"| {NAME[reg]} | {tag} | {pm(s.indepmask_cancer_auc)} | {pm(s.flip, 2)} | {pm(s.complete_cancer_auc)} | {pm(s.indepmask_brier)} |")

T2 = load("two_sided")
if len(T2):
    out += ["", "## Two-sided injection (complete subset; benign hidden with prob s, cancers with prob s/4; FiLM)", "",
            "| s | Training | AUC complete | AUC label-indep. | AUC reversed | Flip |", "|---|---|---|---|---|---|"]
    for (st, reg), s in T2.groupby(['strength', 'regime']):
        out.append(f"| {st:.2f} | {NAME[reg]} | {pm(s.complete_cancer_auc)} | {pm(s.indepmask_cancer_auc)} | {pm(s.reversed_cancer_auc)} | {pm(s.flip, 2)} |")

S = load("seeds_audit")
if len(S) and len(A):
    allA = pd.concat([A[(A.method == 'film') & A.regime.isin(['nat', 'adv', 'lbma'])].assign(seed=0), S])
    out += ["", "## Seeds 0–2 (FiLM, 15 fold-runs per regime; mean ± SD over all runs, and SD of the 3 seed means)", "",
            "| Training | runs | AUC label-indep. | Flip | SD of seed-mean flip |", "|---|---|---|---|---|"]
    for reg in ['nat', 'adv', 'lbma']:
        s = allA[allA.regime == reg]
        out.append(f"| {NAME[reg]} | {len(s)} | {pm(s.indepmask_cancer_auc)} | {pm(s.flip, 2)} | {s.groupby('seed').flip.mean().std():.2f} |")

B = load("seeds_bench10")
if len(B):
    B0 = pd.read_json("../../results/pad_frozen/main/runs.jsonl", lines=True)
    B0 = B0[(B0.frac == 0.1) & B0.method.isin(['img', 'concat', 'film', 'metablock'])].assign(seed=0)
    allB = pd.concat([B0, B])
    out += ["", "## 10%-data benchmark across seeds 0–2 (complete subset)", "",
            "| Model | runs | BACC | Cancer AUC | Cancer AUC, SD of seed means |", "|---|---|---|---|---|"]
    for m in ['img', 'concat', 'film', 'metablock']:
        s = allB[allB.method == m]
        out.append(f"| {MNAME[m]} | {len(s)} | {pm(s.bacc)} | {pm(s.cancer_auc)} | {s.groupby('seed').cancer_auc.mean().std():.3f} |")
    piv = allB.pivot_table(index=['seed', 'fold'], columns='method', values='cancer_auc')
    for m in ['film', 'metablock']:
        out.append(f"\n{MNAME[m]} − Late concatenation, cancer AUC, paired over 15 fold-runs: {paired(piv[m], piv['concat'])}")

open(f"{R}/rev2_results.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
