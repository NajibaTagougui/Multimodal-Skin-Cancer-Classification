"""Clinical-only baselines (no image) on the same 5-fold patient-grouped splits:
logistic regression and XGBoost. Usage: python run_tabular.py --out results/tabular"""
import argparse, json, os, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from run_pad import encode_clinical, metrics

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="../../data/pad")
ap.add_argument("--fracs", nargs="+", type=float, default=[0.1, 0.25, 1.0]); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--complete_only", action="store_true"); ap.add_argument("--missing_only", action="store_true")
ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
meta = pd.read_csv(f"{a.data}/metadata.csv", dtype=str, keep_default_na=False)
if a.complete_only: meta = meta[meta["smoke"] != ""].reset_index(drop=True)
y = meta["label"].astype(int).values; groups = meta["patient_id"].values
skf = StratifiedGroupKFold(5, shuffle=True, random_state=a.seed)
for fold, (trva, te) in enumerate(skf.split(np.zeros(len(y)), y, groups)):
    gss = GroupShuffleSplit(1, test_size=0.15, random_state=a.seed + fold)
    tr_i, _ = next(gss.split(trva, y[trva], groups[trva])); tr_full = trva[tr_i]
    V, names = encode_clinical(meta, tr_full)
    if a.missing_only:  # control: only "was metadata collected?" flags
        V = V[:, [i for i, n in enumerate(names) if n.endswith("_missing") or n.endswith("=MISSING")]]
    for frac in a.fracs:
        if frac < 1.0:
            pts = np.unique(groups[tr_full]); rng = np.random.default_rng(a.seed * 100 + fold)
            keep = set(rng.choice(pts, max(1, int(round(frac * len(pts)))), replace=False))
            tr = tr_full[np.isin(groups[tr_full], list(keep))]
        else: tr = tr_full
        sw = compute_sample_weight("balanced", y[tr])
        for name, clf in [("clin_logreg", LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced")),
                          ("clin_xgb", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                                     colsample_bytree=0.8, n_jobs=2, verbosity=0))]:
            # XGBoost needs all classes present in training labels
            if name == "clin_xgb": clf.fit(V[tr], y[tr], sample_weight=sw)
            else: clf.fit(V[tr], y[tr])
            prob = np.zeros((len(te), 6)); prob[:, clf.classes_] = clf.predict_proba(V[te])
            r = dict(method=name + ("_missingonly" if a.missing_only else ""), complete_only=a.complete_only, frac=frac, fold=fold, seed=a.seed, shuffled=False, n_train=int(len(tr)), **metrics(prob, y[te]))
            print(json.dumps(r)); open(f"{a.out}/runs.jsonl", "a").write(json.dumps(r) + "\n")
