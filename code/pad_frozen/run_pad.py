"""PAD-UFES-20 pilot: fusion methods x training-set fraction x 5-fold patient-grouped CV.

Usage:
  python run_pad.py --methods img concat film ... --fracs 0.1 0.25 1.0 --out results/main
  python run_pad.py --methods film --shuffle_guide --out results/shuffled
Each run writes one JSON line (metrics) and the out-of-fold test probabilities.
"""
import argparse, json, os, time, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from fusion import Model

CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]; CANCER = [1, 2, 4]
DROP = {"image_id", "patient_id", "lesion_id", "diagnostic", "label", "biopsed"}  # biopsed = label leak
NUM = ["age", "diameter_1", "diameter_2"]


def encode_clinical(meta, tr_idx):
    """One-hot categoricals (with explicit missing level), standardized numerics + missing flags.
    Statistics are fitted on training rows only."""
    cols = [c for c in meta.columns if c not in DROP]
    parts, names = [], []
    for c in cols:
        s = meta[c].astype(str).replace({"nan": "", "None": ""})
        if c in NUM:
            x = pd.to_numeric(s, errors="coerce"); miss = x.isna().values
            mu, sd = np.nanmean(x.values[tr_idx]), np.nanstd(x.values[tr_idx]) + 1e-6
            parts += [np.nan_to_num((x.values - mu) / sd), miss.astype(float)]; names += [c, c + "_missing"]
        else:
            s = s.replace({"": "MISSING", "UNK": "MISSING"})
            levels = sorted(s.iloc[tr_idx].unique())
            for L in levels:
                parts.append((s == L).values.astype(float)); names.append(f"{c}={L}")
    return np.stack(parts, 1).astype(np.float32), names


def ece(prob, y, bins=15):
    conf, pred = prob.max(1), prob.argmax(1); e = 0.
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def metrics(prob, y):
    out = {"bacc": balanced_accuracy_score(y, prob.argmax(1)), "ece": ece(prob, y)}
    try: out["mauc"] = roc_auc_score(y, prob, multi_class="ovr", average="macro")
    except ValueError: out["mauc"] = float("nan")
    yc = np.isin(y, CANCER).astype(int); out["cancer_auc"] = roc_auc_score(yc, prob[:, CANCER].sum(1))
    return {k: float(v) for k, v in out.items()}


def train_one(method, F, V, y, tr, va, te, seed, epochs, lr, dev="cpu"):
    torch.manual_seed(seed); np.random.seed(seed)
    model = Model(method, V.shape[1], len(CLASSES)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    cnt = np.bincount(y[tr], minlength=len(CLASSES)).astype(float)
    w = torch.tensor(cnt.sum() / (len(CLASSES) * np.maximum(cnt, 1)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    Vt, yt = torch.from_numpy(V), torch.from_numpy(y).long()

    def feats(idx, flip):
        if method == "clin": return None
        return torch.from_numpy(F[flip, idx].astype(np.float32))

    def predict(idx):
        model.eval(); ps = []
        with torch.no_grad():
            for i in range(0, len(idx), 256):
                b = idx[i:i + 256]
                p = sum(torch.softmax(model(feats(b, f), Vt[b]), 1) for f in (0, 1)) / 2  # flip TTA
                ps.append(p.numpy())
        return np.concatenate(ps)

    best, best_state = -1, None
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            if len(b) < 2: continue
            flip = np.random.randint(2)
            loss = lossf(model(feats(b, flip), Vt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        vb = balanced_accuracy_score(y[va], predict(va).argmax(1))
        if vb > best: best, best_state = vb, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return predict(te), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../../data/pad")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--fracs", nargs="+", type=float, default=[1.0])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--shuffle_guide", action="store_true", help="permute clinical rows across patients")
    ap.add_argument("--complete_only", action="store_true",
                    help="keep only rows with collected metadata (missingness is label-confounded in PAD-UFES-20)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(2); os.makedirs(a.out, exist_ok=True)

    meta = pd.read_csv(f"{a.data}/metadata.csv", dtype=str, keep_default_na=False)
    keep = np.where(meta["smoke"] != "")[0] if a.complete_only else np.arange(len(meta))
    meta = meta.iloc[keep].reset_index(drop=True)
    y = meta["label"].astype(int).values; groups = meta["patient_id"].values
    F = None
    if any(m != "clin" for m in a.methods):
        F = np.load(f"{a.data}/feats_l3_r50.npy", mmap_mode="r")[:, keep]  # into RAM
        F = np.ascontiguousarray(F)

    skf = StratifiedGroupKFold(a.folds, shuffle=True, random_state=a.seed)
    for fold, (trva, te) in enumerate(skf.split(np.zeros(len(y)), y, groups)):
        gss = GroupShuffleSplit(1, test_size=0.15, random_state=a.seed + fold)
        tr_i, va_i = next(gss.split(trva, y[trva], groups[trva])); tr_full, va = trva[tr_i], trva[va_i]
        V, names = encode_clinical(meta, tr_full)
        if a.shuffle_guide:  # break the image–clinical pairing, keep marginal distribution
            rng = np.random.default_rng(1000 + fold); V = V.copy()
            for idx in (tr_full, va, te): V[idx] = V[rng.permutation(idx)]
        for frac in a.fracs:
            if frac < 1.0:  # subsample training *patients*
                pts = np.unique(groups[tr_full]); rng = np.random.default_rng(a.seed * 100 + fold)
                keep = set(rng.choice(pts, max(1, int(round(frac * len(pts)))), replace=False))
                tr = tr_full[np.isin(groups[tr_full], list(keep))]
            else: tr = tr_full
            for m in a.methods:
                t0 = time.time()
                prob, vbest = train_one(m, F, V, y, tr, va, te, a.seed * 10 + fold, a.epochs, a.lr)
                r = dict(method=m, frac=frac, fold=fold, seed=a.seed, shuffled=a.shuffle_guide, complete_only=a.complete_only,
                         n_train=int(len(tr)), n_test=int(len(te)), d_clin=int(V.shape[1]),
                         val_bacc=float(vbest), sec=round(time.time() - t0, 1), **metrics(prob, y[te]))
                print(json.dumps(r), flush=True)
                with open(f"{a.out}/runs.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
                np.savez_compressed(f"{a.out}/pred_{m}_f{frac}_k{fold}_s{a.seed}.npz", prob=prob, te=te, y=y[te])


if __name__ == "__main__":
    main()
