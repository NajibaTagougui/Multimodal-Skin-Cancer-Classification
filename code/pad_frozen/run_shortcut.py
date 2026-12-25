"""Missingness-shortcut audit + label-balanced mask augmentation (LBMA) on PAD-UFES-20.

In PAD-UFES-20 one block of 13 history fields (MISS_FIELDS) is missing for 61-80% of benign
lesions (ACK/NEV/SEK) and never for cancers (BCC/MEL/SCC): missingness predicts the label.

Training regimes
  nat   : standard training on the data as collected
  lbma  : each epoch, complete rows are masked with the natural pattern at a class-specific rate
          q_c = (r - m_c) / (1 - m_c),  r = max_c m_c   ->  P(missing | class) = r for every class
Test conditions (all on the held-out patient fold)
  natural      : data as collected
  complete     : only rows whose history was collected
  indep_mask   : complete rows, history hidden with prob 0.5 independent of the label
  flip         : complete *cancer* rows predicted cancer; share predicted benign once history is hidden
  dp_cancer/dp_benign : mean change in P(cancer) when history is hidden (complete rows)
Experiments
  --exp audit      : natural PAD-UFES (2,298 images)
  --exp controlled : complete subset, label-dependent missingness injected at strength s
                     (benign rows hidden with prob s, cancers never)

Usage: python run_shortcut.py --exp audit --methods img concat film metablock --regimes nat lbma --out ../results/shortcut_audit
       python run_shortcut.py --exp controlled --strengths 0 0.25 0.5 0.75 1 --methods film --regimes nat lbma --out ../results/shortcut_controlled
"""
import argparse, json, os, time, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from fusion import Model

CANCER = [1, 2, 4]; NCLS = 6
DROP = {"image_id", "patient_id", "lesion_id", "diagnostic", "label", "biopsed"}
NUM = ["age", "diameter_1", "diameter_2"]
MISS_FIELDS = ["smoke", "drink", "background_father", "background_mother", "pesticide", "gender", "skin_cancer_history",
               "cancer_history", "has_piped_water", "has_sewage_system", "fitspatrick", "diameter_1", "diameter_2"]


class ClinEncoder:
    """Fit on training rows, transform any (possibly masked) metadata frame identically.
    impute=True : no missing indicators — numerics -> training mean, categoricals -> training mode.
    group_flag=True : append one explicit 'history collected' availability flag (GAMF-style)."""
    def __init__(self, impute=False, group_flag=False): self.impute, self.group_flag = impute, group_flag
    def fit(self, meta):
        self.cols = [c for c in meta.columns if c not in DROP]; self.stats, self.levels, self.mode = {}, {}, {}
        for c in self.cols:
            s = self._clean(meta[c], c)
            if c in NUM: x = pd.to_numeric(s, errors="coerce"); self.stats[c] = (np.nanmean(x), np.nanstd(x) + 1e-6)
            else:
                obs = s[s != "MISSING"]; self.mode[c] = obs.mode().iloc[0] if len(obs) else "MISSING"
                self.levels[c] = sorted((obs if self.impute and len(obs) else s).unique())
        return self
    @staticmethod
    def _clean(s, c):
        s = s.astype(str).replace({"nan": "", "None": ""})
        return s if c in NUM else s.replace({"": "MISSING", "UNK": "MISSING"})
    def transform(self, meta):
        parts = []
        for c in self.cols:
            s = self._clean(meta[c], c)
            if c in NUM:
                x = pd.to_numeric(s, errors="coerce"); mu, sd = self.stats[c]
                parts.append(np.nan_to_num((x.values - mu) / sd))  # NaN -> 0 = training mean
                if not self.impute: parts.append(x.isna().values.astype(float))
            else:
                if self.impute: s = s.replace({"MISSING": self.mode[c]})
                parts += [(s == L).values.astype(float) for L in self.levels[c]]
        if self.group_flag: parts.append((meta["smoke"].astype(str) != "").values.astype(float))
        return np.stack(parts, 1).astype(np.float32)


def hide_history(meta):
    m = meta.copy(); m[MISS_FIELDS] = ""; return m


def pcancer(p): return p[:, CANCER].sum(1)
def is_cancer_pred(p): return np.isin(p.argmax(1), CANCER)


def bin_ece(p, yb, bins=10):
    """Expected calibration error of the binary cancer probability (equal-width bins)."""
    e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any(): e += m.mean() * abs(yb[m].mean() - p[m].mean())
    return e


def evaluate(predict, te, y, Vn, Vm, complete, rng, keep=None):
    out = {}
    def mets(p, yy, tag):
        out[f"{tag}_bacc"] = balanced_accuracy_score(yy, p.argmax(1))
        yb = np.isin(yy, CANCER).astype(float); pc_ = pcancer(p)
        out[f"{tag}_cancer_auc"] = roc_auc_score(yb, pc_)
        out[f"{tag}_brier"] = float(np.mean((pc_ - yb) ** 2)); out[f"{tag}_ece"] = bin_ece(pc_, yb)
        if keep is not None: keep[tag] = p
    pn = predict(te, Vn); mets(pn, y[te], "natural")
    tc = te[complete[te]]; pc = predict(tc, Vn); mets(pc, y[tc], "complete")
    hide = rng.random(len(tc)) < 0.5
    V_ind = Vn.copy(); V_ind[tc[hide]] = Vm[tc[hide]]; mets(predict(tc, V_ind), y[tc], "indepmask")
    V_rev = Vn.copy(); cr = tc[np.isin(y[tc], CANCER)]; V_rev[cr] = Vm[cr]
    mets(predict(tc, V_rev), y[tc], "reversed")  # deployment shift: history missing for cancers, present for benign
    pm = predict(tc, Vm)  # every complete test row with history hidden
    canc = np.isin(y[tc], CANCER); hit = canc & is_cancer_pred(pc)
    out["flip"] = float((~is_cancer_pred(pm[hit])).mean()) if hit.any() else float("nan")
    out["dp_cancer"] = float((pcancer(pm) - pcancer(pc))[canc].mean())
    out["dp_benign"] = float((pcancer(pm) - pcancer(pc))[~canc].mean())
    out["hidden_all_cancer_auc"] = roc_auc_score(canc, pcancer(pm))
    yb = canc.astype(float); out["hidden_all_brier"] = float(np.mean((pcancer(pm) - yb) ** 2)); out["hidden_all_ece"] = bin_ece(pcancer(pm), yb)
    if keep is not None: keep.update(hidden_all=pm, te=te, tc=tc, hide_mask=hide)
    return {k: float(v) for k, v in out.items()}


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None


def train_eval(method, regime, F, Vn, Vm, missing, y, tr, va, te, complete, seed, epochs=20, lr=1e-3, adv_w=1.0,
               val_select="natural", keep=None, dro_eta=0.01):
    """regime: nat | lbma | drop<p> (label-agnostic modality dropout) | cc (complete-case training)
               | noflag / flags (same as nat; the encoding differs, set by the caller)
               | adv (nat + conditional adversary) | lbma_adv (LBMA + conditional adversary)"""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    if regime == "cc": tr = tr[~missing[tr]]
    p_drop = float(regime[4:]) if regime.startswith("drop") else 0.0
    use_adv = regime.endswith("adv"); use_lbma = regime.startswith("lbma"); anneal = regime == "lbma_anneal"; use_dro = regime == "gdro"
    # validation inputs: natural, or label-independent masking of complete validation rows (p = 0.5, fixed)
    Vval = Vn
    if val_select == "robust":
        vh = va[complete[va] & (np.random.default_rng(seed + 11).random(len(va)) < 0.5)]
        Vval = Vn.copy(); Vval[vh] = Vm[vh]
    if use_dro:
        q_dro = torch.ones(2 * NCLS) / (2 * NCLS); ce_none = None
    # LBMA rates from training rows
    m_c = np.array([missing[tr][y[tr] == c].mean() if (y[tr] == c).any() else 0 for c in range(NCLS)])
    r = m_c.max(); q_c = np.where(m_c < 1, (r - m_c) / np.maximum(1 - m_c, 1e-6), 0.0)
    model = Model(method, Vn.shape[1], NCLS)
    params = list(model.parameters())
    if use_adv:  # predicts "history hidden" from z given the class -> penalizes I(z; M | Y)
        zdim = model.head.in_features
        adv = nn.Sequential(nn.Linear(zdim + NCLS, 64), nn.ReLU(), nn.Linear(64, 1)); params += list(adv.parameters())
        bce = nn.BCEWithLogitsLoss(); eye = torch.eye(NCLS)
    opt = torch.optim.AdamW(params, weight_decay=1e-4, lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    cnt = np.bincount(y[tr], minlength=NCLS); w = torch.tensor(cnt.sum() / (NCLS * np.maximum(cnt, 1)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05); yt = torch.from_numpy(y).long()
    ce_none = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.05)
    Vn_t, Vm_t = torch.from_numpy(Vn), torch.from_numpy(Vm)

    def feats(idx, flip): return None if method == "clin" else torch.from_numpy(F[flip, idx].astype(np.float32))
    def predict(idx, V):
        model.eval(); Vt = torch.from_numpy(V); ps = []
        with torch.no_grad():
            for i in range(0, len(idx), 256):
                b = idx[i:i + 256]
                ps.append(((torch.softmax(model(feats(b, 0), Vt[b]), 1) + torch.softmax(model(feats(b, 1), Vt[b]), 1)) / 2).numpy())
        return np.concatenate(ps)

    best, state = -1, None
    # validation set is evaluated the same way training data looks (regime-consistent selection)
    for ep in range(epochs):
        model.train()
        hide = np.zeros(len(y), bool)
        if use_lbma:
            ramp = min(1.0, ep / (0.5 * epochs)) if anneal else 1.0
            hide[tr] = (~missing[tr]) & (rng.random(len(tr)) < ramp * q_c[y[tr]])
        elif p_drop > 0: hide[tr] = (~missing[tr]) & (rng.random(len(tr)) < p_drop)
        lam = adv_w * (2 / (1 + np.exp(-10 * ep / epochs)) - 1)  # DANN-style ramp
        perm = rng.permutation(tr)
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            if len(b) < 2: continue
            hb = torch.from_numpy(hide[b])[:, None]
            V = torch.where(hb, Vm_t[b], Vn_t[b])
            if use_adv:
                out, z = model(feats(b, rng.integers(2)), V, return_z=True)
                m_t = torch.from_numpy((missing[b] | hide[b]).astype(np.float32))
                a_in = torch.cat([GradReverse.apply(z, lam), eye[yt[b]]], 1)
                loss = lossf(out, yt[b]) + bce(adv(a_in).squeeze(1), m_t)
            elif use_dro:  # online Group DRO over (class, history-missing) cells (Sagawa et al. 2020)
                li = ce_none(model(feats(b, rng.integers(2)), V), yt[b])
                gi = torch.from_numpy(y[b] * 2 + (missing[b] | hide[b]).astype(int)).long()
                gl = torch.zeros(2 * NCLS).index_add(0, gi, li) / torch.bincount(gi, minlength=2 * NCLS).clamp(min=1)
                present = torch.bincount(gi, minlength=2 * NCLS) > 0
                with torch.no_grad():
                    q_dro = q_dro * torch.exp(dro_eta * gl.detach() * present); q_dro = q_dro / q_dro.sum()
                loss = (q_dro * gl).sum()
            else:
                loss = lossf(model(feats(b, rng.integers(2)), V), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
        vb = balanced_accuracy_score(y[va], predict(va, Vval).argmax(1))
        if vb > best: best, state = vb, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return evaluate(predict, te, y, Vn, Vm, complete, np.random.default_rng(seed + 7), keep), float(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../../data/pad"); ap.add_argument("--exp", choices=["audit", "controlled"], required=True)
    ap.add_argument("--methods", nargs="+", required=True); ap.add_argument("--regimes", nargs="+", default=["nat", "lbma"])
    ap.add_argument("--strengths", nargs="+", type=float, default=[0.0]); ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--max_folds", type=int, default=5);
    ap.add_argument("--val_select", choices=["natural", "robust"], default="natural")
    ap.add_argument("--cancer_ratio", type=float, default=0.0, help="controlled exp: cancers hidden with prob s*cancer_ratio")
    ap.add_argument("--save_probs", action="store_true"); ap.add_argument("--out", required=True); a = ap.parse_args()
    torch.set_num_threads(2); os.makedirs(a.out, exist_ok=True)

    meta = pd.read_csv(f"{a.data}/metadata.csv", dtype=str, keep_default_na=False)
    keep = np.arange(len(meta)) if a.exp == "audit" else np.where(meta["smoke"] != "")[0]
    meta = meta.iloc[keep].reset_index(drop=True)
    y = meta["label"].astype(int).values; groups = meta["patient_id"].values
    F = np.ascontiguousarray(np.load(f"{a.data}/feats_l3_r50.npy", mmap_mode="r")[:, keep])
    nat_missing = (meta["smoke"] == "").values

    skf = StratifiedGroupKFold(5, shuffle=True, random_state=a.seed)
    for fold, (trva, te) in enumerate(skf.split(np.zeros(len(y)), y, groups)):
        if fold >= a.max_folds: break
        tr_i, va_i = next(GroupShuffleSplit(1, test_size=0.15, random_state=a.seed + fold).split(trva, y[trva], groups[trva]))
        tr, va = trva[tr_i], trva[va_i]
        for s in a.strengths:
            missing = nat_missing.copy(); m_meta = meta
            if a.exp == "controlled":  # inject label-dependent missingness in train+val only
                rng = np.random.default_rng(500 + fold); benign = ~np.isin(y, CANCER)
                inj = np.zeros(len(y), bool); idx = np.concatenate([tr, va]); u = rng.random(len(idx)); inj[idx] = np.where(benign[idx], u < s, u < s * a.cancer_ratio)
                m_meta = meta.copy(); m_meta.loc[inj, MISS_FIELDS] = ""; missing = inj
            # make sure the MISSING level exists for every masked field even if training rows never miss it
            fit_rows = pd.concat([m_meta.iloc[tr], hide_history(m_meta.iloc[tr[:1]])])
            encs = {}
            def V_for(reg):
                kind = reg if reg in ("noflag", "flags") else "std"
                if kind not in encs:
                    e = ClinEncoder(impute=kind == "noflag", group_flag=kind == "flags").fit(fit_rows)
                    encs[kind] = (e.transform(m_meta), e.transform(hide_history(m_meta)))
                return encs[kind]
            complete = ~missing  # in controlled exp the test fold is never injected -> all complete
            for m in a.methods:
                for reg in (a.regimes if m != "img" else ["nat"]):
                    Vn, Vm = V_for(reg); t0 = time.time()
                    keep = {} if a.save_probs else None
                    res, r = train_eval(m, reg, F, Vn, Vm, missing, y, tr, va, te, complete, a.seed * 10 + fold, a.epochs,
                                        val_select=a.val_select, keep=keep)
                    row = dict(exp=a.exp, method=m, regime=reg, strength=s, fold=fold, seed=a.seed, val_select=a.val_select,
                               cancer_ratio=a.cancer_ratio, lbma_target=r, sec=round(time.time() - t0, 1), **res)
                    if keep: np.savez_compressed(f"{a.out}/probs_{m}_{reg}_s{s}_k{fold}_seed{a.seed}.npz", y=y, **keep)
                    print(json.dumps(row), flush=True); open(f"{a.out}/runs.jsonl", "a").write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
