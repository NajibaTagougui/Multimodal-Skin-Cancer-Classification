"""Shortcut audit on ISIC 2019 (second dataset). Same fusion heads, regimes and test conditions as PAD-UFES-20.
Frozen ImageNet ResNet-50 layer-3 maps, 2x2 average-pooled to 7x7 so that all features fit in GPU memory.
--exp natural    : the history-like field is anatomical site (measured missingness rates by class are reported in the paper, Section 7.7)
--exp controlled : complete-metadata subset; age, sex and site hidden for benign train/val rows with prob s
"""
import pathfix  # noqa
import argparse, json, os, time, numpy as np, pandas as pd, torch, torch.nn as nn, timm
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from shortcut_core import Model, ClinEncoder, bin_ece

CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]; NCLS = 8; CANCER = [0, 2, 7]
FIELDS = ["age", "sex", "anatom_site_general"]


def extract(data, dev):
    out = f"{data}/feats_l3p_r50.npy"
    if os.path.exists(out): return np.load(out, mmap_mode="r")
    X = np.load(f"{data}/images224.npy", mmap_mode="r"); n = len(X)
    bb = timm.create_model("resnet50.a1_in1k", pretrained=True, features_only=True, out_indices=(3,)).to(dev).eval()
    F = np.lib.format.open_memmap(out + ".tmp", mode="w+", dtype=np.float16, shape=(2, n, 1024, 7, 7))
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
        for i in range(0, n, 128):
            x = (torch.from_numpy(np.ascontiguousarray(X[i:i + 128])).to(dev).permute(0, 3, 1, 2).float() / 255 - mean) / std
            for fl in (0, 1):
                xx = torch.flip(x, [3]) if fl else x
                F[fl, i:i + len(x)] = nn.functional.avg_pool2d(bb(xx)[0].float(), 2).half().cpu().numpy()
            if i % 5120 == 0: print("features", i, flush=True)
    F.flush(); del F; os.replace(out + ".tmp", out); return np.load(out, mmap_mode="r")


def pcancer(p): return p[:, CANCER].sum(1)
def is_c(p): return np.isin(p.argmax(1), CANCER)
def logit(p): p = np.clip(p, 1e-5, 1 - 1e-5); return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--exp", choices=["natural", "controlled"], required=True)
    ap.add_argument("--methods", nargs="+", default=["concat", "film"]); ap.add_argument("--regimes", nargs="+", default=["nat", "lbma"])
    ap.add_argument("--strengths", nargs="+", type=float, default=[0.0]); ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); dev = "cuda"; torch.backends.cudnn.benchmark = True
    done = set()
    if os.path.exists(f"{a.out}/runs.jsonl"):
        for l in open(f"{a.out}/runs.jsonl"): d = json.loads(l); done.add((d["method"], d["regime"], d["fold"], d["s"]))
    meta = pd.read_csv(f"{a.data}/metadata.csv", dtype=str, keep_default_na=False).rename(columns={"age_approx": "age"}).replace({"nan": "", "NaN": "", "None": ""})
    y_all = meta["label"].astype(int).values
    Fall = extract(a.data, dev)
    keep = np.where(y_all < NCLS)[0]  # no UNK rows in training data, kept as a guard
    site_miss = (meta["anatom_site_general"].values == "")
    if a.exp == "controlled":
        keep = keep[(meta.loc[keep, FIELDS] != "").all(axis=1).values]
    meta = meta.iloc[keep].reset_index(drop=True); y = y_all[keep]
    groups = np.where(meta["lesion_id"].values == "", "img_" + meta["id"].values, meta["lesion_id"].values)
    Ft = torch.from_numpy(np.ascontiguousarray(Fall[:, keep])).to(dev)  # (2, n, 1024, 7, 7) fp16 on GPU
    print("n", len(y), "features on GPU", tuple(Ft.shape), flush=True)
    base_missing = site_miss[keep]
    hide_fields = ["anatom_site_general"] if a.exp == "natural" else FIELDS

    def hide(m):
        m = m.copy(); m[hide_fields] = ""; return m

    skf = StratifiedGroupKFold(5, shuffle=True, random_state=a.seed)
    for fold, (trva, te) in enumerate(skf.split(np.zeros(len(y)), y, groups)):
        tr_i, va_i = next(GroupShuffleSplit(1, test_size=0.15, random_state=a.seed + fold).split(trva, y[trva], groups[trva]))
        tr, va = trva[tr_i], trva[va_i]
        for s in a.strengths:
            missing = base_missing.copy(); m_meta = meta[FIELDS]
            if a.exp == "controlled":
                rng = np.random.default_rng(500 + fold); benign = ~np.isin(y, CANCER)
                inj = np.zeros(len(y), bool); idx = np.concatenate([tr, va]); inj[idx] = benign[idx] & (rng.random(len(idx)) < s)
                m_meta = m_meta.copy(); m_meta.loc[inj, FIELDS] = ""; missing = inj
            complete = ~missing
            fit_rows = pd.concat([m_meta.iloc[tr], hide(m_meta.iloc[tr[:1]])])
            enc = ClinEncoder().fit(fit_rows); Vn, Vm = enc.transform(m_meta), enc.transform(hide(m_meta))
            if a.exp == "controlled":  # test rows are never injected: evaluate with their true (complete) metadata
                Vtrue = enc.transform(meta[FIELDS]); Vn = np.where(np.isin(np.arange(len(y)), te)[:, None], Vtrue, Vn)
                complete = complete.copy(); complete[te] = True
            Vn_t, Vm_t = torch.from_numpy(Vn).to(dev), torch.from_numpy(Vm).to(dev)
            m_c = np.array([missing[tr][y[tr] == c].mean() for c in range(NCLS)]); r = m_c.max()
            q_c = np.where(m_c < 1, (r - m_c) / np.maximum(1 - m_c, 1e-6), 0.0)
            mb, mc = missing[tr][~np.isin(y[tr], CANCER)].mean(), missing[tr][np.isin(y[tr], CANCER)].mean()
            for reg in a.regimes:
                p_drop = float(reg[4:]) if reg.startswith("drop") else 0.0
                for meth in a.methods:
                    if (meth, reg, fold, s) in done: continue
                    torch.manual_seed(a.seed * 10 + fold); rng = np.random.default_rng(a.seed * 10 + fold); t0 = time.time()
                    net = Model(meth, Vn.shape[1], NCLS).to(dev)
                    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
                    cnt = np.bincount(y[tr], minlength=NCLS); w = torch.tensor(cnt.sum() / (NCLS * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
                    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05); yt = torch.from_numpy(y).long().to(dev)

                    def predict(idx, V):
                        net.eval(); Vt = torch.from_numpy(V).to(dev); ps = []
                        with torch.no_grad():
                            for i in range(0, len(idx), 1024):
                                b = torch.from_numpy(idx[i:i + 1024]).to(dev)
                                p = (torch.softmax(net(Ft[0, b].float(), Vt[b]), 1) + torch.softmax(net(Ft[1, b].float(), Vt[b]), 1)) / 2
                                ps.append(p.cpu().numpy())
                        return np.concatenate(ps)

                    best, state = -1, None
                    for ep in range(a.epochs):
                        net.train(); hid = np.zeros(len(y), bool)
                        if reg == "lbma": hid[tr] = complete[tr] & (rng.random(len(tr)) < q_c[y[tr]])
                        elif p_drop > 0: hid[tr] = complete[tr] & (rng.random(len(tr)) < p_drop)
                        tr_ep = tr[complete[tr]] if reg == "cc" else tr
                        perm = rng.permutation(tr_ep); hid_t = torch.from_numpy(hid).to(dev)
                        for i in range(0, len(perm), 128):
                            b = torch.from_numpy(perm[i:i + 128]).to(dev)
                            if len(b) < 2: continue
                            x = Ft[int(rng.integers(2)), b].float()
                            V = torch.where(hid_t[b][:, None], Vm_t[b], Vn_t[b])
                            loss = lossf(net(x, V), yt[b]); opt.zero_grad(); loss.backward(); opt.step()
                        sch.step()
                        vb = balanced_accuracy_score(y[va], predict(va, Vn).argmax(1))
                        if vb > best: best, state = vb, {k: v.detach().clone() for k, v in net.state_dict().items()}
                    net.load_state_dict(state)
                    res = {}
                    def mets(p, yy, tag):
                        yb = np.isin(yy, CANCER).astype(float); pc_ = pcancer(p)
                        res[f"{tag}_bacc"] = balanced_accuracy_score(yy, p.argmax(1)); res[f"{tag}_cancer_auc"] = roc_auc_score(yb, pc_)
                        res[f"{tag}_ece"] = bin_ece(pc_, yb); res[f"{tag}_brier"] = float(np.mean((pc_ - yb) ** 2))
                    mets(predict(te, Vn), y[te], "natural")
                    tc = te[complete[te]]; pc = predict(tc, Vn); mets(pc, y[tc], "complete")
                    hr = np.random.default_rng(a.seed * 10 + fold + 7).random(len(tc)) < 0.5
                    Vi = Vn.copy(); Vi[tc[hr]] = Vm[tc[hr]]; mets(predict(tc, Vi), y[tc], "indepmask")
                    Vr = Vn.copy(); cr = tc[np.isin(y[tc], CANCER)]; Vr[cr] = Vm[cr]; mets(predict(tc, Vr), y[tc], "reversed")
                    pm = predict(tc, Vm); canc = np.isin(y[tc], CANCER); hit = canc & is_c(pc)
                    res["flip"] = float((~is_c(pm[hit])).mean()); res["hidden_all_cancer_auc"] = roc_auc_score(canc, pcancer(pm))
                    dl = logit(pcancer(pm)) - logit(pcancer(pc))
                    res["dlogit_cancer"] = float(dl[canc].mean()); res["dlogit_benign"] = float(dl[~canc].mean()); res["dlogit_all"] = float(dl.mean())
                    row = dict(exp=a.exp, method=meth, regime=reg, fold=fold, s=s, n_train=len(tr), m_benign=float(mb), m_cancer=float(mc),
                               pred_shift=float(-np.log(max(mb, 1e-9) / max(mc, 1e-9))) if mc > 0 else float("-inf"),
                               val_bacc=float(best), sec=round(time.time() - t0, 1), **{k: float(v) for k, v in res.items()})
                    print(json.dumps(row), flush=True); open(f"{a.out}/runs.jsonl", "a").write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
