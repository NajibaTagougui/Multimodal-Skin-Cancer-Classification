"""End-to-end shortcut audit: ResNet-50 fine-tuned with the fusion head; same regimes, splits, test conditions and
metrics as the frozen-feature audit (run_shortcut.py). Ported from train_e2e_shortcut.py."""
import pathfix  # noqa: F401  (Python 3.10 pathlib binding fix)
import argparse, json, os, time, numpy as np, pandas as pd, torch, torch.nn as nn, timm
import torchvision.transforms.v2 as T
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import balanced_accuracy_score
from shortcut_core import Model, ClinEncoder, hide_history, evaluate, NCLS

STRIDE16 = {"resnet": 3, "convnext": 2}


class E2E(nn.Module):
    def __init__(self, backbone, method, d_in):
        super().__init__()
        idx = STRIDE16["convnext" if "convnext" in backbone else "resnet"]
        self.bb = timm.create_model(backbone, pretrained=True, features_only=True, out_indices=(idx,))
        c = self.bb.feature_info.channels()[0]
        self.head = Model(method, d_in, NCLS)
        if c != 1024:
            D = self.head.trunk.stem[0].out_channels
            self.head.trunk.stem[0] = nn.Conv2d(c, D, 1, bias=False)
        self.method = method

    def forward(self, x, v):
        return self.head(self.bb(x)[0] if self.method != "clin" else None, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--backbone", default="resnet50.a1_in1k")
    ap.add_argument("--methods", nargs="+", required=True); ap.add_argument("--regimes", nargs="+", default=["nat", "lbma"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0]); ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr_bb", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)
    torch.backends.cudnn.benchmark = True
    done = set()
    if os.path.exists(f"{a.out}/runs.jsonl"):
        for l in open(f"{a.out}/runs.jsonl"):
            d = json.loads(l); done.add((d["method"], d["regime"], d["fold"], d["seed"]))

    meta = pd.read_csv(f"{a.data}/metadata.csv", dtype=str, keep_default_na=False)
    y = meta["label"].astype(int).values; groups = meta["patient_id"].values
    missing = (meta["smoke"] == "").values; complete = ~missing
    Xt = torch.from_numpy(np.load(f"{a.data}/images224.npy")).permute(0, 3, 1, 2).contiguous()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    aug = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                     T.RandomRotation(30), T.ColorJitter(0.2, 0.2, 0.2, 0.02)])

    for seed in a.seeds:
        skf = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for fold, (trva, te) in enumerate(skf.split(np.zeros(len(y)), y, groups)):
            if fold not in a.folds: continue
            tr_i, va_i = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed + fold).split(trva, y[trva], groups[trva]))
            tr, va = trva[tr_i], trva[va_i]
            fit_rows = pd.concat([meta.iloc[tr], hide_history(meta.iloc[tr[:1]])])
            for reg in a.regimes:
                enc = ClinEncoder(impute=reg == "noflag", group_flag=reg == "flags").fit(fit_rows)
                Vn, Vm = enc.transform(meta), enc.transform(hide_history(meta))
                Vn_t, Vm_t = torch.from_numpy(Vn).to(dev), torch.from_numpy(Vm).to(dev)
                m_c = np.array([missing[tr][y[tr] == c].mean() for c in range(NCLS)]); r = m_c.max()
                q_c = np.where(m_c < 1, (r - m_c) / np.maximum(1 - m_c, 1e-6), 0.0)
                p_drop = float(reg[4:]) if reg.startswith("drop") else 0.0
                for m in a.methods:
                    if (m, reg, fold, seed) in done: print("skip", m, reg, fold, seed, flush=True); continue
                    torch.manual_seed(seed * 10 + fold); rng = np.random.default_rng(seed * 10 + fold); t0 = time.time()
                    net = E2E(a.backbone, m, Vn.shape[1]).to(dev)
                    opt = torch.optim.AdamW([{"params": net.bb.parameters(), "lr": a.lr_bb},
                                             {"params": net.head.parameters(), "lr": a.lr_head}], weight_decay=1e-4)
                    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
                    cnt = np.bincount(y[tr], minlength=NCLS)
                    w = torch.tensor(cnt.sum() / (NCLS * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
                    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05); yt = torch.from_numpy(y).long().to(dev)
                    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

                    def predict(idx, V):
                        net.eval(); Vt = torch.from_numpy(V).to(dev); ps = []
                        with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
                            for i in range(0, len(idx), 128):
                                b = idx[i:i + 128]; x = (Xt[b].to(dev).float() / 255 - mean) / std
                                p = (torch.softmax(net(x, Vt[b]), 1) + torch.softmax(net(torch.flip(x, [3]), Vt[b]), 1)) / 2
                                ps.append(p.float().cpu().numpy())
                        return np.concatenate(ps)

                    best, state = -1, None
                    for ep in range(a.epochs):
                        net.train(); hide = np.zeros(len(y), bool)
                        if reg.startswith("lbma"):
                            hide[tr] = complete[tr] & (rng.random(len(tr)) < q_c[y[tr]])
                        elif p_drop > 0: hide[tr] = complete[tr] & (rng.random(len(tr)) < p_drop)
                        tr_ep = tr[complete[tr]] if reg == "cc" else tr
                        perm = rng.permutation(tr_ep); hide_t = torch.from_numpy(hide).to(dev)
                        for i in range(0, len(perm), a.bs):
                            b = perm[i:i + a.bs]
                            if len(b) < 2: continue
                            x = (aug(Xt[b].to(dev)).float() / 255 - mean) / std
                            V = torch.where(hide_t[b][:, None], Vm_t[b], Vn_t[b])
                            with torch.autocast(dev, enabled=dev == "cuda"): loss = lossf(net(x, V), yt[b])
                            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                        sch.step()
                        vb = balanced_accuracy_score(y[va], predict(va, Vn).argmax(1))
                        if vb > best: best, state = vb, {k: v.detach().clone() for k, v in net.state_dict().items()}
                    net.load_state_dict(state)
                    keep = {}
                    res = evaluate(predict, te, y, Vn, Vm, complete, np.random.default_rng(seed * 10 + fold + 7), keep)
                    row = dict(exp="audit_e2e", backbone=a.backbone, method=m, regime=reg, fold=fold, seed=seed,
                               epochs=a.epochs, lbma_target=float(r), val_bacc=float(best), sec=round(time.time() - t0, 1), **res)
                    print(json.dumps(row), flush=True); open(f"{a.out}/runs.jsonl", "a").write(json.dumps(row) + "\n")
                    np.savez_compressed(f"{a.out}/probs_{m}_{reg}_k{fold}_seed{seed}.npz", y=y, **keep)
                    del net, opt, state; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
