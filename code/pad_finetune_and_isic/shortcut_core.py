"""Subset of fusion.py and run_shortcut.py needed for the end-to-end audit (identical code)."""
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

CANCER = [1, 2, 4]; NCLS = 6
DROP = {"image_id", "patient_id", "lesion_id", "diagnostic", "label", "biopsed"}
NUM = ["age", "diameter_1", "diameter_2"]
MISS_FIELDS = ["smoke", "drink", "background_father", "background_mother", "pesticide", "gender", "skin_cancer_history",
               "cancer_history", "has_piped_water", "has_sewage_system", "fitspatrick", "diameter_1", "diameter_2"]


class ClinEnc(nn.Module):
    def __init__(self, d_in, D, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, D), nn.BatchNorm1d(D), nn.ReLU(), nn.Dropout(p))
    def forward(self, v): return self.net(v)


class Trunk(nn.Module):
    def __init__(self, C=1024, D=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(C, D, 1, bias=False), nn.BatchNorm2d(D), nn.ReLU())
        self.block = nn.Sequential(nn.Conv2d(D, D, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(D), nn.ReLU())


class FiLM(nn.Module):
    def __init__(self, D):
        super().__init__(); self.gb = nn.Linear(D, 2 * D)
        nn.init.zeros_(self.gb.weight); nn.init.zeros_(self.gb.bias)
    def forward(self, T, g, v):
        gm, bt = self.gb(g).chunk(2, -1)
        return T * (1 + gm[..., None, None]) + bt[..., None, None]


class MetaBlock(nn.Module):
    def __init__(self, D):
        super().__init__(); self.f = nn.Linear(D, D); self.h = nn.Linear(D, D)
    def forward(self, T, g, v):
        return torch.sigmoid(torch.tanh(T * self.f(g)[..., None, None]) + self.h(g)[..., None, None])


INTER = {"film": FiLM, "metablock": MetaBlock}


class Model(nn.Module):
    def __init__(self, method, d_in, n_cls, D=128):
        super().__init__()
        self.method = method
        if method != "clin": self.trunk = Trunk(D=D)
        if method != "img": self.cenc = ClinEnc(d_in, D)
        if method in INTER: self.fuse = INTER[method](D)
        head_in = 2 * D if method == "concat" else D
        self.drop = nn.Dropout(0.3); self.head = nn.Linear(head_in, n_cls)
    def features(self, x, v):
        if self.method == "clin": return self.cenc(v)
        T = self.trunk.stem(x)
        g = self.cenc(v) if self.method != "img" else None
        if hasattr(self, "fuse"): T = self.fuse(T, g, v)
        z = self.trunk.block(T).mean((2, 3))
        if self.method == "concat": z = torch.cat([z, g], 1)
        return z
    def forward(self, x, v):
        return self.head(self.drop(self.features(x, v)))


class ClinEncoder:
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
                parts.append(np.nan_to_num((x.values - mu) / sd))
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
    mets(predict(tc, V_rev), y[tc], "reversed")
    pm = predict(tc, Vm)
    canc = np.isin(y[tc], CANCER); hit = canc & is_cancer_pred(pc)
    out["flip"] = float((~is_cancer_pred(pm[hit])).mean()) if hit.any() else float("nan")
    out["dp_cancer"] = float((pcancer(pm) - pcancer(pc))[canc].mean())
    out["dp_benign"] = float((pcancer(pm) - pcancer(pc))[~canc].mean())
    out["hidden_all_cancer_auc"] = roc_auc_score(canc, pcancer(pm))
    yb = canc.astype(float); out["hidden_all_brier"] = float(np.mean((pcancer(pm) - yb) ** 2)); out["hidden_all_ece"] = bin_ece(pcancer(pm), yb)
    if keep is not None: keep.update(hidden_all=pm, te=te, tc=tc, hide_mask=hide)
    return {k: float(v) for k, v in out.items()}
