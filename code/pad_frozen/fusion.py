"""Image–clinical fusion modules on a shared trunk.

Input to every image model: cached ResNet-50 layer3 maps (B, 1024, 14, 14).
Trainable trunk:  stem = 1x1 conv 1024->D + BN + ReLU   -> tokens T (B, D, 14, 14)
                  [intermediate fusion is applied to T here]
                  block = 3x3 conv D->D stride 2 + BN + ReLU -> GAP -> (late fusion) -> linear
All fusion methods share the same trunk and clinical encoder, so differences
come from *how* clinical information enters the network.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F


class ClinEnc(nn.Module):
    """Clinical vector -> embedding g (B, D)."""
    def __init__(self, d_in, D, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, D), nn.BatchNorm1d(D), nn.ReLU(), nn.Dropout(p))
    def forward(self, v): return self.net(v)


class Trunk(nn.Module):
    def __init__(self, C=1024, D=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(C, D, 1, bias=False), nn.BatchNorm2d(D), nn.ReLU())
        self.block = nn.Sequential(nn.Conv2d(D, D, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(D), nn.ReLU())


# ---------------- intermediate fusion operators: f(T, g, v) -> T' ----------------
class FiLM(nn.Module):
    """Perez et al. 2018: T' = (1+gamma(g)) * T + beta(g)."""
    def __init__(self, D):
        super().__init__(); self.gb = nn.Linear(D, 2 * D)
        nn.init.zeros_(self.gb.weight); nn.init.zeros_(self.gb.bias)
    def forward(self, T, g, v):
        gm, bt = self.gb(g).chunk(2, -1)
        return T * (1 + gm[..., None, None]) + bt[..., None, None]


class MetaBlock(nn.Module):
    """Pacheco & Krohling 2021 (IEEE JBHI): T' = sigmoid(tanh(T * f(m)) + h(m))."""
    def __init__(self, D):
        super().__init__(); self.f = nn.Linear(D, D); self.h = nn.Linear(D, D)
    def forward(self, T, g, v):
        return torch.sigmoid(torch.tanh(T * self.f(g)[..., None, None]) + self.h(g)[..., None, None])


class ChannelGate(nn.Module):
    """T' = T * sigmoid(W g)  — what single-key CAG collapses to (softmax over 1 key = 1)."""
    def __init__(self, D):
        super().__init__(); self.w = nn.Linear(D, D)
    def forward(self, T, g, v): return T * torch.sigmoid(self.w(g))[..., None, None]


class CAGPaper(nn.Module):
    """CAG exactly as in the manuscript (Eqs. 3–8): one guide token, softmax over the key axis.
    With a single key, A == 1, so Omega = V broadcast: equivalent to a channel gate."""
    def __init__(self, D):
        super().__init__(); self.q = nn.Linear(D, D); self.k = nn.Linear(D, D); self.v = nn.Linear(D, D)
    def forward(self, T, g, v):
        B, D, H, W = T.shape; t = T.flatten(2).transpose(1, 2)            # B,N,D
        Q, K, V = self.q(t), self.k(g)[:, None], self.v(g)[:, None]       # B,N,D / B,1,D
        A = torch.softmax(Q @ K.transpose(1, 2) / math.sqrt(D), dim=-1)   # B,N,1  (all ones)
        Om = (A @ V).transpose(1, 2).reshape(B, D, H, W)
        return T * torch.sigmoid(Om)


class CAGSpatial(nn.Module):
    """Proposed fix: softmax over the N spatial tokens (rescaled by N so mean weight = 1),
    giving a *spatially varying* gate driven by the clinical guide:
        a_n = N * softmax_n(q_n . k / sqrt(D)),  T'_n = T_n * sigmoid(a_n * v + b)."""
    def __init__(self, D):
        super().__init__(); self.q = nn.Linear(D, D); self.k = nn.Linear(D, D); self.v = nn.Linear(D, D)
    def forward(self, T, g, v):
        B, D, H, W = T.shape; N = H * W; t = T.flatten(2).transpose(1, 2)
        Q, K, V = self.q(t), self.k(g)[:, None], self.v(g)[:, None]
        a = N * torch.softmax((Q @ K.transpose(1, 2)).squeeze(-1) / math.sqrt(D), dim=1)  # B,N
        Om = (a[..., None] * V).transpose(1, 2).reshape(B, D, H, W)
        return T * torch.sigmoid(Om)


class TokenXAttn(nn.Module):
    """Standard cross-attention: each clinical feature is its own token (feature tokenizer),
    image tokens attend to clinical tokens, residual + LayerNorm."""
    def __init__(self, D, d_in, heads=4):
        super().__init__()
        self.emb = nn.Parameter(torch.randn(d_in, D) * 0.02); self.bias = nn.Parameter(torch.zeros(d_in, D))
        self.att = nn.MultiheadAttention(D, heads, batch_first=True); self.ln = nn.LayerNorm(D)
    def forward(self, T, g, v):
        B, D, H, W = T.shape; t = T.flatten(2).transpose(1, 2)
        ctok = v[..., None] * self.emb + self.bias                         # B,d_in,D
        o, _ = self.att(t, ctok, ctok)
        return self.ln(t + o).transpose(1, 2).reshape(B, D, H, W)


INTER = {"film": FiLM, "metablock": MetaBlock, "gate": ChannelGate, "cag_paper": CAGPaper, "cag_spatial": CAGSpatial}


class Model(nn.Module):
    """method in {img, clin, concat, film, metablock, gate, cag_paper, cag_spatial, xattn}"""
    def __init__(self, method, d_in, n_cls, D=128):
        super().__init__()
        self.method = method
        if method != "clin": self.trunk = Trunk(D=D)
        if method != "img": self.cenc = ClinEnc(d_in, D)
        if method in INTER: self.fuse = INTER[method](D)
        if method == "xattn": self.fuse = TokenXAttn(D, d_in)
        head_in = 2 * D if method == "concat" else D
        self.drop = nn.Dropout(0.3); self.head = nn.Linear(head_in, n_cls)

    def features(self, x, v):
        """Fused representation z just before the classifier (used by the invariance adversary)."""
        if self.method == "clin": return self.cenc(v)
        T = self.trunk.stem(x)
        g = self.cenc(v) if self.method != "img" else None
        if hasattr(self, "fuse"): T = self.fuse(T, g, v)
        z = self.trunk.block(T).mean((2, 3))
        if self.method == "concat": z = torch.cat([z, g], 1)
        return z

    def forward(self, x, v, return_z=False):
        z = self.features(x, v); out = self.head(self.drop(z))
        return (out, z) if return_z else out
