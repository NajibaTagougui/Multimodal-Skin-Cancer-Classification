"""Cache frozen ImageNet ResNet-50 layer3 feature maps (1024 x 14 x 14) for PAD-UFES-20.
Stores original + horizontally flipped view (cheap augmentation), fp16.
Usage: python extract_feats.py DATA_DIR
"""
import sys, numpy as np, torch, timm

D = sys.argv[1]
torch.set_num_threads(2)
X = np.load(f"{D}/images224.npy", mmap_mode="r")
m = timm.create_model("resnet50.a1_in1k", pretrained=True, features_only=True, out_indices=(3,)).eval()
cfg = m.pretrained_cfg
mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1); std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
out = np.zeros((2, len(X), 1024, 14, 14), dtype=np.float16)
bs = 32
with torch.inference_mode():
    for i in range(0, len(X), bs):
        x = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).permute(0, 3, 1, 2).float() / 255.
        x = (x - mean) / std
        out[0, i:i + bs] = m(x)[0].numpy().astype(np.float16)
        out[1, i:i + bs] = m(torch.flip(x, dims=[3]))[0].numpy().astype(np.float16)
        if i % 320 == 0: print(i, flush=True)
np.save(f"{D}/feats_l3_r50.npy", out)
print("saved", out.shape)
