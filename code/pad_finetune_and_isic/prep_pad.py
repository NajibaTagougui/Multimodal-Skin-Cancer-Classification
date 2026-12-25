"""Download PAD-UFES-20 (chehablab HF mirror, CC BY 4.0) shard by shard (resumable),
pad-to-square + resize to 224, then merge into images224.npy + metadata.csv."""
import os as _os, pathlib as _pl
try:  # Python 3.10: pathlib binds os.mkdir as a method; keep whatever os.mkdir is, but bind it as a staticmethod
    if hasattr(_pl, "_NormalAccessor"): _pl._NormalAccessor.mkdir = staticmethod(lambda p, mode=0o777: _os.mkdir(p, mode))
except Exception: pass
import io, os, sys, numpy as np, pandas as pd, pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import hf_hub_download
OUT = sys.argv[1]; S = 224; os.makedirs(f"{OUT}/shards", exist_ok=True); CACHE = os.path.join(OUT, "hfcache")
for k in range(8):
    if os.path.exists(f"{OUT}/shards/{k}.npz"): continue
    p = hf_hub_download("chehablab/PAD-UFES-20", f"data/train-{k:05d}-of-00008.parquet", repo_type="dataset",
                        cache_dir=CACHE, etag_timeout=60)
    t = pq.read_table(p).to_pandas(); imgs = []
    for b in t["image"]:
        im = Image.open(io.BytesIO(b["bytes"])).convert("RGB"); w, h = im.size; m = max(w, h)
        sq = Image.new("RGB", (m, m)); sq.paste(im, ((m - w) // 2, (m - h) // 2))
        imgs.append(np.asarray(sq.resize((S, S), Image.BICUBIC), dtype=np.uint8))
    t.drop(columns=["image"]).to_csv(f"{OUT}/shards/{k}.csv", index=False)
    np.savez(f"{OUT}/shards/{k}.npz", x=np.stack(imgs)); print("shard", k, flush=True)
np.save(f"{OUT}/images224.npy", np.concatenate([np.load(f"{OUT}/shards/{k}.npz")["x"] for k in range(8)]))
pd.concat([pd.read_csv(f"{OUT}/shards/{k}.csv", dtype=str, keep_default_na=False) for k in range(8)]).to_csv(f"{OUT}/metadata.csv", index=False)
print("done", flush=True)
