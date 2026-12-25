"""Download ISIC 2019 (j-shen/ISIC2019-256-train HF copy: images + age, sex, site, lesion_id, labels),
resize to 224 and write images224.npy (uint8) + metadata.csv."""
import pathfix  # noqa
import io, os, sys, glob, numpy as np, pandas as pd, pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import snapshot_download
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); S = 224
p = snapshot_download("j-shen/ISIC2019-256-train", repo_type="dataset", allow_patterns=["data/*"],
                      cache_dir=os.path.join(OUT, "hfcache"), etag_timeout=60)
files = sorted(glob.glob(os.path.join(p, "data", "*.parquet"))); print(len(files), "shards", flush=True)
n = sum(pq.ParquetFile(f).metadata.num_rows for f in files); print("rows", n, flush=True)
X = np.lib.format.open_memmap(os.path.join(OUT, "images224.npy"), mode="w+", dtype=np.uint8, shape=(n, S, S, 3))
metas, k = [], 0
for f in files:
    t = pq.read_table(f).to_pandas()
    for b in t["image"]:
        im = Image.open(io.BytesIO(b["bytes"])).convert("RGB"); w, h = im.size; m = max(w, h)
        sq = Image.new("RGB", (m, m)); sq.paste(im, ((m - w) // 2, (m - h) // 2))
        X[k] = np.asarray(sq.resize((S, S), Image.BICUBIC), dtype=np.uint8); k += 1
    metas.append(t.drop(columns=["image"])); print("shard done", f[-30:], k, flush=True)
X.flush(); pd.concat(metas).to_csv(os.path.join(OUT, "metadata.csv"), index=False); print("done", k, flush=True)
