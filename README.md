# Supplementary code and results

**Paper:** When Missing Data Means Benign: Detecting and Removing a Hidden Shortcut in Multimodal Skin Cancer Classification
**Authors:** Najiba Tagougui, Monji Kherallah (submitted to *Artificial Intelligence in Medicine*)

This archive holds the code that produced every experiment in the paper and the raw per-run records behind
every reported number. No image data are included: both datasets are public and are downloaded by the prep scripts.

## Contents

```
code/
  pad_frozen/              PAD-UFES-20 with a frozen ImageNet ResNet-50 (main experiments, Sections 6-7.5)
  pad_finetune_and_isic/   ResNet-50 fine-tuned end to end (Section 7.6) and ISIC 2019 replication (Section 7.7)
  figures/                 fig3_audit.py: redraws Figure 3 from the raw run records
results/
  pad_frozen/              raw runs (runs.jsonl, one JSON line per model x fold) and summaries
  pad_finetune/            fine-tuning runs and summaries (Table 5)
  isic2019/                ISIC 2019 natural and controlled runs and summaries (Table 6)
environment/               package versions of the GPU machine
requirements.txt
```

## Code

### `code/pad_frozen/` - PAD-UFES-20, frozen backbone

| Script | What it does |
|---|---|
| `prep_pad.py DATA_DIR` | Downloads PAD-UFES-20 (Hugging Face mirror `chehablab/PAD-UFES-20`, CC BY 4.0), pads to square, resizes to 224 px, writes `images224.npy` and `metadata.csv` |
| `extract_feats.py DATA_DIR` | Caches frozen ImageNet ResNet-50 layer-3 maps (1024 x 14 x 14) for each image and its horizontal flip |
| `fusion.py` | Fusion operators on one shared trainable trunk: image only, clinical only, late concatenation, FiLM, MetaBlock, token cross-attention and others |
| `run_shortcut.py` | **The shortcut audit and all training regimes.** `--exp audit` trains on all 2,298 images and evaluates the five availability conditions, flip rate, AUC, balanced accuracy, Brier score and ECE; `--exp controlled` injects label-dependent missingness of strength s into the complete-history subset. Regimes: `nat` (standard), `lbma` (label-balanced masking, Algorithm 1), `lbma_anneal`, `flags` (explicit availability flag), `noflag` (imputation without indicators), `cc` (complete-case training), `drop0.1`-`drop0.8` (label-agnostic modality dropout), `gdro` (group DRO over (Y, M)), `adv` (conditional adversary). `--val_select robust` selects checkpoints on masked validation data |
| `run_shortcut_all.sh` | Example driver for the audit and the controlled experiment |
| `run_pad.py`, `run_all.sh` | Shortcut-free fusion benchmark on the complete-history subset (training fractions 10/25/100%) |
| `run_tabular.py` | Clinical-only logistic regression and gradient-boosted trees on the same splits |
| `analyze_rev2.py`, `analyze_shortcut.py`, `analyze.py` | Aggregate `runs.jsonl` into the tables (mean +- SD over folds) |

### `code/pad_finetune_and_isic/` - fine-tuned backbone and ISIC 2019 (run on an NVIDIA RTX 4070 laptop GPU)

| Script | What it does |
|---|---|
| `e2e_train.py --data DIR --methods concat film --regimes nat drop0.3 cc lbma --out OUT` | ResNet-50 fine-tuned end to end with the fusion head; same splits, regimes, test conditions and metrics as `run_shortcut.py` |
| `shortcut_core.py` | The subset of `fusion.py` and `run_shortcut.py` needed by the two scripts here (same code) |
| `prep_pad.py DIR`, `prep_isic.py DIR` | Dataset preparation; ISIC 2019 from the Hugging Face copy `j-shen/ISIC2019-256-train` (images with age, sex, anatomical site and lesion id) |
| `isic_audit.py --data DIR --exp natural\|controlled --out OUT [--strengths 0 0.5 1]` | Shortcut audit on ISIC 2019: `natural` uses the naturally missing anatomical site; `controlled` hides age, sex and site for benign training examples with probability s |
| `train_e2e_shortcut.py` | Original GPU version of the audit from which `e2e_train.py` was ported |
| `pathfix.py` | Small compatibility fix for `pathlib` under Python 3.10 on Windows; imported by the scripts here |

## Results: where each reported number comes from

Every `runs.jsonl` holds one JSON line per trained model and test fold, recording its method, regime, fold,
seed and, where relevant, injection strength and checkpoint-selection rule, so the configuration of every run can
be read from the file itself. Tables report means +- SD over the five patient-grouped folds.

| Paper item | Records |
|---|---|
| Table 1 (shortcut-free benchmark, complete-history subset) | `results/pad_frozen/main/`, `rev2/seeds_bench10/` (seeds 1-2), `tabular/` |
| Table 2, Figure 3a-b, Tables S4a-S4c (audit on all images) | `results/pad_frozen/rev2/audit/` |
| Table 3, Figure 4 (baselines and ablation, FiLM) | `results/pad_frozen/rev2/audit/` (regimes other than `nat`/`lbma`) |
| Table 4 (predicted vs measured log-odds shift) | computed from the audit runs in `rev2/audit/` |
| Figure 3c-d, Table S6 (controlled one-sided missingness) | `results/pad_frozen/shortcut_controlled/` |
| Table S7 (two-sided missingness) | `results/pad_frozen/rev2/two_sided/` |
| Table S8 (checkpoint selection on masked validation data) | `results/pad_frozen/rev2/robust_select/` |
| Table S9 (repeated cross-validation seeds) | `results/pad_frozen/rev2/seeds_audit/` |
| Table 5 (fine-tuned backbone) | `results/pad_finetune/` (`e2e_finetune_summary.csv` = mean +- SD) |
| Table 6, Section 7.7 (ISIC 2019) | `results/isic2019/natural/`, `results/isic2019/controlled/` and the summary CSVs |

`results/pad_frozen/rev2/rev2_results.md`, `shortcut_results.md` and `results.md` are the summary tables written by the
analysis scripts; the `log_*.txt` files are the training logs. `results/pad_frozen/earlier_development_runs/` holds
runs from development versions of `run_shortcut.py`; they are superseded by `rev2/` and are not reported in the paper.

## Reproducing

```bash
pip install -r requirements.txt
# PAD-UFES-20, frozen backbone (CPU is enough)
cd code/pad_frozen
python prep_pad.py ../../data/pad
python extract_feats.py ../../data/pad
python run_shortcut.py --exp audit --methods img clin concat film metablock --regimes nat lbma --out ../../results/pad_frozen/rev2/audit
python run_shortcut.py --exp controlled --strengths 0 0.25 0.5 0.75 1 --methods film --regimes nat lbma --out ../../results/pad_frozen/shortcut_controlled
python analyze_rev2.py
# Figure 3
python ../figures/fig3_audit.py
# Fine-tuned backbone and ISIC 2019 (GPU, about 8 GB)
cd ../pad_finetune_and_isic
python prep_pad.py ../../data/pad_e2e && python e2e_train.py --data ../../data/pad_e2e --methods concat film --regimes nat drop0.3 cc lbma --out ../../results/pad_finetune
python prep_isic.py ../../data/isic && python isic_audit.py --data ../../data/isic --exp natural --regimes nat drop0.3 lbma --out ../../results/isic2019/natural
python isic_audit.py --data ../../data/isic --exp controlled --strengths 0 0.5 1 --out ../../results/isic2019/controlled
```

The commands above write into the `results/` folders shipped here; point `--out` elsewhere to keep the published
records. The scripts resume from an existing `runs.jsonl` and skip runs already recorded. Paths inside the scripts
were made relative to this folder layout for distribution; no other change was made to the code that ran, apart
from one docstring in `isic_audit.py`.

## Data and licences

PAD-UFES-20 (Pacheco et al., 2020) is distributed under CC BY 4.0. ISIC 2019 images and metadata are distributed by
the International Skin Imaging Collaboration under CC BY-NC 4.0. Neither dataset is redistributed here.
