#!/bin/bash
# Pilot grid on PAD-UFES-20 (CPU). Order: main grid -> shuffled-guide control -> missingness contrast.
set -x
R=../../results/pad_frozen
python3 run_pad.py --complete_only --epochs 20 --fracs 0.1 0.25 1.0 \
  --methods img clin concat film metablock gate cag_paper cag_spatial xattn --out $R/main
python3 run_pad.py --complete_only --epochs 20 --fracs 1.0 --shuffle_guide \
  --methods concat film cag_spatial xattn --out $R/shuffled
python3 run_pad.py --epochs 20 --fracs 1.0 --methods img concat cag_spatial --out $R/fulldata
echo ALLDONE
