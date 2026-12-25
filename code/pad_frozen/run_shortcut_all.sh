#!/bin/bash
R=../../results/pad_frozen
python3 run_shortcut.py --exp audit --methods img clin concat film metablock --regimes nat lbma --out $R/shortcut_audit
python3 run_shortcut.py --exp controlled --strengths 0 0.25 0.5 0.75 1 --methods film --regimes nat lbma --out $R/shortcut_controlled
echo ALLDONE
