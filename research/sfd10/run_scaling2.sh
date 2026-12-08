#!/bin/bash
# Data scaling with the Stockfish columns, run closer to convergence (lr 0.1, up to 6,000 trees chosen by VAL Spearman):
# the 2,500-tree arms (run_scaling.sh) were still rising at the cap, which favors the smaller training sets.
cd "$(dirname "$0")"; export ELOCATOR_SPLIT=v2
while pgrep -f "shap_final.py|score_v3.py" > /dev/null; do sleep 30; done
run() { python3 train_arm.py "$@" --threads 4 --lr 0.1 --n 6000 --every 500 > "arm_$1.log" 2>&1; }
run sfc_frac025 --sf all --subset frac0.25 & run sfc_frac05 --sf all --subset frac0.5 & wait
run sfc_orig --sf all --subset orig & run sfc_all --sf all & wait
echo ALL DONE
