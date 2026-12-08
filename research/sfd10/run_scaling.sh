#!/bin/bash
# EXP-20261208-final-sf follow-ups: data scaling with the Stockfish columns, and a search-only GBM (run after the final GBMs).
cd "$(dirname "$0")"; export ELOCATOR_SPLIT=v2
while pgrep -f "train_arm.py sf_final" > /dev/null; do sleep 30; done
run() { python3 train_arm.py "$@" --threads 4 > "arm_$1.log" 2>&1; }
run sf_frac025 --sf all --subset frac0.25 & run sf_frac05 --sf all --subset frac0.5 & wait
run sf_orig --sf all --subset orig & run sf_searchonly --sf all --sf-only & wait
echo ALL DONE
