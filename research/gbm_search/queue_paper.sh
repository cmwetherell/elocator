#!/bin/bash
# Baselines and the data-scaling arms for the paper, all on split_v2 with trees chosen by val Spearman (EXP-20261207-paper-baselines).
cd /Users/caleb/dev/elocator; export ELOCATOR_SPLIT=v2
run() { python3 research/gbm_search/gbm_long.py "$@" --threads 3 > research/gbm_search/$1.log 2>&1; echo "done $1"; }
(run p2_simple9 --cols simple9 --lr 0.05 --n 3000 --every 150 --leaves 63; run p2_board42 --cols board42 --lr 0.05 --n 3000 --every 150) &
(run p2_board74 --cols board74 --lr 0.05 --n 3000 --every 150; run p2_maia53 --cols maia53 --lr 0.05 --n 3000 --every 150) &
(run p2_frac025 --subset frac0.25 --lr 0.05 --n 2500 --every 125; run p2_frac05 --subset frac0.5 --lr 0.05 --n 2500 --every 125; run p2_orig --subset orig --lr 0.05 --n 2500 --every 125) &
wait; echo ALL-DONE
