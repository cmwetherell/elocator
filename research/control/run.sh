#!/bin/bash
cd "$(dirname "$0")"; export ELOCATOR_SPLIT=v2
python3 distill.py teacher 0 > log_t0.txt 2>&1 & python3 distill.py teacher 1 > log_t1.txt 2>&1 & wait
python3 distill.py targets > log_targets.txt 2>&1 || exit 1
python3 distill.py student scr > log_scr.txt 2>&1 & python3 distill.py student unscr > log_unscr.txt 2>&1 & python3 distill.py eval > log_eval.txt 2>&1 & wait
echo CONTROL DONE
