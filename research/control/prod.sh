#!/bin/bash
cd "$(dirname "$0")"; export ELOCATOR_SPLIT=v2
python3 prod.py teacher 0 > prod_t0.log 2>&1 & python3 prod.py teacher 1 > prod_t1.log 2>&1 & wait
grep -q "^teacher \[" prod_t0.log && grep -q "^teacher \[" prod_t1.log || { echo TEACHER FAILED; exit 1; }
python3 prod.py targets > prod_targets.log 2>&1 || { echo TARGETS FAILED; exit 1; }
python3 prod.py student 0 > prod_s0.log 2>&1 & python3 prod.py student 1 > prod_s1.log 2>&1 & wait
grep -q "^student \[" prod_s0.log && grep -q "^student \[" prod_s1.log || { echo STUDENT FAILED; exit 1; }
echo PROD DONE
