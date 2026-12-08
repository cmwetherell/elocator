#!/bin/bash
cd "$(dirname "$0")"; export ELOCATOR_SPLIT=v2
run() { python3 train_arm.py sfd10_$1 --sf $1 --threads 4 > arm_$1.log 2>&1; }
run d10 & run static & wait
run d8 & run d6 & wait
run d10_nogap & wait
echo ALL DONE
