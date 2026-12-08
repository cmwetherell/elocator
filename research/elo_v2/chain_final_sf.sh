#!/bin/bash
# After fleet job lichess-final3 finishes: collect, assemble, then run the rating experiment and Lichess analyses with final_sf.
set -e; cd "$(dirname "$0")/../.."
until python3 research/fleet/efleet.py status lichess-final3 2>&1 | head -1 | grep -q "1207/1207 done"; do sleep 60; done
D=/private/tmp/claude-501/s/107571790729/scratchpad/lichess-final3
python3 research/fleet/efleet.py collect lichess-final3 $D
python3 research/elo_v2/assemble_fleet.py $D raw_final_sf_blend_all.npy
python3 research/elo_v2/run_all.py --scorer final_sf --proxy v1,final_bo > research/elo_v2/final_sf_run.out 2>&1
python3 research/elo_v2/holdout_eval.py --scorer final_sf --proxy v1,final_bo --prefix oct_ > research/elo_v2/final_sf_holdout.out 2>&1
python3 research/paper_figs/make_figs_lichess.py final_sf > research/paper_figs/lichess_final_sf.out 2>&1
python3 research/elo_v2/run_all.py --scorer final_sf --proxy v1,final_bo --units lichess --skip-player-split --skip-multigame > research/elo_v2/final_sf_lichessunits.out 2>&1
echo CHAIN DONE
