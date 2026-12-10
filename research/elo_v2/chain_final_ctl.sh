#!/bin/bash
# After fleet job lichess-final4 finishes: collect, assemble, then the rating experiment and Lichess analyses with final_ctl
# (EXP-20261209-control-prod). Alternatives: D' original model, D'2 without search, D'3 final_sf (search inputs, labels).
set -e; cd "$(dirname "$0")/../.."
until python3 research/fleet/efleet.py status lichess-final4 2>&1 | head -1 | grep -q "1207/1207 done"; do sleep 60; done
D=/private/tmp/claude-501/s/107571790729/scratchpad/lichess-final4
python3 research/fleet/efleet.py collect lichess-final4 $D
python3 research/elo_v2/assemble_fleet.py $D raw_final_ctl_blend_all.npy
echo "assembled $(date)"
python3 research/elo_v2/run_all.py --scorer final_ctl --proxy v1,final_bo,final_sf > research/elo_v2/final_ctl_run.out 2>&1
cp research/elo_v2/out/final_ctl/disagreement_game_split.pdf paper/figures/final_rating_disagreement.pdf 2>/dev/null || true
python3 research/elo_v2/holdout_eval.py --scorer final_ctl --proxy v1,final_bo,final_sf --prefix oct_ > research/elo_v2/final_ctl_holdout.out 2>&1
ELOCATOR_SPLIT=v2 python3 research/paper_figs/make_figs_lichess.py final_ctl > research/paper_figs/lichess_final_ctl.out 2>&1
python3 research/elo_v2/run_all.py --scorer final_ctl --proxy v1,final_bo,final_sf --units lichess --skip-player-split --skip-multigame > research/elo_v2/final_ctl_lichessunits.out 2>&1
echo CHAIN DONE $(date)
