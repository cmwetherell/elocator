#!/bin/bash
# Chains the full SF19 relabel: wait for the 8 sampler parts, merge (first occurrence in shuffled order wins),
# chunk into 250-row files, create fleet job sf19-relabel-all, start the autoscaler. Log: research/fleet/logs/relabel-all.chain.log
set -euo pipefail
cd /Users/caleb/dev/elocator
while pgrep -f sample_all_relabel.py > /dev/null; do sleep 30; done
n=$(ls research/fleet/staging/allrelabel/part_*.jsonl | wc -l | tr -d ' ')
[ "$n" = 8 ] || { echo "only $n of 8 sampler parts; not launching"; exit 1; }
python3 - <<'PY'
import json, glob, os, shutil
rows = [json.loads(l) for f in sorted(glob.glob("research/fleet/staging/allrelabel/part_*.jsonl")) for l in open(f)]
rows.sort(key=lambda r: r["p"]); seen, out = set(), []
for r in rows:
    if r["fen"] not in seen: seen.add(r["fen"]); out.append(r)
d = "research/fleet/staging/relabelall_chunks"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
for c in range(0, len(out), 250):
    with open(f"{d}/chunk_{c // 250:05d}.jsonl", "w") as w:
        for r in out[c:c + 250]: w.write(json.dumps(r) + "\n")
json.dump({"rows": len(out), "chunks": (len(out) + 249) // 250}, open("research/fleet/staging/relabelall_meta.json", "w"))
print(f"merged {len(rows)} -> {len(out)} unique rows, {(len(out) + 249) // 250} chunks", flush=True)
PY
NCH=$(python3 -c "import json;print(json.load(open('research/fleet/staging/relabelall_meta.json'))['chunks'])")
tar czf research/fleet/staging/relabelall_chunks.tgz -C research/fleet/staging/relabelall_chunks .
sed 's/testrel_chunks.tgz/relabelall_chunks.tgz/g' research/fleet/jobs/setup_testrel.sh > research/fleet/jobs/setup_relabelall.sh
python3 research/fleet/efleet.py create sf19-relabel-all --n-chunks $NCH \
  --cmd 'python research/fleet/jobs/sf_label_chunk.py {inputs}/chunk_{chunk:05d}.jsonl {out} /opt/el/stockfish 20 10' \
  --inputs research/fleet/staging/relabelall_chunks.tgz --setup research/fleet/jobs/setup_relabelall.sh \
  --est-chunk-s 1000 --lease-s 2700 --notes "SF19 D20/10s relabel of all original deduplicated positions (minus the 29,310 already done in sf19-testrel); EXP-20261207-sf19-relabel"
nohup python3 research/fleet/efleet.py autoscale sf19-relabel-all --target-vcpus 768 --budget-usd 13 --max-hours 2.5 --per-pool 2 --interval 90 --run-hours 4 \
  > research/fleet/logs/sf19-relabel-all.autoscale.out 2>&1 &
echo "autoscaler started $(date)"
