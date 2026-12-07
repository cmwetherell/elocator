"""Pull finished runs from S3 and register them in the harness (val-selected epoch; notes from the run log).
  python3 register.py RUN [RUN ...]   (registers every preds/*.npz not yet in results.jsonl)"""
import json, subprocess, sys, shutil
from pathlib import Path
D = Path(__file__).resolve().parent; H = D.parent / "harness"
done = {json.loads(l)["name"] for l in open(H / "results.jsonl")}
for run in sys.argv[1:]:
    dst = D / "runs" / run
    subprocess.run(["aws", "s3", "cp", "--recursive", "--quiet", f"s3://elocator-data/nn-search/runs/{run}/out/", str(dst)], check=True)
    for p in sorted((dst / "preds").glob("*.npz")):
        name = p.stem; lg = dst / "logs" / f"{name}.json"
        if name in done or not lg.exists():
            continue
        L = json.load(open(lg)); a = L["args"]
        keys = ["arch", "planes", "feats", "loss", "frame", "pool", "ch", "blocks", "d", "layers", "epochs", "lr", "wd", "drop", "hflip", "frac", "seed", "offset", "split_file", "weights"]
        notes = (f"NN track: " + " ".join(f"{k}={a.get(k)}" for k in keys if k in a) +
                 f"; best val spearman {L['best_val_spearman']:.4f} at epoch {L['best_epoch']}; n_train={L['n_train']}; params={L['params']}; run {run}")
        shutil.copy(p, H / "preds" / p.name)
        r = subprocess.run(["python3", str(H / "harness.py"), "eval", name, "--notes", notes], capture_output=True, text=True)
        print(name, "registered" if r.returncode == 0 else r.stderr[-500:], flush=True)
