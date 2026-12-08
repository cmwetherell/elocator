"""Minimal EC2 spot runner for the NN search (pattern from ~/dev/bg/train/ec2_train.py, read only).

  python3 ec2.py upload-data                       # zstd data/ files -> s3://elocator-data/nn-search/data/
  python3 ec2.py launch --run R --queue q.txt --max-min 150 [--type g6.xlarge] [--az eu-west-3c]
  python3 ec2.py ls                                # Project=elocator instances in REGION
  python3 ec2.py collect --run R                   # s3 out/ -> research/nn_search/runs/R/
  python3 ec2.py kill --run R | --all              # terminate only Project=elocator (+ run) instances

Each queue line is the argument string of one train_nn.py run, executed in order on one instance. The code is
pinned: train_nn.py is uploaded to runs/R/ with its sha256, which the instance checks before running.
Safety: spot one-time, terminate on shutdown, `shutdown -h +max-min` first thing in user data, tags
Project=elocator and Name=elocator-nn-<run>.
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

D = Path(__file__).resolve().parent
import os
REGION = os.environ.get("NN_REGION", "eu-west-3"); BUCKET = "elocator-data"; PFX = "nn-search"
AMI_NAME = "Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.11 (Ubuntu 24.04)*"
PROFILE = "bg-datagen-ec2"  # existing instance profile with s3 access to elocator-data (not modified)
# NN_DATA=v2 selects dataset v2 (EXP-20261207-sf19-relabel-nn): local data_v2/, s3 prefix nn-search/data_v2/
# NN_DATA=v3 (EXP-20261208-nn-sf): dataset v2 plus the Stockfish inputs sf31.npy / sf31_norm.npz (build_data_v3.py), same prefix
DATA_V = os.environ.get("NN_DATA", "v1")
DATA_DIR, DATA_PFX = ("data", "data") if DATA_V == "v1" else ("data_v2", "data_v2")
DATA_FILES = {"v1": ["enc.npz", "feats42.npy", "y.npy", "split_v1.npz", "gbm42_oof.npy"],
              "v2": ["enc.npz", "feats42.npy", "y.npy", "split_v2.npz"],
              "v3": ["enc.npz", "feats42.npy", "y.npy", "split_v2.npz", "sf31.npy", "sf31_norm.npz"]}[DATA_V]
UPLOAD_ONLY = os.environ.get("NN_UPLOAD_ONLY", "")  # comma list: upload just these files (the rest are already in s3)


def aws(args, region=REGION, check=True):
    r = subprocess.run(["aws", *args, "--region", region], capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"aws {' '.join(args[:3])} failed: {r.stderr}")
    return r.stdout


def upload_data():
    for f in DATA_FILES:
        if UPLOAD_ONLY and f not in UPLOAD_ONLY.split(","):
            continue
        p = D / DATA_DIR / f
        if not p.exists():
            print("skip (missing)", f); continue
        z = Path(f"/private/tmp/claude-501/s/107571790729/scratchpad/{f}.zst")
        subprocess.run(["zstd", "-q", "-f", "-T8", "-3", str(p), "-o", str(z)], check=True)
        subprocess.run(["aws", "s3", "cp", "--quiet", str(z), f"s3://{BUCKET}/{PFX}/{DATA_PFX}/{f}.zst"], check=True)
        print(f"uploaded {f} ({z.stat().st_size/1e6:.0f} MB)"); z.unlink()


BOOT = r"""#!/bin/bash
shutdown -h +__MAX__
exec > >(tee -a /var/log/nn.log) 2>&1
export HOME=/root
R=s3://__B__/__P__/runs/__RUN__
md() { local t; t=$(curl -sX PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
  curl -sf -H "X-aws-ec2-metadata-token: $t" http://169.254.169.254/latest/meta-data/$1; }
IID=$(md instance-id)
W=/opt/w; mkdir -p $W/data $W/out/logs $W/out/preds
up() { aws s3 cp --quiet /var/log/nn.log $R/log/$IID.log; aws s3 sync --quiet $W/out $R/out/; }
(while true; do sleep 120; echo "{\"t\": $(date +%s)}" | aws s3 cp --quiet - $R/heartbeat_$IID.json; up; done) &
trap 'up; aws s3 cp --quiet - $R/status/DONE_$IID <<< done; sleep 2; shutdown -h now' EXIT
echo "boot $(date -u +%FT%TZ) $IID"
aws s3 cp --quiet $R/train_nn.py $W/train_nn.py; aws s3 cp --quiet $R/queue.txt $W/queue.txt
[ "$(sha256sum $W/train_nn.py | cut -d' ' -f1)" = "__SHA__" ] || { echo "FATAL sha mismatch"; exit 1; }
command -v zstd > /dev/null || { apt-get -o DPkg::Lock::Timeout=300 update -qq; apt-get -o DPkg::Lock::Timeout=300 install -y -qq zstd > /dev/null; }
P=""; for f in __FILES__; do (aws s3 cp --quiet s3://__B__/__P__/__DP__/$f.zst - | zstd -dq -o $W/data/$f) & P="$P $!"; done; wait $P
ls -la $W/data
source /opt/pytorch/bin/activate 2>/dev/null || true; which python; python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import scipy" 2>/dev/null || pip install -q scipy
nvidia-smi --query-gpu=name,memory.total --format=csv
cd $W
while IFS= read -r line; do
  [ -z "$line" ] && continue
  echo "=== $(date -u +%T) $line"
  python -u train_nn.py $line --data $W/data --out $W/out 2>&1 | tee -a $W/out/logs/queue.log
  up
done < $W/queue.txt
echo "queue done $(date -u +%FT%TZ)"
"""


def ami():
    return aws(["ec2", "describe-images", "--owners", "amazon", "--filters", f"Name=name,Values={AMI_NAME}",
                "Name=state,Values=available", "Name=architecture,Values=x86_64", "--query",
                "sort_by(Images,&CreationDate)[-1].ImageId", "--output", "text"]).strip()


def launch(a):
    code = (D / "train_nn.py").read_bytes(); sha = hashlib.sha256(code).hexdigest()
    rp = f"s3://{BUCKET}/{PFX}/runs/{a.run}"
    subprocess.run(["aws", "s3", "cp", "--quiet", str(D / "train_nn.py"), f"{rp}/train_nn.py"], check=True)
    subprocess.run(["aws", "s3", "cp", "--quiet", a.queue, f"{rp}/queue.txt"], check=True)
    ud = (BOOT.replace("__MAX__", str(a.max_min)).replace("__B__", BUCKET).replace("__P__", PFX).replace("__RUN__", a.run)
          .replace("__SHA__", sha).replace("__FILES__", " ".join(DATA_FILES)).replace("__DP__", DATA_PFX))
    tags = (f"ResourceType=instance,Tags=[{{Key=Project,Value=elocator}},{{Key=Name,Value=elocator-nn-{a.run}}}]")
    disks = json.dumps([{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 100, "VolumeType": "gp3", "DeleteOnTermination": True}}])
    args = ["ec2", "run-instances", "--image-id", ami(), "--instance-type", a.type, "--iam-instance-profile", f"Name={PROFILE}",
            "--instance-initiated-shutdown-behavior", "terminate", "--metadata-options", "HttpTokens=required,HttpEndpoint=enabled",
            "--block-device-mappings", disks, "--user-data", ud, "--tag-specifications", tags,
            "--instance-market-options", json.dumps({"MarketType": "spot", "SpotOptions": {"SpotInstanceType": "one-time"}}),
            "--query", "Instances[0].InstanceId", "--output", "text"]
    if a.az:
        args += ["--placement", f"AvailabilityZone={a.az}"]
    iid = aws(args).strip()
    rec = dict(run=a.run, iid=iid, type=a.type, az=a.az, region=REGION, t=time.time(), max_min=a.max_min, sha=sha)
    with open(D / "logs/launches.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


def ls(_=None):
    print(aws(["ec2", "describe-instances", "--filters", "Name=tag:Project,Values=elocator",
               "Name=instance-state-name,Values=pending,running,stopping,shutting-down", "--query",
               "Reservations[].Instances[].[InstanceId,InstanceType,State.Name,LaunchTime,Tags[?Key==`Name`].Value|[0]]",
               "--output", "text"]))


def kill(a):
    flt = ["Name=tag:Project,Values=elocator", "Name=instance-state-name,Values=pending,running"]
    if not a.all:
        flt.append(f"Name=tag:Name,Values=elocator-nn-{a.run}")
    ids = aws(["ec2", "describe-instances", "--filters", *flt, "--query", "Reservations[].Instances[].InstanceId", "--output", "text"]).split()
    if ids:
        print(aws(["ec2", "terminate-instances", "--instance-ids", *ids, "--query", "TerminatingInstances[].InstanceId", "--output", "text"]))
    else:
        print("none")


def collect(a):
    dst = D / "runs" / a.run; dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["aws", "s3", "sync", "--quiet", f"s3://{BUCKET}/{PFX}/runs/{a.run}/", str(dst)], check=True)
    print(subprocess.run(["ls", "-R", str(dst)], capture_output=True, text=True).stdout[-1500:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--run"); ap.add_argument("--queue")
    ap.add_argument("--max-min", type=int, default=150); ap.add_argument("--type", default="g6.xlarge"); ap.add_argument("--az", default=None)
    ap.add_argument("--all", action="store_true"); a = ap.parse_args()
    {"upload-data": lambda a: upload_data(), "launch": launch, "ls": ls, "kill": kill, "collect": collect}[a.cmd](a)
