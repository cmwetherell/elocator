#!/usr/bin/env python3
"""Elocator spot fleet controller (laptop side). Patterned on bg's train/fleet.py, cut down.

    prices                       cheapest Graviton spot offers across regions, ranked by $ per core-equivalent hour
    create JOB --cmd ... --n-chunks N [--inputs F ...] [--setup FILE] [--est-chunk-s S]
                                 upload code bundle, inputs and job.json to s3://elocator-data/fleet/JOB/
    autoscale JOB --target-vcpus V --budget-usd B --max-hours H
                                 keep ~V vCPUs of workers alive until the queue drains or the budget is spent;
                                 re-plans on the cheapest offers every round, at most --per-pool instances per
                                 (AZ, type) pool, and backs off pools that reclaimed us in the last 30 min.
                                 Logs every launch, reclaim and exit to research/fleet/logs/JOB.log.
    status JOB                   chunks done/claimed/failed, live workers, spend, reclaims
    collect JOB DEST             download out/ of every finished chunk
    stop JOB                     write control/stop and terminate the job's instances
    sweep                        terminate Project=elocator fleet instances that are past expiry or silent

Safety: every instance is tagged Project=elocator, ElocatorJob=JOB, ElocatorExpires=<epoch>; it shuts
itself down (terminate on shutdown) at --max-hours; only instances with those tags are ever terminated.
The code bundle is a tarball of research/ (without data outputs) + src/elocator/*.py; its sha256 is in job.json.
"""
import argparse, base64, hashlib, io, json, os, subprocess, sys, tarfile, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
BUCKET, REGION_S3, PROFILE = "elocator-data", "us-east-1", "bg-datagen-ec2"
LOGDIR = Path(__file__).parent / "logs"; LOGDIR.mkdir(exist_ok=True)
# relative per-vCPU throughput for single-threaded Python / Stockfish work (Graviton4 > 3 > 2)
TYPES = {"c8g.4xlarge": (16, 1.25), "c8g.8xlarge": (32, 1.25), "c8g.12xlarge": (48, 1.25), "c8g.16xlarge": (64, 1.25),
         "c8g.24xlarge": (96, 1.25), "c7g.4xlarge": (16, 1.0), "c7g.8xlarge": (32, 1.0), "c7g.12xlarge": (48, 1.0),
         "c7g.16xlarge": (64, 1.0), "m7g.8xlarge": (32, 1.0), "m7g.16xlarge": (64, 1.0), "c6g.8xlarge": (32, 0.8),
         "c6g.16xlarge": (64, 0.8), "m8g.16xlarge": (64, 1.25), "r7g.8xlarge": (32, 1.0),
         # x86: AMD Zen4 c7a/m7a vCPU = a physical core; c6a/c7i/m6a vCPU = a hyperthread (counted at ~0.6)
         "c7a.16xlarge": (64, 1.2), "c7a.24xlarge": (96, 1.2), "c7a.32xlarge": (128, 1.2), "m7a.16xlarge": (64, 1.2),
         "c6a.16xlarge": (64, 0.6), "c6a.24xlarge": (96, 0.6), "c6a.32xlarge": (128, 0.6), "c7i.16xlarge": (64, 0.6)}
X86 = lambda t: t[2] in "ai" and t[:2] in ("c7", "c6", "m7", "m6")


def aws(args, region=None, check=True):
    cmd = ["aws", *args, "--output", "json"] + (["--region", region] if region else [])
    env = dict(os.environ, AWS_MAX_ATTEMPTS="1") if args[:2] == ["ec2", "run-instances"] else None
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"aws {' '.join(args[:3])}: {r.stderr.strip()[:400]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def log(job, msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    if job:
        with open(LOGDIR / f"{job}.log", "a") as f: f.write(line + "\n")


def regions():
    return [r["RegionName"] for r in aws(["ec2", "describe-regions"], region="us-east-1")["Regions"]]


def offers(types=None, regs=None):
    types = types or list(TYPES)
    def one(r):
        try:
            h = aws(["ec2", "describe-spot-price-history", "--instance-types", *types, "--product-descriptions", "Linux/UNIX",
                     "--start-time", time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())], region=r)["SpotPriceHistory"]
        except Exception:
            return []
        return [dict(region=r, az=x["AvailabilityZone"], type=x["InstanceType"], price=float(x["SpotPrice"]),
                     cost=float(x["SpotPrice"]) / (TYPES[x["InstanceType"]][0] * TYPES[x["InstanceType"]][1])) for x in h]
    with ThreadPoolExecutor(16) as ex:
        out = [o for lst in ex.map(one, regs or regions()) for o in lst]
    return sorted(out, key=lambda o: o["cost"])


def spot_quota(region):
    try:
        return int(aws(["service-quotas", "get-service-quota", "--service-code", "ec2", "--quota-code", "L-34B43A08"], region=region)["Quota"]["Value"])
    except Exception:
        return 0


def used_vcpus(region):
    res = aws(["ec2", "describe-instances", "--filters", "Name=instance-state-name,Values=pending,running",
               "Name=instance-lifecycle,Values=spot"], region=region)
    n = 0
    for rv in res.get("Reservations", []):
        for i in rv["Instances"]:
            c = i.get("CpuOptions", {}); n += c.get("CoreCount", 0) * c.get("ThreadsPerCore", 1)
    return n


import functools
@functools.lru_cache(maxsize=None)
def ami(region, itype="c7g.16xlarge"):
    arch = "amd64" if X86(itype) else "arm64"
    r = aws(["ec2", "describe-images", "--owners", "099720109477", "--filters",
             f"Name=name,Values=ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-{arch}-server-*", "Name=state,Values=available"], region=region)
    return sorted(r["Images"], key=lambda i: i["CreationDate"])[-1]["ImageId"]


BOOT = r"""#!/bin/bash
exec > /var/log/el-boot.log 2>&1
set -x
shutdown -h +__MAXMIN__
export DEBIAN_FRONTEND=noninteractive HOME=/root
apt-get update -qq && apt-get install -y -qq python3-venv python3-pip zstd curl tar build-essential
python3 -m venv /opt/el/venv && /opt/el/venv/bin/pip install -q boto3 python-chess numpy lightgbm scipy
mkdir -p /opt/el/work/inputs && cd /opt/el/work
/opt/el/venv/bin/python - <<'PY'
import boto3, hashlib, tarfile, io, json
s3 = boto3.client("s3", region_name="us-east-1"); P = "fleet/__JOB__/"
job = json.loads(s3.get_object(Bucket="__BUCKET__", Key=P + "job.json")["Body"].read())
b = s3.get_object(Bucket="__BUCKET__", Key=P + "code.tgz")["Body"].read()
assert hashlib.sha256(b).hexdigest() == job["code_sha256"], "code bundle hash mismatch"
tarfile.open(fileobj=io.BytesIO(b)).extractall("/opt/el/work")
for pg in s3.get_paginator("list_objects_v2").paginate(Bucket="__BUCKET__", Prefix=P + "inputs/"):
    for o in pg.get("Contents", []):
        s3.download_file("__BUCKET__", o["Key"], "/opt/el/work/inputs/" + o["Key"][len(P + "inputs/"):])
open("/opt/el/setup.sh", "w").write(job.get("setup", ""))
PY
bash -ex /opt/el/setup.sh || { /opt/el/venv/bin/python -c "import boto3;boto3.client('s3',region_name='us-east-1').upload_file('/var/log/el-boot.log','__BUCKET__','fleet/__JOB__/_logs/boot-failed-'+open('/var/lib/cloud/data/instance-id').read().strip()+'.log')"; shutdown -h now; }
export PATH=/opt/el/venv/bin:$PATH
python /opt/el/work/research/fleet/worker.py --bucket __BUCKET__ --job __JOB__ --expires __EXPIRES__
python -c "import boto3;boto3.client('s3',region_name='us-east-1').upload_file('/var/log/el-boot.log','__BUCKET__','fleet/__JOB__/_logs/boot-'+open('/var/lib/cloud/data/instance-id').read().strip()+'.log')"
shutdown -h now
"""


def launch(job, o, max_hours):
    exp = time.time() + max_hours * 3600
    ud = (BOOT.replace("__MAXMIN__", str(int(max_hours * 60))).replace("__JOB__", job).replace("__BUCKET__", BUCKET)
          .replace("__EXPIRES__", str(int(exp))))
    tags = (f"ResourceType=instance,Tags=[{{Key=Name,Value=elocator-fleet-{job}}},{{Key=Project,Value=elocator}},"
            f"{{Key=ElocatorJob,Value={job}}},{{Key=ElocatorExpires,Value={int(exp)}}}]")
    r = aws(["ec2", "run-instances", "--image-id", ami(o["region"], o["type"]), "--instance-type", o["type"],
             "--placement", f"AvailabilityZone={o['az']}", "--iam-instance-profile", f"Name={PROFILE}",
             "--instance-market-options", json.dumps({"MarketType": "spot", "SpotOptions": {"SpotInstanceType": "one-time"}}),
             "--block-device-mappings", json.dumps([{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 20, "VolumeType": "gp3", "DeleteOnTermination": True}}]),
             "--instance-initiated-shutdown-behavior", "terminate", "--metadata-options", "HttpTokens=required,HttpEndpoint=enabled",
             "--user-data", base64.b64encode(ud.encode()).decode(), "--tag-specifications", tags], region=o["region"])
    return r["Instances"][0]["InstanceId"]


def s3cli():
    import boto3
    return boto3.client("s3", region_name=REGION_S3)


def s3list(prefix):
    s3 = s3cli(); out = {}
    for pg in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        for o in pg.get("Contents", []): out[o["Key"][len(prefix):]] = o
    return out


def launches_path(job): return LOGDIR / f"{job}.launches.jsonl"


def read_launches(job):
    p = launches_path(job)
    return [json.loads(l) for l in open(p)] if p.exists() else []


def instance_states(rows):
    by = {}
    for r in rows: by.setdefault(r["region"], []).append(r["id"])
    out = {}
    for reg, ids in by.items():
        for k in range(0, len(ids), 100):
            res = aws(["ec2", "describe-instances", "--instance-ids", *ids[k:k+100]], region=reg, check=False)
            for rv in res.get("Reservations", []):
                for i in rv["Instances"]:
                    out[i["InstanceId"]] = (i["State"]["Name"], i.get("StateReason", {}).get("Code", ""), i.get("StateTransitionReason", ""))
    return out


def end_time(r, state, trans, now):
    if state in ("pending", "running"): return now
    # "User initiated (2026-12-06 22:01:02 GMT)" or "Service initiated (...)"
    if "(" in trans and "GMT" in trans:
        try: return time.mktime(time.strptime(trans[trans.index("(") + 1:trans.index(" GMT")], "%Y-%m-%d %H:%M:%S")) - time.timezone
        except Exception: pass
    return min(now, r["t"] + r["max_hours"] * 3600)


def accounting(job, now=None):
    now = now or time.time(); rows = read_launches(job)
    st = instance_states(rows) if rows else {}
    marked = reclaim_markers(job) if rows else set()
    spent = 0.0; live = []; reclaimed = []; exited = []
    for r in rows:
        state, code, trans = st.get(r["id"], ("unknown", "", ""))
        spent += max(0, end_time(r, state, trans, now) - r["t"]) / 3600 * r["price"]
        if state in ("pending", "running"): live.append(r)
        elif code == "Server.SpotInstanceTermination" or r["id"] in marked: reclaimed.append(r)
        else: exited.append((r, code))
    return rows, st, spent, live, reclaimed, exited


def cmd_prices(a):
    for o in offers()[:a.n]:
        print(f"{o['type']:14s} {o['az']:16s} ${o['price']:.4f}/h  ${o['cost']*1000:.2f} per 1000 core-eq-h")


def bundle():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        skip = ("/out", "/.venv", "/preds", "/logs", "/chunks", "/data", "__pycache__", "/models")
        for base in ["research"]:
            for p in sorted((ROOT / base).rglob("*")):
                rel = str(p.relative_to(ROOT))
                if p.is_file() and p.suffix in (".py", ".json", ".txt", ".sh") and not any(s + "/" in "/" + rel or s in rel for s in skip) and p.stat().st_size < 5e6:
                    t.add(p, rel)
        for p in sorted((ROOT / "src/elocator").glob("*.py")): t.add(p, str(p.relative_to(ROOT)))
    return buf.getvalue()


def cmd_create(a):
    s3 = s3cli(); P = f"fleet/{a.job}/"
    if s3list(P + "job.json") and not a.force: sys.exit(f"job {a.job} exists (use --force to overwrite job.json/code)")
    b = bundle(); s3.put_object(Bucket=BUCKET, Key=P + "code.tgz", Body=b)
    for f in a.inputs:
        log(a.job, f"upload input {f} ({os.path.getsize(f)/1e6:.1f} MB)"); s3.upload_file(f, BUCKET, P + "inputs/" + Path(f).name)
    job = dict(job=a.job, n_chunks=a.n_chunks, cmd=a.cmd, setup=Path(a.setup).read_text() if a.setup else "", est_chunk_s=a.est_chunk_s,
               lease_s=a.lease_s, slots_per_vcpu=a.slots_per_vcpu, code_sha256=hashlib.sha256(b).hexdigest(), created=time.time(), notes=a.notes)
    s3.put_object(Bucket=BUCKET, Key=P + "job.json", Body=json.dumps(job, indent=1).encode())
    log(a.job, f"created job: {a.n_chunks} chunks, code {len(b)/1e3:.0f} kB sha {job['code_sha256'][:12]}")


def plan(job, need_vcpus, per_pool, avoid, max_cost=None, live=None, ratio=1.6):
    offs = [o for o in offers() if (o["az"], o["type"]) not in avoid and (o["az"], "*") not in avoid]
    if not offs: return []
    best = offs[0]["cost"]; chosen = []; got = 0; quota = {}
    live_pools = {}
    for r in (live or []): live_pools[(r["az"], r["type"])] = live_pools.get((r["az"], r["type"]), 0) + 1
    for o in offs:
        if o["cost"] > (max_cost or best * ratio) or got >= need_vcpus: break
        if o["region"] not in quota: quota[o["region"]] = spot_quota(o["region"]) - used_vcpus(o["region"])
        v = TYPES[o["type"]][0]
        for _ in range(max(0, per_pool - live_pools.get((o["az"], o["type"]), 0))):
            if got >= need_vcpus or quota[o["region"]] < v: break
            chosen.append(o); quota[o["region"]] -= v; got += v
    return chosen


_claim_cache = {}
def active_claims(P, claim_objs, done_keys):
    """Claims held by a live worker: not done, not marked released (claims are overwritten, never deleted)."""
    s3 = s3cli(); n = 0
    for k, o in claim_objs.items():
        if k in done_keys: continue
        key = (k, o["ETag"])
        if key not in _claim_cache:
            _claim_cache[key] = bool(json.loads(s3.get_object(Bucket=BUCKET, Key=P + "claims/" + k)["Body"].read()).get("released"))
        n += not _claim_cache[key]
    return n


def reclaim_markers(job):
    return {k[:-len(".reclaimed.json")] for k in s3list(f"fleet/{job}/_workers/") if k.endswith(".reclaimed.json")}


def cmd_autoscale(a):
    job = a.job; P = f"fleet/{job}/"
    jd = json.loads(s3cli().get_object(Bucket=BUCKET, Key=P + "job.json")["Body"].read()); N = jd["n_chunks"]
    seen_reclaims = set(); avoid = {}; last_done = None; t_start = time.time()
    while True:
        now = time.time()
        done_keys = s3list(P + "done/"); claim_objs = s3list(P + "claims/"); failed = len(s3list(P + "failed/"))
        done = len(done_keys); claims = active_claims(P, claim_objs, done_keys)
        rows, st, spent, live, reclaimed, exited = accounting(job, now)
        for r in reclaimed:
            if r["id"] not in seen_reclaims:
                seen_reclaims.add(r["id"]); avoid[(r["az"], "*")] = now  # spot capacity is reclaimed per AZ, across types
                log(job, f"RECLAIM {r['id']} {r['type']} {r['az']} after {(now - r['t'])/60:.0f} min; avoiding that AZ for 30 min")
        avoid = {k: t for k, t in avoid.items() if now - t < 1800}
        live_v = sum(TYPES[r["type"]][0] for r in live)
        committed = sum(max(0, r["t"] + r["max_hours"] * 3600 - now) / 3600 * r["price"] for r in live)
        rate = (done - last_done[0]) / max(1, (now - last_done[1]) / 60) if last_done else 0
        log(job, f"status: {done}/{N} done, {claims} claimed, {failed} failed attempts | live {len(live)} inst / {live_v} vCPU | "
                 f"reclaims {len(reclaimed)} | spent ${spent:.2f} + committed ${committed:.2f} of ${a.budget_usd:.2f} | {rate:.1f} chunks/min")
        last_done = (done, now)
        if done >= N:
            log(job, "all chunks done"); break
        if failed > 10 and failed > 2 * max(done, 1):
            log(job, "too many failures; stopping autoscale (read failed/ and _logs/)"); break
        unclaimed = N - done - claims
        # top up only for work nobody holds yet: never boot an instance that would find nothing to claim
        short = min(a.target_vcpus - live_v, unclaimed * 2)
        if short >= 16 and spent + committed < a.budget_usd - 0.5 and now - t_start < a.run_hours * 3600:
            room = a.budget_usd - spent - committed
            failed_round = set()
            for o in plan(job, short * 3, a.per_pool, set(avoid), max_cost=None, live=live, ratio=a.max_ratio):
                if (o["az"], o["type"]) in failed_round: continue
                if short <= 0: break
                cost = o["price"] * a.max_hours
                if cost > room: log(job, f"skip {o['type']} {o['az']}: worst-case ${cost:.2f} > room ${room:.2f}"); continue
                try:
                    iid = launch(job, o, a.max_hours)
                except Exception as e:
                    log(job, f"launch failed {o['type']} {o['az']}: {str(e)[:110]}"); avoid[(o["az"], o["type"])] = now; failed_round.add((o["az"], o["type"])); continue
                rec = dict(id=iid, region=o["region"], az=o["az"], type=o["type"], price=o["price"], t=time.time(), max_hours=a.max_hours)
                with open(launches_path(job), "a") as f: f.write(json.dumps(rec) + "\n")
                room -= cost; short -= TYPES[o["type"]][0]; log(job, f"LAUNCH {iid} {o['type']} {o['az']} ${o['price']:.4f}/h")
        sweep(job_filter=job)
        time.sleep(a.interval)


def fleet_instances():
    def one(r):
        res = aws(["ec2", "describe-instances", "--filters", "Name=tag:Project,Values=elocator", "Name=tag-key,Values=ElocatorJob",
                   "Name=instance-state-name,Values=pending,running"], region=r, check=False)
        return [dict(id=i["InstanceId"], region=r, type=i["InstanceType"], launch=i["LaunchTime"],
                     tags={t["Key"]: t["Value"] for t in i.get("Tags", [])}) for rv in res.get("Reservations", []) for i in rv["Instances"]]
    with ThreadPoolExecutor(16) as ex:
        return [x for lst in ex.map(one, regions()) for x in lst]


def sweep(job_filter=None, dry=False):
    now = time.time(); hbs = {}
    for inst in fleet_instances():
        job = inst["tags"].get("ElocatorJob"); exp = float(inst["tags"].get("ElocatorExpires", 0))
        if job_filter and job != job_filter: continue
        if job not in hbs: hbs[job] = s3list(f"fleet/{job}/_workers/")
        hb = hbs[job].get(f"{inst['id']}.json")
        launch_t = time.mktime(time.strptime(inst["launch"][:19], "%Y-%m-%dT%H:%M:%S")) - time.timezone
        why = None
        if now > exp + 600: why = "past expiry"
        elif now - launch_t > 1800 and (hb is None or now - hb["LastModified"].timestamp() > 900):
            why = "no heartbeat 30 min after launch" if hb is None else "heartbeat silent 15 min"
        if why:
            log(job, f"SWEEP {'would terminate' if dry else 'terminate'} {inst['id']} {inst['type']} {inst['region']}: {why}")
            if not dry: aws(["ec2", "terminate-instances", "--instance-ids", inst["id"]], region=inst["region"], check=False)


def cmd_status(a):
    P = f"fleet/{a.job}/"
    jd = json.loads(s3cli().get_object(Bucket=BUCKET, Key=P + "job.json")["Body"].read())
    rows, st, spent, live, reclaimed, exited = accounting(a.job)
    done = s3list(P + "done/")
    secs = [json.loads(s3cli().get_object(Bucket=BUCKET, Key=P + "done/" + k)["Body"].read())["secs"] for k in list(done)[:50]]
    print(f"{a.job}: {len(done)}/{jd['n_chunks']} done, {len(s3list(P+'claims/'))} claimed, {len(s3list(P+'failed/'))} failed; "
          f"launched {len(rows)}, live {len(live)}, reclaimed {len(reclaimed)}, exited {len(exited)}; spent ${spent:.2f}"
          + (f"; median chunk {sorted(secs)[len(secs)//2]:.0f}s" if secs else ""))
    for r in live: print(f"  live {r['id']} {r['type']} {r['az']} up {(time.time()-r['t'])/60:.0f} min")


def cmd_collect(a):
    s3 = s3cli(); P = f"fleet/{a.job}/out/"; dest = Path(a.dest); n = 0
    for k in s3list(P):
        p = dest / k
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True); s3.download_file(BUCKET, P + k, str(p)); n += 1
    print(f"downloaded {n} files to {dest}")


def cmd_stop(a):
    s3cli().put_object(Bucket=BUCKET, Key=f"fleet/{a.job}/control/stop", Body=b"stop")
    for inst in fleet_instances():
        if inst["tags"].get("ElocatorJob") == a.job:
            log(a.job, f"STOP terminate {inst['id']} {inst['region']}"); aws(["ec2", "terminate-instances", "--instance-ids", inst["id"]], region=inst["region"], check=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="command", required=True)
    p = sp.add_parser("prices"); p.add_argument("-n", type=int, default=15)
    p = sp.add_parser("create"); p.add_argument("job"); p.add_argument("--cmd", required=True); p.add_argument("--n-chunks", type=int, required=True)
    p.add_argument("--inputs", nargs="*", default=[]); p.add_argument("--setup"); p.add_argument("--est-chunk-s", type=float, default=600)
    p.add_argument("--lease-s", type=float, default=3600); p.add_argument("--slots-per-vcpu", type=float, default=1.0)
    p.add_argument("--notes", default=""); p.add_argument("--force", action="store_true")
    p = sp.add_parser("autoscale"); p.add_argument("job"); p.add_argument("--target-vcpus", type=int, default=128)
    p.add_argument("--budget-usd", type=float, required=True); p.add_argument("--max-hours", type=float, default=2.0)
    p.add_argument("--per-pool", type=int, default=2); p.add_argument("--max-ratio", type=float, default=1.6); p.add_argument("--interval", type=int, default=90); p.add_argument("--run-hours", type=float, default=6)
    p = sp.add_parser("status"); p.add_argument("job")
    p = sp.add_parser("collect"); p.add_argument("job"); p.add_argument("dest")
    p = sp.add_parser("stop"); p.add_argument("job")
    p = sp.add_parser("sweep"); p.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    {"prices": cmd_prices, "create": cmd_create, "autoscale": cmd_autoscale, "status": cmd_status, "collect": cmd_collect,
     "stop": cmd_stop, "sweep": lambda a: sweep(dry=a.dry)}[a.command](a)
