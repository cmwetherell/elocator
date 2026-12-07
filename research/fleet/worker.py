#!/usr/bin/env python3
"""Elocator fleet worker: runs on a spot instance and drains one job's chunk queue on S3.

Patterned on bg's train/fleet_worker.py (claims by S3 conditional writes, per-worker heartbeats,
spot-notice handling), cut down to what Elocator needs. Needs boto3 only.

S3 layout under s3://BUCKET/fleet/<job>/:
    job.json               {"n_chunks", "cmd", "slots_per_vcpu", "lease_s", ...}
    code.tgz               code bundle (sha256 in job.json)
    inputs/...             job inputs, synced to /opt/el/work/inputs/
    claims/cNNNNN.json     {"worker", "t"}: taken with If-None-Match, stolen with If-Match
    out/cNNNNN/...         outputs of a finished chunk
    done/cNNNNN.json       written last (If-None-Match): the chunk is finished
    failed/cNNNNN.<worker>.log
    _workers/<worker>.json heartbeat {"t", "running", "done", "type", "az"}
    control/stop           if present: claim nothing new

A claim is dead when it is older than lease_s AND its owner's heartbeat is older than 300 s.
`cmd` is a shell template run in /opt/el/work with {chunk}, {n_chunks}, {out} (a fresh dir whose
files are uploaded) and {inputs}. A non-zero exit marks the attempt failed and releases the claim.
"""
import argparse, json, os, random, signal, socket, subprocess, sys, threading, time, traceback, urllib.request
import boto3
from botocore.exceptions import ClientError

ap = argparse.ArgumentParser()
ap.add_argument("--bucket", required=True); ap.add_argument("--job", required=True)
ap.add_argument("--work", default="/opt/el/work"); ap.add_argument("--expires", type=float, default=0)
a = ap.parse_args()
s3 = boto3.client("s3", region_name="us-east-1")
P = f"fleet/{a.job}/"


def imds(path):
    try:
        tok = urllib.request.urlopen(urllib.request.Request("http://169.254.169.254/latest/api/token", method="PUT",
                                     headers={"X-aws-ec2-metadata-token-ttl-seconds": "300"}), timeout=2).read().decode()
        return urllib.request.urlopen(urllib.request.Request(f"http://169.254.169.254/latest/meta-data/{path}",
                                      headers={"X-aws-ec2-metadata-token": tok}), timeout=2).read().decode()
    except Exception:
        return None


WID = imds("instance-id") or socket.gethostname()
ITYPE, AZ = imds("instance-type"), imds("placement/availability-zone")
job = json.loads(s3.get_object(Bucket=a.bucket, Key=P + "job.json")["Body"].read())
N, LEASE = job["n_chunks"], job.get("lease_s", 3600)
SLOTS = max(1, int((os.cpu_count() or 1) * job.get("slots_per_vcpu", 1.0)))
stop = threading.Event(); notice = threading.Event()
lock = threading.Lock(); running = {}; n_done = 0
LOG = open("/opt/el/worker.log", "a", buffering=1)


def log(m):
    LOG.write(f"{time.strftime('%H:%M:%S')} {m}\n")


def put(key, body, **kw):
    return s3.put_object(Bucket=a.bucket, Key=P + key, Body=body if isinstance(body, bytes) else body.encode(), **kw)


def listing(prefix):
    out = {}
    for pg in s3.get_paginator("list_objects_v2").paginate(Bucket=a.bucket, Prefix=P + prefix):
        for o in pg.get("Contents", []):
            out[o["Key"][len(P) + len(prefix):]] = o
    return out


def heartbeat_loop():
    while not stop.is_set():
        try:
            with lock:
                body = json.dumps(dict(t=time.time(), running=sorted(running), done=n_done, type=ITYPE, az=AZ, slots=SLOTS))
            put(f"_workers/{WID}.json", body)
        except Exception as e:
            log(f"heartbeat error {e}")
        stop.wait(60)


def notice_loop():
    while not stop.is_set():
        r = imds("spot/instance-action")
        if r:
            log(f"SPOT NOTICE {r}"); notice.set(); stop.set()
            with lock:
                procs = list(running.values())
            for c, p in procs:
                try: os.killpg(p.pid, signal.SIGKILL)
                except Exception: pass
                release(c)
            try: put(f"_workers/{WID}.reclaimed.json", json.dumps(dict(t=time.time(), notice=r, released=[c for c, _ in procs])))
            except Exception: pass
            return
        time.sleep(5)


def release(c):
    """Mark a claim free. The instance role may not delete in this bucket, so a claim is released by overwriting it."""
    try: put(f"claims/{c}.json", json.dumps(dict(worker=WID, t=time.time(), released=True)))
    except Exception as e: log(f"release error {c}: {e}")


def try_claim(c, claims, hb):
    body = json.dumps(dict(worker=WID, t=time.time()))
    cur = claims.get(f"{c}.json")
    try:
        if cur is None:
            put(f"claims/{c}.json", body, IfNoneMatch="*"); return True
        meta = json.loads(s3.get_object(Bucket=a.bucket, Key=P + f"claims/{c}.json")["Body"].read())
        owner_hb = hb.get(f"{meta['worker']}.json")
        owner_t = owner_hb["LastModified"].timestamp() if owner_hb else 0
        if meta.get("released") or (time.time() - meta["t"] > LEASE and time.time() - owner_t > 300):
            put(f"claims/{c}.json", body, IfMatch=cur["ETag"]); log(f"took over {'released' if meta.get('released') else 'dead'} claim {c} from {meta['worker']}"); return True
    except ClientError as e:
        if e.response["Error"]["Code"] not in ("PreconditionFailed", "ConditionalRequestConflict", "NoSuchKey", "409"):
            log(f"claim error {c}: {e}")
    return False


def run_chunk(c):
    global n_done
    i = int(c[1:]); out = f"{a.work}/out/{c}"; os.makedirs(out, exist_ok=True)
    cmd = job["cmd"].format(chunk=i, n_chunks=N, out=out, inputs=f"{a.work}/inputs")
    t0 = time.time(); logf = open(f"{out}.log", "w")
    p = subprocess.Popen(cmd, shell=True, cwd=a.work, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    with lock: running[c] = (c, p)
    rc = p.wait(); logf.close()
    with lock: running.pop(c, None)
    if notice.is_set(): return
    try:
        if rc == 0:
            for f in os.listdir(out):
                s3.upload_file(f"{out}/{f}", a.bucket, P + f"out/{c}/{f}")
            put(f"done/{c}.json", json.dumps(dict(worker=WID, type=ITYPE, secs=time.time() - t0)), IfNoneMatch="*")
            with lock: n_done += 1
            log(f"done {c} in {time.time()-t0:.0f}s")
        else:
            s3.upload_file(f"{out}.log", a.bucket, P + f"failed/{c}.{WID}.log"); log(f"FAILED {c} rc={rc}")
    except ClientError as e:
        log(f"finish error {c}: {e}")
    finally:
        release(c)


def main():
    threading.Thread(target=heartbeat_loop, daemon=True).start()
    threading.Thread(target=notice_loop, daemon=True).start()
    log(f"worker {WID} {ITYPE} {AZ} slots={SLOTS} job={a.job} n={N}")
    threads, fails = [], 0
    while not stop.is_set():
        if listing("control/"):
            log("control/stop seen"); break
        done = listing("done/"); claims = listing("claims/"); hb = listing("_workers/")
        free = [f"c{i:05d}" for i in range(N) if f"c{i:05d}.json" not in done]
        threads = [t for t in threads if t.is_alive()]
        with lock: mine = set(running)
        todo = [c for c in free if c not in mine]
        if not todo and not threads:
            log("queue drained"); break
        random.shuffle(todo); started = 0
        for c in todo:
            if len(threads) >= SLOTS or stop.is_set(): break
            if a.expires and time.time() + 1.5 * job.get("est_chunk_s", 600) > a.expires: break
            if try_claim(c, claims, hb):
                t = threading.Thread(target=run_chunk, args=(c,), daemon=True); t.start(); threads.append(t); started += 1
        if a.expires and time.time() + 1.5 * job.get("est_chunk_s", 600) > a.expires and not threads:
            log("too close to the lifetime cap; exiting"); break
        if not started and not threads and not [c for c in todo if f"{c}.json" not in claims]:
            # everything left is claimed by live workers: wait for them, exit if this lasts
            fails += 1
            if fails > 5: log("nothing claimable for 5 min; exiting"); break
        else:
            fails = 0
        stop.wait(60 if not started else 5)
    for t in threads: t.join(timeout=1 if notice.is_set() else None)
    stop.set(); log("exit")
    try: s3.upload_file("/opt/el/worker.log", a.bucket, P + f"_logs/{WID}.log")
    except Exception: pass


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        try: s3.upload_file("/opt/el/worker.log", a.bucket, P + f"_logs/{WID}.crash.log")
        except Exception: pass
        sys.exit(1)
