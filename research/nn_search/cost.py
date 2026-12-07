"""EC2 spend tally: per launch, hours = (end - launch); end = instance state 'terminated' time proxy = last S3 log
upload of that instance (+2 min), or now if still running. Price = spot price in that AZ at launch (history)."""
import json, subprocess, time, datetime as dt
from pathlib import Path
D = Path(__file__).resolve().parent
def aws(*a, region="eu-west-3"):
    return subprocess.run(["aws", *a, "--region", region, "--output", "json"], capture_output=True, text=True).stdout
tot = 0; rows = []
for l in open(D / "logs/launches.jsonl"):
    r = json.loads(l); reg = r.get("region", "eu-west-3")
    d = json.loads(aws("ec2", "describe-instances", "--instance-ids", r["iid"], region=reg) or '{"Reservations":[]}')
    inst = d["Reservations"][0]["Instances"][0] if d["Reservations"] else {}
    az = inst.get("Placement", {}).get("AvailabilityZone", "eu-west-3c"); state = inst.get("State", {}).get("Name", "unknown")
    t0 = r["t"]; end = time.time()
    if state not in ("running", "pending"):
        ls = subprocess.run(["aws", "s3", "ls", f"s3://elocator-data/nn-search/runs/{r['run']}/log/{r['iid']}.log"], capture_output=True, text=True).stdout.split()
        end = dt.datetime.strptime(ls[0] + " " + ls[1], "%Y-%m-%d %H:%M:%S").timestamp() + 120 if ls else t0 + 15 * 60
    ph = json.loads(aws("ec2", "describe-spot-price-history", "--instance-types", r["type"], "--availability-zone", az, "--product-descriptions", "Linux/UNIX",
                        "--start-time", dt.datetime.utcfromtimestamp(t0 - 6 * 3600).strftime("%Y-%m-%dT%H:%M:%SZ"), "--end-time", dt.datetime.utcfromtimestamp(t0).strftime("%Y-%m-%dT%H:%M:%SZ"), region=reg))["SpotPriceHistory"]
    price = float(ph[0]["SpotPrice"]) if ph else (0.40 if r["type"].startswith("g6") else 0.10)
    h = max(0, end - t0) / 3600; c = h * price; tot += c
    rows.append((r["run"], r["iid"], r["type"], az, state, round(h, 2), price, round(c, 3)))
for x in rows: print(*x, sep="\t")
print(f"TOTAL ${tot:.2f}")
