#!/usr/bin/env python3
"""Download only .atr/.hea of Icentia11k patients from the PhysioNet open S3 bucket (anonymous)."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import boto3
from botocore import UNSIGNED
from botocore.config import Config

B, PFX = "physionet-open", "icentia11k-continuous-ecg/1.0/"
s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED, max_pool_connections=64, retries={"max_attempts": 8}))
out = Path(sys.argv[1]); first, last = int(sys.argv[2]), int(sys.argv[3])


def keys_for(pid):
    pre = f"{PFX}p{pid // 1000:02d}/p{pid:05d}/"
    ks = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=B, Prefix=pre):
        ks += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith((".atr", ".hea"))]
    return ks


def get(k):
    dst = out / k[len(PFX):]
    if dst.exists() and dst.stat().st_size > 0:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(B, k, str(dst)); return dst.stat().st_size


t = time.time()
with ThreadPoolExecutor(32) as ex:
    keys = [k for ks in ex.map(keys_for, range(first, last)) for k in ks]
    nbytes = sum(ex.map(get, keys))
print(f"patients {first}-{last - 1}: files {len(keys)} bytes {nbytes / 1e6:.1f} MB in {time.time() - t:.0f}s", flush=True)
