"""Download a list of files (url,path columns) in parallel with a done list; one shard of the list per call.
Usage: python fetch_files.py <list.csv> <out_dir> [--shard k --nshard n] [--workers 6]"""
import argparse, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests


def get(url, path, tries=6):
    if path.exists() and path.stat().st_size > 0:
        return "have"
    tmp = path.with_suffix(path.suffix + ".part")
    for k in range(tries):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                if r.status_code == 404:
                    return "missing"
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(20 * (k + 1)); continue
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for b in r.iter_content(1 << 20):
                        fh.write(b)
            tmp.replace(path)
            return "ok"
        except requests.RequestException:
            time.sleep(10 * (k + 1))
    return "failed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list"); ap.add_argument("out")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.list).iloc[a.shard::a.nshard]
    done_f = out / "done.txt"
    done = set(done_f.read_text().split()) if done_f.exists() else set()
    jobs = [(u, out / p) for u, p in zip(d.url, d.path) if u not in done]
    for _, p in jobs:
        p.parent.mkdir(parents=True, exist_ok=True)
    print("todo", len(jobs), flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(done_f, "a") as fh:
        for n, ((u, _), st) in enumerate(zip(jobs, ex.map(lambda x: get(*x), jobs)), 1):
            if st != "failed":
                fh.write(u + "\n")
            if n % 200 == 0:
                fh.flush(); print(n, "/", len(jobs), f"{time.time() - t0:.0f}s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
