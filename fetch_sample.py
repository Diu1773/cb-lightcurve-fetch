"""Bulk DR4 G-band epoch photometry for a source list, via HTTP range reads of only the parquet pages holding each source.

Sources are processed brightest first, a few in parallel; results are appended in batch parquet files
(many small files waste space on exFAT). Re-running resumes: sources already in done.txt are skipped.

Usage: python fetch_sample.py <sample.csv with source_id,g_median> <out_dir> [--workers 4] [--limit N]
"""
import argparse, json, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fsspec
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import fetch_dr4_epoch as base
import page_reader

COLS = ["source_id", "g_obs_time", "g_flux", "g_flux_error", "transit_acq_flags", "transit_proc_flags"]
XP = ["bp_obs_time", "bp_flux", "bp_flux_error", "rp_obs_time", "rp_flux", "rp_flux_error"]
lock = threading.Lock()


def read_one(sid, regions, cache, cols=COLS):
    tid = base.tile_id(sid)
    reg = max((k for k in regions if tid.startswith(k)), key=len, default=None)
    if reg is None:
        return sid, None, "no_region"
    with lock:
        local = dict(cache)
    rel = base.locate(sid, regions[reg], local)
    with lock:
        cache.update(local)
    if rel is None:
        return sid, None, "not_in_files"
    t = page_reader.read_source(base.CDN + rel, sid, cols)
    return sid, (t if t is not None and t.num_rows else None), ("ok" if t is not None and t.num_rows else "zero_rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--xp", action="store_true", help="also fetch per-transit BP and RP fluxes")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--reverse", action="store_true", help="process faintest first (to meet another worker from the other end)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base.OUT = out
    s = pd.read_csv(a.sample).sort_values("g_median")
    done_path = out / "done.txt"
    done = set(int(x.split(",")[0]) for x in done_path.read_text().splitlines() if not x.split(",")[1].startswith("error")) if done_path.exists() else set()
    todo = [int(x) for x in s.source_id if int(x) not in done][a.shard::a.nshard][: a.limit]
    cols = COLS + XP if a.xp else COLS
    if a.reverse:
        todo = todo[::-1]
    print(f"todo {len(todo)} (done {len(done)})", flush=True)
    regions = base.file_index()
    cache_path = out / "footer_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    nb = len(list(out.glob("batch_*.parquet")))
    buf, status = [], []
    t0 = time.time()

    def flush():
        nonlocal nb, buf, status
        if buf:
            pq.write_table(pa.concat_tables(buf), out / f"batch_{nb:04d}.parquet")
            nb += 1
        with open(done_path, "a") as f:
            f.writelines(f"{sid},{st}\n" for sid, st in status)
        cache_path.write_text(json.dumps(cache))
        buf, status = [], []

    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(read_one, sid, regions, cache, cols): sid for sid in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            sid = futs[fu]
            try:
                sid, t, st = fu.result()
            except Exception as exc:
                t, st = None, "error:" + type(exc).__name__
            if t is not None:
                buf.append(t)
            status.append((sid, st))
            if len(status) >= a.batch:
                flush()
                print(f"{i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    flush()
    print("finished", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
