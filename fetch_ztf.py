"""ZTF light curves (IRSA light-curve service) for sample sources north of dec -31.

Gaia positions are moved to epoch 2020.0 and searched within 2"; all object ids (fields, CCDs, bands)
returned are kept with their quality flags so selection is done at analysis time.
Output: batch parquet files, done.txt for resuming.
Usage: python fetch_ztf.py <coords.csv> <sample.csv> <out_dir> [--workers 6] [--limit N] [--batch 300]
"""
import argparse, io, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from fetch_asassn import get

URL = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?POS=CIRCLE+{ra:.7f}+{dec:.7f}+0.00056&FORMAT=csv"
KEEP = ["oid", "hjd", "mjd", "mag", "magerr", "catflags", "filtercode", "field", "ccdid", "qid", "limitmag",
        "magzp", "magzprms", "clrcoeff", "exptime", "airmass", "programid", "chi", "sharp", "ra", "dec"]


def one(row):
    dt = 2020.0 - 2017.5
    pmra = 0 if np.isnan(row.pmra) else row.pmra
    pmdec = 0 if np.isnan(row.pmdec) else row.pmdec
    ra = row.ra + pmra * dt / 3.6e6 / np.cos(np.radians(row.dec))
    dec = row.dec + pmdec * dt / 3.6e6
    txt = get(URL.format(ra=ra, dec=dec)).text
    lc = pd.read_csv(io.StringIO(txt))
    if not len(lc):
        return "no_data", None
    lc = lc[[c for c in KEEP if c in lc.columns]]
    lc.insert(0, "source_id", np.int64(row.source_id))
    return "ok", pa.Table.from_pandas(lc, preserve_index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coords"); ap.add_argument("sample"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--batch", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(a.coords).merge(pd.read_csv(a.sample)[["source_id", "g_median"]], on="source_id")
    c = c[c.dec > -31].sort_values("g_median", ascending=False)  # faint first: bright ones saturate in ZTF
    done_path = out / "done.txt"
    done = set()
    if done_path.exists():
        for x in done_path.read_text().splitlines():
            sid, st = x.split(",", 1)
            if not st.startswith("error"):
                done.add(int(sid))
    todo = [r for r in c.itertuples() if r.source_id not in done][a.shard::a.nshard][: a.limit]
    print(f"todo {len(todo)} (done {len(done)})", flush=True)
    nb = len(list(out.glob("batch_*.parquet")))
    buf, status = [], []
    t0 = time.time()

    def flush():
        nonlocal nb, buf, status
        if buf:
            pq.write_table(pa.concat_tables(buf, promote_options="permissive"), out / f"batch_{nb:04d}.parquet")
            nb += 1
        with open(done_path, "a") as f:
            f.writelines(f"{sid},{st}\n" for sid, st in status)
        buf, status = [], []

    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, r): r.source_id for r in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            sid = futs[fu]
            try:
                st, t = fu.result()
            except Exception as exc:
                t, st = None, "error:" + type(exc).__name__
            if t is not None:
                buf.append(t)
            status.append((sid, st))
            if len(status) >= a.batch:
                flush()
                print(f"{i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    flush()
    print("finished", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
