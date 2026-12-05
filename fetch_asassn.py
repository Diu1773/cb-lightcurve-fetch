"""ASAS-SN Sky Patrol V3 light curves for the sample, matched by position.

For each Gaia source (brightest first) a 30" cone search is run at the position moved to epoch 2015.5;
the nearest catalogue star within 5" is taken, and neighbours within 30" are recorded for blending checks.
All bands and cameras are kept with flux, error, quality and field, so cross-calibration can be done later.
Output: batch parquet files of light-curve rows, match.csv (one row per source), done.txt for resuming.
Usage: python fetch_asassn.py <coords.csv> <sample.csv> <out_dir> [--workers 4] [--limit N] [--batch 200]
"""
import argparse, io, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

API = "https://asassn-v3.ifa.hawaii.edu/v3"
LC_Q = "aperture=default&band=all&cols=lean&coverage=available&error_model=legacy&exclude_quality=0&fields=all&format=csv&rows=all"
KEEP = ["bjd", "flux", "flux_err", "mag", "mag_err", "limit", "quality", "detected", "camera", "field", "band", "aperture"]
local = threading.local()


def session():
    if not hasattr(local, "s"):
        local.s = requests.Session()
    return local.s


def get(url, tries=6):
    for k in range(tries):
        try:
            r = session().get(url, timeout=180)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(60 * 2 ** k)
                continue
            r.raise_for_status()
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(60 * 2 ** k)
    raise RuntimeError(f"failed {url}")


def one(row):
    dt = 2015.5 - 2017.5  # catalogue epoch minus Gaia DR4 reference epoch, years
    pmra = 0 if np.isnan(row.pmra) else row.pmra
    pmdec = 0 if np.isnan(row.pmdec) else row.pmdec
    ra = row.ra + pmra * dt / 3.6e6 / np.cos(np.radians(row.dec))
    dec = row.dec + pmdec * dt / 3.6e6
    j = get(f"{API}/stars/cone?ra={ra:.7f}&dec={dec:.7f}&r=30").json()
    rows = j.get("rows", [])
    if not rows:
        return dict(source_id=row.source_id, status="no_match"), None
    rows.sort(key=lambda x: x["sep_arcsec"])
    best = rows[0]
    info = dict(source_id=row.source_id, star_id=best["star_id"], sep=best["sep_arcsec"], av3_mag=best["mag"],
                n_g=best.get("n_epochs_g"), n_V=best.get("n_epochs_V"), n_nb30=len(rows) - 1,
                nb_brightest=min([x["mag"] for x in rows[1:]], default=np.nan),
                nb_within16=sum(1 for x in rows[1:] if x["sep_arcsec"] < 16))
    if best["sep_arcsec"] > 5:
        info["status"] = "no_match"
        return info, None
    serve = j.get("serve_id")
    base = f"{API}/r/{serve}" if serve else API
    txt = get(f"{base}/stars/{best['star_id']}/lc?{LC_Q}").text
    lc = pd.read_csv(io.StringIO(txt), comment="#")
    lc = lc[[c for c in KEEP if c in lc.columns]]
    lc.insert(0, "source_id", np.int64(row.source_id))
    info["status"] = "ok"
    info["n_rows"] = len(lc)
    return info, pa.Table.from_pandas(lc, preserve_index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coords"); ap.add_argument("sample"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--batch", type=int, default=200)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(a.coords).merge(pd.read_csv(a.sample)[["source_id", "g_median"]], on="source_id").sort_values("g_median")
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
    buf, infos, status = [], [], []
    t0 = time.time()

    def flush():
        nonlocal nb, buf, infos, status
        if buf:
            pq.write_table(pa.concat_tables(buf, promote_options="permissive"), out / f"batch_{nb:04d}.parquet")
            nb += 1
        if infos:
            m = out / "match.csv"
            pd.DataFrame(infos).to_csv(m, mode="a", header=not m.exists(), index=False)
        with open(done_path, "a") as f:
            f.writelines(f"{sid},{st}\n" for sid, st in status)
        buf, infos, status = [], [], []

    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, r): r.source_id for r in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            sid = futs[fu]
            try:
                info, t = fu.result()
                st = info["status"]
                infos.append(info)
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
