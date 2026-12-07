"""Window fits of downloaded TGLC sector files, one row per file, same columns as the TESS rows of p1_run.py.

usage: tess_fit_remote.py <fits_dir> <tess_meta_more.csv> <out.parquet> [workers]
Files already in <out.parquet> are skipped, so the script can run again while the download goes on.
"""
import glob, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

import window_fit as wf


def one(job):
    path, sid, dr3, freq, ref, ph = job
    try:
        d = fits.getdata(path, 1)
    except Exception:
        return None
    sec = int(re.search(r"-s(\d+)-", path).group(1))
    t0 = float(wf.gaia_tcb_to_tdb(ref + ph / freq)); P = 1.0 / freq
    col = "cal_psf_flux" if np.isfinite(d["cal_psf_flux"]).any() else "cal_aper_flux"
    ok = np.isfinite(d[col]) & (d["TESS_flags"] == 0) & (d["TGLC_flags"] == 0) & (d[col] > 0)
    if ok.sum() < 50:
        return dict(source_id=sid, window=f"s{sec:03d}", n=int(ok.sum()))
    t = d["time"][ok].astype(float) + 2457000.0
    y = d[col][ok].astype(float) / np.median(d[col][ok])
    r = wf.fit_window(t, y, t0, P, nboot=100, rng=np.random.default_rng(sid % (2 ** 32)), min_n=50)
    if r is None:
        return dict(source_id=sid, window=f"s{sec:03d}", n=int(ok.sum()))
    r.update(source_id=sid, survey="TESS", band="T", window=f"s{sec:03d}", flux=col)
    return r


def main():
    fdir, meta, outp = Path(sys.argv[1]), pd.read_csv(sys.argv[2]), Path(sys.argv[3])
    nw = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    meta = meta.set_index("dr3_source_id")
    sids = meta.source_id.to_dict()
    old = pd.read_parquet(outp) if outp.exists() else pd.DataFrame(columns=["source_id", "window"])
    seen = set(zip(old.source_id, old.window))
    jobs = []
    for f in glob.glob(str(fdir / "hlsp_tglc_*.fits")):
        g = re.search(r"gaiaid-(\d+)-s(\d+)", f); dr3 = int(g.group(1))
        if dr3 not in meta.index:
            continue
        m = meta.loc[dr3]
        sid = int(sids[dr3])  # taken from the integer column; a mixed-type row would round it
        if (sid, f"s{int(g.group(2)):03d}") in seen:
            continue
        jobs.append((f, sid, dr3, float(m.frequency), float(m.reference_time), float(m.derived_primary_ecl_phase)))
    print("files to fit", len(jobs), flush=True)
    rows = []
    with ProcessPoolExecutor(nw) as ex:
        for k, r in enumerate(ex.map(one, jobs, chunksize=20), 1):
            if r:
                rows.append(r)
            if k % 2000 == 0:
                print(k, flush=True)
                pd.concat([old, pd.DataFrame(rows)]).to_parquet(outp)
    pd.concat([old, pd.DataFrame(rows)]).to_parquet(outp)
    print("done", len(rows), flush=True)


if __name__ == "__main__":
    main()
