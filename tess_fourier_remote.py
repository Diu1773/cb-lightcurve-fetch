"""Fourier coefficients of each TGLC sector light curve, for the variability of individual harmonics.
Same file reading, flags, ephemeris and outlier clipping as tess_fit_remote.py; series of order 8 in orbital phase
(phase 0 = primary minimum), coefficients divided by the constant term; errors from the least-squares covariance
times the red-noise factor beta of window_fit.
usage: tess_fourier_remote.py <fits_dir> <meta.csv> <out.parquet> [workers]
"""
import glob, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

import window_fit as wf

KF = 8


def one(job):
    path, sid, freq, ref, ph0 = job
    try:
        d = fits.getdata(path, 1)
    except Exception:
        return None
    sec = int(re.search(r"-s(\d+)-", path).group(1))
    t0 = float(wf.gaia_tcb_to_tdb(ref + ph0 / freq)); P = 1.0 / freq
    col = "cal_psf_flux" if np.isfinite(d["cal_psf_flux"]).any() else "cal_aper_flux"
    ok = np.isfinite(d[col]) & (d["TESS_flags"] == 0) & (d["TGLC_flags"] == 0) & (d[col] > 0)
    if ok.sum() < 80:
        return None
    t = d["time"][ok].astype(float) + 2457000.0; y = d[col][ok].astype(float); y = y / np.median(y)
    ph = ((t - t0) / P) % 1.0; A = wf.design(ph, KF)
    for _ in range(2):
        c, *_ = np.linalg.lstsq(A, y, rcond=None); r = y - A @ c
        keep = np.abs(r) <= 5 * 1.4826 * np.median(np.abs(r - np.median(r)))
        if keep.all():
            break
        A, y, t, ph = A[keep], y[keep], t[keep], ph[keep]
    if len(y) < 80:
        return None
    c, *_ = np.linalg.lstsq(A, y, rcond=None); r = y - A @ c
    beta = wf._beta(t, r, P); s2 = np.sum(r ** 2) / (len(y) - A.shape[1])
    err = beta * np.sqrt(np.diag(np.linalg.pinv(A.T @ A)) * s2)
    sph = np.sort(ph); gap = float(np.max(np.diff(np.r_[sph, sph[0] + 1])))
    out = dict(source_id=sid, window=f"s{sec:03d}", n=int(len(y)), t_mid=float(np.median(t)), c0=float(c[0]), rms=float(np.std(r)), beta=beta, phase_gap=gap, flux=col)
    for j in range(1, KF + 1):
        out[f"a{j}"] = c[2 * j - 1] / c[0]; out[f"b{j}"] = c[2 * j] / c[0]
        out[f"ea{j}"] = err[2 * j - 1] / c[0]; out[f"eb{j}"] = err[2 * j] / c[0]
    return out


def main():
    fdir, meta, outp = Path(sys.argv[1]), pd.read_csv(sys.argv[2]), Path(sys.argv[3])
    nw = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    meta = meta.drop_duplicates("dr3_source_id").set_index("dr3_source_id")
    jobs = []
    for f in glob.glob(str(fdir / "hlsp_tglc_*.fits")):
        dr3 = int(re.search(r"gaiaid-(\d+)-s", f).group(1))
        if dr3 not in meta.index:
            continue
        m = meta.loc[dr3]
        jobs.append((f, int(meta.at[dr3, "source_id"]), float(m.frequency), float(m.reference_time), float(m.derived_primary_ecl_phase)))
    print("files", len(jobs), flush=True)
    rows = []
    with ProcessPoolExecutor(nw) as ex:
        for k, r in enumerate(ex.map(one, jobs, chunksize=20), 1):
            if r:
                rows.append(r)
            if k % 2000 == 0:
                print(k, flush=True)
    pd.DataFrame(rows).to_parquet(outp)
    print("done", len(rows), flush=True)


if __name__ == "__main__":
    main()
