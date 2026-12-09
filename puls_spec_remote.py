"""Residual amplitude spectra of TGLC sector light curves of contact binaries, after removing the orbital light curve.

Per file (one star, one sector): magnitudes from the flux column (TESS_flags == 0, TGLC_flags == 0), a Fourier series in orbital
phase (20 harmonics + constant) fitted with iterative 5-sigma clipping, then the amplitude spectrum of the residuals from 0.1 c/d
to min(50 c/d, Nyquist) on a grid of 1/(10 T). Every point is used; nothing is binned.
Outputs (small tables only):
  peaks_<tag>.parquet    local maxima with S/N > 4 (noise = median amplitude within +-1 c/d, peak +-3/T excluded)
  sectors_<tag>.parquet  one row per file: points, cadence, Nyquist, noise levels
  inject_<tag>.parquet   for stars in the injection list: sinusoids of given frequency and amplitude added to the magnitudes,
                         same phase in every sector; strongest local maximum within 0.05 c/d of the injected frequency (and of
                         its Nyquist mirror) with its S/N
usage: puls_spec_remote.py <fits_dir> <puls_meta.csv> <puls_inject.csv> <out_dir> <tag> [workers]
"""
import glob, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.timeseries import LombScargle

K = 20
FMIN, FMAX = 0.1, 50.0
SN_KEEP = 4.0
INJ_F = (1.0, 5.0, 10.0, 20.0)
INJ_A = (0.5, 1.0, 2.0)   # mmag


def load(path):
    d = fits.getdata(path, 1)
    col = "cal_psf_flux" if np.isfinite(d["cal_psf_flux"]).any() else "cal_aper_flux"
    ok = np.isfinite(d[col]) & (d["TESS_flags"] == 0) & (d["TGLC_flags"] == 0) & (d[col] > 0) & np.isfinite(d["time"])
    t = d["time"][ok].astype(float); fl = d[col][ok].astype(float)
    o = np.argsort(t)
    return t[o], -2.5 * np.log10(fl[o] / np.median(fl[o])) * 1000.0, col   # mmag


def orbital_residual(t, y, forb):
    ph = 2 * np.pi * forb * t
    A = np.column_stack([np.ones_like(t)] + [f(k * ph) for k in range(1, K + 1) for f in (np.cos, np.sin)])
    keep = np.ones(len(t), bool)
    for _ in range(5):
        c, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        r = y - A @ c
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        new = np.abs(r - np.median(r[keep])) < 5 * s
        if (new == keep).all():
            break
        keep = new
    return r, keep


def spectrum(t, r):
    T = t.max() - t.min()
    dt = np.median(np.diff(t)); nyq = 0.5 / dt
    fmax = min(FMAX, nyq)
    df = 1.0 / (10.0 * T)
    f = np.arange(FMIN, fmax, df)
    p = LombScargle(t, r, fit_mean=False, center_data=True, normalization="psd").power(f, method="fast")
    a = np.sqrt(np.clip(4.0 * p / len(t), 0, None))
    return f, a, T, dt, nyq, fmax


def noise_at(f, a, i, T):
    w = (np.abs(f - f[i]) <= 1.0) & (np.abs(f - f[i]) > 3.0 / T)
    return float(np.median(a[w])) if w.sum() > 10 else np.nan


def peaks(f, a, T):
    from scipy.ndimage import median_filter
    n = max(3, int(round(2.0 / (f[1] - f[0]))) | 1)
    rough = median_filter(a, size=n, mode="nearest")
    loc = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:])) + 1
    loc = loc[a[loc] > 0.8 * SN_KEEP * rough[loc]]
    out = []
    for i in loc:
        nz = noise_at(f, a, i, T)
        if np.isfinite(nz) and a[i] / nz > SN_KEEP:
            out.append((f[i], a[i], nz, a[i] / nz))
    out.sort(key=lambda x: -x[3])
    return out[:300]


def near_peak(f, a, T, f0):
    w = np.flatnonzero(np.abs(f - f0) <= 0.05)
    if len(w) == 0:
        return np.nan, np.nan, np.nan
    i = w[np.argmax(a[w])]
    nz = noise_at(f, a, i, T)
    return f[i], a[i], a[i] / nz if nz > 0 else np.nan


def one(job):
    path, sid, forb, inject, seed = job
    try:
        t, y, col = load(path)
    except Exception as e:
        return dict(sector=None, err=str(e)[:80], path=path), [], []
    sec = int(re.search(r"-s(\d+)-", path).group(1))
    row = dict(source_id=sid, sector=sec, n=len(t), flux=col)
    if len(t) < 50:
        return row, [], []
    r, keep = orbital_residual(t, y, forb)
    tk, rk = t[keep], r[keep]
    f, a, T, dt, nyq, fmax = spectrum(tk, rk)
    band = (f > 5) & (f < min(20, fmax))
    row.update(n_used=int(keep.sum()), T=T, dt_s=dt * 86400, nyq=nyq, fmax=fmax, rms=float(np.std(rk)),
               noise_5_20=float(np.median(a[band])) if band.any() else np.nan,
               noise_0p3_3=float(np.median(a[(f > 0.3) & (f < 3)])))
    pk = [dict(source_id=sid, sector=sec, freq=x[0], amp=x[1], noise=x[2], sn=x[3]) for x in peaks(f, a, T)]
    inj = []
    if inject:
        rng = np.random.default_rng(seed)
        for fi in INJ_F:
            for ai in INJ_A:
                phi = rng.uniform(0, 2 * np.pi)
                yi = y + ai * np.sin(2 * np.pi * fi * t + phi)
                ri, ki = orbital_residual(t, yi, forb)
                fj, aj, Tj, *_ = spectrum(t[ki], ri[ki])
                for which, f0 in (("direct", fi), ("mirror", 2 * nyq - fi)):
                    if f0 < FMIN or f0 > fmax:
                        continue
                    pf, pa, ps = near_peak(fj, aj, Tj, f0)
                    inj.append(dict(source_id=sid, sector=sec, f_inj=fi, a_inj=ai, which=which, f0=f0, freq=pf, amp=pa, sn=ps))
    return row, pk, inj


def main():
    fdir, meta, injl, outd, tag = Path(sys.argv[1]), pd.read_csv(sys.argv[2]), pd.read_csv(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
    nw = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    outd.mkdir(parents=True, exist_ok=True)
    meta = meta.drop_duplicates("dr3_source_id").set_index("dr3_source_id")
    inj = set(injl.source_id.astype(np.int64))
    jobs = []
    for fp in sorted(glob.glob(str(fdir / "hlsp_tglc_*.fits"))):
        g = re.search(r"gaiaid-(\d+)-s(\d+)", fp); dr3 = int(g.group(1))
        if dr3 not in meta.index:
            continue
        sid = int(meta.loc[dr3, "source_id"])
        jobs.append((fp, sid, float(meta.loc[dr3, "frequency"]), sid in inj, sid % (2 ** 32)))
    print("files", len(jobs), flush=True)
    rows, pks, injs = [], [], []
    with ProcessPoolExecutor(nw) as ex:
        for k, (r, p, i) in enumerate(ex.map(one, jobs, chunksize=4), 1):
            rows.append(r); pks += p; injs += i
            if k % 200 == 0:
                print(k, flush=True)
    pd.DataFrame(rows).to_parquet(outd / f"sectors_{tag}.parquet")
    pd.DataFrame(pks, columns=["source_id", "sector", "freq", "amp", "noise", "sn"]).to_parquet(outd / f"peaks_{tag}.parquet")
    pd.DataFrame(injs, columns=["source_id", "sector", "f_inj", "a_inj", "which", "f0", "freq", "amp", "sn"]).to_parquet(outd / f"inject_{tag}.parquet")
    print("done", len(rows), len(pks), len(injs), flush=True)


if __name__ == "__main__":
    main()
