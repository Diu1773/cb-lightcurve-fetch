"""Per-window light-curve fit shared by every survey (analysis plan P1).

One window = one stretch of one survey in one band (Gaia time third, TESS sector, ZTF filter-season, ASAS-SN band-season,
ASAS-3 / SuperWASP season). All times are first put on BJD_TDB. Phase is taken from the DR4 ephemeris,
phase 0 = primary minimum. In each window a 4th-order Fourier series is fitted to normalised flux, with one additive offset per
instrument group (ZTF object id, ASAS-SN camera) so that zero-point steps do not leak into the shape.

Quantities per window
  delta  = 2 (F_I - F_II) / (F_I + F_II), F_I and F_II the curve maxima in phase 0.15-0.35 and 0.65-0.85
  oc1    = time of the curve minimum in phase -0.15..0.15, minus the ephemeris prediction (seconds)
  oc2    = time of the curve minimum in phase 0.35..0.65, minus the ephemeris prediction for phase 0.5 (seconds)
Errors: residual bootstrap (nboot refits), multiplied by beta >= 1, the red-noise factor from residuals averaged within
fixed time bins of 0.05 P (beta = rms of bin means / rms expected for white noise).
Coverage flags: number of points in each maximum and minimum zone, largest phase gap.
"""
import numpy as np

K = 4
GRID = np.linspace(0, 1, 2000, endpoint=False)
ZMAX1 = (GRID > 0.15) & (GRID < 0.35)
ZMAX2 = (GRID > 0.65) & (GRID < 0.85)
ZMIN1 = (GRID < 0.15) | (GRID > 0.85)
ZMIN2 = (GRID > 0.35) & (GRID < 0.65)
L_B = 1.550519768e-8
TDB0_S = -6.55e-5


def design(ph, k=K):
    cols = [np.ones_like(ph)]
    for j in range(1, k + 1):
        cols += [np.cos(2 * np.pi * j * ph), np.sin(2 * np.pi * j * ph)]
    return np.column_stack(cols)


def gaia_tcb_to_tdb(obs_time):
    """Gaia epoch time (barycentric TCB, days from JD 2455197.5) to BJD_TDB."""
    jd = obs_time + 2455197.5
    return jd - (L_B * (jd - 2443144.5003725) * 86400.0 - TDB0_S) / 86400.0


def utc_mjd_to_bjd_tdb(mjd, ra, dec, site):
    """UTC MJD at a ground site to BJD_TDB for one target position."""
    from astropy import units as u
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time
    loc = EarthLocation.of_site(site)
    t = Time(mjd, format="mjd", scale="utc", location=loc)
    ltt = t.light_travel_time(SkyCoord(ra * u.deg, dec * u.deg), kind="barycentric")
    return (t.tdb + ltt).jd


def hjd_utc_to_tdb(hjd):
    """HJD on the UTC scale to the TDB scale (TT-UTC from the leap-second table, TDB-TT < 2 ms neglected).
    The heliocentric-barycentric difference (< 4 s) is not applied."""
    jd_leap = np.array([2451179.5, 2453736.5, 2454832.5, 2456109.5, 2457204.5, 2457754.5])  # 1999-01-01 ... 2017-01-01
    tt_utc = 32.184 + np.array([32, 33, 34, 35, 36, 37])
    k = np.searchsorted(jd_leap, hjd, side="right") - 1
    return hjd + np.where(k >= 0, tt_utc[np.clip(k, 0, None)], 32.184 + 31) / 86400.0


def ephemeris(m):
    """Primary-minimum epoch (BJD_TDB) and period (d) from a DR4 meta row."""
    t0_tcb = m.reference_time + m.derived_primary_ecl_phase / m.frequency
    return float(gaia_tcb_to_tdb(t0_tcb)), 1.0 / float(m.frequency)


def _curve_quantities(c, P):
    f = design(GRID) @ c[:2 * K + 1]
    a, b = f[ZMAX1].max(), f[ZMAX2].max()
    i1 = np.flatnonzero(ZMIN1)[np.argmin(f[ZMIN1])]
    i2 = np.flatnonzero(ZMIN2)[np.argmin(f[ZMIN2])]
    p1 = GRID[i1] if GRID[i1] < 0.5 else GRID[i1] - 1
    # sub-grid minimum by a parabola through the three nearest grid points
    def refine(i):
        y0, y1, y2 = f[(i - 1) % len(f)], f[i], f[(i + 1) % len(f)]
        den = y0 - 2 * y1 + y2
        return 0.5 * (y0 - y2) / den * (GRID[1] - GRID[0]) if den > 0 else 0.0
    p1 += refine(i1)
    p2 = GRID[i2] + refine(i2) - 0.5
    return 2 * (a - b) / (a + b), p1 * P * 86400.0, p2 * P * 86400.0, float(f.max() - f.min())


def _beta(t, r, P):
    """Red-noise factor: residuals averaged in fixed time bins of 0.05 P (bins with >= 2 points); ratio of the rms of bin means
    to the rms expected for white noise. 1 when fewer than 5 such bins exist."""
    b = np.floor((t - t.min()) / (0.05 * P)).astype(np.int64)
    _, inv, cnt = np.unique(b, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    use = cnt >= 2
    if use.sum() < 5:
        return 1.0
    s = np.std(r)
    obs = (sums[use] / cnt[use]) ** 2
    exp = s ** 2 / cnt[use]
    return float(max(1.0, np.sqrt(obs.mean() / exp.mean())))


def fit_window(t, y, t0, P, groups=None, nboot=100, rng=None, min_n=20):
    """t: BJD_TDB, y: normalised flux. groups: instrument label per point (or None)."""
    rng = np.random.default_rng(0) if rng is None else rng
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    g = None if groups is None else np.asarray(groups)[ok]
    if len(t) < min_n:
        return None
    ph = ((t - t0) / P) % 1.0
    A = design(ph)
    if g is not None:
        labs = np.unique(g)
        if len(labs) > 1:
            A = np.column_stack([A] + [(g == L).astype(float) for L in labs[1:]])
    for _ in range(2):
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ c
        mad = 1.4826 * np.median(np.abs(r - np.median(r)))
        keep = np.abs(r) <= 5 * mad
        if keep.all():
            break
        A, y, t, ph = A[keep], y[keep], t[keep], ph[keep]
    if len(y) < min_n:
        return None
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ c
    d, o1, o2, amp = _curve_quantities(c, P)
    boots = np.array([_curve_quantities(np.linalg.lstsq(A, A @ c + rng.choice(r, len(r)), rcond=None)[0], P)[:3]
                      for _ in range(nboot)])
    beta = _beta(t, r, P)
    err = beta * boots.std(axis=0)
    sph = np.sort(ph)
    gap = float(np.max(np.diff(np.r_[sph, sph[0] + 1])))
    zone = lambda lo, hi: int(((ph > lo) & (ph < hi)).sum())
    return dict(n=int(len(y)), t_mid=float(np.median(t)), t_lo=float(t.min()), t_hi=float(t.max()),
                delta=d, delta_err=err[0], oc1_s=o1, oc1_err_s=err[1], oc2_s=o2, oc2_err_s=err[2],
                amp=amp, resid_rms=float(np.std(r)), beta=beta, phase_gap=gap,
                n_max1=zone(0.15, 0.35), n_max2=zone(0.65, 0.85),
                n_min1=int(((ph < 0.15) | (ph > 0.85)).sum()), n_min2=zone(0.35, 0.65))


def seasons(t, gap=60.0):
    """Split times into observing seasons separated by gaps longer than `gap` days; returns a label per point."""
    order = np.argsort(t)
    lab = np.empty(len(t), int)
    lab[order] = np.r_[0, np.cumsum(np.diff(t[order]) > gap)]
    return lab


DELTA_INJ = (0.01, 0.02, 0.04)
TIME_INJ_S = (30.0, 60.0, 120.0)


def inject_recover(t, y, t0, P, groups=None, nboot=30, rng=None, min_n=20):
    """Sensitivity of one window. Takes the fitted curve of the real data and replaces it, keeping the real residuals and sampling:
    (a) maximum II lowered by a Gaussian bump (centre phase 0.75, sigma 0.1) of depth d x (maximum II); the change of delta this
       makes in the noise-free curve is reported as `injected`;
    (b) the curve shifted in time by dt (both minima move by dt).
    Returns rows with injected and recovered changes and the quoted errors."""
    rng = np.random.default_rng(0) if rng is None else rng
    base = fit_window(t, y, t0, P, groups, nboot=nboot, rng=rng, min_n=min_n)
    if base is None:
        return []
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    g = None if groups is None else np.asarray(groups)[ok]
    ph = ((t - t0) / P) % 1.0
    c, *_ = np.linalg.lstsq(design(ph), y, rcond=None)
    model = lambda p: design(p % 1.0) @ c
    resid = y - model(ph)
    mx2 = (design(GRID) @ c)[ZMAX2].max()
    out = []
    for d in DELTA_INJ:
        bump = lambda p: np.exp(-0.5 * (((p - 0.75 + 0.5) % 1 - 0.5) / 0.1) ** 2)
        f0, f1 = model(GRID), model(GRID) - d * mx2 * bump(GRID)
        dd = lambda f: 2 * (f[ZMAX1].max() - f[ZMAX2].max()) / (f[ZMAX1].max() + f[ZMAX2].max())
        yi = model(ph) - d * mx2 * bump(ph) + resid
        r = fit_window(t, yi, t0, P, g, nboot=nboot, rng=rng, min_n=min_n)
        if r is not None:
            out.append(dict(kind="delta", nominal=d, injected=dd(f1) - dd(f0), recovered=r["delta"] - base["delta"], err=r["delta_err"]))
    for dt in TIME_INJ_S:
        yi = model(ph - dt / 86400.0 / P) + resid
        r = fit_window(t, yi, t0, P, g, nboot=nboot, rng=rng, min_n=min_n)
        if r is not None:
            out.append(dict(kind="oc1", nominal=dt, injected=dt, recovered=r["oc1_s"] - base["oc1_s"], err=r["oc1_err_s"]))
            out.append(dict(kind="oc2", nominal=dt, injected=dt, recovered=r["oc2_s"] - base["oc2_s"], err=r["oc2_err_s"]))
    return out
