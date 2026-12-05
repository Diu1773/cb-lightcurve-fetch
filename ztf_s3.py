"""ZTF DR24 light curves for a target list, read from the public HATS Parquet copy on S3 (no per-object API calls).

Targets are grouped by HATS partition (via the order-9 map); in each partition file only the row groups whose
_healpix_29 range covers a target are read, and rows within 2" of a target (position moved to epoch 2020.0) are kept.
Usage: python ztf_s3.py <targets.csv: source_id,ra,dec,pmra,pmdec> <out_dir> [--shard k --nshard n] [--limit N]
"""
import argparse, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import s3fs
from cdshealpix.nested import lonlat_to_healpix, neighbours
import astropy.units as u

BASE = "ipac-irsa-ztf/ztf/enhanced/dr24/lc/hats/ztf_dr24_lc-hats/"
META = ["_healpix_29", "objectid", "filterid", "fieldid", "rcid", "objra", "objdec", "nepochs"]
LC = ["lightcurve"]
R_ARCSEC = 2.0
K = 16  # order used to build the search ranges (pixel ~3.2")


def ranges(ra, dec):
    pix = np.asarray(lonlat_to_healpix(ra * u.deg, dec * u.deg, K), dtype=np.int64)
    nb = np.asarray(neighbours(pix, K), dtype=np.int64)  # (n, 9) including the pixel itself
    allp = nb.T
    sh = 2 * (29 - K)
    return allp << sh, (allp + 1) << sh  # (9, n) lo/hi in order-29 units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets"); ap.add_argument("out")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fs = s3fs.S3FileSystem(anon=True, default_block_size=8 << 20)
    t = pd.read_csv(a.targets)
    dt = 2020.0 - 2017.5
    t["ra20"] = t.ra + t.pmra.fillna(0) * dt / 3.6e6 / np.cos(np.radians(t.dec))
    t["dec20"] = t.dec + t.pmdec.fillna(0) * dt / 3.6e6
    t = t[t.dec20 > -31].reset_index(drop=True)
    h9 = np.asarray(lonlat_to_healpix(t.ra20.values * u.deg, t.dec20.values * u.deg, 9), dtype=np.int64)
    m = pd.read_csv(fs.open(BASE + "healpix9_to_partition.txt"))
    m = m.set_index("_healpix_9")
    t["Norder"] = m.Norder.reindex(h9).values
    t["Npix"] = m.Npix.reindex(h9).values
    t = t.dropna(subset=["Npix"])
    parts = sorted(t.groupby(["Norder", "Npix"]).groups.keys())[a.shard::a.nshard]
    done_path = out / "done.txt"
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    parts = [p for p in parts if f"{int(p[0])}_{int(p[1])}" not in done][: a.limit]
    print("partitions", len(parts), "targets", len(t), flush=True)
    t0, nbytes, nhit = time.time(), 0, 0
    for i, (o, n) in enumerate(parts, 1):
        o, n = int(o), int(n)
        tt = t[(t.Norder == o) & (t.Npix == n)]
        lo, hi = ranges(tt.ra20.values, tt.dec20.values)
        d = f"{BASE}dataset/Norder={o}/Dir={n // 10000 * 10000}/Npix={n}"
        got = []
        for f in fs.ls(d):
            pf = pq.ParquetFile(fs.open(f))
            md = pf.metadata
            ci = md.schema.to_arrow_schema().get_field_index("_healpix_29")
            for g in range(md.num_row_groups):
                st = md.row_group(g).column(0).statistics
                gmin, gmax = st.min, st.max
                if not np.any((lo <= gmax) & (hi > gmin)):
                    continue
                meta = pf.read_row_group(g, columns=META).to_pandas()
                h = meta._healpix_29.values
                keep = np.zeros(len(h), bool)
                for j in range(lo.shape[1]):
                    for r in range(lo.shape[0]):
                        keep |= (h >= lo[r, j]) & (h < hi[r, j])
                if not keep.any():
                    continue
                lc = pf.read_row_group(g, columns=META + LC)
                nbytes += md.row_group(g).total_byte_size
                sub = lc.filter(pa.array(keep)).to_pandas()
                # nearest target within radius
                cosd = np.cos(np.radians(sub.objdec.values))[:, None]
                dra = (sub.objra.values[:, None] - tt.ra20.values[None, :]) * cosd
                dd = sub.objdec.values[:, None] - tt.dec20.values[None, :]
                sep = np.hypot(dra, dd) * 3600
                j = sep.argmin(1)
                ok = sep[np.arange(len(j)), j] < R_ARCSEC
                sub = sub[ok].copy()
                sub.insert(0, "source_id", tt.source_id.values[j[ok]])
                sub["sep"] = sep[np.arange(len(j)), j][ok]
                got.append(sub)
        if got:
            g = pd.concat(got)
            nhit += g.source_id.nunique()
            pq.write_table(pa.Table.from_pandas(g, preserve_index=False), out / f"p{o}_{n}.parquet")
        with open(done_path, "a") as fh:
            fh.write(f"{o}_{n}\n")
        if i % 10 == 0 or i == len(parts):
            el = time.time() - t0
            print(f"{i}/{len(parts)} hit {nhit} read {nbytes/1e9:.1f} GB {el:.0f}s", flush=True)


if __name__ == "__main__":
    main()
