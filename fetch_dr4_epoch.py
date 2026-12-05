"""DR4 epoch photometry for selected contact binaries, read by HTTP range requests from the public CDN.

Usage: python fetch_dr4_epoch.py [--n 10]
Writes per-source parquet files and a log to E:/research_data/oconnell_dr4/test.
"""
import argparse, json, re, time
from collections import defaultdict
from pathlib import Path

import fsspec
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc

CDN = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Photometry/EpochPhotometry/"
OUT = Path("E:/research_data/oconnell_dr4/test")
MEAS = Path("C:/Users/bmffr/Desktop/Career/공백탐색_엔진_20261202/측정결과.csv")
COLS = ["source_id", "transit_id", "g_obs_time", "g_flux", "g_flux_error", "g_mag",
        "bp_obs_time", "bp_mag", "bp_flux_over_error", "rp_obs_time", "rp_mag", "rp_flux_over_error",
        "transit_acq_flags", "transit_proc_flags"]


def tile_id(source_id):
    hp = int(source_id) >> 35
    return format(hp >> 24, "X") + "".join(str((hp >> (2 * j)) & 3) for j in range(11, -1, -1))


def file_index():
    cache = OUT / "epoch_file_sizes.txt"
    if not cache.exists():
        with fsspec.open(CDN + "_data_file_sizes.txt", "rt") as f:
            cache.write_text(f.read(), encoding="utf-8")
    by_region = defaultdict(list)
    for line in cache.read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"\./(data/region=([0-9A-F]+)/[^\t]+)\t(\d+)", line.strip())
        if m:
            by_region[m[2]].append(m[1])
    for v in by_region.values():
        v.sort()
    return by_region


def footer_range(rel, cache):
    if rel not in cache:
        with fsspec.open(CDN + rel, "rb", block_size=2**16) as f:
            md = pq.ParquetFile(f).metadata
            idx = md.schema.to_arrow_schema().get_field_index("source_id")
            lo = min(md.row_group(i).column(idx).statistics.min for i in range(md.num_row_groups))
            hi = max(md.row_group(i).column(idx).statistics.max for i in range(md.num_row_groups))
        cache[rel] = [lo, hi]
    return cache[rel]


def locate(sid, files, cache):
    lo, hi = 0, len(files) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        a, b = footer_range(files[mid], cache)
        if sid < a:
            hi = mid - 1
        elif sid > b:
            lo = mid + 1
        else:
            return files[mid]
    return None


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="sources per group")
    ap.add_argument("--gmax", type=float, default=None, help="take every measured source brighter than this G, regardless of asymmetry")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(MEAS)
    d = d[d.status == "ok"].copy()
    d["stable"] = d.order_stable & d.frequency_stable & d.extrema_definition_stable
    cand = d[(d.G_snr >= 3) & d.stable].nsmallest(a.n, "phot_g_mean_mag").assign(group="candidate")
    pool = d[(d.G_snr < 1) & ~d.source_id.isin(cand.source_id)]
    ctrl = pd.concat([pool.iloc[(pool.phot_g_mean_mag - g).abs().argsort()[:1]] for g in cand.phot_g_mean_mag])
    ctrl = ctrl.drop_duplicates("source_id").assign(group="control")
    sel = pd.concat([cand, ctrl])
    if a.gmax is not None:
        sel = d[d.phot_g_mean_mag < a.gmax].copy()
        sel["group"] = (sel.G_snr >= 3) & sel.stable
        sel["group"] = sel.group.map({True: "dr3_candidate", False: "other"})
    sel[["source_id", "group", "phot_g_mean_mag", "bp_rp", "frequency", "reference_time", "delta_G", "sigma_G", "G_snr"]].to_csv(OUT / "selection.csv", index=False)

    regions = file_index()
    cache_path = OUT / "footer_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    log = []
    for _, r in sel.iterrows():
        sid = int(r.source_id)
        t0 = time.time()
        old = Path("E:/research_data/oconnell_dr4/test") / f"ep_{sid}.parquet"
        if old.exists() and not (OUT / old.name).exists():
            (OUT / old.name).write_bytes(old.read_bytes())
        if (OUT / old.name).exists():
            log.append(dict(source_id=sid, group=r.group, rows=pq.read_metadata(OUT / old.name).num_rows, seconds=0, reused=True))
            continue
        tid = tile_id(sid)
        reg = max((k for k in regions if tid.startswith(k)), key=len, default=None)
        rel = locate(sid, regions[reg], cache) if reg else None
        n = 0
        if rel:
            with fsspec.open(CDN + rel, "rb", block_size=2**20) as f:
                t = pq.read_table(f, columns=COLS, filters=[("source_id", "=", sid)])
            n = t.num_rows
            if n:
                pq.write_table(t, OUT / f"ep_{sid}.parquet")
        rec = dict(source_id=sid, group=r.group, region=reg, file=rel, rows=n, seconds=round(time.time() - t0, 1))
        log.append(rec)
        print(rec, flush=True)
        cache_path.write_text(json.dumps(cache))
    pd.DataFrame(log).to_csv(OUT / "fetch_log.csv", index=False)


if __name__ == "__main__":
    main()
