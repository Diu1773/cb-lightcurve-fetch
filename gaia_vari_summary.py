"""vari_summary for the contact-binary sample: the full-width query is cancelled by the server, so columns are fetched in groups
of 16 (each with source_id) for batches of uploaded source_ids and joined locally. One parquet per id batch; resumable.
usage: gaia_vari_summary.py <ids.csv.gz> <outdir> <batch> <shard> <nshard> [skip,batches]
"""
import io, sys, time
from pathlib import Path
import pandas as pd, pyvo, requests
from astropy.table import Table

svc = pyvo.dal.TAPService("https://gea.esac.esa.int/tap-server/tap")
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def query(q, up, timeout=900):
    for k in range(5):
        try:
            job = svc.submit_job(q, maxrec=5_000_000, uploads={"ids": up}, FORMAT="csv"); job.run(); t0 = time.time(); ph = None
            while ph not in ("COMPLETED", "ERROR", "ABORTED") and time.time() - t0 < timeout:
                time.sleep(5)
                try: ph = job.phase
                except Exception: ph = None
            if ph == "COMPLETED":
                r = requests.get(job.result_uri, timeout=600); r.raise_for_status(); t = pd.read_csv(io.BytesIO(r.content), low_memory=False)
                try: job.delete()
                except Exception: pass
                return t
            try: job.abort(); job.delete()
            except Exception: pass
            raise RuntimeError(str(ph))
        except Exception as e:
            log("retry", k, str(e)[:100]); time.sleep(30 * (k + 1))
    raise RuntimeError("gave up")

out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); B = int(sys.argv[3]); SH, NS = int(sys.argv[4]), int(sys.argv[5])
SKIP = {int(x) for x in sys.argv[6].split(",")} if len(sys.argv) > 6 else set(); MAXB = 10 ** 9
ONLY = [int(x) for x in sys.argv[7].split(",")] if len(sys.argv) > 7 and sys.argv[7] else []
cols = [c for c in svc.run_sync("SELECT column_name FROM tap_schema.columns WHERE table_name='gaiadr4.vari_summary'").to_table().to_pandas().column_name if c != "source_id"]
groups = [cols[i:i + 16] for i in range(0, len(cols), 16)]
ids = pd.read_csv(sys.argv[1]).source_id.astype("int64").values
log("ids", len(ids), "groups", len(groups))
nb = 0
for i in range(0, len(ids), B):
    f = out / f"batch_{i // B:04d}.parquet"
    if (ONLY and ((i // B) not in ONLY or ONLY.index(i // B) % NS != SH)) or (not ONLY and (i // B) % NS != SH) or (i // B) in SKIP or f.exists():
        continue
    if nb >= MAXB:
        break
    up = Table({"source_id": ids[i:i + B]}); t0 = time.time(); t = None
    for g in groups:
        x = query("SELECT x.source_id, " + ", ".join("x." + c for c in g) + " FROM gaiadr4.vari_summary AS x JOIN TAP_UPLOAD.ids AS t ON x.source_id = t.source_id", up)
        t = x if t is None else t.merge(x, on="source_id", how="outer")
    t.to_parquet(f); nb += 1; log(f.name, len(t), t.shape[1], round(time.time() - t0), "s")
log("done", len(list(out.glob("batch_*.parquet"))))
