"""Read one source's rows from a remote parquet file using the page index, fetching only the pages that hold it.

For each wanted column the dictionary page (if any) and the data pages covering the source's rows are fetched
with HTTP range requests, wrapped in a one-column parquet file in memory, and decoded with pyarrow.
Rows are located from the source_id column index (page min/max) and then by decoding those source_id pages.
"""
import io
import struct

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fastparquet.cencoding import ThriftObject, from_buffer

FS = fsspec.filesystem("https")
_footers = {}


def _fetch(url, ranges):
    starts = [a for a, b in ranges]
    ends = [b for a, b in ranges]
    return FS.cat_ranges([url] * len(ranges), starts, ends)


def footer(url, size=None):
    if url not in _footers:
        if size is None:
            size = FS.info(url)["size"]
        tail = _fetch(url, [(max(size - 65536, 0), size)])[0]
        n = struct.unpack("<i", tail[-8:-4])[0]
        raw = tail[-8 - n:-8] if n + 8 <= len(tail) else _fetch(url, [(size - 8 - n, size - 8)])[0]
        _footers[url] = from_buffer(raw)
    return _footers[url]


def _varint(b, i):
    r = s = 0
    while True:
        x = b[i]; i += 1
        r |= (x & 0x7F) << s; s += 7
        if x < 0x80:
            return r, i


def _zz(n):
    return (n >> 1) ^ -(n & 1)


def _value(b, i, t):
    """Thrift compact protocol value of type t at b[i]; returns (value, next index)."""
    if t in (1, 2):
        return t == 1, i
    if t == 3:
        return b[i], i + 1
    if t in (4, 5, 6):
        v, i = _varint(b, i)
        return _zz(v), i
    if t == 7:
        return struct.unpack("<d", b[i:i + 8])[0], i + 8
    if t == 8:
        n, i = _varint(b, i)
        return bytes(b[i:i + n]), i + n
    if t in (9, 10):
        h = b[i]; i += 1
        n, et = h >> 4, h & 0x0F
        if n == 15:
            n, i = _varint(b, i)
        out = []
        for _ in range(n):
            if et in (1, 2):
                v, i = b[i] == 1, i + 1
            else:
                v, i = _value(b, i, et)
            out.append(v)
        return out, i
    if t == 12:
        return _struct(b, i)
    raise ValueError(f"thrift type {t}")


def _struct(b, i=0):
    out, fid = {}, 0
    while True:
        h = b[i]; i += 1
        if h == 0:
            return out, i
        d, t = h >> 4, h & 0x0F
        if d:
            fid += d
        else:
            v, i = _varint(b, i)
            fid = _zz(v)
        out[fid], i = _value(b, i, t)


def parse(raw):
    return _struct(raw, 0)[0]


def _leaf_index(fmd):
    """Map column path name -> (schema element dict, column position)."""
    out, pos = {}, 0
    for el in fmd[2][1:]:
        if el.get(5):  # group node
            continue
        name = el[4].decode() if isinstance(el[4], bytes) else el[4]
        out[name] = (el, pos)
        pos += 1
    return out


def _chunk_file(cc, el, rows_n, dict_bytes, data_bytes):
    """One-column, one-row-group parquet file around raw page bytes."""
    md = dict(cc[3])
    for k in (8, 10, 12, 13, 14, 15, 16):
        md.pop(k, None)
    body = dict_bytes + data_bytes
    md[5] = rows_n
    md[6] = len(body)  # uncompressed size is informational here
    md[7] = len(body)
    if dict_bytes:
        md[11] = 4
        md[9] = 4 + len(dict_bytes)
    else:
        md.pop(11, None)
        md[9] = 4
    root = {4: b"schema", 5: 1, "i32list": [5]}
    leaf = {k: v for k, v in el.items() if k != 7}
    if "i32list" in leaf:
        leaf["i32list"] = [k for k in leaf["i32list"] if k in leaf]
    fmd = {1: 1, "i32list": [1], 2: [root, leaf], 3: rows_n,
           4: [{1: [{2: 4, 3: md}], 2: len(body), 3: rows_n}]}
    meta = bytes(ThriftObject("FileMetaData", fmd).to_bytes())
    return b"PAR1" + body + meta + struct.pack("<i", len(meta)) + b"PAR1"


def _pages_for_rows(oi, r0, r1, rg_rows):
    locs = oi[1]
    firsts = [p[3] for p in locs] + [rg_rows]
    sel = [i for i in range(len(locs)) if firsts[i] < r1 and firsts[i + 1] > r0]
    return sel, firsts


def read_source(url, sid, columns, size=None):
    fmd = footer(url, size)
    _footers.pop(url, None)  # one source per file in practice; keep memory flat
    leaves = _leaf_index(fmd)
    sid_el, sid_pos = leaves["source_id"]
    need = [c for c in columns if c != "source_id"]
    for rg in fmd[4]:
        cols = rg[1]
        cc = cols[sid_pos]
        rr = [(cc[6], cc[6] + cc[7]), (cc[4], cc[4] + cc[5])]
        rr += [(cols[leaves[c][1]][4], cols[leaves[c][1]][4] + cols[leaves[c][1]][5]) for c in need]
        got = _fetch(url, rr)
        ci, oi = parse(got[0]), parse(got[1])
        mins = [struct.unpack("<q", v)[0] for v in ci[2]]
        maxs = [struct.unpack("<q", v)[0] for v in ci[3]]
        hit = [i for i in range(len(mins)) if mins[i] <= sid <= maxs[i]]
        if hit:
            break
    else:
        return None
    rg_rows = rg[3]
    firsts = [p[3] for p in oi[1]] + [rg_rows]
    r_lo, r_hi = firsts[hit[0]], firsts[hit[-1] + 1]
    sid_vals = np.asarray(_read_columns(url, [(cc, sid_el, oi)], r_lo, r_hi, rg_rows)[0])
    rows = np.flatnonzero(sid_vals == sid) + r_lo
    if not len(rows):
        return None
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    specs = [(cols[leaves[c][1]], leaves[c][0], parse(raw)) for c, raw in zip(need, got[2:])]
    vals = _read_columns(url, specs, r0, r1, rg_rows)
    out = dict(zip(need, vals))
    out["source_id"] = pa.array(np.full(r1 - r0, sid, dtype=np.int64))
    return pa.table({c: out[c] for c in columns})


def _read_columns(url, specs, r0, r1, rg_rows):
    """Fetch, in one batch of range requests, the pages of each column covering rows [r0, r1)."""
    ranges, plan = [], []
    for cc, el, oi in specs:
        sel, firsts = _pages_for_rows(oi, r0, r1, rg_rows)
        locs = oi[1]
        ranges.append((locs[sel[0]][1], locs[sel[-1]][1] + locs[sel[-1]][2]))
        dpo = cc[3].get(11)
        if dpo is not None:
            ranges.append((dpo, locs[0][1]))
        plan.append((cc, el, dpo is not None, firsts[sel[0]], firsts[sel[-1] + 1]))
    got = _fetch(url, ranges)
    out, k = [], 0
    for cc, el, has_dict, lo, hi in plan:
        data_bytes = got[k]; k += 1
        dict_bytes = b""
        if has_dict:
            dict_bytes = got[k]; k += 1
        f = _chunk_file(cc, el, hi - lo, dict_bytes, data_bytes)
        col = pq.read_table(io.BytesIO(f)).column(0)
        out.append(col.slice(r0 - lo, r1 - r0).combine_chunks())
    return out
