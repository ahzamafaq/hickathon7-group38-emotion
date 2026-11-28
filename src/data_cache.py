"""Step 0: stream the raw CSVs into parquet caches (float32) and draw the 10 % stratified sample.

Outputs (in ``$HK_OUT/cache/``, default ``outputs/cache/``), for each split in ``train``, ``test``, ``italy``:

* ``<split>_num.parquet``: ``id`` + the 214 numeric feature columns as float32;
* ``<split>_meta.parquet``: ``id``, ``source``, ``date`` (date32), ``year``;
* ``<split>_text.parquet``: ``id``, ``clean_text``;

and ``sample10.parquet``: 10 % of train + test, stratified by source x decade (seed 38), all columns + ``split``.

Italy has no ``id`` and no ``source`` column: it gets ``id = "it_<n>"`` (row order, from 0) and ``source = "italy"``.
Train/test ids stay int64 as in the raw files.

The CSVs contain quoted text with embedded newlines, so the reader uses ``newlines_in_values=True`` and the
row count is checked against an independent parser (Python's ``csv`` module) after writing.

Run: ``python src/data_cache.py [train test italy sample]`` (Task 2 needs only ``train test italy``)
"""
from __future__ import annotations

import csv
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hk_utils import CACHE, NON_NUMERIC, RAW_FILES, track  # noqa: E402

BLOCK_SIZE = 64 << 20  # 64 MB per streamed block
SEED = 38


def read_header(path: Path) -> list[str]:
    """Return the column names of a CSV file (first record, parsed with the csv module)."""
    with open(path, newline="", encoding="utf-8") as fh:
        return next(csv.reader(fh))


def count_records_csv_module(path: Path) -> int:
    """Count data records with Python's ``csv`` module: an independent check of the pyarrow row count.

    The csv module honours quoted fields that contain newlines, so this is the true number of records
    (header excluded), not the number of physical lines.
    """
    csv.field_size_limit(sys.maxsize)
    n = 0
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader)
        for _ in reader:
            n += 1
    return n


def count_physical_lines(path: Path) -> int:
    """Count newline characters (physical lines), to see whether multi-line quoted text exists."""
    n = 0
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(1 << 24)
            if not buf:
                break
            n += buf.count(b"\n")
    return n


def cache_split(split: str) -> dict:
    """Stream one raw CSV into ``<split>_num/_meta/_text.parquet`` and return basic counts.

    Numeric columns are converted to float32 at parse time; dates are parsed with ``%Y-%m-%d``
    (unparseable dates become null and are counted in the result).
    """
    path = RAW_FILES[split]
    header = read_header(path)
    numeric = [c for c in header if c not in NON_NUMERIC]
    col_types = {c: pa.float32() for c in numeric}
    has_id = "id" in header
    has_source = "source" in header
    if has_id:
        col_types["id"] = pa.int64()
    for c in ("clean_text", "date", "source"):
        if c in header:
            col_types[c] = pa.string()

    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=BLOCK_SIZE, use_threads=True),
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(column_types=col_types, strings_can_be_null=False),
    )
    id_type = pa.int64() if has_id else pa.string()
    num_schema = pa.schema([("id", id_type)] + [(c, pa.float32()) for c in numeric])
    meta_schema = pa.schema([("id", id_type), ("source", pa.string()), ("date", pa.date32()),
                             ("year", pa.int16())])
    text_schema = pa.schema([("id", id_type), ("clean_text", pa.string())])
    out = {k: CACHE / f"{split}_{k}.parquet" for k in ("num", "meta", "text")}
    writers = {
        "num": pq.ParquetWriter(out["num"], num_schema, compression="zstd"),
        "meta": pq.ParquetWriter(out["meta"], meta_schema, compression="zstd"),
        "text": pq.ParquetWriter(out["text"], text_schema, compression="zstd"),
    }
    n_rows, n_bad_dates, n_null_text = 0, 0, 0
    try:
        for batch in reader:
            nb = batch.num_rows
            if has_id:
                ids = batch.column("id")
            else:
                ids = pa.array([f"it_{i}" for i in range(n_rows, n_rows + nb)], pa.string())
            src = batch.column("source") if has_source else pa.array(["italy"] * nb, pa.string())
            date_str = batch.column("date")
            ts = pc.strptime(date_str, format="%Y-%m-%d", unit="s", error_is_null=True)
            dates = pc.cast(ts, pa.date32())
            # the year survives invalid dates such as "2015-00-26" (month 00): take it from the string
            has_year = pc.fill_null(pc.match_substring_regex(date_str, r"^\d{4}-"), False)
            year_str = pc.if_else(has_year, pc.utf8_slice_codeunits(date_str, 0, 4), pa.scalar(None, pa.string()))
            years = pc.cast(year_str, pa.int16())
            n_bad_dates += pc.sum(pc.is_null(dates)).as_py() or 0
            text = batch.column("clean_text")
            n_null_text += batch.column("clean_text").null_count
            writers["num"].write_table(pa.Table.from_arrays([ids] + [batch.column(c) for c in numeric],
                                                            schema=num_schema))
            writers["meta"].write_table(pa.Table.from_arrays([ids, src, dates, years], schema=meta_schema))
            writers["text"].write_table(pa.Table.from_arrays([ids, text], schema=text_schema))
            n_rows += nb
    finally:
        for w in writers.values():
            w.close()
    return {"split": split, "rows_pyarrow": n_rows, "n_numeric": len(numeric), "bad_dates": n_bad_dates,
            "null_text": n_null_text, "has_id": has_id, "has_source": has_source}


def build_sample10(frac: float = 0.10, seed: int = SEED) -> dict:
    """Draw ``frac`` of train + test, stratified by source x decade, and write ``sample10.parquet``.

    Within every (source, decade) stratum, ``round(frac * n)`` rows are drawn without replacement with a
    numpy Generator seeded ``seed``. The sample holds every column (numeric, meta, text) plus ``split``.
    """
    metas = []
    for split in ("train", "test"):
        m = pq.read_table(CACHE / f"{split}_meta.parquet", columns=["id", "source", "year"]).to_pandas()
        m["split"] = split
        metas.append(m)
    import pandas as pd

    meta = pd.concat(metas, ignore_index=True)
    meta["decade"] = (meta["year"] // 10 * 10).astype("Int64")
    rng = np.random.default_rng(seed)
    chosen = []
    for _, g in meta.groupby(["source", "decade"], sort=True, dropna=False):
        k = int(round(frac * len(g)))
        if k > 0:
            chosen.append(g.index.to_numpy()[rng.choice(len(g), size=k, replace=False)])
    chosen = np.sort(np.concatenate(chosen))
    pick = meta.loc[chosen, ["id", "split"]]
    parts = []
    for split in ("train", "test"):
        ids = pa.array(pick.loc[pick["split"] == split, "id"].to_numpy(), pa.int64())
        tabs = {}
        for kind in ("num", "meta", "text"):
            pf = pq.ParquetFile(CACHE / f"{split}_{kind}.parquet")
            kept = [b.filter(pc.is_in(b.column("id"), value_set=ids)) for b in pf.iter_batches(batch_size=65536)]
            tabs[kind] = pa.Table.from_batches(kept).to_pandas()
        df = tabs["meta"].merge(tabs["text"], on="id").merge(tabs["num"], on="id")
        df.insert(1, "split", split)
        parts.append(df)
        del tabs
        gc.collect()
    sample = pd.concat(parts, ignore_index=True)
    sample.to_parquet(CACHE / "sample10.parquet", compression="zstd", index=False)
    strata = (sample.assign(decade=sample["year"] // 10 * 10).groupby(["source", "decade"]).size())
    return {"sample_rows": len(sample), "pool_rows": len(meta), "strata": {f"{a}|{b}": int(v)
                                                                           for (a, b), v in strata.items()}}


def main(steps: list[str]) -> None:
    """Run the requested steps (default: all three splits, then the sample) and save a JSON report."""
    CACHE.mkdir(parents=True, exist_ok=True)
    report_path = CACHE / "cache_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    for split in ("train", "test", "italy"):
        if split not in steps:
            continue
        with track(f"cache {split}") as st:
            res = cache_split(split)
            gc.collect()
        res.update(runtime_s=round(st["runtime_s"], 1), peak_rss_mb=round(st["peak_rss_mb"]))
        with track(f"count {split} (csv module)") as st2:
            res["rows_csv_module"] = count_records_csv_module(RAW_FILES[split])
            res["physical_lines_minus_header"] = count_physical_lines(RAW_FILES[split]) - 1
        res["count_runtime_s"] = round(st2["runtime_s"], 1)
        res["rows_match"] = res["rows_csv_module"] == res["rows_pyarrow"]
        print(json.dumps(res), flush=True)
        report[split] = res
        report_path.write_text(json.dumps(report, indent=2))
    if "sample" in steps:
        with track("sample10") as st:
            res = build_sample10()
        res.update(runtime_s=round(st["runtime_s"], 1), peak_rss_mb=round(st["peak_rss_mb"]))
        print(json.dumps({k: v for k, v in res.items() if k != "strata"}), flush=True)
        report["sample10"] = res
        report_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or ["train", "test", "italy", "sample"])
