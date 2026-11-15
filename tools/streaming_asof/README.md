# Cross-section asof merge benchmark

Realistic version of the streaming-asof use case:

- 3,000 symbols, 2,500 trading days, 7,500,000 master rows.
- Master and ten signal files are sorted by `(timestamp, symbol)`.
- Every signal has sparse, noisy coverage: the inclusion probability varies
  by signal and by symbol, and there are holes on individual days.
- A signal value persists until that symbol's next signal row.

`generate.py` writes `master.parquet`, `signal_0.parquet` ...
`signal_9.parquet`, and `meta.json` with row counts, null counts and a
per-signal checksum over the expected merged values.

The Rust example `crates/polars/examples/streaming_asof.rs` builds the plan
with `join_asof(..., cross_section=True)`, consumes `collect_batches`, and
reports the peak Rust heap from a counting allocator.

```bash
.venv/bin/python tools/streaming_asof/generate.py --out /tmp/asof-data

POLARS_MAX_THREADS=1 \
POLARS_IDEAL_MORSEL_SIZE=3000 \
POLARS_ROW_GROUP_PREFETCH_SIZE=1 \
POLARS_ROW_GROUP_PREFETCH_KBYTES_BUDGET=1 \
cargo run --release -p polars --example streaming_asof --features \
  lazy,parquet,asof_join,dtype-date,async -- /tmp/asof-data
```

`total` is the joined in-memory frame: 7,500,000 rows x 104 bytes =
780,000,000 bytes (743.87 MiB). `total / 100` is 7,800,000 bytes
(7.44 MiB).

## Measured verdict

On the 15,000-row row-group layout (5 days per row group), with one
pipeline and one prefetched row group per source:

| Plan | Peak Rust heap | Ratio to target |
|---|---|---|
| master scan only | 3.08 MiB | 2.4x under |
| master + 1 signal | 5.67 MiB | 1.3x over |
| master + 2 signals | 8.09 MiB | 1.1x over |
| master + 5 signals | 16.51 MiB | 2.3x over |
| master + 10 signals | 31.72 MiB | 4.3x over |

Correctness is exact for all ten signals (checksum and null counts), but
the memory bound is not met when the merge is expressed as ten chained
`join_asof` nodes over ten separate `scan_parquet` pipelines. Each extra
signal scan adds about 2.6 MiB of fixed streaming-scan overhead, which
dominates the O(keys) merge state.

The earlier single-node prototype measured 2.17 MiB on 3M rows by reading
the ten right files itself with one small record batch each. The same
design would need to be re-measured on this 7.5M sparse dataset, but it is
the only design with a plausible path to the bound. Bringing it into
Polars means a dedicated operator that owns its right-side readers (or a
single combined right scan), not ten generic parquet scans.
