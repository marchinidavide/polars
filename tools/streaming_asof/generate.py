"""Generate the timestamp-major cross-section asof-merge benchmark data.

The master and every signal file are sorted by ``(timestamp, symbol)``.
Signal files have sparse, noisy coverage: not every symbol has a value on
every day, and the coverage probability varies per signal and per symbol.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SECURITIES = 3000
DAYS = 2500
SIGNALS = 10
ROW_GROUP_DAYS = 1
MASK64 = (1 << 64) - 1
NULL_CHECKSUM = np.uint64(0xDEADBEEFDEADBEEF)
MIX = np.uint64(0x9E3779B97F4A7C15)


def mix(hashes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Vectorised version of the Rust checksum mix."""
    x = hashes ^ (values * MIX)
    return ((x << np.uint64(13)) | (x >> np.uint64(51))) & np.uint64(MASK64)


def signal_value(symbol: np.ndarray, day: int, index: int) -> np.ndarray:
    raw = symbol.astype(np.int64) * 31 + day * 17 + index * 7
    return (raw % 1000).astype(np.float64) / 10.0 - 50.0


def writer(path: Path, schema: pa.Schema) -> pq.ParquetWriter:
    return pq.ParquetWriter(
        path,
        schema,
        compression="zstd",
        use_dictionary=False,
        write_statistics=False,
        data_page_size=64 * 1024,
        write_batch_size=1024,
        version="2.6",
        data_page_version="2.0",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--days", type=int, default=DAYS)
    parser.add_argument("--securities", type=int, default=SECURITIES)
    args = parser.parse_args()

    days = args.days
    securities = args.securities
    args.out.mkdir(parents=True, exist_ok=True)

    master_schema = pa.schema(
        [
            ("timestamp", pa.date32()),
            ("symbol", pa.int32()),
            ("price", pa.float64()),
            ("volume", pa.int64()),
        ]
    )
    signal_schemas = [
        pa.schema(
            [
                ("timestamp", pa.date32()),
                ("symbol", pa.int32()),
                (f"signal_{i}", pa.float64()),
            ]
        )
        for i in range(SIGNALS)
    ]

    master_writer = writer(args.out / "master.parquet", master_schema)
    signal_writers = [
        writer(args.out / f"signal_{i}.parquet", signal_schemas[i])
        for i in range(SIGNALS)
    ]

    rng = np.random.default_rng(20261111)
    symbols = np.arange(securities, dtype=np.int32)
    symbol_factor = 0.55 + 0.45 * (
        (symbols.astype(np.int64) * 2654435761 + 40503) % 1000
    ) / 999.0
    base_coverage = np.array([0.55 + 0.04 * i for i in range(SIGNALS)])

    last = [np.full(securities, np.nan, dtype=np.float64) for _ in range(SIGNALS)]
    signal_hashes = np.zeros(SIGNALS, dtype=np.uint64)
    null_counts = np.zeros(SIGNALS, dtype=np.int64)
    master_rows = 0
    signal_rows = np.zeros(SIGNALS, dtype=np.int64)

    chunk_master = {key: [] for key in ("timestamp", "symbol", "price", "volume")}
    chunk_signals = [
        {key: [] for key in ("timestamp", "symbol", f"signal_{i}")}
        for i in range(SIGNALS)
    ]

    def flush_chunks() -> None:
        if not chunk_master["timestamp"]:
            return
        master_writer.write_table(
            pa.table(
                {
                    "timestamp": pa.array(
                        np.concatenate(chunk_master["timestamp"]), type=pa.date32()
                    ),
                    "symbol": pa.array(np.concatenate(chunk_master["symbol"])),
                    "price": pa.array(np.concatenate(chunk_master["price"])),
                    "volume": pa.array(np.concatenate(chunk_master["volume"])),
                }
            )
        )
        for i in range(SIGNALS):
            if not chunk_signals[i]["timestamp"]:
                continue
            signal_writers[i].write_table(
                pa.table(
                    {
                        "timestamp": pa.array(
                            np.concatenate(chunk_signals[i]["timestamp"]),
                            type=pa.date32(),
                        ),
                        "symbol": pa.array(np.concatenate(chunk_signals[i]["symbol"])),
                        f"signal_{i}": pa.array(
                            np.concatenate(chunk_signals[i][f"signal_{i}"])
                        ),
                    }
                )
            )
        for key in chunk_master:
            chunk_master[key].clear()
        for signal in chunk_signals:
            for key in signal:
                signal[key].clear()

    for day in range(days):
        timestamp = np.full(securities, day, dtype=np.int32)
        price = 100.0 + symbols.astype(np.float64) * 0.01 + day * 0.1
        volume = 1000 + symbols.astype(np.int64) + day

        chunk_master["timestamp"].append(timestamp)
        chunk_master["symbol"].append(symbols)
        chunk_master["price"].append(price)
        chunk_master["volume"].append(volume)

        master_rows += securities

        for i in range(SIGNALS):
            coverage = np.clip(base_coverage[i] * symbol_factor, 0.0, 1.0)
            mask = rng.random(securities) < coverage
            values = signal_value(symbols.astype(np.int64), day, i)
            last[i][mask] = values[mask]
            expected = last[i]
            expected_bits = np.where(
                np.isnan(expected), NULL_CHECKSUM, expected.view(np.uint64)
            )
            day_hash = np.bitwise_xor.reduce(
                mix(np.zeros_like(expected_bits), expected_bits)
            )
            signal_hashes[i] = mix(signal_hashes[i], day_hash)
            null_counts[i] += int(np.isnan(expected).sum())

            selected = np.flatnonzero(mask)
            if selected.size:
                chunk_signals[i]["timestamp"].append(timestamp[selected])
                chunk_signals[i]["symbol"].append(symbols[selected])
                chunk_signals[i][f"signal_{i}"].append(values[selected])
                signal_rows[i] += selected.size

        if (day + 1) % ROW_GROUP_DAYS == 0:
            flush_chunks()

    flush_chunks()
    master_writer.close()
    for signal_writer in signal_writers:
        signal_writer.close()

    row_bytes = 4 + 4 + 8 + 8 + SIGNALS * 8
    total_bytes = master_rows * row_bytes
    meta = {
        "securities": securities,
        "days": days,
        "signals": SIGNALS,
        "rows": master_rows,
        "signal_rows": signal_rows.tolist(),
        "null_counts": null_counts.tolist(),
        "signal_checksums": [f"{int(h):016x}" for h in signal_hashes],
        "row_bytes": row_bytes,
        "total_bytes": total_bytes,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
