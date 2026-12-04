//! Bounded-memory cross-section asof merge benchmark.
//!
//! Usage:
//! `cargo run --release -p polars --example streaming_asof --features
//! lazy,parquet,asof_join,dtype-date,async -- DATA_DIR`
//!
//! The data directory is produced by `tools/streaming_asof/generate.py`.
//! `DATA_DIR` defaults to `data` under the current directory.

use std::alloc::{GlobalAlloc, Layout, System};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use polars::lazy::dsl::Engine;
use polars::prelude::*;
use polars_plan::prelude::AExprSorted;

const MIX: u64 = 0x9E37_79B9_7F4A_7C15;
const NULL_CHECKSUM: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const SIGNALS: usize = 10;

struct CountingAlloc;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

impl CountingAlloc {
    fn add(n: usize) {
        let live = LIVE.fetch_add(n, Ordering::Relaxed) + n;
        let mut peak = PEAK.load(Ordering::Relaxed);
        while live > peak {
            match PEAK.compare_exchange_weak(peak, live, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(current) => peak = current,
            }
        }
    }

    fn sub(n: usize) {
        LIVE.fetch_sub(n, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            Self::add(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            Self::add(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        Self::sub(layout.size());
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            Self::sub(layout.size());
            Self::add(new_size);
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn reset_peak() {
    PEAK.store(LIVE.load(Ordering::Relaxed), Ordering::Relaxed);
}

fn mix(hash: u64, value: u64) -> u64 {
    (hash ^ value.wrapping_mul(MIX)).rotate_left(13)
}

fn day_value(value: u64) -> u64 {
    value.wrapping_mul(MIX).rotate_left(13)
}

fn mark_sorted_timestamp(lf: LazyFrame) -> LazyFrame {
    lf.with_columns([col("timestamp").set_sorted_flag(AExprSorted {
        descending: Some(false),
        nulls_last: None,
    })])
}

fn asof_options() -> AsOfOptions {
    AsOfOptions {
        strategy: AsofStrategy::Backward,
        left_by: Some(vec![PlSmallStr::from_static("symbol")]),
        right_by: Some(vec![PlSmallStr::from_static("symbol")]),
        allow_eq: true,
        check_sortedness: false,
        cross_section: std::env::var("STREAMING_ASOF_DEFAULT").is_err(),
        ..Default::default()
    }
}

fn main() -> PolarsResult<()> {
    let dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data"));
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("meta.json")).expect("read meta.json"),
    )
    .expect("parse meta.json");
    let expected_rows = meta["rows"].as_u64().unwrap() as usize;
    let total_bytes = meta["total_bytes"].as_u64().unwrap() as usize;
    let expected_checksums: Vec<u64> = meta["signal_checksums"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u64::from_str_radix(v.as_str().unwrap(), 16).unwrap())
        .collect();
    let expected_nulls: Vec<usize> = meta["null_counts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();

    let master_path = dir.join("master.parquet");
    let master = mark_sorted_timestamp(LazyFrame::scan_parquet(
        PlRefPath::new(master_path.to_str().unwrap()),
        ScanArgsParquet::default(),
    )?);

    let n_signals = std::env::var("STREAMING_ASOF_N")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(SIGNALS);
    let mut lf = master;
    for i in 0..n_signals {
        let signal_path = dir.join(format!("signal_{i}.parquet"));
        let right = mark_sorted_timestamp(LazyFrame::scan_parquet(
            PlRefPath::new(signal_path.to_str().unwrap()),
            ScanArgsParquet::default(),
        )?);
        lf = lf
            .join_builder()
            .with(right)
            .left_on([col("timestamp")])
            .right_on([col("timestamp")])
            .how(JoinType::AsOf(Box::new(asof_options())))
            .finish()?;
    }

    if std::env::var("STREAMING_ASOF_EXPLAIN").is_ok() {
        eprintln!("{}", lf.describe_optimized_plan()?);
    }

    let prefetch = NonZeroUsize::new(1);
    let mut batches = lf.collect_batches(Engine::Streaming, true, None, true, None, prefetch)?;

    let mut rows = 0usize;
    let mut batch_count = 0usize;
    let mut running = [0u64; SIGNALS];
    let mut day = [0u64; SIGNALS];
    let mut nulls = [0usize; SIGNALS];
    let mut current_ts: Option<i32> = None;

    reset_peak();
    while let Some(batch) = batches.next() {
        let df = batch?;
        let height = df.height();
        if height == 0 {
            continue;
        }
        batch_count += 1;
        rows += height;
        if std::env::var("STREAMING_ASOF_EXPLAIN").is_ok() {
            eprintln!("batch {batch_count}: {height} rows");
        }

        let timestamp = df.column("timestamp")?.as_materialized_series();
        let signal_cols: Vec<&Series> = (0..n_signals)
            .map(|i| {
                df.column(&format!("signal_{i}"))
                    .map(Column::as_materialized_series)
            })
            .collect::<PolarsResult<_>>()?;

        for row in 0..height {
            let ts = match timestamp.get(row)? {
                AnyValue::Date(v) => v,
                AnyValue::Int32(v) => v,
                value => panic!("unexpected timestamp dtype/value: {value:?}"),
            };
            if current_ts != Some(ts) {
                if current_ts.is_some() {
                    for i in 0..n_signals {
                        running[i] = mix(running[i], day[i]);
                        day[i] = 0;
                    }
                }
                current_ts = Some(ts);
            }
            for (i, signal) in signal_cols.iter().enumerate() {
                let bits = match signal.get(row)? {
                    AnyValue::Float64(v) => v.to_bits(),
                    AnyValue::Null => {
                        nulls[i] += 1;
                        NULL_CHECKSUM
                    },
                    value => panic!("unexpected signal dtype/value: {value:?}"),
                };
                day[i] ^= day_value(bits);
            }
        }
    }
    if current_ts.is_some() {
        for i in 0..n_signals {
            running[i] = mix(running[i], day[i]);
        }
    }

    let peak = PEAK.load(Ordering::Relaxed);
    let checksum_ok = running[..n_signals] == expected_checksums[..n_signals];
    let nulls_ok = nulls[..n_signals] == expected_nulls[..n_signals];
    let target = total_bytes / 100;
    let within_bound = peak <= target;
    println!(
        "batches={batch_count} rows={rows} expected_rows={expected_rows} \
         heap_peak={peak}B ({:.2} MiB) total={total_bytes}B ({:.2} MiB) \
         target={target}B ({:.2} MiB) ratio={:.1}x within_bound={within_bound} \
         checksum_ok={checksum_ok} nulls_ok={nulls_ok}",
        peak as f64 / (1024.0 * 1024.0),
        total_bytes as f64 / (1024.0 * 1024.0),
        target as f64 / (1024.0 * 1024.0),
        total_bytes as f64 / peak as f64,
    );
    if rows != expected_rows || !checksum_ok || !nulls_ok {
        std::process::exit(1);
    }
    Ok(())
}
