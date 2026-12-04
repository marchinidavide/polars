use std::cmp::Ordering;
use std::collections::VecDeque;

use AsofStrategy::*;
use polars_async::executor::{JoinHandle, TaskMetricAggregator, TaskPriority, TaskScope};
use polars_async::primitives::distributor_channel as dc;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::prelude::row_encode::_get_rows_encoded_ca;
use polars_core::prelude::*;
use polars_core::utils::{Container, accumulate_dataframes_vertical_unchecked};
use polars_defs::join::{AsOfOptions, AsofStrategy, JoinArgs, JoinType};
use polars_ooc::RandomSpillContext;
use polars_ops::frame::is_sorted::DataFrameIsSorted;
use polars_ops::frame::{
    _asof_key_to_physical, _check_asof_columns, _finish_join, _join_asof_dispatch,
};
use polars_ops::series::{rle_lengths, rle_lengths_helper_ca};
use polars_utils::itertools::Itertools;
use polars_utils::scratch_vec::ScratchVec;
use polars_utils::sort::reorder_cmp;

use crate::DEFAULT_DISTRIBUTOR_BUFFER_SIZE;
use crate::execute::StreamingExecutionState;
use crate::graph::PortState;
use crate::morsel::{Morsel, MorselSeq, SourceToken};
use crate::nodes::ComputeNode;
use crate::nodes::joins::utils::{SpillFrameSearchBuffer, stop_and_take_pipe_contents};
use crate::pipe::{PortReceiver, PortSender, RecvPort, SendPort};

const ROW_ENCODED_COL_NAME: PlSmallStr = PlSmallStr::from_static("__PL_ASOF_JOIN_BY");

#[derive(Debug)]
pub struct AsOfJoinSideParams {
    pub on: PlSmallStr,
    pub tmp_key_col: Option<PlSmallStr>,
}

impl AsOfJoinSideParams {
    fn key_col(&self) -> &PlSmallStr {
        self.tmp_key_col.as_ref().unwrap_or(&self.on)
    }
}

#[derive(Debug)]
struct AsOfJoinParams {
    left: AsOfJoinSideParams,
    right: AsOfJoinSideParams,
    by_descending: Vec<bool>,
    by_nulls_last: Vec<bool>,
    args: JoinArgs,
}

impl AsOfJoinParams {
    fn as_of_options(&self) -> &AsOfOptions {
        let JoinType::AsOf(ref options) = self.args.how else {
            unreachable!();
        };
        options
    }

    fn left_by(&self) -> &[PlSmallStr] {
        self.as_of_options()
            .left_by
            .as_ref()
            .map_or(&[], |x| &x[..])
    }

    fn right_by(&self) -> &[PlSmallStr] {
        self.as_of_options()
            .right_by
            .as_ref()
            .map_or(&[], |x| &x[..])
    }
}

#[derive(Debug, Default, PartialEq)]
enum AsOfJoinState {
    #[default]
    Running,
    FlushInputBuffer,
    Done,
}

/// A left batch that is partially processed because the right side had not
/// produced enough rows yet.
#[derive(Debug)]
struct CrossSectionLeftPending {
    df: DataFrame,
    row: usize,
}

/// State for the timestamp-major (`(on, by)` sorted) asof merge.
///
/// Holds the latest right payload per key. Unlike the regular asof join this
/// does not keep the right rows alive: the right side is consumed once, in
/// timestamp order, and only the current value per key remains.
#[derive(Debug)]
struct CrossSectionState {
    left_pending: Option<CrossSectionLeftPending>,
    states: Vec<Vec<Scalar>>,
    key_to_state: PlHashMap<Scalar, usize>,
    right_pending: Option<DataFrame>,
    right_cursor: usize,
    right_done: bool,
    left_done_seen: bool,
    left_drained: bool,
    last_left_on: Option<AnyValue<'static>>,
    payload_cols: Vec<PlSmallStr>,
    payload_dtypes: Vec<DataType>,
    left_by: Option<PlSmallStr>,
    right_by: Option<PlSmallStr>,
    left_on: PlSmallStr,
    right_on: PlSmallStr,
    allow_eq: bool,
    output_seq: MorselSeq,
}

impl CrossSectionState {
    fn new(right_schema: &Schema, params: &AsOfJoinParams) -> Self {
        let right_by = params.right_by();
        let drop_right_on = params.args.should_coalesce() && params.left.on == params.right.on;
        let mut payload_cols = Vec::new();
        let mut payload_dtypes = Vec::new();
        for (name, dtype) in right_schema.iter() {
            if right_by.contains(name)
                || params.right.tmp_key_col.as_ref() == Some(name)
                || (drop_right_on && name == &params.right.on)
            {
                continue;
            }
            payload_cols.push(name.clone());
            payload_dtypes.push(dtype.clone());
        }

        Self {
            left_pending: None,
            states: Vec::new(),
            key_to_state: PlHashMap::default(),
            right_pending: None,
            right_cursor: 0,
            right_done: false,
            left_done_seen: false,
            left_drained: false,
            last_left_on: None,
            payload_cols,
            payload_dtypes,
            left_by: params.left_by().first().cloned(),
            right_by: right_by.first().cloned(),
            left_on: params.left.key_col().clone(),
            right_on: params.right.key_col().clone(),
            allow_eq: params.as_of_options().allow_eq,
            output_seq: MorselSeq::default(),
        }
    }
}

#[derive(Debug)]
pub struct AsOfJoinNode {
    params: AsOfJoinParams,
    state: AsOfJoinState,
    cross_section: Option<CrossSectionState>,
    /// We may need to stash a morsel on the left side whenever we do not
    /// have enough data on the right side, but the right side is empty.
    /// In these cases, we stash that morsel here.
    left_buffer: VecDeque<DataFrame>,
    /// Buffer of the live range of right AsOf join rows.
    right_buffer: SpillFrameSearchBuffer,
    output_seq: MorselSeq,
    // Slots to store the last non-null row of the previous morsel.
    // Used to check that each side is sorted across morsel boundaries.
    last_non_null_row_left: Option<DataFrame>,
    last_non_null_row_right: Option<DataFrame>,
}

impl AsOfJoinNode {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        left_input_schema: SchemaRef,
        right_input_schema: SchemaRef,
        left_on: PlSmallStr,
        right_on: PlSmallStr,
        tmp_left_key_col: Option<PlSmallStr>,
        tmp_right_key_col: Option<PlSmallStr>,
        by_descending: Option<Vec<bool>>,
        by_nulls_last: Option<Vec<bool>>,
        args: JoinArgs,
        task_metrics: Option<Arc<TaskMetricAggregator>>,
    ) -> Self {
        let JoinType::AsOf(ref options) = args.how else {
            unreachable!();
        };
        assert!({
            let by_len = || options.left_by.as_ref().unwrap().len();
            let by_all_none = options.left_by.is_none()
                && options.right_by.is_none()
                && by_descending.is_none()
                && by_nulls_last.is_none();
            let by_params_ok = if options.cross_section {
                by_descending.is_none() && by_nulls_last.is_none()
            } else {
                by_descending.as_ref().unwrap().len() == by_len()
                    && by_nulls_last.as_ref().unwrap().len() == by_len()
            };
            by_all_none || (options.right_by.as_ref().unwrap().len() == by_len() && by_params_ok)
        });

        let left_key_col = tmp_left_key_col.as_ref().unwrap_or(&left_on);
        let right_key_col = tmp_right_key_col.as_ref().unwrap_or(&right_on);
        let left_key_dtype = left_input_schema.get(left_key_col).unwrap();
        let right_key_dtype = right_input_schema.get(right_key_col).unwrap();
        assert_eq!(left_key_dtype, right_key_dtype);
        let left = AsOfJoinSideParams {
            on: left_on,
            tmp_key_col: tmp_left_key_col,
        };
        let right = AsOfJoinSideParams {
            on: right_on,
            tmp_key_col: tmp_right_key_col,
        };

        let params = AsOfJoinParams {
            left,
            right,
            by_descending: by_descending.unwrap_or_default(),
            by_nulls_last: by_nulls_last.unwrap_or_default(),
            args,
        };
        let cross_section = params
            .as_of_options()
            .cross_section
            .then(|| CrossSectionState::new(&right_input_schema, &params));
        AsOfJoinNode {
            params,
            state: AsOfJoinState::default(),
            cross_section,
            left_buffer: Default::default(),
            right_buffer: SpillFrameSearchBuffer::empty_with_schema(
                right_input_schema,
                RandomSpillContext::new("asof-join-search-buffer".into(), task_metrics),
            ),
            output_seq: Default::default(),
            last_non_null_row_left: None,
            last_non_null_row_right: None,
        }
    }
}

impl ComputeNode for AsOfJoinNode {
    fn name(&self) -> &str {
        "asof-join"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 2 && send.len() == 1);

        if self.params.as_of_options().cross_section {
            polars_ensure!(
                _state.num_pipelines == 1,
                InvalidOperation: "cross-section asof join currently requires a single pipeline (set POLARS_MAX_THREADS=1)"
            );
            let Some(state) = self.cross_section.as_mut() else {
                recv.fill(PortState::Done);
                send[0] = PortState::Done;
                return Ok(());
            };
            if recv[0] == PortState::Done {
                state.left_done_seen = true;
            }
            let has_pending_left = state.left_pending.is_some();
            let left_done_seen = state.left_done_seen;
            let left_drained = state.left_drained;
            if send[0] == PortState::Done || (left_done_seen && left_drained && !has_pending_left) {
                self.state = AsOfJoinState::Done;
                recv.fill(PortState::Done);
                send[0] = PortState::Done;
                self.cross_section = None;
                return Ok(());
            }

            let recv0_blocked = recv[0] == PortState::Blocked;
            let recv1_blocked = recv[1] == PortState::Blocked;
            let send_blocked = send[0] == PortState::Blocked;
            recv[0] = if left_done_seen && left_drained {
                PortState::Done
            } else {
                PortState::Ready
            };
            recv[1] = if recv[1] == PortState::Done {
                PortState::Done
            } else {
                PortState::Ready
            };
            send[0] = PortState::Ready;
            if send_blocked {
                if recv[0] != PortState::Done {
                    recv[0] = PortState::Blocked;
                }
                if recv[1] != PortState::Done {
                    recv[1] = PortState::Blocked;
                }
                send[0] = PortState::Blocked;
            } else if recv0_blocked && !has_pending_left {
                if recv[1] != PortState::Done {
                    recv[1] = PortState::Blocked;
                }
                send[0] = PortState::Blocked;
            } else if recv1_blocked {
                if !left_done_seen || left_drained {
                    recv[0] = PortState::Blocked;
                }
                send[0] = PortState::Blocked;
            }
            return Ok(());
        }

        if send[0] == PortState::Done {
            self.state = AsOfJoinState::Done;
        }

        if self.state == AsOfJoinState::Running && recv[0] == PortState::Done {
            self.state = AsOfJoinState::FlushInputBuffer;
        }

        if self.state == AsOfJoinState::FlushInputBuffer && self.left_buffer.is_empty() {
            self.state = AsOfJoinState::Done;
        }

        let recv0_blocked = recv[0] == PortState::Blocked;
        let recv1_blocked = recv[1] == PortState::Blocked;
        let send_blocked = send[0] == PortState::Blocked;
        match self.state {
            AsOfJoinState::Running => {
                recv[0] = PortState::Ready;
                recv[1] = PortState::Ready;
                send[0] = PortState::Ready;
                if recv0_blocked {
                    recv[1] = PortState::Blocked;
                    send[0] = PortState::Blocked;
                }
                if recv1_blocked {
                    recv[0] = PortState::Blocked;
                    send[0] = PortState::Blocked;
                }
                if send_blocked {
                    recv[0] = PortState::Blocked;
                    recv[1] = PortState::Blocked;
                }
            },
            AsOfJoinState::FlushInputBuffer => {
                recv[0] = PortState::Done;
                recv[1] = PortState::Ready;
                send[0] = PortState::Ready;
                if recv1_blocked {
                    send[0] = PortState::Blocked;
                }
                if send_blocked {
                    recv[1] = PortState::Blocked;
                }
            },
            AsOfJoinState::Done => {
                recv.fill(PortState::Done);
                send[0] = PortState::Done;
                self.left_buffer = VecDeque::new();
                self.right_buffer = self.right_buffer.empty_clone();
            },
        }

        Ok(())
    }

    fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        recv_ports: &mut [Option<RecvPort<'_>>],
        send_ports: &mut [Option<SendPort<'_>>],
        _state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        assert!(recv_ports.len() == 2 && send_ports.len() == 1);

        if self.params.as_of_options().cross_section {
            let recv_left = recv_ports[0].take().map(RecvPort::serial);
            let recv_right = recv_ports[1].take().map(RecvPort::serial);
            let send = send_ports[0].take().unwrap().serial();
            let params = &self.params;
            let state = self.cross_section.as_mut().unwrap();
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                cross_section_join_task(recv_left, recv_right, send, state, params).await
            }));
            return;
        }

        match &self.state {
            AsOfJoinState::Running | AsOfJoinState::FlushInputBuffer => {
                let params = &self.params;
                let recv_left = match self.state {
                    AsOfJoinState::Running => Some(recv_ports[0].take().unwrap().serial()),
                    _ => None,
                };
                let recv_right = recv_ports[1].take().map(RecvPort::serial);
                let send = send_ports[0].take().unwrap().parallel();
                let (distributor, dist_recv) =
                    dc::distributor_channel(send.len(), *DEFAULT_DISTRIBUTOR_BUFFER_SIZE);
                let left_buffer = &mut self.left_buffer;
                let right_buffer = &mut self.right_buffer;
                let output_seq = &mut self.output_seq;
                let last_non_null_row_left = &mut self.last_non_null_row_left;
                let last_non_null_row_right = &mut self.last_non_null_row_right;
                join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                    distribute_work_task(
                        recv_left,
                        recv_right,
                        distributor,
                        left_buffer,
                        right_buffer,
                        output_seq,
                        last_non_null_row_left,
                        last_non_null_row_right,
                        params,
                    )
                    .await
                }));

                join_handles.extend(dist_recv.into_iter().zip(send).map(|(recv, send)| {
                    scope.spawn_task(TaskPriority::High, async move {
                        compute_and_emit_task(recv, send, params).await
                    })
                }));
            },
            AsOfJoinState::Done => {
                unreachable!();
            },
        }
    }
}

/// First right row index in `[start, len)` whose `on` value is after `ts`.
fn first_right_after(series: &Series, start: usize, ts: &AnyValue<'_>, allow_eq: bool) -> usize {
    let mut lo = start;
    let mut hi = series.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let value = unsafe { series.get_unchecked(mid) };
        let ord = value.partial_cmp(ts).unwrap_or(Ordering::Equal);
        let consume = if allow_eq {
            ord != Ordering::Greater
        } else {
            ord == Ordering::Less
        };
        if consume {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn update_cross_section_state(
    df: &DataFrame,
    range: std::ops::Range<usize>,
    state: &mut CrossSectionState,
) -> PolarsResult<()> {
    let Some(right_by) = state.right_by.as_ref() else {
        return Ok(());
    };
    let by = df.column(right_by)?.as_materialized_series();
    let payload = state
        .payload_cols
        .iter()
        .map(|name| df.column(name).map(Column::as_materialized_series))
        .collect::<PolarsResult<Vec<_>>>()?;

    for row in range {
        let key_value = unsafe { by.get_unchecked(row) };
        if key_value.is_null() {
            continue;
        }
        let key = Scalar::new(by.dtype().clone(), key_value.into_static());
        let idx = match state.key_to_state.get(&key) {
            Some(&idx) => idx,
            None => {
                let idx = state.states.len();
                let nulls = state
                    .payload_dtypes
                    .iter()
                    .map(|dtype| Scalar::null(dtype.clone()))
                    .collect();
                state.states.push(nulls);
                state.key_to_state.insert(key, idx);
                idx
            },
        };
        for (j, payload_series) in payload.iter().enumerate() {
            let value = unsafe { payload_series.get_unchecked(row) };
            state.states[idx][j] = Scalar::new(payload_series.dtype().clone(), value.into_static());
        }
    }
    Ok(())
}

/// Advance the right side to `ts`, retaining only the latest payload per key.
///
/// Returns `false` when the right port has no data at the moment; the caller
/// stashes the left batch and resumes on the next scheduling round.
async fn advance_cross_section_right(
    ts: &AnyValue<'_>,
    recv_right: &mut Option<PortReceiver>,
    state: &mut CrossSectionState,
) -> PolarsResult<bool> {
    loop {
        if let Some(pending) = state.right_pending.take() {
            let split = {
                let on = pending.column(&state.right_on)?.as_materialized_series();
                first_right_after(on, state.right_cursor, ts, state.allow_eq)
            };
            if split > state.right_cursor {
                update_cross_section_state(&pending, state.right_cursor..split, state)?;
                state.right_cursor = split;
            }
            if split < pending.height() {
                state.right_pending = Some(pending);
                return Ok(true);
            }
            state.right_cursor = 0;
        } else if state.right_done || recv_right.is_none() {
            state.right_done = true;
            return Ok(true);
        } else {
            match recv_right.as_mut().unwrap().recv().await {
                Ok(morsel) => {
                    let (sf, _, _, _) = morsel.into_inner();
                    state.right_pending = Some(sf.into_df().await);
                    state.right_cursor = 0;
                },
                Err(_) => return Ok(false),
            }
        }
    }
}

async fn process_cross_section_left(
    left_df: Option<DataFrame>,
    recv_right: &mut Option<PortReceiver>,
    state: &mut CrossSectionState,
    params: &AsOfJoinParams,
) -> PolarsResult<Option<DataFrame>> {
    if state.left_pending.is_none() {
        state.left_pending = Some(CrossSectionLeftPending {
            df: left_df.unwrap(),
            row: 0,
        });
    }

    let (start, end, on_value, left_by, left_slice) = {
        let pending = state.left_pending.as_ref().unwrap();
        let height = pending.df.height();
        if pending.row >= height {
            state.left_pending = None;
            return Ok(None);
        }
        let left_on = pending.df.column(&state.left_on)?.as_materialized_series();
        let start = pending.row;
        let on_value = unsafe { left_on.get_unchecked(start) }.into_static();
        let mut end = start + 1;
        while end < height {
            let value = unsafe { left_on.get_unchecked(end) };
            if value != on_value {
                break;
            }
            end += 1;
        }
        let left_by = pending
            .df
            .column(state.left_by.as_ref().expect("checked by join_asof"))?
            .as_materialized_series()
            .clone();
        let left_slice = pending.df.slice(start as i64, end - start);
        (start, end, on_value, left_by, left_slice)
    };

    let null_on = on_value.is_null();
    if !null_on {
        match state.last_left_on.as_ref() {
            Some(prev) => match on_value.partial_cmp(prev) {
                Some(Ordering::Less) => return Err(not_sorted_err()),
                Some(Ordering::Equal) => {},
                _ => {
                    if !advance_cross_section_right(&on_value, recv_right, state).await? {
                        return Ok(None);
                    }
                    state.last_left_on = Some(on_value);
                },
            },
            None => {
                if !advance_cross_section_right(&on_value, recv_right, state).await? {
                    return Ok(None);
                }
                state.last_left_on = Some(on_value);
            },
        }
    }

    let mut columns = Vec::with_capacity(state.payload_cols.len());
    for (j, name) in state.payload_cols.iter().enumerate() {
        let mut values: Vec<AnyValue<'_>> = Vec::with_capacity(left_slice.height());
        for row in 0..left_slice.height() {
            let key_value = unsafe { left_by.get_unchecked(start + row) };
            let state_idx = if null_on || key_value.is_null() {
                None
            } else {
                state
                    .key_to_state
                    .get(&Scalar::new(
                        left_by.dtype().clone(),
                        key_value.into_static(),
                    ))
                    .copied()
            };
            values.push(match state_idx {
                Some(idx) => state.states[idx][j].as_any_value(),
                None => AnyValue::Null,
            });
        }
        columns.push(
            Series::from_any_values_and_dtype(
                name.clone(),
                &values,
                &state.payload_dtypes[j],
                true,
            )?
            .into_column(),
        );
    }
    let right_df = DataFrame::new(left_slice.height(), columns)?;

    {
        let pending = state.left_pending.as_mut().unwrap();
        pending.row = end;
        if end == pending.df.height() {
            state.left_pending = None;
        }
    }

    _finish_join(left_slice, right_df, params.args.suffix.clone()).map(Some)
}

async fn cross_section_join_task(
    mut recv_left: Option<PortReceiver>,
    mut recv_right: Option<PortReceiver>,
    mut send: PortSender,
    state: &mut CrossSectionState,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    let options = params.as_of_options();
    polars_ensure!(
        state.left_by.is_some() && state.right_by.is_some(),
        InvalidOperation: "cross-section asof join requires exactly one `by` column"
    );
    polars_ensure!(
        options.strategy == Backward,
        InvalidOperation: "cross-section asof join only supports the backward strategy"
    );
    polars_ensure!(
        options.tolerance.is_none(),
        InvalidOperation: "cross-section asof join does not support a tolerance"
    );

    loop {
        let left_df = if state.left_pending.is_some() {
            None
        } else if let Some(recv) = recv_left.as_mut() {
            match recv.recv().await {
                Ok(morsel) => {
                    let (sf, _, _, _) = morsel.into_inner();
                    let df = sf.into_df().await;
                    if df.height() == 0 {
                        continue;
                    }
                    Some(df)
                },
                Err(_) => {
                    if state.left_done_seen {
                        state.left_drained = true;
                    }
                    return Ok(());
                },
            }
        } else {
            if state.left_done_seen {
                state.left_drained = true;
            }
            return Ok(());
        };

        let Some(out) = process_cross_section_left(left_df, &mut recv_right, state, params).await?
        else {
            if state.left_pending.is_some() {
                return Ok(());
            }
            continue;
        };

        let seq = state.output_seq;
        state.output_seq = seq.successor();
        let morsel = Morsel::new_unregistered(out, seq, SourceToken::new());
        if send.send(morsel).await.is_err() {
            return Ok(());
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn distribute_work_task(
    mut recv_left: Option<PortReceiver>,
    mut recv_right: Option<PortReceiver>,
    mut distributor: dc::Sender<(DataFrame, SpillFrameSearchBuffer, MorselSeq, SourceToken)>,
    left_buffer: &mut VecDeque<DataFrame>,
    right_buffer: &mut SpillFrameSearchBuffer,
    output_seq: &mut MorselSeq,
    last_non_null_row_left: &mut Option<DataFrame>,
    last_non_null_row_right: &mut Option<DataFrame>,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    let source_token = SourceToken::new();
    let right_done = recv_right.is_none();

    loop {
        if source_token.stop_requested() {
            for sf in stop_and_take_pipe_contents(recv_left.as_mut()).await {
                left_buffer.push_back(sf.into_df().await);
            }
            right_buffer
                .stop_and_buffer_from_pipe(recv_right.as_mut())
                .await;
            return Ok(());
        }

        let (left_df, st) = if let Some(df) = left_buffer.pop_front() {
            (df, source_token.clone())
        } else if let Some(ref mut recv) = recv_left
            && let Ok(m) = recv.recv().await
        {
            let (sf, _, st, _) = m.into_inner();
            (sf.into_df().await, st)
        } else {
            right_buffer
                .stop_and_buffer_from_pipe(recv_right.as_mut())
                .await;
            return Ok(());
        };

        while need_more_right_side(&left_df, right_buffer, params).await? && !right_done {
            if let Some(ref mut recv) = recv_right
                && let Ok(morsel_right) = recv.recv().await
            {
                right_buffer.push_sf(morsel_right.into_sf()).await;
            } else {
                // The right pipe is empty at this stage, we will need to wait for
                // a new stage and try again.
                left_buffer.push_front(left_df);
                for sf in stop_and_take_pipe_contents(recv_left.as_mut()).await {
                    left_buffer.push_back(sf.into_df().await);
                }
                return Ok(());
            }
        }

        if params.as_of_options().check_sortedness {
            check_left_continuity(last_non_null_row_left, &left_df, params)?;
        }

        if !params.as_of_options().check_sortedness {
            // If we need to check sortedness, we cannot prune the right side
            // yet, because the worker task still needs to check the internal
            // sortedness of this right chunk.
            prune_right_side(&left_df, right_buffer, 0, last_non_null_row_right, params).await?;
        }
        if distributor
            .send((left_df.clone(), right_buffer.clone(), *output_seq, st))
            .await
            .is_err()
        {
            return Ok(());
        }
        *output_seq = output_seq.successor();
        prune_right_side(
            &left_df,
            right_buffer,
            left_df.height().saturating_sub(1),
            last_non_null_row_right,
            params,
        )
        .await?;
    }
}

/// Check that the first row of the DataFrame is in order with respect to the value in prev_row.
fn check_left_continuity(
    last_non_null_row: &mut Option<DataFrame>,
    df: &DataFrame,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    if df.height() == 0 {
        return Ok(());
    }

    let key_col_name = params.left.key_col();
    let sorted_by_cols = params.left_by().iter().chain([key_col_name]);
    let sorted_by_descending = params.by_descending.iter().chain([&false]);
    let sorted_by_nulls_last = params.by_nulls_last.iter().chain([&false]);
    let project = df.select(sorted_by_cols.clone())?;
    let first_non_null_at = project.column(key_col_name)?.first_non_null();
    let first_non_null_row = first_non_null_at.map(|at| project.slice(at as i64, 1));
    check_continuity(
        last_non_null_row.clone(),
        first_non_null_row,
        sorted_by_cols,
        sorted_by_descending,
        sorted_by_nulls_last,
    )?;

    // Store the last non-null row of this DataFrame for the next check.
    if let Some(pos) = project.column(key_col_name)?.last_non_null() {
        *last_non_null_row = Some(project.slice((pos) as i64, 1));
    }
    Ok(())
}

async fn check_right_continuity(
    last_non_null_row: &mut Option<DataFrame>,
    dfsb: &SpillFrameSearchBuffer,
    split_at_idx: usize,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    let key_col_name = params.right.key_col();
    let sorted_by_cols = params.right_by().iter().chain([key_col_name]);
    let sorted_by_descending = params.by_descending.iter().chain([&false]);
    let sorted_by_nulls_last = params.by_nulls_last.iter().chain([&false]);
    let df = dfsb
        .clone()
        .into_df()
        .await
        .select(sorted_by_cols.clone())?;
    let before_split = df.slice(0, split_at_idx);
    let after_split = df.slice(split_at_idx as i64, df.height() - split_at_idx);
    let last_non_null = before_split.column(key_col_name)?.last_non_null();
    let first_non_null = after_split.column(key_col_name)?.first_non_null();
    let before_split_point_row = last_non_null
        .map(|pos| before_split.slice(pos as i64, 1))
        .or(last_non_null_row.clone());
    let after_split_point_row = first_non_null.map(|pos| after_split.slice(pos as i64, 1));
    check_continuity(
        before_split_point_row.clone(),
        after_split_point_row,
        sorted_by_cols,
        sorted_by_descending,
        sorted_by_nulls_last,
    )?;

    // Store the last non-null row of this DataFrame for the next check.
    *last_non_null_row = before_split_point_row;

    Ok(())
}

fn check_continuity<'a, IS, IB>(
    before_split_point_row: Option<DataFrame>,
    after_split_point_row: Option<DataFrame>,
    sorted_by_cols: IS,
    sorted_by_descending: IB,
    sorted_by_nulls_last: IB,
) -> PolarsResult<()>
where
    IS: Iterator<Item = &'a PlSmallStr> + Clone,
    IB: Iterator<Item = &'a bool> + Clone,
{
    if let Some(before_split_point) = before_split_point_row
        && let Some(after_split_point) = after_split_point_row
    {
        let across_split_point = before_split_point.vstack(&after_split_point)?;
        if !across_split_point.is_sorted(
            &sorted_by_cols.cloned().collect_vec(),
            &sorted_by_descending.cloned().collect_vec(),
            &sorted_by_nulls_last.cloned().collect_vec(),
        )? {
            return Err(not_sorted_err());
        }
    }
    Ok(())
}

/// Do we need more values on the right side before we can compute the AsOf join
/// between the right side and the complete left side?
async fn need_more_right_side(
    left: &DataFrame,
    right: &SpillFrameSearchBuffer,
    params: &AsOfJoinParams,
) -> PolarsResult<bool> {
    if left.height() == 0 {
        return Ok(false);
    } else if right.height() == 0 {
        return Ok(true);
    }

    let options = params.as_of_options();

    let mut start = 0;
    let mut end = right.height();
    let by_iter = Iterator::zip(params.left_by().iter(), params.right_by().iter());
    let reorder_iter = Iterator::zip(params.by_descending.iter(), params.by_nulls_last.iter());
    for ((left_by, right_by), (descending, nulls_last)) in Iterator::zip(by_iter, reorder_iter) {
        let left_by_col = left.column(left_by)?.as_materialized_series();
        // SAFETY: We checked earlier that the dataframes are not empty
        let left_last_group = unsafe { left_by_col.get_unchecked(left.height() - 1) };
        let cmp =
            move |a: &AnyValue<'_>, b: &AnyValue<'_>| reorder_cmp(a, b, *descending, *nulls_last);
        start = right
            .binary_search(|x| cmp(x, &left_last_group).is_ge(), right_by, start..end)
            .await;
        end = right
            .binary_search(|x| cmp(x, &left_last_group).is_gt(), right_by, start..end)
            .await;
        if start >= right.height() {
            return Ok(true);
        } else if end < right.height() {
            return Ok(false);
        }
    }

    let left_key = left.column(params.left.key_col())?.as_materialized_series();
    // SAFETY: We checked earlier that the dataframes are not empty
    let left_last_val = unsafe { left_key.get_unchecked(left_key.len() - 1) };
    let right_range_end = match (options.strategy, options.allow_eq) {
        (Forward, true) | (Backward, false) => {
            right
                .binary_search(|x| *x >= left_last_val, params.right.key_col(), start..end)
                .await
        },
        (Forward, false) | (Backward, true) => {
            right
                .binary_search(|x| *x > left_last_val, params.right.key_col(), start..end)
                .await
        },
        (Nearest, _) => {
            let first_greater = right
                .binary_search(|x| *x > left_last_val, params.right.key_col(), start..end)
                .await;
            if first_greater >= right.height() {
                return Ok(true);
            }
            // In the Nearest case, there may be a chunk of consecutive equal
            // values following the match value on the left side.  In this case,
            // the AsOf join is greedy and should until the *end* of that chunk.

            // SAFETY: We just checked that first_greater is in bounds
            let first_greater_val = unsafe {
                right
                    .get_unchecked(params.right.key_col(), first_greater)
                    .await
            };
            right
                .binary_search(
                    |x| *x > first_greater_val,
                    params.right.key_col(),
                    first_greater..end,
                )
                .await
        },
    };
    Ok(right_range_end >= right.height())
}

/// Prune right-side rows that are no longer needed using a specific left row as the
/// pruning reference point.
async fn prune_right_side(
    left: &DataFrame,
    right: &mut SpillFrameSearchBuffer,
    left_row_idx: usize,
    last_non_null_row: &mut Option<DataFrame>,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    if left.height() == 0 || right.height() == 0 {
        return Ok(());
    }

    let mut start = 0;
    let mut end = right.height();
    let by_iter = Iterator::zip(params.left_by().iter(), params.right_by().iter());
    let reorder_iter = Iterator::zip(params.by_descending.iter(), params.by_nulls_last.iter());
    for ((left_by, right_by), (descending, nulls_last)) in Iterator::zip(by_iter, reorder_iter) {
        let left_by_col = left.column(left_by)?.as_materialized_series();
        // SAFETY: We checked earlier that the dataframes are not empty
        let group_val = unsafe { left_by_col.get_unchecked(left_row_idx) };
        let cmp =
            move |a: &AnyValue<'_>, b: &AnyValue<'_>| reorder_cmp(a, b, *descending, *nulls_last);
        start = right
            .binary_search(|x| cmp(x, &group_val).is_ge(), right_by, start..end)
            .await;
        end = right
            .binary_search(|x| cmp(x, &group_val).is_gt(), right_by, start..end)
            .await;
    }

    let left_key = left.column(params.left.key_col())?.as_materialized_series();
    // SAFETY: We checked earlier that the dataframes are not empty
    let key_val = unsafe { left_key.get_unchecked(left_row_idx) };
    let mut right_range_start = right
        .binary_search(|x| *x >= key_val, params.right.key_col(), start..end)
        .await;
    if matches!(params.as_of_options().strategy, Backward | Nearest) {
        right_range_start = right_range_start.saturating_sub(1).max(start);
    }

    if params.as_of_options().check_sortedness {
        check_right_continuity(last_non_null_row, right, right_range_start, params).await?;
    }
    right.split_at(right_range_start);
    Ok(())
}

async fn compute_and_emit_task(
    mut dist_recv: dc::Receiver<(DataFrame, SpillFrameSearchBuffer, MorselSeq, SourceToken)>,
    mut send: PortSender,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    let wait_group = WaitGroup::default();
    let mut scratch1 = ScratchVec::default();
    let mut scratch2 = ScratchVec::default();
    while let Ok((left_df, right_dfsb, seq, st)) = dist_recv.recv().await {
        let out =
            compute_asof_join(left_df, right_dfsb, params, &mut scratch1, &mut scratch2).await?;
        let mut morsel = Morsel::new_unregistered(out, seq, st);
        morsel.set_consume_token(wait_group.token());
        if send.send(morsel).await.is_err() {
            return Ok(());
        }
        wait_group.wait().await;
    }
    Ok(())
}

/// Encodes the "by" group columns of a DataFrame for sorted group traversal.
///
/// Provides run-length group boundaries and value comparison, abstracting over
/// the single-column and multi-column cases.
struct ByGroups<'a> {
    kind: GroupEncodingKind,
    /// Run-lengths of consecutive equal group values (in sorted order).
    run_lengths: &'a mut Vec<IdxSize>,
}

enum GroupEncodingKind {
    /// Single by-column stored directly.
    Single(Column),
    /// Multiple by-columns merged into a row-encoded binary column for comparison.
    Multi(ChunkedArray<BinaryOffsetType>),
}

impl<'a> ByGroups<'a> {
    fn find_groups(
        df: &DataFrame,
        by: &[PlSmallStr],
        run_lengths: &'a mut ScratchVec<IdxSize>,
        params: &AsOfJoinParams,
    ) -> PolarsResult<Self> {
        let run_lengths = run_lengths.get();
        let kind = match by {
            [col_name] => {
                let col = df.column(col_name)?;
                rle_lengths(col, run_lengths)?;
                GroupEncodingKind::Single(col.clone())
            },
            _ => {
                let cols = by
                    .iter()
                    .map(|n| df.column(n).unwrap().clone())
                    .collect_vec();
                let encoded = _get_rows_encoded_ca(
                    ROW_ENCODED_COL_NAME,
                    &cols,
                    &params.by_descending,
                    &params.by_nulls_last,
                    true,
                )?;
                rle_lengths_helper_ca(&encoded, run_lengths);
                GroupEncodingKind::Multi(encoded)
            },
        };
        Ok(Self { kind, run_lengths })
    }

    /// Returns true if the group value at `idx` is null.
    ///
    /// # Safety
    /// `idx` must be a valid row index.
    unsafe fn is_null_at(&self, idx: usize) -> bool {
        match &self.kind {
            GroupEncodingKind::Single(col) => unsafe { col.get_unchecked(idx) }.is_null(),
            GroupEncodingKind::Multi(enc) => unsafe { enc.get_unchecked(idx) }.is_none(),
        }
    }

    /// Lexicographically compare group `idx` with group `other_idx`.
    ///
    /// # Safety
    /// Both indices must be valid row indices within their respective encodings.
    unsafe fn cmp_at(
        &self,
        self_idx: usize,
        other: &Self,
        other_idx: usize,
        params: &AsOfJoinParams,
    ) -> Ordering {
        match (&self.kind, &other.kind) {
            (GroupEncodingKind::Single(s), GroupEncodingKind::Single(o)) => reorder_cmp(
                &unsafe { s.get_unchecked(self_idx) },
                &unsafe { o.get_unchecked(other_idx) },
                params.by_descending[0],
                params.by_nulls_last[0],
            ),
            (GroupEncodingKind::Multi(s), GroupEncodingKind::Multi(o)) => reorder_cmp(
                &unsafe { s.get_unchecked(self_idx) },
                &unsafe { o.get_unchecked(other_idx) },
                false,
                false,
            ),
            _ => unreachable!("mismatched GroupEncoding kinds"),
        }
    }

    /// Iterates over groups as `(start_row, row_count)` pairs.
    fn iter_groups(&self) -> impl Iterator<Item = (usize, usize)> {
        self.run_lengths.iter().scan(0usize, |offset, &len| {
            let start = *offset;
            *offset += len as usize;
            Some((start, len as usize))
        })
    }
}

fn drop_columns(
    left_df: &mut DataFrame,
    right_df: &mut DataFrame,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    // Drop any temporary join-key columns that were added before calling _join_asof.
    if let Some(ref col) = params.left.tmp_key_col
        && left_df.schema().contains(col)
    {
        left_df.drop_in_place(col)?;
    }
    if let Some(ref col) = params.right.tmp_key_col
        && right_df.schema().contains(col)
    {
        right_df.drop_in_place(col)?;
    }

    // Only return one set of group columns in the result.
    for col in params.right_by() {
        right_df.drop_in_place(col)?;
    }

    // Coalesce the key column.
    if params.args.should_coalesce() && params.left.on == params.right.on {
        right_df.drop_in_place(&params.right.on)?;
    }
    Ok(())
}

/// Calls `_join_asof` on a left/right pair and cleans up the output via
/// [`finalize_output`].
fn join_asof_ungrouped(
    mut left_df: DataFrame,
    mut right_df: DataFrame,
    left_key: &Series,
    right_key: &Series,
    options: &AsOfOptions,
    params: &AsOfJoinParams,
) -> PolarsResult<DataFrame> {
    _check_asof_columns(
        left_key,
        right_key,
        options.tolerance.is_some(),
        false, // Sortedness is already checked
        false,
    )?;

    let take_idx = _join_asof_dispatch(
        left_key,
        right_key,
        options.strategy,
        options.tolerance.clone().map(Scalar::into_value),
        options.allow_eq,
    )?;
    drop_columns(&mut left_df, &mut right_df, params)?;
    // SAFETY: _join_asof_dispatch only returns in-bounds indices.
    let right_df = unsafe { right_df.take_unchecked(&take_idx) };
    _finish_join(left_df, right_df, params.args.suffix.clone())
}

async fn compute_asof_join(
    mut left_df: DataFrame,
    right_dfsb: SpillFrameSearchBuffer,
    params: &AsOfJoinParams,
    left_lengths: &mut ScratchVec<IdxSize>,
    right_lengths: &mut ScratchVec<IdxSize>,
) -> PolarsResult<DataFrame> {
    let mut right_df = right_dfsb.into_df().await;
    let options = params.as_of_options();
    let left_key = Column::from(_asof_key_to_physical(
        left_df
            .column(params.left.key_col())?
            .as_materialized_series(),
    )?);
    let right_key = Column::from(_asof_key_to_physical(
        right_df
            .column(params.right.key_col())?
            .as_materialized_series(),
    )?);

    if params.as_of_options().check_sortedness {
        check_df_sorted(&left_df, params.left_by(), params.left.key_col(), params)?;
        check_df_sorted(&right_df, params.right_by(), params.right.key_col(), params)?;
    }

    if params.left_by().is_empty() {
        return join_asof_ungrouped(
            left_df,
            right_df,
            left_key.as_materialized_series(),
            right_key.as_materialized_series(),
            options,
            params,
        );
    }

    let left_groups = ByGroups::find_groups(&left_df, params.left_by(), left_lengths, params)?;
    let right_groups = ByGroups::find_groups(&right_df, params.right_by(), right_lengths, params)?;
    let cmp_at = |left_idx, right_idx| unsafe {
        ByGroups::cmp_at(&left_groups, left_idx, &right_groups, right_idx, params)
    };
    let left_groups_iter = left_groups.iter_groups();
    let mut right_groups_iter = right_groups.iter_groups();
    let mut right_group = right_groups_iter.next();

    drop_columns(&mut left_df, &mut right_df, params)?;

    let mut out_right = Vec::with_capacity(left_groups.run_lengths.len());
    for (left_start, left_group_len) in left_groups_iter {
        let right_chunk_len =
            // SAFETY: the iterator results will be in-bounds.
            if unsafe { left_groups.is_null_at(left_start) }  {
                // If the left group is null, then it will have no matches on the right side.
                0
            } else {
                // Advance the right cursor past null groups and any groups that are
                // ordered before the left group.
                let should_bump_right_group =  |right_start| unsafe {
                    right_groups.is_null_at(right_start) || cmp_at(left_start, right_start).is_gt()
                };
                while let Some((right_start, _)) = right_group
                    && should_bump_right_group(right_start)
                {
                    right_group = right_groups_iter.next();
                }
                if let Some((right_start, right_len)) = right_group
                    && cmp_at(left_start, right_start).is_eq()
                {
                    right_len
                } else {
                    // The left group is not present in the right group.
                    0
                }
            };

        let right_start = right_group.map_or(0, |(start, _len)| start);
        let group_left_key = left_key.slice(left_start as i64, left_group_len);
        let group_right_key = right_key.slice(right_start as i64, right_chunk_len);

        let take_idx = _join_asof_dispatch(
            group_left_key.as_materialized_series(),
            group_right_key.as_materialized_series(),
            options.strategy,
            options.tolerance.clone().map(Scalar::into_value),
            options.allow_eq,
        )?;

        out_right.push(
            right_df
                .slice(right_start as i64, right_chunk_len)
                .take(&take_idx)?,
        );
    }

    let initial = DataFrame::empty_with_arc_schema(right_df.schema().clone());
    let out_right =
        accumulate_dataframes_vertical_unchecked([initial].into_iter().chain(out_right));
    _finish_join(left_df, out_right, params.args.suffix.clone())
}

fn check_df_sorted(
    dataframe: &DataFrame,
    by: &[PlSmallStr],
    on: &PlSmallStr,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    let sorted_by_cols = by.iter().chain([on]);
    let sorted_by_descending = params.by_descending.iter().chain([&false]);
    let sorted_by_nulls_last = params.by_nulls_last.iter().chain([&false]);
    if !dataframe.is_sorted(
        &sorted_by_cols.cloned().collect_vec(),
        &sorted_by_descending.cloned().collect_vec(),
        &sorted_by_nulls_last.cloned().collect_vec(),
    )? {
        return Err(not_sorted_err());
    }
    Ok(())
}

fn not_sorted_err() -> PolarsError {
    polars_err!(InvalidOperation: "argument in operation 'asof_join' is not sorted, please sort the 'expr/series/column' first")
}
