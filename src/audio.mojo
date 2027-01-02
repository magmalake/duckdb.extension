"""Properties of a recording, in SQL.

Two shapes, because samples arrive two ways:

* **Scalar functions** (`mlake_rms_db(clip)`, ...) for samples already in a
  `BLOB` column. They are expressions, so they work in a WHERE, in a GROUP BY
  or inside a window. The kernels read each blob where DuckDB keeps it.
* **A table function** (`mlake_audio_features(pattern)`) for samples still in
  files, one row per file.

A clip that cannot be decoded never fails a query. The scalar functions return
NULL for it, the answer `try_cast` gives for a string that is not a number, and
the table function returns a row whose `error` says what is wrong.
"""

from duckdb.extension import Extension
from duckdb.functions import BindArgs, ScalarArgs, ScalarFunction
from duckdb.mapping import Blob, read_bytes
from duckdb.serde import VectorWriter
from duckdb.table import (
    OrderedBatches,
    ScanShared,
    TableColumns,
    TableFunction,
    TableFunctionImpl,
    TableOutput,
    param_types,
)
from duckdb.types import LogicalType, TypeId

from clips import find_clips
from dsp import peak_db, rms_db, spectral_centroid, zero_crossing_rate
from wav import WavClip, parse_wav, read_wav_file

# ── one feature of a blob ───────────────────────────────────────────────────

comptime RMS_DB = 0
comptime PEAK_DB = 1
comptime CENTROID_HZ = 2
comptime ZCR = 3
comptime DURATION_S = 4


def _feature[kind: Int](clip: WavClip) -> Optional[Float64]:
    """The feature, or `None` where the clip has none (silence has no
    centroid)."""
    comptime if kind == RMS_DB:
        return rms_db(Span(clip.samples))
    elif kind == PEAK_DB:
        return peak_db(Span(clip.samples))
    elif kind == CENTROID_HZ:
        var hz = spectral_centroid(Span(clip.samples), clip.sample_rate)
        if hz < 0.0:
            return None
        return hz
    elif kind == ZCR:
        return zero_crossing_rate(Span(clip.samples))
    else:
        comptime assert kind == DURATION_S, "unknown audio feature"
        return clip.duration_s()


def _feature_column[
    kind: Int
](mut args: ScalarArgs, mut out: VectorWriter) raises:
    """One feature for each clip of a vector."""
    var clips = args.column[Blob](0)
    for row in range(args.size()):
        if not clips.is_valid(row):
            out.write_null(row)
            continue
        # The blob's own bytes: `clips[row]` would copy the whole recording.
        var bytes = read_bytes(clips.unsafe_data(), clips._index(row))
        var value: Optional[Float64]
        try:
            value = _feature[kind](
                parse_wav(Int(bytes.unsafe_ptr()), len(bytes))
            )
        except:
            value = None
        if value:
            out.write(row, value.value())
        else:
            out.write_null(row)


def _register_feature[kind: Int](ext: Extension, name: String) raises:
    ext.register(
        ScalarFunction.from_chunk_function[_feature_column[kind]](
            name, [LogicalType(TypeId.BLOB)], LogicalType(TypeId.DOUBLE)
        )
    )


# ── every feature of a set of files ─────────────────────────────────────────

comptime DEFAULT_BATCH_ROWS = 64
"""Clips per unit of work when the caller does not choose: small enough that a
modest directory still divides between threads."""

comptime COL_PATH = 0
comptime COL_SAMPLE_RATE = 1
comptime COL_CHANNELS = 2
comptime COL_FRAMES = 3
comptime COL_DURATION_S = 4
comptime COL_RMS_DB = 5
comptime COL_PEAK_DB = 6
comptime COL_CENTROID_HZ = 7
comptime COL_ZCR = 8
comptime COL_ERROR = 9


@fieldwise_init
struct ClipsState(Movable):
    """One thread's position: the next clip of its batch, and the batch's end."""

    var shared: ScanShared
    var batch: Int
    var next: Int
    var end: Int


@fieldwise_init
struct AudioFeatures(OrderedBatches, TableFunctionImpl):
    """The bind data of `mlake_audio_features`: the files, listed once, so a
    file that appears while the query runs does not change it."""

    comptime State = ClipsState

    var paths: List[String]
    var batch_rows: Int

    @staticmethod
    def bind(args: BindArgs, mut columns: TableColumns) raises -> Self:
        var pattern = args.constant[String](0)
        if not pattern:
            raise Error("mlake_audio_features: the pattern cannot be NULL")
        var batch_rows = Int(args.constant[Int64]("batch_rows").or_else(0))
        if batch_rows < 0:
            raise Error("mlake_audio_features: batch_rows cannot be negative")
        if batch_rows == 0:
            batch_rows = DEFAULT_BATCH_ROWS

        # In the order of the COL_ constants.
        columns.add[String]("path")
        columns.add[Int64]("sample_rate")
        columns.add[Int64]("channels")
        columns.add[Int64]("frames")
        columns.add[Float64]("duration_s")
        columns.add[Float64]("rms_db")
        columns.add[Float64]("peak_db")
        columns.add[Float64]("centroid_hz")
        columns.add[Float64]("zcr")
        columns.add[String]("error")

        var paths = find_clips(pattern.value())
        columns.set_cardinality(len(paths), exact=True)
        return Self(paths^, batch_rows)

    def max_threads(ref self) -> Int:
        return max((len(self.paths) - 1) // self.batch_rows + 1, 1)

    def init(ref self, shared: ScanShared) raises -> ClipsState:
        return ClipsState(shared, 0, 0, 0)

    def scan(
        ref self, mut state: ClipsState, mut out: TableOutput
    ) raises -> Int:
        if state.next == state.end:
            state.batch = state.shared.claim()
            state.next = min(state.batch * self.batch_rows, len(self.paths))
            state.end = min(state.next + self.batch_rows, len(self.paths))
        # A batch wider than a vector takes several calls under one number.
        out.set_batch(state.batch)
        var rows = 0
        while state.next < state.end and rows < out.capacity():
            _write_clip(out, rows, self.paths[state.next])
            state.next += 1
            rows += 1
        return rows


def _needs_file(output: TableOutput) -> Bool:
    """Whether the query uses anything but the path."""
    for col in range(COL_SAMPLE_RATE, COL_ERROR + 1):
        if output.wants(col):
            return True
    return False


def _write_clip(mut out: TableOutput, row: Int, path: String) raises:
    """One row: the features the query asked for, or why there are none."""
    out.write(row, COL_PATH, path)
    if not _needs_file(out):
        return
    var clip: WavClip
    try:
        clip = read_wav_file(path)
    except e:
        for col in range(COL_SAMPLE_RATE, COL_ERROR):
            out.write_null(row, col)
        out.write(row, COL_ERROR, String(e))
        return
    out.write(row, COL_SAMPLE_RATE, Int64(clip.sample_rate))
    out.write(row, COL_CHANNELS, Int64(clip.channels))
    out.write(row, COL_FRAMES, Int64(clip.frames))
    _write_feature[DURATION_S](out, row, COL_DURATION_S, clip)
    _write_feature[RMS_DB](out, row, COL_RMS_DB, clip)
    _write_feature[PEAK_DB](out, row, COL_PEAK_DB, clip)
    _write_feature[CENTROID_HZ](out, row, COL_CENTROID_HZ, clip)
    _write_feature[ZCR](out, row, COL_ZCR, clip)
    out.write_null(row, COL_ERROR)


def _write_feature[
    kind: Int
](mut out: TableOutput, row: Int, col: Int, clip: WavClip) raises:
    if not out.wants(col):
        return  # do not compute what nobody reads
    var value = _feature[kind](clip)
    if value:
        out.write(row, col, value.value())
    else:
        out.write_null(row, col)


def register_audio(ext: Extension) raises:
    _register_feature[RMS_DB](ext, "mlake_rms_db")
    _register_feature[PEAK_DB](ext, "mlake_peak_db")
    _register_feature[CENTROID_HZ](ext, "mlake_centroid_hz")
    _register_feature[ZCR](ext, "mlake_zcr")
    _register_feature[DURATION_S](ext, "mlake_duration_s")
    ext.register(
        TableFunction.from_impl[AudioFeatures](
            "mlake_audio_features", param_types[String]()
        ).add_named[Int64]("batch_rows", 0)
    )
