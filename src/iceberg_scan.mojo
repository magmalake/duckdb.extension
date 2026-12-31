"""`mlake_scan(path)`: the rows of an Iceberg table, as a DuckDB table function.

Binding reads the table's metadata and plans the scan. Each planned task (a
data file, or a byte range of one) is a unit of work, and DuckDB's threads
claim tasks one at a time, so a thread holds one split and not one table.

The plan is made once and shared by all threads. It also fixes what the query
reads: the metadata and the task list are the ones from binding, so a commit
that lands while the query runs cannot change the result.

Rows cross as Arrow. The scan decodes a task into record batches, exports them
over the C Data Interface, and DuckDB's Arrow importer turns them into vectors
that point at the same buffers.
"""

from arrow_mlake.arrow import AT_STRUCT, ArrayArena, ArrayData, ArrowType
from arrow_mlake.carrow import ExportedArray, export_c
from iceberg.catalog.filesystem import find_latest_metadata
from iceberg.io import FileIO
from iceberg.metadata import TableMetadata
from iceberg.nested import empty_tree
from iceberg.read import ScanOptions
from iceberg.scan import FileScanTask, TableScan

from duckdb._libduckdb_v2 import (
    ArrowArray,
    ArrowSchema,
    duckdb_v2_arrow_importer_handle,
    duckdb_v2_context_handle,
    duckdb_v2_data_chunk_handle,
    duckdb_v2_schema_handle,
    duckdb_v2_vector_handle,
    idx_t,
)
from duckdb._runtime import check, lib
from duckdb.api_v2 import null, null_error_info
from duckdb.chunk import _read_schema
from duckdb.extension import Extension
from duckdb.functions import BindArgs
from duckdb.table import (
    OrderedBatches,
    ScanShared,
    TableColumns,
    TableFunction,
    TableFunctionImpl,
    TableOutput,
    param_types,
)

comptime DEFAULT_SPLIT_SIZE = 16 * 1024 * 1024
"""Target bytes per task when the caller does not choose.

Without splitting, a data file is one task, so a single large file is a single
thread however many are free. 16 MiB is small enough that an ordinary file
divides and large enough that a split is still a sequential read.
"""

comptime CHUNK_ROWS = 2048
"""Rows per chunk the Arrow importer produces: DuckDB's vector size."""


def _open(table_dir: String) raises -> TableScan:
    """A scan over whatever metadata is current in `table_dir`."""
    var io = FileIO.local()
    var text: String
    with open(find_latest_metadata(io, table_dir), "r") as f:
        text = f.read()
    return TableScan(TableMetadata.parse(text), io^)


struct _Importer(Movable):
    """DuckDB's Arrow importer for one schema, and the chunk it last produced."""

    var handle: duckdb_v2_arrow_importer_handle
    var chunk: duckdb_v2_data_chunk_handle

    def __init__(
        out self, scan: TableScan, context: duckdb_v2_context_handle
    ) raises:
        """An importer for the rows of `scan`.

        The schema comes from a zero-row array of the table's type rather than
        from a batch, so a table with no rows still binds to its columns.
        `context` must be the one of the callback this runs in: DuckDB's
        importer dereferences it, and the context of an earlier callback is
        gone by then.
        """
        self.handle = null[duckdb_v2_arrow_importer_handle]()
        self.chunk = null[duckdb_v2_data_chunk_handle]()
        var schema = scan.schema()
        var arena = ArrayArena()
        var root = empty_tree(
            arena, schema.store, schema.root, String("row"), 0, False
        )
        var exported = export_c(arena, root)
        var err = null_error_info()
        var code = lib().duckdb_v2_arrow_importer_create(
            context,
            Pointer[ArrowSchema, MutUntrackedOrigin](
                unsafe_from_address=exported.schema
            ),
            CHUNK_ROWS,
            Pointer(to=self.handle),
            Pointer(to=err),
        )
        _ = exported^  # the importer has read the schema by now
        check(code, err)

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle
        self.chunk = move.chunk

    def __deinit__(deinit self):
        _ = lib().duckdb_v2_data_chunk_destroy(Pointer(to=self.chunk))
        _ = lib().duckdb_v2_arrow_importer_destroy(Pointer(to=self.handle))

    def declare(self, mut columns: TableColumns) raises -> Int:
        """Declare the imported columns; returns how many there are."""
        var handle = null[duckdb_v2_schema_handle]()
        var err = null_error_info()
        check(
            lib().duckdb_v2_arrow_importer_get_schema(
                self.handle, Pointer(to=handle), Pointer(to=err)
            ),
            err,
        )
        var schema = _read_schema(handle)
        _ = lib().duckdb_v2_schema_destroy(Pointer(to=handle))
        for i in range(len(schema.names)):
            columns.add(schema.names[i], schema.types[i])
        return len(schema.names)

    def append(mut self, var batch: ExportedArray) raises:
        """Hand one record batch over; DuckDB releases it when it is done."""
        var err = null_error_info()
        var code = lib().duckdb_v2_arrow_importer_append(
            self.handle,
            Pointer[ArrowArray, MutUntrackedOrigin](
                unsafe_from_address=batch.array
            ),
            True,
            True,
            Pointer(to=err),
        )
        _ = batch^  # frees the schema, and the array if DuckDB refused it
        check(code, err)

    def next(mut self) raises -> Bool:
        """Move to the next chunk; False when every appended batch is used up."""
        var err = null_error_info()
        _ = lib().duckdb_v2_data_chunk_destroy(Pointer(to=self.chunk))
        check(
            lib().duckdb_v2_arrow_importer_next_chunk(
                self.handle, Pointer(to=self.chunk), Pointer(to=err)
            ),
            err,
        )
        return Int(self.chunk) != 0

    def emit(self, columns: Int, mut out: TableOutput) raises -> Int:
        """Point `out` at the current chunk's vectors; returns its row count."""
        var err = null_error_info()
        var size: idx_t = 0
        check(
            lib().duckdb_v2_data_chunk_get_size(
                self.chunk, Pointer(to=size), Pointer(to=err)
            ),
            err,
        )
        for c in range(columns):
            var vector = null[duckdb_v2_vector_handle]()
            check(
                lib().duckdb_v2_data_chunk_get_vector(
                    self.chunk, idx_t(c), Pointer(to=vector), Pointer(to=err)
                ),
                err,
            )
            out.reference(c, vector)
        return Int(size)


struct ScanState(Movable):
    """One thread's position: the task it is reading and what is left of it."""

    var importer: _Importer
    var shared: ScanShared
    var task: Int
    var pending: List[ExportedArray]
    """Batches of the current task, last one first."""

    def __init__(out self, var importer: _Importer, shared: ScanShared):
        self.importer = importer^
        self.shared = shared
        self.task = 0
        self.pending = List[ExportedArray]()


struct IcebergScan(OrderedBatches, TableFunctionImpl):
    """The bind data of `mlake_scan`: the table, and the plan over it."""

    comptime State = ScanState

    var table: TableScan
    var tasks: List[FileScanTask]
    var columns: Int

    def __init__(out self, var table: TableScan):
        self.table = table^
        self.tasks = List[FileScanTask]()
        self.columns = 0

    @staticmethod
    def bind(args: BindArgs, mut columns: TableColumns) raises -> Self:
        var path = args.constant[String](0)
        if not path:
            raise Error("mlake_scan: the path cannot be NULL")
        var split = Int(args.constant[Int64]("split_size").or_else(0))
        if split < 0:
            raise Error("mlake_scan: split_size cannot be negative")
        if split == 0:
            split = DEFAULT_SPLIT_SIZE

        var table_dir = path.value().copy()
        try:
            var bound = Self(_open(table_dir).with_split_size(split))
            var importer = _Importer(bound.table, args._context)
            bound.columns = importer.declare(columns)
            # A table that was created and never written to has a schema and no
            # snapshot. That is zero tasks, not an error.
            if bound.table.has_any_snapshot():
                bound.tasks = bound.table.plan_files()
            return bound^
        except e:
            raise Error("mlake: reading '", table_dir, "': ", e)

    def max_threads(ref self) -> Int:
        return max(len(self.tasks), 1)

    def init(ref self, shared: ScanShared) raises -> ScanState:
        return ScanState(_Importer(self.table, shared._context), shared)

    def scan(ref self, mut state: ScanState, mut out: TableOutput) raises -> Int:
        while not state.importer.next():
            if len(state.pending) > 0:
                state.importer.append(state.pending.pop())
            elif not self._claim(state):
                return 0
        out.set_batch(state.task)
        return state.importer.emit(self.columns, out)

    def _claim(self, mut state: ScanState) raises -> Bool:
        """Read the next unread task into `state`; False when none is left."""
        var next = state.shared.claim()
        if next >= len(self.tasks):
            return False
        state.task = next
        var batches = self.table.to_batches_for_tasks(
            [self.tasks[next].copy()], ScanOptions()
        )
        for i in reversed(range(len(batches))):
            ref batch = batches[i]
            # A record batch crosses the C Data Interface as a struct array
            # with one child per column. The scan hands the columns back loose,
            # so the struct is added here.
            var row = ArrayData(ArrowType(AT_STRUCT), String("row"))
            row.nullable = False
            row.null_count = 0
            row.length = batch.num_rows
            row.children = batch.roots.copy()
            var root = batch.arena.add(row^)
            state.pending.append(export_c(batch.arena, root))
        return True


def register_scan(ext: Extension) raises:
    ext.register(
        TableFunction.from_impl[IcebergScan](
            "mlake_scan", param_types[String]()
        ).add_named[Int64]("split_size", 0)
    )
