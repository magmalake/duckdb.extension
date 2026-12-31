# duckdb.extension

[![Mojo version](https://mojourney.dev/badge/magmalake/duckdb.extension/mojo.svg)](https://mojourney.dev/repos/magmalake/duckdb.extension)

A DuckDB extension that puts Mojo inside the database: reading Apache Iceberg
tables through [magmalake](https://magmalake.org)'s Mojo read stack, and
computing things SQL cannot express over the data it finds there.

```sql
LOAD mlake;
SELECT region, count(*), sum(amount)
FROM mlake_scan('warehouse/db/taxi')
GROUP BY region;
```

It is written entirely in Mojo, on
[duckdb.mojo](https://github.com/sbrunk/duckdb.mojo) and DuckDB's C extension
API. No server, no socket, no IPC frames: the Mojo side hands DuckDB Arrow
arrays and DuckDB reads the buffers where they already are.

## Passing the data

The Arrow C Data Interface is a good fit for this use case. Both sides agree
on a struct of pointers, so what crosses is an address.

```
  DuckDB                                             Mojo
  ──────                                             ────
  mlake_scan(…)   ──bind──▶                          iceberg.mojo  scan planning
  thread 1  ──claims a task──▶  Arrow batches ──▶    parquet.mojo  decoding
  thread 2  ──claims a task──▶  Arrow batches ──▶    arrow-mlake   C Data Interface
```

Magmalake also provides 
[`flight.mojo`](https://github.com/magmalake/flight.mojo) to serve
tables over Arrow Flight, and a DuckDB client could use that. It would also
encode every batch to IPC, push it through a socket and decode it again — to
move data between two libraries in one address space. Flight is the right
answer across a network and the wrong one across a function call.


## Units of work

Planning returns **tasks**, each one a data file or a byte range of one. A file
that records its row-group offsets divides into several, so one large file is
not one thread.

| | |
|---|---|
| **Bounded memory** | A thread holds one split, not one table. |
| **Parallelism** | Threads claim tasks from a shared counter and never touch each other's rows. |
| **Order** | Batches carry their task's number, so DuckDB returns rows in the table's order. |

The union of the tasks is the table, with nothing repeated and nothing lost:
`test/sql/mlake.test` checks it at a split size small enough to make the
fixture divide.

`split_size` is a named parameter because the right value depends on the data:

```sql
SELECT count(*) FROM mlake_scan('warehouse/db/taxi', split_size => 4096);
```

## Snapshot isolation

The metadata and the task list are read once, when the query is bound, and every
thread works from those. A commit landing mid-query cannot change what the query
returns.

## Computing in Mojo, not just reading

A scalar function runs a Mojo kernel on the bytes of a DuckDB vector, in place.
DuckDB calls it with a whole vector at a time, so no language boundary sits in
the inner loop of a query.

**[`examples/soundlake`](examples/soundlake)** is the worked example: five
audio features over a `BLOB` column, a table function over a directory of
recordings, and what both cost.

## Building

```sh
bash scripts/siblings.sh    # clone the Mojo libraries beside this checkout
pixi run build              # build/extension/mlake/mlake.duckdb_extension
pixi run test               # generate the fixtures, then run test/sql
pixi run test-mojo          # the audio kernels, with neither DuckDB nor a fixture
pixi run example bench      # examples/soundlake, with its benchmark
```

The result is one file, and any DuckDB 2.0.1 on this machine can load it. It
links the Mojo runtime (`libKGENCompilerRTShared`) in this checkout's
environment, so it does not work copied to a machine without that library.

```sh
pixi run duckdb -unsigned -cmd "LOAD 'build/extension/mlake/mlake.duckdb_extension'"
```

**The build loads only in DuckDB 2.0.1.** DuckDB's V2 C API is not stable yet,
so an extension that uses it is tied to one version. To move, change
`duckdb-cli` in `pixi.toml`, `duckdb` in `examples/soundlake/requirements.txt`
and the duckdb.mojo revision in `scripts/siblings.sh` together.

## What is not here

**Projection pushdown.** `mlake_scan` reads every column and lets DuckDB
discard the rest. (`mlake_audio_features` computes only the columns a query
uses.)

**Filter pushdown.** Iceberg planning already prunes partitions and row groups
using the table's own residual, so a `WHERE` clause reaches the scan only as
Iceberg metadata, never as a DuckDB filter.

**Writes.** Read path only.

**A lazy read.** Every batch of a split is decoded before DuckDB sees the first
one, so the cost in memory is a split per thread.

**Remote tables.** Paths are local files.

## Licence

MIT. DuckDB, duckdb.mojo and the Iceberg stack keep their own.
