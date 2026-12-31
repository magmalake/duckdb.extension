#!/usr/bin/env bash
# Clone the Mojo libraries this repo compiles from, beside it. Existing
# checkouts are left alone.
set -euo pipefail
cd "$(dirname "$0")/../.."

# A branch of ours until a duckdb.mojo release has
# https://github.com/sbrunk/duckdb.mojo/pull/47, which mlake_scan's per-thread
# Arrow importers need. After that it can be the `duckdb-mojo` package.
DUCKDB_MOJO_REPO=https://github.com/winding-lines/duckdb.mojo.git
DUCKDB_MOJO_REV=c487c8db517d9a01b2cfbf42b2bc7ee33de73083

if [ ! -d duckdb.mojo ]; then
	git init --quiet duckdb.mojo
	git -C duckdb.mojo fetch --quiet --depth 1 "$DUCKDB_MOJO_REPO" "$DUCKDB_MOJO_REV"
	git -C duckdb.mojo checkout --quiet FETCH_HEAD
fi
for lib in iceberg parquet arrow-mlake memory-region avro deflate thrift zstd \
	snappy lz4 brotli hashes roaring objectstore evloop threads libc tls; do
	[ -d "$lib.mojo" ] || git clone --quiet --depth 1 "https://github.com/magmalake/$lib.mojo.git"
done
