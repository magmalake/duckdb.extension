#!/usr/bin/env bash
# Build build/extension/mlake/mlake.duckdb_extension.
#
# The Mojo libraries are source paths, not packages: this repo sits beside them
# and is developed against their working trees. Set SIBLINGS to look for them
# somewhere other than the parent directory.
set -euo pipefail
cd "$(dirname "$0")/.."
SIBLINGS="${SIBLINGS:-..}"

# iceberg is the read stack; the rest are what it and parquet import.
INCLUDES=(-I src)
for lib in iceberg parquet arrow-mlake memory-region avro deflate thrift zstd \
	snappy lz4 brotli hashes roaring objectstore evloop threads libc tls; do
	[ -d "$SIBLINGS/$lib.mojo/src" ] || { echo "missing $SIBLINGS/$lib.mojo: run scripts/siblings.sh" >&2; exit 1; }
	INCLUDES+=(-I "$SIBLINGS/$lib.mojo/src")
done
INCLUDES+=(-I "$SIBLINGS/threads.mojo/compat")

OUT=build/extension/mlake/mlake.duckdb_extension
mkdir -p "$(dirname "$OUT")"
# Built beside the real name and moved, so a failed build cannot leave a
# library without the footer DuckDB checks.
mojo build --emit shared-lib ${MOJO_TARGET_FLAGS:-} "${INCLUDES[@]}" src/mlake.mojo -o "$OUT.tmp"
DUCKDB_VERSION="$(duckdb --version | cut -d" " -f1)"
python scripts/append_extension_metadata.py "$OUT.tmp" --abi-type C_STRUCT_UNSTABLE --duckdb-version "$DUCKDB_VERSION"
mv "$OUT.tmp" "$OUT"
echo "built $OUT"
