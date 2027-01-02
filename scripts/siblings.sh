#!/usr/bin/env bash
# Clone the Mojo libraries this repo compiles from, beside it. Existing
# checkouts are left alone.
set -euo pipefail
cd "$(dirname "$0")/../.."

for lib in iceberg parquet arrow-mlake memory-region avro deflate thrift zstd \
	snappy lz4 brotli hashes roaring objectstore evloop threads libc tls; do
	[ -d "$lib.mojo" ] || git clone --quiet --depth 1 "https://github.com/magmalake/$lib.mojo.git"
done
