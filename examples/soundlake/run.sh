#!/usr/bin/env bash
# Generate the dataset, check the kernels against numpy, run the tour.
#
#     pixi run example          everything except the benchmark
#     pixi run example bench    everything, including the benchmark
#
# `pixi run example` builds the extension first and puts duckdb on the PATH.
# Python comes from a throwaway venv, because duckdb has to be the version the
# extension was built for.
set -euo pipefail
cd "$(dirname "$0")"

ROOT="$(cd ../.. && pwd)"
EXTENSION="$ROOT/build/extension/mlake/mlake.duckdb_extension"
[ -f "$EXTENSION" ] || { echo "missing $EXTENSION: run 'pixi run build' in $ROOT" >&2; exit 1; }

VENV="${TMPDIR:-/tmp}/soundlake-venv"
uv venv --quiet --allow-existing "$VENV" 2>/dev/null || uv venv --quiet "$VENV"
VIRTUAL_ENV="$VENV" uv pip install --quiet -r requirements.txt

[ -f data/recordings.parquet ] || "$VENV/bin/python" generate.py

echo
echo "── checking every feature against numpy ──────────────────────────────"
"$VENV/bin/python" verify.py

echo
echo "── the tour ─────────────────────────────────────────────────────────"
duckdb -unsigned < tour.sql

if [ "${1:-}" = "bench" ]; then
	echo
	echo "── against the alternatives ─────────────────────────────────────────"
	"$VENV/bin/python" -W ignore bench.py
fi
