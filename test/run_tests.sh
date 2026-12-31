#!/usr/bin/env bash
# Generate the fixtures, then run test/sql against the built extension.
#
# Two fixtures: an Iceberg table written by PyIceberg, and a handful of
# recordings whose features are known on paper. Both are generated rather than
# checked in: the first records absolute paths in its own metadata, and the
# second is 150 KB of sine waves that a script describes better than a blob in
# git does.
#
# `pixi run test` builds the extension and calls this.
set -euo pipefail
cd "$(dirname "$0")/.."

EXTENSION=build/extension/mlake/mlake.duckdb_extension
[ -f "$EXTENSION" ] || { echo "no extension: run 'pixi run build'" >&2; exit 1; }

# Pin the interpreter: left to itself uv takes the newest Python on the
# machine, and a release newer than pyarrow's wheels means a source build of
# Arrow, which fails.
VENV="${TMPDIR:-/tmp}/duckdb-extension-venv-py313"
uv venv --quiet --python 3.13 --allow-existing "$VENV"
VIRTUAL_ENV="$VENV" uv pip install --quiet -r test/requirements.txt

MLAKE_FIXTURE="$("$VENV/bin/python" test/make_fixture.py test/fixtures)"
export MLAKE_FIXTURE
echo "fixture: $MLAKE_FIXTURE"
MLAKE_CLIPS="$("$VENV/bin/python" test/make_audio_fixture.py test/fixtures)"
export MLAKE_CLIPS
echo "clips: $MLAKE_CLIPS"

python test/run_sql.py "$EXTENSION" "$@"
