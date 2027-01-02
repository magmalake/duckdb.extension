"""The `mlake` DuckDB extension: what `LOAD mlake` registers.

| | |
|---|---|
| `mlake_scan(path, split_size =>)` | the rows of an Iceberg table |
| `mlake_audio_features(pattern, batch_rows =>)` | one row of features per recording |
| `mlake_rms_db(clip)` and four more | one feature of a recording held in a `BLOB` |
"""

from duckdb._libduckdb_v2 import duckdb_v2_extension_input
from duckdb.extension import Extension

from audio import register_audio
from iceberg_scan import register_scan


def _init(ext: Extension) raises:
    register_scan(ext)
    register_audio(ext)


@export("mlake_init_c_api_v2")
def mlake_init_c_api_v2(
    input: Pointer[duckdb_v2_extension_input, MutUntrackedOrigin]
) abi("C"):
    Extension.run[_init](input)
