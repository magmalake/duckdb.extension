# soundlake


Acoustic monitoring: twelve sensors at four construction sites, two seconds of
sound every hour. A relational table says where each sensor is and when each
clip was taken. The clips are 16-bit PCM, as `BLOB`s in a column or as files on
disk. Nothing in the tables knows anything about sound.

SQL does the relational work, Mojo computes the number SQL cannot express,
and neither one leaves the process.

## The query

Noise permits run 07:00 to 19:00. Find recordings from outside those hours that
are far above their own site's baseline for the week.

```sql
WITH measured AS (
    SELECT s.site, r.recorded_at, mlake_rms_db(r.clip) AS loudness_db
    FROM recordings r JOIN sensors s USING (sensor_id)
),
baseline AS (
    SELECT *, median(loudness_db) OVER (PARTITION BY site) AS site_median
    FROM measured
)
SELECT site, recorded_at, round(loudness_db, 1)
FROM baseline
WHERE hour(recorded_at) NOT BETWEEN 7 AND 18
  AND loudness_db - site_median > 12;
```

Told nothing but "loud, and out of hours", it returns fifteen recordings — all
one site, all between 01:00 and 05:00 on one night. That is exactly the night
`generate.py` planted a jackhammer where the permit said 07:00, and the query
never saw the ground truth.

The site and the hour are relational. The loudness is a pass over 32,000
samples in Mojo. Comparing against the site's own baseline is a window function
over the column that pass produced — possible only because the feature is an
*expression*, not a number computed elsewhere and loaded back in.

## Run it

```sh
pixi run example          # in the repository root: build, generate the dataset,
                          # check it against numpy, take the tour
pixi run example bench    # and time it against the alternatives
```

`tour.sql` is the eight queries in order, with the reasoning in the comments.

## What it adds

Five scalar functions over a WAV `BLOB`, each returning a `DOUBLE`:

| function                  | what it is                                                     |
|---------------------------|-----------------------------------------------------------------|
| `mlake_rms_db(clip)`      | RMS level in dBFS. Full scale is 0; a quiet room is about -50.  |
| `mlake_peak_db(clip)`     | Largest absolute sample, in dBFS. 0 means the clip clipped.     |
| `mlake_centroid_hz(clip)` | Magnitude-weighted mean frequency: where the sound sits.        |
| `mlake_zcr(clip)`         | Fraction of adjacent samples whose sign differs.                 |
| `mlake_duration_s(clip)`  | Length in seconds, from the clip's own header.                   |

and one table function over files, for when the samples are not in a column:

```sql
SELECT * FROM mlake_audio_features('recordings/*.wav', batch_rows => 64);
-- path, sample_rate, channels, frames, duration_s,
-- rms_db, peak_db, centroid_hz, zcr, error
```

A clip that will not decode is a NULL from the scalar functions and a row with
an `error` from the table function — never a failed query.

## Is it right?

`verify.py` runs the kernels and an independent numpy implementation over every
clip and reports the largest disagreement. Exact on duration, RMS, peak and
ZCR; the centroid differs by 2.3e-12 Hz, which is 513 bins summed in a
different order.

## Is it fast?

`bench.py`, 1152 clips, 74 MB of PCM, M4, DuckDB 2.0.1. Same query, same
answer, four ways of getting the column:

```
── rms_db — one pass over the samples ─────────────
  mojo          1 thread       73.9 ms     15581 clips/s    1.00x
  py-arrow      1 thread       98.1 ms     11747 clips/s    0.75x
  py-native     1 thread       96.2 ms     11975 clips/s    0.77x
  fetch+numpy   1 thread      100.5 ms     11457 clips/s    0.74x
  mojo         10 threads      14.4 ms     79954 clips/s    5.13x
  py-arrow     10 threads      43.0 ms     26795 clips/s    1.72x
  py-native    10 threads      42.0 ms     27428 clips/s    1.76x
  fetch+numpy  10 threads      51.5 ms     22389 clips/s    1.44x

── centroid_hz — sixty-odd FFTs per clip ──────────
  mojo          1 thread      281.8 ms      4088 clips/s    1.00x
  py-arrow      1 thread      269.3 ms      4278 clips/s    1.05x
  py-native     1 thread      267.3 ms      4309 clips/s    1.05x
  fetch+numpy   1 thread      271.7 ms      4239 clips/s    1.04x
  mojo         10 threads      53.3 ms     21631 clips/s    5.29x
  py-arrow     10 threads      97.5 ms     11816 clips/s    2.89x
  py-native    10 threads      95.7 ms     12032 clips/s    2.94x
  fetch+numpy  10 threads     222.2 ms      5185 clips/s    1.27x
```

Two different stories. **On one thread the Fourier transform is a tie** —
numpy's is pocketfft and a hand-written transform has no business beating it.
(Reaching parity took a real-input packing: the textbook complex transform this
started as was 2x slower, which is exactly the 2x it was wasting.) **With
threads it is not close**, because DuckDB calls the extension from every worker
and there is no interpreter state to serialise on: 5.3x across ten cores
against 2.9x for the best Python UDF.

So the win is not "Mojo beats numpy at FFTs". It is that a kernel compiled into
the database parallelises with the query and does not cross a language boundary
1152 times — and that you write it in something other than C++.

## What it costs to carry

| | Mojo | Python |
|---|---|---|
| decode + four features | 331 lines (`dsp.mojo`, `wav.mojo`) | 64 lines (`reference.py`) |
| what that leans on | nothing | `numpy` 24 MB, `wave` from the stdlib |
| shipped as | `mlake.duckdb_extension`, 5.1 MB with the Iceberg reader | an interpreter and its site-packages |

The Mojo is five times the source because it is doing the work rather than
delegating it: chunk-walking the RIFF container that Python's `wave` module
handles, and a radix-2 transform where numpy calls `rfft`. That is the trade —
more code you own, no runtime you have to install beside the database.

## Real recordings

Nothing here is synthetic by necessity. Point `mlake_audio_features` at any
directory of 16-bit PCM WAVE files — [ESC-50][esc50] is 2000 clips with a
metadata CSV that joins straight onto the feature table. Synthetic clips are
the default because ground truth from somebody's annotation file can tell you
the numbers are *stable*; only a dataset you generated can tell you they are
*right*.

[esc50]: https://github.com/karolpiczak/ESC-50
