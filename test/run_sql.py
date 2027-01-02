"""Run test/sql/*.test against the built extension, with the duckdb CLI.

    python test/run_sql.py EXTENSION [TEST ...]

The files are in DuckDB's sqllogictest format. This reads the part of it they
use: `require-env`, `require`, `statement ok`, `statement error` and `query`.
Anything else is an error, so a directive this does not know cannot pass by
being ignored. DuckDB's own Python runner does not work with DuckDB 2
(it calls methods the 2.x client removed).

Every statement is its own duckdb process over one database file. A crash is
then the failure of one statement, and not of everything after it.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Failure(Exception):
    pass


def records(text):
    """(line number, lines) for each blank-line-separated record."""
    block, start = [], 0
    for number, line in enumerate(text.splitlines() + [""], 1):
        if line.startswith("#"):
            continue
        if line.strip():
            if not block:
                start = number
            block.append(line)
        elif block:
            yield start, block
            block = []


def substitute(sql, env):
    for name, value in env.items():
        sql = sql.replace("${%s}" % name, value)
    if "${" in sql:
        raise Failure("a ${VARIABLE} with no require-env")
    return sql


def run(sql, extension, database):
    return subprocess.run(
        ["duckdb", "-no-agent", "-unsigned", "-batch", "-bail", "-list", "-noheader", "-separator", "\t"]
        + ["-nullvalue", "NULL", "-cmd", f"LOAD '{extension}'", str(database)],
        input=sql, capture_output=True, text=True, timeout=120,
    )  # fmt: skip


def check(block, extension, database, env):
    head, body = block[0].split(), block[1:]
    if head[0] == "require-env":
        if head[1] not in os.environ:
            raise Failure(f"{head[1]} is not set")
        env[head[1]] = os.environ[head[1]]
        return
    if block == ["require mlake"]:
        return  # every process loads it
    if block[0] not in ("statement ok", "statement error") and head[0] != "query":
        raise Failure(f"unknown directive: {block[0]}")

    cut = body.index("----") if "----" in body else len(body)
    sql, expected = substitute("\n".join(body[:cut]), env), body[cut + 1 :]
    done = run(sql, extension, database)
    if done.returncode < 0:
        raise Failure(f"duckdb died with signal {-done.returncode}\n{done.stderr}")

    if block[0] == "statement error":
        if done.returncode == 0:
            raise Failure("expected an error, and it succeeded")
        if not expected or "\n".join(expected) not in done.stderr:
            raise Failure(f"expected an error with {expected}, got:\n{done.stderr}")
        return
    if done.returncode != 0:
        raise Failure(done.stderr)
    if head[0] == "query":
        rows = done.stdout.splitlines()
        if rows != expected:
            raise Failure("\n".join(["expected:", *expected, "got:", *rows]))
        if any(row.count("\t") + 1 != len(head[1]) for row in rows):
            raise Failure(f"'query {head[1]}' does not match the number of columns")


def main():
    extension = Path(sys.argv[1]).resolve()
    tests = [Path(t) for t in sys.argv[2:]] or sorted((ROOT / "test" / "sql").glob("*.test"))
    failed = passed = 0
    for test in tests:
        env = {}
        with tempfile.TemporaryDirectory() as scratch:
            for line, block in records(test.read_text()):
                try:
                    check(block, extension, Path(scratch) / "test.db", env)
                    passed += 1
                except (Failure, subprocess.TimeoutExpired) as e:
                    failed += 1
                    print(f"FAIL {test.name}:{line}: {e}\n")
    print(f"{passed} passed, {failed} failed")
    return 1 if failed or not passed else 0


if __name__ == "__main__":
    sys.exit(main())
