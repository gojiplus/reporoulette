"""Compare every sampled key with independent SQL over a local GH Archive hour."""

import argparse
import gzip
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from reporoulette import sample_population


def check(path: Path) -> None:
    start = datetime.strptime(path.name, "%Y-%m-%d-%H.json.gz").replace(tzinfo=UTC)
    end = start + timedelta(hours=1)
    # SQLite decodes the JSON and timestamps independently of the sampler.
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE events (repo, event, kind, ref, stamp, public)")
        with gzip.open(path, "rt", encoding="utf-8") as rows:
            db.executemany(
                """INSERT INTO events SELECT
                json_extract(raw, '$.repo.id'), CAST(json_extract(raw, '$.id') AS TEXT),
                json_extract(raw, '$.type'), json_extract(raw, '$.payload.ref_type'),
                datetime(json_extract(raw, '$.created_at')),
                json_extract(raw, '$.public')
                FROM (SELECT ? AS raw)""",
                ((row,) for row in rows),
            )
        db.execute(
            "DELETE FROM events WHERE public IS NOT 1 OR stamp < datetime(?) "
            "OR stamp >= datetime(?)",
            (start.isoformat(), end.isoformat()),
        )
        queries = {
            "entry": "SELECT repo, '' FROM events WHERE kind='CreateEvent' "
            "AND ref='repository'",
            "active": "SELECT repo, '' FROM events WHERE kind='PushEvent'",
            "repo_day": "SELECT repo, date(stamp) FROM events WHERE kind='PushEvent'",
            "push": "SELECT repo, event FROM events WHERE kind='PushEvent'",
        }
        for population, query in queries.items():
            expected = set(db.execute(query))
            result = sample_population(
                path.parent,
                population=population,
                start=start,
                end=end,
                n_samples=len(expected),
                seed=42,
            )
            rows = result["samples"]
            actual = {(r["repo_id"], r.get("day", r.get("event_id", ""))) for r in rows}
            print(
                population, len(expected), "keys,", len(expected ^ actual), "different"
            )
            if (
                actual != expected
                or len(rows) != len(expected)
                or (result["population_size"] != len(expected))
            ):
                raise ValueError(f"{population} differs from SQL")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    check(parser.parse_args().path)
