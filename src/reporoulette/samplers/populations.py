"""Simple random samples from explicitly enumerated populations."""

import json
import random
import sqlite3

# Runtime annotation inspection needs these imports.
from collections.abc import Iterable, Iterator  # noqa: TC003
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from .archive import BigQueryArchive, EventWindow, Population, Row, utc

_UNITS = {
    "stock": "repository",
    "entry": "repository",
    "active": "repository",
    "repo_day": "repository-day",
    "push": "push event",
}


def _id(value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("Expected a positive numeric repository ID")
    return value


def _validate_size(n_samples: int) -> None:
    if type(n_samples) is not int or n_samples < 0:
        raise ValueError("n_samples must be a nonnegative integer")


def _draw(
    units: Iterable[tuple[int, str]], population: str, n_samples: int, seed: int | None
) -> dict[str, Any]:
    # SQLite's unnamed database spills to disk and is removed on close.
    # The composite primary key supplies both deduplication and canonical order.
    with closing(sqlite3.connect("")) as db:
        db.execute(
            "CREATE TABLE units (repo INTEGER, suffix TEXT, "
            "PRIMARY KEY (repo, suffix)) WITHOUT ROWID"
        )
        db.executemany("INSERT INTO units VALUES (?, ?) ON CONFLICT DO NOTHING", units)
        size = db.execute("SELECT COUNT(*) FROM units").fetchone()[0]
        count = min(n_samples, size)
        positions = random.Random(seed).sample(range(size), count)
        wanted = set(positions)
        selected: dict[int, tuple[int, str]] = {}
        if wanted:
            ordered = db.execute("SELECT repo, suffix FROM units ORDER BY repo, suffix")
            for index, key in enumerate(ordered):
                if index in wanted:
                    selected[index] = key
                    if len(selected) == count:
                        break

    samples: list[dict[str, Any]] = []
    for index in positions:
        repo_id, suffix = selected[index]
        row: dict[str, Any] = {"repo_id": repo_id}
        if suffix:
            row["day" if population == "repo_day" else "event_id"] = suffix
        samples.append(row)
    return {
        "population": population,
        "unit": _UNITS[population],
        "population_size": size,
        "inclusion_probability": count / size if size else None,
        "n_requested": n_samples,
        "seed": seed,
        "samples": samples,
    }


def _eligible(row: Row, window: EventWindow) -> bool:
    if row["type"] != window.event_type:
        return False
    if row["public"] is not True:
        return False
    if window.population == "entry":
        payload = row["payload"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return payload["ref_type"] == "repository"
    return True


def _suffix(row: Row, population: Population, when: datetime) -> str:
    if population == "repo_day":
        return when.date().isoformat()
    if population == "push":
        if not row.get("id"):
            raise ValueError("Missing push event ID")
        return str(row["id"])
    return ""


def _event_keys(rows: Iterable[Row], window: EventWindow) -> Iterator[tuple[int, str]]:
    for row in rows:
        if not _eligible(row, window):
            continue
        stamp = row["created_at"]
        when = utc(datetime.fromisoformat(stamp) if isinstance(stamp, str) else stamp)
        if window.start <= when < window.end:
            yield _id(row["repo"].get("id")), _suffix(row, window.population, when)


def sample_population(
    source: Path | Iterable[Row] | BigQueryArchive,
    *,
    population: Population,
    start: datetime,
    end: datetime,
    n_samples: int = 100,
    seed: int | None = None,
) -> dict[str, Any]:
    """Draw without replacement from public events in a half-open UTC window.

    Args:
        source: Hourly archive directory, BigQueryArchive or raw event rows.
        population: entry, active, repo_day or push.
        start: Inclusive timezone-aware beginning.
        end: Exclusive timezone-aware end.
        n_samples: Number of units, capped at the observed population size.
        seed: Seed for the local random generator.

    Returns:
        Unit keys, observed size, sampling probability, window and coverage.
    """
    _validate_size(n_samples)
    window = EventWindow(population, start, end)
    if isinstance(source, Path):
        rows = window.files(source)
        coverage = "requested hourly files only"
    elif isinstance(source, BigQueryArchive):
        rows = source.rows(window)
        coverage = "requested GH Archive day tables only"
    else:
        rows = source
        coverage = "supplied event rows only"
    units = _event_keys(rows, window)
    return {
        **_draw(units, population, n_samples, seed),
        "start": window.start.isoformat(),
        "end": window.end.isoformat(),
        "coverage": coverage,
    }


def sample_snapshot(
    repositories: Iterable[Row],
    *,
    as_of: datetime,
    n_samples: int = 100,
    seed: int | None = None,
) -> dict[str, Any]:
    """Draw public repository IDs from an inventory observed at one instant.

    Args:
        repositories: Repository records with id and visibility or private.
        as_of: Time the inventory was captured, not a historical query.
        n_samples: Number of distinct IDs, capped at the inventory size.
        seed: Seed for the local random generator.

    Returns:
        Public repository keys, observed size, probability and snapshot time.
    """
    as_of = utc(as_of)
    _validate_size(n_samples)
    units = ((_id(row.get("id")), "") for row in repositories if is_public(row))
    return {
        **_draw(units, "stock", n_samples, seed),
        "as_of": as_of.isoformat(),
        "coverage": "supplied snapshot only",
    }


def is_public(row: Row) -> bool:
    """Require affirmative evidence of public visibility."""
    if "visibility" in row:
        return row["visibility"] == "public" and row.get("private", False) is False
    return row.get("private") is False
