"""Simple random samples from explicitly enumerated populations."""

import gzip
import json
import random
from collections.abc import Iterable, Iterator, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, get_args

type Row = Mapping[str, Any]
Population = Literal["entry", "active", "repo_day", "push"]

_UNITS = {
    "stock": "repository",
    "entry": "repository",
    "active": "repository",
    "repo_day": "repository-day",
    "push": "push event",
}


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("A timezone-aware timestamp is required")
    return value.astimezone(UTC)


def _id(value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("Expected a positive numeric repository ID")
    return value


def _validate_size(n_samples: int) -> None:
    if type(n_samples) is not int or n_samples < 0:
        raise ValueError("n_samples must be a nonnegative integer")


def _draw(
    units: set[tuple[int, str]], population: str, n_samples: int, seed: int | None
) -> dict[str, Any]:
    size = len(units)
    count = min(n_samples, size)
    # A fixed seed should survive reordered input and unrelated random draws.
    selected = random.Random(seed).sample(sorted(units), count)
    samples: list[dict[str, Any]] = []
    for repo_id, suffix in selected:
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


def _archives(directory: Path, start: datetime, end: datetime) -> Iterator[Row]:
    hour = start.replace(minute=0, second=0, microsecond=0)
    while hour < end:
        path = directory / f"{hour:%Y-%m-%d}-{hour.hour}.json.gz"
        with gzip.open(path, "rb") as stream:
            for line in stream:
                yield json.loads(line)
        hour += timedelta(hours=1)


def _eligible(row: Row, population: Population) -> bool:
    if row["type"] != ("CreateEvent" if population == "entry" else "PushEvent"):
        return False
    if row["public"] is not True:
        return False
    if population == "entry":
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


def sample_population(
    source: Path | Iterable[Row],
    *,
    population: Population,
    start: datetime,
    end: datetime,
    n_samples: int = 100,
    seed: int | None = None,
) -> dict[str, Any]:
    """Draw without replacement from public events in a half-open UTC window.

    Args:
        source: Directory of hourly GH Archive gzip files or raw event rows.
        population: entry, active, repo_day or push.
        start: Inclusive timezone-aware beginning.
        end: Exclusive timezone-aware end.
        n_samples: Number of units, capped at the observed population size.
        seed: Seed for the local random generator.

    Returns:
        Unit keys, observed size, sampling probability, window and coverage.
    """
    if population not in get_args(Population):
        raise ValueError(f"Unknown event population: {population}")
    _validate_size(n_samples)
    start, end = _utc(start), _utc(end)
    if start >= end:
        raise ValueError("start must precede end")
    if isinstance(source, Path):
        rows = _archives(source, start, end)
        coverage = "requested hourly files only"
    else:
        rows = source
        coverage = "supplied event rows only"
    units: set[tuple[int, str]] = set()
    for row in rows:
        if not _eligible(row, population):
            continue
        stamp = row["created_at"]
        when = _utc(datetime.fromisoformat(stamp) if isinstance(stamp, str) else stamp)
        if start <= when < end:
            units.add((_id(row["repo"].get("id")), _suffix(row, population, when)))
    return {
        **_draw(units, population, n_samples, seed),
        "start": start.isoformat(),
        "end": end.isoformat(),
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
    as_of = _utc(as_of)
    _validate_size(n_samples)
    units = {(_id(row.get("id")), "") for row in repositories if is_public(row)}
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
