"""Sources of raw public GitHub events for an explicit UTC window."""

import gzip
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

# Runtime annotation inspection needs these imports.
from pathlib import Path  # noqa: TC003
from typing import Any, Literal, get_args

type Row = Mapping[str, Any]
Population = Literal["entry", "active", "repo_day", "push"]


def utc(value: datetime) -> datetime:
    """Normalize an aware instant to UTC."""
    if value.utcoffset() is None:
        raise ValueError("A timezone-aware timestamp is required")
    return value.astimezone(UTC)


@dataclass(frozen=True)
class EventWindow:
    """Define a half-open UTC window and the event family it needs."""

    population: Population
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        """Validate the interval before opening any source."""
        if self.population not in get_args(Population):
            raise ValueError(f"Unknown event population: {self.population}")
        object.__setattr__(self, "start", utc(self.start))
        object.__setattr__(self, "end", utc(self.end))
        if self.start >= self.end:
            raise ValueError("start must precede end")

    @property
    def event_type(self) -> str:
        """Return the family used by both source pruning and local eligibility."""
        return "CreateEvent" if self.population == "entry" else "PushEvent"

    def files(self, directory: Path) -> Iterator[Row]:
        """Read every overlapping hourly file, including partial boundary hours."""
        hour = self.start.replace(minute=0, second=0, microsecond=0)
        while hour < self.end:
            path = directory / f"{hour:%Y-%m-%d}-{hour.hour}.json.gz"
            with gzip.open(path, "rb") as stream:
                for line in stream:
                    yield json.loads(line)
            hour += timedelta(hours=1)


@dataclass(frozen=True)
class BigQueryArchive:
    """Stream GH Archive day tables through the same sampler as local files.

    Args:
        client: An authenticated google.cloud.bigquery.Client.
        maximum_bytes_billed: Positive byte ceiling for the entire query.
    """

    client: Any
    maximum_bytes_billed: int

    def __post_init__(self) -> None:
        """Require an explicit query budget."""
        if type(self.maximum_bytes_billed) is not int or self.maximum_bytes_billed <= 0:
            raise ValueError("maximum_bytes_billed must be a positive integer")

    def _query(self, window: EventWindow, *, dry_run: bool) -> Any:
        try:
            from google.cloud import bigquery  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError("Install reporoulette[bigquery]") from exc

        # Explicit date tables fail on a missing day. A wildcard silently skips it.
        day = window.start.date()
        last = (window.end - timedelta(microseconds=1)).date()
        fields = "id, type, public, created_at, STRUCT(repo.id AS id) AS repo"
        if window.population == "entry":
            fields += ", payload"
        parts: list[str] = []
        # Both the column list and date identifiers are generated here.
        while day <= last:
            parts.append(
                f"SELECT {fields} FROM `githubarchive.day.{day:%Y%m%d}` "  # noqa: S608
                "WHERE created_at >= @start_at AND created_at < @end_at "
                "AND type = @event_type AND public IS TRUE"
            )
            day += timedelta(days=1)
        param = bigquery.ScalarQueryParameter
        config = bigquery.QueryJobConfig(
            dry_run=dry_run,
            query_parameters=[
                param("start_at", "TIMESTAMP", window.start),
                param("end_at", "TIMESTAMP", window.end),
                param("event_type", "STRING", window.event_type),
            ],
        )
        if not dry_run:
            config.maximum_bytes_billed = self.maximum_bytes_billed
        return self.client.query("\nUNION ALL\n".join(parts), job_config=config)

    def estimate_bytes(
        self, *, population: Population, start: datetime, end: datetime
    ) -> int:
        """Dry-run the requested event query without fetching or billing rows."""
        window = EventWindow(population, start, end)
        return int(self._query(window, dry_run=True).total_bytes_processed)

    def rows(self, window: EventWindow) -> Iterator[Row]:
        """Yield records one page at a time without materializing the entire result."""
        job = self._query(window, dry_run=False)
        for row in job.result():
            yield dict(row)
