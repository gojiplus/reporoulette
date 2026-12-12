"""Known denominators and independent checks for repository sampling."""

import gzip
import json
import random
from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest

from reporoulette import sample_population, sample_snapshot

START = datetime(2024, 1, 1, tzinfo=UTC)
END = START + timedelta(days=2)


def event(number, repo, hour, kind="PushEvent", ref=None):
    return {
        "id": str(number),
        "type": kind,
        "repo": {"id": repo, "name": "shared/name"},
        "created_at": (START + timedelta(hours=hour)).isoformat(),
        "public": True,
        "payload": {"ref_type": ref},
    }


# A pushes three times Monday and once Tuesday. B pushes only on Monday.
ROWS = [
    event(1, 10, 0),
    event(2, 10, 1),
    event(3, 10, 2),
    event(4, 10, 24) | {"repo": {"id": 10, "name": "new/name"}},
    event(5, 20, 3),
    event(5, 20, 3),
    event(6, 30, 4, "CreateEvent", "repository"),
    event(7, 40, 4, "CreateEvent", "branch"),
    event(8, 50, 4, "CreateEvent", "tag"),
    event(9, 60, 4) | {"public": False},
    event(10, 70, -1),
    event(11, 80, 48),
    event(12, 90, 4, "WatchEvent"),
]


def draw(population, n=20, rows=ROWS, seed=7):
    return sample_population(
        rows, population=population, start=START, end=END, n_samples=n, seed=seed
    )


@pytest.mark.parametrize(
    ("population", "expected"),
    [
        ("entry", [(30, "")]),
        ("active", [(10, ""), (20, "")]),
        ("repo_day", [(10, "2024-01-01"), (10, "2024-01-02"), (20, "2024-01-01")]),
        ("push", [(10, "1"), (10, "2"), (10, "3"), (10, "4"), (20, "5")]),
    ],
)
def test_whole_frame(population, expected):
    result = draw(population)
    assert result["population_size"] == len(expected)
    assert result["inclusion_probability"] == 1
    assert (
        sorted(
            (r["repo_id"], r.get("day", r.get("event_id", "")))
            for r in result["samples"]
        )
        == expected
    )


@pytest.mark.parametrize(
    ("population", "p"), [("active", 1 / 2), ("repo_day", 2 / 3), ("push", 4 / 5)]
)
def test_single_draw_probabilities(population, p):
    counts = Counter(
        draw(population, 1, seed=i)["samples"][0]["repo_id"] for i in range(6000)
    )
    assert counts[10] / 6000 == pytest.approx(p, abs=0.03)


def test_pair_probabilities_and_reproducibility():
    state = random.getstate()
    result = draw("push", 2)
    assert result == draw("push", 2, rows=reversed(ROWS))
    assert random.getstate() == state
    assert result["inclusion_probability"] == 2 / 5
    pairs = Counter(
        tuple(sorted(r["event_id"] for r in draw("push", 2, seed=i)["samples"]))
        for i in range(6000)
    )
    assert len(pairs) == 10
    for count in pairs.values():
        assert count / 6000 == pytest.approx(0.1, abs=0.02)


def test_utc_day_and_json_payload():
    row = event(33, 10, 4)
    row["created_at"] = "2024-01-02T00:30:00+01:00"
    assert draw("repo_day", rows=[row])["samples"][0]["day"] == "2024-01-01"
    creation = ROWS[6] | {"payload": '{"ref_type":"repository"}', "created_at": START}
    assert draw("entry", rows=[creation])["population_size"] == 1


def test_snapshot_includes_inactive_excludes_nonpublic():
    rows = [{"id": i, "visibility": "public"} for i in [10, 10, 20, 30]]
    rows.extend([{"id": 40, "visibility": "internal"}, {"id": 50, "private": True}])
    result = sample_snapshot(rows, as_of=START, n_samples=10, seed=4)
    assert sorted(row["repo_id"] for row in result["samples"]) == [10, 20, 30]
    assert result["as_of"] == START.isoformat()


def test_archive_matches_rows_and_fails_on_gap(tmp_path):
    window = {"start": START, "end": START + timedelta(hours=2)}
    for hour in [0, 1]:
        path = tmp_path / f"2024-01-01-{hour}.json.gz"
        with gzip.open(path, "wt") as out:
            out.write(json.dumps(ROWS[hour]) + "\n")
    result = sample_population(tmp_path, population="push", seed=4, **window)
    assert (
        result["samples"]
        == sample_population(ROWS[:2], population="push", seed=4, **window)["samples"]
    )
    path.unlink()
    with pytest.raises(FileNotFoundError):
        sample_population(tmp_path, population="push", **window)
    path.write_bytes(b"broken")
    with pytest.raises(gzip.BadGzipFile):
        sample_population(tmp_path, population="push", **window)


def test_bad_inputs_and_empty_frame():
    assert draw("push", rows=[])["inclusion_probability"] is None
    with pytest.raises(ValueError, match="population"):
        draw("unknown")
    with pytest.raises(ValueError, match="n_samples"):
        draw("active", -1)
    with pytest.raises(ValueError, match="start"):
        sample_population([], population="active", start=END, end=START)
    with pytest.raises(ValueError, match="timezone"):
        sample_population(
            [], population="push", start=START.replace(tzinfo=None), end=END
        )
    with pytest.raises(ValueError, match="ID"):
        draw("active", rows=[ROWS[0] | {"repo": {"name": "a/b"}}])


def test_snapshot_identity_and_visibility():
    rows = [
        {"id": 1, "private": False},
        {"id": 2, "private": True, "visibility": "public"},
        {"id": 3, "private": False, "visibility": "internal"},
        {"id": 4},
    ]
    assert sample_snapshot(rows, as_of=START)["samples"] == [{"repo_id": 1}]
    with pytest.raises(ValueError, match="n_samples"):
        sample_snapshot(rows, as_of=START, n_samples=True)


def test_public_event_requires_identity():
    with pytest.raises(ValueError, match="event ID"):
        draw("push", rows=[ROWS[0] | {"id": None}])


def test_window_spans_multiple_archive_days(tmp_path):
    for day, hour, row in [(1, 23, event(1, 10, 23)), (2, 0, event(2, 10, 24))]:
        with gzip.open(tmp_path / f"2024-01-0{day}-{hour}.json.gz", "wt") as out:
            out.write(json.dumps(row) + "\n")
    window = {"start": START + timedelta(hours=23), "end": START + timedelta(hours=25)}
    assert (
        sample_population(tmp_path, population="active", **window)["population_size"]
        == 1
    )
    assert (
        sample_population(tmp_path, population="repo_day", **window)["population_size"]
        == 2
    )


def test_streaming_sample_matches_sorted_reference():
    size = 53_000
    records = (
        {"id": i, "private": False} for _ in range(2) for i in range(size, 0, -1)
    )
    result = sample_snapshot(records, as_of=START, n_samples=41, seed=17)
    expected = random.Random(17).sample(range(1, size + 1), 41)  # noqa: S311
    assert result["population_size"] == size
    assert [r["repo_id"] for r in result["samples"]] == expected
    assert result["inclusion_probability"] == 41 / size


def test_window_does_not_accumulate_python_keys():
    import tracemalloc

    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        rows = ({"id": i, "private": False} for i in range(1, 100001))
        result = sample_snapshot(rows, as_of=START, n_samples=10, seed=1)
        peak = tracemalloc.get_traced_memory()[1] - before
        assert result["population_size"] == 100000
        assert peak < 4 * 1024 * 1024
    finally:
        if not tracing:
            tracemalloc.stop()


def test_zero_draw_still_counts_and_validates():
    result = draw("active", n=0)
    assert result["samples"] == []
    assert result["population_size"] == 2
    assert result["inclusion_probability"] == 0
    with pytest.raises(ValueError, match="event ID"):
        draw("push", n=0, rows=[ROWS[0] | {"id": ""}])


def test_stream_failure_is_never_a_smaller_sample():
    def broken():
        yield ROWS[0]
        raise OSError("lost connection")

    with pytest.raises(OSError, match="lost connection"):
        draw("active", rows=broken())


def test_bigquery_budget_and_window_validation():
    from unittest.mock import Mock

    from reporoulette import BigQueryArchive

    client = Mock()
    for budget in (None, True, 0, -1):
        with pytest.raises(ValueError, match="maximum_bytes_billed"):
            BigQueryArchive(client, maximum_bytes_billed=budget)
    with pytest.raises(ValueError, match="start"):
        BigQueryArchive(client, maximum_bytes_billed=100).estimate_bytes(
            start=END, end=START, population="active"
        )
    client.query.assert_not_called()


def test_bigquery_request_and_lazy_page_failure():
    from unittest.mock import Mock

    from reporoulette import BigQueryArchive

    pytest.importorskip("google.cloud.bigquery")
    client = Mock()
    source = BigQueryArchive(client, maximum_bytes_billed=1234)
    client.query.return_value.total_bytes_processed = 9876
    opts = {"start": START, "end": END, "population": "push"}
    assert source.estimate_bytes(**opts) == 9876
    dry = client.query.call_args
    assert dry.kwargs["job_config"].dry_run
    assert "20240101" in dry.args[0]
    assert "20240102" in dry.args[0]
    assert "maximumBytesBilled" not in dry.kwargs["job_config"].to_api_repr()["query"]
    assert "20240103" not in dry.args[0]
    client.query.return_value.result.assert_not_called()

    def pages():
        yield ROWS[0]
        raise TimeoutError("second page")

    client.query.return_value.result.return_value = pages()
    with pytest.raises(TimeoutError, match="second page"):
        sample_population(source, **opts, n_samples=1)
    call = client.query.call_args
    assert call.args == dry.args
    config = call.kwargs["job_config"]
    assert not config.dry_run
    assert config.maximum_bytes_billed == 1234
    assert [param.value for param in config.query_parameters] == [
        START,
        END,
        "PushEvent",
    ]


@pytest.mark.integration
def test_bigquery_matches_files_and_rows(tmp_path):
    """Exercise the production query over literal rows with a one-byte billing cap."""
    import os

    from google.cloud import bigquery

    from reporoulette import BigQueryArchive

    client = bigquery.Client(project=os.environ.get("GOOGLE_PROJECT_ID"))
    for hour in range(48):
        t = START + timedelta(hours=hour)
        with gzip.open(tmp_path / f"{t:%Y-%m-%d}-{t.hour}.json.gz", "wt") as f:
            for row in ROWS:
                if datetime.fromisoformat(row["created_at"]) == t:
                    f.write(json.dumps(row) + "\n")

    class LiteralClient:
        def query(self, sql, job_config):
            fixture = """
            WITH events AS (
                SELECT JSON_VALUE(item, '$.id') AS id,
                    JSON_VALUE(item, '$.type') AS type,
                    BOOL(item.public) AS public,
                    TIMESTAMP(STRING(item.created_at)) AS created_at,
                    STRUCT(INT64(item.repo.id) AS id) AS repo,
                    TO_JSON_STRING(item.payload) AS payload
                FROM UNNEST(JSON_QUERY_ARRAY(PARSE_JSON(@fixture))) AS item
            )
            """
            for day in ("20240101", "20240102"):
                sql = sql.replace(
                    f"`githubarchive.day.{day}`",
                    "(SELECT * FROM events WHERE "  # noqa: S608
                    "FORMAT_TIMESTAMP('%Y%m%d', "
                    f"created_at)='{day}')",
                )
            assert "githubarchive" not in sql
            job_config.query_parameters = [
                *job_config.query_parameters,
                bigquery.ScalarQueryParameter("fixture", "STRING", json.dumps(ROWS)),
            ]
            job_config.dry_run = True
            assert (
                client.query(fixture + sql, job_config=job_config).total_bytes_processed
                == 0
            )
            job_config.dry_run = False
            return client.query(fixture + sql, job_config=job_config)

    source = BigQueryArchive(LiteralClient(), maximum_bytes_billed=1)
    for pop in ("entry", "active", "repo_day", "push"):
        expected = draw(pop)
        for backend in (source, tmp_path):
            result = draw(pop, rows=backend)
            assert result["population_size"] == expected["population_size"]
            assert result["samples"] == expected["samples"]
