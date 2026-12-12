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
