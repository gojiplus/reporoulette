import gzip
import io
import json
import re
import unittest
from datetime import date, datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from reporoulette.samplers.gh_sampler import GHArchiveSampler


def make_event(repo_name, event_type="CreateEvent", ref_type="repository"):
    event = {
        "type": event_type,
        "public": True,
        "repo": {
            "id": int.from_bytes(repo_name.encode()),
            "name": repo_name,
            "url": f"https://github.com/{repo_name}",
        },
        "created_at": "2023-01-01T12:00:00Z",
    }
    if event_type == "CreateEvent":
        event["payload"] = {"ref_type": ref_type}
    return event


def archive_response(events):
    """Build a mock archive download with a fresh gzip stream."""
    gz_content = io.BytesIO()
    with gzip.GzipFile(fileobj=gz_content, mode="w") as f:
        for event in events:
            f.write((json.dumps(event) + "\n").encode("utf-8"))
    gz_content.seek(0)

    response = MagicMock()
    response.status_code = 200
    response.raw = gz_content
    return response


class TestGHArchiveSampler(unittest.TestCase):
    def setUp(self):
        self.sampler = GHArchiveSampler(seed=42)
        self.sampler.logger = MagicMock()

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_exact_window_never_falls_back_to_other_hours(self, get):
        get.return_value.status_code = 404
        with pytest.raises(OSError, match="HTTP 404"):
            self.sampler.sample(date=date(2024, 1, 15), hour=12)
        get.assert_called_once_with(
            "https://data.gharchive.org/2024-01-15-12.json.gz", stream=True, timeout=30
        )

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_fixed_day(self, get):
        get.side_effect = lambda *a, **kw: archive_response([])
        self.sampler.sample(date=date(2024, 1, 15))
        self.assertEqual(
            [call.args[0] for call in get.call_args_list],
            [f"https://data.gharchive.org/2024-01-15-{h}.json.gz" for h in range(24)],
        )

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_midnight_utc(self, get):
        get.return_value = archive_response([make_event("alice/demo")])
        local = datetime(2024, 1, 16, 1, tzinfo=timezone(timedelta(hours=2)))
        rows = self.sampler.sample(date=local, hour=0)
        self.assertEqual(rows[0]["full_name"], "alice/demo")
        get.assert_called_once_with(
            "https://data.gharchive.org/2024-01-15-0.json.gz", stream=True, timeout=30
        )

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_fixed_hour_on_random_days(self, get):
        get.side_effect = lambda *a, **kw: archive_response([])
        self.sampler.sample(1, days_to_sample=2, hour=23)
        self.assertEqual(get.call_count, 2)
        for call in get.call_args_list:
            self.assertTrue(call.args[0].endswith("-23.json.gz"))

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_invalid_window(self, get):
        for hour in (-1, 24, 1.5, True):
            with self.subTest(hour=hour), pytest.raises(ValueError, match="hour"):
                self.sampler.sample(hour=hour)
        with pytest.raises(ValueError, match="hour"):
            self.sampler.sample(hour=0, hours_per_day=3)
        get.assert_not_called()

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_gh_sampler_basic(self, mock_get):
        events = [
            make_event("owner1/repo1", "PushEvent"),
            make_event("owner2/repo2", "CreateEvent"),
            make_event("owner3/repo3", "PullRequestEvent"),
            make_event("owner4/repo4", "IssuesEvent"),
        ]
        mock_get.side_effect = lambda *a, **kw: archive_response(events)

        result = self.sampler.gh_sampler(
            n_samples=3,
            days_to_sample=1,
            repos_per_day=3,
            years_back=1,
            event_types=["PushEvent", "CreateEvent", "PullRequestEvent"],
        )

        # IssuesEvent is not in event_types, so only 3 repos qualify
        self.assertEqual(len(result), 3)
        self.assertEqual(
            sorted(r["full_name"] for r in result),
            ["owner1/repo1", "owner2/repo2", "owner3/repo3"],
        )
        self.assertEqual(self.sampler.attempts, 1)
        self.assertEqual(self.sampler.success_count, 1)
        self.assertEqual(self.sampler.results, result)

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_default_create_event_requires_repository_ref(self, mock_get):
        events = [
            make_event("owner1/created", "CreateEvent", ref_type="repository"),
            make_event("owner2/branch-only", "CreateEvent", ref_type="branch"),
            make_event("owner3/pushed", "PushEvent"),
        ]
        mock_get.side_effect = lambda *a, **kw: archive_response(events)

        result = self.sampler.gh_sampler(
            n_samples=5, days_to_sample=1, repos_per_day=5, years_back=1
        )

        # Default event_types=["CreateEvent"] keeps only repository creations
        self.assertEqual([r["full_name"] for r in result], ["owner1/created"])

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_sample_method_delegates_to_gh_sampler(self, mock_get):
        events = [
            make_event("owner1/repo1"),
            make_event("owner2/repo2"),
        ]
        mock_get.side_effect = lambda *a, **kw: archive_response(events)

        result = self.sampler.sample(
            n_samples=1, days_to_sample=1, repos_per_day=2, years_back=1
        )

        self.assertEqual(len(result), 1)
        self.assertIn(result[0]["full_name"], ["owner1/repo1", "owner2/repo2"])

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_early_break_attempt_accounting(self, mock_get):
        # Regression: attempts used to be set to the planned days_to_sample
        # even when the target was reached after the first day.
        events = [make_event(f"owner{i}/repo{i}") for i in range(5)]
        mock_get.side_effect = lambda *a, **kw: archive_response(events)

        result = self.sampler.gh_sampler(
            n_samples=3, days_to_sample=3, repos_per_day=5, years_back=1
        )

        self.assertEqual(len(result), 3)
        self.assertEqual(self.sampler.attempts, 1)
        self.assertEqual(self.sampler.success_count, 1)

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_uses_hourly_archive_urls(self, mock_get):
        # Regression: GH Archive only publishes hourly files
        # ({date}-{hour}.json.gz); the daily URL the sampler previously used
        # does not exist, so every real download 404ed.
        urls = []

        def record(url, *args, **kwargs):
            urls.append(url)
            return archive_response([make_event("owner1/repo1")])

        mock_get.side_effect = record

        self.sampler.gh_sampler(
            n_samples=1, days_to_sample=1, repos_per_day=1, years_back=1
        )

        self.assertEqual(len(urls), 24)
        hours = [int(re.search(r"-(\d+)\.json\.gz$", u).group(1)) for u in urls]
        self.assertEqual(hours, list(range(24)))

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_hours_per_day_limits_downloads(self, mock_get):
        urls = []

        def record(url, *args, **kwargs):
            urls.append(url)
            return archive_response([make_event("owner1/repo1")])

        mock_get.side_effect = record

        self.sampler.gh_sampler(
            n_samples=1,
            days_to_sample=1,
            repos_per_day=1,
            years_back=1,
            hours_per_day=3,
        )

        self.assertEqual(len(urls), 3)
        hours = [int(re.search(r"-(\d+)\.json\.gz$", u).group(1)) for u in urls]
        self.assertEqual(len(set(hours)), 3)
        self.assertTrue(all(0 <= h <= 23 for h in hours))

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_failed_download_counts_attempt_not_success(self, mock_get):
        mock_get.return_value.status_code = 404
        with pytest.raises(OSError, match="HTTP 404"):
            self.sampler.sample(10, days_to_sample=2)
        self.assertEqual(mock_get.call_count, 1)
        self.assertEqual(self.sampler.attempts, 1)
        self.assertEqual(self.sampler.success_count, 0)

    @patch("reporoulette.samplers.gh_sampler.requests.get")
    def test_gh_sampler_error_handling(self, mock_get):
        mock_get.side_effect = TimeoutError("Mock network error")
        with pytest.raises(OSError, match="Mock network error"):
            self.sampler.sample(2, days_to_sample=1)
        self.assertEqual(self.sampler.attempts, 1)
        self.assertEqual(self.sampler.success_count, 0)
        self.assertEqual(self.sampler.results, [])


if __name__ == "__main__":
    unittest.main()


def test_identity_survives_rename_and_name_reuse():
    events = [make_event(name) for name in ("a/old", "a/new", "a/old")]
    for row, repo_id in zip(events, [1, 1, 2], strict=True):
        row["repo"]["id"] = repo_id
    with patch("requests.get", return_value=archive_response(events)):
        rows = GHArchiveSampler().sample(3, date=date(2024, 1, 15), hour=0)
    assert sorted(row["id"] for row in rows) == [1, 2]
    assert [row["full_name"] for row in rows] == ["a/old", "a/old"]


def test_last_missing_hour_rejects_entire_day():
    sampler = GHArchiveSampler()
    sampler.results = [{"id": 42}]
    replies = [archive_response([make_event("alice/one")]) for _ in range(23)]
    replies.append(MagicMock(status_code=404))
    with (
        patch("requests.get", side_effect=replies) as get,
        pytest.raises(OSError, match="2024-01-15-23"),
    ):
        sampler.sample(1, date=date(2024, 1, 15))
    assert get.call_count == 24
    assert sampler.results == []
    assert sampler.success_count == 0
    for response in replies:
        response.close.assert_called_once()


def test_corrupt_hour_rejects_partial_rows():
    reply = archive_response([make_event("alice/one")])
    reply.raw = io.BytesIO(reply.raw.getvalue()[:-5])
    with (
        patch("requests.get", return_value=reply),
        pytest.raises(OSError, match="2024-01-15-0"),
    ):
        GHArchiveSampler().sample(1, date=date(2024, 1, 15), hour=0)


def test_event_time_cannot_be_used_as_repository_creation_date():
    with (
        patch("requests.get", return_value=archive_response([])) as get,
        pytest.raises(ValueError, match="created_after"),
    ):
        GHArchiveSampler().sample(
            1, date=date(2024, 1, 15), hour=0, created_after="2020-01-01"
        )
    get.assert_not_called()
