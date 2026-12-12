"""Exercise the public samplers at the HTTP boundary."""

from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import pytest
from requests import Request

from reporoulette import IDSampler, TemporalSampler


def repo(name, **changes):
    return {
        "id": 1,
        "visibility": "public",
        "name": name,
        "full_name": f"alice/{name}",
        "owner": {"login": "alice"},
        "html_url": f"https://github.com/alice/{name}",
        "created_at": "2024-06-01T00:00:00Z",
        "updated_at": "2024-06-01T00:00:00Z",
        "language": "Python",
        "size": 50,
        "stargazers_count": 10,
        "forks_count": 2,
        **changes,
    }


def response(payload):
    result = Mock(status_code=200)
    result.json.return_value = payload
    return result


@pytest.mark.parametrize(
    ("filters", "rejected"),
    [
        ({"owner": "alice"}, {"owner": {"login": "bob"}, "full_name": "bob/first"}),
        ({"language": "python"}, {"language": "Go"}),
        ({"languages": ["PYTHON", "C++"]}, {"language": None}),
        ({"min_size_kb": 50}, {"size": 49}),
        ({"min_stars": 10}, {"stargazers_count": 9}),
        ({"min_forks": 2}, {"forks_count": 1}),
        ({"created_after": "2024-06-01"}, {"created_at": "2024-05-31T23:59:59Z"}),
        ({"created_before": "2024-06-01"}, {"created_at": "2024-06-01T00:00:01Z"}),
    ],
)
def test_id_rejects_before_counting_toward_target(filters, rejected):
    sampler = IDSampler(seed=1)
    replies = [response(repo("first", **rejected)), response(repo("second"))]
    with (
        patch.object(sampler, "_check_rate_limit", return_value=5000),
        patch.object(sampler, "_make_github_request", side_effect=replies),
    ):
        rows = sampler.sample(1, max_attempts=2, **filters)
    assert [r["name"] for r in rows] == ["second"]
    if "min_size_kb" in filters:
        assert rows[0]["size"] == 50
    assert sampler.attempts == sampler.success_count == 2


def test_id_cap_applies_to_whole_sample():
    sampler = IDSampler(seed=1)
    replies = [response(repo(name)) for name in ["a", "b", "c"]]
    with (
        patch.object(sampler, "_check_rate_limit", return_value=5000),
        patch.object(sampler, "_make_github_request", side_effect=replies),
    ):
        rows = sampler.sample(3, max_attempts=3, max_repos=2)
    assert len(rows) == 2
    assert sampler.results == rows


@pytest.mark.parametrize(
    ("filters", "qualifier"),
    [
        ({"language": "C++"}, "C++"),
        ({"language": "C#"}, "C#"),
        ({"languages": ["C#"]}, "C#"),
        ({"language": "Jupyter Notebook"}, '"Jupyter Notebook"'),
        ({"language": "Python"}, "Python"),
    ],
)
def test_both_temporal_requests_preserve_qualifiers(filters, qualifier):
    sampler = TemporalSampler(start_date="2024-06-01", end_date="2024-06-01")
    item = repo("match", language=qualifier.strip('"'))
    reply = response({"total_count": 120, "items": [item]})
    with (
        patch.object(sampler, "_check_rate_limit", return_value=30),
        patch.object(sampler, "_make_github_request", return_value=reply) as get,
        patch.object(sampler, "_random_date", return_value=sampler.start_date),
        patch.object(sampler._rng, "randint", return_value=2),
    ):
        rows = sampler.sample(
            1, days_to_sample=1, per_page=60, min_stars=10, min_size_kb=50, **filters
        )
    assert len(rows) == 1
    assert get.call_count == 2
    for page, call in enumerate(get.call_args_list, start=1):
        url = Request("GET", call.args[0]).prepare().url
        params = parse_qs(urlsplit(url).query)
        assert params == {
            "q": [
                "pushed:2024-06-01T00:00:00Z..2024-06-01T23:59:59Z "
                f"language:{qualifier} stars:>=10 size:>=50"
            ],
            "sort": ["updated"],
            "order": ["desc"],
            "per_page": ["60"],
            "page": [str(page)],
        }


def test_temporal_language_and_languages_are_alternatives():
    sampler = TemporalSampler(seed=7)
    items = [repo(lang, language=lang) for lang in ("C#", "Go", "Java")]
    with (
        patch.object(sampler, "_check_rate_limit", return_value=30),
        patch.object(
            sampler,
            "_make_github_request",
            return_value=response({"total_count": 3, "items": items}),
        ) as get,
    ):
        rows = sampler.sample(2, days_to_sample=1, language="C#", languages=["go"])
    assert [row["language"] for row in rows] == ["C#", "Go"]
    for call in get.call_args_list:
        assert "language:" not in parse_qs(urlsplit(call.args[0]).query)["q"][0]


def test_id_invalid_date_fails_before_any_request():
    sampler = IDSampler()
    with (
        patch.object(sampler, "_check_rate_limit", return_value=5000),
        patch.object(sampler, "_make_github_request") as get,
        pytest.raises(ValueError, match="isoformat"),
    ):
        sampler.sample(1, created_after="not-a-date", max_attempts=1, min_wait=0)
    get.assert_not_called()


def test_empty_temporal_call_replaces_results():
    sampler = TemporalSampler(start_date="2024-06-01", end_date="2024-06-01")
    match = response({"total_count": 1, "items": [repo("first")]})
    empty = response({"total_count": 0, "items": []})
    with (
        patch.object(sampler, "_check_rate_limit", return_value=30),
        patch.object(
            sampler, "_make_github_request", side_effect=[match, match, empty]
        ),
    ):
        first = sampler.sample(1, days_to_sample=1)
        assert sampler.sample(1, days_to_sample=1) == []
    assert sampler.results == []
    assert [row["name"] for row in first] == ["first"]


@pytest.mark.parametrize("visibility", ["private", "internal", None])
def test_id_requires_public_visibility(visibility):
    sampler = IDSampler(seed=1)
    replies = [
        response(repo("hidden", visibility=visibility)),
        response(repo("visible", visibility="public")),
    ]
    with (
        patch.object(sampler, "_check_rate_limit", return_value=5000),
        patch.object(sampler, "_make_github_request", side_effect=replies),
    ):
        rows = sampler.sample(1, max_attempts=2)
    assert [r["name"] for r in rows] == ["visible"]


@pytest.mark.parametrize(
    ("total", "size", "last"),
    [(1, 100, 1), (100, 100, 1), (101, 100, 2), (1000, 10, 100), (2000, 60, 17)],
)
def test_temporal_pages(total, size, last):
    sampler = TemporalSampler(start_date="2024-01-01", end_date="2024-01-01")
    reply = response({"total_count": total, "items": [repo("one")]})
    with (
        patch.object(sampler, "_check_rate_limit", return_value=30),
        patch.object(sampler, "_make_github_request", return_value=reply) as get,
        patch.object(sampler, "_random_date", return_value=sampler.start_date),
        patch.object(sampler._rng, "randint", return_value=last) as pick,
    ):
        sampler.sample(1, days_to_sample=1, per_page=size, max_attempts=1)
    pick.assert_called_once_with(1, last)
    assert parse_qs(urlsplit(get.call_args.args[0]).query)["page"] == [str(last)]


@pytest.mark.parametrize("sampler_type", [IDSampler, TemporalSampler])
def test_configured_http_policy_reaches_transport(sampler_type):
    sampler = sampler_type()
    sampler.configure_rate_limiting(min_request_interval=2, default_timeout=45)
    opts = {"days_to_sample": 1} if sampler_type is TemporalSampler else {}
    reply = response({"total_count": 0} if opts else repo("one"))
    with (
        patch.object(sampler, "_check_rate_limit", return_value=60),
        patch.object(
            sampler,
            "_attempt_request",
            return_value=reply,
        ) as get,
    ):
        sampler.sample(1, max_attempts=1, **opts)
    assert get.call_count == 1
    assert get.call_args.args[2:4] == (45, 2)


def test_temporal_rejects_dates_in_filter_bag():
    with pytest.raises(TypeError, match="TemporalSampler"):
        TemporalSampler().sample(1, start_date="2024-01-01")


@pytest.mark.parametrize("sampler_type", [IDSampler, TemporalSampler])
def test_misspelled_filter_fails_before_network(sampler_type):
    sampler = sampler_type()
    with (
        patch.object(sampler, "_check_rate_limit", return_value=0) as get,
        pytest.raises(ValueError, match="min_starz"),
    ):
        sampler.sample(1, min_starz=10)
    get.assert_not_called()


def test_search_normalizes_offsets_before_selecting_utc_days():
    instant = "2024-06-01T01:00:00+05:30"
    sampler = TemporalSampler(start_date=instant, end_date=instant)
    assert sampler.start_date.isoformat() == "2024-05-31T00:00:00+00:00"
    assert sampler.end_date.isoformat() == "2024-05-31T23:59:59.999999+00:00"


@pytest.mark.parametrize("timeout_at", [None, 1, 4])
def test_search_reserves_a_request_to_collect_rows(timeout_at):
    sampler = TemporalSampler(seed=42)
    reply = response({"total_count": 1, "items": [repo("match")]})
    responses = [TimeoutError() if i == timeout_at else reply for i in range(1, 6)]
    with (
        patch("requests.get", side_effect=responses) as get,
        patch.object(
            sampler, "_check_rate_limit", side_effect=lambda _: 10 - get.call_count
        ),
    ):
        rows = sampler.sample(n_samples=1, min_wait=0)
    assert [row["name"] for row in rows] == ["match"]
    assert get.call_count == 5
