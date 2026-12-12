"""Check configuration at the public sample() boundary."""

import os
from unittest.mock import Mock, patch

import pytest

import reporoulette
from reporoulette import (
    BigQuerySampler,
    GHArchiveSampler,
    IDSampler,
    TemporalSampler,
    sample,
)


def test_id_draw_uses_requested_bounds():
    with (
        patch.object(IDSampler, "_check_rate_limit", return_value=5000),
        patch.object(
            IDSampler, "_make_github_request", return_value=Mock(status_code=404)
        ) as request,
    ):
        result = sample(
            method="ID", min_id=7, max_id=7, n_samples=1, max_attempts=1, seed=2
        )
    assert request.call_args.args[0].endswith("/repositories/7")
    assert result["params"] == {"min_id": 7, "max_id": 7, "max_attempts": 1, "seed": 2}


def test_temporal_dates_and_filters(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "env-token")
    with patch.object(TemporalSampler, "sample", autospec=True, return_value=[]) as run:
        result = sample(
            method="temporal",
            start_date="2020-01-01",
            end_date="2020-02-02",
            rate_limit_safety=17,
            language="Go",
        )
    sampler = run.call_args.args[0]
    assert sampler.start_date.date().isoformat() == "2020-01-01"
    assert sampler.end_date.date().isoformat() == "2020-02-02"
    assert sampler.rate_limit_safety == 17
    assert sampler.token == os.environ["GITHUB_TOKEN"]
    assert run.call_args.kwargs == {"n_samples": 50, "language": "Go"}
    assert "token" not in result["params"]


def test_archive_seed_and_sampling_options():
    with patch.object(
        GHArchiveSampler, "sample", autospec=True, return_value=[]
    ) as run:
        sample(method="archive", seed=0, years_back=2, hour=0)
    assert run.call_args.args[0]._seed == 0
    assert run.call_args.kwargs == {"n_samples": 50, "years_back": 2, "hour": 0}


def test_bigquery_configuration(monkeypatch):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "test.json")
    monkeypatch.setattr(
        "reporoulette.samplers.bigquery_sampler.BIGQUERY_AVAILABLE", True
    )
    with (
        patch.object(BigQuerySampler, "_init_client"),
        patch.object(BigQuerySampler, "sample", autospec=True, return_value=[]) as run,
    ):
        result = sample(method="bigquery", project_id="demo", seed=8, years_back=1)
    sampler = run.call_args.args[0]
    assert sampler._seed == 8
    assert sampler.credentials_path == "test.json"
    assert sampler.project_id == "demo"
    assert result["params"] == {"seed": 8, "years_back": 1}
    assert run.call_args.kwargs == {"n_samples": 50, "years_back": 1}


def test_unknown_method():
    with pytest.raises(ValueError, match="Unknown sampling method"):
        sample(method="unknown")


def test_new_constructor_option_needs_no_dispatch_change(monkeypatch):
    class ExtendedSampler(IDSampler):
        def __init__(self, *, region):
            super().__init__()
            self.region = region

    monkeypatch.setitem(reporoulette._SAMPLERS, "id", ExtendedSampler)
    with patch.object(ExtendedSampler, "sample", autospec=True, return_value=[]) as run:
        sample(method="id", region="west", min_stars=10)
    assert run.call_args.args[0].region == "west"
    assert run.call_args.kwargs == {"n_samples": 50, "min_stars": 10}


def test_network_method_requires_explicit_choice():
    with pytest.raises(TypeError, match="method"):
        sample(n_samples=1)


def test_sampler_state_is_local():
    import random

    before = random.getstate()
    first = IDSampler(seed=83, min_id=1, max_id=1_300_000_000)
    GHArchiveSampler(seed=77)
    TemporalSampler(seed=32)
    with (
        patch.object(first, "_check_rate_limit", return_value=5000),
        patch.object(
            first, "_make_github_request", return_value=Mock(status_code=404)
        ) as get,
    ):
        first.sample(1, max_attempts=1)
    expected = 1065487253  # First draw for seed 83 in this range.
    assert get.call_args.args[0].endswith(f"/repositories/{expected}")
    assert random.getstate() == before
