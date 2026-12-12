"""RepoRoulette: Randomly Sample GitHub Repositories.

A Python library for randomly sampling GitHub repositories using multiple methods:
- ID-based sampling: Probes random repository IDs
- Temporal sampling: Weighted sampling based on repository activity by time period
- BigQuery sampling: Advanced querying using Google BigQuery's GitHub dataset
- GitHub Archive sampling: Event-based sampling from GitHub Archive files

Example:
    Hits the live GitHub API, so shown as a code block rather than a doctest::

        from reporoulette import sample

        results = sample(method="temporal", n_samples=10)
        print(f"Found {len(results['samples'])} repositories")
"""

import importlib.metadata
import logging
import os
from inspect import signature
from typing import Any

from .samplers.base import BaseSampler
from .samplers.bigquery_sampler import BigQuerySampler
from .samplers.gh_sampler import GHArchiveSampler
from .samplers.id_sampler import IDSampler
from .samplers.temporal_sampler import TemporalSampler

try:
    __version__ = importlib.metadata.version("reporoulette")
except importlib.metadata.PackageNotFoundError:
    # Package is not installed, running from source
    __version__ = "dev"

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


_SAMPLERS: dict[str, type[BaseSampler]] = {
    "id": IDSampler,
    "temporal": TemporalSampler,
    "archive": GHArchiveSampler,
    "bigquery": BigQuerySampler,
}


def sample(
    method: str = "temporal",
    n_samples: int = 50,
    token: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Sample repositories using the specified method.

    Args:
        method: Sampling method ('id', 'temporal', 'archive', or 'bigquery')
        n_samples: Number of repositories to sample
        token: GitHub Personal Access Token (not used for BigQuery)
        **kwargs: Options declared by the selected constructor configure the
            sampler. Remaining options go to its sample method.

    Returns:
        Dictionary with sampling results and stats

    Raises:
        ValueError: If an unknown sampling method is provided
    """
    sampler_class = _SAMPLERS.get(method.lower())
    if sampler_class is None:
        raise ValueError(f"Unknown sampling method: {method}")

    # Use each constructor as the source of truth. For example, years_back
    # configures TemporalSampler but is a sampling option for GH Archive.
    parameters = signature(sampler_class).parameters
    sampling = kwargs.copy()
    options = {key: sampling.pop(key) for key in parameters if key in sampling}
    if "token" in parameters:
        options["token"] = token if token is not None else os.getenv("GITHUB_TOKEN")
    if "credentials_path" in parameters:
        options.setdefault(
            "credentials_path", os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        )
        kwargs.pop("credentials_path", None)
        kwargs.pop("project_id", None)

    sampler = sampler_class(**options)
    results = sampler.sample(n_samples=n_samples, **sampling)

    # Return results and stats
    return {
        "method": method,
        "params": kwargs,
        "attempts": sampler.attempts,
        "success_rate": sampler.success_rate,
        "samples": results,
    }


# Export samplers
__all__ = [
    "BigQuerySampler",
    "GHArchiveSampler",
    "IDSampler",
    "TemporalSampler",
    "sample",
]
