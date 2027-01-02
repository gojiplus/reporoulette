"""Draw public repository samples with explicit populations.

Use sample_snapshot for a dated inventory and sample_population for archived
events. The sample shortcut selects a network sampler by method.
"""

import importlib.metadata
import os
from inspect import signature
from typing import TYPE_CHECKING, Any

from .samplers.archive import BigQueryArchive
from .samplers.bigquery_sampler import BigQuerySampler
from .samplers.gh_sampler import GHArchiveSampler
from .samplers.id_sampler import IDSampler
from .samplers.populations import sample_population, sample_snapshot
from .samplers.temporal_sampler import TemporalSampler

if TYPE_CHECKING:
    from .samplers.base import BaseSampler

try:
    __version__ = importlib.metadata.version("reporoulette")
except importlib.metadata.PackageNotFoundError:
    # Package is not installed, running from source
    __version__ = "dev"

_SAMPLERS: dict[str, type[BaseSampler]] = {
    "id": IDSampler,
    "temporal": TemporalSampler,
    "archive": GHArchiveSampler,
    "bigquery": BigQuerySampler,
}


def sample(
    method: str,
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
    "BigQueryArchive",
    "BigQuerySampler",
    "GHArchiveSampler",
    "IDSampler",
    "TemporalSampler",
    "sample",
    "sample_population",
    "sample_snapshot",
]
