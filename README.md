## RepoRoulette 🎲: Randomly Sample Repositories from GitHub

> Spin the wheel and see which GitHub repositories you get!

[![PyPI version](https://img.shields.io/pypi/v/reporoulette.svg)](https://pypi.org/project/reporoulette/)
[![Python](https://img.shields.io/pypi/pyversions/reporoulette.svg)](https://pypi.org/project/reporoulette/)
[![License](https://img.shields.io/pypi/l/reporoulette.svg)](https://pypi.org/project/reporoulette/)
[![Downloads](https://static.pepy.tech/badge/reporoulette)](https://pepy.tech/project/reporoulette)
[![CI](https://github.com/gojiplus/reporoulette/actions/workflows/ci.yml/badge.svg)](https://github.com/gojiplus/reporoulette/actions/workflows/ci.yml)

## 🚀 Installation

```bash
# Using pip
pip install reporoulette

# From source
git clone https://github.com/gojiplus/reporoulette.git
cd reporoulette
pip install -e .
```

## Choose what counts once

For a proportion such as the share of repositories using Python, first choose
the denominator. Each row below defines a different question.

| Question | Call | One draw represents |
|---|---|---|
| What was public when an inventory was taken? | `sample_snapshot` | One distinct public repository ID in that inventory |
| What entered the archive during a window? | `sample_population(..., population="entry")` | One ID with a recorded repository creation |
| Which projects received pushes? | `population="active"` | One ID with any public push |
| Where were projects active on more days? | `population="repo_day"` | One ID and UTC date with a push |
| Where did pushes go? | `population="push"` | One ID and push event ID |

If A has three pushes Monday and one Tuesday, while B has one Monday,
A has probability 1/2, 2/3 or 4/5 on one draw from the last three rows.
Picking a day uniformly and then a repository gives 3/4 instead.

Download one [GH Archive hour](https://data.gharchive.org/2024-01-15-12.json.gz)
into the current directory for this example.

```python
from datetime import UTC, datetime, timedelta
from pathlib import Path
from reporoulette import sample_population, sample_snapshot

start = datetime(2024, 1, 15, 12, tzinfo=UTC)
result = sample_population(
    Path("."),
    population="active",
    start=start,
    end=start + timedelta(hours=1),
    n_samples=100,
    seed=42,
)
print(result["population_size"], result["samples"][:2])

inventory = [{"id": 7, "visibility": "public"}, {"id": 8, "private": True}]
print(sample_snapshot(inventory, as_of=start, n_samples=1)["samples"])
# [{'repo_id': 7}]
```

The event window includes the start and excludes the end. Supply a directory
of hourly files or an iterable of raw GH Archive event mappings with
`public`, `type`, `repo.id`, `created_at`, event `id` and `payload`. Missing
hourly files and unreadable records raise errors. For an iterable, you are
responsible for checking coverage. An event feed can omit activity even when
all files exist. In particular, avoid interpreting absent creation events
as evidence of zero entry. The inventory timestamp records when you observed
the snapshot. Supplying an old date cannot reconstruct missing or deleted IDs.

The sample is uniform without replacement over the distinct observed keys.
For N keys and n returned rows each key has inclusion probability n/N
(undefined for an empty population). A project can appear repeatedly in
day or push samples. Keeping those repeats preserves the weighting. Current
stars or languages measured after sampling describe surviving projects today.
Report unmatched IDs separately.

SQLite indexes distinct keys in temporary storage and releases the index
when the call finishes. Python draws positions in key order, so the same
keys, seed and Python version produce the same sample even if input order
changes. Memory use depends on the returned sample, database cache and
input buffering. Allow temporary disk space for all distinct keys. Even a
one-row sample must read the full window to establish the denominator.

To check the example independently, run
`python scripts/check_population.py 2024-01-15-12.json.gz` from the repository.
It compares every key against SQLite. For this hour we observed 8,128 creation
IDs, 75,756 active IDs, 75,756 repository-days and 200,257 pushes.

**Use BigQuery for the same population**

Install `reporoulette[bigquery]` and authenticate a Google Cloud project.
The following example only estimates bytes. It reads no result rows.

```python
from datetime import UTC, datetime
from google.cloud import bigquery
from reporoulette import BigQueryArchive, sample_population

source = BigQueryArchive(bigquery.Client(), maximum_bytes_billed=500_000_000)
window = dict(
    population="active",
    start=datetime(2024, 1, 15, 12, tzinfo=UTC),
    end=datetime(2024, 1, 16, 1, tzinfo=UTC),
)
print(source.estimate_bytes(**window))
```

To run a **billable** query, use
`sample_population(source, **window, n_samples=100, seed=42)`.
The byte ceiling applies to the query. The estimate can vary by population.
For example, entry reads the payload to distinguish repository creation
from branch and tag creation. A small sample does not reduce the scan.

The adapter requests each overlapping UTC day table and streams matching
events into the same local index as the file reader. A missing table or
failed page raises an error. Large windows can hit query or transfer
limits. Equal seeds give equal draws only if the underlying keys match.
Different archive versions or ingestion gaps can change those keys.

## Network samplers

Unknown filters raise an error before a sampling request. GH Archive and
BigQuery day sampling support only `owner` and `max_repos` as post-sampling
filters. For historical eligibility use the event window above. Filtering
a capped sample can leave fewer matches than requested.

The following methods probe live services or select days. Their coverage
and probabilities differ from drawing from a fully enumerated inventory.

- **IDSampler** probes IDs with replacement in a bounded range. Anonymous probes reserve five requests by default. The upper bound may exclude newer IDs and failed lookups can affect coverage.
- **TemporalSampler** uses GitHub Search's latest indexed push, with a search cap of 1,000 results per query. Earlier activity disappears after a newer push.
- **BigQuerySampler** uses sampled archive days or a separate commits dataset. Day queries deduplicate by ID and report the selected event time as `event_at`. Failed queries raise an exception. Its `population="active"` option uses commits and has different eligibility from the public push definition above.
- **GHArchiveSampler** selects days and optionally hours, then caps repositories per day. It stops at the target and raises an error if a requested hour fails.

### 1. 🎯 ID-Based Sampling

Uses GitHub's sequential repository ID system to generate truly random samples by probing random IDs from the valid ID range. The downside of using the method is that the hit rate can be low (as many IDs are invalid, partly because the repo. is private or deleted, etc.) The sampler checks filters such as `language="Python"`, `owner`, and `min_size_kb` after each lookup. Only matches count toward the requested sample.

The function will continue to sample till either `max_attempts` or till `n_samples`. You can pass the `seed` for reproducibility.

```python
from reporoulette import IDSampler

# Initialize the sampler
sampler = IDSampler(token="your_github_token")

# Get 50 random repositories
repos = sampler.sample(n_samples=50)

# Print basic stats
print(f"Success rate: {sampler.success_rate:.2f}%")
print(f"Samples collected: {len(repos)}")
```

### 2. ⏱️ Temporal Sampling

Searches selected days by latest indexed push. Use the event window above for historical activity.

```python
from reporoulette import TemporalSampler
from datetime import datetime, timedelta

# Define a date range (last 3 months)
end_date = datetime.now()
start_date = end_date - timedelta(days=90)

# Initialize the sampler
sampler = TemporalSampler(
    token="your_github_token", start_date=start_date, end_date=end_date
)

# Get 100 random repositories
repos = sampler.sample(n_samples=100)

# Get repositories with specific characteristics
filtered_repos = sampler.sample(
    n_samples=50,
    min_stars=10,
    language="python",  # Note: single language, not list
)
```

### 3. 🔍 BigQuery Sampling

The `BigQuerySampler` leverages Google BigQuery's public GitHub dataset to sample repositories with advanced filtering capabilities.

#### Setup for BigQuery Sampler

1. **Create a Google Cloud Platform (GCP) project**:
   - Go to the [GCP Console](https://console.cloud.google.com/)
   - Create a new project

2. **Enable the BigQuery API**:
   - In your project, go to "APIs & Services" > "Library"
   - Search for "BigQuery API" and enable it

3. **Create a service account**:
   - Go to "IAM & Admin" > "Service Accounts"
   - Create a new service account
   - Grant it the "BigQuery User" role
   - Create and download a JSON key file

4. **Install required dependencies**:
   ```bash
   pip install google-cloud-bigquery google-auth
   ```

5. **Using BigQuerySampler**:

```python
from reporoulette import BigQuerySampler

# Initialize with service account credentials
sampler = BigQuerySampler(
    credentials_path="path/to/your-service-account-key.json",
    project_id="your-gcp-project-id",
    seed=42,
)

# Sample active repositories with commits in the last year
active_repos = sampler.sample(
    n_samples=50,
    population="active",
    languages=["Python", "JavaScript"],  # Optional language filter
)

# Sample repositories across random days
random_repos = sampler.sample_by_day(n_samples=50, days_to_sample=10, years_back=5)

# Get language information for sampled repositories
languages = sampler.get_languages(random_repos)

# Print results
for repo in random_repos:
    print(f"Repository: {repo['full_name']}")
    repo_languages = languages.get(repo["full_name"], [])
    if repo_languages:
        print(f"Primary language: {repo_languages[0]['language']}")
    print("---")
```

**Advantages:**
- Handles large sample sizes efficiently
- Powerful filtering and stratification options
- Not limited by GitHub API rate limits
- Access to historical data

**Limitations:**
- Could be expensive
- Requires Google Cloud Platform account and billing
- Dataset may have a slight delay (typically 24-48 hours)

### 4. GH Archive Sampler

The `GHArchiveSampler` fetches repositories by sampling events from [GitHub Archive](https://www.gharchive.org/), a project that records the public GitHub timeline.

```python
from reporoulette import GHArchiveSampler

# Initialize with optional parameters
sampler = GHArchiveSampler(seed=42)  # Set seed for reproducibility

# Sample repositories
repos = sampler.sample(
    n_samples=100,  # Number of repositories to sample
    days_to_sample=5,  # Number of random days to sample from
    repos_per_day=20,  # Repositories to sample per day
    years_back=2,  # How many years to look back
    event_types=[
        "PushEvent",
        "CreateEvent",
        "PullRequestEvent",
    ],  # Event types to consider
)

# Access results
for repo in repos:
    print(f"Repository: {repo['full_name']}")
    print(f"Event Type: {repo['event_type']}")
    print(f"Sampled From: {repo['sampled_from']}")
    print("---")
```


## 📊 Example Use Cases

- **Academic Research**: Study coding practices across different languages and communities
- **Learning Resources**: Discover diverse code examples for education
- **Data Science**: Build datasets for machine learning models about code patterns
- **Trend Analysis**: Identify emerging technologies and practices
- **Security Research**: Find vulnerability patterns across repository types

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🔗 Related Projects

- [GitHub Archive](https://www.githubarchive.org/) - Archive of public GitHub timeline
- [PyGithub](https://github.com/PyGithub/PyGithub) - Python library for the GitHub API

---

Built with ❤️ by Gojiplus
