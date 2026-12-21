# RepoRoulette: random samples of public GitHub repositories and activity

[![PyPI](https://img.shields.io/pypi/v/reporoulette.svg)](https://pypi.org/project/reporoulette/)
[![Python](https://img.shields.io/pypi/pyversions/reporoulette.svg)](https://pypi.org/project/reporoulette/)
[![CI](https://github.com/gojiplus/reporoulette/actions/workflows/ci.yml/badge.svg)](https://github.com/gojiplus/reporoulette/actions/workflows/ci.yml)

RepoRoulette draws random samples of public GitHub repositories and activity.
Use a repository inventory to study what existed at a point in time.
Use [GH Archive](https://www.gharchive.org/) events to study what happened
during a period.

Suppose project A received three pushes on Monday and one on Tuesday.
Project B received one on Monday. **How likely is a single draw to select A?**

| What gets one chance? | A | B | Chance of drawing A | `population` |
|---|---:|---:|---:|---|
| Each repository with a push | 1 | 1 | 1/2 | `"active"` |
| Each repository on each UTC day it received a push | 2 | 1 | 2/3 | `"repo_day"` |
| Each push event | 4 | 1 | 4/5 | `"push"` |

If you're estimating the fraction of active repositories that use Python,
choose `"active"`. If you're estimating the fraction of pushes that went
to Python repositories, choose `"push"` and keep repeated repository IDs.

## Install

Use Python 3.13 or later. If you use 0.6, see **Upgrading from 0.6** below.

```bash
python -m pip install reporoulette
```

## Try it offline

The inventory below contains two distinct public repositories. ID 7 appears
twice and ID 9 is private. Drawing one repository gives each eligible ID a
50% chance of inclusion.

```pycon
>>> from datetime import UTC, datetime
>>> from reporoulette import sample_snapshot
>>> inventory = [
...     {"id": 7, "visibility": "public"},
...     {"id": 7, "visibility": "public"},
...     {"id": 8, "visibility": "public"},
...     {"id": 9, "visibility": "private"},
... ]
>>> result = sample_snapshot(
...     inventory, as_of=datetime(2024, 1, 15, tzinfo=UTC), n_samples=1, seed=42
... )
>>> result["samples"]
[{'repo_id': 7}]
>>> result["population_size"], result["inclusion_probability"]
(2, 0.5)

```

Supply the inventory you actually observed at `as_of`. An old date alone
cannot recover repositories that have since disappeared.

## Sample a historical window

Download [one hour of GH Archive](https://data.gharchive.org/2024-01-15-12.json.gz)
into the current directory. Keep its filename, `2024-01-15-12.json.gz`.
The following call samples 100 distinct repositories that received a public
push between noon and 1 p.m. UTC on January 15, 2024.

```python
from datetime import UTC, datetime, timedelta
from pathlib import Path

from reporoulette import sample_population

start = datetime(2024, 1, 15, 12, tzinfo=UTC)
result = sample_population(
    Path("."),
    population="active",
    start=start,
    end=start + timedelta(hours=1),
    n_samples=100,
    seed=42,
)
print(result["population_size"], len(result["samples"]))
# 75756 100
```

Use `population="entry"` to sample repository creations. This excludes branch
and tag creations. A gap in recorded creation events can look like zero entry.
Check coverage before comparing periods.

You can also supply an iterable of raw event mappings. Each eligible record
needs `type`, `public`, `created_at` and a nested `repo` with a numeric `id`.
Push sampling also needs the event `id`. Entry sampling needs `payload.ref_type`.

### Interpret the result

- **Window.** The start is included and the end is excluded. Use timezone-aware
  timestamps. RepoRoulette groups days in UTC.
- **Coverage.** The denominator counts distinct eligible keys in the data you
  supplied. Missing hourly files raise an error. A complete set of files can
  still omit events. For an iterable, check coverage yourself.
- **Probability.** Sampling is uniform without replacement. If the observed
  population has N keys and the call returns n rows, each key has probability
  n/N of inclusion. An oversized request returns every key. An empty population
  returns an empty list and `None` for the probability.
- **Identity.** Names change and can be reused. Join on `repo_id`. Record when
  you measured stars or language, and report IDs you could no longer look up.
- **Resources.** SQLite stores distinct keys in a temporary index. Allow disk
  space for all keys, even for a small draw. The same keys, seed and Python
  version give the same sample regardless of input order.

## Read the same events from BigQuery

Install `python -m pip install "reporoulette[bigquery]"` and configure
[Google Cloud credentials](https://cloud.google.com/docs/authentication/provide-credentials-adc).
This example estimates bytes without reading result rows.

```python
from datetime import UTC, datetime

from google.cloud import bigquery

from reporoulette import BigQueryArchive

source = BigQueryArchive(bigquery.Client(), maximum_bytes_billed=500_000_000)
window = dict(
    population="active",
    start=datetime(2024, 1, 15, 12, tzinfo=UTC),
    end=datetime(2024, 1, 16, 1, tzinfo=UTC),
)
print(source.estimate_bytes(**window))
```

To run a **billable query**, call
`sample_population(source, **window, n_samples=100, seed=42)` after importing
`sample_population`. BigQuery applies the byte ceiling to the query.
RepoRoulette reads every overlapping day table and streams matching rows
into the same local index as the file reader. Smaller draws do not reduce
the scan. Entry queries read the event payload and can cost considerably more.

## Sample directly from a service

Use the network shortcut when you need live metadata or want to probe a
subset of days. This example tries up to 100 IDs. IDs can repeat and
fewer than ten may qualify.

```python
from reporoulette import sample

result = sample(method="id", n_samples=10, max_attempts=100)
print(len(result["samples"]))
```

| Method | What it samples | Main limitation |
|---|---|---|
| `id` | Public repositories found by random ID probes | The ID bounds and failed lookups limit coverage. |
| `temporal` | Repositories by latest push indexed by GitHub Search | A newer push removes a repository from an older window. Search exposes at most 1,000 results per query. |
| `archive` | Events on selected days or hours | A per-day cap changes selection probabilities. |
| `bigquery` | Selected archive days or the public commits dataset | Its `active` option uses commit times. Use `sample_population` for recorded pushes. |

Temporal search counts matches on randomly selected UTC days, then fetches
whole pages. The search quota can limit how many days it checks. A page
can put the result over the requested size.

## Upgrading from 0.6

- Use Python 3.13 or later. Replace `sample(n_samples=10)` with
  `sample(method="temporal", n_samples=10)` to keep latest-push search.
- Read `event_at` in archive and BigQuery day results. The timestamp describes
  the event. It may be years after the repository was created.
- Remove unsupported filters. Archive and BigQuery day results support
  `owner` and `max_repos` as post-sampling filters. Unknown options raise.
- Handle failed queries and missing archive hours as exceptions. A successful
  call can return zero matches.
- Expect some seeded results to change. Bounds, filters and dates now apply
  consistently through the shortcut. Samplers have independent random state
  and archive sampling deduplicates by repository ID.

[Documentation](https://gojiplus.github.io/reporoulette/) ·
[Source](https://github.com/gojiplus/reporoulette) ·
[MIT license](https://github.com/gojiplus/reporoulette/blob/main/LICENSE)
