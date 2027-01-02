# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Entries for releases predating this file are reconstructed from the upload
dates on [PyPI](https://pypi.org/project/reporoulette/#history). What changed
in each was not recorded at the time, and inventing detail here would be
worse than saying so.

## [Unreleased]

## [0.8.0] - 2027-01-02

- Require Python 3.14 or later. Python 3.13 users can stay on 0.7.0.
- The `bigquery` extra requires google-cloud-bigquery 3.47.2 and google-auth 2.63.6 or later.

## [0.7.0] - 2026-12-11

Python 3.13 or later is required. The previous release supported Python 3.12.
Replace `sample(n_samples=10)` with `sample(method="temporal", n_samples=10)` to retain latest-push search.

### Added

- Use `BigQueryArchive` as a source for `sample_population` with a required billing ceiling and a dry-run estimate. Local and BigQuery events follow the same eligibility rules.
- Population and snapshot sampling now index keys in temporary SQLite storage and draw positions without retaining every key in Python.
- Sample distinct public IDs from a dated inventory or draw repository creations, active repositories, repository-days and pushes from recorded events. Results include the observed denominator and per-unit inclusion probability.

### Changed

- Unsupported and misspelled network filters now raise before sampling.
- Network samplers use independent random generators. Explicit HTTP timing settings now apply to both GitHub samplers.
- Unreadable GH Archive hours and failed BigQuery jobs raise exceptions. Archive and BigQuery day records use `event_at` for event time.
- BigQuery day samples count and deduplicate public repository IDs. Commit filters preserve timestamps and reject invalid dates. Unknown BigQuery populations raise an error.
- Anonymous ID requests reserve five requests by default. Latest-push search honors the requested page size up to the search result cap.

- The network shortcut requires an explicit `method`. Calls to `sample()` no longer silently select latest-push search.
- Archive sampling and its validation use repository IDs to handle renames and reused names. ID probes require public visibility.

### Fixed

- Reserve a search request for collecting results. Convert dates to UTC before selecting days and exclude the next midnight from each search.
- The `sample()` shortcut now honors constructor options such as ID bounds, temporal date ranges, and seeds across all four samplers.
- Empty temporal and day-based BigQuery samples clear `.results` without modifying previously returned lists.
- GH Archive sampling honors `date` and `hour` in UTC, even when the requested file yields no matches.
- ID sampling applies the shared owner, language, size and creation filters during collection and caps the final sample with `max_repos`.
- Temporal searches preserve language names such as C++, C# and Jupyter Notebook in both the initial count and subsequent page requests.

## [0.6.0] - 2026-07-24

## [0.5.0] - 2026-04-20

## [0.4.0] - 2025-12-27

## [0.3.0] - 2025-12-15

## [0.2.0] - 2025-11-22

## [0.1.3] - 2025-03-28

## [0.1.2] - 2025-03-28

## [0.1.1] - 2025-03-27

## [0.1.0] - 2025-03-26

[Unreleased]: https://github.com/gojiplus/reporoulette/commits/main
