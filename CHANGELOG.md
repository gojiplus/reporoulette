# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Entries for releases predating this file are reconstructed from the upload
dates on [PyPI](https://pypi.org/project/reporoulette/#history). What changed
in each was not recorded at the time, and inventing detail here would be
worse than saying so.

## [Unreleased]

### Fixed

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
