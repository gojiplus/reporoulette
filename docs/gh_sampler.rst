GitHub Archive Sampler
======================

The GitHub Archive sampler fetches repositories by sampling events from GitHub Archive, which records the public GitHub timeline.

.. autoclass:: reporoulette.GHArchiveSampler
   :members:
   :undoc-members:
   :show-inheritance:

Advantages
----------

- Free to use (no API tokens required)
- Access to event-based data
- Can sample based on specific event types

Disadvantages
-------------

- Limited to repositories with recent activity
- May be slower due to processing compressed archives
- Less control over sampling criteria

Usage Example
-------------

GH Archive publishes one file per UTC hour. The example requests only
``2024-01-15-12.json.gz``. If fewer than ten repositories qualify, the
sampler returns fewer results. It never expands the requested window.

With only ``date``, the sampler reads all 24 hours of that day by default.
With only ``hour``, it reads that UTC hour on each randomly selected day.
Use ``hours_per_day`` for random hours instead of a fixed ``hour``.
A missing, corrupt or unreadable selected archive raises ``OSError`` with
the failing URL. A readable hour without matches contributes no rows.
``event_at`` records the event time, which can be years after repository creation.
The per-day cap (``repos_per_day``, default 20) still applies.

.. code-block:: python

   from reporoulette import GHArchiveSampler
   from datetime import datetime

   # Direct usage
   sampler = GHArchiveSampler()
   repos = sampler.sample(
       n_samples=10,
       date=datetime(2024, 1, 15),
       hour=12
   )

   # Using convenience function
   from reporoulette import sample
   results = sample(method="archive", n_samples=10, date=datetime(2024, 1, 15), hour=12)
