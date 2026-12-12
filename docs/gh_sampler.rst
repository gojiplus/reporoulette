GitHub Archive Sampler
======================

The GitHub Archive sampler fetches repositories by sampling events from GitHub Archive, which records the public GitHub timeline.

.. autoclass:: reporoulette.GHArchiveSampler
   :members:
   :undoc-members:
   :show-inheritance:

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

   from datetime import datetime

   from reporoulette import GHArchiveSampler

   sampler = GHArchiveSampler(seed=42)
   repos = sampler.sample(n_samples=10, date=datetime(2024, 1, 15), hour=12)
