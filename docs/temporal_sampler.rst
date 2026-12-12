Temporal Sampler
================

GitHub Search matches the latest indexed push. For all recorded public pushes in a historical window, use :func:`reporoulette.sample_population`.

.. autoclass:: reporoulette.TemporalSampler
   :members:
   :undoc-members:
   :show-inheritance:

Advantages
----------

- Can filter repositories during sampling
- Customizable date ranges

Disadvantages
-------------

- Later pushes remove projects from earlier search windows
- Limited by GitHub API rate limits
- Requires careful parameter tuning

Usage Example
-------------

.. code-block:: python

   from reporoulette import TemporalSampler
   from datetime import datetime, timedelta

   # Direct usage
   sampler = TemporalSampler(
       token="your_github_token",
       start_date=datetime.now() - timedelta(days=365),
       end_date=datetime.now()
   )

   repos = sampler.sample(n_samples=10)

   # Using convenience function
   from reporoulette import sample
   results = sample(method='temporal', n_samples=10)
