Temporal Sampler
================

GitHub Search matches the latest indexed push. For all recorded public pushes in a historical window, use :func:`reporoulette.sample_population`.

.. autoclass:: reporoulette.TemporalSampler
   :members:
   :undoc-members:
   :show-inheritance:

If a project received pushes in May and June, a search in July for its
latest push in May misses it. GitHub also limits each query to 1,000
accessible results.

Dates select whole UTC days. For example, June 1 at 01:00 in India falls on
May 31 UTC. The sampler budgets one search for fetching results after
counting matches. A low search quota can reduce the number of days counted.

.. code-block:: python

   from reporoulette import sample

   result = sample(method="temporal", n_samples=5, language="C++")
