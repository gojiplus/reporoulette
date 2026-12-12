Sample Function
===============

Choose a network sampler with ``method``. For a known population size and
inclusion probability, use :func:`reporoulette.sample_population` or
:func:`reporoulette.sample_snapshot`.

.. autofunction:: reporoulette.sample

Usage Examples
--------------

The shortcut passes options declared by the selected sampler's constructor
to that constructor, then sends the remaining options to its sampling method.
For example, ``min_id``, ``max_id``, and ``seed`` configure the ID sampler.
``max_attempts`` limits the number of draws and ``min_stars`` filters matches.

.. code-block:: python

   from reporoulette import sample

   # ID-based sampling
   results = sample(
       method="id", n_samples=10, min_id=100000, max_id=200000,
       seed=42, max_attempts=200, min_stars=1
   )

Return Format
-------------

All methods return a dictionary with:

- ``method``: The sampling method used
- ``params``: Caller options excluding tokens and BigQuery connection settings
- ``attempts``: Total sampling attempts made
- ``success_rate``: Percentage of successful attempts (the attempt unit varies by method)
- ``samples``: List of repository data dictionaries
