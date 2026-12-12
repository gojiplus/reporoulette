Sample Function
===============

The ``sample()`` function provides a convenient unified interface to all sampling methods without needing to instantiate sampler classes directly.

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

   # Search by latest push
   results = sample(method='temporal', n_samples=20)

   # BigQuery sampling with credentials
   results = sample(
       method='bigquery',
       n_samples=100,
       credentials_path="/path/to/credentials.json",
       project_id="your-gcp-project"
   )

   # GitHub Archive sampling
   results = sample(method='archive', n_samples=50)

Return Format
-------------

All methods return a dictionary with:

- ``method``: The sampling method used
- ``params``: Caller options excluding tokens and BigQuery connection settings
- ``attempts``: Total sampling attempts made
- ``success_rate``: Percentage of successful attempts (the attempt unit varies by method)
- ``samples``: List of repository data dictionaries

.. code-block:: python

   {
       "method": "temporal",
       "params": {"start_date": "2024-01-01", ...},
       "attempts": 25,
       "success_rate": 80.0,
       "samples": [
           {"full_name": "user/repo1", "stars": 42, ...},
           {"full_name": "user/repo2", "stars": 123, ...},
           ...
       ]
   }
