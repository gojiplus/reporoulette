BigQuery Sampler
================

For an explicit public event population, pass :class:`reporoulette.BigQueryArchive`
to :func:`reporoulette.sample_population`. Call ``estimate_bytes`` first to
review the scan before submitting a billable query.

.. autoclass:: reporoulette.BigQueryArchive
   :members: estimate_bytes

Day and commit sampling
-----------------------

The BigQuery sampler leverages Google BigQuery's public GitHub dataset to sample repositories with advanced filtering capabilities.

Day sampling counts distinct public repository IDs with usable names.
The earliest selected event supplies the name, event type and ``event_at``.
When an ID appears on multiple selected days it appears at most once in
the final sample. Daily caps still affect selection probabilities.

Query failures propagate to the caller. A successful query with zero rows
counts as a successful request. The ``active`` method selects by commit
timestamps and preserves sub-day bounds. Naive bounds are interpreted in UTC.

.. autoclass:: reporoulette.BigQuerySampler
   :members:
   :undoc-members:
   :show-inheritance:

Advantages
----------

- Handles large sample sizes efficiently
- Powerful filtering and stratification options
- Not limited by GitHub API rate limits
- Access to historical data and metadata

Disadvantages
-------------

- Requires Google Cloud Platform account
- Can be expensive for large queries
- Dataset may have slight delays (24-48 hours)

Usage Example
-------------

.. code-block:: python

   from reporoulette import BigQuerySampler

   # Direct usage
   sampler = BigQuerySampler(
       credentials_path="/path/to/credentials.json",
       project_id="your-gcp-project"
   )
   repos = sampler.sample(n_samples=100)

   # Using convenience function
   from reporoulette import sample
   results = sample(
       method='bigquery',
       n_samples=100,
       credentials_path="/path/to/credentials.json",
       project_id="your-gcp-project"
   )
