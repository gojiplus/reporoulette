BigQuery Sampler
================

For an explicit public event population, pass :class:`reporoulette.BigQueryArchive`
to :func:`reporoulette.sample_population`. Call ``estimate_bytes`` first to
review the scan before submitting a billable query.

.. autoclass:: reporoulette.BigQueryArchive
   :members: estimate_bytes

Day and commit sampling
-----------------------

Use selected days to limit the number of archive tables scanned.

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
