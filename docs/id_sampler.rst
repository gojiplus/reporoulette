ID Sampler
==========

Each attempt draws an integer uniformly between ``min_id`` and ``max_id``,
including both endpoints. The same ID can be drawn twice. Only confirmed
public repositories qualify. Deleted IDs and failed lookups consume attempts.

.. autoclass:: reporoulette.IDSampler
   :members:
   :undoc-members:
   :show-inheritance:

Filters
-------

Only matching repositories count toward ``n_samples``. The sampler stops at
``max_attempts`` even if too few repositories match. The success rate measures
successful HTTP lookups, including repositories rejected by the filters.

Use ``owner`` for an exact login, ``language`` or ``languages`` for a
case-insensitive match, and ``min_stars``, ``min_forks`` or ``min_size_kb``
for inclusive thresholds. The creation bounds ``created_after`` and
``created_before`` include their endpoints. A date without a time means
midnight UTC. The optional ``max_repos`` cap applies after collection.

Usage Example
-------------

.. code-block:: python

   from reporoulette import IDSampler

   sampler = IDSampler(seed=42)
   repos = sampler.sample(n_samples=10, language="Python", max_attempts=40)
