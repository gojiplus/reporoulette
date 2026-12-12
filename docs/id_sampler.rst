ID Sampler
==========

The ID-based sampler uses GitHub's sequential repository ID system to generate truly random samples by probing random IDs from the valid ID range.

.. autoclass:: reporoulette.IDSampler
   :members:
   :undoc-members:
   :show-inheritance:

Advantages
----------

- Uniform ID probes with replacement within the specified bounds
- Simple and straightforward approach
- Only confirmed public repositories qualify

Disadvantages
-------------

- Low hit rate due to many invalid IDs (private/deleted repos)
- Each ID needs a GitHub lookup before its repository can be filtered
- Limited by GitHub API rate limits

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

   # Direct usage
   sampler = IDSampler(token="your_github_token")
   repos = sampler.sample(n_samples=10, language="python", min_size_kb=50)

   # Using convenience function
   from reporoulette import sample
   results = sample(method='id', n_samples=10)
