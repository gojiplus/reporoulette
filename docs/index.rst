.. reporoulette documentation master file, created by
   sphinx-quickstart on Wed Mar 26 20:52:45 2025.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

RepoRoulette: Randomly Sample GitHub Repositories
==================================================

.. automodule:: reporoulette

Choose what counts once
-----------------------

.. include:: ../README.md
   :parser: myst_parser.sphinx_
   :start-after: ## Choose what counts once
   :end-before: ## Network samplers

.. autofunction:: reporoulette.sample_population

.. autofunction:: reporoulette.sample_snapshot

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   sample_function
   id_sampler
   temporal_sampler
   bigquery_sampler
   gh_sampler
   validation

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
