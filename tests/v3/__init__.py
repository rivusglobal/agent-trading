"""Anchors every ``tests/v3`` subpackage under the ``tests`` package.

Load-bearing, not incidental: without it each subdirectory holding an
``__init__.py`` is an orphan package that pytest anchors at ``tests/v3``, so its
basename becomes a *top-level* module name — ``tests/v3/scripts`` resolved to
``scripts`` and raced the real top-level ``scripts`` package for
``sys.modules["scripts"]``. Guarded
by ``tests/test_collection_closure.py``.
"""
