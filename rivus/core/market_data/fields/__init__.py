"""Leaf field metadata shared by the app, the engine, and the catalog.

Pure enums and constants — no imports beyond the stdlib, so both ``rivus`` and
``rivus.core`` can depend on this without a cycle.
"""

__path__ = __import__("pkgutil").extend_path(__path__, __name__)
