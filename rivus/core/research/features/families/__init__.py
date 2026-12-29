"""Built-in feature family implementations."""

__path__ = __import__("pkgutil").extend_path(__path__, __name__)

# Deliberately imports nothing: consumers import a family module directly, or resolve it through
# the alpha-research ``alpha_family_module`` dotted-path contract.
