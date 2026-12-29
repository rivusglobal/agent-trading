"""Write-through recording sinks.

Engine memory is O(working set), never O(bars elapsed). Anything that must
persist per bar goes to a sink here, not to a list on the engine.
"""
