"""ARIES generic vibronic spectroscopy engine.

Lean public entry point with lazy canonical exports.
"""

from importlib import import_module

__version__ = "2.0.0"

_CANONICAL_EXPORTS = {
    "CalculationBundle": "spectroscopy:CalculationBundle",
    "PathwaySpec": "spectroscopy:PathwaySpec",
    "AcquisitionSpec": "spectroscopy:AcquisitionSpec",
    "Request": "spectroscopy:Request",
    "AxisRequest": "spectroscopy:AxisRequest",
    "Field": "spectroscopy:Field",
    "Detector": "spectroscopy:Detector",
    "Experiment": "spectroscopy:Experiment",
    "PreparedCalculation": "spectroscopy:PreparedCalculation",
    "parse_pathway": "spectroscopy:parse_pathway",
    "parse_acquisition": "spectroscopy:parse_acquisition",
    "prepare": "spectroscopy:prepare",
    "execute": "spectroscopy:execute",
}

__all__ = tuple(_CANONICAL_EXPORTS)


def __getattr__(name):
    if name not in _CANONICAL_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _CANONICAL_EXPORTS[name].split(":", 1)
    value = getattr(import_module(f".{module_name}", __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
