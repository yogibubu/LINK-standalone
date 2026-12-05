"""Lazy aliases to canonical typed APIs; no scientific or geometry implementation."""

from importlib import import_module
from importlib.resources import files
import json

_PROFILE = json.loads(files(__package__).joinpath("profile.json").read_text())
__all__ = tuple(_PROFILE["canonical_exports"])


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module, symbol = _PROFILE["canonical_exports"][name].split(":")
    value = getattr(import_module(module), symbol)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
