"""Simulation package for dispatch operations."""

from __future__ import annotations

from typing import Any

__all__ = ["DispatchSimulation"]


def __getattr__(name: str) -> Any:
    """Lazily import the :class:`DispatchSimulation` entry point."""

    if name == "DispatchSimulation":
        from .dispatch_simulation import DispatchSimulation as _DispatchSimulation

        return _DispatchSimulation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
