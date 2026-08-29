"""Avatar model evaluation harness for the Talking Avatar milestone (DIG-12).

Public surface: :func:`avatarbench.cli.main`, :class:`avatarbench.engine.Engine`.
"""

from .engine import Engine, EngineConfig
from .journal import Journal
from .models import Candidate, Metrics, Mode, Record, Tier

__all__ = [
    "Candidate",
    "Engine",
    "EngineConfig",
    "Journal",
    "Metrics",
    "Mode",
    "Record",
    "Tier",
]
