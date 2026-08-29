"""Tier → runner registry."""

from __future__ import annotations

from typing import Dict

from ..models import Tier
from .base import RunContext, Runner, RunOutcome
from .claims import ClaimsRunner
from .hf_space import HfSpaceRunner
from .hosted_api import HostedApiRunner
from .selfhost import SelfHostRunner


def default_runners() -> Dict[Tier, Runner]:
    return {
        Tier.T3_SELFHOST: SelfHostRunner(),
        Tier.T2_HOSTED: HostedApiRunner(),
        Tier.T1_SPACE: HfSpaceRunner(),
        Tier.T0_CLAIMS: ClaimsRunner(),
    }


__all__ = [
    "ClaimsRunner",
    "HfSpaceRunner",
    "HostedApiRunner",
    "RunContext",
    "RunOutcome",
    "Runner",
    "SelfHostRunner",
    "default_runners",
]
