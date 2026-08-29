"""Runner interface plus the registry that maps a tier to its runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from ..models import Candidate, Metrics, Tier


@dataclass
class RunOutcome:
    """Uniform runner result. Runners never raise for expected failures."""

    ok: bool
    artifact: Optional[str] = None
    metrics: Metrics = field(default_factory=Metrics)
    error: str = ""
    exit_code: Optional[int] = None


@dataclass
class RunContext:
    portrait: Path
    audio: Path
    out_dir: Path
    driving_video: Optional[Path] = None
    language: str = "en"
    offline: bool = False
    timeout_s: float = 300.0


class Runner:
    """Base runner. One subclass per evidence tier."""

    tier: Tier

    def available(self, candidate: Candidate, ctx: RunContext) -> Optional[str]:
        """Return ``None`` if runnable, else a human reason why not."""
        raise NotImplementedError

    def initial_config(self, candidate: Candidate) -> Dict[str, Any]:
        return {"input_kind": candidate.input_kind.value}

    def run(self, candidate: Candidate, config: Dict[str, Any], ctx: RunContext) -> RunOutcome:
        raise NotImplementedError
