"""T0 runner: published claims.

The floor of the ladder. It produces no video, only the vendor-reported numbers
from the model card, flagged as unverified. It is always available, which is
what guarantees every candidate ends the run with a record instead of a hole.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..models import Candidate, Metrics, Tier
from .base import RunContext, Runner, RunOutcome


class ClaimsRunner(Runner):
    tier = Tier.T0_CLAIMS

    def available(self, candidate: Candidate, ctx: RunContext) -> Optional[str]:
        return None

    def run(self, candidate: Candidate, config: Dict[str, Any], ctx: RunContext) -> RunOutcome:
        claims = candidate.claims
        unavailable = {
            key: "no execution at T0; vendor claim only"
            for key in ("sync_c", "sync_d", "identity_cosine", "peak_vram_gb")
        }
        metrics = Metrics(
            fps=claims.fps,
            realtime_factor=(claims.fps / 25.0) if claims.fps else None,
            usd_per_minute=(
                candidate.hosted.price_per_second_usd * 60.0
                if candidate.hosted and candidate.hosted.price_per_second_usd
                else None
            ),
            unavailable=unavailable,
        )
        return RunOutcome(ok=True, metrics=metrics)
