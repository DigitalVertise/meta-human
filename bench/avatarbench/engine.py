"""The never-fail evaluation loop.

Guarantees, in priority order:

1. Every candidate ends with exactly one :class:`Record`.
2. A failure mutates the config and retries; an exhausted ladder demotes the
   candidate one tier instead of dropping it.
3. Hitting the wall-clock deadline stops new work but still reports what the
   run learned so far.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .failures import FailureClass, classify, next_mutation
from .journal import Journal
from .metrics import quality_metrics
from .models import Attempt, Candidate, Metrics, Record, Tier, tiers_from
from .runners import RunContext, Runner, RunOutcome, default_runners


@dataclass
class EngineConfig:
    max_attempts_per_tier: int = 6
    max_transient_retries: int = 3
    backoff_base_s: float = 2.0
    deadline_s: Optional[float] = None
    start_tier: Tier = Tier.T3_SELFHOST
    compute_quality_metrics: bool = True


class Engine:
    def __init__(
        self,
        ctx: RunContext,
        journal: Journal,
        config: Optional[EngineConfig] = None,
        runners: Optional[Dict[Tier, Runner]] = None,
        sleep=time.sleep,
        clock=time.time,
    ) -> None:
        self.ctx = ctx
        self.journal = journal
        self.config = config or EngineConfig()
        self.runners = runners or default_runners()
        self._sleep = sleep
        self._clock = clock
        self._started = clock()

    @property
    def out_of_time(self) -> bool:
        deadline = self.config.deadline_s
        return deadline is not None and (self._clock() - self._started) >= deadline

    def evaluate_all(self, candidates: Sequence[Candidate]) -> List[Record]:
        return [self.evaluate(candidate) for candidate in candidates]

    def evaluate(self, candidate: Candidate) -> Record:
        resumed = self.journal.succeeded(candidate.id)
        if resumed is not None:
            tier, entry = resumed
            return Record(
                candidate_id=candidate.id,
                tier=tier,
                ok=True,
                metrics=Metrics(**entry.get("metrics", {})),
                artifact=entry.get("artifact"),
                attempts=len(self.journal.attempts_for(candidate.id, tier)),
            )

        demotions: List[str] = []
        last_error = ""
        already_exhausted = self.journal.exhausted_tiers(candidate.id)

        for tier in tiers_from(self.config.start_tier):
            if tier in already_exhausted:
                continue
            runner = self.runners.get(tier)
            if runner is None:
                continue

            reason = runner.available(candidate, self.ctx)
            if reason is not None:
                demotions.append(f"{tier.value}: {reason}")
                self.journal.mark_exhausted(candidate.id, tier, reason)
                continue

            # T0 is the floor and must run even past the deadline; anything
            # more expensive is skipped so the run can still report.
            if self.out_of_time and tier is not Tier.T0_CLAIMS:
                demotions.append(f"{tier.value}: deadline reached")
                continue

            attempt = self._run_tier(candidate, runner, tier)
            if attempt.ok:
                return Record(
                    candidate_id=candidate.id,
                    tier=tier,
                    ok=True,
                    metrics=attempt.metrics,
                    artifact=attempt.artifact,
                    attempts=attempt.attempt_no,
                    demotions=demotions,
                )
            last_error = attempt.error
            demotions.append(
                f"{tier.value}: {attempt.failure_class or 'failed'}"
                + (f" ({attempt.error.splitlines()[0][:160]})" if attempt.error else "")
            )
            self.journal.mark_exhausted(candidate.id, tier, attempt.error)

        # Unreachable while ClaimsRunner is registered, but a missing T0 runner
        # must still yield a record rather than an exception.
        return Record(
            candidate_id=candidate.id,
            tier=Tier.T0_CLAIMS,
            ok=False,
            metrics=Metrics(unavailable={"all": "every tier unavailable"}),
            demotions=demotions,
            last_error=last_error,
        )

    def _run_tier(self, candidate: Candidate, runner: Runner, tier: Tier) -> Attempt:
        config: Dict[str, Any] = runner.initial_config(candidate)
        applied = self.journal.applied_mutations(candidate.id, tier)
        transient_retries = 0
        mutation_name: Optional[str] = None
        attempt = Attempt(candidate_id=candidate.id, tier=tier, config=config, attempt_no=0)

        for attempt_no in range(1, self.config.max_attempts_per_tier + 1):
            started = self._clock()
            try:
                outcome = runner.run(candidate, config, self.ctx)
            except Exception as exc:  # noqa: BLE001 - a runner bug must not end the run
                outcome = RunOutcome(ok=False, error=f"runner raised {type(exc).__name__}: {exc}")
            attempt = Attempt(
                candidate_id=candidate.id,
                tier=tier,
                config=dict(config),
                attempt_no=attempt_no,
                ok=outcome.ok,
                artifact=outcome.artifact,
                metrics=outcome.metrics,
                error=outcome.error,
                mutation=mutation_name,
                duration_s=self._clock() - started,
            )

            if outcome.ok:
                if outcome.artifact and self.config.compute_quality_metrics:
                    attempt.metrics = outcome.metrics.merge(
                        quality_metrics(Path(outcome.artifact), self.ctx.portrait)
                    )
                self.journal.append(attempt)
                return attempt

            failure_class = classify(outcome.error, outcome.exit_code)
            attempt.failure_class = failure_class.value
            self.journal.append(attempt)

            if failure_class is FailureClass.INCOMPATIBLE:
                return attempt

            if failure_class.is_retryable_as_is and transient_retries < self.config.max_transient_retries:
                transient_retries += 1
                self._sleep(self.config.backoff_base_s * (2 ** (transient_retries - 1)))
                mutation_name = None
                continue

            mutation = next_mutation(failure_class, applied)
            if mutation is None:
                return attempt
            config = mutation.apply(config)
            applied.add(mutation.name)
            mutation_name = mutation.name

            if self.out_of_time:
                return attempt

        return attempt
