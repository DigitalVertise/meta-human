from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from avatarbench.engine import Engine, EngineConfig
from avatarbench.journal import Journal
from avatarbench.models import Candidate, Claims, InputKind, Metrics, Mode, Tier
from avatarbench.runners import RunContext, RunOutcome
from avatarbench.runners.base import Runner
from avatarbench.runners.claims import ClaimsRunner


class ScriptedRunner(Runner):
    """Replays a fixed list of outcomes, recording the configs it was given."""

    def __init__(self, tier: Tier, outcomes: List[RunOutcome], reason: Optional[str] = None):
        self.tier = tier
        self.outcomes = list(outcomes)
        self.reason = reason
        self.configs: List[Dict[str, Any]] = []

    def available(self, candidate, ctx):
        return self.reason

    def initial_config(self, candidate):
        return {"input_kind": candidate.input_kind.value, "resolution": "720p"}

    def run(self, candidate, config, ctx):
        self.configs.append(dict(config))
        if self.outcomes:
            return self.outcomes.pop(0)
        return RunOutcome(ok=False, error="no more scripted outcomes")


@pytest.fixture
def candidate():
    return Candidate(
        id="c1",
        name="C1",
        hf_repo="org/c1",
        license="mit",
        modes=[Mode.REALTIME],
        input_kind=InputKind.STILL,
        claims=Claims(fps=25.0),
    )


@pytest.fixture
def ctx(tmp_path):
    return RunContext(portrait=tmp_path / "p.png", audio=tmp_path / "a.wav", out_dir=tmp_path / "out")


def make_engine(tmp_path, ctx, runners, **config):
    return Engine(
        ctx=ctx,
        journal=Journal(tmp_path / "journal.jsonl"),
        config=EngineConfig(compute_quality_metrics=False, **config),
        runners=runners,
        sleep=lambda _seconds: None,
    )


def test_success_at_top_tier_stops_immediately(tmp_path, ctx, candidate):
    top = ScriptedRunner(Tier.T3_SELFHOST, [RunOutcome(ok=True, metrics=Metrics(fps=30.0))])
    engine = make_engine(tmp_path, ctx, {Tier.T3_SELFHOST: top, Tier.T0_CLAIMS: ClaimsRunner()})

    record = engine.evaluate(candidate)

    assert record.ok and record.tier is Tier.T3_SELFHOST
    assert record.attempts == 1


def test_runner_exception_is_contained_and_demotes(tmp_path, ctx, candidate):
    class ExplodingRunner(ScriptedRunner):
        def run(self, candidate, config, ctx):
            raise OSError("Invalid cross-device link")

    top = ExplodingRunner(Tier.T3_SELFHOST, [])
    engine = make_engine(tmp_path, ctx, {Tier.T3_SELFHOST: top, Tier.T0_CLAIMS: ClaimsRunner()})

    record = engine.evaluate(candidate)

    assert record.ok and record.tier is Tier.T0_CLAIMS
    assert any("runner raised OSError" in demotion for demotion in record.demotions)


def test_oom_mutates_config_and_retries(tmp_path, ctx, candidate):
    top = ScriptedRunner(
        Tier.T3_SELFHOST,
        [
            RunOutcome(ok=False, error="CUDA out of memory"),
            RunOutcome(ok=True, metrics=Metrics(fps=24.0)),
        ],
    )
    engine = make_engine(tmp_path, ctx, {Tier.T3_SELFHOST: top, Tier.T0_CLAIMS: ClaimsRunner()})

    record = engine.evaluate(candidate)

    assert record.ok and record.attempts == 2
    assert top.configs[0]["resolution"] == "720p"
    assert top.configs[1]["resolution"] == "480p"


def test_exhausted_ladder_demotes_to_next_tier(tmp_path, ctx, candidate):
    top = ScriptedRunner(
        Tier.T3_SELFHOST,
        [RunOutcome(ok=False, error="NCCL error, world size 8")] * 4,
    )
    hosted = ScriptedRunner(Tier.T2_HOSTED, [RunOutcome(ok=True, metrics=Metrics(fps=20.0))])
    engine = make_engine(
        tmp_path, ctx, {Tier.T3_SELFHOST: top, Tier.T2_HOSTED: hosted, Tier.T0_CLAIMS: ClaimsRunner()}
    )

    record = engine.evaluate(candidate)

    assert record.tier is Tier.T2_HOSTED
    assert any("T3_SELFHOST" in demotion for demotion in record.demotions)


def test_unavailable_tier_is_recorded_as_a_demotion_not_an_error(tmp_path, ctx, candidate):
    top = ScriptedRunner(Tier.T3_SELFHOST, [], reason="no CUDA device (nvidia-smi missing)")
    engine = make_engine(tmp_path, ctx, {Tier.T3_SELFHOST: top, Tier.T0_CLAIMS: ClaimsRunner()})

    record = engine.evaluate(candidate)

    assert record.ok and record.tier is Tier.T0_CLAIMS
    assert record.demotions == ["T3_SELFHOST: no CUDA device (nvidia-smi missing)"]


def test_every_candidate_ends_with_a_record_even_when_all_real_tiers_fail(tmp_path, ctx, candidate):
    runners = {
        tier: ScriptedRunner(tier, [RunOutcome(ok=False, error="boom")] * 8)
        for tier in (Tier.T3_SELFHOST, Tier.T2_HOSTED, Tier.T1_SPACE)
    }
    runners[Tier.T0_CLAIMS] = ClaimsRunner()
    engine = make_engine(tmp_path, ctx, runners)

    record = engine.evaluate(candidate)

    assert record.ok and record.tier is Tier.T0_CLAIMS
    assert record.metrics.fps == 25.0
    assert "no execution at T0" in record.metrics.unavailable["sync_c"]


def test_transient_failure_retries_the_same_config(tmp_path, ctx, candidate):
    top = ScriptedRunner(
        Tier.T3_SELFHOST,
        [
            RunOutcome(ok=False, error="HTTP 503 Service Unavailable"),
            RunOutcome(ok=True, metrics=Metrics(fps=30.0)),
        ],
    )
    engine = make_engine(tmp_path, ctx, {Tier.T3_SELFHOST: top, Tier.T0_CLAIMS: ClaimsRunner()})

    record = engine.evaluate(candidate)

    assert record.ok
    assert top.configs[0] == top.configs[1]


def test_incompatible_failure_demotes_without_retrying(tmp_path, ctx, candidate):
    top = ScriptedRunner(Tier.T3_SELFHOST, [RunOutcome(ok=False, error="requires CUDA")] * 4)
    engine = make_engine(tmp_path, ctx, {Tier.T3_SELFHOST: top, Tier.T0_CLAIMS: ClaimsRunner()})

    record = engine.evaluate(candidate)

    assert len(top.configs) == 1
    assert record.tier is Tier.T0_CLAIMS


def test_deadline_skips_expensive_tiers_but_still_reports(tmp_path, ctx, candidate):
    clock = iter([0.0] + [100.0] * 50)
    top = ScriptedRunner(Tier.T3_SELFHOST, [RunOutcome(ok=True)])
    engine = Engine(
        ctx=ctx,
        journal=Journal(tmp_path / "journal.jsonl"),
        config=EngineConfig(deadline_s=10.0, compute_quality_metrics=False),
        runners={Tier.T3_SELFHOST: top, Tier.T0_CLAIMS: ClaimsRunner()},
        sleep=lambda _seconds: None,
        clock=lambda: next(clock),
    )

    record = engine.evaluate(candidate)

    assert top.configs == []
    assert record.tier is Tier.T0_CLAIMS
    assert "deadline reached" in record.demotions[0]


def test_resume_skips_work_already_journalled(tmp_path, ctx, candidate):
    journal_path = tmp_path / "journal.jsonl"
    first = Engine(
        ctx=ctx,
        journal=Journal(journal_path),
        config=EngineConfig(compute_quality_metrics=False),
        runners={
            Tier.T3_SELFHOST: ScriptedRunner(Tier.T3_SELFHOST, [RunOutcome(ok=True, metrics=Metrics(fps=30.0))]),
            Tier.T0_CLAIMS: ClaimsRunner(),
        },
        sleep=lambda _seconds: None,
    )
    first.evaluate(candidate)

    reused = ScriptedRunner(Tier.T3_SELFHOST, [RunOutcome(ok=True)])
    second = Engine(
        ctx=ctx,
        journal=Journal(journal_path),
        config=EngineConfig(compute_quality_metrics=False),
        runners={Tier.T3_SELFHOST: reused, Tier.T0_CLAIMS: ClaimsRunner()},
        sleep=lambda _seconds: None,
    )
    record = second.evaluate(candidate)

    assert reused.configs == []
    assert record.ok and record.tier is Tier.T3_SELFHOST and record.metrics.fps == 30.0


def test_resume_does_not_reapply_mutations_already_tried(tmp_path, ctx, candidate):
    journal_path = tmp_path / "journal.jsonl"
    failing = ScriptedRunner(Tier.T3_SELFHOST, [RunOutcome(ok=False, error="CUDA out of memory")] * 2)
    Engine(
        ctx=ctx,
        journal=Journal(journal_path),
        config=EngineConfig(max_attempts_per_tier=2, compute_quality_metrics=False),
        runners={Tier.T3_SELFHOST: failing, Tier.T0_CLAIMS: ClaimsRunner()},
        sleep=lambda _seconds: None,
    ).evaluate(candidate)

    journal = Journal(journal_path)
    assert "resolution_480p" in journal.applied_mutations("c1", Tier.T3_SELFHOST)
    assert Tier.T3_SELFHOST in journal.exhausted_tiers("c1")


def test_start_tier_below_the_top_skips_stronger_tiers(tmp_path, ctx, candidate):
    top = ScriptedRunner(Tier.T3_SELFHOST, [RunOutcome(ok=True)])
    space = ScriptedRunner(Tier.T1_SPACE, [RunOutcome(ok=True, artifact=str(Path("x.mp4")))])
    engine = make_engine(
        tmp_path,
        ctx,
        {Tier.T3_SELFHOST: top, Tier.T1_SPACE: space, Tier.T0_CLAIMS: ClaimsRunner()},
        start_tier=Tier.T1_SPACE,
    )

    record = engine.evaluate(candidate)

    assert top.configs == []
    assert record.tier is Tier.T1_SPACE
