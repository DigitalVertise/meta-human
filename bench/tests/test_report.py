from avatarbench.models import Candidate, Claims, InputKind, Metrics, Mode, Record, Tier
from avatarbench.report import rank, render, score


def candidate(cid, license="mit", modes=(Mode.REALTIME,)):
    return Candidate(
        id=cid,
        name=cid.upper(),
        hf_repo=f"org/{cid}",
        license=license,
        modes=list(modes),
        input_kind=InputKind.STILL,
        claims=Claims(source_url=""),
    )


def record(cid, tier, **metrics):
    return Record(candidate_id=cid, tier=tier, ok=True, metrics=Metrics(**metrics))


def test_score_ignores_unmeasured_metrics_instead_of_zeroing_them():
    partial = score(record("a", Tier.T3_SELFHOST, realtime_factor=1.5), Mode.REALTIME)
    full = score(
        record("a", Tier.T3_SELFHOST, realtime_factor=1.5, sync_c=8.0, identity_cosine=1.0, fps=30.0),
        Mode.REALTIME,
    )
    assert partial[0] == full[0] == 1.0
    assert partial[1] == ["realtime_factor"]


def test_generated_artifact_outranks_higher_scoring_claims():
    candidates = [candidate("a"), candidate("b")]
    generated = record("b", Tier.T1_SPACE, fps=10.0)
    generated.artifact = "/tmp/b.mp4"
    records = [record("a", Tier.T0_CLAIMS, fps=30.0, realtime_factor=1.5), generated]

    ranked = rank(candidates, records, Mode.REALTIME)

    assert [item.candidate.id for item in ranked] == ["b", "a"]
    assert ranked[1].score > ranked[0].score


def test_measured_evidence_outranks_equal_claims():
    candidates = [candidate("a"), candidate("b")]
    records = [
        record("a", Tier.T0_CLAIMS, fps=30.0, realtime_factor=1.2),
        record("b", Tier.T3_SELFHOST, fps=30.0, realtime_factor=1.2),
    ]
    ranked = rank(candidates, records, Mode.REALTIME)
    assert [item.candidate.id for item in ranked] == ["b", "a"]


def test_non_commercial_candidates_are_excluded_from_the_chain():
    candidates = [candidate("a"), candidate("b", license="tencent-hunyuan-community")]
    records = [
        record("a", Tier.T1_SPACE, realtime_factor=0.5),
        record("b", Tier.T3_SELFHOST, realtime_factor=1.5),
    ]
    assert [item.candidate.id for item in rank(candidates, records, Mode.REALTIME)] == ["a"]


def test_mode_weighting_prefers_latency_for_realtime_and_fidelity_for_offline():
    fast = record("fast", Tier.T3_SELFHOST, realtime_factor=1.5, sync_c=2.0)
    pretty = record("pretty", Tier.T3_SELFHOST, realtime_factor=0.2, sync_c=8.0)
    assert score(fast, Mode.REALTIME)[0] > score(pretty, Mode.REALTIME)[0]
    assert score(pretty, Mode.OFFLINE)[0] > score(fast, Mode.OFFLINE)[0]


def test_render_always_emits_a_chain_ending_in_the_existing_3d_avatar():
    markdown = render([candidate("a")], [record("a", Tier.T0_CLAIMS, fps=25.0)], {"SyncTalk": "per-identity training"})
    assert "**Chain:** A → 3D avatar (existing)" in markdown
    assert "unverified" in markdown
    assert "SyncTalk" in markdown


def test_render_handles_a_mode_with_no_usable_candidate():
    markdown = render([candidate("a", modes=(Mode.REALTIME,))], [record("a", Tier.T0_CLAIMS)])
    assert "_No commercially usable candidate for this mode._" in markdown


def test_render_reports_why_a_metric_is_missing():
    missing = Record(
        candidate_id="a",
        tier=Tier.T1_SPACE,
        ok=True,
        metrics=Metrics(unavailable={"peak_vram_gb": "shared Space hardware is not observable"}),
    )
    assert "shared Space hardware is not observable" in render([candidate("a")], [missing])
