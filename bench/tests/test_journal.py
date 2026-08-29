from avatarbench.journal import Journal
from avatarbench.models import Attempt, Metrics, Tier


def attempt(cid="c1", tier=Tier.T3_SELFHOST, **kwargs):
    return Attempt(candidate_id=cid, tier=tier, config={}, attempt_no=1, **kwargs)


def test_entries_survive_a_new_journal_instance(tmp_path):
    path = tmp_path / "journal.jsonl"
    Journal(path).append(attempt(ok=True, metrics=Metrics(fps=30.0)))

    reopened = Journal(path)

    assert len(reopened.entries) == 1
    assert reopened.succeeded("c1")[0] is Tier.T3_SELFHOST


def test_torn_final_line_does_not_break_resume(tmp_path):
    path = tmp_path / "journal.jsonl"
    Journal(path).append(attempt(ok=True))
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"candidate_id": "c1", "tie')

    assert len(Journal(path).entries) == 1


def test_succeeded_prefers_the_strongest_tier(tmp_path):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(attempt(tier=Tier.T1_SPACE, ok=True))
    journal.append(attempt(tier=Tier.T3_SELFHOST, ok=True))

    assert journal.succeeded("c1")[0] is Tier.T3_SELFHOST


def test_succeeded_ignores_other_candidates_and_failures(tmp_path):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(attempt(cid="other", ok=True))
    journal.append(attempt(ok=False, error="boom"))

    assert journal.succeeded("c1") is None


def test_applied_mutations_are_scoped_to_one_tier(tmp_path):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.append(attempt(tier=Tier.T3_SELFHOST, mutation="resolution_480p"))
    journal.append(attempt(tier=Tier.T2_HOSTED, mutation="attention_sdpa"))

    assert journal.applied_mutations("c1", Tier.T3_SELFHOST) == {"resolution_480p"}


def test_exhausted_tiers_round_trip(tmp_path):
    journal = Journal(tmp_path / "journal.jsonl")
    journal.mark_exhausted("c1", Tier.T2_HOSTED, "REPLICATE_API_TOKEN not set")

    assert Journal(journal.path).exhausted_tiers("c1") == {Tier.T2_HOSTED}
