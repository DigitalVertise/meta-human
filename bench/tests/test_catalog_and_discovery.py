from pathlib import Path

from avatarbench.catalog import load
from avatarbench.discovery import discover
from avatarbench.models import LicenseClass, Mode, Tier
from avatarbench.report import rank

CATALOG = Path(__file__).resolve().parent.parent / "candidates.json"


def test_shipped_catalog_parses_and_has_both_modes_covered():
    candidates, excluded = load(CATALOG)

    assert candidates
    assert excluded
    assert any(Mode.REALTIME in item.modes for item in candidates)
    assert any(Mode.OFFLINE in item.modes for item in candidates)


def test_shipped_catalog_classifies_licences_three_ways():
    candidates, _ = load(CATALOG)
    by_id = {item.id: item for item in candidates}

    assert by_id["longcat_avatar"].license_class is LicenseClass.PERMISSIVE
    assert by_id["musetalk"].license_class is LicenseClass.CONDITIONAL
    assert by_id["hunyuan_avatar"].license_class is LicenseClass.RESTRICTED
    assert by_id["moda"].license_class is LicenseClass.RESTRICTED

    assert by_id["musetalk"].commercially_usable
    assert not by_id["hunyuan_avatar"].commercially_usable


def test_discovery_keeps_only_new_permissive_models():
    payload = [
        {"modelId": "org/new-talker", "cardData": {"license": "apache-2.0"}, "likes": 42},
        {"modelId": "org/proprietary", "cardData": {"license": "other"}},
        {"modelId": "TMElyralab/MuseTalk", "tags": ["license:mit"]},
    ]

    found = discover(["TMElyralab/MuseTalk"], fetch=lambda *_args: payload)

    assert [item.hf_repo for item in found] == ["org/new-talker"]
    assert found[0].discovered


def test_discovery_returns_empty_when_the_hub_is_unreachable():
    def unreachable(*_args):
        return []

    assert discover([], fetch=unreachable) == []


def test_discovered_candidates_can_be_ranked_alongside_the_shortlist():
    candidates, _ = load(CATALOG)
    discovered = discover([], fetch=lambda *_args: [{"modelId": "org/new", "cardData": {"license": "mit"}}])
    from avatarbench.models import Record, Metrics

    records = [
        Record(candidate_id=item.id, tier=Tier.T0_CLAIMS, ok=True, metrics=Metrics(fps=25.0))
        for item in candidates + discovered
    ]

    ranked = rank(candidates + discovered, records, Mode.OFFLINE)

    assert "org__new" in {item.candidate.id for item in ranked}
