"""Core data types for the avatar model benchmark."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional


class Tier(str, Enum):
    """Evidence tiers, ordered from strongest evidence to weakest.

    A candidate is attempted at the strongest available tier and demoted on
    failure. ``T0_CLAIMS`` is the floor: it needs no compute and always
    succeeds, which is what guarantees every candidate ends with a record.
    """

    T3_SELFHOST = "T3_SELFHOST"
    T2_HOSTED = "T2_HOSTED"
    T1_SPACE = "T1_SPACE"
    T0_CLAIMS = "T0_CLAIMS"

    @property
    def rank(self) -> int:
        return _TIER_ORDER.index(self)

    @property
    def confidence(self) -> str:
        return _TIER_CONFIDENCE[self]

    @property
    def is_measured(self) -> bool:
        """Whether this tier produces observed numbers rather than reported ones."""
        return self in (Tier.T3_SELFHOST, Tier.T2_HOSTED)


_TIER_ORDER: List[Tier] = [
    Tier.T3_SELFHOST,
    Tier.T2_HOSTED,
    Tier.T1_SPACE,
    Tier.T0_CLAIMS,
]

_TIER_CONFIDENCE: Dict[Tier, str] = {
    Tier.T3_SELFHOST: "high",
    Tier.T2_HOSTED: "medium-high",
    Tier.T1_SPACE: "medium",
    Tier.T0_CLAIMS: "low",
}


def tiers_from(tier: Tier) -> List[Tier]:
    """Tiers to try, starting at ``tier`` and demoting towards the floor."""
    return _TIER_ORDER[tier.rank :]


class Mode(str, Enum):
    """The two product shapes a candidate can serve."""

    REALTIME = "realtime"
    OFFLINE = "offline"


class InputKind(str, Enum):
    STILL = "still"
    DRIVING_VIDEO = "driving_video"


@dataclass(frozen=True)
class HostedRef:
    provider: str
    slug: str
    price_per_second_usd: Optional[float] = None


@dataclass(frozen=True)
class SpaceRef:
    """A Space endpoint plus its call signature.

    ``args`` is passed positionally; the placeholders ``$portrait``, ``$audio``
    and ``$driving_video`` are substituted with the frozen test inputs, so a
    Space with an unusual parameter order needs no code change.
    """

    space_id: str
    api_name: str = "/predict"
    args: List[Any] = field(default_factory=lambda: ["$portrait", "$audio"])


@dataclass(frozen=True)
class SelfHostRef:
    git_url: str
    entrypoint: str
    weights: List[str] = field(default_factory=list)
    min_vram_gb: Optional[int] = None
    default_gpus: int = 1


@dataclass(frozen=True)
class Claims:
    """Vendor-reported numbers from the model card. Never treated as measured."""

    fps: Optional[float] = None
    first_frame_latency_s: Optional[float] = None
    max_resolution: Optional[str] = None
    source_url: str = ""


@dataclass(frozen=True)
class Candidate:
    id: str
    name: str
    hf_repo: str
    license: str
    modes: List[Mode]
    input_kind: InputKind
    claims: Claims = Claims()
    hosted: Optional[HostedRef] = None
    space: Optional[SpaceRef] = None
    selfhost: Optional[SelfHostRef] = None
    notes: str = ""
    discovered: bool = False

    @property
    def license_class(self) -> "LicenseClass":
        normalized = _normalize_license(self.license)
        if normalized in PERMISSIVE_LICENSES:
            return LicenseClass.PERMISSIVE
        if normalized in CONDITIONAL_LICENSES:
            return LicenseClass.CONDITIONAL
        return LicenseClass.RESTRICTED

    @property
    def commercially_usable(self) -> bool:
        """Eligible for a fallback-chain slot. Conditional licences qualify but
        are flagged in the report, since they permit commercial use under
        use-based restrictions rather than unconditionally."""
        return self.license_class is not LicenseClass.RESTRICTED


class LicenseClass(str, Enum):
    PERMISSIVE = "permissive"
    CONDITIONAL = "conditional"
    RESTRICTED = "restricted"


PERMISSIVE_LICENSES = frozenset({"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "cc0-1.0"})

# OpenRAIL-family: commercial use allowed, subject to behavioural use restrictions.
CONDITIONAL_LICENSES = frozenset(
    {"openrail", "openrail++", "creativeml-openrail-m", "bigscience-openrail-m", "cc-by-4.0"}
)


def _normalize_license(value: str) -> str:
    return (value or "").strip().lower()


@dataclass
class Metrics:
    """Metric bag. ``None`` means "not obtainable here", never "zero"."""

    sync_c: Optional[float] = None
    sync_d: Optional[float] = None
    identity_cosine: Optional[float] = None
    fps: Optional[float] = None
    realtime_factor: Optional[float] = None
    peak_vram_gb: Optional[float] = None
    usd_per_minute: Optional[float] = None
    duration_s: Optional[float] = None
    unavailable: Dict[str, str] = field(default_factory=dict)

    def merge(self, other: "Metrics") -> "Metrics":
        merged = Metrics(**{k: v for k, v in asdict(self).items() if k != "unavailable"})
        for key, value in asdict(other).items():
            if key == "unavailable":
                continue
            if value is not None:
                setattr(merged, key, value)
        merged.unavailable = {**self.unavailable, **other.unavailable}
        return merged


@dataclass
class Attempt:
    """One (candidate, tier, config) execution."""

    candidate_id: str
    tier: Tier
    config: Dict[str, Any]
    attempt_no: int
    ok: bool = False
    artifact: Optional[str] = None
    metrics: Metrics = field(default_factory=Metrics)
    error: str = ""
    failure_class: Optional[str] = None
    mutation: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    duration_s: float = 0.0

    def to_json(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["tier"] = self.tier.value
        return payload


@dataclass
class Record:
    """The final, always-present outcome for one candidate."""

    candidate_id: str
    tier: Tier
    ok: bool
    metrics: Metrics
    artifact: Optional[str] = None
    attempts: int = 0
    demotions: List[str] = field(default_factory=list)
    last_error: str = ""

    @property
    def confidence(self) -> str:
        return self.tier.confidence
