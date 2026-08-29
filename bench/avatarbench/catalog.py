"""Load the frozen candidate shortlist from JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .models import (
    Candidate,
    Claims,
    HostedRef,
    InputKind,
    Mode,
    SelfHostRef,
    SpaceRef,
)


def load(path: Path) -> Tuple[List[Candidate], Dict[str, str]]:
    """Return (candidates, excluded) from a catalog file."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    candidates = [_candidate(entry) for entry in payload.get("candidates", [])]
    excluded = dict(payload.get("excluded", {}))
    return candidates, excluded


def _candidate(entry: Dict[str, Any]) -> Candidate:
    return Candidate(
        id=entry["id"],
        name=entry["name"],
        hf_repo=entry["hf_repo"],
        license=entry["license"],
        modes=[Mode(mode) for mode in entry["modes"]],
        input_kind=InputKind(entry.get("input_kind", "still")),
        claims=Claims(**entry.get("claims", {})),
        hosted=HostedRef(**entry["hosted"]) if entry.get("hosted") else None,
        space=SpaceRef(**entry["space"]) if entry.get("space") else None,
        selfhost=SelfHostRef(**entry["selfhost"]) if entry.get("selfhost") else None,
        notes=entry.get("notes", ""),
    )
