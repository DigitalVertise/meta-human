"""Candidate discovery.

The shortlist ages fast. When a candidate dead-ends, discovery looks for newer
permissively-licensed talking-head models on the Hub so the run can promote a
replacement instead of shrinking. Network failure yields an empty list, never
an exception.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .models import PERMISSIVE_LICENSES, Candidate, Claims, InputKind, Mode

HF_API = "https://huggingface.co/api/models"
SEARCH_TERMS = ("talking head", "talking avatar", "audio driven portrait", "lip sync avatar")


def discover(
    known_ids: Sequence[str],
    limit: int = 10,
    timeout_s: float = 15.0,
    fetch=None,
) -> List[Candidate]:
    """Trending permissive talking-head models not already in the shortlist."""
    fetch = fetch or _fetch
    known = {value.lower() for value in known_ids}
    found: Dict[str, Candidate] = {}

    for term in SEARCH_TERMS:
        for entry in fetch(term, limit, timeout_s):
            candidate = _to_candidate(entry)
            if candidate is None:
                continue
            if candidate.hf_repo.lower() in known or candidate.id in found:
                continue
            found[candidate.id] = candidate

    return list(found.values())[:limit]


def _fetch(term: str, limit: int, timeout_s: float) -> List[Dict[str, Any]]:
    query = urlencode(
        {"search": term, "limit": limit, "sort": "trendingScore", "direction": -1, "full": "true"}
    )
    request = Request(f"{HF_API}?{query}", headers={"User-Agent": "avatarbench"})
    try:
        with urlopen(request, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, json.JSONDecodeError, OSError):
        return []
    return payload if isinstance(payload, list) else []


def _to_candidate(entry: Dict[str, Any]) -> Optional[Candidate]:
    repo = entry.get("modelId") or entry.get("id")
    if not repo:
        return None
    license_id = _license_of(entry)
    if license_id not in PERMISSIVE_LICENSES:
        return None
    return Candidate(
        id=repo.replace("/", "__").lower(),
        name=repo.split("/")[-1],
        hf_repo=repo,
        license=license_id,
        modes=[Mode.OFFLINE],
        input_kind=InputKind.STILL,
        claims=Claims(source_url=f"https://huggingface.co/{repo}"),
        notes=f"auto-discovered, {entry.get('likes', 0)} likes",
        discovered=True,
    )


def _license_of(entry: Dict[str, Any]) -> str:
    card = entry.get("cardData") or {}
    if isinstance(card.get("license"), str):
        return card["license"].strip().lower()
    for tag in entry.get("tags") or []:
        if isinstance(tag, str) and tag.startswith("license:"):
            return tag.split(":", 1)[1].strip().lower()
    return ""
