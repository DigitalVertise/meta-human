"""Append-only run journal.

Every attempt is written to disk as it completes, so an interrupted run resumes
where it stopped instead of re-burning GPU minutes on work already done.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from .models import Attempt, Tier


class Journal:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: List[Dict[str, Any]] = list(self._load())

    def _load(self) -> Iterator[Dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # A run killed mid-write leaves a torn final line; skipping
                    # it is what makes resume safe.
                    continue

    def append(self, attempt: Attempt) -> None:
        entry = attempt.to_json()
        self._entries.append(entry)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    @property
    def entries(self) -> List[Dict[str, Any]]:
        return list(self._entries)

    def attempts_for(self, candidate_id: str, tier: Tier) -> List[Dict[str, Any]]:
        return [
            entry
            for entry in self._entries
            if entry.get("candidate_id") == candidate_id and entry.get("tier") == tier.value
        ]

    def applied_mutations(self, candidate_id: str, tier: Tier) -> Set[str]:
        return {
            entry["mutation"]
            for entry in self.attempts_for(candidate_id, tier)
            if entry.get("mutation")
        }

    def succeeded(self, candidate_id: str) -> Optional[Tuple[Tier, Dict[str, Any]]]:
        """Best (highest-tier) successful attempt already recorded, if any."""
        best: Optional[Tuple[Tier, Dict[str, Any]]] = None
        for entry in self._entries:
            if not entry.get("ok"):
                continue
            if entry.get("candidate_id") != candidate_id:
                continue
            tier = Tier(entry["tier"])
            if best is None or tier.rank < best[0].rank:
                best = (tier, entry)
        return best

    def exhausted_tiers(self, candidate_id: str) -> Set[Tier]:
        """Tiers explicitly closed out for a candidate (recorded as demotions)."""
        return {
            Tier(entry["tier"])
            for entry in self._entries
            if entry.get("candidate_id") == candidate_id and entry.get("mutation") == _EXHAUSTED
        }

    def mark_exhausted(self, candidate_id: str, tier: Tier, reason: str) -> None:
        self.append(
            Attempt(
                candidate_id=candidate_id,
                tier=tier,
                config={},
                attempt_no=-1,
                ok=False,
                error=reason,
                mutation=_EXHAUSTED,
            )
        )


_EXHAUSTED = "__tier_exhausted__"
