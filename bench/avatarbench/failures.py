"""Failure classification and the recovery ladders each class unlocks.

A failed attempt is never abandoned outright: its error is classified, and the
class selects an ordered list of config mutations to retry with. Each mutation
is applied at most once per (candidate, tier), so the ladder is finite and the
loop always terminates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class FailureClass(str, Enum):
    OOM = "oom"
    MULTI_GPU = "multi_gpu"
    ATTENTION_BUILD = "attention_build"
    WEIGHTS_FETCH = "weights_fetch"
    DEP_CONFLICT = "dep_conflict"
    TRANSIENT = "transient"
    COLD_START = "cold_start"
    INPUT_MODALITY = "input_modality"
    INCOMPATIBLE = "incompatible"
    UNKNOWN = "unknown"

    @property
    def is_retryable_as_is(self) -> bool:
        """Transient classes are worth re-running with an unchanged config."""
        return self in (FailureClass.TRANSIENT, FailureClass.COLD_START)


_PATTERNS: List[tuple] = [
    (FailureClass.OOM, r"out of memory|outofmemoryerror|cuda oom|killed process|exit code 137"),
    (FailureClass.MULTI_GPU, r"nccl|nproc_per_node|torchrun|context_parallel|world size"),
    (FailureClass.ATTENTION_BUILD, r"flash[_-]?attn|ninja|no kernel image|sm_\d+ is not compatible"),
    (FailureClass.WEIGHTS_FETCH, r"401 client error|403 client error|404 client error|repositorynotfound|entrynotfound|incomplete download"),
    (FailureClass.DEP_CONFLICT, r"resolutionimpossible|conflicting dependencies|no matching distribution|version conflict"),
    (FailureClass.COLD_START, r"cold start|model is (still )?(loading|booting)|starting container"),
    (FailureClass.TRANSIENT, r"\b(429|500|502|503|504)\b|timed? ?out|connection (reset|refused|aborted)|temporarily unavailable"),
    (FailureClass.INPUT_MODALITY, r"expected a (driving )?video|requires a still image|unsupported input|invalid input kind"),
    (FailureClass.INCOMPATIBLE, r"not supported on this platform|requires cuda|no gpu available|unsupported architecture|gpu duration \(\d+s\) is larger than the maximum|gpu quota"),
]


def classify(error: str, exit_code: Optional[int] = None) -> FailureClass:
    """Map a raw error string (and optional exit code) onto a failure class."""
    haystack = f"{error or ''} exit code {exit_code if exit_code is not None else ''}".lower()
    for failure_class, pattern in _PATTERNS:
        if re.search(pattern, haystack):
            return failure_class
    return FailureClass.UNKNOWN


@dataclass(frozen=True)
class Mutation:
    """A named, idempotent transformation of an attempt config."""

    name: str
    apply: Callable[[Dict[str, Any]], Dict[str, Any]]


def _set(**updates: Any) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    def _apply(config: Dict[str, Any]) -> Dict[str, Any]:
        return {**config, **updates}

    return _apply


def _swap_input_kind(config: Dict[str, Any]) -> Dict[str, Any]:
    current = config.get("input_kind")
    return {**config, "input_kind": "driving_video" if current == "still" else "still"}


# Ordered cheapest-and-safest-last: each step trades quality or speed for the
# chance of completing at all.
LADDERS: Dict[FailureClass, List[Mutation]] = {
    FailureClass.OOM: [
        Mutation("resolution_480p", _set(resolution="480p")),
        Mutation("precision_fp16", _set(precision="fp16")),
        Mutation("precision_int8", _set(precision="int8")),
        Mutation("enable_teacache", _set(teacache=True)),
        Mutation("fewer_frames", _set(num_frames=49)),
        Mutation("enable_distill", _set(distill=True)),
    ],
    FailureClass.MULTI_GPU: [
        Mutation("single_gpu", _set(gpus=1)),
        Mutation("single_gpu_distill_int8", _set(gpus=1, distill=True, precision="int8")),
    ],
    FailureClass.ATTENTION_BUILD: [
        Mutation("attention_xformers", _set(attention="xformers")),
        Mutation("attention_sdpa", _set(attention="sdpa")),
        Mutation("attention_eager", _set(attention="eager")),
    ],
    FailureClass.WEIGHTS_FETCH: [
        Mutation("hf_transfer", _set(weights_source="hf_transfer")),
        Mutation("anonymous_fetch", _set(weights_source="anonymous")),
        Mutation("hf_mirror", _set(weights_source="mirror")),
        Mutation("quantized_reupload", _set(weights_source="quantized_reupload")),
    ],
    FailureClass.DEP_CONFLICT: [
        Mutation("pinned_conda_env", _set(env="conda")),
        Mutation("published_docker_image", _set(env="docker")),
    ],
    FailureClass.INPUT_MODALITY: [
        Mutation("swap_input_kind", _swap_input_kind),
    ],
    FailureClass.COLD_START: [
        Mutation("extend_timeout", _set(timeout_s=900)),
    ],
    FailureClass.TRANSIENT: [],
    FailureClass.INCOMPATIBLE: [],
    FailureClass.UNKNOWN: [
        Mutation("conservative_defaults", _set(resolution="480p", precision="fp16", gpus=1)),
    ],
}


def next_mutation(failure_class: FailureClass, applied: set) -> Optional[Mutation]:
    """First mutation for ``failure_class`` that has not been applied yet."""
    for mutation in LADDERS.get(failure_class, []):
        if mutation.name not in applied:
            return mutation
    return None
