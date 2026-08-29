"""T1 runner: free Hugging Face Space.

Produces real generated video without a GPU or a paid key, at the cost of
queueing, cold starts and no VRAM/throughput visibility.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional

from ..metrics import probe_video
from ..models import Candidate, InputKind, Tier
from .base import RunContext, Runner, RunOutcome


class HfSpaceRunner(Runner):
    tier = Tier.T1_SPACE

    def available(self, candidate: Candidate, ctx: RunContext) -> Optional[str]:
        if ctx.offline:
            return "offline mode"
        if candidate.space is None:
            return "no Space configured for this candidate"
        if _gradio_client() is None:
            return "gradio_client not installed"
        return None

    def initial_config(self, candidate: Candidate) -> Dict[str, Any]:
        return {"input_kind": candidate.input_kind.value, "timeout_s": 300}

    def run(self, candidate: Candidate, config: Dict[str, Any], ctx: RunContext) -> RunOutcome:
        client_cls = _gradio_client()
        if client_cls is None or candidate.space is None:
            return RunOutcome(ok=False, error="gradio_client not installed")

        try:
            args = _bind(candidate.space.args, config, ctx)
        except _MissingInput as exc:
            return RunOutcome(ok=False, error=f"unsupported input: {exc}")

        started = time.time()
        try:
            client = client_cls(candidate.space.space_id, verbose=False)
            result = client.predict(*args, api_name=candidate.space.api_name)
        except Exception as exc:  # noqa: BLE001 - classified upstream, never fatal
            return RunOutcome(ok=False, error=f"{type(exc).__name__}: {exc}")

        artifact = _first_path(result)
        if artifact is None:
            return RunOutcome(ok=False, error=f"unsupported input: no video in response {result!r}")

        destination = ctx.out_dir / f"{candidate.id}_t1.mp4"
        destination.parent.mkdir(parents=True, exist_ok=True)
        # gradio_client stages downloads under /tmp, which is often a different
        # filesystem, so a rename would fail with EXDEV.
        shutil.move(str(artifact), str(destination))

        metrics = probe_video(destination)
        metrics.unavailable.setdefault("peak_vram_gb", "shared Space hardware is not observable")
        # Wall clock on a free Space is dominated by queueing and cold starts,
        # so it says nothing about the model's throughput.
        wall = time.time() - started
        metrics.realtime_factor = None
        metrics.unavailable.setdefault(
            "realtime_factor",
            f"free Space wall clock ({wall:.0f}s) includes queueing; not indicative",
        )
        return RunOutcome(ok=True, artifact=str(destination), metrics=metrics)


class _MissingInput(Exception):
    pass


def _bind(args, config, ctx: RunContext):
    """Substitute ``$portrait`` / ``$audio`` / ``$driving_video`` placeholders.

    The INPUT_MODALITY ladder flips ``config['input_kind']``, which swaps a
    still for a driving video (or back) without touching the Space definition.
    """
    from gradio_client import handle_file  # type: ignore[import-not-found]

    swap = config.get("input_kind")
    bound = []
    for arg in args:
        if not isinstance(arg, str) or not arg.startswith("$"):
            bound.append(arg)
            continue
        token = arg[1:]
        if token == "portrait" and swap == InputKind.DRIVING_VIDEO.value:
            token = "driving_video"
        elif token == "driving_video" and swap == InputKind.STILL.value:
            token = "portrait"
        path = {
            "portrait": ctx.portrait,
            "audio": ctx.audio,
            "driving_video": ctx.driving_video,
        }.get(token)
        if path is None or not Path(path).exists():
            raise _MissingInput(f"no {token} available for this Space")
        bound.append(handle_file(str(path)))
    return bound


def _gradio_client():
    try:
        from gradio_client import Client  # type: ignore[import-not-found]
    except ImportError:
        return None
    return Client


def _first_path(result: Any) -> Optional[str]:
    """Space endpoints return a path, a tuple, or a dict; find the video."""
    if isinstance(result, str):
        return result if Path(result).exists() else None
    if isinstance(result, dict):
        for key in ("video", "value", "path", "name"):
            found = _first_path(result.get(key))
            if found:
                return found
        return None
    if isinstance(result, (list, tuple)):
        for item in result:
            found = _first_path(item)
            if found:
                return found
    return None
