"""T3 runner: self-hosted GPU.

The only tier that yields VRAM, throughput and tunability, and the only one
that can prove realtime capability. Requires a CUDA device; without one it
reports unavailable and the engine demotes.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..metrics import probe_video
from ..models import Candidate, Tier
from .base import RunContext, Runner, RunOutcome


class SelfHostRunner(Runner):
    tier = Tier.T3_SELFHOST

    def available(self, candidate: Candidate, ctx: RunContext) -> Optional[str]:
        if candidate.selfhost is None:
            return "no self-host recipe for this candidate"
        if shutil.which("nvidia-smi") is None:
            return "no CUDA device (nvidia-smi missing)"
        return None

    def initial_config(self, candidate: Candidate) -> Dict[str, Any]:
        selfhost = candidate.selfhost
        return {
            "input_kind": candidate.input_kind.value,
            "resolution": "720p",
            "precision": "bf16",
            "attention": "flash",
            "gpus": selfhost.default_gpus if selfhost else 1,
            "env": "venv",
            "weights_source": "hf",
            "timeout_s": 1800,
        }

    def run(self, candidate: Candidate, config: Dict[str, Any], ctx: RunContext) -> RunOutcome:
        selfhost = candidate.selfhost
        if selfhost is None:
            return RunOutcome(ok=False, error="no self-host recipe for this candidate")

        destination = ctx.out_dir / f"{candidate.id}_t3.mp4"
        destination.parent.mkdir(parents=True, exist_ok=True)
        command = _build_command(selfhost.entrypoint, config, ctx, destination)

        started = time.time()
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=float(config.get("timeout_s", 1800)),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return RunOutcome(ok=False, error="timed out waiting for generation")
        except FileNotFoundError as exc:
            return RunOutcome(ok=False, error=f"FileNotFoundError: {exc}")

        if completed.returncode != 0 or not destination.exists():
            return RunOutcome(
                ok=False,
                error=_tail(completed.stderr or completed.stdout),
                exit_code=completed.returncode,
            )

        wall = time.time() - started
        metrics = probe_video(destination)
        metrics.peak_vram_gb = _peak_vram_gb(completed.stdout)
        if metrics.duration_s:
            metrics.realtime_factor = metrics.duration_s / wall if wall > 0 else None
        return RunOutcome(ok=True, artifact=str(destination), metrics=metrics)


def _build_command(
    entrypoint: str, config: Dict[str, Any], ctx: RunContext, destination: Path
) -> List[str]:
    """Entrypoints take a JSON config so every ladder mutation reaches the model."""
    payload = {
        **config,
        "portrait": str(ctx.portrait),
        "audio": str(ctx.audio),
        "driving_video": str(ctx.driving_video) if ctx.driving_video else None,
        "output": str(destination),
        "language": ctx.language,
    }
    return [*entrypoint.split(), "--config", json.dumps(payload)]


def _peak_vram_gb(stdout: str) -> Optional[float]:
    """Entrypoints may print ``PEAK_VRAM_GB=<float>``; absence is not a failure."""
    for line in reversed((stdout or "").splitlines()):
        if line.startswith("PEAK_VRAM_GB="):
            try:
                return float(line.split("=", 1)[1])
            except ValueError:
                return None
    return None


def _tail(text: str, limit: int = 2000) -> str:
    text = (text or "").strip()
    return text[-limit:]
