"""T2 runner: hosted inference API (Replicate / fal.ai).

Measured wall-clock and real cost, no infrastructure work. Needs a key, so this
tier self-skips into a demotion when none is configured.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional
from urllib.request import urlopen

from ..metrics import probe_video
from ..models import Candidate, Tier
from .base import RunContext, Runner, RunOutcome

_PROVIDER_ENV = {"replicate": "REPLICATE_API_TOKEN", "fal": "FAL_KEY"}


class HostedApiRunner(Runner):
    tier = Tier.T2_HOSTED

    def available(self, candidate: Candidate, ctx: RunContext) -> Optional[str]:
        if ctx.offline:
            return "offline mode"
        if candidate.hosted is None:
            return "no hosted deployment for this candidate"
        env_var = _PROVIDER_ENV.get(candidate.hosted.provider)
        if env_var is None:
            return f"unknown provider {candidate.hosted.provider}"
        if not os.environ.get(env_var):
            return f"{env_var} not set"
        return None

    def initial_config(self, candidate: Candidate) -> Dict[str, Any]:
        return {"input_kind": candidate.input_kind.value, "timeout_s": 600, "resolution": "720p"}

    def run(self, candidate: Candidate, config: Dict[str, Any], ctx: RunContext) -> RunOutcome:
        hosted = candidate.hosted
        if hosted is None:
            return RunOutcome(ok=False, error="no hosted deployment for this candidate")

        started = time.time()
        try:
            url = self._invoke(candidate, config, ctx)
        except Exception as exc:  # noqa: BLE001 - classified upstream, never fatal
            return RunOutcome(ok=False, error=f"{type(exc).__name__}: {exc}")

        destination = ctx.out_dir / f"{candidate.id}_t2.mp4"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=float(config.get("timeout_s", 600))) as response:
            destination.write_bytes(response.read())

        wall = time.time() - started
        metrics = probe_video(destination)
        if hosted.price_per_second_usd is not None:
            metrics.usd_per_minute = hosted.price_per_second_usd * wall * 60.0 / max(
                metrics.duration_s or wall, 1e-6
            )
        metrics.unavailable.setdefault("peak_vram_gb", "provider hardware is not observable")
        if metrics.duration_s:
            metrics.realtime_factor = metrics.duration_s / wall if wall > 0 else None
        return RunOutcome(ok=True, artifact=str(destination), metrics=metrics)

    def _invoke(self, candidate: Candidate, config: Dict[str, Any], ctx: RunContext) -> str:
        hosted = candidate.hosted
        assert hosted is not None
        if hosted.provider == "replicate":
            import replicate  # type: ignore[import-not-found]

            with ctx.portrait.open("rb") as portrait, ctx.audio.open("rb") as audio:
                output = replicate.run(
                    hosted.slug,
                    input={"image": portrait, "audio": audio, **_provider_options(config)},
                )
            return _as_url(output)

        import fal_client  # type: ignore[import-not-found]

        handler = fal_client.submit(
            hosted.slug,
            arguments={
                "image_url": fal_client.upload_file(str(ctx.portrait)),
                "audio_url": fal_client.upload_file(str(ctx.audio)),
                **_provider_options(config),
            },
        )
        return _as_url(handler.get())


def _provider_options(config: Dict[str, Any]) -> Dict[str, Any]:
    options: Dict[str, Any] = {}
    if config.get("resolution"):
        options["resolution"] = config["resolution"]
    if config.get("num_frames"):
        options["num_frames"] = config["num_frames"]
    return options


def _as_url(output: Any) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        for key in ("video", "url", "output"):
            if key in output:
                return _as_url(output[key])
    if isinstance(output, (list, tuple)) and output:
        return _as_url(output[0])
    url = getattr(output, "url", None)
    if isinstance(url, str):
        return url
    raise ValueError(f"unsupported input: no video URL in response {output!r}")
