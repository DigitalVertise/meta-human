#!/usr/bin/env python3
"""Materialise the frozen test inputs described by ``inputs/manifest.json``.

Media is regenerated rather than committed. Each step degrades instead of
failing: a portrait that cannot be downloaded falls back to a synthetic one,
and speech that cannot be synthesised falls back to a silent WAV of the right
shape so the harness can still exercise every code path offline.
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path
from urllib.request import Request, urlopen

INPUTS = Path(__file__).resolve().parent / "inputs"


def main() -> int:
    manifest = json.loads((INPUTS / "manifest.json").read_text(encoding="utf-8"))
    for portrait in manifest["portraits"]:
        _portrait(INPUTS / portrait["file"], portrait["source"])
    for clip in manifest["audio"]:
        _speech(INPUTS / clip["file"], clip["text"], clip["voice"])
    for clip in manifest["driving_videos"]:
        _driving_video(INPUTS / clip["file"], INPUTS / clip["from_portrait"], clip["seconds"])
    return 0


def _portrait(destination: Path, source: str) -> None:
    if destination.exists():
        print(f"skip {destination.name} (exists)")
        return
    try:
        request = Request(source, headers={"User-Agent": "avatarbench"})
        with urlopen(request, timeout=30) as response:
            destination.write_bytes(response.read())
        print(f"downloaded {destination.name}")
    except Exception as exc:  # noqa: BLE001 - fallback is the point
        print(f"portrait download failed ({exc}); generating placeholder", file=sys.stderr)
        _placeholder_portrait(destination)


def _placeholder_portrait(destination: Path) -> None:
    """512x512 grey PNG via ffmpeg; enough to keep the pipeline runnable."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=gray:s=512x512",
            "-frames:v", "1", str(destination),
        ],
        check=False,
    )


def _driving_video(destination: Path, portrait: Path, seconds: float) -> None:
    """Static idle clip for mouth-inpainting models, which need video not a still."""
    if destination.exists():
        print(f"skip {destination.name} (exists)")
        return
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-loop", "1", "-i", str(portrait), "-t", str(seconds), "-r", "25",
            "-vf", "scale=512:512:force_original_aspect_ratio=increase,crop=512:512",
            "-pix_fmt", "yuv420p", str(destination),
        ],
        check=False,
    )
    print(f"built {destination.name}")


def _speech(destination: Path, text: str, voice: str) -> None:
    if destination.exists():
        print(f"skip {destination.name} (exists)")
        return
    try:
        import edge_tts  # type: ignore[import-not-found]
    except ImportError:
        print(f"edge-tts missing; writing silent {destination.name}", file=sys.stderr)
        _silence(destination)
        return

    mp3 = destination.with_suffix(".mp3")

    async def synthesize() -> None:
        await edge_tts.Communicate(text, voice).save(str(mp3))

    try:
        asyncio.run(synthesize())
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), "-ar", "16000", "-ac", "1", str(destination)],
            check=True,
        )
        mp3.unlink(missing_ok=True)
        print(f"synthesised {destination.name}")
    except Exception as exc:  # noqa: BLE001 - fallback is the point
        print(f"tts failed ({exc}); writing silent {destination.name}", file=sys.stderr)
        _silence(destination)


def _silence(destination: Path, seconds: float = 9.0, rate: int = 16000) -> None:
    """A faint tone, not pure silence: some pipelines reject all-zero audio."""
    with wave.open(str(destination), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        frames = bytearray()
        for index in range(int(seconds * rate)):
            sample = int(200 * math.sin(2 * math.pi * 120 * index / rate))
            frames += struct.pack("<h", sample)
        handle.writeframes(bytes(frames))


if __name__ == "__main__":
    raise SystemExit(main())
