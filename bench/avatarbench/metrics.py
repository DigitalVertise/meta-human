"""Artifact metrics.

Every metric is optional. When a metric cannot be computed here, it is recorded
in ``Metrics.unavailable`` with a reason instead of being silently dropped or
faked as zero, so the report can distinguish "bad" from "unmeasured".
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from .models import Metrics


def probe_video(path: Path) -> Metrics:
    """Container-level facts from ffprobe: duration and frame rate."""
    metrics = Metrics()
    if shutil.which("ffprobe") is None:
        metrics.unavailable["fps"] = "ffprobe not installed"
        metrics.unavailable["duration_s"] = "ffprobe not installed"
        return metrics

    try:
        raw = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=avg_frame_rate:format=duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout
        payload = json.loads(raw)
    except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
        metrics.unavailable["fps"] = f"ffprobe failed: {exc}"
        return metrics

    streams = payload.get("streams") or [{}]
    metrics.fps = _parse_rate(streams[0].get("avg_frame_rate"))
    duration = (payload.get("format") or {}).get("duration")
    try:
        metrics.duration_s = float(duration) if duration is not None else None
    except (TypeError, ValueError):
        metrics.duration_s = None
    return metrics


def _parse_rate(value: Optional[str]) -> Optional[float]:
    if not value or "/" not in value:
        return None
    numerator, denominator = value.split("/", 1)
    try:
        num, den = float(numerator), float(denominator)
    except ValueError:
        return None
    return num / den if den else None


def quality_metrics(video: Path, portrait: Path) -> Metrics:
    """Lip-sync and identity metrics, when their models are installed.

    SyncNet and ArcFace are heavyweight optional extras; their absence must not
    stop a run, so this degrades to a recorded reason.
    """
    metrics = Metrics()
    sync = _syncnet(video)
    if sync is None:
        metrics.unavailable["sync_c"] = "syncnet not installed (pip install -r bench/requirements-quality.txt)"
        metrics.unavailable["sync_d"] = "syncnet not installed"
    else:
        metrics.sync_c, metrics.sync_d = sync

    identity = _identity_cosine(video, portrait)
    if identity is None:
        metrics.unavailable["identity_cosine"] = "insightface not installed"
    else:
        metrics.identity_cosine = identity
    return metrics


def _syncnet(video: Path):
    try:
        from syncnet_python.run_pipeline import evaluate  # type: ignore[import-not-found]
    except ImportError:
        return None
    result = evaluate(str(video))
    return float(result["conf"]), float(result["dist"])


def _identity_cosine(video: Path, portrait: Path) -> Optional[float]:
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
        from insightface.app import FaceAnalysis  # type: ignore[import-not-found]
    except ImportError:
        return None

    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=-1)

    reference = _embedding(app, cv2.imread(str(portrait)))
    if reference is None:
        return None

    capture = cv2.VideoCapture(str(video))
    scores = []
    try:
        while len(scores) < 16:
            ok, frame = capture.read()
            if not ok:
                break
            embedding = _embedding(app, frame)
            if embedding is None:
                continue
            scores.append(
                float(
                    np.dot(reference, embedding)
                    / (np.linalg.norm(reference) * np.linalg.norm(embedding))
                )
            )
    finally:
        capture.release()
    return sum(scores) / len(scores) if scores else None


def _embedding(app, image):
    if image is None:
        return None
    faces = app.get(image)
    return faces[0].normed_embedding if faces else None
