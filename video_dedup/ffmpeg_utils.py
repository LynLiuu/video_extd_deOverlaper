"""Low-level ffmpeg / ffprobe helpers shared by the detection and concat modules.

This module only contains generic, side-effect-free helpers (apart from running
ffmpeg/ffprobe sub-processes). It has no dependency on the higher level
``overlap`` or ``concat`` modules, keeping the two feature modules decoupled.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional

import numpy as np


class FFmpegError(RuntimeError):
    """Raised when ffmpeg/ffprobe is missing or a command fails."""


def _require_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise FFmpegError(
            f"`{name}` was not found on PATH. Please install ffmpeg "
            f"(which provides both ffmpeg and ffprobe)."
        )
    return path


@dataclass
class VideoInfo:
    """A small subset of stream/format info we actually need."""

    path: str
    fps: float
    duration: float
    width: int
    height: int
    has_audio: bool


def probe_video(path: str) -> VideoInfo:
    """Return basic metadata for ``path`` using ffprobe."""
    ffprobe = _require_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe failed for {path!r}:\n{proc.stderr.strip()}")

    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next(
        (s for s in streams if s.get("codec_type") == "video"), None
    )
    if video_stream is None:
        raise FFmpegError(f"No video stream found in {path!r}.")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    fps = _parse_fraction(video_stream.get("avg_frame_rate")) or _parse_fraction(
        video_stream.get("r_frame_rate")
    )
    if not fps or fps <= 0:
        raise FFmpegError(f"Could not determine frame rate for {path!r}.")

    duration = _parse_float(fmt.get("duration"))
    if duration is None:
        duration = _parse_float(video_stream.get("duration"))
    if duration is None:
        raise FFmpegError(f"Could not determine duration for {path!r}.")

    return VideoInfo(
        path=path,
        fps=fps,
        duration=duration,
        width=int(video_stream.get("width", 0)),
        height=int(video_stream.get("height", 0)),
        has_audio=has_audio,
    )


def _parse_fraction(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        if "/" in value:
            num, den = value.split("/")
            den_f = float(den)
            if den_f == 0:
                return None
            return float(num) / den_f
        return float(value)
    except (ValueError, ZeroDivisionError):
        return None


def _parse_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def extract_gray_frames(
    path: str,
    start: float,
    duration: float,
    fps: float,
    width: int,
    height: int,
) -> np.ndarray:
    """Extract a window of frames as a normalized grayscale numpy array.

    Returns an array of shape ``(n_frames, height, width)`` with dtype
    ``float32`` in the range ``[0, 1]``. Frames are resampled to ``fps`` and
    rescaled to ``width`` x ``height`` so two clips can be compared cheaply.
    """
    ffmpeg = _require_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-v", "error",
        "-ss", f"{max(0.0, start):.6f}",
        "-i", path,
        "-t", f"{max(0.0, duration):.6f}",
        "-vf", f"fps={fps},scale={width}:{height},format=gray",
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise FFmpegError(
            f"ffmpeg frame extraction failed for {path!r}:\n"
            f"{proc.stderr.decode('utf-8', 'replace').strip()}"
        )

    frame_size = width * height
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    n_frames = raw.size // frame_size
    if n_frames == 0:
        return np.empty((0, height, width), dtype=np.float32)

    raw = raw[: n_frames * frame_size]
    frames = raw.reshape(n_frames, height, width).astype(np.float32) / 255.0
    return frames
