"""Module 2 — Frame-accurate de-duplicated concatenation.

Given two videos and the number of overlapping frames (or seconds), this module
trims the duplicated region from the *head* of the second video and concatenates
both clips into a single output, re-encoding for a frame-accurate cut.

Public entry point: :func:`concat_dedup`. This module is fully decoupled from the
overlap-detection module: it accepts the trim amount as a plain argument so it
can be reused with any detector (or a manually supplied value).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, asdict
from typing import Dict, Optional

from .ffmpeg_utils import FFmpegError, VideoInfo, probe_video, _require_binary


@dataclass
class ConcatResult:
    """Result of a concatenation run."""

    output_path: str
    trimmed_seconds: float
    trimmed_frames: int
    first_video: str
    second_video: str

    def as_dict(self) -> Dict:
        return asdict(self)


def concat_dedup(
    first_video: str,
    second_video: str,
    output_path: str,
    *,
    overlap_frames: int = 0,
    overlap_seconds: Optional[float] = None,
    fps: Optional[float] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    crf: int = 18,
    preset: str = "medium",
) -> ConcatResult:
    """Concatenate two videos, dropping the duplicated head of the second one.

    The amount to drop from the start of ``second_video`` is given either by
    ``overlap_frames`` (combined with a frame rate) or directly by
    ``overlap_seconds`` (which takes precedence when provided).

    Both inputs are re-encoded so the cut is frame-accurate and the two clips
    share identical parameters (resolution / fps / codec), which is required for
    a clean concat. Output resolution / fps default to the first video's.

    Args:
        first_video: Path to the leading video (kept in full).
        second_video: Path to the trailing video (its head is trimmed).
        output_path: Destination file path.
        overlap_frames: Number of duplicated frames at the start of video 2.
        overlap_seconds: Duplicated duration in seconds; overrides frames.
        fps: Output frame rate; defaults to the first video's fps.
        width / height: Output resolution; defaults to the first video's.
        crf: x264 constant rate factor (lower = higher quality).
        preset: x264 preset.

    Returns:
        A :class:`ConcatResult` describing the produced file.
    """
    info_a: VideoInfo = probe_video(first_video)
    info_b: VideoInfo = probe_video(second_video)

    out_fps = fps or info_a.fps
    out_w = width or info_a.width
    out_h = height or info_a.height

    if overlap_seconds is None:
        overlap_seconds = overlap_frames / out_fps if out_fps else 0.0
    trim = max(0.0, min(overlap_seconds, info_b.duration))
    trimmed_frames = int(round(trim * out_fps))

    both_have_audio = info_a.has_audio and info_b.has_audio

    ffmpeg = _require_binary("ffmpeg")

    # Build a single ffmpeg invocation using the concat filter. The second input
    # is trimmed from the head with -ss. Re-encoding guarantees a clean,
    # frame-accurate join even when the inputs differ in codec/params.
    cmd = [ffmpeg, "-v", "error", "-y", "-i", first_video, "-ss", f"{trim:.6f}", "-i", second_video]

    scale_fps = f"scale={out_w}:{out_h},fps={out_fps},setsar=1"
    if both_have_audio:
        filtergraph = (
            f"[0:v]{scale_fps}[v0];[1:v]{scale_fps}[v1];"
            f"[0:a]aresample=async=1[a0];[1:a]aresample=async=1[a1];"
            f"[v0][a0][v1][a1]concat=n=2:v=1:a=1[outv][outa]"
        )
        maps = ["-map", "[outv]", "-map", "[outa]"]
    else:
        filtergraph = (
            f"[0:v]{scale_fps}[v0];[1:v]{scale_fps}[v1];"
            f"[v0][v1]concat=n=2:v=1:a=0[outv]"
        )
        maps = ["-map", "[outv]"]

    cmd += ["-filter_complex", filtergraph, *maps]
    cmd += [
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", preset,
        "-pix_fmt", "yuv420p",
    ]
    if both_have_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += [output_path]

    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise FFmpegError(
            "ffmpeg concat failed:\n"
            + proc.stderr.decode("utf-8", "replace").strip()
        )

    return ConcatResult(
        output_path=output_path,
        trimmed_seconds=trim,
        trimmed_frames=trimmed_frames,
        first_video=first_video,
        second_video=second_video,
    )
