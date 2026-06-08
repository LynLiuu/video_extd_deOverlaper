"""Module 1 — Overlap detection.

Detects how much the *end* of the first video overlaps the *beginning* of the
second video, at frame granularity.

Public entry point: :func:`detect_overlap`. This module is fully decoupled from
the concatenation module and can be imported and called on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional

import numpy as np

from .ffmpeg_utils import VideoInfo, extract_gray_frames, probe_video


@dataclass
class OverlapResult:
    """Result of an overlap detection run.

    Attributes:
        overlap_frames: Number of overlapping frames detected (0 if none).
        overlap_seconds: Overlap duration in seconds (at the comparison fps).
        fps: The frame rate used for comparison.
        mean_difference: Mean per-frame difference of the matched region in
            ``[0, 1]`` (lower means a better match). ``None`` when no overlap.
        threshold: The difference threshold that was used.
        first_video: Path of the first (leading) video.
        second_video: Path of the second (trailing) video.
    """

    overlap_frames: int
    overlap_seconds: float
    fps: float
    mean_difference: Optional[float]
    threshold: float
    first_video: str
    second_video: str

    def as_dict(self) -> Dict:
        return asdict(self)


def detect_overlap(
    first_video: str,
    second_video: str,
    *,
    fps: float = 24.0,
    max_overlap_seconds: float = 10.0,
    compare_width: int = 64,
    compare_height: int = 36,
    threshold: float = 0.04,
    min_overlap_frames: int = 2,
) -> OverlapResult:
    """Detect the overlap between the end of ``first_video`` and the start of
    ``second_video``.

    The algorithm:

    1. Extract a grayscale frame window (downscaled) from the tail of the first
       video and from the head of the second video, both resampled to ``fps``.
    2. For every candidate overlap length ``k``, compare the last ``k`` frames
       of the first window with the first ``k`` frames of the second window
       using mean absolute difference.
    3. The ``k`` with the *lowest* mean difference is the best alignment. It is
       reported as the overlap only when that difference is below ``threshold``;
       otherwise no overlap is reported.

    Args:
        first_video: Path to the leading video.
        second_video: Path to the trailing video.
        fps: Comparison frame rate. Lower is faster but coarser.
        max_overlap_seconds: Maximum overlap window to consider.
        compare_width / compare_height: Downscaled frame size for comparison.
        threshold: Max mean absolute (normalized) difference to count as a match.
        min_overlap_frames: Minimum frames required to report an overlap.

    Returns:
        An :class:`OverlapResult`. ``overlap_frames == 0`` means no overlap.
    """
    info_a: VideoInfo = probe_video(first_video)
    info_b: VideoInfo = probe_video(second_video)

    window = min(max_overlap_seconds, info_a.duration, info_b.duration)
    if window <= 0:
        return OverlapResult(0, 0.0, fps, None, threshold, first_video, second_video)

    tail_start = max(0.0, info_a.duration - window)
    tail = extract_gray_frames(
        first_video, tail_start, window, fps, compare_width, compare_height
    )
    head = extract_gray_frames(
        second_video, 0.0, window, fps, compare_width, compare_height
    )

    max_k = min(tail.shape[0], head.shape[0])
    best_k = 0
    best_diff: Optional[float] = None

    # Find the alignment with the lowest mean per-frame difference. Comparing
    # the absolute minimum (rather than the first k below a threshold) avoids
    # over-matching on near-static content where many lengths look "good".
    for k in range(min_overlap_frames, max_k + 1):
        a = tail[-k:]
        b = head[:k]
        diff = float(np.mean(np.abs(a - b)))
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best_k = k

    # Only accept the best alignment if it is actually a good match.
    if best_diff is None or best_diff > threshold:
        return OverlapResult(
            0, 0.0, fps, best_diff, threshold, first_video, second_video
        )

    return OverlapResult(
        overlap_frames=best_k,
        overlap_seconds=best_k / fps if best_k else 0.0,
        fps=fps,
        mean_difference=best_diff,
        threshold=threshold,
        first_video=first_video,
        second_video=second_video,
    )


def format_overlap_report(result: OverlapResult) -> str:
    """Render a human-readable one-paragraph report for an OverlapResult."""
    lines = [
        "=== Overlap Detection Report ===",
        f"First  video : {result.first_video}",
        f"Second video : {result.second_video}",
        f"Compare fps  : {result.fps}",
        f"Threshold    : {result.threshold}",
    ]
    if result.overlap_frames > 0:
        lines += [
            f"Overlap      : {result.overlap_frames} frames "
            f"(~{result.overlap_seconds:.3f}s)",
            f"Mean diff    : {result.mean_difference:.5f}",
        ]
    else:
        lines.append("Overlap      : none detected")
    return "\n".join(lines)
