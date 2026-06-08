"""video_dedup — detect overlap between two videos and concatenate them with
frame-level de-duplication.

Two decoupled, independently-callable modules:

* :func:`detect_overlap` (from ``video_dedup.overlap``) — analyse the overlap
  between the tail of video A and the head of video B.
* :func:`concat_dedup` (from ``video_dedup.concat``) — trim the duplicated head
  of video B and produce a single joined video.

A convenience cascade, :func:`process_videos`, wires them together but each
module remains usable on its own.
"""

from __future__ import annotations

from typing import Optional

from .overlap import OverlapResult, detect_overlap, format_overlap_report
from .concat import ConcatResult, concat_dedup

__all__ = [
    "detect_overlap",
    "OverlapResult",
    "format_overlap_report",
    "concat_dedup",
    "ConcatResult",
    "process_videos",
]


def process_videos(
    first_video: str,
    second_video: str,
    output_path: str,
    *,
    fps: float = 24.0,
    max_overlap_seconds: float = 10.0,
    threshold: float = 0.04,
    crf: int = 18,
    preset: str = "medium",
):
    """Cascade: detect the overlap, then concatenate with de-duplication.

    This is a thin convenience wrapper. It first calls :func:`detect_overlap`
    and then feeds the detected ``overlap_seconds`` into :func:`concat_dedup`.
    The two underlying functions stay fully independent.

    Returns:
        A tuple ``(OverlapResult, ConcatResult)``.
    """
    overlap = detect_overlap(
        first_video,
        second_video,
        fps=fps,
        max_overlap_seconds=max_overlap_seconds,
        threshold=threshold,
    )
    concat = concat_dedup(
        first_video,
        second_video,
        output_path,
        overlap_seconds=overlap.overlap_seconds,
        crf=crf,
        preset=preset,
    )
    return overlap, concat
