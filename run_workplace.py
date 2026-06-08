"""Workplace runner for video_dedup.

Convenience entry point that wires the fixed ``workplace`` folder layout to the
decoupled :mod:`video_dedup` modules:

    workplace/
      inputVideos/
        videosPart1/   <- put the FIRST (leading) video clip here
        videoPart2/    <- put the SECOND (trailing) video clip here
      outputResults/   <- the joined video + overlap report are written here

It picks the first video file found in each input folder, runs the cascade
(overlap detection -> frame-level de-duplicated concat) and writes:

    outputResults/joined.mp4        the final continuous video
    outputResults/overlap_info.txt  the human-readable overlap report
    outputResults/result.json       machine-readable detection + concat info

Run:  python run_workplace.py [--fps 5] [--threshold 0.04]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from video_dedup import process_videos
from video_dedup.overlap import format_overlap_report

# Fixed folder layout under the project.
_HERE = os.path.dirname(os.path.abspath(__file__))
WORKPLACE = os.path.join(_HERE, "workplace")
PART1_DIR = os.path.join(WORKPLACE, "inputVideos", "videosPart1")
PART2_DIR = os.path.join(WORKPLACE, "inputVideos", "videoPart2")
OUTPUT_DIR = os.path.join(WORKPLACE, "outputResults")

_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".ts", ".wmv"}


def _first_video(folder: str) -> str:
    """Return the single video file inside ``folder`` (sorted, first match)."""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Input folder does not exist: {folder}")
    candidates = sorted(
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if os.path.splitext(name)[1].lower() in _VIDEO_EXTS
        and os.path.isfile(os.path.join(folder, name))
    )
    if not candidates:
        raise FileNotFoundError(f"No video file found in: {folder}")
    return candidates[0]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run video_dedup over the workplace folders.")
    parser.add_argument("--fps", type=float, default=24.0, help="Comparison fps for detection.")
    parser.add_argument("--max-overlap-seconds", type=float, default=10.0)
    parser.add_argument("--threshold", type=float, default=0.04)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--output-name", default="joined.mp4", help="Output video filename.")
    args = parser.parse_args(argv)

    first_video = _first_video(PART1_DIR)
    second_video = _first_video(PART2_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, args.output_name)

    print(f"Video 1 (leading) : {first_video}")
    print(f"Video 2 (trailing): {second_video}")
    print()

    overlap, concat = process_videos(
        first_video,
        second_video,
        output_path,
        fps=args.fps,
        max_overlap_seconds=args.max_overlap_seconds,
        threshold=args.threshold,
        crf=args.crf,
        preset=args.preset,
    )

    report = format_overlap_report(overlap)
    print(report)
    print()
    print(
        f"Wrote {concat.output_path} "
        f"(trimmed {concat.trimmed_frames} frames / "
        f"{concat.trimmed_seconds:.3f}s from video 2)."
    )

    # Persist the overlap info and a machine-readable result next to the video.
    info_path = os.path.join(OUTPUT_DIR, "overlap_info.txt")
    with open(info_path, "w", encoding="utf-8") as f:
        f.write(report + "\n\n")
        f.write(
            f"Output video : {concat.output_path}\n"
            f"Trimmed      : {concat.trimmed_frames} frames "
            f"(~{concat.trimmed_seconds:.3f}s) from the head of video 2\n"
        )

    json_path = os.path.join(OUTPUT_DIR, "result.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {"overlap": overlap.as_dict(), "concat": concat.as_dict()},
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Wrote {info_path}")
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
