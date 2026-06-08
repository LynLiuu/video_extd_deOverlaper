"""Command-line interface for video_dedup.

Subcommands:
  detect   Only run overlap detection and print the report.
  concat   Only concatenate with a given overlap (frames or seconds).
  process  Cascade: detect overlap then concatenate (default behaviour).

Run as a module:  python -m video_dedup.cli ...
"""

from __future__ import annotations

import argparse
import json
import sys

from . import detect_overlap, concat_dedup, process_videos
from .overlap import format_overlap_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video_dedup",
        description="Detect overlap between two videos and concatenate them "
        "with frame-level de-duplication.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # detect
    p_detect = sub.add_parser("detect", help="Run overlap detection only.")
    p_detect.add_argument("first_video")
    p_detect.add_argument("second_video")
    p_detect.add_argument("--fps", type=float, default=24.0)
    p_detect.add_argument("--max-overlap-seconds", type=float, default=10.0)
    p_detect.add_argument("--threshold", type=float, default=0.04)
    p_detect.add_argument("--json", action="store_true", help="Print JSON.")

    # concat
    p_concat = sub.add_parser("concat", help="Concatenate with a given overlap.")
    p_concat.add_argument("first_video")
    p_concat.add_argument("second_video")
    p_concat.add_argument("output_path")
    p_concat.add_argument("--overlap-frames", type=int, default=0)
    p_concat.add_argument("--overlap-seconds", type=float, default=None)
    p_concat.add_argument("--fps", type=float, default=None)
    p_concat.add_argument("--crf", type=int, default=18)
    p_concat.add_argument("--preset", default="medium")
    p_concat.add_argument("--json", action="store_true", help="Print JSON.")

    # process (cascade)
    p_proc = sub.add_parser("process", help="Detect overlap then concatenate.")
    p_proc.add_argument("first_video")
    p_proc.add_argument("second_video")
    p_proc.add_argument("output_path")
    p_proc.add_argument("--fps", type=float, default=24.0)
    p_proc.add_argument("--max-overlap-seconds", type=float, default=10.0)
    p_proc.add_argument("--threshold", type=float, default=0.04)
    p_proc.add_argument("--crf", type=int, default=18)
    p_proc.add_argument("--preset", default="medium")
    p_proc.add_argument("--json", action="store_true", help="Print JSON.")

    return parser


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "detect":
        result = detect_overlap(
            args.first_video,
            args.second_video,
            fps=args.fps,
            max_overlap_seconds=args.max_overlap_seconds,
            threshold=args.threshold,
        )
        if args.json:
            print(json.dumps(result.as_dict(), indent=2))
        else:
            print(format_overlap_report(result))
        return 0

    if args.command == "concat":
        result = concat_dedup(
            args.first_video,
            args.second_video,
            args.output_path,
            overlap_frames=args.overlap_frames,
            overlap_seconds=args.overlap_seconds,
            fps=args.fps,
            crf=args.crf,
            preset=args.preset,
        )
        if args.json:
            print(json.dumps(result.as_dict(), indent=2))
        else:
            print(
                f"Wrote {result.output_path} "
                f"(trimmed {result.trimmed_frames} frames / "
                f"{result.trimmed_seconds:.3f}s from video 2)."
            )
        return 0

    if args.command == "process":
        overlap, concat = process_videos(
            args.first_video,
            args.second_video,
            args.output_path,
            fps=args.fps,
            max_overlap_seconds=args.max_overlap_seconds,
            threshold=args.threshold,
            crf=args.crf,
            preset=args.preset,
        )
        if args.json:
            print(json.dumps(
                {"overlap": overlap.as_dict(), "concat": concat.as_dict()},
                indent=2,
            ))
        else:
            print(format_overlap_report(overlap))
            print()
            print(
                f"Wrote {concat.output_path} "
                f"(trimmed {concat.trimmed_frames} frames / "
                f"{concat.trimmed_seconds:.3f}s from video 2)."
            )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
