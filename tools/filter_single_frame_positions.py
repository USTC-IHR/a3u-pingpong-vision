#!/usr/bin/env python3
"""Filter detected frames into accepted single-frame ball positions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


POSITION_FIELDS = [
    "event_id",
    "time_s",
    "sequence",
    "u",
    "v",
    "cov_xx_px",
    "cov_xy_px",
    "cov_yy_px",
    "pixel_error_95_major_px",
    "pixel_error_95_minor_px",
    "area_px",
    "fill_ratio",
    "confidence_2d",
    "depth_m",
    "depth_sigma_m",
    "depth_valid_ratio",
    "position_x_m",
    "position_y_m",
    "position_z_m",
    "error_95_m",
    "status",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def optional_float(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements-csv", required=True, type=Path)
    parser.add_argument("--accepted-events", required=True)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-summary-json", required=True, type=Path)
    parser.add_argument("--min-area-px", type=float, default=10.0)
    parser.add_argument("--max-area-px", type=float, default=1000.0)
    parser.add_argument("--max-axis-aspect", type=float, default=3.0)
    parser.add_argument("--min-fill-ratio", type=float, default=0.35)
    parser.add_argument("--max-seed-shift-px", type=float, default=25.0)
    parser.add_argument(
        "--max-centroid-delta-px",
        type=float,
        default=3.0,
    )
    args = parser.parse_args()

    accepted_events = {
        value.strip()
        for value in args.accepted_events.split(",")
        if value.strip()
    }
    if not accepted_events:
        raise ValueError("at least one accepted event is required")

    rows = read_rows(args.measurements_csv)
    reasons: Counter[str] = Counter()
    accepted = []
    for row in rows:
        if row["event_id"] not in accepted_events:
            reasons["event_not_manually_confirmed"] += 1
            continue
        if row["status"] not in ("valid_2d", "valid_3d"):
            reasons["localization_failed"] += 1
            continue
        area = optional_float(row, "area_px")
        major = optional_float(row, "streak_major_px")
        minor = optional_float(row, "streak_minor_px")
        fill = optional_float(row, "fill_ratio")
        shift = optional_float(row, "center_shift_px")
        centroid_delta = optional_float(row, "centroid_delta_px")
        aspect = (
            max(major, minor) / max(min(major, minor), 1e-9)
            if major is not None and minor is not None
            else None
        )
        if area is None or not args.min_area_px <= area <= args.max_area_px:
            reasons["area_out_of_range"] += 1
            continue
        if aspect is None or aspect > args.max_axis_aspect:
            reasons["axis_aspect_too_large"] += 1
            continue
        if fill is None or fill < args.min_fill_ratio:
            reasons["fill_ratio_too_small"] += 1
            continue
        if shift is None or shift > args.max_seed_shift_px:
            reasons["seed_shift_too_large"] += 1
            continue
        if (
            centroid_delta is None
            or centroid_delta > args.max_centroid_delta_px
        ):
            reasons["independent_centroid_disagrees"] += 1
            continue
        accepted.append({field: row.get(field, "") for field in POSITION_FIELDS})

    accepted.sort(
        key=lambda row: (float(row["time_s"]), row["event_id"])
    )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=POSITION_FIELDS)
        writer.writeheader()
        writer.writerows(accepted)

    event_counts = Counter(row["event_id"] for row in accepted)
    summary = {
        "events": len(event_counts),
        "frames": len(accepted),
        "event_counts": dict(sorted(event_counts.items())),
        "criteria": {
            "manually_confirmed_ball_event": True,
            "localization_success": True,
            "area_px": [args.min_area_px, args.max_area_px],
            "axis_aspect_max": args.max_axis_aspect,
            "fill_ratio_min": args.min_fill_ratio,
            "seed_shift_px_max": args.max_seed_shift_px,
            "independent_color_centroid_delta_px_max": args.max_centroid_delta_px,
            "no_temporal_or_ballistic_filter_used_for_position": True,
        },
        "rejections": dict(sorted(reasons.items())),
        "input_rows": len(rows),
    }
    args.output_summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_csv": str(args.output_csv),
                "output_summary_json": str(args.output_summary_json),
                **summary,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
