#!/usr/bin/env python3
"""Render the longest reliable single-frame direction estimates as a contact sheet."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from ball_tracking.a3_d457 import load_d457_sequence
from ball_tracking.rgbd import load_d457_calibration
from ball_tracking.single_frame import ROIBounds, localize_ball_in_roi


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _add_label(tile: np.ndarray, text: str) -> None:
    cv2.putText(
        tile,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        tile,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )


def make_tile(
    image: np.ndarray,
    estimate,
    sequence_number: int,
    crop_half_size: int,
    tile_size: int,
) -> np.ndarray:
    output = image.copy()
    center = np.array([int(round(estimate.u)), int(round(estimate.v))])
    half_extent = max(1, int(round(estimate.streak_major_px * 0.5)))
    for angle, color, thickness in (
        (estimate.orientation_reference_rad, (245, 245, 245), 5),
        (estimate.orientation_rad, (255, 100, 0), 3),
    ):
        axis = np.array([math.cos(angle), math.sin(angle)])
        endpoint_a = tuple(
            int(round(value))
            for value in (center - half_extent * axis)
        )
        endpoint_b = tuple(
            int(round(value))
            for value in (center + half_extent * axis)
        )
        cv2.line(
            output,
            endpoint_a,
            endpoint_b,
            color,
            thickness,
            cv2.LINE_AA,
        )
    cv2.drawMarker(
        output,
        tuple(center),
        (0, 255, 90),
        cv2.MARKER_CROSS,
        24,
        2,
        cv2.LINE_AA,
    )

    x0 = center[0] - crop_half_size
    x1 = center[0] + crop_half_size
    y0 = center[1] - crop_half_size
    y1 = center[1] + crop_half_size
    pad_left = max(0, -x0)
    pad_top = max(0, -y0)
    pad_right = max(0, x1 - output.shape[1])
    pad_bottom = max(0, y1 - output.shape[0])
    crop = output[
        max(0, y0) : min(output.shape[0], y1),
        max(0, x0) : min(output.shape[1], x1),
    ]
    if any((pad_left, pad_top, pad_right, pad_bottom)):
        crop = cv2.copyMakeBorder(
            crop,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(12, 17, 22),
        )
    tile = cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_CUBIC)
    label = (
        f"{sequence_number}  L={estimate.streak_major_px:.1f}px  "
        f"res={estimate.orientation_residual_deg:.2f}deg"
    )
    _add_label(tile, label)
    return tile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--camera-info", required=True)
    parser.add_argument("--observations-3d", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--roi-radius", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--grid-columns", type=int, default=4)
    parser.add_argument("--tile-size", type=int, default=384)
    parser.add_argument("--crop-half-size", type=int, default=100)
    args = parser.parse_args()

    sequence = load_d457_sequence(args.dataset)
    frame_by_sequence = {frame.sequence: frame for frame in sequence.frames}
    calibration = load_d457_calibration(
        args.camera_info,
        depth_scale_m=0.001,
        depth_aligned_to_color=True,
    )
    records = []
    for row in read_rows(Path(args.observations_3d)):
        sequence_number = int(row["sequence"])
        frame = frame_by_sequence.get(sequence_number)
        if frame is None:
            continue
        image = sequence.read_rgb(frame)
        try:
            estimate = localize_ball_in_roi(
                image,
                frame.timestamp_ns,
                ROIBounds.around(
                    float(row["u_px"]),
                    float(row["v_px"]),
                    args.roi_radius,
                    image.shape[1],
                    image.shape[0],
                ),
                calibration,
            )
        except ValueError:
            continue
        if not (estimate.orientation_reliable and estimate.length_reliable):
            continue
        records.append(
            {
                "event_id": row["event_id"],
                "sequence": sequence_number,
                "image": image,
                "estimate": estimate,
            }
        )

    records.sort(
        key=lambda record: record["estimate"].streak_major_px,
        reverse=True,
    )
    selected = records[: args.top_k]
    if len(selected) != args.top_k:
        raise ValueError(
            f"requested {args.top_k} reliable frames, found {len(selected)}"
        )
    max_extent = max(
        record["estimate"].streak_major_px for record in selected
    )
    crop_half_size = max(
        args.crop_half_size,
        int(math.ceil(0.5 * max_extent + 24.0)),
    )
    tiles = [
        make_tile(
            record["image"],
            record["estimate"],
            record["sequence"],
            crop_half_size,
            args.tile_size,
        )
        for record in selected
    ]
    rows = int(math.ceil(len(tiles) / args.grid_columns))
    sheet = np.full(
        (rows * args.tile_size, args.grid_columns * args.tile_size, 3),
        (12, 17, 22),
        dtype=np.uint8,
    )
    for index, tile in enumerate(tiles):
        row, column = divmod(index, args.grid_columns)
        y0 = row * args.tile_size
        x0 = column * args.tile_size
        sheet[
            y0 : y0 + args.tile_size,
            x0 : x0 + args.tile_size,
        ] = tile

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise ValueError(f"cannot write image: {output}")
    metrics_path = output.with_suffix(".json")
    metrics_path.write_text(
        json.dumps(
            {
                "source": {
                    "dataset": str(Path(args.dataset).resolve()),
                    "observations_3d": str(
                        Path(args.observations_3d).resolve()
                    ),
                    "roi_radius": args.roi_radius,
                    "crop_half_size": crop_half_size,
                },
                "frames": [
                    {
                        "event_id": record["event_id"],
                        "sequence": record["sequence"],
                        "u": record["estimate"].u,
                        "v": record["estimate"].v,
                        "streak_extent_px": record["estimate"].streak_major_px,
                        "motion_delta_px": record["estimate"].blur_length_px,
                        "orientation_residual_deg": (
                            record["estimate"].orientation_residual_deg
                        ),
                        "length_ratio": record["estimate"].streak_length_ratio,
                    }
                    for record in selected
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "image": str(output),
                "metrics": str(metrics_path),
                "frames": len(selected),
                "crop_half_size": crop_half_size,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
