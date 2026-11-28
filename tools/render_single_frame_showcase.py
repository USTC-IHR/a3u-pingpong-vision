#!/usr/bin/env python3
"""Render a polished single-frame localization and uncertainty showcase."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from ball_tracking.a3_d457 import load_d457_sequence  # noqa: E402
from ball_tracking.rgbd import load_d457_calibration  # noqa: E402
from ball_tracking.single_frame import (  # noqa: E402
    ROIBounds,
    SingleFrameEstimate,
    localize_ball_in_roi,
)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def estimate_frame(
    sequence,
    frame_by_sequence: dict,
    calibration,
    sequence_number: int,
    roi_u: float,
    roi_v: float,
    roi_radius: int,
) -> tuple[np.ndarray, SingleFrameEstimate]:
    frame = frame_by_sequence[sequence_number]
    image = sequence.read_rgb(frame)
    depth = sequence.read_depth(frame)
    estimate = localize_ball_in_roi(
        image,
        frame.timestamp_ns,
        ROIBounds.around(
            roi_u,
            roi_v,
            roi_radius,
            image.shape[1],
            image.shape[0],
        ),
        calibration,
        depth,
    )
    return image, estimate


def annotate(
    image: np.ndarray,
    estimate: SingleFrameEstimate,
    crop_half_size: int = 150,
) -> np.ndarray:
    output = image.copy()
    center = (int(round(estimate.u)), int(round(estimate.v)))
    values, vectors = np.linalg.eigh(estimate.covariance_px)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    angle = math.degrees(math.atan2(vectors[1, 0], vectors[0, 0]))
    ellipse_axes = (
        max(2, int(round(estimate.pixel_error_95_major_px))),
        max(2, int(round(estimate.pixel_error_95_minor_px))),
    )
    cv2.ellipse(
        output,
        center,
        ellipse_axes,
        angle,
        0,
        360,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )
    if estimate.orientation_reliable and estimate.length_reliable:
        half_extent = max(1, int(round(estimate.streak_major_px * 0.5)))
        major = np.array(
            [
                math.cos(estimate.orientation_rad),
                math.sin(estimate.orientation_rad),
            ]
        )
        reference = np.array(
            [
                math.cos(estimate.orientation_reference_rad),
                math.sin(estimate.orientation_reference_rad),
            ]
        )
        endpoint_a = (
            int(round(center[0] - half_extent * reference[0])),
            int(round(center[1] - half_extent * reference[1])),
        )
        endpoint_b = (
            int(round(center[0] + half_extent * reference[0])),
            int(round(center[1] + half_extent * reference[1])),
        )
        cv2.line(
            output,
            endpoint_a,
            endpoint_b,
            (245, 245, 245),
            4,
            cv2.LINE_AA,
        )
        endpoint_a = (
            int(round(center[0] - half_extent * major[0])),
            int(round(center[1] - half_extent * major[1])),
        )
        endpoint_b = (
            int(round(center[0] + half_extent * major[0])),
            int(round(center[1] + half_extent * major[1])),
        )
        cv2.line(
            output,
            endpoint_a,
            endpoint_b,
            (255, 100, 0),
            2,
            cv2.LINE_AA,
        )
    cv2.drawMarker(
        output,
        center,
        (0, 255, 90),
        cv2.MARKER_CROSS,
        30,
        2,
        cv2.LINE_AA,
    )
    status_color = (0, 255, 90) if estimate.position_3d is not None else (0, 140, 255)
    cv2.circle(output, center, 3, status_color, -1, cv2.LINE_AA)
    x0 = max(0, center[0] - crop_half_size)
    y0 = max(0, center[1] - crop_half_size)
    x1 = min(image.shape[1], center[0] + crop_half_size)
    y1 = min(image.shape[0], center[1] + crop_half_size)
    crop = output[y0:y1, x0:x1]
    side = max(crop.shape[:2])
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    top = (side - crop.shape[0]) // 2
    left = (side - crop.shape[1]) // 2
    canvas[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
    return cv2.resize(canvas, (600, 600), interpolation=cv2.INTER_CUBIC)


def metrics(estimate: SingleFrameEstimate) -> dict:
    return {
        "center": f"({estimate.u:.2f}, {estimate.v:.2f})",
        "motion": f"{estimate.blur_length_px:.2f} px",
        "streak": f"{estimate.streak_major_px:.1f} x {estimate.streak_minor_px:.1f} px",
        "length_check": (
            f"ratio {estimate.streak_length_ratio:.2f} / "
            f"{'OK' if estimate.length_reliable else 'REJECT'}"
        ),
        "pixel_95": (
            f"{estimate.pixel_error_95_major_px:.2f} x "
            f"{estimate.pixel_error_95_minor_px:.2f} px"
        ),
        "confidence": f"{estimate.confidence_2d * 100:.1f}%",
        "orientation": (
            f"sigma {estimate.orientation_sigma_deg:.2f} deg"
            if estimate.orientation_reliable
            else "low confidence"
        ),
        "depth": (
            f"{estimate.depth.depth_m:.3f} m | s={estimate.depth.sigma_m*1000:.2f} mm"
            if estimate.depth is not None
            else "depth unavailable"
        ),
        "position_3d": (
            f"{estimate.position_3d[0]:+.3f} / {estimate.position_3d[1]:+.3f} / "
            f"{estimate.position_3d[2]:+.3f} m"
            if estimate.position_3d is not None
            else "3D rejected"
        ),
        "error_95": (
            f"{estimate.error_95_m*1000:.2f} mm"
            if estimate.error_95_m is not None
            else "not available"
        ),
        "reason": estimate.failure_reason or "3D valid",
    }


def render_poster(
    examples: list[tuple[str, str, np.ndarray, SingleFrameEstimate, str]],
    output: Path,
) -> None:
    fig = plt.figure(figsize=(16, 9), facecolor="#0c1116")
    fig.text(
        0.055,
        0.945,
        "SINGLE-FRAME BALL LOCALIZATION",
        color="#f4f7fa",
        fontsize=27,
        fontweight="bold",
        family="DejaVu Sans",
    )
    fig.text(
        0.055,
        0.914,
        "A 40 mm ball can stretch into a 60 px streak; each frame is an uncertain measurement.",
        color="#91a1af",
        fontsize=12,
    )
    fig.text(
        0.61,
        0.932,
        "No previous frame  |  no temporal filter  |  no prediction",
        color="#37e28b",
        fontsize=9.5,
        family="DejaVu Sans Mono",
    )
    left = 0.045
    width = 0.22
    gap = 0.02
    for index, (title, subtitle, image, estimate, accent) in enumerate(examples):
        x = left + index * (width + gap)
        image_ax = fig.add_axes([x, 0.405, width, 0.42])
        image_ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        image_ax.axis("off")
        image_ax.add_patch(
            Rectangle(
                (0, 0),
                1,
                1,
                transform=image_ax.transAxes,
                fill=False,
                linewidth=2.0,
                edgecolor=accent,
            )
        )
        fig.text(
            x,
            0.372,
            title,
            color=accent,
            fontsize=12,
            fontweight="bold",
            family="DejaVu Sans Mono",
        )
        fig.text(
            x,
            0.349,
            subtitle,
            color="#d8e0e7",
            fontsize=10,
        )
        data = metrics(estimate)
        rows = [
            ("CENTER", data["center"]),
            ("VISIBLE STREAK", data["streak"]),
            ("LENGTH CHECK", data["length_check"]),
            ("MOTION DELTA", data["motion"]),
            ("PIXEL 95%", data["pixel_95"]),
            ("ORIENTATION", data["orientation"]),
            ("CONFIDENCE", data["confidence"]),
            ("DEPTH", data["depth"]),
            ("POSITION 3D", data["position_3d"]),
            ("3D 95% RADIUS", data["error_95"]),
        ]
        y = 0.315
        for key, value in rows:
            fig.text(
                x,
                y,
                key,
                color="#71808d",
                fontsize=7.5,
                family="DejaVu Sans Mono",
            )
            fig.text(
                x + 0.078,
                y,
                value,
                color="#eef3f7" if estimate.position_3d is not None else "#ffc46b",
                fontsize=7.4,
                family="DejaVu Sans Mono",
            )
            y -= 0.0225
        if estimate.position_3d is None:
            fig.text(
                x,
                0.060,
                data["reason"],
                color="#ff9f43",
                fontsize=7.2,
                family="DejaVu Sans Mono",
            )

    fig.text(
        0.045,
        0.078,
        "GREEN CROSS  estimated ball center",
        color="#37e28b",
        fontsize=9,
        family="DejaVu Sans Mono",
    )
    fig.text(
        0.27,
        0.078,
        "YELLOW ELLIPSE  95% image-plane position uncertainty",
        color="#ffdc00",
        fontsize=9,
        family="DejaVu Sans Mono",
    )
    fig.text(
        0.57,
        0.078,
        "WHITE + BLUE  direction; line spans visible streak",
        color="#ffb000",
        fontsize=9,
        family="DejaVu Sans Mono",
    )
    fig.text(
        0.045,
        0.035,
        "Line length is the visible streak extent. MOTION DELTA approximates displacement; 3D is rejected when depth is sparse.",
        color="#8e9ba6",
        fontsize=10,
    )
    fig.savefig(output, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_video(
    output: Path,
    sequence,
    frame_by_sequence: dict,
    calibration,
    rows: list[dict],
) -> None:
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (1280, 720),
    )
    if not writer.isOpened():
        raise ValueError(f"cannot open video writer: {output}")
    for row in rows:
        frame = frame_by_sequence[int(row["sequence"])]
        image = sequence.read_rgb(frame)
        depth = sequence.read_depth(frame)
        estimate = localize_ball_in_roi(
            image,
            frame.timestamp_ns,
            ROIBounds.around(
                float(row["u_px"]),
                float(row["v_px"]),
                45,
                image.shape[1],
                image.shape[0],
            ),
            calibration,
            depth,
        )
        annotated = annotate(image, estimate, crop_half_size=145)
        annotated = cv2.resize(annotated, (720, 720))
        canvas = np.full((720, 1280, 3), (12, 17, 22), dtype=np.uint8)
        canvas[:, :720] = annotated
        cv2.rectangle(canvas, (720, 0), (1279, 719), (20, 27, 34), -1)
        data = metrics(estimate)
        accent = (90, 255, 55) if estimate.position_3d is not None else (80, 170, 255)
        cv2.putText(
            canvas,
            "SINGLE FRAME",
            (760, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (145, 160, 175),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"FRAME {int(row['sequence'])}",
            (760, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.15,
            (240, 245, 250),
            2,
            cv2.LINE_AA,
        )
        texts = [
            ("CENTER", data["center"]),
            ("VISIBLE STREAK", data["streak"]),
            ("LENGTH CHECK", data["length_check"]),
            ("MOTION DELTA", data["motion"]),
            ("PIXEL 95%", data["pixel_95"]),
            ("ORIENTATION", data["orientation"]),
            ("CONFIDENCE", data["confidence"]),
            ("DEPTH", data["depth"]),
            ("POSITION 3D", data["position_3d"]),
            ("3D 95% RADIUS", data["error_95"]),
        ]
        y = 180
        for key, value in texts:
            cv2.putText(
                canvas,
                key,
                (760, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (115, 130, 145),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                value,
                (930, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (235, 240, 245) if estimate.position_3d is not None else (255, 190, 105),
                1,
                cv2.LINE_AA,
            )
            y += 42
        cv2.putText(
            canvas,
            "green: center  yellow: 95% position uncertainty",
            (760, 650),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 190, 200),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "white/blue: visible streak direction / length",
            (760, 685),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 190, 200),
            1,
            cv2.LINE_AA,
        )
        if estimate.position_3d is None:
            cv2.putText(
                canvas,
                data["reason"],
                (760, 610),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 170, 80),
                1,
                cv2.LINE_AA,
            )
        cv2.rectangle(canvas, (720, 0), (722, 719), accent, -1)
        for _ in range(6):
            writer.write(canvas)
    writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-dataset", required=True)
    parser.add_argument("--dynamic-dataset", required=True)
    parser.add_argument("--camera-info", required=True)
    parser.add_argument("--observations-3d", required=True)
    parser.add_argument("--event-id", required=True)
    parser.add_argument("--output-directory", required=True)
    args = parser.parse_args()

    output = Path(args.output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    calibration = load_d457_calibration(
        args.camera_info,
        depth_scale_m=0.001,
        depth_aligned_to_color=True,
    )
    static_sequence = load_d457_sequence(args.static_dataset)
    dynamic_sequence = load_d457_sequence(args.dynamic_dataset)
    static_frames = {frame.sequence: frame for frame in static_sequence.frames}
    dynamic_frames = {frame.sequence: frame for frame in dynamic_sequence.frames}
    rows = [
        row
        for row in read_csv(Path(args.observations_3d))
        if row["event_id"] == args.event_id
    ]
    row_by_sequence = {int(row["sequence"]): row for row in rows}

    examples_specs = [
        ("STATIC / CLEAN", "round target, stable depth", "static", 15, 419.0, 204.0, 28, "#37e28b"),
        ("EARLY MOTION", "moderate streak, valid depth", "dynamic", 745, None, None, 45, "#37b7ff"),
        ("HEAVY / DEPTH LOST", "large streak, sparse depth", "dynamic", 749, None, None, 45, "#ff9f43"),
        ("HEAVY / 3D VALID", "large streak, full depth patch", "dynamic", 748, None, None, 50, "#ffd84d"),
    ]
    examples = []
    latest_estimates = {}
    for title, subtitle, source, sequence_number, fixed_u, fixed_v, radius, accent in examples_specs:
        if source == "static":
            image, estimate = estimate_frame(
                static_sequence,
                static_frames,
                calibration,
                sequence_number,
                fixed_u,
                fixed_v,
                radius,
            )
        else:
            row = row_by_sequence[sequence_number]
            image, estimate = estimate_frame(
                dynamic_sequence,
                dynamic_frames,
                calibration,
                sequence_number,
                float(row["u_px"]),
                float(row["v_px"]),
                radius,
            )
        examples.append(
            (
                title,
                subtitle,
                annotate(image, estimate),
                estimate,
                accent,
            )
        )
        latest_estimates[sequence_number] = estimate.to_dict()
    render_poster(examples, output / "single_frame_uncertainty_poster.png")
    render_video(
        output / "single_frame_uncertainty_demo.mp4",
        dynamic_sequence,
        dynamic_frames,
        calibration,
        rows,
    )
    (output / "single_frame_showcase_metrics.json").write_text(
        json.dumps(
            {
                "examples": {
                    title: {
                        "subtitle": subtitle,
                        "estimate": estimate.to_dict(),
                    }
                    for title, subtitle, _, estimate, _ in examples
                },
                "video_event": args.event_id,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "poster": str(output / "single_frame_uncertainty_poster.png"),
                "video": str(output / "single_frame_uncertainty_demo.mp4"),
                "metrics": str(output / "single_frame_showcase_metrics.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
