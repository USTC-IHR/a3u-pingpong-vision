#!/usr/bin/env python3
"""Summarize accepted single-frame positions without temporal or ballistic fitting."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else None


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=float)
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "p50": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions-csv", required=True, type=Path)
    parser.add_argument("--measurements-csv", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    args = parser.parse_args()

    positions = read_rows(args.positions_csv)
    measurements = read_rows(args.measurements_csv)
    measurement_by_key = {
        (row["event_id"], row["sequence"]): row for row in measurements
    }
    output = args.output_directory.resolve()
    output.mkdir(parents=True, exist_ok=True)

    per_frame = []
    by_event: dict[str, list[dict]] = defaultdict(list)
    for row in positions:
        key = (row["event_id"], row["sequence"])
        source = measurement_by_key.get(key, {})
        u = float(row["u"])
        v = float(row["v"])
        centroid_u = number(source, "color_centroid_u")
        centroid_v = number(source, "color_centroid_v")
        covariance = np.asarray(
            [
                [float(row["cov_xx_px"]), float(row["cov_xy_px"])],
                [float(row["cov_xy_px"]), float(row["cov_yy_px"])],
            ],
            dtype=float,
        )
        cross_u = None if centroid_u is None else u - centroid_u
        cross_v = None if centroid_v is None else v - centroid_v
        cross_norm = (
            None
            if cross_u is None or cross_v is None
            else float(math.hypot(cross_u, cross_v))
        )
        mahalanobis = None
        normalized_95_radius = None
        covered = None
        if cross_u is not None and cross_v is not None:
            delta = np.asarray([cross_u, cross_v], dtype=float)
            squared = float(delta @ np.linalg.solve(covariance, delta))
            mahalanobis = math.sqrt(max(squared, 0.0))
            normalized_95_radius = mahalanobis / math.sqrt(5.991)
            covered = bool(squared <= 5.991)
        record = {
            "event_id": row["event_id"],
            "time_s": float(row["time_s"]),
            "sequence": int(row["sequence"]),
            "u": u,
            "v": v,
            "cross_estimator_delta_u_px": cross_u,
            "cross_estimator_delta_v_px": cross_v,
            "cross_estimator_delta_px": cross_norm,
            "mahalanobis_sigma": mahalanobis,
            "normalized_95_radius": normalized_95_radius,
            "covered_by_visual_95": covered,
            "pixel_error_95_major_px": float(row["pixel_error_95_major_px"]),
            "pixel_error_95_minor_px": float(row["pixel_error_95_minor_px"]),
            "area_px": number(source, "area_px"),
            "fill_ratio": number(source, "fill_ratio"),
            "confidence_2d": number(source, "confidence_2d"),
            "depth_m": number(row, "depth_m"),
            "depth_sigma_m": number(row, "depth_sigma_m"),
            "position_x_m": number(row, "position_x_m"),
            "position_y_m": number(row, "position_y_m"),
            "position_z_m": number(row, "position_z_m"),
            "error_95_m": number(row, "error_95_m"),
        }
        per_frame.append(record)
        by_event[row["event_id"]].append(record)

    output_csv = output / "single_frame_position_metrics.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_frame[0]))
        writer.writeheader()
        writer.writerows(per_frame)

    cross_delta = [
        row["cross_estimator_delta_px"]
        for row in per_frame
        if row["cross_estimator_delta_px"] is not None
    ]
    normalized_radius = [
        row["normalized_95_radius"]
        for row in per_frame
        if row["normalized_95_radius"] is not None
    ]
    covariance_scale = (
        float(np.quantile(normalized_radius, 0.95))
        if normalized_radius
        else None
    )
    event_summary = {}
    for event_id, rows in sorted(by_event.items()):
        event_summary[event_id] = {
            "frames": len(rows),
            "cross_estimator_delta_px": stats(
                [
                    row["cross_estimator_delta_px"]
                    for row in rows
                    if row["cross_estimator_delta_px"] is not None
                ]
            ),
            "pixel_95_coverage": float(
                np.mean(
                    [
                        row["covered_by_visual_95"]
                        for row in rows
                        if row["covered_by_visual_95"] is not None
                    ]
                )
            ),
        }
    summary = {
        "scope": "single-frame visual localization only",
        "uses_temporal_fit": False,
        "uses_ballistic_model": False,
        "events": len(by_event),
        "valid_frames": len(per_frame),
        "event_counts": {
            event_id: len(rows) for event_id, rows in sorted(by_event.items())
        },
        "cross_estimator_note": (
            "Primary shape center minus independent HSV component centroid; "
            "this is image-only agreement, not absolute ground truth."
        ),
        "cross_estimator_delta_px": stats(cross_delta),
        "pixel_95_coverage_cross_estimator": float(
            np.mean(
                [
                    row["covered_by_visual_95"]
                    for row in per_frame
                    if row["covered_by_visual_95"] is not None
                ]
            )
        ),
        "covariance_scale_needed_for_95_cross_estimator_coverage": covariance_scale,
        "pixel_error_95_major_px": stats(
            [row["pixel_error_95_major_px"] for row in per_frame]
        ),
        "pixel_error_95_minor_px": stats(
            [row["pixel_error_95_minor_px"] for row in per_frame]
        ),
        "area_px": stats(
            [row["area_px"] for row in per_frame if row["area_px"] is not None]
        ),
        "depth_candidate_frames": sum(
            row["position_x_m"] is not None for row in per_frame
        ),
        "depth_m": stats(
            [row["depth_m"] for row in per_frame if row["depth_m"] is not None]
        ),
        "candidate_3d_error_95_m": stats(
            [row["error_95_m"] for row in per_frame if row["error_95_m"] is not None]
        ),
        "event_metrics": event_summary,
        "absolute_mocap_error_available": False,
        "absolute_mocap_error_reason": (
            "The accepted yellow-ball frames come from the dot-marker recording, "
            "whose exported Mocap stream contains only a static marker. No verified "
            "per-frame ball-center Mocap reference exists for these frames."
        ),
        "per_frame_csv": str(output_csv),
    }
    summary_path = output / "single_frame_position_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    deltas = np.asarray(cross_delta)
    radii = np.asarray(normalized_radius)
    x_major = np.asarray(
        [row["pixel_error_95_major_px"] for row in per_frame],
        dtype=float,
    )
    errors_mm = np.asarray(
        [
            row["error_95_m"] * 1000.0
            for row in per_frame
            if row["error_95_m"] is not None
        ],
        dtype=float,
    )
    figure, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor="#101418")
    for axis in axes:
        axis.set_facecolor("#101418")
        axis.tick_params(colors="#e7edf2")
        axis.grid(color="#33404a", alpha=0.55)
        for spine in axis.spines.values():
            spine.set_color("#53616d")
    axes[0].hist(deltas, bins=24, color="#48d597", edgecolor="#c7ffe7")
    axes[0].set_xlabel("cross-estimator delta (px)", color="white")
    axes[0].set_ylabel("frames", color="white")
    axes[0].set_title("Image-only center agreement", color="white")
    axes[1].scatter(x_major, deltas, s=22, color="#4da8ff", alpha=0.82)
    axes[1].set_xlabel("predicted 95% semi-major (px)", color="white")
    axes[1].set_ylabel("cross-estimator delta (px)", color="white")
    axes[1].set_title("Uncertainty vs observed disagreement", color="white")
    axes[2].hist(
        radii,
        bins=24,
        color="#ffbd45",
        edgecolor="#ffe5ae",
        label="normalized 95% radius",
    )
    axes[2].axvline(1.0, color="#ff5f69", linewidth=2, label="95% boundary")
    axes[2].set_xlabel("Mahalanobis radius / sqrt(5.991)", color="white")
    axes[2].set_ylabel("frames", color="white")
    axes[2].set_title(
        f"Coverage = "
        f"{summary['pixel_95_coverage_cross_estimator']:.1%}",
        color="white",
    )
    axes[2].legend(facecolor="#182028", edgecolor="#53616d", labelcolor="white")
    figure.tight_layout()
    plot_path = output / "single_frame_position_diagnostics.png"
    figure.savefig(
        plot_path,
        dpi=170,
        facecolor=figure.get_facecolor(),
    )
    plt.close(figure)
    print(
        json.dumps(
            {
                "summary_json": str(summary_path),
                "per_frame_csv": str(output_csv),
                "diagnostics_plot": str(plot_path),
                **summary,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
