#!/usr/bin/env python3
"""Render a contact sheet of accepted single-frame ball positions."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ball_tracking.single_frame import _ellipse_axes


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def select_evenly(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    ordered = sorted(rows, key=lambda row: float(row["time_s"]))
    if len(ordered) <= count:
        return ordered
    indices = np.linspace(0, len(ordered) - 1, count).round().astype(int)
    return [ordered[int(index)] for index in sorted(set(indices))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions-csv", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--archive-prefix", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-event", type=int, default=4)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--crop-half-size", type=int, default=74)
    parser.add_argument("--crop-scale", type=float, default=2.4)
    args = parser.parse_args()

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_rows(args.positions_csv):
        grouped[row["event_id"]].append(row)
    selected = []
    for event_id in sorted(grouped):
        selected.extend(select_evenly(grouped[event_id], args.per_event))

    base = args.archive_prefix.rstrip("/") + "/camera/d457/"
    tiles = []
    with zipfile.ZipFile(args.archive) as archive:
        manifest = [
            json.loads(line)
            for line in archive.open(base + "manifest.jsonl")
            if line.strip()
        ]
        rgb_by_sequence = {
            int(row["sequence"]): row
            for row in manifest
            if row["stream"] == "rgb"
        }
        for row in selected:
            sequence = int(row["sequence"])
            rgb_row = rgb_by_sequence.get(sequence)
            if rgb_row is None:
                continue
            image = np.load(io.BytesIO(archive.read(base + rgb_row["file"])))
            u = float(row["u"])
            v = float(row["v"])
            covariance = np.asarray(
                [
                    [float(row["cov_xx_px"]), float(row["cov_xy_px"])],
                    [float(row["cov_xy_px"]), float(row["cov_yy_px"])],
                ],
                dtype=float,
            )
            major, minor, angle = _ellipse_axes(covariance, confidence_95=True)
            center = (int(round(u)), int(round(v)))
            cv2.drawMarker(
                image,
                center,
                (0, 255, 0),
                cv2.MARKER_CROSS,
                24,
                2,
                cv2.LINE_AA,
            )
            cv2.ellipse(
                image,
                center,
                (max(1, int(round(major))), max(1, int(round(minor)))),
                math.degrees(angle),
                0,
                360,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            half = args.crop_half_size
            x0 = max(0, center[0] - half)
            y0 = max(0, center[1] - half)
            x1 = min(image.shape[1], center[0] + half)
            y1 = min(image.shape[0], center[1] + half)
            tile = image[y0:y1, x0:x1]
            tile = cv2.resize(
                tile,
                None,
                fx=args.crop_scale,
                fy=args.crop_scale,
                interpolation=cv2.INTER_NEAREST,
            )
            header_height = 58
            tile = cv2.copyMakeBorder(
                tile,
                header_height,
                0,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(18, 22, 26),
            )
            cv2.putText(
                tile,
                f"{row['event_id']}  #{sequence}  t={float(row['time_s']):.3f}s",
                (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                tile,
                f"predictive 95% semi-axes = ({major:.2f}, {minor:.2f}) px",
                (10, 47),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)

    if not tiles:
        raise ValueError("no frames rendered")
    width = max(tile.shape[1] for tile in tiles)
    height = max(tile.shape[0] for tile in tiles)
    rows = []
    for start in range(0, len(tiles), args.columns):
        row_tiles = tiles[start : start + args.columns]
        padded = []
        for tile in row_tiles:
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            canvas[: tile.shape[0], : tile.shape[1]] = tile
            padded.append(canvas)
        while len(padded) < args.columns:
            padded.append(np.zeros((height, width, 3), dtype=np.uint8))
        rows.append(np.hstack(padded))
    sheet = np.vstack(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), sheet):
        raise RuntimeError(f"failed to write {args.output}")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "events": len(grouped),
                "rendered_frames": len(tiles),
                "uses_temporal_connections": False,
                "uses_ballistic_model": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
