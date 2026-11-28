"""Adapter for the private A3 D457 RGB-D manifest format."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class D457Frame:
    sequence: int
    timestamp_ns: int
    rgb_timestamp_ns: int
    depth_timestamp_ns: int
    rgb_path: Path
    depth_path: Path
    frame_id: str


@dataclass(frozen=True)
class D457Sequence:
    root: Path
    frames: tuple[D457Frame, ...]

    def read_rgb(self, frame: D457Frame) -> np.ndarray:
        image = np.load(frame.rgb_path)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"invalid RGB npy: {frame.rgb_path}")
        return image

    def read_depth(self, frame: D457Frame) -> np.ndarray:
        depth = np.load(frame.depth_path)
        if depth.ndim != 2 or depth.dtype != np.uint16:
            raise ValueError(f"invalid depth npy: {frame.depth_path}")
        return depth

    @property
    def source_offset_ms(self) -> dict[str, float]:
        offsets = np.array(
            [
                (frame.depth_timestamp_ns - frame.rgb_timestamp_ns) / 1e6
                for frame in self.frames
            ]
        )
        return {
            "p50": float(np.quantile(offsets, 0.50)),
            "p95": float(np.quantile(offsets, 0.95)),
            "max": float(np.max(offsets)),
        }


@dataclass(frozen=True)
class D457DetectionRow:
    event_id: str
    sequence: int
    time_s: float
    u_px: float
    v_px: float
    depth_raw: float
    area_px: float


def load_d457_sequence(root: str | Path) -> D457Sequence:
    root = Path(root).resolve()
    manifest = root / "manifest.jsonl"
    if not manifest.is_file():
        raise ValueError(f"D457 manifest not found: {manifest}")
    rows = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_sequence: dict[int, dict[str, dict]] = {}
    for row in rows:
        by_sequence.setdefault(int(row["sequence"]), {})[row["stream"]] = row
    frames = []
    for sequence in sorted(by_sequence):
        pair = by_sequence[sequence]
        if "rgb" not in pair or "depth" not in pair:
            continue
        rgb, depth = pair["rgb"], pair["depth"]
        timestamp_ns = (
            int(rgb["source_stamp_ns"]) + int(depth["source_stamp_ns"])
        ) // 2
        frames.append(
            D457Frame(
                sequence=sequence,
                timestamp_ns=timestamp_ns,
                rgb_timestamp_ns=int(rgb["source_stamp_ns"]),
                depth_timestamp_ns=int(depth["source_stamp_ns"]),
                rgb_path=root / rgb["file"],
                depth_path=root / depth["file"],
                frame_id=str(rgb["frame_id"]),
            )
        )
    if not frames:
        raise ValueError("no paired RGB-D frames in manifest")
    return D457Sequence(root=root, frames=tuple(frames))


def load_observation_rows(path: str | Path) -> tuple[D457DetectionRow, ...]:
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                D457DetectionRow(
                    event_id=row["event_id"],
                    sequence=int(row["sequence"]),
                    time_s=float(row["time_s"]),
                    u_px=float(row["u_px"]),
                    v_px=float(row["v_px"]),
                    depth_raw=float(row["depth_raw"]),
                    area_px=float(row["component_area_px"]),
                )
            )
    return tuple(rows)
