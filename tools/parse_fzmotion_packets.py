#!/usr/bin/env python3
"""Decode raw FZMotion multicast packets (packets.jsonl) into a flat CSV.

Packet layout follows mocap_fzmotion/docs/fzmotion_wire_protocol.md with the
LMarker correction: each marker occupies 16 bytes (uint32 ID + 3 floats),
not 12. Layout of MotionCaptureData (type 7):

    0    int32   eMessage = 7
    4    uint16  uDataBytes
    6    uint32  uFrameNumber
    10   uint32  uMarkerSets
    14   int32   iMarkerNumber
    18   N x 16  LMarker {uint32 ID, float x, y, z}
    +4   uint32 uRigidSets
    +M x 36  LRigidBody {uint32 ID, float x, y, z, qx, qy, qz, qw, uint32 track}

Rigid-body quaternion is stored as (qx, qy, qz, qw); Python-side we keep the
same order and let consumers construct scipy/np quaternions explicitly.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import struct
from pathlib import Path


def decode_type6(pkt: bytes) -> list[tuple[str, int, tuple[float, float, float]]]:
    entries = []
    count, = struct.unpack_from("<i", pkt, 6)
    off = 10
    for _ in range(count):
        end = pkt.index(b"\x00", off)
        name = pkt[off:end].decode(errors="replace")
        rid, cx, cy, cz = struct.unpack_from("<Ifff", pkt, end + 1)
        entries.append((name, rid, (cx, cy, cz)))
        off = end + 1 + 4 + 12
    return entries


def decode_type7(pkt: bytes) -> dict:
    typ, = struct.unpack_from("<i", pkt, 0)
    if typ != 7:
        raise ValueError(f"not a MotionCaptureData packet: type={typ}")
    nbytes, = struct.unpack_from("<H", pkt, 4)
    frame, = struct.unpack_from("<I", pkt, 6)
    msets, = struct.unpack_from("<I", pkt, 10)
    mnum, = struct.unpack_from("<i", pkt, 14)
    off = 18
    markers = []
    for _ in range(mnum):
        mid, x, y, z = struct.unpack_from("<Ifff", pkt, off)
        markers.append((mid, x, y, z))
        off += 16
    rsets, = struct.unpack_from("<I", pkt, off)
    off += 4
    rigids = []
    for _ in range(rsets):
        rid, x, y, z, qx, qy, qz, qw, track = struct.unpack_from("<I7fi", pkt, off)
        rigids.append((rid, x, y, z, qx, qy, qz, qw, track))
        off += 36
    if off != len(pkt):
        raise ValueError(
            f"packet length mismatch: consumed {off} of {len(pkt)} bytes"
        )
    return {
        "uDataBytes": nbytes,
        "frame": frame,
        "uMarkerSets": msets,
        "markers": markers,
        "rigids": rigids,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", required=True, help="path to packets.jsonl")
    parser.add_argument("--output", required=True, help="output CSV path")
    parser.add_argument("--tags-output", help="optional CSV for TagList entries")
    args = parser.parse_args()

    rows = []
    tag_entries = []
    dropped = 0
    with open(args.packets, encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            typ = rec.get("message_type_le_i32")
            if typ == 6:
                pkt = base64.b64decode(rec["payload_base64"])
                tag_entries.extend(decode_type6(pkt))
                continue
            if typ != 7:
                continue
            pkt = base64.b64decode(rec["payload_base64"])
            try:
                decoded = decode_type7(pkt)
            except ValueError:
                dropped += 1
                continue
            marker = decoded["markers"][0] if decoded["markers"] else (None,) * 4
            rigid_by_id = {r[0]: r for r in decoded["rigids"]}
            r2 = rigid_by_id.get(2)
            r1 = rigid_by_id.get(1)
            rows.append({
                "recv_monotonic_ns": rec["monotonic_ns"],
                "recv_wall_ns": rec["time_ns"],
                "frame": decoded["frame"],
                "marker_id": marker[0],
                "marker_x_m": marker[1],
                "marker_y_m": marker[2],
                "marker_z_m": marker[3],
                "ppt_x_m": r2[1] if r2 else "",
                "ppt_y_m": r2[2] if r2 else "",
                "ppt_z_m": r2[3] if r2 else "",
                "ppt_qx": r2[4] if r2 else "",
                "ppt_qy": r2[5] if r2 else "",
                "ppt_qz": r2[6] if r2 else "",
                "ppt_qw": r2[7] if r2 else "",
                "bota3_x_m": r1[1] if r1 else "",
                "bota3_y_m": r1[2] if r1 else "",
                "bota3_z_m": r1[3] if r1 else "",
                "bota3_qx": r1[4] if r1 else "",
                "bota3_qy": r1[5] if r1 else "",
                "bota3_qz": r1[6] if r1 else "",
                "bota3_qw": r1[7] if r1 else "",
            })

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if args.tags_output:
        with open(args.tags_output, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["name", "rigid_id", "centroid_x_m", "centroid_y_m", "centroid_z_m"])
            for name, rid, (cx, cy, cz) in tag_entries:
                writer.writerow([name, rid, cx, cy, cz])

    print(json.dumps({
        "frames": len(rows),
        "dropped": dropped,
        "tags": [{"name": n, "id": i} for n, i, _ in tag_entries],
        "output": str(out.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
