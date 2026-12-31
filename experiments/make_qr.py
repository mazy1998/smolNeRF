#!/usr/bin/env python3
"""Generate and byte-for-byte verify a single ISO/IEC 18004 QR code containing
the entire self-contained executable Python + NumPy 3D NeRF `r9_hash_2375b.py`.

Uses `segno` for encoding and `zxing-cpp` for strict byte-for-byte verification
(OpenCV's legacy detector drops dense high-version QR symbols).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import segno
import zxingcpp

ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = ROOT / "submissions" / "r9_hash_2375b.py"
OUT_PATH = ROOT / "assets" / "qr_r9_hash_2375b.png"


def main() -> None:
    raw = SRC_PATH.read_bytes()
    qr = segno.make(raw, error="l", mode="byte")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    qr.save(str(OUT_PATH), scale=6, border=6, dark="#000000", light="#FFFFFF")

    img = cv2.imread(str(OUT_PATH))
    assert img is not None, f"Failed to load {OUT_PATH}"
    results = zxingcpp.read_barcodes(img)
    assert len(results) == 1, f"Expected 1 QR code, got {len(results)}"
    decoded = bytes(results[0].bytes)
    assert decoded == raw, f"Decoded bytes mismatch! len={len(decoded)} vs {len(raw)}"

    mods = qr.symbol_size(border=0)
    h, w = img.shape[:2]
    print(
        f"PASS: QR Version {qr.version}-{qr.error.upper()} | "
        f"{mods[0]}x{mods[1]} modules | {w}x{h} px ({OUT_PATH.stat().st_size:,} B PNG) | "
        f"zxing-cpp byte-exact verified ({len(raw):,} B / 2,953 B V40-L limit, {2953 - len(raw):,} B spare)"
    )


if __name__ == "__main__":
    main()
