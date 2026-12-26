"""Minimal PNG writer/reader for 8-bit RGB images (stdlib zlib only)."""

from __future__ import annotations

import os
import struct
import zlib

import numpy as np
from numpy.typing import NDArray

from .errors import RenderError

_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_png(image: NDArray[np.uint8]) -> bytes:
    """Encode an (h, w, 3) uint8 RGB image as PNG bytes.

    Raises:
        RenderError: If the array is not (h, w, 3) uint8.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise RenderError(
            f"expected an (h, w, 3) uint8 image, got {image.shape} {image.dtype}"
        )
    h, w, _ = image.shape
    rows = np.concatenate(
        [np.zeros((h, 1), dtype=np.uint8), image.reshape(h, w * 3)], axis=1
    )
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        _SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + _chunk(b"IEND", b"")
    )


def write_png(
    path: str | os.PathLike[str], image: NDArray[np.uint8], *, exclusive: bool = False
) -> None:
    """Write an (h, w, 3) uint8 RGB image to `path`.

    Args:
        path: The file.
        image: The image.
        exclusive: Only as a new file: never replace one.

    Raises:
        FileExistsError: If `exclusive` and `path` exists.
        OSError: If it cannot be written.
    """
    data = encode_png(image)
    with open(path, "xb" if exclusive else "wb") as fh:
        fh.write(data)


def decode_png(data: bytes) -> NDArray[np.uint8]:
    """Decode an 8-bit RGB, non-interlaced PNG with filter type 0 rows.

    This reads back what `encode_png` writes (used by the tests); it is not a
    general PNG decoder.

    Raises:
        RenderError: For anything else.
    """
    if not data.startswith(_SIGNATURE):
        raise RenderError("not a PNG file")
    pos, idat, size = len(_SIGNATURE), b"", (0, 0)
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        tag, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            w, h, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if (depth, colour, interlace) != (8, 2, 0):
                raise RenderError("only 8-bit RGB non-interlaced PNGs are supported")
            size = (h, w)
        elif tag == b"IDAT":
            idat += body
    h, w = size
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(h, w * 3 + 1)
    if rows[:, 0].any():
        raise RenderError("only filter type 0 is supported")
    return rows[:, 1:].reshape(h, w, 3).copy()
