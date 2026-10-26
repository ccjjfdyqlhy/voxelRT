#!/usr/bin/env python3
"""Bake the studio logo into src/studio_logo.h.

    python3 tools/bake_studio_logo.py studio-logo.png
    python3 tools/bake_studio_logo.py --from-legacy

The header holds a row-major run-length encoding of the logo's RGBA pixels
as (count, r, g, b, a) tuples. The colour is baked on purpose: the splash
used to store a single grey per pixel and draw the mark as "white with that
grey as opacity", so a logo that was not flat white lost its tone - a grey
lower half turned into a hole in the card instead of a grey mark. With the
colour in the data every pixel keeps its own shade and its own opacity.

Only the standard library is used (zlib for the PNG), so the tool runs
wherever the game builds.
"""

import argparse
import os
import re
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
HEADER = os.path.join(HERE, os.pardir, "src", "studio_logo.h")

# the splash draws the mark in this colour when the data is white
DEFAULT_RGB = (237, 240, 245)


# --------------------------------------------------------------------- PNG
def read_png(path):
    """Decode an 8-bit RGB/RGBA PNG into (width, height, [(r,g,b,a)...])."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("%s is not a PNG" % path)
    pos = 8
    idat = bytearray()
    width = height = depth = color = None
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, depth, color, _, _, interlace = struct.unpack(
                ">IIBBBBB", body)
            if depth != 8:
                raise ValueError("only 8-bit PNGs are supported")
            if color not in (2, 6):
                raise ValueError("only RGB and RGBA PNGs are supported")
            if interlace:
                raise ValueError("interlaced PNGs are not supported")
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
    if width is None:
        raise ValueError("%s has no IHDR" % path)

    channels = 3 if color == 2 else 4
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    out = bytearray(stride * height)
    prev = bytearray(stride)
    pos = 0
    for y in range(height):
        filt = raw[pos]
        pos += 1
        line = bytearray(raw[pos:pos + stride])
        pos += stride
        if filt == 1:                       # Sub
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif filt == 2:                     # Up
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif filt == 3:                     # Average
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filt == 4:                     # Paeth
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                up = prev[i]
                upleft = prev[i - channels] if i >= channels else 0
                p = left + up - upleft
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - upleft)
                if pa <= pb and pa <= pc:
                    pred = left
                elif pb <= pc:
                    pred = up
                else:
                    pred = upleft
                line[i] = (line[i] + pred) & 0xFF
        elif filt != 0:
            raise ValueError("bad PNG filter %d" % filt)
        out[y * stride:(y + 1) * stride] = line
        prev = line

    pixels = []
    for y in range(height):
        for x in range(width):
            o = y * stride + x * channels
            if channels == 4:
                pixels.append((out[o], out[o + 1], out[o + 2], out[o + 3]))
            else:
                pixels.append((out[o], out[o + 1], out[o + 2], 255))
    return width, height, pixels


# ------------------------------------------------------------------ legacy
def read_legacy(path):
    """Read the old grey-only header back into (width, height, pixels)."""
    with open(path, "r", encoding="utf-8") as fh:
        src = fh.read()
    width = int(re.search(r"STUDIO_LOGO_W\s*=\s*(\d+)", src).group(1))
    height = int(re.search(r"STUDIO_LOGO_H\s*=\s*(\d+)", src).group(1))
    body = src.split("STUDIO_LOGO_RLE[] = {")[1].split("};")[0]
    nums = [int(x) for x in re.findall(r"-?\d+", body)]
    total = width * height
    alpha = [0] * total
    i = p = 0
    while i + 1 < len(nums) and p < total:
        count, grey = nums[i], nums[i + 1]
        i += 2
        count = min(count, total - p)
        for k in range(count):
            alpha[p + k] = grey
        p += count
    r, g, b = DEFAULT_RGB
    pixels = [(r, g, b, a) for a in alpha]
    return width, height, pixels


# ----------------------------------------------------------------- writing
def encode(pixels):
    """Run-length encode the pixel list into (count, r, g, b, a) tuples."""
    runs = []
    for px in pixels:
        if runs and runs[-1][1:] == list(px):
            runs[-1][0] += 1
        else:
            runs.append([1, px[0], px[1], px[2], px[3]])
    return runs


def write_header(width, height, runs, source):
    flat = []
    for run in runs:
        flat.extend(str(v) for v in run)
    lines = []
    for i in range(0, len(flat), 24):
        lines.append("    " + ",".join(flat[i:i + 24]) + ",")
    body = "\n".join(lines)
    values = sum(len(run) for run in runs)
    out = """// Generated from %s and baked into the binary - the image file itself is
// not shipped. %dx%d, run-length encoded in row-major order as
// (count, r, g, b, a) tuples: every pixel keeps its own colour and its own
// opacity, so a logo that is not flat white keeps its tone.
#pragma once
constexpr int STUDIO_LOGO_W = %d;
constexpr int STUDIO_LOGO_H = %d;
static const unsigned short STUDIO_LOGO_RLE[] = {
%s
};
constexpr int STUDIO_LOGO_RLE_LEN = %d;
""" % (source, width, height, width, height, body, values)
    with open(HEADER, "w", encoding="utf-8") as fh:
        fh.write(out)
    print("wrote %s: %dx%d, %d runs, %d values" %
          (HEADER, width, height, len(runs), values))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("png", nargs="?", help="the logo image (RGBA or RGB)")
    ap.add_argument("--from-legacy", action="store_true",
                    help="convert the existing grey-only header in place")
    args = ap.parse_args()

    if args.from_legacy:
        width, height, pixels = read_legacy(HEADER)
        source = "the previous grey-only bake"
    elif args.png:
        width, height, pixels = read_png(args.png)
        source = os.path.basename(args.png)
    else:
        ap.error("give a PNG or --from-legacy")
    write_header(width, height, encode(pixels), source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
