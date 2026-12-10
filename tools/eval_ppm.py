#!/usr/bin/env python3
"""Image metrics for the convergence harness.

Three families of numbers, all on the 8-bit PPM the game actually shows:

  compare REF IMG   how far an image is from a reference (RMSE / MAE / max /
                    how many pixels exceed a threshold)
  noise IMG         the residual noise in FLAT areas only. A pixel counts as
                    flat when its four neighbours are within a few levels of
                    it, so edges and texture do not pollute the number: what
                    is left is sampling noise. This is the "does it look
                    dirty" metric.
  detail IMG        the mean gradient magnitude over strong edges. It drops
                    when the denoiser smears the picture, so it is the guard
                    against "less noise because more blur".
  curve DIR         the convergence curve of a dump directory: for every
                    f*.ppm, the metrics against --ref.

The noise and detail numbers are computed on luminance; the distance numbers
on the raw RGB bytes.

Exit status: 0 always, unless --max-rmse is given and the comparison is
worse than the limit (so it can gate a build).
"""

import argparse
import glob
import os
import re
import sys

import numpy as np

THRESHOLDS = (2, 4, 8, 32)


def read_ppm(path):
    with open(path, "rb") as f:
        data = f.read()
    # header: P6 <w> <h> <maxval>, whitespace separated, '#' comments allowed
    pos = 0
    fields = []
    while len(fields) < 4:
        while pos < len(data) and data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while pos < len(data) and data[pos:pos + 1] != b"\n":
                pos += 1
            continue
        start = pos
        while pos < len(data) and not data[pos:pos + 1].isspace():
            pos += 1
        fields.append(data[start:pos])
    pos += 1
    w, h = int(fields[1]), int(fields[2])
    raw = np.frombuffer(data, dtype=np.uint8, count=w * h * 3, offset=pos)
    return raw.reshape(h, w, 3).astype(np.float64)


def luminance(img):
    return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]


def noise_metric(img, flat_tol=6.0):
    """RMS residual against the median of the four neighbours, in flat areas.

    On a flat patch of a converged image the residual is ~0. On a flat patch
    of a noisy image it is the sampling noise. Edges are excluded by the
    flatness test, so the number does not reward blurring.
    """
    y = luminance(img)
    c = y[1:-1, 1:-1]
    l = y[1:-1, :-2]
    r = y[1:-1, 2:]
    u = y[:-2, 1:-1]
    d = y[2:, 1:-1]
    dev = np.maximum.reduce([np.abs(l - c), np.abs(r - c), np.abs(u - c), np.abs(d - c)])
    flat = dev <= flat_tol
    if not flat.any():
        return float("nan"), 0
    res = c - np.median(np.stack([l, r, u, d]), axis=0)
    return float(np.sqrt((res[flat] ** 2).mean())), int(flat.sum())


def detail_metric(img, edge_tol=32.0):
    """Mean gradient magnitude over strong edges (the sharpness guard)."""
    y = luminance(img)
    gx = np.zeros_like(y)
    gy = np.zeros_like(y)
    gx[:, 1:-1] = (y[:, 2:] - y[:, :-2]) * 0.5
    gy[1:-1, :] = (y[2:, :] - y[:-2, :]) * 0.5
    g = np.hypot(gx, gy)
    edge = g >= edge_tol
    if not edge.any():
        return float("nan"), 0
    return float(g[edge].mean()), int(edge.sum())


def compare(ref, img, thresholds=THRESHOLDS):
    if ref.shape != img.shape:
        raise SystemExit(f"size mismatch: {ref.shape} vs {img.shape}")
    d = img - ref
    absd = np.abs(d)
    out = {
        "rmse": float(np.sqrt((d ** 2).mean())),
        "mae": float(absd.mean()),
        "max": float(absd.max()),
    }
    for t in thresholds:
        out[f"px>={t}"] = int((absd.max(axis=2) >= t).sum())
    out["px"] = int(ref.shape[0] * ref.shape[1])
    return out


def fmt_row(label, m):
    return (f"{label:<14} rmse={m['rmse']:8.4f} mae={m['mae']:8.4f} "
            f"max={m['max']:7.1f} px>=8={m['px>=8']:8d} "
            f"px>=32={m['px>=32']:7d} / {m['px']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["compare", "noise", "detail", "curve"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--ref")
    ap.add_argument("--max-rmse", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.mode == "compare":
        ref, img = read_ppm(args.args[0]), read_ppm(args.args[1])
        m = compare(ref, img)
        n, nflat = noise_metric(img)
        nf, _ = noise_metric(ref)
        d, nedge = detail_metric(img)
        dr, _ = detail_metric(ref)
        if args.json:
            print({"compare": m, "noise": n, "noise_ref": nf,
                   "detail": d, "detail_ref": dr})
        else:
            print(fmt_row("compare", m))
            print(f"noise         = {n:8.4f}   (ref {nf:8.4f})")
            print(f"detail        = {d:8.4f}   (ref {dr:8.4f})")
        if args.max_rmse is not None and m["rmse"] > args.max_rmse:
            return 1
        return 0

    if args.mode == "noise":
        img = read_ppm(args.args[0])
        n, nflat = noise_metric(img)
        d, nedge = detail_metric(img)
        print(f"noise={n:.4f} flat_px={nflat} detail={d:.4f} edge_px={nedge}")
        return 0

    if args.mode == "detail":
        img = read_ppm(args.args[0])
        d, nedge = detail_metric(img)
        print(f"detail={d:.4f} edge_px={nedge}")
        return 0

    # curve
    directory = args.args[0]
    if not args.ref:
        raise SystemExit("curve needs --ref")
    ref = read_ppm(args.ref)
    files = sorted(glob.glob(os.path.join(directory, "f*.ppm")))
    rows = []
    for path in files:
        m = re.search(r"f(\d+)\.ppm$", path)
        frame = int(m.group(1)) if m else 0
        img = read_ppm(path)
        c = compare(ref, img)
        n, _ = noise_metric(img)
        d, _ = detail_metric(img)
        c["frame"] = frame
        c["noise"] = n
        c["detail"] = d
        rows.append(c)
    if args.json:
        import json as _json
        print(_json.dumps(rows))
    else:
        print(f"{'frame':>6} {'rmse':>9} {'mae':>9} {'max':>7} {'px>=8':>9} {'noise':>8} {'detail':>8}")
        for r in rows:
            print(f"{r['frame']:>6} {r['rmse']:>9.4f} {r['mae']:>9.4f} {r['max']:>7.1f} "
                  f"{r['px>=8']:>9d} {r['noise']:>8.4f} {r['detail']:>8.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
