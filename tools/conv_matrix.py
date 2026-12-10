#!/usr/bin/env python3
"""Drive the convergence measurement protocol and report a table.

The protocol (one "run" = one label):

  1. render the scene with the denoiser OFF and dump every checkpoint frame.
     The LAST checkpoint is the reference: the converged estimate of the
     same estimator, accumulated over the same sample stream.
  2. render the same scene with the denoiser ON, same seed, same frame
     indices. Because the sample stream is keyed by (seed, pixel, frame),
     this run draws exactly the same paths as run 1, so the two runs are
     directly comparable.
  3. evaluate every checkpoint of run 2 against the reference of run 1.

The headline numbers are "frames to reach RMSE <= T" for a few thresholds:
that is what "how fast does it converge" means for a player.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CONV = os.path.join(ROOT, "build", "conv_bench")
EVAL = os.path.join(HERE, "eval_ppm.py")

DEFAULT_CHECKPOINTS = "1,2,3,4,6,8,12,16,24,32,48,64,96,128,192,256,384,512"
THRESHOLDS = (4.0, 2.0, 1.0)


def run(cmd):
    print("$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.stdout:
        print(r.stdout.strip(), flush=True)
    if r.returncode != 0:
        print(r.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"command failed: {' '.join(cmd)}")
    return r.stdout


def measure(label, args, outroot, checkpoints):
    out = os.path.join(outroot, label)
    raw = os.path.join(out, "raw")
    den = os.path.join(out, "den")
    for d in (raw, den):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)

    common = [
        CONV,
        "--scene", args.scene,
        "--width", str(args.width),
        "--height", str(args.height),
        "--spp", str(args.spp),
        "--frames", str(args.frames),
        "--window", str(args.window),
        "--seed", str(args.seed),
        "--gpu", str(args.gpu),
        "--backend", args.backend,
        "--dump-list", checkpoints,
        "--bounces", str(args.bounces),
        "--gi", str(args.gi),
        "--shadows", str(args.shadows),
        "--ao", str(args.ao),
        "--time", str(args.time),
        "--lod", str(args.lod),
        "--far-radius", str(args.far_radius),
    ]
    if args.denoise_strength is not None:
        common += ["--denoise-strength", str(args.denoise_strength)]
    if args.denoise_radius is not None:
        common += ["--denoise-radius", str(args.denoise_radius)]
    if args.denoise_decay is not None:
        common += ["--denoise-decay", str(args.denoise_decay)]

    print(f"--- {label}: raw pass (denoiser off) ---", flush=True)
    run(common + ["--denoise", "0", "--out", raw])
    print(f"--- {label}: delivered pass (denoiser on) ---", flush=True)
    run(common + ["--denoise", "1", "--out", den])

    ref = os.path.join(raw, "f%04d.ppm" % args.frames)
    if not os.path.exists(ref):
        raise SystemExit(f"reference missing: {ref}")

    print(f"--- {label}: evaluating the delivered curve ---", flush=True)
    curve = json.loads(subprocess.run(
        [sys.executable, EVAL, "curve", den, "--ref", ref, "--json"],
        capture_output=True, text=True, check=True).stdout)

    # the raw curve too, so the estimator itself can be compared
    rawcurve = json.loads(subprocess.run(
        [sys.executable, EVAL, "curve", raw, "--ref", ref, "--json"],
        capture_output=True, text=True, check=True).stdout)

    return {"label": label, "ref": ref, "delivered": curve, "raw": rawcurve, "out": out}


def frames_to(curve, threshold, key="rmse"):
    for row in curve:
        if row[key] <= threshold:
            return row["frame"]
    return None


def report(m):
    c = m["delivered"]
    print()
    print(f"=== {m['label']} ===")
    print(f"{'frame':>6} {'rmse':>9} {'mae':>9} {'px>=8':>9} {'noise':>8} {'detail':>8}")
    for row in c:
        print(f"{row['frame']:>6} {row['rmse']:>9.4f} {row['mae']:>9.4f} "
              f"{row['px>=8']:>9d} {row['noise']:>8.4f} {row['detail']:>8.4f}")
    parts = []
    for t in THRESHOLDS:
        f = frames_to(c, t)
        parts.append(f"rmse<={t}: {f if f is not None else '-'}")
    print("  " + "  ".join(parts))
    # noise crossing: the frame where the flat-area residual drops under 0.5
    fn = frames_to(c, 0.5, "noise")
    print(f"  noise<=0.5: {fn if fn is not None else '-'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--outroot", default="/tmp/cv")
    ap.add_argument("--scene", default="demo")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--spp", type=int, default=1)
    ap.add_argument("--frames", type=int, default=512)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--backend", default="dda")
    ap.add_argument("--bounces", type=int, default=6)
    ap.add_argument("--gi", type=int, default=1)
    ap.add_argument("--shadows", type=int, default=1)
    ap.add_argument("--ao", type=int, default=0)
    ap.add_argument("--time", type=float, default=210.0)
    ap.add_argument("--lod", type=int, default=0)
    ap.add_argument("--far-radius", type=int, default=96)
    ap.add_argument("--denoise-strength", type=float, default=None)
    ap.add_argument("--denoise-radius", type=int, default=None)
    ap.add_argument("--denoise-decay", type=float, default=None)
    ap.add_argument("--checkpoints", default=DEFAULT_CHECKPOINTS)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    if not os.path.exists(CONV):
        raise SystemExit(f"missing {CONV}; build the conv_bench target first")
    os.makedirs(args.outroot, exist_ok=True)
    m = measure(args.label, args, args.outroot, args.checkpoints)
    report(m)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(m, f, indent=1)


if __name__ == "__main__":
    main()
