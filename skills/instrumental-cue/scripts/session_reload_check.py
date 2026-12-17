#!/usr/bin/env python
"""Compare a fresh stereo session bounce to aligned PCM stems, without resampling.

Usage: session_reload_check.py --bounce mix.wav --tracks STEM_DIR [--out receipt.json]
An explicit edge allowance excludes only those frames, never excess tail audio.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bounce", required=True, type=Path)
    ap.add_argument("--tracks", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--tolerance", type=float, default=5e-5)
    ap.add_argument("--edge", type=int, default=0, help="Frames ignored at each edge of stem window")
    args = ap.parse_args()
    if args.edge < 0 or not np.isfinite(args.tolerance) or args.tolerance <= 0:
        ap.error("require nonnegative edge and positive finite tolerance")
    files = sorted(args.tracks.glob("*.wav"))
    if not files or any(f.samefile(args.bounce) for f in files):
        ap.error("supply a folder of stems separate from the bounce")
    n = sf.info(files[0]).frames
    bounce, rate = sf.read(args.bounce, always_2d=True)
    if n <= 2 * args.edge or len(bounce) < n or bounce.shape[1] != 2 or not np.isfinite(bounce).all():
        ap.error("need a nonempty interior and a finite stereo bounce covering every stem")
    total = np.zeros((n, 2))
    for path in files:
        samples, sr = sf.read(path, always_2d=True)
        if sr != rate or samples.shape != total.shape or not np.isfinite(samples).all():
            ap.error(f"mismatched rate, layout, length or invalid data: {path.name}")
        total += samples
    delta = np.abs(total - bounce[:n])
    interior = delta[args.edge:n - args.edge]
    tail = float(np.max(np.abs(bounce[n:]), initial=0))
    peak = float(interior.max())
    signal = float(np.abs(total[args.edge:n - args.edge]).max())
    result = {
        "bounce_frames": len(bounce), "stem_frames": n, "sample_rate": rate,
        "stem_files": [f.name for f in files], "excluded_per_edge": args.edge,
        "max_abs_delta": float(delta.max()), "max_delta_interior": peak,
        "max_delta_first_edge": float(delta[:args.edge].max()) if args.edge else None,
        "max_delta_last_edge": float(delta[-args.edge:].max()) if args.edge else None,
        "max_extra_tail": tail, "signal_peak_interior": signal,
        "rms_delta": float(np.sqrt(np.mean(delta**2))), "tolerance": args.tolerance,
        "passed": signal > args.tolerance and max(peak, tail) < args.tolerance,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
