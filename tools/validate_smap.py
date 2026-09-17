#!/usr/bin/env python3
"""Feature-only preflight for the canonical Telemanom SMAP experiment.

This deliberately does NOT open labeled_anomalies.csv.  It checks only train/test
feature availability and shapes so it is safe to run before model fitting under the
strict no-TEST-label tuning protocol.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loaders.load import SMAP_CHANNELS


def resolve_nasa_root(dataset_root: str) -> Path:
    p = Path(dataset_root).expanduser().resolve()
    if p.name.lower() == "nasa":
        return p
    return p / "NASA"


def main() -> None:
    ap = argparse.ArgumentParser("Validate canonical SMAP feature files without reading labels")
    ap.add_argument("--dataset-root", default="./dataset")
    ap.add_argument("--min-window-size", type=int, default=32)
    ap.add_argument(
        "--strict-missing", action="store_true",
        help="Treat missing canonical SMAP train/test files as fatal. By default, missing channels are warned and skipped.",
    )
    args = ap.parse_args()

    if len(SMAP_CHANNELS) != 54 or len(set(SMAP_CHANNELS)) != 54:
        raise RuntimeError(
            f"internal SMAP registry is not canonical: {len(SMAP_CHANNELS)} entries / "
            f"{len(set(SMAP_CHANNELS))} unique"
        )

    nasa = resolve_nasa_root(args.dataset_root)
    train_dir, test_dir = nasa / "train", nasa / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(f"expected {train_dir} and {test_dir}")

    missing_train, missing_test, bad_shapes, dim_mismatch, too_short = [], [], [], [], []
    total_train = total_test = 0
    feature_dims = set()
    for ch in SMAP_CHANNELS:
        tp, vp = train_dir / f"{ch}.npy", test_dir / f"{ch}.npy"
        if not tp.is_file():
            missing_train.append(ch)
        if not vp.is_file():
            missing_test.append(ch)
        if not tp.is_file() or not vp.is_file():
            continue
        tr = np.load(tp, mmap_mode="r")
        te = np.load(vp, mmap_mode="r")
        if tr.ndim != 2 or te.ndim != 2 or min(tr.shape) < 1 or min(te.shape) < 1:
            bad_shapes.append((ch, tuple(tr.shape), tuple(te.shape)))
            continue
        # Telemanom files are [time, features].
        if int(tr.shape[1]) != int(te.shape[1]):
            dim_mismatch.append((ch, int(tr.shape[1]), int(te.shape[1])))
        feature_dims.add((int(tr.shape[1]), int(te.shape[1])))
        total_train += int(tr.shape[0]); total_test += int(te.shape[0])
        if int(tr.shape[0]) < int(args.min_window_size) or int(te.shape[0]) < int(args.min_window_size):
            too_short.append((ch, int(tr.shape[0]), int(te.shape[0])))

    train_names = {p.stem for p in train_dir.glob("*.npy")}
    test_names = {p.stem for p in test_dir.glob("*.npy")}
    extra_paired = sorted((train_names & test_names) - set(SMAP_CHANNELS))

    print("[SMAPFeaturePreflight]")
    print(f"  canonical_channels={len(SMAP_CHANNELS)}")
    missing_any = sorted(set(missing_train) | set(missing_test))
    usable_channels = [ch for ch in SMAP_CHANNELS if ch not in set(missing_any)]
    print(f"  paired_canonical={len(usable_channels)}")
    print(f"  usable_channels={usable_channels}")
    print(f"  total_train_timesteps={total_train} total_test_timesteps={total_test}")
    print(f"  feature_dim_pairs={sorted(feature_dims)}")
    print(f"  extra_paired_noncanonical={extra_paired}")
    if missing_train:
        print(f"  WARNING missing train -> skipped: {missing_train}")
    if missing_test:
        print(f"  WARNING missing test -> skipped: {missing_test}")

    errors = []
    if args.strict_missing and missing_train:
        errors.append(f"missing train: {missing_train}")
    if args.strict_missing and missing_test:
        errors.append(f"missing test: {missing_test}")
    if bad_shapes: errors.append(f"invalid shapes: {bad_shapes}")
    if dim_mismatch: errors.append(f"train/test feature-dim mismatch: {dim_mismatch}")
    if too_short: errors.append(f"shorter than min window {args.min_window_size}: {too_short}")
    if not usable_channels:
        errors.append("no paired canonical SMAP channels remain after missing-file filtering")
    if errors:
        raise RuntimeError("SMAP feature preflight failed; " + "; ".join(errors))
    if missing_any:
        print(
            f"SMAP feature-only preflight: PASS WITH SKIPS "
            f"({len(usable_channels)}/{len(SMAP_CHANNELS)} canonical channels usable; "
            f"skipped={missing_any})"
        )
    else:
        print("SMAP feature-only preflight: PASS")


if __name__ == "__main__":
    main()
