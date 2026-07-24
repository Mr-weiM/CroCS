#!/usr/bin/env python3
"""Run all comparison methods on a dataset and print a results table.

Usage:
  # Classical methods only (no training needed):
  python -m crocs.comparison.scripts.run_comparison \
      --image_dir data/zhengzhou/test/images \
      --vector_dir data/zhengzhou/test/vectors \
      --change_dir data/zhengzhou/test/changes \
      --dataset zhengzhou

  # With DSFA (needs training data):
  python -m crocs.comparison.scripts.run_comparison \
      --image_dir data/zhengzhou/test/images \
      --vector_dir data/zhengzhou/test/vectors \
      --change_dir data/zhengzhou/test/changes \
      --dataset zhengzhou \
      --methods dsfa \
      --train_image_dir data/zhengzhou/train/images \
      --train_vector_dir data/zhengzhou/train/vectors \
      --device cuda
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from crocs.comparison.data import load_split_samples
from crocs.comparison.evaluate import MetricsAccumulator, format_metrics_table
from crocs.comparison.methods.classical import cva, pca_kmeans, mad
from crocs.comparison.methods.dcva import DCVAMethod
from crocs.comparison.methods.dsfa import DSFAMethod


METHODS = {
    "cva": cva,
    "pca_kmeans": lambda t1, t2: pca_kmeans(t1, t2, window=5, n_components=5),
    "mad": mad,
}


def get_cache_path(cache_dir: Path, method: str, patch_id: str) -> Path:
    return cache_dir / f"{method}_{patch_id}.npy"


def main():
    parser = argparse.ArgumentParser(
        description="Run comparison methods on change detection data"
    )
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--vector_dir", type=str, required=True)
    parser.add_argument("--change_dir", type=str, default=None)
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset name for cache isolation (e.g. whu, zhengzhou)")
    parser.add_argument("--cache_dir", type=str, default="data/comparison_cache")
    parser.add_argument("--methods", type=str, nargs="+",
                        default=["cva", "pca_kmeans", "mad"])
    parser.add_argument("--max_patches", type=int, default=None)
    parser.add_argument("--no_cache", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    # Training data for methods that need it (DSFA)
    parser.add_argument("--train_image_dir", type=str, default=None)
    parser.add_argument("--train_vector_dir", type=str, default=None)
    # DSFA hyperparams
    parser.add_argument("--dsfa_epochs", type=int, default=30)
    parser.add_argument("--dsfa_lr", type=float, default=1e-3)
    parser.add_argument("--dsfa_filter_empty", action="store_true",
                        help="Filter out train patches with zero buildings for DSFA")
    args = parser.parse_args()

    # Resolve methods
    resolved_methods = dict(METHODS)
    if "dcva" in args.methods:
        resolved_methods["dcva"] = DCVAMethod(device=args.device)

    # Validate
    for m in args.methods:
        if m not in resolved_methods and m != "dsfa":
            print(f"Unknown method: {m}. Available: {list(resolved_methods.keys())}, dsfa")
            sys.exit(1)

    # --- Training phase (DSFA) ---
    if "dsfa" in args.methods:
        if not args.train_image_dir or not args.train_vector_dir:
            print("DSFA requires --train_image_dir and --train_vector_dir")
            sys.exit(1)

        print(f"Loading training patches from {args.train_image_dir} ...")
        train_samples = load_split_samples(
            image_dir=args.train_image_dir,
            vector_dir=args.train_vector_dir,
            max_patches=args.max_patches,
        )
        print(f"  {len(train_samples)} train patches loaded")

        # Filter empty patches (no buildings) for fair comparison with CroCS
        if args.dsfa_filter_empty:
            before = len(train_samples)
            train_samples = [s for s in train_samples if s.t1_mask.max() > 0]
            print(f"  Filtered empty patches: {before} -> {len(train_samples)}")

        dsfa = DSFAMethod(device=args.device, lr=args.dsfa_lr)
        dsfa.fit(train_samples, epochs=args.dsfa_epochs)
        resolved_methods["dsfa"] = dsfa

        # Save trained model for reproducibility
        model_path = Path(args.cache_dir) / args.dataset / "dsfa_model.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dsfa.encoder.state_dict(), str(model_path))
        print(f"  Model saved to {model_path}")

    # --- Evaluation phase ---
    print(f"Loading test patches from {args.image_dir} ...")
    samples = load_split_samples(
        image_dir=args.image_dir,
        vector_dir=args.vector_dir,
        change_dir=args.change_dir,
        max_patches=args.max_patches,
    )
    print(f"  {len(samples)} test patches loaded")

    has_labels = any(s.change_gt is not None for s in samples)

    cache_base = Path(args.cache_dir) / args.dataset
    cache_base.mkdir(parents=True, exist_ok=True)

    accumulators = {m: MetricsAccumulator() for m in args.methods}

    for sample in tqdm(samples, desc="Evaluating"):
        t1 = sample.t1_mask
        t2 = sample.t2_image

        for method_name in args.methods:
            cache_path = get_cache_path(cache_base, method_name, sample.patch_id)

            if not args.no_cache and cache_path.exists():
                pred = np.load(str(cache_path))
            else:
                fn = resolved_methods[method_name]
                pred = fn(t1, t2)
                if not args.no_cache:
                    np.save(str(cache_path), pred)

            if has_labels and sample.change_gt is not None:
                accumulators[method_name].update(pred, sample.change_gt)

    if has_labels:
        results = {m: acc.compute() for m, acc in accumulators.items()}
        print("\n" + format_metrics_table(results))
    else:
        print("\nNo change labels found — metrics not computed.")


if __name__ == "__main__":
    main()
