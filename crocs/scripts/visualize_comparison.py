#!/usr/bin/env python3
"""Generate comparison method visualizations for patches selected by CroCS.

For each method, run inference on the mini-dataset patches and generate
color-coded change maps matching CroCS visualize.py format:
  White = TP, Black = TN, Red = FP, Green = FN

Output: {output_dir}/{method_name}/{patch_id}.png
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from crocs.comparison.data import load_split_samples
from crocs.comparison.methods.classical import cva, pca_kmeans, mad
from crocs.comparison.methods.dcva import DCVAMethod


def make_color_map(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Generate color-coded change map.

    White (255,255,255) = TP
    Black (0,0,0)       = TN
    Red   (255,0,0)     = FP
    Green (0,255,0)     = FN
    """
    pred_bool = (pred > 0.5)
    gt_bool = (gt > 0)

    H, W = gt_bool.shape
    result = np.zeros((H, W, 3), dtype=np.uint8)
    # FP: Red
    result[pred_bool & ~gt_bool] = [255, 0, 0]
    # FN: Green
    result[~pred_bool & gt_bool] = [0, 255, 0]
    # TP: White
    result[pred_bool & gt_bool] = [255, 255, 255]
    # TN stays Black

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--vector_dir", required=True)
    parser.add_argument("--change_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--methods", nargs="+", default=["cva", "pca_kmeans", "mad", "dcva"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    # Setup methods
    method_fns = {
        "cva": cva,
        "pca_kmeans": lambda t1, t2: pca_kmeans(t1, t2, window=5, n_components=5),
        "mad": mad,
    }
    if "dcva" in args.methods:
        method_fns["dcva"] = DCVAMethod(device=args.device)

    samples = load_split_samples(
        image_dir=args.image_dir, vector_dir=args.vector_dir,
        change_dir=args.change_dir,
    )
    print(f"Loaded {len(samples)} patches")

    out_base = Path(args.output_dir)
    for m_name in args.methods:
        (out_base / m_name).mkdir(parents=True, exist_ok=True)

    fn = method_fns[args.methods[0]]
    has_labels = [s.change_gt is not None for s in samples]

    for m_name in args.methods:
        fn = method_fns[m_name]
        print(f"\n{'='*40}\n{m_name}\n{'='*40}")
        for s in tqdm(samples, desc=m_name):
            out_path = out_base / m_name / f"{s.patch_id}.png"
            if out_path.exists():
                continue
            pred = fn(s.t1_mask, s.t2_image)
            if s.change_gt is not None:
                color_map = make_color_map(pred, s.change_gt)
            else:
                color_map = np.zeros((s.image_h, s.image_w, 3), dtype=np.uint8)
            cv2.imwrite(str(out_path), cv2.cvtColor(color_map, cv2.COLOR_RGB2BGR))

    print(f"\nDone. Visualizations saved to {out_base}")


if __name__ == "__main__":
    main()
