#!/usr/bin/env python3
"""Select representative patches with T1 buildings AND changes for visualization."""

import json
import random
from pathlib import Path

import cv2
import numpy as np

random.seed(42)

for dset_name, test_dir in [
    ("zhengzhou", "E:/VIMNet-main/data/zhengzhou/test"),
    ("whu", "E:/VIMNet-main/data/WHU/test"),
]:
    img_dir = Path(test_dir) / "images"
    vec_dir = Path(test_dir) / "vectors"
    chg_dir = Path(test_dir) / "changes"

    candidates = []
    for vf in sorted(vec_dir.glob("*.geojson")):
        pid = vf.stem
        with open(vf) as f:
            data = json.load(f)
        n_features = len(data.get("features", []))
        if n_features == 0:
            continue  # skip empty

        # Check change GT exists and has both classes
        chg_path = None
        for ext in (".png", ".tif", ".tiff"):
            p = chg_dir / f"{pid}{ext}"
            if p.exists():
                chg_path = p
                break
        if chg_path is None:
            continue

        if chg_path.suffix in (".tif", ".tiff"):
            import rasterio
            with rasterio.open(str(chg_path)) as src:
                gt = src.read(1)
        else:
            gt = cv2.imread(str(chg_path), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        gt_bin = (gt > 0).astype(np.uint8)

        n_change = int(gt_bin.sum())
        n_total = gt_bin.size
        change_frac = n_change / n_total
        if change_frac < 0.005 or change_frac > 0.5:
            continue  # skip too little or too much change

        # Compute disappear vs appear ratio from GT + mask
        candidates.append((pid, n_features, change_frac))

    candidates.sort(key=lambda x: x[1], reverse=True)  # more buildings = more interesting
    print(f"\n{dset_name}: {len(candidates)} candidates with buildings + changes")

    # Pick: top 5 by building count, plus 5 random from middle
    selected = candidates[:5] + random.sample(candidates[5:], min(5, len(candidates) - 5))
    for pid, n_bld, chg_frac in selected:
        print(f"  {pid}: {n_bld} buildings, {chg_frac:.2%} change")
