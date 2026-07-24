#!/usr/bin/env python3
"""Generate T1 vector polygon visualizations for comparison figures.

Draws building polygon outlines (red) on a black background. Handles both
pixel coordinates (Zhengzhou) and geographic coordinates via GeoTIFF
transform (WHU).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def _needs_geo_transform(coords_list):
    """Check if coordinates are geographic (large values > 1000)."""
    # Recursively unwrap to find first [x, y]
    item = coords_list
    while isinstance(item, (list, tuple)) and len(item) > 0:
        if len(item) >= 2 and isinstance(item[0], (int, float)):
            return abs(item[0]) > 1000
        item = item[0]
    return False


def _transform_ring(ring, inv_transform):
    pts = np.array(ring)
    px, py = inv_transform * (pts[:, 0], pts[:, 1])
    return np.column_stack([px, py]).astype(np.int32)


def draw_polygon_outlines(height: int, width: int, geojson_path: Path,
                          image_path: Path | None = None,
                          color=(0, 0, 255), thickness: int = 2) -> np.ndarray:
    """Draw polygon outlines on a black canvas. Auto-detects geo vs pixel coords."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    if not geojson_path.exists():
        return canvas

    with open(geojson_path) as f:
        data = json.load(f)

    features = data.get("features", [])
    if not features:
        return canvas

    # Detect coordinate system
    sample = features[0].get("geometry", {}).get("coordinates", [])
    use_geo = _needs_geo_transform(sample)

    inv_transform = None
    if use_geo and image_path is not None and image_path.suffix in ('.tif', '.tiff'):
        import rasterio
        with rasterio.open(str(image_path)) as src:
            inv_transform = ~src.transform

    for feat in features:
        geom = feat.get("geometry", {})
        coords = geom.get("coordinates", [])
        gtype = geom.get("type")

        if gtype == "Polygon":
            for ring in coords:
                pts = _transform_ring(ring, inv_transform) if inv_transform else np.array(ring, dtype=np.int32)
                cv2.polylines(canvas, [pts], True, color, thickness)
        elif gtype == "MultiPolygon":
            for polygon in coords:
                for ring in polygon:
                    pts = _transform_ring(ring, inv_transform) if inv_transform else np.array(ring, dtype=np.int32)
                    cv2.polylines(canvas, [pts], True, color, thickness)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vector_dir", required=True)
    parser.add_argument("--image_dir", required=True,
                        help="Used only to get canvas dimensions")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--color", default="red", choices=["red", "cyan", "white"])
    parser.add_argument("--thickness", type=int, default=2)
    parser.add_argument("--max_patches", type=int, default=None)
    args = parser.parse_args()

    colors = {"red": (0, 0, 255), "cyan": (255, 255, 0), "white": (255, 255, 255)}

    img_dir = Path(args.image_dir)
    vec_dir = Path(args.vector_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    patches = sorted([f.stem for f in
                      list(img_dir.glob("*.png")) + list(img_dir.glob("*.tif")) + list(img_dir.glob("*.tiff"))])
    if args.max_patches:
        patches = patches[:args.max_patches]

    for pid in tqdm(patches, desc="Drawing vectors"):
        # Get canvas size and image path (for geo transform)
        img_path = None
        for ext in (".png", ".tif", ".tiff"):
            p = img_dir / f"{pid}{ext}"
            if p.exists():
                img_path = p
                break

        if img_path.suffix in (".tif", ".tiff"):
            import rasterio
            with rasterio.open(str(img_path)) as src:
                h, w = src.height, src.width
        else:
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]

        vec_path = vec_dir / f"{pid}.geojson"
        canvas = draw_polygon_outlines(h, w, vec_path, img_path,
                                       colors[args.color], args.thickness)
        cv2.imwrite(str(out_dir / f"{pid}_t1.png"), canvas)

    print(f"Done. {len(list(out_dir.glob('*.png')))} images saved to {out_dir}")


if __name__ == "__main__":
    main()
