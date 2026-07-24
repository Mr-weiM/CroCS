"""Unified data interface for comparison experiments.

Loads T1 building masks + T2 images from existing CroCS data directories,
sharing the same format as BuildingChangeDataset.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from crocs.data.polygon_utils import rasterize_polygons


@dataclass
class ComparisonSample:
    """A single patch ready for change detection comparison.

    Attributes:
        patch_id: Unique patch identifier within the dataset.
        t1_mask: (H, W, 3) float32 binary building mask replicated across channels.
        t2_image: (H, W, 3) float32 in [0,1] — T2 RGB image.
        change_gt: (H, W) uint8 binary change label, or None if unavailable.
        image_h: Original image height (256 or 512).
        image_w: Original image width (256 or 512).
    """

    patch_id: str
    t1_mask: np.ndarray
    t2_image: np.ndarray
    change_gt: np.ndarray | None
    image_h: int
    image_w: int


def build_t1_mask(
    vector_dir: Path,
    patch_id: str,
    canvas_size: int = 256,
    image_path: Path | None = None,
) -> np.ndarray:
    """Build a 3-channel T1 building mask from GeoJSON vectors.

    Reads the vector file, rasterizes polygons to a binary mask at the given
    canvas size, then replicates to 3 channels. Returns all zeros if the vector
    file is missing or contains no polygons.

    Detects coordinate system automatically: if coordinates have large absolute
    values (>1000), they are treated as geographic and converted to pixel
    coordinates using the image's geotransform.
    """
    for ext in (".geojson", ".json"):
        vec_path = vector_dir / f"{patch_id}{ext}"
        if vec_path.exists():
            break
    else:
        return np.zeros((canvas_size, canvas_size, 3), dtype=np.float32)

    with open(vec_path) as f:
        data = json.load(f)

    features = data.get("features", [])
    if not features:
        return np.zeros((canvas_size, canvas_size, 3), dtype=np.float32)

    # Detect coordinate system from first point
    sample_coords = None
    for feat in features:
        geom = feat.get("geometry")
        if geom is None:
            continue
        coords = geom.get("coordinates", [])
        # Recursively unwrap nested coordinate lists to find first [x, y] pair
        item = coords
        while isinstance(item, (list, tuple)) and len(item) > 0:
            if len(item) >= 2 and isinstance(item[0], (int, float)) and isinstance(item[1], (int, float)):
                sample_coords = item[:2]
                break
            item = item[0]
        if sample_coords is not None:
            break

    needs_geo_transform = (
        sample_coords is not None
        and abs(sample_coords[0]) > 1000
        and image_path is not None
    )

    if needs_geo_transform:
        return _build_mask_from_geo(features, image_path, canvas_size)

    # Pixel coordinates — rasterize directly
    polygons = []
    for feat in features:
        geom = feat.get("geometry")
        if geom is None:
            continue
        geom_type = geom.get("type")
        coords = geom.get("coordinates", [])
        if geom_type == "Polygon" and len(coords) > 0 and len(coords[0]) >= 3:
            polygons.append(torch.from_numpy(np.array(coords[0], dtype=np.float32)))
        elif geom_type == "MultiPolygon":
            for ring in coords:
                if len(ring) > 0 and len(ring[0]) >= 3:
                    polygons.append(torch.from_numpy(np.array(ring[0], dtype=np.float32)))

    if not polygons:
        return np.zeros((canvas_size, canvas_size, 3), dtype=np.float32)

    hist_mask, _ = rasterize_polygons(
        polygons, size=canvas_size, canvas_size=canvas_size
    )
    mask = hist_mask.squeeze(-1).numpy().astype(np.float32)
    return np.repeat(mask[:, :, np.newaxis], 3, axis=-1)


def _build_mask_from_geo(
    features: list,
    image_path: Path,
    canvas_size: int,
) -> np.ndarray:
    """Build mask from geographic coordinates using image geotransform."""
    import rasterio

    mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    with rasterio.open(str(image_path)) as src:
        transform = src.transform
        inv_transform = ~transform

        for feat in features:
            geom = feat.get("geometry")
            if geom is None:
                continue
            geom_type = geom.get("type")
            coords = geom.get("coordinates", [])

            try:
                if geom_type == "Polygon":
                    for ring in coords:
                        pts = np.array(ring)
                        px, py = inv_transform * (pts[:, 0], pts[:, 1])
                        pixel_pts = np.column_stack([px, py]).astype(np.int32)
                        cv2.fillPoly(mask, [pixel_pts], 1)

                elif geom_type == "MultiPolygon":
                    for polygon in coords:
                        for ring in polygon:
                            pts = np.array(ring)
                            px, py = inv_transform * (pts[:, 0], pts[:, 1])
                            pixel_pts = np.column_stack([px, py]).astype(np.int32)
                            cv2.fillPoly(mask, [pixel_pts], 1)
            except Exception:
                continue

    mask_f32 = mask.astype(np.float32)
    return np.repeat(mask_f32[:, :, np.newaxis], 3, axis=-1)


def _find_image_file(image_dir: Path, patch_id: str) -> Path | None:
    """Find an image file for a given patch_id, trying common extensions."""
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"):
        path = image_dir / f"{patch_id}{ext}"
        if path.exists():
            return path
    return None


def load_image(image_dir: Path, patch_id: str, image_path: Path | None = None) -> tuple[np.ndarray, int, int]:
    """Load a T2 image for a patch. Returns (image, H, W).

    Image is always (H, W, 3) float32 in [0,1]. Grayscale images are replicated
    to 3 channels. Supports PNG, JPEG, TIFF, and NPY.
    """
    path = image_path or _find_image_file(image_dir, patch_id)
    if path is None:
        raise FileNotFoundError(f"No image found for {patch_id} in {image_dir}")

    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        import rasterio

        with rasterio.open(str(path)) as src:
            img = src.read()
            img = img.transpose(1, 2, 0)
    elif suffix in (".png", ".jpg", ".jpeg"):
        img = cv2.imread(str(path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif suffix == ".npy":
        img = np.load(str(path))
    else:
        raise ValueError(f"Unsupported image format: {suffix}")

    if img.ndim == 2:
        img = np.repeat(img[:, :, np.newaxis], 3, axis=-1)
    elif img.shape[2] == 1:
        img = np.repeat(img, 3, axis=-1)
    elif img.shape[2] == 4:
        img = img[:, :, :3]

    if img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    elif img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    else:
        img = img.astype(np.float32)

    h, w = img.shape[:2]
    return img, h, w


def load_change_gt(change_dir: Path, patch_id: str) -> np.ndarray | None:
    """Load change ground truth for a patch. Returns (H, W) uint8 or None."""
    for ext in (".png", ".tif", ".tiff", ".npy"):
        path = change_dir / f"{patch_id}{ext}"
        if path.exists():
            break
    else:
        return None

    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        import rasterio

        with rasterio.open(str(path)) as src:
            gt = src.read(1)
    elif suffix == ".png":
        gt = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    elif suffix == ".npy":
        gt = np.load(str(path))
    else:
        return None

    if gt.max() > 1:
        gt = (gt > 128).astype(np.uint8)
    return gt.astype(np.uint8)


def load_split_samples(
    image_dir: str,
    vector_dir: str,
    change_dir: str | None = None,
    max_patches: int | None = None,
) -> list[ComparisonSample]:
    """Load all samples for a data split (train, val, or test).

    Args:
        image_dir: Path to the images/ directory.
        vector_dir: Path to the vectors/ directory (GeoJSON files).
        change_dir: Path to the changes/ directory (optional, test only).
        max_patches: Limit number of patches (for quick smoke tests).

    Returns:
        List of ComparisonSample objects sorted by patch_id.
    """
    img_dir = Path(image_dir)
    vec_dir = Path(vector_dir)
    chg_dir = Path(change_dir) if change_dir else None

    patch_ids = sorted([
        f.stem
        for f in img_dir.iterdir()
        if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy")
    ])

    if max_patches is not None:
        patch_ids = patch_ids[:max_patches]

    samples = []
    for pid in patch_ids:
        img_path = _find_image_file(img_dir, pid)
        t2_image, img_h, img_w = load_image(img_dir, pid, image_path=img_path)
        t1_mask = build_t1_mask(
            vec_dir, pid, canvas_size=max(img_h, img_w), image_path=img_path
        )
        change_gt = load_change_gt(chg_dir, pid) if chg_dir else None
        samples.append(
            ComparisonSample(
                patch_id=pid,
                t1_mask=t1_mask,
                t2_image=t2_image,
                change_gt=change_gt,
                image_h=img_h,
                image_w=img_w,
            )
        )

    return samples
