import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from crocs.data.polygon_utils import rasterize_polygons, normalize_polygon, resample_boundary, compute_geometric_features
from crocs.data.augmentation import geometric_augment, color_augment


def _geo_to_pixel(coords: list[list[float]], transform) -> list[list[float]]:
    """Convert GeoJSON coordinates from geographic CRS to pixel [0, 255].

    Uses the GeoTIFF affine transform. GeoJSON [x, y] = [easting, northing].
    """
    pixel_coords = []
    for x, y in coords:
        row, col = rasterio.transform.rowcol(transform, x, y)
        pixel_coords.append([col, row])
    return pixel_coords


def _find_image_files(image_dir: Path) -> list[Path]:
    """Scan for image files, supporting .tif, .tiff, .npy, .png, and .jpg formats."""
    files = []
    for ext in ("*.tif", "*.tiff", "*.npy", "*.png", "*.jpg", "*.jpeg"):
        files.extend(sorted(image_dir.glob(ext)))
    seen = set()
    result = []
    for f in sorted(files):
        if f.stem not in seen:
            seen.add(f.stem)
            result.append(f)
    return result


def _extract_polygons_from_geojson(data: dict) -> list[list[list[float]]]:
    """Extract polygon exterior rings from a GeoJSON FeatureCollection.

    Handles Polygon and MultiPolygon geometry types. Interior rings (holes)
    are ignored — only exterior rings are extracted.
    """
    features = data.get("features", [])
    polygons = []
    for feature in features:
        geom = feature.get("geometry")
        if geom is None:
            continue
        geom_type = geom.get("type")
        coords = geom.get("coordinates", [])

        if geom_type == "Polygon":
            if len(coords) > 0 and len(coords[0]) >= 3:
                polygons.append(coords[0])  # exterior ring only
        elif geom_type == "MultiPolygon":
            for ring in coords:
                if len(ring) > 0 and len(ring[0]) >= 3:
                    polygons.append(ring[0])  # exterior ring of each polygon
    return polygons


def _extract_polygons_from_simple_json(data: dict) -> list[list[list[float]]]:
    """Extract polygons from legacy simple JSON format."""
    polys = data.get("polygons", [])
    return [p for p in polys if len(p) >= 3]


class BuildingChangeDataset(Dataset):
    """Building change detection dataset.

    Data directory structure:
        images/    -> patch_001.tif, patch_002.tif, ...  (256x256x3)
        vectors/   -> patch_001.geojson, ...  (GeoJSON FeatureCollection)
                      or patch_001.json  (legacy {"polygons": [[[x1,y1],...], ...]})
        changes/   -> patch_001.npy, ...  (optional, 256x256 uint8 change ground truth)

    Vector coordinates must be in the same coordinate system as the image pixels.
    """

    def __init__(
        self,
        image_dir: str,
        vector_dir: str,
        change_dir: str | None = None,
        split_patch_ids: list[str] | None = None,
        augment: bool = False,
        labeled_only: bool = False,
        max_samples: int | None = None,
    ):
        self.image_dir = Path(image_dir)
        self.vector_dir = Path(vector_dir)
        self.change_dir = Path(change_dir) if change_dir else None
        self.augment = augment

        image_files = _find_image_files(self.image_dir)
        self.patch_ids = [f.stem for f in image_files]

        if split_patch_ids is not None:
            self.patch_ids = [p for p in self.patch_ids if p in split_patch_ids]

        if labeled_only and self.change_dir is not None:
            # Only keep patches that have an existing change label file
            before = len(self.patch_ids)
            self.patch_ids = [
                p for p in self.patch_ids
                if any((self.change_dir / f"{p}{ext}").exists() for ext in (".tif", ".tiff", ".npy"))
            ]
            if before > len(self.patch_ids):
                import logging
                logging.getLogger("crocs").info(
                    f"labeled_only: filtered {before} -> {len(self.patch_ids)} patches"
                )

        if max_samples is not None and len(self.patch_ids) > max_samples:
            import random
            random.seed(42)
            self.patch_ids = random.sample(self.patch_ids, max_samples)

    def __len__(self) -> int:
        return len(self.patch_ids)

    def _load_image(self, patch_id: str) -> tuple[torch.Tensor, object | None]:
        """Load image and its georeferencing transform. Returns (image, transform)."""
        for ext in (".tif", ".tiff", ".npy", ".png", ".jpg", ".jpeg"):
            path = self.image_dir / f"{patch_id}{ext}"
            if path.exists():
                break
        else:
            raise FileNotFoundError(f"No image found for {patch_id}")

        transform = None

        if path.suffix in (".tif", ".tiff"):
            with rasterio.open(str(path)) as src:
                img = src.read()  # (C, H, W)
                img = img.transpose(1, 2, 0)  # (H, W, C)
                transform = src.transform  # affine transform for geo→pixel

                if img.dtype == np.uint16:
                    img = img.astype(np.float32) / 65535.0
                elif img.dtype == np.uint8:
                    img = img.astype(np.float32) / 255.0
                else:
                    img = img.astype(np.float32)
        elif path.suffix in (".png", ".jpg", ".jpeg"):
            import cv2
            img = cv2.imread(str(path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            transform = None
        else:
            img = np.load(str(path))
            if img.dtype != np.float32:
                img = img.astype(np.float32)

        return torch.from_numpy(img).permute(2, 0, 1), transform

    def _load_polygons(
        self, patch_id: str, transform=None
    ) -> list[torch.Tensor]:
        # Try .geojson first, then .json
        for ext in (".geojson", ".json"):
            path = self.vector_dir / f"{patch_id}{ext}"
            if path.exists():
                break
        else:
            return []

        with open(path) as f:
            data = json.load(f)

        if data.get("type") == "FeatureCollection":
            coords_list = _extract_polygons_from_geojson(data)
        else:
            coords_list = _extract_polygons_from_simple_json(data)

        # Convert geographic → pixel coordinates if transform is available
        if transform is not None:
            coords_list = [
                _geo_to_pixel(c, transform) for c in coords_list
            ]

        polygons = []
        for coords in coords_list:
            poly = torch.tensor(coords, dtype=torch.float32)
            polygons.append(poly)
        return polygons

    def _load_change_gt(self, patch_id: str) -> torch.Tensor | None:
        if self.change_dir is None:
            return None

        # Try multiple extensions: .tif, .tiff, .npy, .png
        for ext in (".tif", ".tiff", ".npy", ".png"):
            path = self.change_dir / f"{patch_id}{ext}"
            if path.exists():
                break
        else:
            return None  # no label file found for any extension

        if path.suffix in (".tif", ".tiff"):
            # Use rasterio for GeoTIFF support (no warnings)
            import rasterio
            with rasterio.open(str(path)) as src:
                gt = src.read(1)  # Read first band (grayscale)

            if gt.max() > 1:
                gt = (gt > 0).astype(np.float32)  # binarize
            else:
                gt = gt.astype(np.float32)
        elif path.suffix == ".png":
            import cv2
            gt = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gt.max() > 1:
                gt = (gt > 0).astype(np.float32)
            else:
                gt = gt.astype(np.float32)
        else:
            # .npy format
            gt = np.load(str(path)).astype(np.float32)

        return torch.from_numpy(gt)

    def __getitem__(self, idx: int) -> dict:
        patch_id = self.patch_ids[idx]

        image, transform = self._load_image(patch_id)
        polygons = self._load_polygons(patch_id, transform=transform)

        if self.augment:
            image, polygons = geometric_augment(image, polygons)
            image = color_augment(image)

        img_h, img_w = image.shape[1], image.shape[2]  # 256 or 512
        hist_mask, owner_map = rasterize_polygons(polygons, size=128, canvas_size=img_w)
        hist_mask = hist_mask.float()

        # Preprocess polygons for encoder: normalize + resample + geometry.
        # This avoids repeating CPU-bound numpy ops each epoch.
        preprocessed = []
        for poly in polygons:
            norm, _ = normalize_polygon(poly)
            preprocessed.append((
                resample_boundary(norm, 64),        # (64, 2) closed boundary
                compute_geometric_features(norm),    # (6,)  scalar features
            ))

        result = {
            "image": image,
            "patch_id": patch_id,
            "polygons_raw": polygons,
            "polygons_preprocessed": preprocessed,
            "hist_mask": hist_mask,
            "owner_map": owner_map,
        }

        change_gt = self._load_change_gt(patch_id)
        if change_gt is not None:
            result["change_gt"] = change_gt

        return result


def collate_fn(batch: list[dict]) -> dict:
    """Custom collate: handle variable-length polygon lists and optional change GT."""
    images = torch.stack([item["image"] for item in batch])
    patch_ids = [item["patch_id"] for item in batch]
    polygons_list = [item["polygons_raw"] for item in batch]
    hist_masks = torch.stack([item["hist_mask"] for item in batch])
    owner_maps = torch.stack([item["owner_map"] for item in batch])

    result = {
        "image": images,
        "patch_id": patch_ids,
        "polygons": polygons_list,
        "polygons_preprocessed": [item["polygons_preprocessed"] for item in batch],
        "hist_mask": hist_masks,
        "owner_map": owner_maps,
    }

    # Handle optional change GT per-item (semi-supervised: some patches
    # have labels, some don't).  Unlabeled items get a zero-filled
    # placeholder so the batch tensor is always the same shape.
    has_change = [("change_gt" in item) for item in batch]
    if any(has_change):
        # Get actual image size from first item that has a change label
        first_gt = next(item["change_gt"] for item in batch if "change_gt" in item)
        H, W = first_gt.shape
        B = len(batch)
        change_gts = torch.zeros(B, 1, H, W)
        for i, item in enumerate(batch):
            if has_change[i]:
                change_gts[i, 0] = item["change_gt"]
        result["change_gt"] = change_gts
        # Bool mask: True for items that actually have labels
        result["has_change_label"] = torch.tensor(has_change)

    return result
