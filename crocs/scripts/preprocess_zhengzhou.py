#!/usr/bin/env python3
"""
Preprocess Zhengzhou_CD dataset for CroCS.

Converts large GeoTIFF + SHP format into CroCS-compatible tiled format:
  - T1 building vectors (SHP, EPSG:4490) → per-tile GeoJSON (pixel coords)
  - T2 imagery (GeoTIFF, EPSG:4490) → 256×256 PNG patches
  - Change labels (SHP, test only) → 256×256 PNG binary masks

Usage:
  python crocs/scripts/preprocess_zhengzhou.py \
      --input_dir Dataset/Zhengzhou_CD \
      --output_dir data/zhengzhou \
      --tile_size 256 \
      --val_ratio 0.2

Output:
  data/zhengzhou/
  ├── train/  (images/ + vectors/)
  ├── val/    (images/ + vectors/)
  └── test/   (images/ + vectors/ + changes/)
"""

import argparse
import json
import random
import warnings
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window
from shapely.geometry import box, shape
from shapely.ops import unary_union
from tqdm import tqdm

try:
    import geopandas as gpd
except ImportError:
    gpd = None


def load_polygon_gdf(shp_path: Path) -> "gpd.GeoDataFrame":
    """Load a shapefile and return a GeoDataFrame with polygon geometries."""
    gdf = gpd.read_file(str(shp_path))
    # Filter to Polygon/MultiPolygon only
    mask = gdf.geometry.apply(lambda g: g is not None and g.geom_type in ("Polygon", "MultiPolygon"))
    gdf = gdf[mask].copy()
    # Drop Z dimension if present
    from shapely import wkb
    gdf["geometry"] = gdf.geometry.apply(lambda g: _drop_z(g))
    return gdf


def _drop_z(geom):
    """Drop Z coordinate from a 3D geometry, returning a 2D version."""
    from shapely.geometry import Polygon, MultiPolygon

    if geom is None:
        return None
    if geom.is_empty:
        return geom

    geom_type = geom.geom_type
    if geom_type == "Polygon":
        exterior = [(x, y) for x, y, *_ in geom.exterior.coords]
        interiors = [
            [(x, y) for x, y, *_ in ring.coords]
            for ring in geom.interiors
        ]
        return Polygon(exterior, interiors)
    elif geom_type == "MultiPolygon":
        return MultiPolygon([_drop_z(p) for p in geom.geoms])
    else:
        return geom


def compute_tile_grid(width: int, height: int, tile_size: int):
    """Generate (col, row, x0, y0) for each tile in a regular grid."""
    tiles = []
    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):
            w = min(tile_size, width - col)
            h = min(tile_size, height - row)
            if w == tile_size and h == tile_size:  # full tiles only
                tiles.append((col, row, col, row))
    return tiles


def get_tile_geo_bounds(
    col: int, row: int, tile_size: int, transform
) -> tuple[float, float, float, float]:
    """Get geographic bounds of a tile from its pixel coordinates and geotransform."""
    left, top = rasterio.transform.xy(transform, row, col)
    right, bottom = rasterio.transform.xy(transform, row + tile_size, col + tile_size)
    return (left, bottom, right, top)  # (minx, miny, maxx, maxy)


def geopolygon_to_pixel_rings(
    geom, tile_bounds: tuple, geo_per_px: tuple, tile_size: int, min_area_px: float = 4.0
) -> list[list[list[float]]]:
    """Clip a single geometry to tile, return list of exterior rings in pixel coords.

    Args:
        geom: shapely Polygon or MultiPolygon in geographic CRS.
        tile_bounds: (minx, miny, maxx, maxy) in geographic coords.
        geo_per_px: (dx, dy) — degrees per pixel.
        tile_size: tile dimension in pixels.
        min_area_px: minimum area in square pixels to keep.

    Returns:
        List of polygons, each as [[x1,y1], [x2,y2], ...] in pixel coords.
    """
    tile_box = box(*tile_bounds)
    minx, miny, maxx, maxy = tile_bounds
    left, bottom, right, top = minx, miny, maxx, maxy

    if not geom.intersects(tile_box):
        return []

    clipped = geom.intersection(tile_box)
    if clipped.is_empty:
        return []

    if clipped.geom_type == "Polygon":
        polys = [clipped]
    elif clipped.geom_type == "MultiPolygon":
        polys = list(clipped.geoms)
    elif clipped.geom_type == "GeometryCollection":
        polys = [g for g in clipped.geoms if g.geom_type == "Polygon"]
    else:
        return []

    results = []
    for poly in polys:
        if poly.is_empty:
            continue
        # Area check: approximate pixel area from geo area
        # geo area in degrees² → m² (rough at ~35°N, 1 deg ≈ 111km)
        geo_area_sq_m = poly.area * (111000 ** 2) * np.cos(np.radians(34.8))
        px_area = geo_area_sq_m / (abs(geo_per_px[0]) * 111000 * abs(geo_per_px[1]) * 111000)
        # Simpler: just compute area in pixel space after conversion
        # We'll filter after conversion

        exterior = list(poly.exterior.coords)
        if len(exterior) < 4:
            continue

        # Drop Z, convert to pixel
        pixel_coords = []
        for x, y, *_ in exterior:
            px = (x - left) / geo_per_px[0]
            py = (top - y) / abs(geo_per_px[1])  # top - y because y increases downward in pixels
            pixel_coords.append([px, py])

        # Filter tiny polygons in pixel space
        if len(pixel_coords) < 3:
            continue

        # Approximate pixel area
        ring = np.array(pixel_coords)
        if _polygon_area_px(ring) < min_area_px:
            continue

        results.append(pixel_coords)

    return results


def _polygon_area_px(coords: np.ndarray) -> float:
    """Compute polygon area in pixel coordinates using shoelace formula."""
    x, y = coords[:, 0], coords[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def polygon_to_geojson(polygons: list[list[list[float]]]) -> dict:
    """Convert list of polygon coordinate lists to a GeoJSON FeatureCollection."""
    features = []
    for coords in polygons:
        if len(coords) < 3:
            continue
        # Close the ring
        if coords[0] != coords[-1]:
            coords = coords + [coords[0]]
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [coords]},
            "properties": {},
        })
    return {"type": "FeatureCollection", "features": features}


def rasterize_change_polygons(
    gdf: "gpd.GeoDataFrame",
    tile_bounds: tuple,
    geo_per_px: tuple,
    tile_size: int,
) -> np.ndarray:
    """Rasterize change polygons within a tile to a binary mask.

    Args:
        gdf: GeoDataFrame with change polygons in geographic CRS.
        tile_bounds: (minx, miny, maxx, maxy) in geographic coords.
        geo_per_px: (dx, dy) — degrees per pixel.
        tile_size: output mask dimension in pixels.

    Returns:
        (tile_size, tile_size) uint8 binary mask (0 or 1).
    """
    mask = np.zeros((tile_size, tile_size), dtype=np.uint8)
    if gdf is None or len(gdf) == 0:
        return mask

    tile_box = box(*tile_bounds)
    minx, miny, maxx, maxy = tile_bounds
    left, bottom, right, top = minx, miny, maxx, maxy
    dx, dy = geo_per_px

    candidates_idx = list(gdf.sindex.intersection(tile_box.bounds))
    if not candidates_idx:
        return mask

    for idx in candidates_idx:
        geom = gdf.iloc[idx].geometry
        if geom is None or geom.is_empty:
            continue
        if not geom.intersects(tile_box):
            continue

        clipped = geom.intersection(tile_box)
        if clipped.is_empty:
            continue

        if clipped.geom_type == "Polygon":
            polys = [clipped]
        elif clipped.geom_type == "MultiPolygon":
            polys = list(clipped.geoms)
        elif clipped.geom_type == "GeometryCollection":
            polys = [g for g in clipped.geoms if g.geom_type == "Polygon"]
        else:
            continue

        for poly in polys:
            if poly.is_empty:
                continue
            exterior = list(poly.exterior.coords)
            if len(exterior) < 3:
                continue

            # Convert to pixel coordinates
            pts = []
            for x, y, *_ in exterior:
                px = int((x - left) / dx)
                py = int((top - y) / abs(dy))
                pts.append([px, py])

            pts_arr = np.array(pts, dtype=np.int32)
            cv2.fillPoly(mask, [pts_arr], 1)

    return mask


def process_tiles(
    image_path: Path,
    gdf_buildings: "gpd.GeoDataFrame",
    output_dir: Path,
    tile_size: int,
    is_test: bool = False,
    gdf_changes: "gpd.GeoDataFrame | None" = None,
    split_type: str = "train",
    split_tile_ids: set | None = None,
    stats: dict | None = None,
):
    """Process all tiles from a GeoTIFF image.

    Args:
        image_path: Path to the GeoTIFF image.
        gdf_buildings: GeoDataFrame of building polygons.
        output_dir: Base output directory (will create split subdirs).
        tile_size: Tile dimension in pixels.
        is_test: If True, write change labels too.
        gdf_changes: GeoDataFrame of change polygons (test only).
        split_type: 'train', 'val', or 'test'.
        split_tile_ids: If set, only process tiles whose ID is in this set.
        stats: Dict to accumulate statistics.
    """
    if stats is None:
        stats = {}

    img_out = output_dir / split_type / "images"
    vec_out = output_dir / split_type / "vectors"
    chg_out = output_dir / split_type / "changes" if is_test else None

    for d in [img_out, vec_out]:
        d.mkdir(parents=True, exist_ok=True)
    if chg_out:
        chg_out.mkdir(parents=True, exist_ok=True)

    with rasterio.open(str(image_path)) as src:
        width, height = src.width, src.height
        transform = src.transform
        # Degrees per pixel (dx positive east, dy negative north for north-up images)
        dx = transform.a   # pixel width in geo units
        dy = transform.e   # pixel height in geo units (negative for north-up)
        geo_per_px = (abs(dx), abs(dy))

        tiles = compute_tile_grid(width, height, tile_size)
        total_tiles = len(tiles)
        kept = 0
        total_buildings = 0

        for col_off, row_off, col, row in tqdm(tiles, desc=f"  {split_type}"):
            tile_id = f"zz_r{row}_c{col}"

            if split_tile_ids is not None and tile_id not in split_tile_ids:
                continue

            # Read image window
            window = Window(col_off, row_off, tile_size, tile_size)
            img = src.read(window=window)  # (C, H, W)
            if img.shape[0] == 1:
                # Grayscale → replicate to 3 channels
                img = np.repeat(img, 3, axis=0)
            img = img.transpose(1, 2, 0)  # (H, W, C)

            # Get tile geo bounds
            left, top_px = rasterio.transform.xy(transform, row_off, col_off)
            right, bottom_px = rasterio.transform.xy(
                transform, row_off + tile_size, col_off + tile_size
            )
            # Tile bounds: (minx, miny, maxx, maxy) = (left, bottom, right, top)
            tile_bounds = (left, bottom_px, right, top_px)

            # Extract building polygons intersecting this tile
            building_polys = []
            if gdf_buildings is not None and len(gdf_buildings) > 0:
                tile_box = box(*tile_bounds)
                candidates_idx = list(gdf_buildings.sindex.intersection(tile_box.bounds))
                for idx in candidates_idx:
                    geom = gdf_buildings.iloc[idx].geometry
                    pixel_polys = geopolygon_to_pixel_rings(
                        geom, tile_bounds, geo_per_px, tile_size
                    )
                    building_polys.extend(pixel_polys)

            has_buildings = len(building_polys) > 0

            # For train: skip tiles with no buildings
            if split_type == "train" and not has_buildings:
                continue

            kept += 1
            total_buildings += len(building_polys)

            # Write image
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(img_out / f"{tile_id}.png"), img_bgr)

            # Write building vectors
            geojson = polygon_to_geojson(building_polys)
            with open(vec_out / f"{tile_id}.geojson", "w") as f:
                json.dump(geojson, f)

            # Write change labels for test
            if is_test and gdf_changes is not None:
                chg_mask = rasterize_change_polygons(
                    gdf_changes, tile_bounds, geo_per_px, tile_size
                )
                cv2.imwrite(str(chg_out / f"{tile_id}.png"), chg_mask * 255)

    if split_type in stats:
        stats[split_type]["kept"] += kept
        stats[split_type]["total_buildings"] += total_buildings
        stats[split_type]["total_tiles"] += total_tiles
    else:
        stats[split_type] = {
            "kept": kept,
            "total_buildings": total_buildings,
            "total_tiles": total_tiles,
        }


def compute_train_val_split(
    image_path: Path,
    gdf_buildings: "gpd.GeoDataFrame",
    tile_size: int,
    val_ratio: float,
    seed: int = 42,
) -> tuple[set, set, dict]:
    """Compute a stratified train/val split at the tile level.

    First pass: enumerate all tiles, count buildings per tile.
    Then perform stratified split based on building count bins.

    Returns:
        (train_ids, val_ids, split_stats)
    """
    random.seed(seed)

    with rasterio.open(str(image_path)) as src:
        width, height = src.width, src.height
        transform = src.transform
        dx = abs(transform.a)
        dy = abs(transform.e)
        geo_per_px = (dx, dy)

        tiles = compute_tile_grid(width, height, tile_size)

        # Count buildings per tile
        tile_records = []
        for col_off, row_off, col, row in tqdm(tiles, desc="  scanning tiles"):
            tile_id = f"zz_r{row}_c{col}"

            left, top_px = rasterio.transform.xy(transform, row_off, col_off)
            right, bottom_px = rasterio.transform.xy(
                transform, row_off + tile_size, col_off + tile_size
            )
            tile_bounds = (left, bottom_px, right, top_px)

            n_buildings = 0
            if gdf_buildings is not None and len(gdf_buildings) > 0:
                tile_box = box(*tile_bounds)
                candidates_idx = list(gdf_buildings.sindex.intersection(tile_box.bounds))
                for idx in candidates_idx:
                    geom = gdf_buildings.iloc[idx].geometry
                    if geom is not None and not geom.is_empty and geom.intersects(tile_box):
                        n_buildings += 1

            tile_records.append((tile_id, n_buildings))

    # Bin tiles by building count for stratification
    def bin_count(n):
        if n == 0:
            return 0
        elif n <= 3:
            return 1
        elif n <= 10:
            return 2
        else:
            return 3

    bins = {}
    for tid, n in tile_records:
        b = bin_count(n)
        bins.setdefault(b, []).append((tid, n))

    train_ids = set()
    val_ids = set()
    split_stats = {"total_tiles": len(tile_records)}

    for b, items in bins.items():
        random.shuffle(items)
        n_val = max(1, int(len(items) * val_ratio))
        val_items = items[:n_val]
        train_items = items[n_val:]
        for tid, _ in train_items:
            train_ids.add(tid)
        for tid, _ in val_items:
            val_ids.add(tid)
        split_stats[f"bin_{b}_total"] = len(items)
        split_stats[f"bin_{b}_train"] = len(train_items)
        split_stats[f"bin_{b}_val"] = len(val_items)

    split_stats["train_tiles"] = len(train_ids)
    split_stats["val_tiles"] = len(val_ids)

    return train_ids, val_ids, split_stats


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess Zhengzhou_CD for CroCS"
    )
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Zhengzhou_CD dataset root")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for CroCS-compatible format")
    parser.add_argument("--tile_size", type=int, default=256,
                        help="Tile size in pixels (default: 256)")
    parser.add_argument("--val_ratio", type=float, default=0.2,
                        help="Validation fraction of train tiles (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    if gpd is None:
        raise ImportError("geopandas is required. Install with: pip install geopandas")

    input_base = Path(args.input_dir)
    output_base = Path(args.output_dir)
    tile_size = args.tile_size

    # ---- Load data ----
    print("Loading data...")
    train_building_path = input_base / "train" / "T1" / "train_2018.shp"
    train_image_path = input_base / "train" / "T2" / "train_2020.tif"
    test_building_path = input_base / "test" / "T1" / "test_2018.shp"
    test_image_path = input_base / "test" / "T2" / "test_2020.tif"
    change_label_path = input_base / "test" / "Lable" / "test_changes.shp"

    print(f"  Loading train buildings: {train_building_path}")
    gdf_train_buildings = load_polygon_gdf(train_building_path)
    print(f"    -> {len(gdf_train_buildings)} polygons")

    print(f"  Loading test buildings: {test_building_path}")
    gdf_test_buildings = load_polygon_gdf(test_building_path)
    print(f"    -> {len(gdf_test_buildings)} polygons")

    print(f"  Loading change labels: {change_label_path}")
    gdf_changes = load_polygon_gdf(change_label_path)
    print(f"    -> {len(gdf_changes)} change polygons")

    # ---- Compute train/val split ----
    print("\nComputing stratified train/val split...")
    train_ids, val_ids, split_stats = compute_train_val_split(
        train_image_path, gdf_train_buildings, tile_size, args.val_ratio, args.seed
    )
    print(f"  Train tiles: {split_stats['train_tiles']}")
    print(f"  Val tiles:   {split_stats['val_tiles']}")
    for k, v in split_stats.items():
        if k.startswith("bin_"):
            print(f"    {k}: {v}")

    # ---- Process tiles ----
    stats = {}

    print("\nProcessing train tiles...")
    process_tiles(
        image_path=train_image_path,
        gdf_buildings=gdf_train_buildings,
        output_dir=output_base,
        tile_size=tile_size,
        is_test=False,
        split_type="train",
        split_tile_ids=train_ids,
        stats=stats,
    )

    print("\nProcessing val tiles...")
    process_tiles(
        image_path=train_image_path,
        gdf_buildings=gdf_train_buildings,
        output_dir=output_base,
        tile_size=tile_size,
        is_test=False,
        split_type="val",
        split_tile_ids=val_ids,
        stats=stats,
    )

    print("\nProcessing test tiles...")
    process_tiles(
        image_path=test_image_path,
        gdf_buildings=gdf_test_buildings,
        output_dir=output_base,
        tile_size=tile_size,
        is_test=True,
        gdf_changes=gdf_changes,
        split_type="test",
        stats=stats,
    )

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for split_name in ["train", "val", "test"]:
        s = stats.get(split_name, {})
        pct = f"{s.get('kept', 0)/s.get('total_tiles', 1)*100:.1f}%"
        print(f"  {split_name:8s}: {s.get('kept', 0):5d} patches kept "
              f"(of {s.get('total_tiles', 0)} total, {pct}) "
              f"| {s.get('total_buildings', 0):5d} buildings")

    # Write metadata
    meta = {
        "source": "Zhengzhou_CD",
        "description": (
            f"Zhengzhou building change detection, {tile_size}×{tile_size} tiles. "
            "Train/val: Zhengzhou north (2018→2020). Test: Zhengzhou south (2018→2020). "
            "0.8m GSD, nadir, EPSG:4490."
        ),
        "tile_size": tile_size,
        "val_ratio": args.val_ratio,
        "stats": stats,
        "split_stats": split_stats,
    }
    with open(output_base / "preprocess_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nMetadata -> {output_base / 'preprocess_meta.json'}")


if __name__ == "__main__":
    main()
