"""
将 change_label.tif (WHU 测试集变化标签栅格) 转换为高质量 SHP 格式。

算法：
1. rasterio 读取 TIFF → numpy 二值图
2. OpenCV findContours (RETR_EXTERNAL) 提取变化区域轮廓
3. approxPolyDP (Douglas-Peucker) 简化多边形，消除锯齿
4. 面积过滤去除极小噪声碎片
5. 可选：buffer(0) 修复自交多边形 + Shapely simplify 二次平滑
6. Fiona 写出为 SHP (EPSG:32759, WGS84/UTM zone 59S — Christchurch)
"""

import sys
import io

import cv2
import numpy as np
import rasterio
from shapely.geometry import Polygon, mapping
from shapely.validation import make_valid
import fiona
from tqdm import tqdm

# ── 参数 ──────────────────────────────────────────────
INPUT_TIF = r"E:\VIMNet-main\change_label.tif"
OUTPUT_SHP = r"E:\VIMNet-main\change_label.shp"

EPSILON = 0.4          # DP 简化容差 (米)。0.2m像素→0.4m=2px，消除单格锯齿
MIN_AREA = 2.0          # 最小面积 (平方米)，滤除孤立像素噪声
BUFFER_SMOOTH = 0.3      # 轻微 buffer 平滑（米），0=跳过
SIMPLIFY_FINAL = 0.2     # 二次简化容差（米），0=跳过
# ──────────────────────────────────────────────────────

print("1/5 读取 TIFF...")
with rasterio.open(INPUT_TIF) as src:
    profile = src.profile
    transform = src.transform
    crs_wkt = src.crs
    if crs_wkt is None:
        # WHU Christchurch → UTM 59S
        crs_wkt = "EPSG:32759"
        print(f"   WARNING: TIFF has no CRS, assuming {crs_wkt}")
    data = src.read(1)

print(f"   尺寸: {data.shape}, 变化像素: {int((data > 0).sum()):,}")

# 转为 uint8 二值图 (OpenCV 要求)
binary = (data > 0).astype(np.uint8) * 255
del data  # 释放内存

print("2/5 OpenCV findContours 提取轮廓...")
contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# CHAIN_APPROX_SIMPLE 已经做了初步的水平/垂直边压缩
print(f"   原始轮廓数: {len(contours):,}")

# 像素坐标 → 地理坐标的转换函数
def pixel_to_geo(col, row):
    """将像素坐标 (col, row) 转换为地理坐标 (x, y)"""
    x = transform.c + col * transform.a + row * transform.b
    y = transform.f + col * transform.d + row * transform.e
    return x, y

print("3/5 简化 + 坐标转换 + 面积过滤...")
polygons = []
stats = {"total": len(contours), "kept": 0, "removed_small": 0, "removed_invalid": 0}

for contour in tqdm(contours, desc="   处理轮廓"):
    # contour shape: (N, 1, 2) → (col, row) 像素坐标
    coords = contour.squeeze(1)  # (N, 2)

    if len(coords) < 4:
        stats["removed_invalid"] += 1
        continue

    # Douglas-Peucker 简化 (在像素坐标下，容差转为像素)
    epsilon_px = EPSILON / abs(transform.a)  # 米 → 像素
    simplified = cv2.approxPolyDP(coords, epsilon_px, closed=True).squeeze(1)

    if len(simplified) < 4:
        stats["removed_invalid"] += 1
        continue

    # 像素 → 地理坐标
    geo_coords = [pixel_to_geo(c, r) for c, r in simplified]

    # 创建 Shapely 多边形
    try:
        poly = Polygon(geo_coords)
    except Exception:
        stats["removed_invalid"] += 1
        continue

    # 修复自交等问题
    if not poly.is_valid:
        poly = make_valid(poly)
        if poly is None or poly.is_empty:
            stats["removed_invalid"] += 1
            continue
        # make_valid 可能返回 MultiPolygon 或 GeometryCollection
        if poly.geom_type == "GeometryCollection":
            # 只保留其中的 Polygon 部分
            polys = [g for g in poly.geoms if g.geom_type == "Polygon"]
            if not polys:
                stats["removed_invalid"] += 1
                continue
            # 取面积最大的
            poly = max(polys, key=lambda p: p.area)
        elif poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda p: p.area)

    if poly.is_empty or not poly.is_valid:
        stats["removed_invalid"] += 1
        continue

    # 面积过滤
    area = poly.area
    if area < MIN_AREA:
        stats["removed_small"] += 1
        continue

    # 轻微 buffer 平滑 (消除尖角阶梯)
    if BUFFER_SMOOTH > 0:
        poly = poly.buffer(BUFFER_SMOOTH, join_style=2)  # mitre join
        poly = poly.buffer(-BUFFER_SMOOTH, join_style=2)
        if poly is None or poly.is_empty:
            stats["removed_invalid"] += 1
            continue
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda p: p.area)
        if poly.geom_type != "Polygon":
            stats["removed_invalid"] += 1
            continue

    # 二次简化
    if SIMPLIFY_FINAL > 0:
        poly = poly.simplify(SIMPLIFY_FINAL, preserve_topology=True)
        if poly.is_empty:
            stats["removed_invalid"] += 1
            continue
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda p: p.area)
        if poly.geom_type != "Polygon":
            stats["removed_invalid"] += 1
            continue

    polygons.append(poly)
    stats["kept"] += 1

print(f"\n   统计: 原始={stats['total']:,}, 保留={stats['kept']:,}, "
      f"面积过滤={stats['removed_small']:,}, 无效={stats['removed_invalid']:,}")

# ── 写出 SHP ──────────────────────────────────────────
print("4/5 写出 SHP...")
schema = {
    "geometry": "Polygon",
    "properties": {
        "id": "int",
        "area_m2": "float",
        "change_cls": "str",
    },
}

with fiona.open(OUTPUT_SHP, "w", driver="ESRI Shapefile",
                schema=schema, crs=crs_wkt) as dst:
    for i, poly in enumerate(tqdm(polygons, desc="   写入")):
        dst.write({
            "geometry": mapping(poly),
            "properties": {
                "id": i + 1,
                "area_m2": round(poly.area, 2),
                "change_cls": "changed",
            },
        })

print(f"5/5 完成 → {OUTPUT_SHP}")
print(f"   共 {len(polygons):,} 个变化多边形")
