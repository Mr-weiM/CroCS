import torch
import numpy as np
import cv2
from shapely.geometry import Polygon as ShapelyPolygon


def resample_boundary(vertices: torch.Tensor, num_points: int = 64) -> torch.Tensor:
    """等弧长重采样多边形边界为固定点数。"""
    poly = ShapelyPolygon(vertices.numpy())
    if poly.is_empty:
        return torch.zeros(num_points, 2)
    boundary = poly.exterior
    distances = np.linspace(0, boundary.length, num_points, endpoint=False)
    points = np.array([boundary.interpolate(d).coords[0] for d in distances])
    return torch.from_numpy(points).float()


def compute_geometric_features(vertices: torch.Tensor) -> torch.Tensor:
    """计算 6 个几何标量特征: 归一化面积, 周长面积比, 紧凑度, 矩形度, 凸度, 主轴方向."""
    v = vertices.numpy()
    poly = ShapelyPolygon(v)
    if poly.is_empty or poly.area == 0:
        return torch.zeros(6)

    minx, miny, maxx, maxy = poly.bounds
    bbox_area = max((maxx - minx) * (maxy - miny), 1e-8)

    area = poly.area
    perimeter = poly.length
    hull = poly.convex_hull

    norm_area = area / bbox_area
    p_a_ratio = (perimeter**2) / (4 * np.pi * area + 1e-8)
    compactness = (4 * np.pi * area) / (perimeter**2 + 1e-8)
    min_rotated_rect = poly.minimum_rotated_rectangle
    rectangularity = area / (min_rotated_rect.area + 1e-8)
    convexity = area / (hull.area + 1e-8)

    coords = np.array(poly.exterior.coords)
    centered = coords - coords.mean(axis=0)
    # Use torch for covariance + eigensolve to avoid numpy MKL issues
    centered_t = torch.from_numpy(centered).float()
    cov = (centered_t.T @ centered_t) / (len(centered_t) - 1)
    if cov.shape == (2, 2):
        eigenvalues, _ = torch.linalg.eigh(cov)
        principal_axis = (
            float(np.arctan2(eigenvalues[1].item(), eigenvalues[0].item())) / np.pi
        )
    else:
        principal_axis = 0.0

    feats = torch.tensor(
        [
            norm_area,
            p_a_ratio,
            compactness,
            rectangularity,
            convexity,
            principal_axis,
        ],
        dtype=torch.float32,
    )
    return feats


def rasterize_polygons(
    polygons: list[torch.Tensor],
    size: int = 64,
    canvas_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """将多边形列表栅格化为 hist_mask 和 owner_map。

    Args:
        polygons: 多边形列表，每个 (k_i, 2), 坐标范围 [0, canvas_size)
        size: 输出特征图尺寸
        canvas_size: 原始画布尺寸

    Returns:
        hist_mask: (size, size, 1) 二值掩膜
        owner_map: (size, size) 每个像素所属的建筑索引, -1 为背景
    """
    scale = size / canvas_size
    hist_mask = np.zeros((size, size), dtype=np.float32)
    owner_map = np.full((size, size), -1, dtype=np.int64)

    for idx, poly in enumerate(polygons):
        scaled = (poly.numpy() * scale).astype(np.int32)
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(mask, [scaled], 1)
        hist_mask[mask > 0] = 1.0
        owner_map[mask > 0] = idx

    return (
        torch.from_numpy(hist_mask).unsqueeze(-1),
        torch.from_numpy(owner_map),
    )


def normalize_polygon(
    vertices: torch.Tensor,
) -> tuple[torch.Tensor, tuple[float, float, float, float]]:
    """将多边形归一化到最小外接矩形坐标系 [0,1]×[0,1]。

    Returns:
        normalized: 归一化后的顶点
        bbox: (min_x, min_y, max_x, max_y) 原始包围盒
    """
    v = vertices.numpy()
    minx, miny, maxx, maxy = (
        v[:, 0].min(),
        v[:, 1].min(),
        v[:, 0].max(),
        v[:, 1].max(),
    )
    width = maxx - minx
    height = maxy - miny
    if width == 0 or height == 0:
        width = max(width, 0.1)
        height = max(height, 0.1)
    normalized = (v - np.array([minx, miny])) / np.array([width, height])
    return torch.from_numpy(normalized).float(), (minx, miny, maxx, maxy)
