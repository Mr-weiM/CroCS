"""Classical unsupervised change detection methods.

CVA, PCA-KMeans, and MAD — all pure NumPy, CPU-only, < 30 lines each.
Each method follows the uniform interface: (t1, t2) -> change_map (H, W) bool.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from skimage.filters import threshold_otsu


def cva(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Change Vector Analysis.

    Computes per-pixel spectral change magnitude between T1 mask and T2 image,
    thresholds with Otsu.

    Args:
        t1: (H, W, 3) float32 — T1 building mask (replicated).
        t2: (H, W, 3) float32 [0,1] — T2 RGB image.

    Returns:
        (H, W) bool — binary change map.
    """
    diff = t2.astype(np.float64) - t1.astype(np.float64)
    magnitude = np.linalg.norm(diff, axis=-1)  # (H, W)
    magnitude = magnitude.astype(np.float32)
    try:
        thresh = threshold_otsu(magnitude)
    except ValueError:
        # All pixels have same magnitude (degenerate case)
        return np.zeros(t1.shape[:2], dtype=bool)
    return magnitude > thresh


def pca_kmeans(
    t1: np.ndarray,
    t2: np.ndarray,
    window: int = 5,
    n_components: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """PCA-KMeans change detection.

    Extracts per-pixel feature vectors from the difference image using local
    windows, reduces with PCA, then clusters with K-Means (k=2). The cluster
    with higher mean difference magnitude is labeled as change.

    Args:
        t1: (H, W, 3) float32 — T1 building mask.
        t2: (H, W, 3) float32 [0,1] — T2 RGB image.
        window: Local window size for feature extraction (must be odd).
        n_components: Number of PCA components.
        random_state: Seed for K-Means reproducibility.

    Returns:
        (H, W) bool — binary change map.
    """
    if window % 2 == 0:
        raise ValueError(f"window must be odd, got {window}")

    h, w = t1.shape[:2]
    diff = np.abs(t2.astype(np.float64) - t1.astype(np.float64)).astype(np.float32)
    pad = window // 2

    # Pad diff image for per-pixel window extraction
    diff_padded = np.pad(diff, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")

    # Extract per-pixel feature vectors
    features = np.zeros((h * w, window * window * 3), dtype=np.float32)
    idx = 0
    for i in range(h):
        for j in range(w):
            patch = diff_padded[i:i + window, j:j + window, :]
            features[idx] = patch.flatten()
            idx += 1

    # Standardize before PCA
    features = StandardScaler().fit_transform(features)

    # PCA
    pca = PCA(n_components=n_components, random_state=random_state)
    features_pca = pca.fit_transform(features)

    # K-Means
    kmeans = KMeans(n_clusters=2, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(features_pca)

    # Determine which cluster = "change" (higher mean diff magnitude)
    diff_mag = np.linalg.norm(
        diff.reshape(-1, 3).astype(np.float64), axis=-1
    )
    mean_mag_0 = diff_mag[labels == 0].mean()
    mean_mag_1 = diff_mag[labels == 1].mean()
    change_label = 1 if mean_mag_1 > mean_mag_0 else 0

    change_map = (labels == change_label).reshape(h, w)
    return change_map


def mad(
    t1: np.ndarray,
    t2: np.ndarray,
    min_building_frac: float = 0.05,
) -> np.ndarray:
    """Multivariate Alteration Detection.

    Uses Canonical Correlation Analysis to find maximally correlated linear
    combinations of the two inputs, then flags pixels where the correlation
    breaks down (chi-square distance on normalized MAD components).

    Falls back to all-False when T1 mask has insufficient building coverage
    (CCA requires variance in both inputs).

    Args:
        t1: (H, W, 3) float32 — T1 building mask.
        t2: (H, W, 3) float32 [0,1] — T2 RGB image.
        min_building_frac: Minimum fraction of building pixels to attempt CCA.

    Returns:
        (H, W) bool — binary change map.
    """
    h, w = t1.shape[:2]

    # Check building fraction
    building_frac = (t1[:, :, 0] > 0.5).mean()
    if building_frac < min_building_frac or building_frac > (1 - min_building_frac):
        return np.zeros((h, w), dtype=bool)

    # Use single-channel mask to avoid CCA degeneracy from 3-channel replica.
    # T1 mask has identical values across all 3 channels → covariance singular.
    X = t1[:, :, 0:1].reshape(-1, 1).astype(np.float64)  # (N, 1)
    Y = t2.reshape(-1, 3).astype(np.float64)              # (N, 3)

    n_components = 1  # single canonical pair: mask vs RGB
    try:
        cca = CCA(n_components=n_components, max_iter=1000)
        X_c, Y_c = cca.fit_transform(X, Y)
    except ValueError:
        # CCA failed to converge
        return np.zeros((h, w), dtype=bool)

    # MAD components
    mad_vals = X_c - Y_c  # (N, n_components)

    # Normalize each MAD component by its standard deviation
    mad_std = mad_vals.std(axis=0, ddof=1)
    mad_std[mad_std < 1e-10] = 1e-10
    mad_norm = mad_vals / mad_std

    # Chi-square distance
    chi_sq = (mad_norm ** 2).sum(axis=1)  # (N,)

    try:
        thresh = threshold_otsu(chi_sq)
    except ValueError:
        return np.zeros((h, w), dtype=bool)

    change_map = chi_sq > thresh
    return change_map.reshape(h, w)
