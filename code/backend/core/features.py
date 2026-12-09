"""
手工特征提取模块
提供四种手工特征 + 一个融合入口。
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

from .config import CONFIG
from .preprocess import preprocess_image
from .segment import segment_object


def extract_color_histogram(image: np.ndarray, mask: np.ndarray | None = None, config=CONFIG) -> np.ndarray:
    """HSV 颜色直方图（512 维）。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    cv_mask = None if mask is None else mask.astype(np.uint8)
    hist = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        cv_mask,
        config.color_bins,
        [0, 180, 0, 256, 0, 256],
    )
    hist = cv2.normalize(hist, hist).flatten()
    return hist.astype(np.float64)


def extract_hog_features(image: np.ndarray, config=CONFIG) -> np.ndarray:
    """HOG 方向梯度直方图。"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    features = hog(
        gray,
        orientations=config.hog_orientations,
        pixels_per_cell=config.hog_pixels_per_cell,
        cells_per_block=config.hog_cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return features.astype(np.float64)


def extract_glcm_features(image: np.ndarray, mask: np.ndarray | None = None, config=CONFIG) -> np.ndarray:
    """GLCM 灰度共生矩阵：contrast + correlation + energy + homogeneity。"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if mask is not None:
        gray = np.where(mask, gray, 0).astype(np.uint8)

    quantized = np.clip(
        np.floor(gray.astype(np.float32) / 256 * config.glcm_levels).astype(np.uint8),
        0,
        config.glcm_levels - 1,
    )

    glcm = graycomatrix(
        quantized,
        distances=config.glcm_distances,
        angles=config.glcm_angles,
        levels=config.glcm_levels,
        symmetric=True,
        normed=True,
    )

    feats = np.concatenate(
        [graycoprops(glcm, prop).ravel() for prop in ("contrast", "correlation", "energy", "homogeneity")]
    )
    return feats.astype(np.float64)


def extract_lbp_features(image: np.ndarray, mask: np.ndarray | None = None, config=CONFIG) -> np.ndarray:
    """LBP 局部二值模式（uniform 模式）。"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if mask is not None:
        gray = np.where(mask, gray, 0).astype(np.uint8)

    lbp = local_binary_pattern(gray, config.lbp_n_points, config.lbp_radius, method="uniform")
    n_bins = int(lbp.max()) + 1
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    return hist.astype(np.float64)


def extract_manual_features(image: np.ndarray, config=CONFIG) -> np.ndarray:
    """融合特征（裁剪到 SVM 输入维度 6670 维）。"""
    processed = preprocess_image(image, config)
    mask = segment_object(processed)
    feat = np.concatenate(
        [
            extract_color_histogram(processed, mask, config),
            extract_hog_features(processed, config),
            extract_glcm_features(processed, mask, config),
            extract_lbp_features(processed, mask, config),
        ]
    )
    return feat.astype(np.float64)
