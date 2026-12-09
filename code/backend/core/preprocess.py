"""
图像预处理模块
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from .config import CONFIG


def preprocess_image(
    image: np.ndarray,
    config=CONFIG,
    clip_limit: float = 2.0,
) -> np.ndarray:
    """图像预处理流程：

    1. Resize 到 224×224
    2. RGB -> HSV
    3. 对 V 通道做 CLAHE
    4. Gaussian Blur 去噪
    """
    resized = cv2.resize(image, config.image_size, interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    v_ch = clahe.apply(v_ch)

    enhanced_rgb = cv2.cvtColor(cv2.merge((h_ch, s_ch, v_ch)), cv2.COLOR_HSV2RGB)
    blurred = cv2.GaussianBlur(enhanced_rgb, (3, 3), 0)
    return blurred


def preprocess_pipeline_steps(
    image: np.ndarray,
    config=CONFIG,
    clip_limit: float = 2.0,
) -> dict:
    """返回每一步的中间结果，便于前端展示完整流程。"""
    # Step 1: Resize
    resized = cv2.resize(image, config.image_size, interpolation=cv2.INTER_AREA)

    # Step 2: HSV
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    # Step 3: CLAHE
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    v_clahe = clahe.apply(v_ch)
    clahe_rgb = cv2.cvtColor(cv2.merge((h_ch, s_ch, v_clahe)), cv2.COLOR_HSV2RGB)

    # Step 4: Gaussian Blur
    blurred = cv2.GaussianBlur(clahe_rgb, (3, 3), 0)

    return {
        "raw": image,
        "resized": resized,
        "clahe": clahe_rgb,
        "blurred": blurred,
    }
