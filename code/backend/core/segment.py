"""
重要区域分割模块
"""

from __future__ import annotations

import cv2
import numpy as np


def segment_object(image: np.ndarray) -> np.ndarray:
    """分割流程（8 步）：

    1. 动态背景阈值
    2. 饱和度阈值
    3. Canny 边缘
    4. 三者合并
    5. 形态学清理
    6. 最大连通域
    7. 填洞
    8. 回退策略
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    s_ch = hsv[:, :, 1]
    h, w = gray.shape

    # 取四角作为背景估计
    corners = [
        gray[0:10, 0:10],
        gray[0:10, -10:],
        gray[-10:, 0:10],
        gray[-10:, -10:],
    ]
    bg_mean = np.mean([c.mean() for c in corners])
    bg_std = np.mean([c.std() for c in corners])

    thresh_val = min(bg_mean - 3 * bg_std - 10, 235)
    thresh_val = max(thresh_val, 180)
    _, bg_mask = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY_INV)

    _, sat_mask = cv2.threshold(s_ch, 15, 255, cv2.THRESH_BINARY)

    edges = cv2.Canny(gray, 30, 90)
    kernel_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_edge)

    combined = cv2.bitwise_or(cv2.bitwise_or(bg_mask, sat_mask), edges_closed)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_open)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned.astype(np.uint8))

    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (labels == largest_label).astype(np.uint8) * 255
    else:
        mask = np.zeros_like(cleaned, dtype=np.uint8)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 255, -1)

    bool_mask = mask.astype(bool)

    # 回退策略：覆盖比例过小时使用中心矩形
    if bool_mask.mean() < 0.01:
        fallback = np.zeros_like(bool_mask)
        cy, cx = h // 2, w // 2
        dy, dx = int(h * 0.3), int(w * 0.3)
        fallback[cy - dy:cy + dy, cx - dx:cx + dx] = True
        return fallback

    return bool_mask


def segmentation_pipeline_steps(
    image: np.ndarray,
    canny_low: int = 30,
    canny_high: int = 90,
) -> dict:
    """返回分割过程中每一步的中间结果。"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    s_ch = hsv[:, :, 1]

    corners = [
        gray[0:10, 0:10],
        gray[0:10, -10:],
        gray[-10:, 0:10],
        gray[-10:, -10:],
    ]
    bg_mean = np.mean([c.mean() for c in corners])
    bg_std = np.mean([c.std() for c in corners])
    thresh_val = min(bg_mean - 3 * bg_std - 10, 235)
    thresh_val = max(thresh_val, 180)

    _, bg_mask = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY_INV)
    _, sat_mask = cv2.threshold(s_ch, 15, 255, cv2.THRESH_BINARY)

    edges = cv2.Canny(gray, canny_low, canny_high)
    kernel_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_edge)

    combined = cv2.bitwise_or(cv2.bitwise_or(bg_mask, sat_mask), edges_closed)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_open)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned.astype(np.uint8))
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        largest_mask = (labels == largest_label).astype(np.uint8) * 255
    else:
        largest_mask = np.zeros_like(cleaned, dtype=np.uint8)

    contours, _ = cv2.findContours(largest_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = largest_mask.copy()
    cv2.drawContours(final_mask, contours, -1, 255, -1)
    final_bool = final_mask.astype(bool)

    return {
        "gray": gray,
        "bg_mask": bg_mask,
        "sat_mask": sat_mask,
        "edges": edges_closed,
        "final_mask": final_bool,
    }
