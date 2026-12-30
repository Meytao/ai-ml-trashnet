"""
从真实图像计算像素强度分布，写入 eda_data.json。

TrashNet 所有图像已经缩放至 512×384，所以尺寸分析无意义。
替换为每类像素强度直方图（0-255 灰度级聚合）。
"""

import io, json, os, sys, random

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_DIR)

import cv2
import numpy as np

from backend.core.config import CLASS_NAMES_EN, DATA_DIR, DATASET_DIR

DATASET_PATH = DATASET_DIR  # TrashNet 数据集根目录（仓库根 dataset/dataset-resized/）

# 读取已有 eda_data.json
with open(os.path.join(DATA_DIR, "eda_data.json"), "r", encoding="utf-8") as f:
    eda = json.load(f)

# ── 每类采样 10 张，计算像素强度分布 ──
random.seed(42)
bins = list(range(0, 261, 10))  # 0,10,20,...,260  → 26 bins
bin_labels = [f"{b}" for b in bins[:-1]]

intensity_data = {}
for cls in CLASS_NAMES_EN:
    cls_dir = os.path.join(DATASET_PATH, cls)
    files = sorted(os.listdir(cls_dir))
    sample = random.sample(files, min(10, len(files)))

    all_gray = []
    for f in sample:
        img = cv2.imread(os.path.join(cls_dir, f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        all_gray.extend(img.ravel().tolist())

    # 分箱统计
    hist, _ = np.histogram(all_gray, bins=bins)
    # 归一化为占比
    hist_norm = (hist / hist.sum()).tolist()
    intensity_data[cls] = {
        "binLabels": bin_labels,
        "values": [round(v, 4) for v in hist_norm],
        "mean": round(float(np.mean(all_gray)), 1),
        "std": round(float(np.std(all_gray)), 1),
    }
    print(f"  {cls}: mean={intensity_data[cls]['mean']}, std={intensity_data[cls]['std']}")

# 合并到 eda_data.json
eda["intensity_data"] = intensity_data

with open(os.path.join(DATA_DIR, "eda_data.json"), "w", encoding="utf-8") as f:
    json.dump(eda, f, ensure_ascii=False, indent=2)
print("intensity_data 已写入 eda_data.json")
