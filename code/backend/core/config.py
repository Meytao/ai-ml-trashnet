"""
全局配置与常量

集中存放项目路径、类别名称、特征配置等运行时不变的数据。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

# ---- 路径配置 ----
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_DIR = os.path.dirname(BACKEND_DIR)
REPO_ROOT = os.path.dirname(PROJECT_DIR)

MODELS_DIR = os.path.join(BACKEND_DIR, "models")
DATA_DIR = os.path.join(BACKEND_DIR, "data")
TEST_IMG_DIR = os.path.join(BACKEND_DIR, "test_img")

# TrashNet 数据集（不在仓库中，用 scripts/download_dataset.py 下载）
DATASET_DIR = os.environ.get(
    "TRASHNET_DATASET", os.path.join(REPO_ROOT, "dataset", "dataset-resized")
)

# 训练好的模型文件
SVM_MODEL_PATH = os.path.join(MODELS_DIR, "best_svm_model.pkl")
RF_MODEL_PATH = os.path.join(MODELS_DIR, "best_random_forest_model.pkl")
CNN_MODEL_PATH = os.path.join(MODELS_DIR, "best_custom_cnn.pth")
MOBILENET_MODEL_PATH = os.path.join(MODELS_DIR, "best_mobilenetv2.pth")

# ---- 类别定义 ----
CLASS_NAMES_EN = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# 类别中文名 + 回收建议
CLASS_INFO = {
    "cardboard": {
        "cn": "纸板",
        "color": "#a0522d",
        "tip": "可回收物。请压扁后投入可回收垃圾箱，保持干燥。",
    },
    "glass": {
        "cn": "玻璃",
        "color": "#2ecc71",
        "tip": "可回收物。轻放以免破碎，尖锐玻璃请用纸包好后投放。",
    },
    "metal": {
        "cn": "金属",
        "color": "#95a5a6",
        "tip": "可回收物。请清空内容物后压扁，投入金属回收箱。",
    },
    "paper": {
        "cn": "纸张",
        "color": "#3498db",
        "tip": "可回收物。保持干燥清洁，污染的纸张请投至其他垃圾。",
    },
    "plastic": {
        "cn": "塑料",
        "color": "#e67e22",
        "tip": "可回收物。请清空压扁后投放，泡沫塑料需单独处理。",
    },
    "trash": {
        "cn": "其他垃圾",
        "color": "#e74c3c",
        "tip": "干垃圾。除可回收物、有害垃圾、厨余垃圾之外难以回收的废弃物。",
    },
}


def class_index_to_cn(idx: int) -> str:
    return CLASS_INFO[CLASS_NAMES_EN[idx]]["cn"]


def class_index_to_color(idx: int) -> str:
    return CLASS_INFO[CLASS_NAMES_EN[idx]]["color"]


# ---- 特征配置----
@dataclass(frozen=True)
class FeatureConfig:
    image_size: tuple = (224, 224)
    color_bins: tuple = (8, 8, 8)
    hog_orientations: int = 9
    hog_pixels_per_cell: tuple = (16, 16)
    hog_cells_per_block: tuple = (2, 2)
    glcm_distances: tuple = (1, 2, 4)
    glcm_angles: tuple = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
    glcm_levels: int = 32
    lbp_radius: int = 3
    lbp_n_points: int = 24


CONFIG = FeatureConfig()

# 类别配色
PALETTE_HEX = [
    "#10b981",  # emerald  - SVM
    "#6366f1",  # indigo   - RF
    "#f59e0b",  # amber    - CNN
    "#8b5cf6",  # violet   - MobileNetV2
]

MODEL_META = {
    "SVM": {
        "name": "SVM",
        "name_cn": "支持向量机",
        "color": PALETTE_HEX[0],
        "description": "经典传统机器学习模型，基于手工提取的 HSV 颜色直方图 + HOG + GLCM + LBP 特征。",
        "type": "传统机器学习",
    },
    "Random Forest": {
        "name": "Random Forest",
        "name_cn": "随机森林",
        "color": PALETTE_HEX[1],
        "description": "集成学习模型，由多棵决策树投票得到最终结果。",
        "type": "传统机器学习",
    },
    "Custom CNN": {
        "name": "Custom CNN",
        "name_cn": "自定义卷积神经网络",
        "color": PALETTE_HEX[2],
        "description": "从零训练的四层卷积神经网络，使用 BatchNorm + ReLU + MaxPool + GAP。",
        "type": "深度学习",
    },
    "MobileNetV2": {
        "name": "MobileNetV2",
        "name_cn": "轻量化迁移学习模型",
        "color": PALETTE_HEX[3],
        "description": "基于 ImageNet 预训练的 MobileNetV2，替换分类头微调，部署友好。",
        "type": "深度学习（迁移学习）",
    },
}


# ---- ImageNet 标准化参数----
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

RANDOM_STATE = 42
