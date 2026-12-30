"""
深度学习模型定义与加载（Custom CNN / MobileNetV2）

模型权重不随仓库分发：先跑 `python scripts/download_dataset.py` 下载数据集，
再执行 `code/train/main.ipynb` 训练，权重会写入 backend/models/。

MobileNetV2 的骨干网络使用 torchvision 官方 ImageNet 预训练权重
（torchvision.models.MobileNet_V2_Weights.DEFAULT，首次调用会自动从
download.pytorch.org 下载并缓存到 ~/.cache/torch/hub/checkpoints/）。
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch
import torch.nn as nn
from torchvision import models

from .config import CNN_MODEL_PATH, MOBILENET_MODEL_PATH, RANDOM_STATE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_HINT = (
    "模型权重未找到。请先运行 scripts/download_dataset.py 下载数据集，"
    "再执行 code/train/main.ipynb 完成训练（权重会写入 code/backend/models/）。"
)


class CustomCNN(nn.Module):
    """自定义卷积神经网络（4 层卷积 + GAP + Dropout + Linear）。"""

    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_mobilenetv2(num_classes: int = 6) -> nn.Module:
    """MobileNetV2 (ImageNet 预训练) 替换分类头。"""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


@lru_cache(maxsize=1)
def load_custom_cnn() -> CustomCNN:
    if not os.path.exists(CNN_MODEL_PATH):
        raise FileNotFoundError(f"{CNN_MODEL_PATH}\n{_HINT}")
    model = CustomCNN(num_classes=6)
    state = torch.load(CNN_MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model.to(DEVICE)


@lru_cache(maxsize=1)
def load_mobilenetv2() -> nn.Module:
    if not os.path.exists(MOBILENET_MODEL_PATH):
        raise FileNotFoundError(f"{MOBILENET_MODEL_PATH}\n{_HINT}")
    model = build_mobilenetv2(num_classes=6)
    state = torch.load(MOBILENET_MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model.to(DEVICE)


def get_gradcam_target_layer(model_name: str, model: nn.Module) -> nn.Module:
    """返回用于 Grad-CAM 的目标卷积层。"""
    if model_name == "Custom CNN":
        # 取最后一个 Conv2d（self.features 中第 11 个子模块）
        return model.features[11]
    if model_name == "MobileNetV2":
        # MobileNetV2.features 的最后一层 (index 18)
        return model.features[18]
    raise ValueError(f"未知模型：{model_name}")


__all__ = [
    "CustomCNN",
    "build_mobilenetv2",
    "load_custom_cnn",
    "load_mobilenetv2",
    "get_gradcam_target_layer",
    "DEVICE",
]
