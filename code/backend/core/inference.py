"""
统一推理接口：对单张图片同时运行 SVM / RF / Custom CNN / MobileNetV2
"""

from __future__ import annotations

from io import BytesIO
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .config import (
    CLASS_NAMES_EN,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_META,
)
from .features import extract_manual_features
from .models_dl import DEVICE, load_custom_cnn, load_mobilenetv2
from .models_ml import load_rf, load_svm


def _bytes_to_numpy(image_bytes: bytes) -> np.ndarray:
    """将上传的图片字节流转换为 RGB ndarray。"""
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    return np.array(image)


def _to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    """使用与训练时一致的 val_transform 把 RGB 数组转换为模型输入张量。"""
    val_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return val_transform(Image.fromarray(image_rgb)).unsqueeze(0).to(DEVICE)


def _build_model_result(name: str, probs: np.ndarray) -> Dict:
    pred_idx = int(np.argmax(probs))
    return {
        "name": name,
        "name_cn": MODEL_META[name]["name_cn"],
        "type": MODEL_META[name]["type"],
        "color": MODEL_META[name]["color"],
        "pred_class": CLASS_NAMES_EN[pred_idx],
        "pred_class_cn": _cn(pred_idx),
        "confidence": float(probs[pred_idx]),
        "probs": probs.tolist(),
        "class_names": CLASS_NAMES_EN,
        "class_names_cn": [_cn(i) for i in range(len(CLASS_NAMES_EN))],
    }


def _cn(idx: int) -> str:
    from .config import class_index_to_cn

    return class_index_to_cn(idx)


def predict_all(image_bytes: bytes) -> Dict:
    """对单张图片运行四个模型，返回结果 JSON。"""
    img_rgb = _bytes_to_numpy(image_bytes)

    # 1) SVM & RF (传统 ML)
    feat = extract_manual_features(img_rgb).reshape(1, -1)
    svm_model = load_svm()
    rf_model = load_rf()
    svm_probs = svm_model.predict_proba(feat)[0]
    rf_probs = rf_model.predict_proba(feat)[0]

    # 2) Custom CNN & MobileNetV2 (深度学习)
    cnn_model = load_custom_cnn()
    mb_model = load_mobilenetv2()
    tensor = _to_tensor(img_rgb)

    with torch.no_grad():
        cnn_probs = F.softmax(cnn_model(tensor), dim=1).cpu().numpy()[0]
        mb_probs = F.softmax(mb_model(tensor), dim=1).cpu().numpy()[0]

    results: List[Dict] = [
        _build_model_result("SVM", svm_probs),
        _build_model_result("Random Forest", rf_probs),
        _build_model_result("Custom CNN", cnn_probs),
        _build_model_result("MobileNetV2", mb_probs),
    ]

    return {
        "image_size": list(img_rgb.shape[:2]),
        "models": results,
    }


__all__ = ["predict_all"]
