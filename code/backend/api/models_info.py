"""模型信息（架构 / 超参数 / 训练配置 / 性能）。"""

from __future__ import annotations

import json
import os
from io import BytesIO

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image

from ..core.config import (
    CNN_MODEL_PATH,
    MOBILENET_MODEL_PATH,
    RF_MODEL_PATH,
    SVM_MODEL_PATH,
    DATA_DIR,
)
from ..core.plots import plot_training_curves  # noqa: F401
from ..core.inference import predict_all  # noqa: F401

router = APIRouter(prefix="/api/models", tags=["models"])

RESULTS_FILE = os.path.join(DATA_DIR, "model_results.json")
HISTORY_FILE = os.path.join(DATA_DIR, "training_history.json")


# 模型静态信息
MODELS_INFO = {
    "SVM": {
        "name": "SVM",
        "name_cn": "支持向量机",
        "type": "传统机器学习",
        "architecture": "手工特征 (HSV+HOG+GLCM+LBP) → StandardScaler → PCA(300) → SVC(rbf)",
        "params": {
            "C": 100,
            "gamma": "scale",
            "kernel": "rbf",
            "class_weight": "balanced",
            "probability": True,
            "decision_function_shape": "ovr",
        },
        "training": {
            "feature_dim": 6670,
            "pca_components": 300,
            "train_size": 2021,
            "test_size": 506,
            "cv_folds": 5,
            "scoring": "f1_macro",
        },
        "pros": ["对小样本高维特征表现稳健", "RBF 核可拟合非线性边界", "概率输出便于阈值调优"],
        "cons": ["推理时内存占用大 (~20MB)", "对类别不平衡敏感", "手工特征质量决定上限"],
        "color": "#10b981",
        "model_file": "best_svm_model.pkl",
    },
    "Random Forest": {
        "name": "Random Forest",
        "name_cn": "随机森林",
        "type": "传统机器学习",
        "architecture": "手工特征 → StandardScaler → PCA(300) → 300 棵决策树投票",
        "params": {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_split": 5,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
        },
        "training": {
            "feature_dim": 6670,
            "pca_components": 300,
            "train_size": 2021,
            "test_size": 506,
            "cv_folds": 5,
            "scoring": "f1_macro",
        },
        "pros": ["不易过拟合、训练快", "可输出特征重要性", "对小数据集友好"],
        "cons": ["模型体积大 (~40MB)", "对小类别 (trash) 召回率低", "概率校准较差"],
        "color": "#6366f1",
        "model_file": "best_random_forest_model.pkl",
    },
    "Custom CNN": {
        "name": "Custom CNN",
        "name_cn": "自定义卷积神经网络",
        "type": "深度学习",
        "architecture": (
            "Conv(3→32, BN, ReLU, MaxPool)\n"
            "Conv(32→64, BN, ReLU, MaxPool)\n"
            "Conv(64→128, BN, ReLU, MaxPool)\n"
            "Conv(128→256, BN, ReLU, GAP)\n"
            "Dropout(0.4) → Linear(6)"
        ),
        "params": {
            "total_params": "约 0.29M",
            "input_size": "224×224×3",
            "dropout": 0.4,
            "optimizer": "AdamW",
            "lr": 1e-3,
            "weight_decay": 1e-4,
        },
        "training": {
            "loss": "FocalLoss(γ=2.0, label_smoothing=0.1)",
            "epochs": 20,
            "batch_size": 32,
            "early_stopping_patience": 8,
            "mixup_alpha": 0.3,
            "data_augmentation": "RandomResizedCrop + ColorJitter + HFlip + RandomErasing",
            "train_size": 1768,
            "val_size": 379,
            "test_size": 380,
        },
        "pros": ["结构简单、易理解", "训练速度快（CPU 也能跑）", "无需预训练权重"],
        "cons": ["参数量少、表达能力有限", "对复杂纹理泛化差", "数据量小时易过拟合"],
        "color": "#f59e0b",
        "model_file": "best_custom_cnn.pth",
    },
    "MobileNetV2": {
        "name": "MobileNetV2",
        "name_cn": "轻量化迁移学习模型",
        "type": "深度学习（迁移学习）",
        "architecture": "ImageNet 预训练 MobileNetV2 骨干 + 替换分类头 (1280 → 6)",
        "params": {
            "total_params": "约 2.3M",
            "input_size": "224×224×3",
            "pretrained": "ImageNet",
            "optimizer": "AdamW",
            "lr": 3e-4,
            "weight_decay": 1e-4,
        },
        "training": {
            "loss": "FocalLoss(γ=2.0, label_smoothing=0.1)",
            "epochs": 20,
            "batch_size": 32,
            "early_stopping_patience": 8,
            "mixup_alpha": 0.3,
            "data_augmentation": "RandomResizedCrop + ColorJitter + HFlip + RandomErasing",
            "train_size": 1768,
            "val_size": 379,
            "test_size": 380,
        },
        "pros": ["推理快、模型小 (~9MB)", "ImageNet 预训练带来强特征", "在四模型中性能最佳 (Acc 0.93)"],
        "cons": ["依赖预训练权重下载", "可解释性弱于传统方法", "需要 GPU 才能发挥全部优势"],
        "color": "#8b5cf6",
        "model_file": "best_mobilenetv2.pth",
    },
}


@router.get("/info")
def get_models_info() -> dict:
    """返回 4 个模型详细静态信息 + 性能指标。"""
    perf = {}
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            results = json.load(f)
        for r in results:
            perf[r["model"]] = r

    return {
        "models": [{**info, "performance": perf.get(name, {})} for name, info in MODELS_INFO.items()],
        "model_files_exist": {
            "SVM": os.path.exists(SVM_MODEL_PATH),
            "Random Forest": os.path.exists(RF_MODEL_PATH),
            "Custom CNN": os.path.exists(CNN_MODEL_PATH),
            "MobileNetV2": os.path.exists(MOBILENET_MODEL_PATH),
        },
    }


@router.get("/results")
def get_results() -> dict:
    if not os.path.exists(RESULTS_FILE):
        raise HTTPException(status_code=500, detail="性能结果未生成。")
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        return {"results": json.load(f)}


@router.get("/training-curve/{model_name}")
def get_training_curve(model_name: str) -> StreamingResponse:
    """单模型训练曲线（loss + accuracy）。"""
    if not os.path.exists(HISTORY_FILE):
        raise HTTPException(status_code=500, detail="训练历史未生成。")
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        history = json.load(f)
    if model_name not in history:
        raise HTTPException(status_code=404, detail=f"模型 {model_name} 的训练历史不存在")
    png = plot_training_curves(history[model_name], model_name)
    return StreamingResponse(png, media_type="image/png")


@router.get("/per-class-metrics")
def get_per_class_metrics() -> dict:
    """各类别精确率/召回率（来自 evaluate_*.py 的 classification_report）。"""
    per_class_file = os.path.join(DATA_DIR, "per_class_metrics.json")
    if not os.path.exists(per_class_file):
        raise HTTPException(status_code=500, detail="per_class 数据未生成。")
    with open(per_class_file, "r", encoding="utf-8") as f:
        return json.load(f)
