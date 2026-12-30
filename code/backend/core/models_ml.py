"""
传统机器学习模型加载（SVM / Random Forest）

加载 backend/models/best_svm_model.pkl 与 best_random_forest_model.pkl
两个 scikit-learn Pipeline（含 StandardScaler + PCA + Classifier）。

模型权重不随仓库分发：先跑 `python scripts/download_dataset.py` 下载数据集，
再执行 `code/train/main.ipynb` 训练，权重会写入 backend/models/。
"""

from __future__ import annotations

import os
from functools import lru_cache

import joblib

from .config import RF_MODEL_PATH, SVM_MODEL_PATH

_HINT = (
    "模型权重未找到。请先运行 scripts/download_dataset.py 下载数据集，"
    "再执行 code/train/main.ipynb 完成训练（权重会写入 code/backend/models/）。"
)


@lru_cache(maxsize=1)
def load_svm() -> object:
    if not os.path.exists(SVM_MODEL_PATH):
        raise FileNotFoundError(f"{SVM_MODEL_PATH}\n{_HINT}")
    return joblib.load(SVM_MODEL_PATH)


@lru_cache(maxsize=1)
def load_rf() -> object:
    if not os.path.exists(RF_MODEL_PATH):
        raise FileNotFoundError(f"{RF_MODEL_PATH}\n{_HINT}")
    return joblib.load(RF_MODEL_PATH)
