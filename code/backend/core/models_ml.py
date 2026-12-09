"""
传统机器学习模型加载（SVM / Random Forest）

加载 backend/models/best_svm_model.pkl 与 best_random_forest_model.pkl
两个 scikit-learn Pipeline（含 StandardScaler + PCA + Classifier）。
"""

from __future__ import annotations

import os
from functools import lru_cache

import joblib

from .config import RF_MODEL_PATH, SVM_MODEL_PATH


@lru_cache(maxsize=1)
def load_svm() -> object:
    if not os.path.exists(SVM_MODEL_PATH):
        raise FileNotFoundError(f"SVM 模型文件不存在：{SVM_MODEL_PATH}")
    return joblib.load(SVM_MODEL_PATH)


@lru_cache(maxsize=1)
def load_rf() -> object:
    if not os.path.exists(RF_MODEL_PATH):
        raise FileNotFoundError(f"RF 模型文件不存在：{RF_MODEL_PATH}")
    return joblib.load(RF_MODEL_PATH)
