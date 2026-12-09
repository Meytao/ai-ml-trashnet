"""模型对比分析接口：雷达图 / 柱状 / 混淆矩阵 / ROC。"""

from __future__ import annotations

import json
import os

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from ..core.config import DATA_DIR
from ..core.plots import (
    plot_confusion_matrix,
    plot_metrics_comparison,
    plot_per_class_pr_recall,
    plot_radar_chart,
    plot_roc_curves,
)

router = APIRouter(prefix="/api/compare", tags=["compare"])

RESULTS_FILE = os.path.join(DATA_DIR, "model_results.json")
PER_CLASS_FILE = os.path.join(DATA_DIR, "per_class_metrics.json")
ROC_FILE = os.path.join(DATA_DIR, "roc_data.json")


METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc"]


def _load_results() -> list[dict]:
    if not os.path.exists(RESULTS_FILE):
        raise HTTPException(status_code=500, detail="model_results.json 未生成")
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/radar")
def radar() -> StreamingResponse:
    results = _load_results()
    png = plot_radar_chart(results, METRICS)
    return StreamingResponse(png, media_type="image/png")


@router.get("/metrics")
def metrics() -> StreamingResponse:
    results = _load_results()
    png = plot_metrics_comparison(results, METRICS)
    return StreamingResponse(png, media_type="image/png")


@router.get("/per-class")
def per_class() -> StreamingResponse:
    if not os.path.exists(PER_CLASS_FILE):
        raise HTTPException(status_code=500, detail="per_class_metrics.json 未生成")
    with open(PER_CLASS_FILE, "r", encoding="utf-8") as f:
        per_class = json.load(f)
    png = plot_per_class_pr_recall(per_class, per_class["class_names_cn"])
    return StreamingResponse(png, media_type="image/png")


@router.get("/confusion/{model_name}")
def confusion(model_name: str) -> StreamingResponse:
    """单模型混淆矩阵。数据来源：confusion_data.json"""
    confusion_file = os.path.join(DATA_DIR, "confusion_data.json")
    if not os.path.exists(confusion_file):
        raise HTTPException(status_code=404, detail="confusion_data.json 未生成")
    with open(confusion_file, "r", encoding="utf-8") as f:
        cdata = json.load(f)
    target = cdata["models"].get(model_name)
    if target is None:
        raise HTTPException(status_code=404, detail=f"模型 {model_name} 的混淆矩阵数据缺失")
    from ..core.config import CLASS_NAMES_EN

    png = plot_confusion_matrix(
        target["y_true"],
        target["y_pred"],
        cdata.get("class_names_cn", CLASS_NAMES_EN),
        model_name,
    )
    return StreamingResponse(png, media_type="image/png")


@router.get("/roc")
def roc() -> StreamingResponse:
    if not os.path.exists(ROC_FILE):
        raise HTTPException(status_code=500, detail="roc_data.json 未生成")
    with open(ROC_FILE, "r", encoding="utf-8") as f:
        roc_data = json.load(f)
    per_model_probs = {
        k: (v["y_true"], np.array(v["y_prob"]), v["n_classes"]) for k, v in roc_data["models"].items()
    }
    from ..core.config import CLASS_NAMES_EN

    png = plot_roc_curves(per_model_probs, roc_data.get("class_names_cn", CLASS_NAMES_EN))
    return StreamingResponse(png, media_type="image/png")
