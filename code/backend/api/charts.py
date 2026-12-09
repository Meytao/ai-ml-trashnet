"""ECharts JSON 数据接口 — 替代 matplotlib PNG，返回前端可用的 ECharts option。"""

from __future__ import annotations

import json
import os
from typing import Dict, List

from fastapi import APIRouter, HTTPException, Query

from ..core.config import CLASS_NAMES_EN, CLASS_INFO, DATA_DIR

router = APIRouter(prefix="/api/charts", tags=["charts"])

EDA_FILE = os.path.join(DATA_DIR, "eda_data.json")
RESULTS_FILE = os.path.join(DATA_DIR, "model_results.json")
CONFUSION_FILE = os.path.join(DATA_DIR, "confusion_data.json")
ROC_FILE = os.path.join(DATA_DIR, "roc_data.json")
PER_CLASS_FILE = os.path.join(DATA_DIR, "per_class_metrics.json")
HISTORY_FILE = os.path.join(DATA_DIR, "training_history.json")

MODEL_COLORS = {
    "SVM": "#10b981",
    "Random Forest": "#6366f1",
    "Custom CNN": "#f59e0b",
    "MobileNetV2": "#8b5cf6",
}

CLASS_COLORS = [
    "#a0522d", "#2ecc71", "#95a5a6", "#3498db", "#e67e22", "#e74c3c",
]


def _load_json(path: str) -> dict:
    if not os.path.exists(path):
        raise HTTPException(status_code=500, detail=f"数据文件 {os.path.basename(path)} 不存在")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ===============================================================
# EDA
# ===============================================================
@router.get("/eda/class-distribution")
def eda_class_distribution() -> dict:
    """类别分布 — 柱状图 + 饼图数据。"""
    data = _load_json(EDA_FILE)
    counts = data["class_counts"]
    cn = data["class_names_cn"]

    items = [{"name": cn[i], "value": counts[en]} for i, en in enumerate(data["class_names_en"])]
    total = sum(c["value"] for c in items)

    return {
        "bar": {
            "xAxis": [c["name"] for c in items],
            "series": [
                {
                    "name": "样本数量",
                    "data": [
                        {"value": c["value"], "itemStyle": {"color": CLASS_COLORS[i]}}
                        for i, c in enumerate(items)
                    ],
                }
            ],
        },
        "pie": {
            "series": [
                {
                    "data": [
                        {"name": c["name"], "value": c["value"], "itemStyle": {"color": CLASS_COLORS[i]}}
                        for i, c in enumerate(items)
                    ],
                }
            ],
        },
        "total": total,
        "imbalance": data["imbalance_ratio"],
    }


@router.get("/eda/dimensions")
def eda_dimensions() -> dict:
    """图像尺寸散点 + 长宽比直方图。"""
    data = _load_json(EDA_FILE)
    dim_data = data["dim_data"]
    cn = data["class_names_cn"]
    scatter_series: List[dict] = []
    hist_series: List[dict] = []
    for i, en in enumerate(data["class_names_en"]):
        pts = dim_data[en]
        scatter_series.append({
            "name": cn[i], "data": pts, "symbolSize": 6,
            "itemStyle": {"color": CLASS_COLORS[i], "opacity": 0.55},
        })
        ratios = [round(p[0] / max(p[1], 1), 3) for p in pts]
        hist_series.append({
            "name": cn[i], "data": ratios,
            "itemStyle": {"color": CLASS_COLORS[i], "opacity": 0.5},
        })
    return {
        "scatter": {"xAxis": "宽度（像素）", "yAxis": "高度（像素）", "series": scatter_series},
        "histogram": {"xAxis": "长宽比（W/H）", "series": hist_series},
    }


@router.get("/eda/intensity")
def eda_intensity() -> dict:
    """像素强度分布（0-255 灰度直方图)。"""
    data = _load_json(EDA_FILE)
    idata = data.get("intensity_data", {})
    cn = data["class_names_cn"]
    en = data["class_names_en"]

    series = []
    for i, cls in enumerate(en):
        if cls in idata:
            item = idata[cls]
            series.append({
                "name": cn[i],
                "data": item["values"],
                "type": "line",
                "smooth": True,
                "itemStyle": {"color": CLASS_COLORS[i]},
                "lineStyle": {"width": 2},
                "areaStyle": {"opacity": 0.08},
            })
    return {
        "binLabels": idata.get(en[0], {}).get("binLabels", []),
        "series": series,
        "stats": [{k: idata[c][k] for k in ("mean", "std")} for c in en if c in idata],
        "classNames": cn,
    }


@router.get("/eda/color")
def eda_color() -> dict:
    """RGB 通道 + 亮度统计。"""
    data = _load_json(EDA_FILE)
    cs = data["color_stats"]
    cn = data["class_names_cn"]
    names = data["class_names_en"]

    return {
        "rgbChart": {
            "xAxis": cn,
            "series": [
                {"name": "R", "data": [round(cs[en]["r"], 1) for en in names], "itemStyle": {"color": "#e74c3c"}},
                {"name": "G", "data": [round(cs[en]["g"], 1) for en in names], "itemStyle": {"color": "#2ecc71"}},
                {"name": "B", "data": [round(cs[en]["b"], 1) for en in names], "itemStyle": {"color": "#3498db"}},
            ],
        },
        "brightness": {
            "xAxis": cn,
            "values": [round(cs[en]["brightness"], 1) for en in names],
            "errors": [round(cs[en]["brightness_std"], 1) for en in names],
            "colors": CLASS_COLORS[: len(names)],
        },
    }


# ===============================================================
# Model Results (radar / metrics / confusion / roc / training)
# ===============================================================
_METRICS_KEYS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc"]
_METRICS_CN = ["准确率", "宏精确率", "宏召回率", "宏 F1", "宏 AUC"]


@router.get("/compare/radar")
def compare_radar() -> dict:
    results = _load_json(RESULTS_FILE)
    indicator: List[dict] = []
    for mk, mn in zip(_METRICS_KEYS, _METRICS_CN):
        max_val = max(r[mk] for r in results)
        indicator.append({"name": mn, "max": round(max_val + 0.05, 2)})

    series_vals: Dict[str, List[float]] = {}
    for r in results:
        vals = [round(r[mk], 4) for mk in _METRICS_KEYS]
        series_vals[r["model"]] = vals

    return {
        "indicator": indicator,
        "series": [
            {
                "name": m,
                "value": series_vals[m],
                "itemStyle": {"color": MODEL_COLORS.get(m, "#10b981")},
            }
            for m in series_vals
        ],
    }


@router.get("/compare/metrics")
def compare_metrics() -> dict:
    results = _load_json(RESULTS_FILE)
    model_names = [r["model"] for r in results]

    charts: List[dict] = []
    for mk, mn in zip(_METRICS_KEYS, _METRICS_CN):
        charts.append({
            "title": mn,
            "xAxis": model_names,
            "values": [round(r[mk], 4) for r in results],
            "colors": [MODEL_COLORS.get(m, "#10b981") for m in model_names],
        })

    return {"charts": charts}


@router.get("/compare/confusion")
def compare_confusion(model: str = Query("MobileNetV2")) -> dict:
    cdata = _load_json(CONFUSION_FILE)
    target = cdata["models"].get(model)
    if not target:
        raise HTTPException(status_code=404, detail=f"模型 {model} 数据缺失")

    cn = cdata["class_names_cn"]
    y_true = target["y_true"]
    y_pred = target["y_pred"]
    n = len(cn)
    matrix = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        if 0 <= t < n and 0 <= p < n:
            matrix[t][p] += 1

    total = sum(sum(row) for row in matrix)
    data_heat: List[list] = []
    for i in range(n):
        for j in range(n):
            data_heat.append([j, i, matrix[i][j]])

    return {
        "model": model,
        "xAxis": cn,
        "yAxis": cn,
        "data": data_heat,
        "total": total,
        "accuracy": round(sum(matrix[i][i] for i in range(n)) / max(total, 1), 4),
    }


@router.get("/compare/roc")
def compare_roc() -> dict:
    roc = _load_json(ROC_FILE)
    series: List[dict] = []
    sorted_orders = sorted(
        roc["models"].items(),
        key=lambda kv: sum(p for p in kv[1]["y_prob"][0]) / max(len(kv[1]["y_prob"][0]), 1),
        reverse=True,
    )
    for model_name, model_data in sorted_orders:
        y_prob = model_data["y_prob"]
        y_true = model_data["y_true"]
        n = model_data["n_classes"]
        # 每个类别计算 (fpr, tpr)
        all_curves: List[dict] = []
        for cls_idx in range(n):
            scores = [p[cls_idx] for p in y_prob]
            labels = [1 if t == cls_idx else 0 for t in y_true]
            sorted_pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
            tpr_list: List[float] = []
            fpr_list: List[float] = []
            tp = fp = 0
            pos = sum(labels)
            neg = len(labels) - pos
            for _, lab in sorted_pairs:
                tp += lab
                fp += 1 - lab
                tpr_list.append(round(tp / max(pos, 1), 4))
                fpr_list.append(round(fp / max(neg, 1), 4))
            all_curves.append({"fpr": fpr_list, "tpr": tpr_list})

        # macro-average ROC
        all_fpr = sorted(set(p for c in all_curves for p in c["fpr"]))
        if len(all_fpr) > 100:
            step = len(all_fpr) // 100
            all_fpr = [all_fpr[i] for i in range(0, len(all_fpr), max(step, 1))]
        mean_tpr: List[float] = []
        for fp_val in all_fpr:
            tpr_sum = 0.0
            for c in all_curves:
                idx = max(0, min(len(c["fpr"]) - 1, next((j for j, f in enumerate(c["fpr"]) if f >= fp_val), len(c["fpr"]) - 1)))
                tpr_sum += c["tpr"][idx]
            mean_tpr.append(round(tpr_sum / n, 4))

        series.append({
            "name": model_name,
            "data": [[round(f, 4), round(t, 4)] for f, t in zip(all_fpr, mean_tpr)],
            "lineStyle": {"color": MODEL_COLORS.get(model_name, "#10b981")},
            "itemStyle": {"color": MODEL_COLORS.get(model_name, "#10b981")},
        })

    return {
        "xName": "FPR",
        "yName": "TPR",
        "series": series,
    }


@router.get("/compare/per-class")
def compare_per_class() -> dict:
    pcm = _load_json(PER_CLASS_FILE)
    cn = pcm["class_names_cn"]
    model_names = list(pcm["precision"].keys())

    return {
        "classNames": cn,
        "modelNames": model_names,
        "modelColors": [MODEL_COLORS.get(m, "#10b981") for m in model_names],
        "precision": {m: pcm["precision"][m] for m in model_names},
        "recall": {m: pcm["recall"][m] for m in model_names},
    }


@router.get("/training-curve/{model_name}")
def training_curve(model_name: str) -> dict:
    history = _load_json(HISTORY_FILE)
    if model_name not in history:
        raise HTTPException(status_code=404, detail=f"模型 {model_name} 训练历史不存在")
    h = history[model_name]
    n = len(h["train_loss"])
    best_ep = max(range(n), key=lambda i: h["val_acc"][i]) + 1

    return {
        "model": model_name,
        "epochs": [i + 1 for i in range(n)],
        "bestEpoch": best_ep,
        "loss": {
            "train": h["train_loss"],
            "val": h["val_loss"],
        },
        "acc": {
            "train": h["train_acc"],
            "val": h["val_acc"],
        },
    }

# 单图预测概率（给前端柱状图用） — 数据来自 predict API 的返回
@router.get("/predict/probs")
def predict_probs_placeholder() -> dict:
    """占位 — 真实数据由 POST /api/predict 返回，前端直接从预测结果提取。"""
    return {"message": "请用 POST /api/predict 获取预测概率"}
