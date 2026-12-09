"""数据探索 (EDA) 接口。"""

from __future__ import annotations

import json
import os

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from ..core.config import DATA_DIR
from ..core.plots import plot_class_distribution, plot_color_stats, plot_dimensions

router = APIRouter(prefix="/api/eda", tags=["eda"])

DATA_FILE = os.path.join(DATA_DIR, "eda_data.json")


def _load_eda() -> dict:
    if not os.path.exists(DATA_FILE):
        raise HTTPException(
            status_code=500,
            detail="EDA 数据未生成。请先运行 backend/scripts/build_eda_cache.py",
        )
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/summary")
def get_summary() -> dict:
    data = _load_eda()
    return {
        "total_images": data["total_images"],
        "num_classes": data["num_classes"],
        "class_names_en": data["class_names_en"],
        "class_names_cn": data["class_names_cn"],
        "class_counts": data["class_counts"],
        "max_class": data["max_class"],
        "min_class": data["min_class"],
        "imbalance_ratio": data["imbalance_ratio"],
    }


@router.get("/distribution")
def get_distribution() -> StreamingResponse:
    data = _load_eda()
    png = plot_class_distribution(data["class_counts"], data["class_names_cn"])
    return StreamingResponse(png, media_type="image/png")


@router.get("/dimensions")
def get_dimensions() -> StreamingResponse:
    data = _load_eda()
    dim_data = {k: [tuple(x) for x in v] for k, v in data["dim_data"].items()}
    png = plot_dimensions(dim_data, data["class_names_cn"])
    return StreamingResponse(png, media_type="image/png")


@router.get("/color")
def get_color() -> StreamingResponse:
    data = _load_eda()
    png = plot_color_stats(data["color_stats"], data["class_names_cn"])
    return StreamingResponse(png, media_type="image/png")
