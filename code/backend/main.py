"""
慧眼识物 · AI 垃圾分类实验室 — FastAPI 入口

启动：
    uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .api import classes, charts, compare, eda, features, models_info, predict, preprocess
from .core.config import CLASS_INFO, CLASS_NAMES_EN, MODELS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger("aistudyweb")

app = FastAPI(
    title="慧眼识物 · AI 垃圾分类实验室",
    description=(
        "TrashNet 数据集 + 4 个分类模型（SVM / Random Forest / Custom CNN / MobileNetV2）"
        "的可视化对比平台。"
    ),
    version="1.0.0",
)

# CORS（开发期允许 Vite 5173）
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 路由挂载
app.include_router(classes.router)
app.include_router(predict.router)
app.include_router(preprocess.router)
app.include_router(eda.router)
app.include_router(features.router)
app.include_router(models_info.router)
app.include_router(compare.router)
app.include_router(charts.router)


@app.get("/")
def root() -> dict:
    return {
        "name": "慧眼识物 · AI 垃圾分类实验室",
        "slogan": "看见每一份垃圾的归属",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "predict": "/api/predict",
            "preprocess": "/api/preprocess",
            "eda": "/api/eda/*",
            "models_info": "/api/models/info",
            "compare": "/api/compare/*",
            "charts": "/api/charts/*",
            "classes": "/api/classes",
        },
        "classes": [
            {"en": c, "cn": CLASS_INFO[c]["cn"], "color": CLASS_INFO[c]["color"]} for c in CLASS_NAMES_EN
        ],
    }


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.on_event("startup")
def on_startup() -> None:
    """进程启动时预加载 4 个模型。"""
    import torch  # noqa: F401

    log.info("启动慧眼识物 · AI 垃圾分类实验室后端…")
    try:
        from .core.models_dl import load_custom_cnn, load_mobilenetv2
        from .core.models_ml import load_rf, load_svm

        load_svm()
        log.info("SVM 已加载")
        load_rf()
        log.info("Random Forest 已加载")
        load_custom_cnn()
        log.info("Custom CNN 已加载")
        load_mobilenetv2()
        log.info("MobileNetV2 已加载")
    except Exception as e:  # noqa: BLE001
        log.error("模型加载失败：%s", e)


# 把 backend/models 暴露为静态路径（目录不存在时跳过挂载，避免启动即报错）
os.makedirs(MODELS_DIR, exist_ok=True)
app.mount("/static/models", StaticFiles(directory=MODELS_DIR), name="static_models")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("uvicorn backend.main:app --reload --port 8001", host="0.0.0.0", port=8000, reload=True)
