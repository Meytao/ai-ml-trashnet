"""单图四模型预测接口。"""

from __future__ import annotations

from io import BytesIO

import numpy as np  # noqa: F401  (used by the plot module)
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image  # noqa: F401

from ..core.inference import predict_all
from ..core.plots import plot_prediction_comparison

router = APIRouter(prefix="/api/predict", tags=["predict"])


@router.post("")
async def predict(image: UploadFile = File(...)) -> dict:
    """单图四模型预测，返回 JSON。"""
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件 (jpg/png/webp)")
    image_bytes = await image.read()
    try:
        return predict_all(image_bytes)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"预测失败：{e}") from e


@router.post("/visualize")
async def predict_visualize(image: UploadFile = File(...)) -> StreamingResponse:
    """返回四模型概率对比图（PNG 流）。"""
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件 (jpg/png/webp)")
    image_bytes = await image.read()
    try:
        result = predict_all(image_bytes)
        pil = Image.open(BytesIO(image_bytes)).convert("RGB")
        img_rgb = np.array(pil)
        # 给每个结果补全 class_names_cn_list
        for r in result["models"]:
            r["class_names_cn_list"] = r["class_names_cn"]
        png_buf = plot_prediction_comparison(img_rgb, result["models"])
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"生成可视化失败：{e}") from e
    return StreamingResponse(png_buf, media_type="image/png")
