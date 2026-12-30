"""预处理 + 分割演示接口（支持 CLAHE / Canny 调参）。"""

from __future__ import annotations

import io

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image

from ..core.plots import plot_preprocess_pipeline
from ..core.preprocess import preprocess_pipeline_steps
from ..core.segment import segment_object, segmentation_pipeline_steps

router = APIRouter(prefix="/api/preprocess", tags=["preprocess"])

# 避免每次请求都让前端上传
DEMO_IMG_DIR = "test_img"

_DEMO_MISSING_HINT = (
    "缺少演示图片。请先运行 scripts/download_dataset.py 下载数据集，"
    "再运行 scripts/prepare_demo_images.py 生成 code/backend/test_img/ 下的演示图。"
)


def _load_demo_image(name: str = "cardboard3.jpg") -> np.ndarray:
    import os

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), DEMO_IMG_DIR, name)
    if not os.path.exists(path):
        raise HTTPException(status_code=503, detail=f"{_DEMO_MISSING_HINT}（缺少 {name}）")
    pil = Image.open(path).convert("RGB")
    return np.array(pil)


def _overlay_image(img_rgb: np.ndarray, mask: np.ndarray, color: tuple = (16, 185, 129)) -> np.ndarray:
    """将分割掩膜以半透明彩色叠加到原图。"""
    overlay = img_rgb.copy()
    overlay_color = np.zeros_like(img_rgb)
    overlay_color[mask] = color
    return cv2.addWeighted(overlay_color, 0.4, overlay, 0.6, 0)


def _process_image(img_rgb: np.ndarray, clip_limit: float, canny_low: int, canny_high: int) -> dict:
    """图像处理流水线，组装 6 步结果。"""
    # 预处理 4 步
    pre = preprocess_pipeline_steps(img_rgb, clip_limit=float(clip_limit))
    # 分割（在预处理后的图上做）
    seg_steps = segmentation_pipeline_steps(
        pre["blurred"], canny_low=int(canny_low), canny_high=int(canny_high)
    )
    mask = seg_steps["final_mask"]

    # 把 mask 缩放回原图尺寸做叠加
    h, w = img_rgb.shape[:2]
    mask_full = cv2.resize(
        mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    overlay = _overlay_image(img_rgb, mask_full)

    return {
        "raw": img_rgb,
        "resized": pre["resized"],
        "clahe": pre["clahe"],
        "blurred": pre["blurred"],
        "mask": cv2.resize(mask.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST),
        "overlay": overlay,
    }


@router.get("")
async def preprocess_demo_get(
    t: int = Query(0, description="cache buster"),
    clip_limit: float = Query(2.0),
    canny_low: int = Query(30),
    canny_high: int = Query(90),
    sample: str = Query("cardboard3.jpg", description="demo image filename"),
) -> StreamingResponse:
    """GET 模式：使用预置演示图，返回 6 步可视化 PNG。"""
    try:
        img_rgb = _load_demo_image(sample)
        steps = _process_image(img_rgb, clip_limit, canny_low, canny_high)
        png_buf = plot_preprocess_pipeline(steps, [])
    except FileNotFoundError:
        img_rgb = _load_demo_image("cardboard3.jpg")
        steps = _process_image(img_rgb, clip_limit, canny_low, canny_high)
        png_buf = plot_preprocess_pipeline(steps, [])
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"预处理失败：{e}") from e
    return StreamingResponse(png_buf, media_type="image/png")


@router.post("")
async def preprocess_demo(
    image: UploadFile = File(...),
    clip_limit: float = Form(2.0),
    canny_low: int = Form(30),
    canny_high: int = Form(90),
) -> StreamingResponse:
    """POST 模式：上传图片，返回 6 步可视化 PNG。"""
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件 (jpg/png/webp)")
    image_bytes = await image.read()
    try:
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_rgb = np.array(pil)

        steps = _process_image(img_rgb, clip_limit, canny_low, canny_high)
        png_buf = plot_preprocess_pipeline(steps, [])
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"预处理失败：{e}") from e
    return StreamingResponse(png_buf, media_type="image/png")


@router.post("/steps")
async def preprocess_steps(
    image: UploadFile = File(...),
    clip_limit: float = Form(2.0),
) -> dict:
    """返回预处理每步的中间图像（base64 编码），便于前端单独展示。"""
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件 (jpg/png/webp)")
    image_bytes = await image.read()
    pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_rgb = np.array(pil)
    pre = preprocess_pipeline_steps(img_rgb, clip_limit=float(clip_limit))
    mask = segment_object(pre["blurred"])

    h, w = img_rgb.shape[:2]
    mask_full = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    overlay = _overlay_image(img_rgb, mask_full)

    steps = {
        "raw": img_rgb,
        "resized": pre["resized"],
        "clahe": pre["clahe"],
        "blurred": pre["blurred"],
        "mask": (mask.astype(np.uint8) * 255),
        "overlay": overlay,
    }
    return _steps_to_base64(steps)


def _steps_to_base64(steps: dict) -> dict:
    import base64

    out = {}
    for k, v in steps.items():
        ok, buf = cv2.imencode(".png", cv2.cvtColor(v, cv2.COLOR_RGB2BGR) if v.ndim == 3 else v)
        if not ok:
            out[k] = ""
        else:
            out[k] = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")
    return {"steps": out}
