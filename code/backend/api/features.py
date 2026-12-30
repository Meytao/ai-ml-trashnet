"""特征可视化接口（手工特征 + 深度学习特征 + Grad-CAM）。"""

from __future__ import annotations

import io
from io import BytesIO

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image
from skimage.exposure import rescale_intensity
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from torchvision import transforms

from ..core.config import (
    CLASS_NAMES_EN,
    CONFIG,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from ..core.features import (
    extract_color_histogram,
    extract_glcm_features,
    extract_lbp_features,
)
from ..core.gradcam import GradCAM, overlay_heatmap
from ..core.models_dl import DEVICE, get_gradcam_target_layer, load_custom_cnn, load_mobilenetv2
from ..core.plots import (  # noqa: F401
    plot_feature_maps,
    plot_gradcam,
    plot_lbp_histogram,
    plot_manual_features,
)
from ..core.preprocess import preprocess_image
from ..core.segment import segment_object

router = APIRouter(prefix="/api/features", tags=["features"])


_DEMO_MISSING_HINT = (
    "缺少演示图片。请先运行 scripts/download_dataset.py 下载数据集，"
    "再运行 scripts/prepare_demo_images.py 生成 code/backend/test_img/ 下的演示图。"
)


def _load_demo_image(name: str = "cardboard3.jpg"):
    import os

    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test_img", name
    )
    if not os.path.exists(path):
        raise HTTPException(status_code=503, detail=f"{_DEMO_MISSING_HINT}（缺少 {name}）")
    pil = Image.open(path).convert("RGB")
    return np.array(pil)


@router.get("/manual")
async def manual_features_get(
    sample: str = Query("cardboard3.jpg"),
) -> StreamingResponse:
    """GET 模式：使用预置演示图。"""
    try:
        img_rgb = _load_demo_image(sample)
    except HTTPException as exc:
        if exc.status_code != 503:
            raise
        img_rgb = _load_demo_image("cardboard3.jpg")

    pre = preprocess_image(img_rgb, CONFIG)
    mask = segment_object(pre)
    color_hist = extract_color_histogram(pre, mask, CONFIG)

    gray = cv2.cvtColor(pre, cv2.COLOR_RGB2GRAY)
    _, hog_vis = hog(
        gray,
        orientations=CONFIG.hog_orientations,
        pixels_per_cell=CONFIG.hog_pixels_per_cell,
        cells_per_block=CONFIG.hog_cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
        visualize=True,
    )
    hog_vis = rescale_intensity(hog_vis, in_range=(0, 1))

    glcm_gray = gray.copy()
    if mask is not None:
        glcm_gray = np.where(mask, glcm_gray, 0).astype(np.uint8)
    quant = np.clip(
        np.floor(glcm_gray.astype(np.float32) / 256 * CONFIG.glcm_levels).astype(np.uint8),
        0,
        CONFIG.glcm_levels - 1,
    )
    glcm = graycomatrix(
        quant,
        distances=[1],
        angles=[0.0],
        levels=CONFIG.glcm_levels,
        symmetric=True,
        normed=True,
    )
    glcm_heat = glcm[:, :, 0, 0]
    lbp_feat = extract_lbp_features(pre, mask, CONFIG)
    fig_buf = _plot_manual_features_grid(pre, color_hist, hog_vis, glcm_heat, lbp_feat)
    return StreamingResponse(fig_buf, media_type="image/png")


@router.get("/deep")
async def deep_features_get(
    sample: str = Query("cardboard3.jpg"),
    model_name: str = Query("MobileNetV2"),
) -> StreamingResponse:
    """GET 模式：使用预置演示图。"""
    try:
        img_rgb = _load_demo_image(sample)
    except HTTPException as exc:
        if exc.status_code != 503:
            raise
        img_rgb = _load_demo_image("cardboard3.jpg")

    val_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    tensor = val_transform(Image.fromarray(img_rgb)).unsqueeze(0).to(DEVICE)
    tensor.requires_grad_(True)

    if model_name == "Custom CNN":
        model = load_custom_cnn()
    else:
        model = load_mobilenetv2()
    model.eval()

    output = model(tensor)
    probs = F.softmax(output, dim=1).cpu().detach().numpy()[0]
    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES_EN[pred_idx]

    target_layer = get_gradcam_target_layer(model_name, model)
    gradcam = GradCAM(model, target_layer)
    heatmap = gradcam(tensor, pred_idx)
    h0, w0 = img_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w0, h0), interpolation=cv2.INTER_LINEAR)
    overlay = overlay_heatmap(img_rgb, heatmap_resized)

    fmap = features_capture = None
    capture: dict = {}

    def hook(_m, _i, o):
        capture["x"] = o.detach().cpu().numpy()

    h = target_layer.register_forward_hook(hook)
    with torch.no_grad():
        _ = model(tensor)
    h.remove()
    fmap = capture["x"]
    if fmap.ndim == 4:
        fmap = fmap[0]
    n_show = min(3, fmap.shape[0])

    fig_buf = _plot_deep_features_grid(img_rgb, fmap, heatmap, overlay, model_name, pred_class)
    return StreamingResponse(fig_buf, media_type="image/png")


@router.post("/manual")
async def manual_features(image: UploadFile = File(...)) -> StreamingResponse:
    """单图手工特征 4 视图。"""
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件")
    image_bytes = await image.read()
    pil = Image.open(BytesIO(image_bytes)).convert("RGB")
    img_rgb = np.array(pil)

    pre = preprocess_image(img_rgb, CONFIG)
    mask = segment_object(pre)

    # 1) HSV 直方图
    color_hist = extract_color_histogram(pre, mask, CONFIG)

    # 2) HOG 可视化
    gray = cv2.cvtColor(pre, cv2.COLOR_RGB2GRAY)
    _, hog_vis = hog(
        gray,
        orientations=CONFIG.hog_orientations,
        pixels_per_cell=CONFIG.hog_pixels_per_cell,
        cells_per_block=CONFIG.hog_cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
        visualize=True,
    )
    hog_vis = rescale_intensity(hog_vis, in_range=(0, 1))

    # 3) GLCM 热力图
    glcm_gray = gray.copy()
    if mask is not None:
        glcm_gray = np.where(mask, glcm_gray, 0).astype(np.uint8)
    quant = np.clip(
        np.floor(glcm_gray.astype(np.float32) / 256 * CONFIG.glcm_levels).astype(np.uint8),
        0,
        CONFIG.glcm_levels - 1,
    )
    glcm = graycomatrix(
        quant,
        distances=[1],
        angles=[0.0],
        levels=CONFIG.glcm_levels,
        symmetric=True,
        normed=True,
    )
    glcm_heat = glcm[:, :, 0, 0]

    # 4) LBP 直方图
    lbp_feat = extract_lbp_features(pre, mask, CONFIG)

    # 拼成 2×2 图
    fig_buf = _plot_manual_features_grid(pre, color_hist, hog_vis, glcm_heat, lbp_feat)
    return StreamingResponse(fig_buf, media_type="image/png")


def _plot_manual_features_grid(pre, color_hist, hog_vis, glcm_heat, lbp_feat) -> io.BytesIO:
    """2×2 布局：原图 / HSV 直方图 / HOG / GLCM"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("手工特征 4 视图", fontsize=15, fontweight="bold", y=1.01)

    axes[0, 0].imshow(pre)
    axes[0, 0].set_title("预处理图像", fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].bar(range(len(color_hist)), color_hist, color="steelblue", alpha=0.75)
    axes[0, 1].set_title(f"HSV 颜色直方图（{len(color_hist)} 维）", fontweight="bold")
    axes[0, 1].set_xlabel("Bin 索引")
    axes[0, 1].set_ylabel("归一化值")

    axes[1, 0].imshow(hog_vis, cmap="gray")
    axes[1, 0].set_title("HOG 梯度方向可视化", fontweight="bold")
    axes[1, 0].axis("off")

    im = axes[1, 1].imshow(glcm_heat, cmap="hot", aspect="auto")
    axes[1, 1].set_title("GLCM 灰度共生矩阵热力图", fontweight="bold")
    axes[1, 1].set_xlabel("灰度等级 j")
    axes[1, 1].set_ylabel("灰度等级 i")
    plt.colorbar(im, ax=axes[1, 1], shrink=0.85)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


@router.post("/lbp")
async def lbp_histogram(image: UploadFile = File(...)) -> StreamingResponse:
    """单独返回 LBP 直方图。"""
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件")
    image_bytes = await image.read()
    pil = Image.open(BytesIO(image_bytes)).convert("RGB")
    img_rgb = np.array(pil)
    pre = preprocess_image(img_rgb, CONFIG)
    mask = segment_object(pre)
    lbp_feat = extract_lbp_features(pre, mask, CONFIG)
    png = plot_lbp_histogram(lbp_feat)
    return StreamingResponse(png, media_type="image/png")


@router.post("/deep")
async def deep_features(
    image: UploadFile = File(...),
    model_name: str = Form("MobileNetV2"),
) -> StreamingResponse:
    """深度学习中间层特征图 + Grad-CAM 叠加（PNG 流）。"""
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件")
    if model_name not in ("Custom CNN", "MobileNetV2"):
        raise HTTPException(status_code=400, detail="model_name 必须为 Custom CNN 或 MobileNetV2")
    image_bytes = await image.read()
    pil = Image.open(BytesIO(image_bytes)).convert("RGB")
    img_rgb = np.array(pil)

    val_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    tensor = val_transform(pil).unsqueeze(0).to(DEVICE)
    tensor.requires_grad_(True)

    if model_name == "Custom CNN":
        model = load_custom_cnn()
    else:
        model = load_mobilenetv2()
    model.eval()

    # 前向传播
    output = model(tensor)
    probs = F.softmax(output, dim=1).cpu().detach().numpy()[0]
    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES_EN[pred_idx]

    # Grad-CAM
    target_layer = get_gradcam_target_layer(model_name, model)
    gradcam = GradCAM(model, target_layer)
    heatmap = gradcam(tensor, pred_idx)
    # 把热力图缩放回原图尺寸
    h0, w0 = img_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w0, h0), interpolation=cv2.INTER_LINEAR)
    overlay = overlay_heatmap(img_rgb, heatmap_resized)

    # 中间层特征图（用一个 hook 抓取）
    features_capture: dict = {}

    def hook(_m, _i, output):
        features_capture["x"] = output.detach().cpu().numpy()

    h = target_layer.register_forward_hook(hook)
    with torch.no_grad():
        _ = model(tensor)
    h.remove()
    fmap = features_capture["x"]

    png = _plot_deep_features_grid(img_rgb, fmap, heatmap, overlay, model_name, pred_class)
    return StreamingResponse(png, media_type="image/png")


def _plot_deep_features_grid(
    img_rgb: np.ndarray,
    fmap: np.ndarray,
    heatmap: np.ndarray,
    overlay: np.ndarray,
    model_name: str,
    pred_class: str,
) -> io.BytesIO:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1])
    fig.suptitle(f"深度学习特征 · {model_name}（预测：{pred_class}）", fontsize=15, fontweight="bold", y=0.99)

    # 第 1 行：原图 + 3 个中间层通道
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(img_rgb)
    ax.set_title("原图", fontweight="bold")
    ax.axis("off")

    if fmap.ndim == 4:
        fmap = fmap[0]
    n_show = min(3, fmap.shape[0])
    for i in range(n_show):
        ax = fig.add_subplot(gs[0, i + 1])
        ax.imshow(fmap[i], cmap="viridis")
        ax.set_title(f"中间层 ch-{i}", fontsize=10)
        ax.axis("off")

    # 第 2 行：热力图 + 叠加 + 文字说明
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(heatmap, cmap="jet")
    ax.set_title("Grad-CAM 热力图", fontweight="bold")
    ax.axis("off")

    ax = fig.add_subplot(gs[1, 1])
    ax.imshow(overlay)
    ax.set_title("叠加效果", fontweight="bold")
    ax.axis("off")

    ax = fig.add_subplot(gs[1, 2:])
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        f"模型：{model_name}\n预测类别：{pred_class}\n特征图尺寸：{tuple(fmap.shape)}",
        ha="center",
        va="center",
        fontsize=12,
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f0fdf4", edgecolor="#10b981", linewidth=1.5),
    )

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf
