"""
可视化工具：matplotlib 统一主题 + 各类图表生成函数。

所有函数返回 ``io.BytesIO`` PNG 缓冲，便于 FastAPI 直接 StreamingResponse。
"""

from __future__ import annotations

import io
from typing import Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # 无 GUI

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
)
from sklearn.preprocessing import LabelBinarizer

# ---- 生态科技风主题 ----
THEME = {
    "primary": "#10b981",
    "secondary": "#6366f1",
    "accent": "#8b5cf6",
    "warning": "#f59e0b",
    "danger": "#ef4444",
    "info": "#06b6d4",
    "bg": "#f0fdf4",
    "card": "#ffffff",
    "text": "#0f172a",
    "grid": "#d1fae5",
}

# 类别配色（生态系）
CLASS_PALETTE = [
    "#a0522d",  # cardboard - 棕色
    "#2ecc71",  # glass - 翠绿
    "#95a5a6",  # metal - 银灰
    "#3498db",  # paper - 天蓝
    "#e67e22",  # plastic - 橙
    "#e74c3c",  # trash - 红
]

# 模型配色（与前端 MODEL_META 一致）
MODEL_PALETTE = ["#10b981", "#6366f1", "#f59e0b", "#8b5cf6"]


def _setup_chinese_font() -> None:
    """配置中文字体（Windows 默认 Microsoft YaHei；其它系统需替换）。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["savefig.dpi"] = 110
    plt.rcParams["figure.dpi"] = 100
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    plt.rcParams["legend.fontsize"] = 10


def _to_png_bytes(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def fig_to_png_bytes(fig) -> io.BytesIO:
    """公开入口：把 matplotlib Figure 序列化为 PNG 字节流。"""
    return _to_png_bytes(fig)



# 1. 类别分布（柱状图 + 饼图）

def plot_class_distribution(class_counts: dict[str, int], class_names_cn: List[str]) -> io.BytesIO:
    _setup_chinese_font()
    sns.set_theme(style="whitegrid", font=plt.rcParams["font.sans-serif"][0])

    total = sum(class_counts.values())
    counts = [class_counts[c] for c in class_counts]
    names = list(class_counts.keys())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("TrashNet 类别分布探索", fontsize=16, fontweight="bold", y=1.02)

    # 柱状图
    bars = axes[0].bar(names, counts, color=CLASS_PALETTE[: len(names)], edgecolor="white", linewidth=1.0)
    for bar, count in zip(bars, counts):
        pct = count / total * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_title("各类别样本数量", fontweight="bold")
    axes[0].set_xlabel("类别")
    axes[0].set_ylabel("图像数量")
    axes[0].tick_params(axis="x", rotation=15)

    # 饼图
    axes[1].pie(
        counts,
        labels=class_names_cn,
        colors=CLASS_PALETTE[: len(names)],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
    )
    axes[1].set_title("类别比例", fontweight="bold")

    plt.tight_layout()
    return _to_png_bytes(fig)



# 2. 图像尺寸 + 长宽比

def plot_dimensions(
    dim_data: dict[str, List[Tuple[int, int]]], class_names_cn: List[str]
) -> io.BytesIO:
    _setup_chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("TrashNet 图像尺寸与长宽比分析", fontsize=16, fontweight="bold", y=1.02)

    # 散点
    for i, (cls, dims) in enumerate(dim_data.items()):
        ws = [d[0] for d in dims]
        hs = [d[1] for d in dims]
        axes[0].scatter(ws, hs, alpha=0.55, label=class_names_cn[i], color=CLASS_PALETTE[i], s=28)
    axes[0].set_xlabel("宽度（像素）")
    axes[0].set_ylabel("高度（像素）")
    axes[0].set_title("各类别图像宽高分布", fontweight="bold")
    axes[0].legend(fontsize=9, ncol=2, loc="best")

    # 长宽比直方图
    for i, (cls, dims) in enumerate(dim_data.items()):
        ratios = [d[0] / d[1] for d in dims]
        axes[1].hist(ratios, bins=20, alpha=0.5, label=class_names_cn[i], color=CLASS_PALETTE[i])
    axes[1].set_xlabel("长宽比（W/H）")
    axes[1].set_ylabel("频数")
    axes[1].set_title("长宽比分布", fontweight="bold")
    axes[1].legend(fontsize=9, ncol=2, loc="best")

    plt.tight_layout()
    return _to_png_bytes(fig)



# 3. RGB 通道均值 + 亮度均值

def plot_color_stats(color_stats: dict, class_names_cn: List[str]) -> io.BytesIO:
    _setup_chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("TrashNet 颜色与亮度统计", fontsize=16, fontweight="bold", y=1.02)

    x = np.arange(len(color_stats))
    w = 0.25
    axes[0].bar(
        x - w,
        [color_stats[c]["r"] for c in color_stats],
        w,
        label="R",
        color="#e74c3c",
        alpha=0.85,
    )
    axes[0].bar(
        x,
        [color_stats[c]["g"] for c in color_stats],
        w,
        label="G",
        color="#2ecc71",
        alpha=0.85,
    )
    axes[0].bar(
        x + w,
        [color_stats[c]["b"] for c in color_stats],
        w,
        label="B",
        color="#3498db",
        alpha=0.85,
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(class_names_cn, rotation=15)
    axes[0].set_ylabel("平均像素强度")
    axes[0].set_title("各类别 RGB 通道均值", fontweight="bold")
    axes[0].legend()

    bright_means = [color_stats[c]["brightness"] for c in color_stats]
    bright_stds = [color_stats[c]["brightness_std"] for c in color_stats]
    bars = axes[1].bar(
        class_names_cn,
        bright_means,
        color=CLASS_PALETTE[: len(class_names_cn)],
        yerr=bright_stds,
        capsize=4,
    )
    for bar, val in zip(bars, bright_means):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[1].set_ylabel("平均亮度")
    axes[1].set_title("各类别亮度均值（±标准差）", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    return _to_png_bytes(fig)



# 4. 四模型预测概率柱状对比（单图）

def plot_prediction_comparison(
    img_rgb: np.ndarray, model_results: Sequence[dict]
) -> io.BytesIO:
    _setup_chinese_font()
    fig, axes = plt.subplots(1, len(model_results) + 1, figsize=(4.5 * (len(model_results) + 1), 4.2))
    fig.suptitle("四模型单图预测对比", fontsize=16, fontweight="bold", y=1.02)

    axes[0].imshow(img_rgb)
    axes[0].set_title("输入图像", fontweight="bold")
    axes[0].axis("off")

    class_labels = [c["name_cn"] for c in model_results[0]["class_names_cn_list"]]

    for i, res in enumerate(model_results):
        ax = axes[i + 1]
        probs_pct = [p * 100 for p in res["probs"]]
        bars = ax.bar(class_labels, probs_pct, color=MODEL_PALETTE[i], alpha=0.85)
        # 高亮预测类别
        pred_idx = res["class_names"].index(res["pred_class"])
        bars[pred_idx].set_color("#10b981")
        bars[pred_idx].set_alpha(1.0)

        ax.set_title(f'{res["name"]}\n→ {res["pred_class_cn"]} ({res["confidence"] * 100:.1f}%)', fontweight="bold")
        ax.set_ylim(0, 105)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("概率 (%)" if i == 0 else "")

    plt.tight_layout()
    return _to_png_bytes(fig)



# 5. 四模型雷达图

def plot_radar_chart(results_df: list[dict], metrics: list[str]) -> io.BytesIO:
    _setup_chinese_font()
    labels = [m.replace("_", " ").title() for m in metrics]
    labels_cn_map = {
        "Accuracy": "准确率",
        "Macro Precision": "宏精确率",
        "Macro Recall": "宏召回率",
        "Macro F1": "宏 F1",
        "Macro Auc": "宏 AUC",
    }
    labels = [labels_cn_map.get(l, l) for l in labels]
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(111, polar=True)

    for idx, row in enumerate(results_df):
        values = [row[m] for m in metrics]
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=row["model"], color=MODEL_PALETTE[idx])
        ax.fill(angles, values, alpha=0.15, color=MODEL_PALETTE[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=9)
    ax.set_title("四模型雷达图对比", pad=20, fontweight="bold", fontsize=15)
    ax.legend(loc="upper right", bbox_to_anchor=(1.30, 1.10), fontsize=11)
    ax.grid(linestyle="--", alpha=0.6)

    plt.tight_layout()
    return _to_png_bytes(fig)



# 6. 5 指标柱状对比

def plot_metrics_comparison(results_df: list[dict], metrics: list[str]) -> io.BytesIO:
    _setup_chinese_font()
    n_metrics = len(metrics)
    cols = 3
    rows = (n_metrics + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows))
    axes = np.array(axes).ravel()

    labels_cn_map = {
        "accuracy": "准确率",
        "macro_precision": "宏精确率",
        "macro_recall": "宏召回率",
        "macro_f1": "宏 F1",
        "macro_auc": "宏 AUC",
    }

    model_names = [r["model"] for r in results_df]
    for i, metric in enumerate(metrics):
        values = [r[metric] for r in results_df]
        bars = axes[i].bar(model_names, values, color=MODEL_PALETTE[: len(model_names)], edgecolor="white", linewidth=1.0)
        axes[i].set_title(labels_cn_map.get(metric, metric), fontweight="bold")
        axes[i].set_ylim(0, 1.10)
        axes[i].tick_params(axis="x", rotation=12)
        for bar, val in zip(bars, values):
            axes[i].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
    for j in range(n_metrics, len(axes)):
        axes[j].axis("off")

    plt.suptitle("四模型五项指标综合对比", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    return _to_png_bytes(fig)



# 7. 单模型混淆矩阵

def plot_confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], class_names_cn: List[str], model_name: str, cmap: str = "Blues"
) -> io.BytesIO:
    _setup_chinese_font()
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=class_names_cn,
        yticklabels=class_names_cn,
        linewidths=0.6,
        cbar_kws={"shrink": 0.75},
        ax=ax,
    )
    acc = float(np.mean(np.asarray(y_pred) == np.asarray(y_true)))
    ax.set_title(f"混淆矩阵 · {model_name}（Accuracy={acc:.4f}）", fontweight="bold", fontsize=14)
    ax.set_xlabel("预测类别", fontsize=12)
    ax.set_ylabel("真实类别", fontsize=12)
    plt.tight_layout()
    return _to_png_bytes(fig)



# 8. 四模型 ROC 叠加

def plot_roc_curves(
    per_model_probs: dict,  # {model_name: (y_true, y_prob, n_classes)}
    class_names_cn: List[str],
) -> io.BytesIO:
    _setup_chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 8a. 每个类别各模型的 ROC 微平均
    lb = LabelBinarizer()
    # 用第一个模型的 y_true 即可（一般所有模型共享同一测试集）
    first_y = next(iter(per_model_probs.values()))[0]
    y_bin = lb.fit_transform(first_y)

    colors = ["#e74c3c", "#8e44ad", "#2980b9", "#27ae60", "#f39c12", "#16a085"]
    for i, cls in enumerate(class_names_cn):
        ax = axes[0]
        for j, (model_name, (y_true, y_prob, _)) in enumerate(per_model_probs.items()):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            auc = roc_auc_score(y_bin[:, i], y_prob[:, i])
            ax.plot(
                fpr,
                tpr,
                color=colors[j],
                linewidth=1.5,
                alpha=0.85,
                label=f"{model_name} (AUC={auc:.3f})",
            )
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        ax.set_title(f"ROC 曲线 · 类别 {cls}", fontweight="bold")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, loc="lower right")

    # 8b. 各模型宏平均 ROC
    ax2 = axes[1]
    for j, (model_name, (y_true, y_prob, n_classes)) in enumerate(per_model_probs.items()):
        # macro-average ROC: 把所有类别 (fpr, tpr) 拼接后统一求 AUC
        all_fpr = np.unique(np.concatenate([roc_curve(y_bin[:, i], y_prob[:, i])[0] for i in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            mean_tpr += np.interp(all_fpr, fpr, tpr)
        mean_tpr /= n_classes
        macro_auc = roc_auc_score(y_bin, y_prob, average="macro")
        ax2.plot(all_fpr, mean_tpr, color=MODEL_PALETTE[j], linewidth=2.2, label=f"{model_name} (Macro AUC={macro_auc:.3f})")
    ax2.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random")
    ax2.set_title("四模型宏平均 ROC 叠加", fontweight="bold")
    ax2.set_xlabel("FPR")
    ax2.set_ylabel("TPR")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=9, loc="lower right")

    plt.tight_layout()
    return _to_png_bytes(fig)



# 9. 训练曲线（loss + accuracy）

def plot_training_curves(history: dict, model_name: str) -> io.BytesIO:
    _setup_chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name} 训练曲线", fontsize=15, fontweight="bold", y=1.02)

    epochs = range(1, len(history["train_loss"]) + 1)
    best_ep = int(np.argmax(history["val_acc"])) + 1

    # Loss
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], label="训练损失", color="#2196F3", linewidth=1.8)
    ax.plot(epochs, history["val_loss"], label="验证损失", color="#FF5722", linewidth=1.8, linestyle="--")
    ax.axvline(best_ep, color="gray", linestyle=":", alpha=0.7, label=f"最佳 epoch={best_ep}")
    ax.set_title("Loss 曲线", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    # Accuracy
    ax2 = axes[1]
    ax2.plot(epochs, history["train_acc"], label="训练准确率", color="#4CAF50", linewidth=1.8)
    ax2.plot(epochs, history["val_acc"], label="验证准确率", color="#FF9800", linewidth=1.8, linestyle="--")
    ax2.axvline(best_ep, color="gray", linestyle=":", alpha=0.7, label=f"最佳 epoch={best_ep}")
    ax2.set_title("Accuracy 曲线", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1.05)
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    return _to_png_bytes(fig)



# 10. 预处理流程 6 步

def plot_preprocess_pipeline(steps: dict, class_names_cn: List[str]) -> io.BytesIO:
    _setup_chinese_font()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("预处理 + 分割完整流程", fontsize=16, fontweight="bold", y=1.01)

    raw = steps["raw"]
    resized = steps["resized"]
    clahe = steps["clahe"]
    blurred = steps["blurred"]
    mask = steps["mask"]
    overlay = steps["overlay"]

    # 1 原图
    axes[0, 0].imshow(raw)
    axes[0, 0].set_title("(1) 原始图像", fontweight="bold")
    axes[0, 0].axis("off")

    # 2 Resize
    axes[0, 1].imshow(resized)
    axes[0, 1].set_title("(2) Resize 224×224", fontweight="bold")
    axes[0, 1].axis("off")

    # 3 CLAHE
    axes[0, 2].imshow(clahe)
    axes[0, 2].set_title("(3) CLAHE 增强", fontweight="bold")
    axes[0, 2].axis("off")

    # 4 Gaussian Blur
    axes[1, 0].imshow(blurred)
    axes[1, 0].set_title("(4) 高斯模糊", fontweight="bold")
    axes[1, 0].axis("off")

    # 5 分割掩膜
    axes[1, 1].imshow(mask, cmap="gray")
    axes[1, 1].set_title(f"(5) 分割掩膜（覆盖 {mask.mean() * 100:.1f}%）", fontweight="bold")
    axes[1, 1].axis("off")

    # 6 叠加
    axes[1, 2].imshow(overlay)
    axes[1, 2].set_title("(6) 叠加效果", fontweight="bold")
    axes[1, 2].axis("off")

    plt.tight_layout()
    return _to_png_bytes(fig)



# 11. 手工特征 4 视图

def plot_manual_features(
    preprocessed: np.ndarray, color_hist: np.ndarray, hog_vis: np.ndarray, glcm_heat: np.ndarray, lbp_hist: np.ndarray
) -> io.BytesIO:
    _setup_chinese_font()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("手工特征可视化", fontsize=15, fontweight="bold", y=1.01)

    axes[0, 0].imshow(preprocessed)
    axes[0, 0].set_title("预处理图像", fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].bar(range(len(color_hist)), color_hist, color="steelblue", alpha=0.75)
    axes[0, 1].set_title(f"HSV 颜色直方图（{len(color_hist)} 维）", fontweight="bold")
    axes[0, 1].set_xlabel("Bin 索引")
    axes[0, 1].set_ylabel("归一化值")

    axes[1, 0].imshow(hog_vis, cmap="gray")
    axes[1, 0].set_title("HOG 梯度方向可视化", fontweight="bold")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(glcm_heat, cmap="hot", aspect="auto")
    axes[1, 1].set_title("GLCM 灰度共生矩阵热力图", fontweight="bold")
    axes[1, 1].set_xlabel("灰度等级 j")
    axes[1, 1].set_ylabel("灰度等级 i")

    plt.tight_layout()
    return _to_png_bytes(fig)



# 12. LBP 直方图

def plot_lbp_histogram(lbp_feat: np.ndarray) -> io.BytesIO:
    _setup_chinese_font()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(range(len(lbp_feat)), lbp_feat, color="#10b981", alpha=0.85)
    ax.set_title("LBP Uniform 模式直方图", fontweight="bold", fontsize=14)
    ax.set_xlabel("LBP 模式")
    ax.set_ylabel("密度")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    return _to_png_bytes(fig)



# 13. 深度学习中间层 feature map（每张子图一个通道）

def plot_feature_maps(feature_maps: np.ndarray, layer_name: str, max_channels: int = 8) -> io.BytesIO:
    _setup_chinese_font()
    if feature_maps.ndim == 4:
        feature_maps = feature_maps[0]
    n_ch = min(feature_maps.shape[0], max_channels)
    cols = 4
    rows = (n_ch + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.array(axes).reshape(-1)
    fig.suptitle(f"中间层特征图 · {layer_name}（前 {n_ch} 个通道）", fontsize=14, fontweight="bold", y=1.01)
    for i in range(n_ch):
        axes[i].imshow(feature_maps[i], cmap="viridis")
        axes[i].set_title(f"ch-{i}", fontsize=9)
        axes[i].axis("off")
    for j in range(n_ch, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    return _to_png_bytes(fig)



# 14. Grad-CAM 叠加

def plot_gradcam(image_rgb: np.ndarray, heatmap: np.ndarray, overlay: np.ndarray, model_name: str, pred_class_cn: str) -> io.BytesIO:
    _setup_chinese_font()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.suptitle(f"Grad-CAM · {model_name}（预测：{pred_class_cn}）", fontsize=14, fontweight="bold", y=1.02)
    axes[0].imshow(image_rgb)
    axes[0].set_title("原图", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("热力图", fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("叠加效果", fontweight="bold")
    axes[2].axis("off")

    plt.tight_layout()
    return _to_png_bytes(fig)



# 15. 各类别精确率/召回率柱状（多模型对比）

def plot_per_class_pr_recall(per_class_data: dict, class_names_cn: List[str]) -> io.BytesIO:
    """
    per_class_data: {
        "precision": {model_name: [per_class]},
        "recall":    {model_name: [per_class]},
    }
    """
    _setup_chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("各类别精确率 / 召回率对比", fontsize=15, fontweight="bold", y=1.02)

    x = np.arange(len(class_names_cn))
    width = 0.2

    for ax, metric, title in [
        (axes[0], "precision", "精确率 (Precision)"),
        (axes[1], "recall", "召回率 (Recall)"),
    ]:
        for i, (model_name, values) in enumerate(per_class_data[metric].items()):
            ax.bar(x + (i - 1.5) * width, values, width, label=model_name, color=MODEL_PALETTE[i], alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(class_names_cn, rotation=12)
        ax.set_ylabel(metric)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 1.1)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)

    plt.tight_layout()
    return _to_png_bytes(fig)


__all__ = [
    "THEME",
    "CLASS_PALETTE",
    "MODEL_PALETTE",
    "fig_to_png_bytes",
    "plot_class_distribution",
    "plot_dimensions",
    "plot_color_stats",
    "plot_prediction_comparison",
    "plot_radar_chart",
    "plot_metrics_comparison",
    "plot_confusion_matrix",
    "plot_roc_curves",
    "plot_training_curves",
    "plot_preprocess_pipeline",
    "plot_manual_features",
    "plot_lbp_histogram",
    "plot_feature_maps",
    "plot_gradcam",
    "plot_per_class_pr_recall",
]
