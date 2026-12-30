"""
基于真实数据集 backend/dataset-resized 重建所有数据缓存。

运行：
    python -m backend.scripts.build_real_data
"""

from __future__ import annotations

import io, json, os, random, sys, time

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_DIR)

import cv2
import numpy as np
from PIL import Image
import torch, torch.nn.functional as F
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                              roc_auc_score, precision_recall_fscore_support)
from sklearn.preprocessing import LabelBinarizer

from backend.core.config import CLASS_NAMES_EN, CLASS_INFO, DATA_DIR, DATASET_DIR, CONFIG, RANDOM_STATE
from backend.core.features import extract_manual_features
from backend.core.models_ml import load_svm, load_rf
from backend.core.models_dl import load_custom_cnn, load_mobilenetv2, DEVICE

DATASET_PATH = DATASET_DIR  # TrashNet 数据集根目录（仓库根 dataset/dataset-resized/）
os.makedirs(DATA_DIR, exist_ok=True)

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# ── containers ──
confusion_models = {}
per_class_precision = {}
per_class_recall = {}
per_class_f1 = {}
roc_models = {}
model_results_list = []


# 1) Gather files

print("扫描数据集…")
all_paths, all_labels = [], []
for cls in CLASS_NAMES_EN:
    d = os.path.join(DATASET_PATH, cls)
    files = sorted([f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))])
    for f in files:
        all_paths.append(os.path.join(d, f))
        all_labels.append(CLASS_NAMES_EN.index(cls))
    print(f"  {cls}: {len(files)}")

all_paths = np.array(all_paths)
all_labels = np.array(all_labels, dtype=int)
print(f"  总计: {len(all_paths)}")


# 2) EDA

print("\n图像尺寸与颜色统计…")
SAMPLE_N = 30
dim_data = {cls: [] for cls in CLASS_NAMES_EN}
color_stats = {}

for cls_idx, cls in enumerate(CLASS_NAMES_EN):
    cls_dir = os.path.join(DATASET_PATH, cls)
    files = sorted(os.listdir(cls_dir))
    sample_files = random.sample(files, min(SAMPLE_N, len(files)))
    ch_r, ch_g, ch_b, brightness = [], [], [], []
    for f in sample_files:
        fpath = os.path.join(cls_dir, f)
        with Image.open(fpath) as img:
            w, h = img.size
            dim_data[cls].append([w, h])
        img_cv = cv2.imread(fpath)
        if img_cv is None: continue
        img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        s = cv2.resize(img_rgb, (64, 64))
        ch_r.append(float(s[:,:,0].mean()))
        ch_g.append(float(s[:,:,1].mean()))
        ch_b.append(float(s[:,:,2].mean()))
        brightness.append(float(cv2.cvtColor(s, cv2.COLOR_RGB2GRAY).mean()))
    color_stats[cls] = {
        "r": round(np.mean(ch_r), 1),
        "g": round(np.mean(ch_g), 1),
        "b": round(np.mean(ch_b), 1),
        "brightness": round(np.mean(brightness), 1),
        "brightness_std": round(np.std(brightness), 1),
    }

class_counts = {}
for cls in CLASS_NAMES_EN:
    class_counts[cls] = len(os.listdir(os.path.join(DATASET_PATH, cls)))

max_cls = max(class_counts, key=class_counts.get)
min_cls = min(class_counts, key=class_counts.get)

with open(os.path.join(DATA_DIR, "eda_data.json"), "w", encoding="utf-8") as f:
    json.dump({
        "total_images": sum(class_counts.values()),
        "num_classes": len(CLASS_NAMES_EN),
        "class_names_en": CLASS_NAMES_EN,
        "class_names_cn": [CLASS_INFO[c]["cn"] for c in CLASS_NAMES_EN],
        "class_counts": class_counts,
        "max_class": max_cls,
        "min_class": min_cls,
        "imbalance_ratio": round(class_counts[max_cls] / class_counts[min_cls], 2),
        "dim_data": dim_data,
        "color_stats": color_stats,
    }, f, ensure_ascii=False, indent=2)
print("eda_data.json")


# 3) Splits

X_tr_ml, X_te_ml, y_tr_ml, y_te_ml = train_test_split(
    all_paths, all_labels, test_size=0.20, random_state=RANDOM_STATE, stratify=all_labels)
X_tmp_dl, X_te_dl, y_tmp_dl, y_te_dl = train_test_split(
    all_paths, all_labels, test_size=0.15, random_state=RANDOM_STATE, stratify=all_labels)
X_tr_dl, X_va_dl, y_tr_dl, y_va_dl = train_test_split(
    X_tmp_dl, y_tmp_dl, test_size=0.15/0.85, random_state=RANDOM_STATE, stratify=y_tmp_dl)
print(f"ML test: {len(X_te_ml)}  |  DL test: {len(X_te_dl)}")


# 4) ML: build test features → evaluate SVM/RF

print("\n提取测试集手工特征 (506 张, ~15s)…")
t0 = time.time()
X_te_feat = []
nml = len(X_te_ml)
for i, p in enumerate(X_te_ml):
    if i % 50 == 0:
        print(f"特征提取: {i}/{nml}")
    img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    X_te_feat.append(extract_manual_features(img, CONFIG))
X_te_feat = np.vstack(X_te_feat)
print(f"完成 ({time.time()-t0:.1f}s), shape={X_te_feat.shape}")

for model_key, loader_fn in [("SVM", load_svm), ("Random Forest", load_rf)]:
    print(f"评估 {model_key}…")
    model = loader_fn()
    y_pred = model.predict(X_te_feat)
    y_prob = model.predict_proba(X_te_feat)
    acc = float(accuracy_score(y_te_ml, y_pred))
    report = classification_report(y_te_ml, y_pred, target_names=CLASS_NAMES_EN, output_dict=True)
    y_bin = LabelBinarizer().fit_transform(y_te_ml)
    macro_auc = float(roc_auc_score(y_bin, y_prob, average="macro"))

    model_results_list.append({
        "model": model_key,
        "accuracy": round(acc, 4),
        "macro_precision": round(report["macro avg"]["precision"], 4),
        "macro_recall": round(report["macro avg"]["recall"], 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "macro_auc": round(macro_auc, 4),
    })
    confusion_models[model_key] = {"y_true": y_te_ml.tolist(), "y_pred": y_pred.tolist()}
    per_class_precision[model_key] = [round(report[c]["precision"], 4) for c in CLASS_NAMES_EN]
    per_class_recall[model_key] = [round(report[c]["recall"], 4) for c in CLASS_NAMES_EN]
    per_class_f1[model_key] = [round(report[c]["f1-score"], 4) for c in CLASS_NAMES_EN]
    roc_models[model_key] = {"y_true": y_te_ml.tolist(), "y_prob": y_prob.tolist(), "n_classes": 6}
    print(f"    Acc={acc:.4f}  F1={report['macro avg']['f1-score']:.4f}  AUC={macro_auc:.4f}")

del X_te_feat


# 5) DL inference

print("\n深度学习模型推理…")
val_tf = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

def dl_predict(paths, model, bs=32):
    model.eval()
    probs = []
    n = len(paths)
    for i in range(0, n, bs):
        batch = [val_tf(Image.open(p).convert("RGB")) for p in paths[i:i+bs]]
        with torch.no_grad():
            p = F.softmax(model(torch.stack(batch).to(DEVICE)), dim=1).cpu().numpy()
            probs.extend(p)
    return np.array(probs)

for model_key, loader_fn in [("Custom CNN", load_custom_cnn), ("MobileNetV2", load_mobilenetv2)]:
    print(f"评估 {model_key}…")
    model = loader_fn()
    y_prob = dl_predict(X_te_dl, model)
    y_pred = np.argmax(y_prob, axis=1)
    acc = float(accuracy_score(y_te_dl, y_pred))
    report = classification_report(y_te_dl, y_pred, target_names=CLASS_NAMES_EN, output_dict=True)
    y_bin = LabelBinarizer().fit_transform(y_te_dl)
    macro_auc = float(roc_auc_score(y_bin, y_prob, average="macro"))

    model_results_list.append({
        "model": model_key,
        "accuracy": round(acc, 4),
        "macro_precision": round(report["macro avg"]["precision"], 4),
        "macro_recall": round(report["macro avg"]["recall"], 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "macro_auc": round(macro_auc, 4),
    })
    confusion_models[model_key] = {"y_true": y_te_dl.tolist(), "y_pred": y_pred.tolist()}
    per_class_precision[model_key] = [round(report[c]["precision"], 4) for c in CLASS_NAMES_EN]
    per_class_recall[model_key] = [round(report[c]["recall"], 4) for c in CLASS_NAMES_EN]
    per_class_f1[model_key] = [round(report[c]["f1-score"], 4) for c in CLASS_NAMES_EN]
    roc_models[model_key] = {"y_true": y_te_dl.tolist(), "y_prob": y_prob.tolist(), "n_classes": 6}
    print(f"    Acc={acc:.4f}  F1={report['macro avg']['f1-score']:.4f}  AUC={macro_auc:.4f}")


# 6) Save

print("\n保存…")
for name, data in [
    ("model_results.json", model_results_list),
    ("per_class_metrics.json", {"class_names_en": CLASS_NAMES_EN, "class_names_cn": [CLASS_INFO[c]["cn"] for c in CLASS_NAMES_EN], "precision": per_class_precision, "recall": per_class_recall, "f1": per_class_f1}),
    ("confusion_data.json", {"class_names_en": CLASS_NAMES_EN, "class_names_cn": [CLASS_INFO[c]["cn"] for c in CLASS_NAMES_EN], "models": confusion_models}),
    ("roc_data.json", {"class_names_en": CLASS_NAMES_EN, "class_names_cn": [CLASS_INFO[c]["cn"] for c in CLASS_NAMES_EN], "models": roc_models}),
]:
    with open(os.path.join(DATA_DIR, name), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2 if name != "roc_data.json" else None)
    print(f"{name}")

print("\n" + "=" * 60)
print("真实数据评估完成 — 全部来源于 backend/dataset-resized")
for r in model_results_list:
    print(f"  {r['model']:<20} Acc={r['accuracy']:.4f}  F1={r['macro_f1']:.4f}  AUC={r['macro_auc']:.4f}")
