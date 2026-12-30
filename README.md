# 慧眼识物 · AI 场景识别与可视化实验平台

一个以 **图像分类** 为核心的端到端平台：前端提供 6 个可视化页面，后端以 FastAPI 提供预处理、前景分割、特征提取、模型对比与单图推理的完整接口。

项目基于 **TrashNet 垃圾分类数据集** 实现了一套完整基线流水线：预处理 → 前景分割 → 手工/深度特征 → 四模型对比 → 单图预测。同一套流水线可直接迁移到其它垃圾图像的分类任务。

---

## 功能特性

前端 6 个页面对应的后端能力：

| 页面 | 路由 | 主要能力 |
| --- | --- | --- |
| 智能识别 | `/predict` | 上传单张图片，同时调用 SVM / Random Forest / Custom CNN / MobileNetV2 四模型推理，展示各模型的预测类别、置信度与 6 类概率分布，并汇总最高置信度、模型一致度（n/4）与该类别的回收建议 |
| 模型介绍 | `/models` | 四个模型的架构描述、超参数、训练配置、测试集性能指标、训练曲线（loss / accuracy）与优缺点对比 |
| 数据探索 | `/data` | 数据集总览卡片、类别分布柱状图 + 饼图、各类别像素强度（灰度）分布曲线、RGB 通道均值与亮度统计 |
| 特征可视化 | `/features` | 手工特征 4 视图（HSV 颜色直方图、HOG 梯度方向、GLCM 灰度共生矩阵热力图、LBP 直方图）与深度特征（中间层通道特征图 + Grad-CAM 热力图叠加，可在 Custom CNN / MobileNetV2 间切换） |
| 模型对比 | `/compare` | 四模型 × 5 指标（accuracy / macro precision / macro recall / macro F1 / macro AUC）的雷达图与分组柱状图、可切换模型的混淆矩阵、ROC 曲线叠加、各类别精确率与召回率对比 |
| 预处理演示 | `/preprocess` | 上传图片后实时调参（CLAHE clipLimit、Canny 低/高阈值），生成「原图 → Resize → CLAHE → 高斯模糊 → 分割掩膜 → 叠加」6 步流程图 |

后端 API（FastAPI，交互式文档位于 `/docs`）：

| 接口组 | 端点 | 用途 |
| --- | --- | --- |
| 预测 | `POST /api/predict`、`POST /api/predict/visualize` | 单图四模型预测（JSON）、概率对比图（PNG 流） |
| 预处理 | `GET\|POST /api/preprocess`、`POST /api/preprocess/steps` | 预处理与分割演示、逐步中间图（base64） |
| 数据探索 | `GET /api/eda/{summary,distribution,dimensions,color}` | 数据集统计与分布 |
| 特征 | `GET\|POST /api/features/{manual,deep,lbp}` | 手工特征与 Grad-CAM 可视化 |
| 模型 | `GET /api/models/{info,results,training-curve/{name},per-class-metrics}` | 模型元信息与性能指标 |
| 对比 | `GET /api/compare/{radar,metrics,per-class,confusion/{name},roc}` | 模型对比分析 |
| 图表 | `GET /api/charts/*` | 直接返回 ECharts option 的 JSON（前端主数据源） |
| 基础 | `GET /api/classes`、`GET /api/health`、`GET /` | 类别字典、健康检查、服务信息 |

---

## 项目结构

```
ai-ml-trashnet/
├── code/
│   ├── backend/                     # FastAPI 后端
│   │   ├── main.py                  # 应用入口、路由挂载、CORS、模型预加载
│   │   ├── requirements.txt
│   │   ├── api/                     # 路由层
│   │   │   ├── charts.py, classes.py, compare.py, eda.py, features.py
│   │   │   └── models_info.py, predict.py, preprocess.py
│   │   ├── core/                    # 核心算法层
│   │   │   ├── config.py, features.py, gradcam.py, inference.py
│   │   │   ├── models_dl.py, models_ml.py, plots.py
│   │   │   └── preprocess.py, segment.py
│   │   ├── data/                    # 预计算数据缓存（JSON）
│   │   │   ├── confusion_data.json, eda_data.json, model_results.json
│   │   │   └── per_class_metrics.json, roc_data.json, training_history.json
│   │   ├── models/                  # 训练产出的模型权重（本地生成，不随仓库分发）
│   │   │   ├── best_svm_model.pkl, best_random_forest_model.pkl
│   │   │   └── best_custom_cnn.pth, best_mobilenetv2.pth
│   │   ├── scripts/                 # 数据缓存重建脚本
│   │   │   ├── build_data_cache.py, build_intensity_data.py
│   │   │   └── build_real_data.py
│   │   └── test_img/                # 演示图片（来自数据集，本地生成）
│   ├── frontend/                    # Vue 3 + TypeScript + Vite 前端
│   │   ├── index.html, package.json, package-lock.json
│   │   ├── vite.config.ts, tsconfig.json, tsconfig.node.json
│   │   └── src/
│   │       ├── App.vue, main.ts
│   │       ├── api/                 # axios 封装（http.ts + 各业务模块）
│   │       ├── components/          # AppHeader / AppFooter / ImageUploader 等
│   │       ├── router/index.ts      # 6 个页面路由（hash 模式）
│   │       ├── stores/app.ts        # Pinia 状态
│   │       ├── styles/index.scss, types/index.ts
│   │       └── views/               # Compare / Data / Features / Models / Predict / Preprocess
│   └── train/
│       └── main.ipynb               # 训练笔记本（8 章）
├── scripts/                         # 数据集与演示图准备脚本
│   ├── download_dataset.py          # 下载 TrashNet 数据集（校验 SHA-256）
│   └── prepare_demo_images.py       # 从数据集生成后端演示图
└── dataset/                         # TrashNet 数据集（下载生成，不随仓库分发）
    └── dataset-resized/             #   6 类 × 2527 张，512×384
```

---

## 技术栈

**后端**（`code/backend/requirements.txt`）

| 分类 | 组件 | 用途 |
| --- | --- | --- |
| Web | `fastapi==0.115.5`、`uvicorn[standard]==0.32.1`、`pydantic==2.10.3`、`python-multipart==0.0.19` | 服务、路由、数据校验、文件上传 |
| 机器学习 | `scikit-learn==1.5.2`、`joblib==1.4.2` | SVM / Random Forest、模型序列化 |
| 深度学习 | `torch==2.4.1`、`torchvision==0.19.1` | Custom CNN、MobileNetV2 迁移学习 |
| 图像处理 | `opencv-python-headless==4.10.0.84`、`scikit-image==0.24.0`、`Pillow==10.4.0` | 分割、HOG / GLCM / LBP、缩放 |
| 数据处理 | `numpy==1.26.4`、`pandas==2.2.3` | 数组运算、数据清洗 |
| 可视化 | `matplotlib==3.9.2`、`seaborn==0.13.2` | 训练曲线、特征图、混淆矩阵 |

**前端**（`code/frontend/package.json`）

| 分类 | 组件 | 用途 |
| --- | --- | --- |
| 框架 | `vue@^3.5.13`、`vue-router@^4.5.0`、`pinia@^2.3.0` | 组件、路由、状态管理 |
| UI | `element-plus@^2.9.1` | 表单、上传、表格等组件 |
| 图表 | `echarts@^5.5.1`、`vue-echarts@^7.0.3` | 各类图表渲染 |
| 网络 | `axios@^1.7.9` | 后端 API 调用 |
| 构建 | `vite@^6.0.5`、`@vitejs/plugin-vue@^5.2.1`、`typescript@^5.7.2`、`vue-tsc@^2.2.0`、`sass-embedded@^1.83.0` | 开发服务器、类型检查、样式 |
| 自动化 | `unplugin-auto-import@^0.19.0`、`unplugin-vue-components@^0.28.0`、`@types/node@^22.10.2` | 按需自动导入、类型声明 |

---

## 快速开始

### 1. 下载数据集

数据集不随仓库分发，先下载（脚本会校验 SHA-256）：

```bash
python scripts/download_dataset.py
```

下载后目录为 `dataset/dataset-resized/`，共 6 类 2527 张。

### 2. 训练模型（生成权重）

模型权重也不随仓库分发，执行训练笔记本即可生成：

```bash
# 在 code/train/ 目录下用 Jupyter 打开 main.ipynb，按章节顺序执行
# 权重会写入 code/backend/models/
```

首次运行会从 `download.pytorch.org` 下载 MobileNetV2 的 ImageNet 预训练骨干（torchvision 官方权重，自动缓存到 `~/.cache/torch/hub/checkpoints/`）。

### 3. 生成演示图

```bash
python scripts/prepare_demo_images.py
```

会从数据集中取 2 张图放到 `code/backend/test_img/`，供 `/api/preprocess`、`/api/features` 的 GET 模式使用。

### 4. 启动后端

后端以 `backend` 包的形式被引用，命令需在 `code/` 目录下执行：

```bash
cd code
pip install -r backend/requirements.txt

# 开发模式（热重载）
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8001
```

### 5. 启动前端

```bash
cd code/frontend
npm install

npm run dev        # 开发服务器，/api 自动代理到后端
npm run build      # 类型检查（vue-tsc --noEmit）+ 生产构建，产物在 dist/
npm run preview    # 预览构建产物
```

| 服务 | 命令 | 地址 |
| --- | --- | --- |
| 后端 API | `uvicorn backend.main:app --reload --host 0.0.0.0 --port 8001` | <http://localhost:8001> |
| 交互式文档 | 同上 | <http://localhost:8001/docs> |
| 健康检查 | `GET /api/health` | <http://localhost:8001/api/health> |
| 前端开发服务器 | `npm run dev` | <http://localhost:5173> |
| 前端构建预览 | `npm run preview` | <http://localhost:4173> |

> **端口说明**：`vite.config.ts` 的开发代理把 `/api` 转发到 `http://localhost:8001`，因此后端统一使用 8001 端口；改动端口需同步修改 `vite.config.ts` 的 `server.proxy`。

### 6. 重建统计缓存（可选）

`code/backend/data/` 下的 JSON 是预计算缓存，供图表接口直接读取。若在真实数据集上重跑训练，可重建：

```bash
# 真实数据重建（需要先下载数据集并完成训练）
python -m backend.scripts.build_real_data
python -m backend.scripts.build_intensity_data

# 依据已有指标复刻缓存（不需要数据集）
python -m backend.scripts.build_data_cache
```

---

## 数据与模型

### 数据集

**TrashNet** —— 由 Gary Thung 与 Mindy Yang 创建的垃圾分类图像数据集。

| 项 | 内容 |
| --- | --- |
| 上游仓库 | <https://github.com/garythung/trashnet> |
| 论文 | <https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf> |
| 许可 | MIT (Copyright © 2017 Gary Thung) |
| 引用 | Gary Thung and Mindy Yang. trashnet. https://github.com/garythung/trashnet |
| 镜像 | <https://huggingface.co/datasets/garythung/trashnet> |
| 规模 | 6 类共 2527 张，统一缩放至 512×384 RGB JPEG |

本仓库使用的是上游的 `data/dataset-resized.zip`（约 41 MB，SHA-256 `0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2`），由 `scripts/download_dataset.py` 下载并解压到 `dataset/dataset-resized/`。

类别分布：

| 目录 | 英文类别 | 中文类别 | 图像数量 | 占比 |
| --- | --- | --- | --- | --- |
| `cardboard/` | cardboard | 纸板 | 403 | 16.0% |
| `glass/` | glass | 玻璃 | 501 | 19.8% |
| `metal/` | metal | 金属 | 410 | 16.2% |
| `paper/` | paper | 纸张 | 594 | 23.5% |
| `plastic/` | plastic | 塑料 | 482 | 19.1% |
| `trash/` | trash | 其他垃圾 | 137 | 5.4% |
| **合计** | **6 类** | — | **2527** | 100% |

类别不平衡比约 **4.34 : 1**（最多 `paper` 594 张，最少 `trash` 137 张）。

### 模型

仓库不附带预训练权重，`code/backend/models/` 下的 4 个文件由 `code/train/main.ipynb` 在本地训练生成：

| 模型 | 文件 | 体积 | 结构 |
| --- | --- | --- | --- |
| SVM | `best_svm_model.pkl` | ≈ 20 MB | `StandardScaler → PCA(300) → SVC(rbf, C=100, gamma=scale, class_weight=balanced)`，输入 6670 维手工特征 |
| Random Forest | `best_random_forest_model.pkl` | ≈ 38 MB | `StandardScaler → PCA(300) → RandomForest(300 棵树, min_samples_split=5, max_features=sqrt)` |
| Custom CNN | `best_custom_cnn.pth` | ≈ 1.5 MB | 4 层卷积（32→64→128→256，各含 BatchNorm + ReLU + MaxPool）+ GAP + Dropout(0.4) + Linear(256→6)，约 0.29M 参数 |
| MobileNetV2 | `best_mobilenetv2.pth` | ≈ 8.7 MB | ImageNet 预训练骨干，替换分类头（1280→6），约 2.3M 参数 |

**权重来源说明**：

| 权重 | 来源 | 说明 |
| --- | --- | --- |
| MobileNetV2 骨干 | torchvision 官方 | `torchvision.models.MobileNet_V2_Weights.DEFAULT`，首次使用自动从 `download.pytorch.org` 下载 |
| Custom CNN / MobileNetV2 分类头、SVM、Random Forest | 本仓库训练 | 由 `code/train/main.ipynb` 在 TrashNet 上训练生成，不随仓库分发 |

> `.pkl` 为 pickle 序列化文件，加载时存在执行任意代码的风险。仅加载你自己训练、或来源可信的权重文件。

### 训练流程

`code/train/main.ipynb` 共 8 章：数据集探索（EDA）→ 图像预处理 → 目标区域分割 → 手工特征与传统机器学习 → 深度学习方法 → 深度模型评估 → 四模型综合比较 → 单图预测演示。

参考性能（取自 `code/backend/data/model_results.json`）：

| 模型 | Accuracy | Macro P | Macro R | Macro F1 | Macro AUC |
| --- | --- | --- | --- | --- | --- |
| SVM | 0.7115 | 0.7377 | 0.6958 | 0.7111 | 0.9322 |
| Random Forest | 0.6166 | 0.7178 | 0.5405 | 0.5459 | 0.8766 |
| Custom CNN | 0.5711 | 0.5945 | 0.5613 | 0.5283 | 0.8784 |
| **MobileNetV2** | **0.9263** | **0.9155** | **0.9172** | **0.9154** | **0.9920** |

---
