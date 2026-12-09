# 慧眼识物 · AI 场景识别与可视化实验平台

一个以 **图像分类** 为核心的端到端平台：前端提供 6 个可视化页面，后端以 FastAPI接口包括预处理、前景分割、特征提取、模型对比与单图推理的完整接口。

仓库内已落地的是基于 **TrashNet 垃圾分类数据集** 的完整基线实现（预处理 → 前景分割 → 手工/深度特征 → 四模型对比 → 单图预测）。同一套流水线可直接迁移到垃圾图像的分类任务。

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
│   │   ├── models/                  # 训练好的模型权重（已随仓库提供）
│   │   │   ├── best_svm_model.pkl, best_random_forest_model.pkl
│   │   │   └── best_custom_cnn.pth, best_mobilenetv2.pth
│   │   ├── scripts/                 # 数据缓存重建脚本
│   │   │   ├── build_data_cache.py, build_intensity_data.py
│   │   │   └── build_real_data.py
│   │   └── test_img/                # 内置演示图片
│   │       └── cardboard3.jpg, glass11.jpg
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
└── dataset/
    └── dataset-resized/             # TrashNet 数据集（6 类）
        ├── cardboard/  glass/  metal/  paper/  plastic/  trash/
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

### 1. 启动后端

后端以 `backend` 包的形式被引用，命令需在 `code/` 目录下执行：

```bash
cd code
pip install -r backend/requirements.txt

# 开发模式（热重载）
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8001
```

### 2. 启动前端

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

> **端口说明**：`vite.config.ts` 的开发代理把 `/api` 转发到 `http://localhost:8001`，因此这里统一使用 8001 端口以保证前后端联通；改动端口需同步修改 `vite.config.ts` 的 `server.proxy` 目标地址。另外 `code/backend/main.py` 的模块文档字符串写的是 `--port 8000`，而其 `__main__` 块中的 uvicorn 调用同时出现了 8000 与 8001 两个端口号，属于源码本身的不一致，以实际启动参数为准。

### 3. 重建统计缓存（可选）

模型权重已随仓库提供，无需重新训练。如需重建 `code/backend/data/` 下的统计缓存：

```bash
python -m backend.scripts.build_data_cache
```

### 4. 重新训练（可选）

训练流程封装在 `code/train/main.ipynb`（8 章）。将数据集放到 `dataset/dataset-resized/` 后按章节顺序执行即可，产物输出到 `./outputs/`（`figures/`、`models/`、`logs/`）。

---

## 数据与模型

### 模型

`code/backend/models/` 中包含 4 个已训练好的模型文件，均为 **6 分类**（`cardboard` / `glass` / `metal` / `paper` / `plastic` / `trash`）：

| 模型 | 文件 | 体积 | 结构 |
| --- | --- | --- | --- |
| SVM | `best_svm_model.pkl` | ≈ 20 MB | `StandardScaler → PCA(300) → SVC(rbf, C=100, gamma=scale, class_weight=balanced)`，输入 6670 维手工特征 |
| Random Forest | `best_random_forest_model.pkl` | ≈ 38 MB | `StandardScaler → PCA(300) → RandomForest(300 棵树, min_samples_split=5, max_features=sqrt)` |
| Custom CNN | `best_custom_cnn.pth` | ≈ 1.5 MB | 4 层卷积（32→64→128→256，各含 BatchNorm + ReLU + MaxPool）+ GAP + Dropout(0.4) + Linear(256→6)，约 0.29M 参数 |
| MobileNetV2 | `best_mobilenetv2.pth` | ≈ 8.7 MB | ImageNet 预训练骨干，替换分类头（1280→6），约 2.3M 参数 |

### 训练流程

`code/train/main.ipynb` 共 8 章：数据集探索（EDA）→ 图像预处理 → 目标区域分割 → 手工特征与传统机器学习 → 深度学习方法 → 深度模型评估 → 四模型综合比较 → 单图预测演示。

关键配置：

| 项 | 传统模型（SVM / RF） | 深度模型（CNN / MobileNetV2） |
| --- | --- | --- |
| 特征 | HSV 颜色直方图（512 维）+ HOG + GLCM（contrast / correlation / energy / homogeneity）+ LBP，融合 6670 维 | 原始 RGB 图像 |
| 数据划分 | 训练 2021 / 测试 506（分层抽样） | 训练 1768 / 验证 379 / 测试 380 |
| 调参 | `GridSearchCV` 5 折，评分 `f1_macro` | — |
| 损失 | — | `FocalLoss(γ=2.0, label_smoothing=0.1)` + 类别加权 |
| 增强 | — | Mixup(α=0.3) |
| 优化器 | — | `AdamW`（CNN lr=1e-3，MobileNetV2 lr=3e-4，weight_decay=1e-4），最多 20 epoch |
| 早停 | — | patience=8 |

测试集性能（取自 `code/backend/data/model_results.json`）：

| 模型 | Accuracy | Macro P | Macro R | Macro F1 | Macro AUC |
| --- | --- | --- | --- | --- | --- |
| SVM | 0.7115 | 0.7377 | 0.6958 | 0.7111 | 0.9322 |
| Random Forest | 0.6166 | 0.7178 | 0.5405 | 0.5459 | 0.8766 |
| Custom CNN | 0.5711 | 0.5945 | 0.5613 | 0.5283 | 0.8784 |
| **MobileNetV2** | **0.9263** | **0.9155** | **0.9172** | **0.9154** | **0.9920** |

### 数据集

位于 `dataset/dataset-resized/`，采用「一类一目录」的扁平结构，图像已统一缩放至 512×384：

| 目录 | 英文类别 | 中文类别 | 图像数量 | 占比 |
| --- | --- | --- | --- | --- |
| `cardboard/` | cardboard | 纸板 | 403 | 16.0% |
| `glass/` | glass | 玻璃 | 501 | 19.8% |
| `metal/` | metal | 金属 | 410 | 16.2% |
| `paper/` | paper | 纸张 | 594 | 23.5% |
| `plastic/` | plastic | 塑料 | 482 | 19.1% |
| `trash/` | trash | 其他垃圾 | 137 | 5.4% |
| **合计** | **6 类** | — | **2527** | 100% |

类别不平衡比约 **4.34 : 1**（最多 `paper` 594 张，最少 `trash` 137 张），各类数量与 `code/backend/data/eda_data.json` 记录的统计完全一致。

---

## 说明

- **模型权重已随仓库提供**（`code/backend/models/` 下的 `.pkl` 与 `.pth`），克隆后可直接启动后端进行推理，无需先跑训练笔记本。

- `code/backend/data/` 下的 JSON 是预计算缓存，供图表接口直接读取；其中类别数量与模型指标和训练结果一致，但 ROC、混淆矩阵等曲线数据由缓存脚本依据各模型指标生成，而非基于真实样本重新计算。若需重建，可运行 `code/backend/scripts/` 下的脚本——注意脚本内假定数据集路径为 `backend/dataset-resized`，与本仓库的 `dataset/dataset-resized` 不同，需按需调整。