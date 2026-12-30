"""从已下载的 TrashNet 数据集中挑选演示图，放到 code/backend/test_img/。

后端的 /api/preprocess 与 /api/features（GET 模式）默认使用预置演示图，
避免每次请求都让前端上传。演示图本身也来自 TrashNet 数据集，因此不随仓库
提交，需要在下载数据集之后生成本地副本。

用法:
    python scripts/download_dataset.py     # 先下载数据集
    python scripts/prepare_demo_images.py  # 再生成演示图

演示图来源与数据集相同: Gary Thung & Mindy Yang (Stanford CS 229, 2016), MIT 许可。
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = Path(
    __import__("os").environ.get(
        "TRASHNET_DATASET", str(REPO_ROOT / "dataset" / "dataset-resized")
    )
)
DEMO_DIR = REPO_ROOT / "code" / "backend" / "test_img"

# (类别, 文件名) → 演示图文件名
DEMO_IMAGES = [
    ("cardboard", "cardboard3.jpg"),
    ("glass", "glass11.jpg"),
]


def main() -> int:
    if not DATASET_DIR.exists():
        print(f"数据集目录不存在：{DATASET_DIR}")
        print("请先运行：python scripts/download_dataset.py")
        return 1

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    for cls, fname in DEMO_IMAGES:
        src = DATASET_DIR / cls / fname
        if not src.exists():
            print(f"跳过 {cls}/{fname}（数据集中不存在）")
            continue
        shutil.copy2(src, DEMO_DIR / fname)
        print(f"  {fname} ← {cls}/{fname}")
        copied += 1

    print(f"\n已生成 {copied} 张演示图到 {DEMO_DIR}")
    return 0 if copied else 1


if __name__ == "__main__":
    sys.exit(main())
