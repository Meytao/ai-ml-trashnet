"""下载 TrashNet 数据集（dataset-resized）到 dataset/dataset-resized/。

数据集来源与许可
----------------
    TrashNet —— Gary Thung & Mindy Yang, Stanford CS 229 (2016)
    上游仓库: https://github.com/garythung/trashnet
    论文:     https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf
    许可:     MIT (Copyright (c) 2017 Gary Thung)
    引用:     Gary Thung and Mindy Yang. trashnet. https://github.com/garythung/trashnet

本脚本下载的是上游仓库中的 `data/dataset-resized.zip`（2527 张图，统一缩放到
512x384 RGB JPEG），并校验 SHA-256 后解压到 `dataset/dataset-resized/`。

用法:
    python scripts/download_dataset.py                # 下载并解压
    python scripts/download_dataset.py --check-only   # 只校验本地文件，不下载

说明:
    数据集体积约 41 MB，故不随仓库提交。仓库内 .gitignore 已排除 dataset/。
    解压时会丢弃 macOS 打包产生的 __MACOSX/ 与 .DS_Store。
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = REPO_ROOT / "dataset" / "dataset-resized"

# 上游 data/dataset-resized.zip 的直链（GitHub raw）与镜像（HuggingFace）
DOWNLOAD_URLS = [
    "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip",
    "https://huggingface.co/datasets/garythung/trashnet/resolve/main/data/dataset-resized.zip",
]

# 上游 zip 的 SHA-256（用于校验下载完整性）
EXPECTED_SHA256 = "0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2"

# 6 个类别目录
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dest: Path) -> Path:
    """下载 zip 到 dest，返回下载后的路径。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    for url in DOWNLOAD_URLS:
        print(f"→ 尝试下载 {url}")
        try:
            if requests is not None:
                with requests.get(url, stream=True, timeout=120) as resp:
                    resp.raise_for_status()
                    with dest.open("wb") as f:
                        for chunk in resp.iter_content(chunk_size=1 << 20):
                            if chunk:
                                f.write(chunk)
            else:
                import urllib.request

                req = urllib.request.Request(url, headers={"User-Agent": "trashnet-downloader"})
                with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as f:
                    shutil.copyfileobj(resp, f)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url} → {type(exc).__name__}: {exc}")
            print(f"  失败：{exc}")
            continue

        digest = sha256_of(dest)
        if digest != EXPECTED_SHA256:
            errors.append(f"{url} → SHA-256 不匹配（实际 {digest}）")
            print(f"  校验失败：{digest}")
            dest.unlink(missing_ok=True)
            continue

        print(f"  下载完成，SHA-256 校验通过：{digest}")
        return dest

    raise SystemExit("所有下载地址均失败：\n  " + "\n  ".join(errors))


def extract(zip_path: Path, target: Path) -> int:
    """解压 zip 到 target（自动丢弃 __MACOSX 与 .DS_Store），返回解压的图片数。"""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    count = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith("__MACOSX/") or name.endswith(".DS_Store"):
                continue
            # 上游 zip 内层目录名为 dataset-resized/，剥掉这一层
            if name.startswith("dataset-resized/"):
                name = name[len("dataset-resized/"):]
            if not name or name.endswith("/"):
                continue
            out = target / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def check_local(target: Path) -> int:
    """统计本地已有图片数。"""
    if not target.exists():
        return 0
    return sum(1 for _ in target.rglob("*.jpg"))


def main() -> int:
    p = argparse.ArgumentParser(description="下载 TrashNet dataset-resized 数据集")
    p.add_argument("--check-only", action="store_true", help="只校验本地数据集，不下载")
    p.add_argument("--dest", type=Path, default=TARGET_DIR, help=f"解压目标目录（默认 {TARGET_DIR}）")
    args = p.parse_args()

    dest = args.dest

    if args.check_only:
        n = check_local(dest)
        print(f"{dest}: {n} 张图片")
        for cls in CLASS_NAMES:
            c = check_local(dest / cls)
            print(f"  {cls:10s}: {c}")
        return 0 if n else 1

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "dataset-resized.zip"
        download(zip_path)
        n = extract(zip_path, dest)

    print(f"→ 已解压 {n} 张图片到 {dest}")
    for cls in CLASS_NAMES:
        print(f"  {cls:10s}: {check_local(dest / cls)}")
    print("\n数据集由 Gary Thung & Mindy Yang 创建，MIT 许可，引用：")
    print("  Gary Thung and Mindy Yang. trashnet. https://github.com/garythung/trashnet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
