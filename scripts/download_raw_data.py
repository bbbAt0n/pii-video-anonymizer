"""Загрузка исходных открытых датасетов с HuggingFace Hub для CP-1.

Источники (все открытые, без API-ключей):
  1. CUHK-CSE/wider_face (WIDER_val.zip + wider_face_split.zip) — лица (0: face)
  2. jtatman/yolo5_russianlicenseplates_detect (parquet) — российские госномера (1: license_plate)
  3. keremberke/license-plate-object-detection (zip) — общие автономера (1: license_plate)
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import httpx
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

DOWNLOADS: list[tuple[str, str, Path]] = [
    # WIDER FACE (val + official annotations)
    (
        "CUHK-CSE/wider_face",
        "data/wider_face_split.zip",
        RAW_DIR / "wider_face" / "wider_face_split.zip",
    ),
    (
        "CUHK-CSE/wider_face",
        "data/WIDER_val.zip",
        RAW_DIR / "wider_face" / "WIDER_val.zip",
    ),
    # Russian license plates (Parquet)
    (
        "jtatman/yolo5_russianlicenseplates_detect",
        "data/train-00000-of-00001.parquet",
        RAW_DIR / "russian_plates" / "train.parquet",
    ),
    (
        "jtatman/yolo5_russianlicenseplates_detect",
        "data/validation-00000-of-00001.parquet",
        RAW_DIR / "russian_plates" / "val.parquet",
    ),
    (
        "jtatman/yolo5_russianlicenseplates_detect",
        "data/test-00000-of-00001.parquet",
        RAW_DIR / "russian_plates" / "test.parquet",
    ),
    # Keremberke license plates (COCO JSON zips)
    (
        "keremberke/license-plate-object-detection",
        "data/train.zip",
        RAW_DIR / "keremberke_plates" / "train.zip",
    ),
    (
        "keremberke/license-plate-object-detection",
        "data/valid.zip",
        RAW_DIR / "keremberke_plates" / "valid.zip",
    ),
    (
        "keremberke/license-plate-object-detection",
        "data/test.zip",
        RAW_DIR / "keremberke_plates" / "test.zip",
    ),
]


def download_file(repo_id: str, remote_path: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{remote_path}"

    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0, read=120.0)) as client:
        # Проверяем размер через HEAD, чтобы пропустить уже скачанный валидный файл
        head = client.head(url)
        expected_size = int(head.headers.get("content-length", 0))
        if dest.exists() and expected_size > 0 and dest.stat().st_size == expected_size:
            print(f"[SKIP] Уже скачан: {dest.relative_to(PROJECT_ROOT)} ({expected_size / 1e6:.1f} MB)")
            return

        tmp = dest.with_suffix(dest.suffix + ".part")
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", expected_size))
            with (
                tmp.open("wb") as f,
                tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name,
                    leave=True,
                ) as bar,
            ):
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    f.write(chunk)
                    bar.update(len(chunk))
        tmp.replace(dest)
        print(f"[OK] Скачан: {dest.relative_to(PROJECT_ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    marker = out_dir / f".extracted_{zip_path.stem}"
    if marker.exists():
        print(f"[SKIP] Уже распакован: {zip_path.name}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[UNZIP] {zip_path.name} -> {out_dir.relative_to(PROJECT_ROOT)}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    marker.write_text("ok", encoding="utf-8")


def main() -> int:
    print("=== Загрузка исходных датасетов (CP-1) ===")
    for repo_id, remote_path, dest in DOWNLOADS:
        download_file(repo_id, remote_path, dest)

    print("\n=== Распаковка архивов ===")
    extract_zip(RAW_DIR / "wider_face" / "wider_face_split.zip", RAW_DIR / "wider_face")
    extract_zip(RAW_DIR / "wider_face" / "WIDER_val.zip", RAW_DIR / "wider_face")
    extract_zip(RAW_DIR / "keremberke_plates" / "train.zip", RAW_DIR / "keremberke_plates" / "train")
    extract_zip(RAW_DIR / "keremberke_plates" / "valid.zip", RAW_DIR / "keremberke_plates" / "valid")
    extract_zip(RAW_DIR / "keremberke_plates" / "test.zip", RAW_DIR / "keremberke_plates" / "test")

    print("\n=== Все сырые данные готовы! ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
