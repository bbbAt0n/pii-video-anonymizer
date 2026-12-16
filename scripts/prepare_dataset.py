"""Сборка и очистка объединённого YOLO-датасета ПДн (0: face, 1: license_plate).

Этапы работы:
  1. Парсинг WIDER FACE (фильтрация invalid=1, экстремальных толп и шума <14 px).
  2. Парсинг российских госномеров (Parquet, фильтрация full-frame кропов >=45% кадра).
  3. Парсинг keremberke/license-plate-object-detection (COCO JSON).
  4. Кросс-доразметка (Cross-Dataset Pseudo-Labeling) через YOLOE-26m-seg для устранения
     проблемы частичной разметки (Partial Labels) на кадрах с обоими классами.
  5. Стратифицированное разбиение train (75%) / val (15%) / test (10%) и запись dataset.yaml.
"""

from __future__ import annotations

import io
import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLOE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "data" / "pii_dataset"
BENCH_DATASET_DIR = PROJECT_ROOT / "benchmarks" / "dataset"
YOLOE_WEIGHTS = Path(r"weights/yoloe-26m-seg.pt")
YUNET_WEIGHTS = PROJECT_ROOT / "weights" / "face_detection_yunet_2023mar.onnx"

SEED = 42
TARGET_WIDER_IMAGES = 2000
TARGET_KEREMBERKE_IMAGES = 1500
MIN_BOX_PX = 14
MAX_FACES_PER_IMAGE = 25
MAX_PLATE_REL_AREA = 0.45
YUNET_CONF = 0.82
YOLOE_PLATE_CONF = 0.42
PSEUDO_MIN_PX = 16
PSEUDO_BATCH_SIZE = 8

CLASS_FACE = 0
CLASS_PLATE = 1
CLASS_NAMES = {0: "face", 1: "license_plate"}


@dataclass
class Box:
    cls_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    is_pseudo: bool = False


@dataclass
class Sample:
    uid: str
    source: str  # wider_face | russian_plates | keremberke_plates
    img_path: Path | None
    img_bytes: bytes | None
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)


def compute_iou(a: Box, b: Box) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def overlaps_existing(cand: Box, existing: list[Box], max_iou: float = 0.25, max_ios: float = 0.25) -> bool:
    """Проверяет пересечение (IoU) и вложенность (IoS — кандидат внутри чужого бокса)."""
    cand_area = max(1e-6, (cand.x2 - cand.x1) * (cand.y2 - cand.y1))
    for ex in existing:
        ix1 = max(cand.x1, ex.x1)
        iy1 = max(cand.y1, ex.y1)
        ix2 = min(cand.x2, ex.x2)
        iy2 = min(cand.y2, ex.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            continue
        ex_area = max(1e-6, (ex.x2 - ex.x1) * (ex.y2 - ex.y1))
        iou = inter / (cand_area + ex_area - inter)
        ios = inter / cand_area
        if iou > max_iou or ios > max_ios:
            return True
    return False


def clip_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[float, float, float, float] | None:
    x1 = max(0.0, min(float(w), x1))
    y1 = max(0.0, min(float(h), y1))
    x2 = max(0.0, min(float(w), x2))
    y2 = max(0.0, min(float(h), y2))
    if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
        return None
    return x1, y1, x2, y2


def load_wider_face(rng: random.Random) -> tuple[list[Sample], dict[str, int]]:
    """Парсит WIDER FACE val, очищает невалидные/микроскопические боксы и балансирует по категориям."""
    gt_path = RAW_DIR / "wider_face" / "wider_face_split" / "wider_face_val_bbx_gt.txt"
    img_root = RAW_DIR / "wider_face" / "WIDER_val" / "images"

    lines = gt_path.read_text(encoding="utf-8").splitlines()
    idx = 0
    by_category: dict[str, list[Sample]] = defaultdict(list)
    stats = {"raw_images": 0, "dropped_crowd_or_empty": 0, "dropped_boxes": 0}

    while idx < len(lines):
        rel_path = lines[idx].strip()
        idx += 1
        if not rel_path or idx >= len(lines):
            break
        n_boxes = int(lines[idx].strip())
        idx += 1

        # Специальный случай WIDER FACE: если n_boxes == 0, за ним всё равно идёт 1 строка-заглушка
        raw_box_lines = lines[idx : idx + max(n_boxes, 1)]
        idx += max(n_boxes, 1)
        stats["raw_images"] += 1

        img_path = img_root / rel_path
        if not img_path.exists() or n_boxes == 0 or n_boxes > MAX_FACES_PER_IMAGE:
            stats["dropped_crowd_or_empty"] += 1
            continue

        with Image.open(img_path) as im:
            w, h = im.size

        boxes: list[Box] = []
        for bl in raw_box_lines:
            parts = bl.strip().split()
            if len(parts) < 10:
                continue
            bx, by, bw, bh = map(float, parts[:4])
            invalid = int(parts[7])
            if invalid == 1 or bw < MIN_BOX_PX or bh < MIN_BOX_PX:
                stats["dropped_boxes"] += 1
                continue
            clipped = clip_box(bx, by, bx + bw, by + bh, w, h)
            if clipped is None:
                stats["dropped_boxes"] += 1
                continue
            boxes.append(Box(CLASS_FACE, *clipped))

        if not boxes:
            stats["dropped_crowd_or_empty"] += 1
            continue

        cat = rel_path.split("/")[0]
        uid = f"wf_{Path(rel_path).stem}"
        by_category[cat].append(
            Sample(uid=uid, source="wider_face", img_path=img_path, img_bytes=None, width=w, height=h, boxes=boxes)
        )

    # Приоритет CCTV-релевантным категориям (трафик, водители, рабочие, совещания, группы)
    priority_cats = {
        "14--Traffic",
        "5--Car_Accident",
        "59--people--driving--car",
        "32--Worker_Laborer",
        "11--Meeting",
        "12--Group",
        "1--Handshaking",
        "13--Interview",
        "49--Greeting",
    }
    selected: list[Sample] = []
    remaining_pool: list[Sample] = []
    for cat, items in sorted(by_category.items()):
        rng.shuffle(items)
        if cat in priority_cats:
            selected.extend(items)
        else:
            remaining_pool.extend(items)

    rng.shuffle(remaining_pool)
    need = max(0, TARGET_WIDER_IMAGES - len(selected))
    selected.extend(remaining_pool[:need])
    selected = selected[:TARGET_WIDER_IMAGES]
    stats["selected_images"] = len(selected)
    return selected, stats


def load_russian_plates() -> tuple[list[Sample], dict[str, int]]:
    """Парсит российские госномера из Parquet, отфильтровывая растянутые full-frame кропы."""
    samples: list[Sample] = []
    stats = {"raw_images": 0, "dropped_closeup": 0, "selected_images": 0}
    counter = 0

    for sp in ("train", "val", "test"):
        pf = RAW_DIR / "russian_plates" / f"{sp}.parquet"
        table = pq.read_table(pf)
        for i in range(table.num_rows):
            stats["raw_images"] += 1
            img_dict = table["image"][i].as_py()
            raw_bytes: bytes = img_dict["bytes"]
            objs = table["objects"][i].as_py()

            with Image.open(io.BytesIO(raw_bytes)) as im:
                w, h = im.size

            boxes: list[Box] = []
            too_large = False
            for bb in objs.get("bbox", []):
                bx, by, bw, bh = map(float, bb)
                rel_area = (bw * bh) / float(w * h)
                if rel_area >= MAX_PLATE_REL_AREA:
                    too_large = True
                    break
                if bw < MIN_BOX_PX or bh < 8.0:
                    continue
                clipped = clip_box(bx, by, bx + bw, by + bh, w, h)
                if clipped is not None:
                    boxes.append(Box(CLASS_PLATE, *clipped))

            if too_large or not boxes:
                stats["dropped_closeup"] += 1
                continue

            counter += 1
            samples.append(
                Sample(
                    uid=f"ru_{sp}_{counter:04d}",
                    source="russian_plates",
                    img_path=None,
                    img_bytes=raw_bytes,
                    width=w,
                    height=h,
                    boxes=boxes,
                )
            )

    stats["selected_images"] = len(samples)
    return samples, stats


def load_keremberke_plates(rng: random.Random) -> tuple[list[Sample], dict[str, int]]:
    """Парсит keremberke/license-plate-object-detection (COCO JSON)."""
    pool: list[Sample] = []
    stats = {"raw_images": 0, "dropped_invalid": 0, "selected_images": 0}

    for sp in ("train", "valid", "test"):
        sp_dir = RAW_DIR / "keremberke_plates" / sp
        coco = json.loads((sp_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
        anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for ann in coco["annotations"]:
            anns_by_img[ann["image_id"]].append(ann)

        for im_info in coco["images"]:
            stats["raw_images"] += 1
            img_path = sp_dir / im_info["file_name"]
            if not img_path.exists():
                stats["dropped_invalid"] += 1
                continue

            w, h = int(im_info["width"]), int(im_info["height"])
            boxes: list[Box] = []
            too_large = False
            for ann in anns_by_img.get(im_info["id"], []):
                bx, by, bw, bh = map(float, ann["bbox"])
                if (bw * bh) / float(w * h) >= MAX_PLATE_REL_AREA:
                    too_large = True
                    break
                if bw < MIN_BOX_PX or bh < 8.0:
                    continue
                clipped = clip_box(bx, by, bx + bw, by + bh, w, h)
                if clipped is not None:
                    boxes.append(Box(CLASS_PLATE, *clipped))

            if too_large or not boxes:
                stats["dropped_invalid"] += 1
                continue

            uid = f"kb_{sp}_{im_info['id']:05d}"
            pool.append(
                Sample(uid=uid, source="keremberke_plates", img_path=img_path, img_bytes=None, width=w, height=h, boxes=boxes)
            )

    rng.shuffle(pool)
    selected = pool[:TARGET_KEREMBERKE_IMAGES]
    stats["selected_images"] = len(selected)
    return selected, stats


def read_bgr(sample: Sample) -> np.ndarray:
    if sample.img_path is not None:
        arr = np.fromfile(str(sample.img_path), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        assert sample.img_bytes is not None
        arr = np.frombuffer(sample.img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Не удалось декодировать изображение {sample.uid}")
    return img


def draw_comparison_example(img: np.ndarray, sample: Sample, out_path: Path) -> None:
    """Сохраняет сравнение До/После кросс-доразметки для 4-й главы пояснительной записки."""
    left = img.copy()
    right = img.copy()

    def draw_box(canvas: np.ndarray, b: Box, color: tuple[int, int, int], label: str) -> None:
        p1 = (int(b.x1), int(b.y1))
        p2 = (int(b.x2), int(b.y2))
        cv2.rectangle(canvas, p1, p2, color, 2)
        cv2.putText(canvas, label, (p1[0], max(14, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    for b in sample.boxes:
        color = (0, 200, 120) if b.cls_id == CLASS_FACE else (0, 165, 255)
        tag = CLASS_NAMES[b.cls_id]
        if not b.is_pseudo:
            draw_box(left, b, color, tag)
            draw_box(right, b, color, tag)
        else:
            draw_box(right, b, (255, 80, 220), f"{tag} [pseudo]")

    # Одинаковая высота и баннер-заголовок
    h, w = left.shape[:2]
    banner_h = 34
    canvas = np.full((h + banner_h, w * 2 + 6, 3), 24, dtype=np.uint8)
    canvas[banner_h : banner_h + h, :w] = left
    canvas[banner_h : banner_h + h, w + 6 :] = right
    cv2.putText(canvas, f"Before (source: {sample.source})", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
    cv2.putText(canvas, "After Cross-Dataset Pseudo-Labeling (YuNet + YOLOE-26m)", (w + 16, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 160, 240), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        out_path.write_bytes(buf.tobytes())


def run_cross_pseudo_labeling(
    face_samples: list[Sample],
    plate_samples: list[Sample],
) -> dict[str, int]:
    """Двухмодельная кросс-доразметка (Cross-Dataset Pseudo-Labeling) для устранения Partial Labels:
      - Pass 1 (YuNet OpenCV Zoo): ищет пропущенные лица (водители/пешеходы) на кадрах автономеров.
      - Pass 2 (YOLOE-26m-seg, промпт 'vehicle registration plate'): ищет пропущенные номера на кадрах WIDER FACE.
    """
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    stats = {
        "faces_added_to_plates": 0,
        "plates_added_to_faces": 0,
        "plate_imgs_enriched": 0,
        "face_imgs_enriched": 0,
    }
    examples_saved = {"plate_to_face": 0, "face_to_plate": 0}

    # --- Pass 1: YuNet (высокоточный детектор лиц) по изображениям автономеров ---
    if YUNET_WEIGHTS.exists():
        yunet = cv2.FaceDetectorYN.create(str(YUNET_WEIGHTS), "", (640, 640), YUNET_CONF, 0.3, 50)
        for sample in tqdm(plate_samples, desc="Pseudo-label faces [YuNet]"):
            img = read_bgr(sample)
            h, w = img.shape[:2]
            yunet.setInputSize((w, h))
            _, faces = yunet.detect(img)
            if faces is None or len(faces) == 0:
                continue
            added_here = 0
            for row in faces:
                bx, by, bw, bh = map(float, row[:4])
                if bw < PSEUDO_MIN_PX or bh < PSEUDO_MIN_PX:
                    continue
                aspect = bw / max(bh, 1.0)
                rel_area = (bw * bh) / float(sample.width * sample.height)
                # Геометрический фильтр лица: исключаем широкие решётки радиатора и гигантские ложные кропы
                if not (0.55 <= aspect <= 1.35) or rel_area >= 0.08:
                    continue
                clipped = clip_box(bx, by, bx + bw, by + bh, sample.width, sample.height)
                if clipped is None:
                    continue
                cand = Box(CLASS_FACE, *clipped, is_pseudo=True)
                if overlaps_existing(cand, sample.boxes):
                    continue
                sample.boxes.append(cand)
                added_here += 1

            if added_here > 0:
                stats["faces_added_to_plates"] += added_here
                stats["plate_imgs_enriched"] += 1
                if examples_saved["plate_to_face"] < 3 and min(sample.width, sample.height) >= 320:
                    examples_saved["plate_to_face"] += 1
                    out_ex = BENCH_DATASET_DIR / f"pseudo_plate_to_face_{examples_saved['plate_to_face']}.jpg"
                    draw_comparison_example(img, sample, out_ex)
    else:
        print(f"[WARN] YuNet не найден ({YUNET_WEIGHTS}), пропуск Pass 1.")

    # --- Pass 2: YOLOE-26m-seg ('vehicle registration plate') по изображениям WIDER FACE ---
    if YOLOE_WEIGHTS.exists():
        model = YOLOE(str(YOLOE_WEIGHTS))
        model.to("cpu")
        model.set_classes(["vehicle registration plate"])
        model.to(device)

        for start in tqdm(range(0, len(face_samples), PSEUDO_BATCH_SIZE), desc="Pseudo-label plates [YOLOE-26m]"):
            batch = face_samples[start : start + PSEUDO_BATCH_SIZE]
            imgs = [read_bgr(s) for s in batch]
            pil_imgs = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in imgs]
            results = model.predict(
                pil_imgs,
                device=device,
                conf=YOLOE_PLATE_CONF,
                imgsz=1024,
                verbose=False,
            )
            for sample, img, res in zip(batch, imgs, results):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                xyxy = res.boxes.xyxy.cpu().numpy()
                added_here = 0
                for row in xyxy:
                    x1, y1, x2, y2 = map(float, row[:4])
                    bw, bh = x2 - x1, y2 - y1
                    if bw < PSEUDO_MIN_PX or bh < 10.0:
                        continue
                    aspect = bw / max(bh, 1.0)
                    # Геометрический фильтр госномера + отсечение угловых водяных знаков (watermarks)
                    if not (1.3 <= aspect <= 6.5):
                        continue
                    if y2 > 0.95 * sample.height and (x2 > 0.90 * sample.width or x1 < 0.10 * sample.width):
                        continue
                    clipped = clip_box(x1, y1, x2, y2, sample.width, sample.height)
                    if clipped is None:
                        continue
                    cand = Box(CLASS_PLATE, *clipped, is_pseudo=True)
                    if overlaps_existing(cand, sample.boxes):
                        continue
                    sample.boxes.append(cand)
                    added_here += 1

                if added_here > 0:
                    stats["plates_added_to_faces"] += added_here
                    stats["face_imgs_enriched"] += 1
                    if examples_saved["face_to_plate"] < 3 and min(sample.width, sample.height) >= 320:
                        examples_saved["face_to_plate"] += 1
                        out_ex = BENCH_DATASET_DIR / f"pseudo_face_to_plate_{examples_saved['face_to_plate']}.jpg"
                        draw_comparison_example(img, sample, out_ex)

        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    else:
        print(f"[WARN] YOLOE веса не найдены ({YOLOE_WEIGHTS}), пропуск Pass 2.")

    return stats


def write_yolo_split(samples_by_split: dict[str, list[Sample]]) -> None:
    """Сохраняет изображения и YOLO-лейблы в data/pii_dataset/{train,val,test}."""
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    for split, items in samples_by_split.items():
        img_dir = OUT_DIR / "images" / split
        lbl_dir = OUT_DIR / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for s in tqdm(items, desc=f"Export {split:5s}"):
            dst_img = img_dir / f"{s.uid}.jpg"
            if s.img_path is not None:
                if s.img_path.suffix.lower() in {".jpg", ".jpeg"}:
                    shutil.copy2(s.img_path, dst_img)
                else:
                    with Image.open(s.img_path) as im:
                        im.convert("RGB").save(dst_img, format="JPEG", quality=95)
            else:
                assert s.img_bytes is not None
                with Image.open(io.BytesIO(s.img_bytes)) as im:
                    im.convert("RGB").save(dst_img, format="JPEG", quality=95)

            lines: list[str] = []
            for b in s.boxes:
                xc = ((b.x1 + b.x2) / 2.0) / s.width
                yc = ((b.y1 + b.y2) / 2.0) / s.height
                bw = (b.x2 - b.x1) / s.width
                bh = (b.y2 - b.y1) / s.height
                xc = min(max(xc, 0.0), 1.0)
                yc = min(max(yc, 0.0), 1.0)
                bw = min(max(bw, 1e-6), 1.0)
                bh = min(max(bh, 1e-6), 1.0)
                lines.append(f"{b.cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            (lbl_dir / f"{s.uid}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    dataset_yaml = {
        "path": str(OUT_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASS_NAMES,
    }
    (OUT_DIR / "dataset.yaml").write_text(
        yaml.safe_dump(dataset_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def stratified_split(samples: list[Sample], rng: random.Random) -> dict[str, list[Sample]]:
    """Стратифицирует по (источник, наличие обоих классов) в пропорции 75% / 15% / 10%."""
    strata: dict[tuple[str, bool], list[Sample]] = defaultdict(list)
    for s in samples:
        classes = {b.cls_id for b in s.boxes}
        has_both = len(classes) == 2
        strata[(s.source, has_both)].append(s)

    splits: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    for key, group in sorted(strata.items()):
        rng.shuffle(group)
        n = len(group)
        n_test = max(1, round(n * 0.10)) if n >= 5 else 0
        n_val = max(1, round(n * 0.15)) if n >= 3 else 0
        n_train = n - n_val - n_test
        splits["train"].extend(group[:n_train])
        splits["val"].extend(group[n_train : n_train + n_val])
        splits["test"].extend(group[n_train + n_val :])

    for sp in splits.values():
        rng.shuffle(sp)
    return splits


def main() -> int:
    rng = random.Random(SEED)
    BENCH_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Шаг 1. Загрузка и фильтрация исходных датасетов ===")
    wider_samples, wider_stats = load_wider_face(rng)
    print("WIDER FACE:       ", wider_stats)
    ru_samples, ru_stats = load_russian_plates()
    print("Russian Plates:   ", ru_stats)
    kb_samples, kb_stats = load_keremberke_plates(rng)
    print("Keremberke Plates:", kb_stats)

    plate_samples = ru_samples + kb_samples

    print("\n=== Шаг 2. Кросс-доразметка Partial Labels (YOLOE-26m-seg) ===")
    pseudo_stats = run_cross_pseudo_labeling(wider_samples, plate_samples)
    print("Pseudo-labeling:  ", pseudo_stats)

    all_samples = wider_samples + plate_samples
    print(f"\n=== Шаг 3. Стратифицированное разбиение ({len(all_samples)} изображений) ===")
    splits = stratified_split(all_samples, rng)
    for sp, items in splits.items():
        n_faces = sum(1 for s in items for b in s.boxes if b.cls_id == CLASS_FACE)
        n_plates = sum(1 for s in items for b in s.boxes if b.cls_id == CLASS_PLATE)
        n_both = sum(1 for s in items if len({b.cls_id for b in s.boxes}) == 2)
        print(f"  {sp:5s}: imgs={len(items):4d} | faces={n_faces:5d} | plates={n_plates:4d} | joint_imgs={n_both:3d}")

    print("\n=== Шаг 4. Экспорт в формат YOLO ===")
    write_yolo_split(splits)

    summary = {
        "seed": SEED,
        "sources": {
            "wider_face": wider_stats,
            "russian_plates": ru_stats,
            "keremberke_plates": kb_stats,
        },
        "pseudo_labeling": pseudo_stats,
        "splits": {
            sp: {
                "images": len(items),
                "faces": sum(1 for s in items for b in s.boxes if b.cls_id == CLASS_FACE),
                "plates": sum(1 for s in items for b in s.boxes if b.cls_id == CLASS_PLATE),
                "joint_images": sum(1 for s in items if len({b.cls_id for b in s.boxes}) == 2),
                "by_source": {
                    src: sum(1 for s in items if s.source == src)
                    for src in ("wider_face", "russian_plates", "keremberke_plates")
                },
            }
            for sp, items in splits.items()
        },
    }
    (OUT_DIR / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (BENCH_DATASET_DIR / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[OK] Датасет собран: {OUT_DIR / 'dataset.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
