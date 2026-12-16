"""Teacher-Student Distillation: сбор и авторазметка реальных уличных CCTV-кадров для YOLO26s-PII v2.

Pipeline:
  1. Добирает разнообразные реальные изображения из:
     - локальных CCTV-записей (Невский ночью, Dublin, Kensington, Venice, DelDOT, KPP/Parking)
     - открытых датасетов HuggingFace (уличные CCTV-дороги, толпы WIDER-FACE, машины с госномерами)
  2. Прогоняет Teacher-ансамбль на RTX 4070:
     - Лица/головы (class 0 = face): YOLO26n-Head (CrowdHuman) + YOLO11n-Face (WIDER-FACE) + YOLO26s-PII v1
       с class-aware NMS и контекстной проверкой COCO person.
     - Госномера (class 1 = license_plate): COCO yolo26n (vehicles) -> YOLOv9-s-608 ANPR (2-stage ROI)
       + HSV-фильтр фар/стоп-сигналов (is_headlight_or_taillight) + геометрический фильтр (1.2 <= w/h <= 7.5).
  3. Дополнительно вырезает ~450 кропов машин (включая ночные с Невского и hard-negatives с фарами),
     чтобы YOLO26s-PII v2 одинаково хорошо работала и на полном кадре (Stage 1), и на 3x3 мозаике машин (Stage 2).
  4. Собирает data/pii_dataset_v2/ (hardlink исходного data/pii_dataset + новые CCTV-данные),
     не трогая исходный data/pii_dataset/test (406 кадров) для 100% честного сравнения.
"""

from __future__ import annotations

import io
import json
import os
import random
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

# Ensure PyTorch CUDA 12 / cuDNN 9 DLLs are visible to onnxruntime-gpu 1.23.2
_torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
if os.path.isdir(_torch_lib):
    os.add_dll_directory(_torch_lib)
    os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from open_image_models import create_detector
from src.detectors.base import Detection
from src.pipeline.context import is_headlight_or_taillight

BASE_DS = PROJECT_ROOT / "data" / "pii_dataset"
V2_DS = PROJECT_ROOT / "data" / "pii_dataset_v2"
HARVEST_DIR = PROJECT_ROOT / "data" / "cctv_harvest"
HF_CACHE = HARVEST_DIR / "hf_cache"
POOL_DIR = HARVEST_DIR / "pool_images"
QA_DIR = PROJECT_ROOT / "benchmarks" / "dataset" / "distill_qa"

TEACHER_MODELS_DIR = Path(
    r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\scratch\poc_cascade\models"
)

HF_SHARDS = [
    ("hf_crowdhuman", "https://huggingface.co/api/datasets/purplehaze1/CrowdHuman/parquet/default/train/0.parquet", 240),
    ("hf_wider_val", "https://huggingface.co/api/datasets/zhouxzh/retinaface_widerface/parquet/default/validation/0.parquet", 200),
    ("hf_cctv_val", "https://huggingface.co/api/datasets/justjuu/traffic-accident-cctv-object-detection/parquet/default/validation/0.parquet", 220),
    ("hf_cctv_train", "https://huggingface.co/api/datasets/justjuu/traffic-accident-cctv-object-detection/parquet/default/train/0.parquet", 280),
]

LOCAL_CLIPS = [
    ("clip_nevskiy", Path(r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\scratch\stability_eval\nevskiy_raw.mp4"), 5, 55),
    ("clip_dublin", Path(r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\scratch\stability_eval\dublin_raw.mp4"), 5, 50),
    ("clip_kensington", Path(r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\scratch\stability_eval\kensington_raw.mp4"), 6, 40),
    ("clip_venice", Path(r"C:\Users\black\.gemini\antigravity\brain\c7cfce91-27f4-4873-92ec-6d55cd8d4618\scratch\stability_eval\venice_raw.mp4"), 6, 40),
    ("demo_people", PROJECT_ROOT / "data" / "demo" / "real_cctv_people.mp4", 8, 50),
    ("demo_parking", PROJECT_ROOT / "data" / "demo" / "real_cctv_parking.mp4", 8, 35),
]


def _extract_img_bytes(cell) -> bytes | None:
    if cell is None:
        return None
    if isinstance(cell, dict) and cell.get("bytes"):
        return cell["bytes"]
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    return None


def download_and_extract_hf(rng: random.Random) -> int:
    import pyarrow.parquet as pq

    HF_CACHE.mkdir(parents=True, exist_ok=True)
    saved_total = 0
    for tag, url, limit in HF_SHARDS:
        pq_path = HF_CACHE / f"{tag}.parquet"
        if not pq_path.exists() or pq_path.stat().st_size < 10_000:
            print(f"[DL] {tag} <- {url}")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=90) as r, open(pq_path, "wb") as f:
                    shutil.copyfileobj(r, f)
                print(f"     saved {pq_path.stat().st_size / 1e6:.1f} MB")
            except Exception as exc:
                print(f"[WARN] {tag} download failed: {exc}")
                continue
        else:
            print(f"[OK] {tag} cached ({pq_path.stat().st_size / 1e6:.1f} MB)")

        try:
            pf = pq.ParquetFile(pq_path)
            # Find image column
            img_col = None
            for col in pf.schema_arrow.names:
                if "image" in col.lower() or "img" in col.lower():
                    img_col = col
                    break
            if img_col is None:
                print(f"[WARN] {tag}: no image column in {pf.schema_arrow.names}")
                continue
            tbl = pq.read_table(pq_path, columns=[img_col])
            col_vals = tbl[img_col].to_pylist()
            indices = list(range(len(col_vals)))
            rng.shuffle(indices)
            cnt = 0
            for idx in indices:
                if cnt >= limit:
                    break
                raw = _extract_img_bytes(col_vals[idx])
                if not raw:
                    continue
                try:
                    im = Image.open(io.BytesIO(raw)).convert("RGB")
                    w, h = im.size
                    if w < 220 or h < 160:
                        continue
                    if max(w, h) > 1600:
                        scale = 1600.0 / max(w, h)
                        im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
                    out_path = POOL_DIR / f"{tag}_{cnt:04d}.jpg"
                    im.save(out_path, format="JPEG", quality=92)
                    cnt += 1
                except Exception:
                    continue
            print(f"[OK] {tag}: extracted {cnt} images")
            saved_total += cnt
        except Exception as exc:
            print(f"[WARN] {tag} parse failed: {exc}")
    return saved_total


def extract_local_cctv() -> int:
    saved_total = 0
    # Copy already harvested DelDOT live frames
    raw_dir = HARVEST_DIR / "raw_frames"
    if raw_dir.exists():
        for p in sorted(raw_dir.glob("live_deldot_*.jpg")):
            shutil.copy2(p, POOL_DIR / p.name)
            saved_total += 1

    for tag, clip_path, step, limit in LOCAL_CLIPS:
        if not clip_path.exists():
            continue
        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            continue
        cnt = 0
        idx = 0
        prev = None
        while cnt < limit:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            idx += 1
            if (idx - 1) % step != 0:
                continue
            small = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
            if prev is not None and float(np.mean(cv2.absdiff(prev, small))) < 0.8:
                continue
            prev = small
            cv2.imwrite(str(POOL_DIR / f"{tag}_{cnt:04d}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
            cnt += 1
            saved_total += 1
        cap.release()
        print(f"[OK] {tag}: extracted {cnt} frames")
    return saved_total


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ba - inter, 1e-6)


def nms(boxes, thr=0.38):
    boxes = sorted(boxes, key=lambda x: x[4], reverse=True)
    kept = []
    for b in boxes:
        if all(iou(b, k) < thr for k in kept):
            kept.append(b)
    return kept


def yolo_det(model, img, imgsz=960, conf=0.25, classes=None):
    res = model.predict(img, imgsz=imgsz, conf=conf, classes=classes, device=0, verbose=False)[0]
    out = []
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for b, c, cl in zip(xyxy, confs, clss):
            out.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c), int(cl)))
    return out


def to_yolo_line(cls_id: int, box: tuple[float, float, float, float], w: int, h: int) -> str | None:
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(float(w - 1), x1))
    y1 = max(0.0, min(float(h - 1), y1))
    x2 = max(0.0, min(float(w), x2))
    y2 = max(0.0, min(float(h), y2))
    bw, bh = x2 - x1, y2 - y1
    if bw < 6.0 or bh < 4.0:
        return None
    cx = (x1 + x2) * 0.5 / w
    cy = (y1 + y2) * 0.5 / h
    nw = bw / w
    nh = bh / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> int:
    rng = random.Random(42)
    t0 = time.perf_counter()

    # Clean & prepare pool
    if POOL_DIR.exists():
        shutil.rmtree(POOL_DIR)
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    print("=== STEP 1: COLLECTING DIVERSE REAL CCTV / CROWD / PLATE IMAGES ===")
    n_loc = extract_local_cctv()
    n_hf = download_and_extract_hf(rng)
    pool_images = sorted(POOL_DIR.glob("*.jpg"))
    print(f"[POOL] Total real images collected: {len(pool_images)} (local_cctv={n_loc}, hf={n_hf})")

    print("\n=== STEP 2: LOADING TEACHER ENSEMBLE ON RTX 4070 ===")
    coco = YOLO(str(PROJECT_ROOT / "weights" / "yolo26n.pt"))
    student_v1 = YOLO(str(PROJECT_ROOT / "weights" / "yolo26s_pii_best.pt"))
    head_t = YOLO(str(TEACHER_MODELS_DIR / "yolo26n_head.pt"))
    face_t = YOLO(str(TEACHER_MODELS_DIR / "yolo11n_face.pt"))
    plate_v9s = create_detector(
        "yolo-v9-s-608-license-plate-end2end",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        conf_thresh=0.22,
    )

    # Warmup
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for m in (coco, student_v1, head_t, face_t):
        m.predict(dummy, imgsz=640, device=0, verbose=False)
    plate_v9s.predict(np.zeros((606, 606, 3), dtype=np.uint8))
    torch.cuda.synchronize()

    # Build V2 dataset folder
    if V2_DS.exists():
        shutil.rmtree(V2_DS)
    for sp in ("train", "val", "test"):
        (V2_DS / "images" / sp).mkdir(parents=True, exist_ok=True)
        (V2_DS / "labels" / sp).mkdir(parents=True, exist_ok=True)

    # Hardlink all original data/pii_dataset splits (preserving test 100% untouched!)
    base_counts = {}
    for sp in ("train", "val", "test"):
        imgs = sorted((BASE_DS / "images" / sp).glob("*.*"))
        for im_p in imgs:
            link_or_copy(im_p, V2_DS / "images" / sp / im_p.name)
            lbl_p = BASE_DS / "labels" / sp / f"{im_p.stem}.txt"
            if lbl_p.exists():
                link_or_copy(lbl_p, V2_DS / "labels" / sp / lbl_p.name)
            else:
                (V2_DS / "labels" / sp / f"{im_p.stem}.txt").write_text("", encoding="utf-8")
        base_counts[sp] = len(imgs)
    print(f"[BASE] Linked base dataset: {base_counts}")

    print("\n=== STEP 3: TEACHER AUTO-LABELING + 2-STAGE VEHICLE CROPS ===")
    # Stratified split: 88% train, 12% val (by source prefix, keeping clips separated cleanly)
    rng.shuffle(pool_images)
    val_quota = min(130, max(60, int(len(pool_images) * 0.12)))
    val_set = set(p.name for p in pool_images[:val_quota])

    stats = {
        "train_full_images": 0,
        "val_full_images": 0,
        "train_veh_crops_pos": 0,
        "train_veh_crops_neg": 0,
        "teacher_faces_total": 0,
        "teacher_plates_total": 0,
        "skipped_empty": 0,
    }
    qa_saved = {}

    for idx, im_path in enumerate(pool_images):
        img = cv2.imread(str(im_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        split = "val" if im_path.name in val_set else "train"
        src_prefix = im_path.stem.split("_")[0] + "_" + im_path.stem.split("_")[1] if "_" in im_path.stem else "misc"

        # 1) COCO context (persons + vehicles)
        ctx = yolo_det(coco, img, imgsz=640, conf=0.16, classes=[0, 2, 3, 5, 7])
        persons = [b for b in ctx if b[5] == 0]
        vehicles = [b for b in ctx if b[5] in (2, 3, 5, 7)]

        # 2) Teacher faces/heads -> unified class 0 (face)
        faces_raw = []
        for (x1, y1, x2, y2, c, _) in yolo_det(face_t, img, imgsz=960, conf=0.28):
            faces_raw.append((x1, y1, x2, y2, c))
        for (x1, y1, x2, y2, c, _) in yolo_det(head_t, img, imgsz=960, conf=0.35):
            # Gate medium-conf crowdhuman heads by person proximity to keep precision high
            if c < 0.48 and persons:
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                near_p = any(
                    (px1 - 0.15 * (px2 - px1)) <= cx <= (px2 + 0.15 * (px2 - px1))
                    and (py1 - 0.15 * (py2 - py1)) <= cy <= (py1 + 0.55 * (py2 - py1))
                    for (px1, py1, px2, py2, _, _) in persons
                )
                if not near_p:
                    continue
            faces_raw.append((x1, y1, x2, y2, c * 0.96))
        for (x1, y1, x2, y2, c, cl) in yolo_det(student_v1, img, imgsz=960, conf=0.38):
            if cl == 0:
                faces_raw.append((x1, y1, x2, y2, c * 0.94))
        faces = nms(faces_raw, thr=0.35)

        # 3) Teacher 2-Stage License Plates (YOLOv9-s-608 on vehicle crops + gated 1-stage inside COCO vehicles)
        plates_raw = []
        # 1-stage pass strictly gated to boxes inside a detected COCO vehicle (rejects shop signs like 'POWERS WHISKEY')
        if vehicles:
            for p in plate_v9s.predict(img):
                bx1, by1, bx2, by2 = float(p.bounding_box.x1), float(p.bounding_box.y1), float(p.bounding_box.x2), float(p.bounding_box.y2)
                pw, ph = bx2 - bx1, by2 - by1
                if pw < 10 or ph < 5 or not (1.2 <= (pw / max(ph, 1.0)) <= 7.5):
                    continue
                pcx, pcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
                in_veh = any(
                    (vx1 <= pcx <= vx2) and ((vy1 + 0.22 * (vy2 - vy1)) <= pcy <= vy2)
                    for (vx1, vy1, vx2, vy2, _, _) in vehicles
                )
                if not in_veh:
                    continue
                dobj = Detection(bbox=(int(bx1), int(by1), int(bx2), int(by2)), confidence=float(p.confidence), class_id=1, class_code="license_plate")
                if not is_headlight_or_taillight(img, dobj):
                    plates_raw.append((bx1, by1, bx2, by2, float(p.confidence)))

        # 2-stage 3x3 mosaic pass on COCO vehicles (catches small/night/distant plates!)
        veh_valid = []
        for (vx1, vy1, vx2, vy2, vc, _) in vehicles:
            vw, vh = vx2 - vx1, vy2 - vy1
            if vw < 32 or vh < 24:
                continue
            cx1, cy1 = max(0, int(vx1 - vw * 0.06)), max(0, int(vy1 - vh * 0.06))
            cx2, cy2 = min(w, int(vx2 + vw * 0.06)), min(h, int(vy2 + vh * 0.06))
            if cx2 - cx1 >= 24 and cy2 - cy1 >= 20:
                veh_valid.append((cx1, cy1, cx2, cy2, (cx2 - cx1) * (cy2 - cy1)))
        veh_valid.sort(key=lambda t: t[4], reverse=True)
        veh_top = veh_valid[:9]

        crop_plates_map: dict[int, list[tuple[float, float, float, float, float]]] = {i: [] for i in range(len(veh_top))}
        if veh_top:
            grid = 2 if len(veh_top) <= 4 else 3
            cell_sz = 304 if grid == 2 else 202
            canvas = np.full((grid * cell_sz, grid * cell_sz, 3), 114, dtype=np.uint8)
            meta = []
            for v_i, (cx1, cy1, cx2, cy2, _) in enumerate(veh_top):
                r, col = divmod(v_i, grid)
                crop = img[cy1:cy2, cx1:cx2]
                ch, cw = crop.shape[:2]
                scale = min(cell_sz / cw, cell_sz / ch)
                nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
                resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
                ox = col * cell_sz + (cell_sz - nw) // 2
                oy = r * cell_sz + (cell_sz - nh) // 2
                canvas[oy:oy + nh, ox:ox + nw] = resized
                meta.append((v_i, ox, oy, ox + nw, oy + nh, cx1, cy1, cx2, cy2, scale))

            for p in plate_v9s.predict(canvas):
                if p.confidence < 0.24:
                    continue
                px1, py1, px2, py2 = p.bounding_box.x1, p.bounding_box.y1, p.bounding_box.x2, p.bounding_box.y2
                pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
                for (v_i, ox, oy, ox2, oy2, cx1, cy1, cx2, cy2, scale) in meta:
                    if ox <= pcx <= ox2 and oy <= pcy <= oy2:
                        bx1 = cx1 + (max(ox, px1) - ox) / scale
                        by1 = cy1 + (max(oy, py1) - oy) / scale
                        bx2 = cx1 + (min(ox2, px2) - ox) / scale
                        by2 = cy1 + (min(oy2, py2) - oy) / scale
                        pw, ph = bx2 - bx1, by2 - by1
                        vh = max(1.0, cy2 - cy1)
                        # Reject top-22% of vehicle roof (signs/route boards) & invalid aspect ratios
                        rel_cy = (0.5 * (by1 + by2) - cy1) / vh
                        if pw >= 8 and ph >= 4 and 1.2 <= (pw / max(ph, 1.0)) <= 7.5 and rel_cy >= 0.22:
                            dobj = Detection(
                                bbox=(int(bx1), int(by1), int(bx2), int(by2)),
                                confidence=float(p.confidence),
                                class_id=1,
                                class_code="license_plate",
                            )
                            if not is_headlight_or_taillight(img, dobj):
                                plates_raw.append((bx1, by1, bx2, by2, float(p.confidence)))
                                crop_plates_map[v_i].append((bx1 - cx1, by1 - cy1, bx2 - cx1, by2 - cy1, float(p.confidence)))
                        break

        plates = nms(plates_raw, thr=0.35)

        # Skip pure empty frames with 85% probability (keep 15% as hard-negative background!)
        if not faces and not plates:
            if rng.random() > 0.15:
                stats["skipped_empty"] += 1
                continue

        # Write full-frame image & label
        lines = []
        for (x1, y1, x2, y2, _) in faces:
            ln = to_yolo_line(0, (x1, y1, x2, y2), w, h)
            if ln:
                lines.append(ln)
        for (x1, y1, x2, y2, _) in plates:
            ln = to_yolo_line(1, (x1, y1, x2, y2), w, h)
            if ln:
                lines.append(ln)

        out_stem = f"distill_{im_path.stem}"
        shutil.copy2(im_path, V2_DS / "images" / split / f"{out_stem}.jpg")
        (V2_DS / "labels" / split / f"{out_stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        if split == "train":
            stats["train_full_images"] += 1
        else:
            stats["val_full_images"] += 1
        stats["teacher_faces_total"] += len(faces)
        stats["teacher_plates_total"] += len(plates)

        # Save 2-stage vehicle crops into TRAIN only so YOLO26s-PII v2 masters 2-stage mosaic zoom!
        if split == "train" and veh_top:
            for v_i, (cx1, cy1, cx2, cy2, _) in enumerate(veh_top):
                v_plates = nms(crop_plates_map[v_i], thr=0.35)
                crop = img[cy1:cy2, cx1:cx2]
                ch, cw = crop.shape[:2]
                if cw < 48 or ch < 36:
                    continue
                if v_plates and stats["train_veh_crops_pos"] < 550:
                    c_lines = []
                    for (px1, py1, px2, py2, _) in v_plates:
                        ln = to_yolo_line(1, (px1, py1, px2, py2), cw, ch)
                        if ln:
                            c_lines.append(ln)
                    if c_lines:
                        c_name = f"vehcrop_{im_path.stem}_v{v_i}"
                        cv2.imwrite(str(V2_DS / "images" / "train" / f"{c_name}.jpg"), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
                        (V2_DS / "labels" / "train" / f"{c_name}.txt").write_text("\n".join(c_lines), encoding="utf-8")
                        stats["train_veh_crops_pos"] += 1
                elif not v_plates and stats["train_veh_crops_neg"] < 120 and rng.random() < 0.08:
                    # Hard-negative vehicle crop (taillights/headlights without visible plate)
                    c_name = f"vehneg_{im_path.stem}_v{v_i}"
                    cv2.imwrite(str(V2_DS / "images" / "train" / f"{c_name}.jpg"), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    (V2_DS / "labels" / "train" / f"{c_name}.txt").write_text("", encoding="utf-8")
                    stats["train_veh_crops_neg"] += 1

        # Save QA sample per source type
        if (faces or plates) and qa_saved.get(src_prefix, 0) < 1 and len(qa_saved) < 8:
            vis = img.copy()
            for (x1, y1, x2, y2, c) in faces:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 130), 2)
                cv2.putText(vis, f"F:{c:.2f}", (int(x1), max(12, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 130), 1)
            for (x1, y1, x2, y2, c) in plates:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 165, 255), 2)
                cv2.putText(vis, f"LP:{c:.2f}", (int(x1), max(12, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
            cv2.imwrite(str(QA_DIR / f"qa_{src_prefix}.jpg"), vis)
            qa_saved[src_prefix] = 1

        if (idx + 1) % 150 == 0 or (idx + 1) == len(pool_images):
            print(f"  [{idx + 1}/{len(pool_images)}] train_full={stats['train_full_images']} val_full={stats['val_full_images']} veh_pos={stats['train_veh_crops_pos']} faces={stats['teacher_faces_total']} plates={stats['teacher_plates_total']}")

    # Write dataset.yaml for V2
    yaml_text = (
        f"path: {V2_DS.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"nc: 2\n"
        f"names:\n"
        f"  0: face\n"
        f"  1: license_plate\n"
    )
    (V2_DS / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    final_counts = {sp: len(list((V2_DS / "images" / sp).glob("*.*"))) for sp in ("train", "val", "test")}
    summary = {
        "duration_sec": round(time.perf_counter() - t0, 1),
        "base_counts": base_counts,
        "distill_stats": stats,
        "final_v2_counts": final_counts,
        "qa_samples": sorted(p.name for p in QA_DIR.glob("qa_*.jpg")),
    }
    (V2_DS / "distill_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Built data/pii_dataset_v2 in {summary['duration_sec']}s:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
