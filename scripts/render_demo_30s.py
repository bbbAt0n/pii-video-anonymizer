"""Render the <=28s 1080p Split-View ('До / После') anonymization demo video and 3 report stills.

Uses the real AnonymizationPipeline with:
- YOLO26s-PII v2 (weights/yolo26s_pii_v2_best.pt, FP16 CUDA)
- SceneContextGate (COCO yolo26n) + 2-Stage Vehicle Mosaic + Person-Head Fallback
- ByteTrack AntiFlickerTracker + LookaheadTemporalBuffer (lookahead_frames=8)
- Fail-Closed Guard
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detectors.yolo_pii import YoloPiiDetector
from src.pipeline.context import SceneContextGate
from src.pipeline.processor import AnonymizationPipeline, FrameResult, PolicyConfig

WIDTH = 1920
HEIGHT = 1080
OUT_FPS = 30

# Layout geometry (two synchronized 16:9 panes)
PANE_W = 926
PANE_H = 521
LEFT_X = 24
RIGHT_X = 970
PANE_Y = 200

# Studio dark slate palette
BG_RGB = (18, 22, 29)
PANEL_RGB = (25, 31, 40)
BORDER_RGB = (44, 54, 68)
INK_RGB = (242, 245, 247)
MUTED_RGB = (146, 161, 176)
SUBTLE_RGB = (98, 113, 128)
PULSE_RGB = (82, 118, 255)
TEAL_RGB = (34, 196, 184)
FACE_HUD_RGB = (232, 225, 214)   # Matches src/pipeline/processor.py BGR(214, 225, 232)
PLATE_HUD_RGB = (212, 163, 115)  # Matches src/pipeline/processor.py BGR(115, 163, 212)

FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"
FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"
FONT_MONO = r"C:\Windows\Fonts\consola.ttf"
FONT_MONO_BOLD = r"C:\Windows\Fonts\consolab.ttf"


@dataclass(frozen=True)
class SceneClip:
    key: str
    video_path: Path
    start_sec: float
    end_sec: float
    title: str
    subtitle: str
    still_path: Path | None
    still_min_progress: float = 0.25
    still_max_progress: float = 0.85
    crop_4k_road: bool = False
    preroll_sec: float = 1.0


def load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    return {
        "brand": ImageFont.truetype(FONT_MONO_BOLD, 30),
        "brand_sub": ImageFont.truetype(FONT_REG, 22),
        "pane_lbl": ImageFont.truetype(FONT_BOLD, 20),
        "scene_title": ImageFont.truetype(FONT_BOLD, 28),
        "scene_sub": ImageFont.truetype(FONT_REG, 21),
        "card_lbl": ImageFont.truetype(FONT_REG, 17),
        "card_val": ImageFont.truetype(FONT_MONO_BOLD, 22),
        "stat_lbl": ImageFont.truetype(FONT_REG, 18),
        "stat_val": ImageFont.truetype(FONT_MONO_BOLD, 24),
        "badge": ImageFont.truetype(FONT_MONO_BOLD, 16),
    }


def make_scene_backdrop(clip: SceneClip, fonts: dict[str, ImageFont.FreeTypeFont]) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_RGB)
    draw = ImageDraw.Draw(img)

    # Top brand header
    draw.text((24, 42), "YOLO26s-PII v2", font=fonts["brand"], fill=INK_RGB)
    draw.text((284, 48), "·  Анонимизация ПДн в реальном времени", font=fonts["brand_sub"], fill=MUTED_RGB)

    # Top progress track base
    draw.line([(24, 118), (WIDTH - 24, 118)], fill=BORDER_RGB, width=2)

    # Pane headers
    draw.rectangle([LEFT_X, 166, LEFT_X + 10, 176], fill=SUBTLE_RGB)
    draw.text((LEFT_X + 20, 158), "ДО · Исходный видеопоток", font=fonts["pane_lbl"], fill=MUTED_RGB)

    draw.rectangle([RIGHT_X, 166, RIGHT_X + 10, 176], fill=TEAL_RGB)
    draw.text((RIGHT_X + 20, 158), "ПОСЛЕ · Анонимизация (Blur + Lookahead=8)", font=fonts["pane_lbl"], fill=INK_RGB)

    # Pane frames
    draw.rectangle([LEFT_X - 1, PANE_Y - 1, LEFT_X + PANE_W, PANE_Y + PANE_H], outline=BORDER_RGB, width=1)
    draw.rectangle([RIGHT_X - 1, PANE_Y - 1, RIGHT_X + PANE_W, PANE_Y + PANE_H], outline=BORDER_RGB, width=1)

    # Bottom caption block
    draw.text((24, 756), clip.title, font=fonts["scene_title"], fill=INK_RGB)
    draw.text((24, 798), clip.subtitle, font=fonts["scene_sub"], fill=MUTED_RGB)

    draw.line([(24, 856), (WIDTH - 24, 856)], fill=BORDER_RGB, width=1)

    # Static architectural cards (4 columns)
    cards = [
        ("Детектор", "YOLO26s-PII v2 (FP16)", INK_RGB),
        ("Стабилизация", "ByteTrack + Lookahead=8", PULSE_RGB),
        ("Контекстный модуль", "2-Stage Mosaic + Person-Head", TEAL_RGB),
        ("Защита потока", "Fail-Closed · 0% утечек", INK_RGB),
    ]
    col_w = (WIDTH - 48) // 4
    for idx, (label, val, color) in enumerate(cards):
        cx = 24 + idx * col_w
        draw.rectangle([cx, 882, cx + col_w - 16, 984], fill=PANEL_RGB, outline=BORDER_RGB, width=1)
        draw.text((cx + 18, 898), label, font=fonts["card_lbl"], fill=MUTED_RGB)
        draw.text((cx + 18, 932), val, font=fonts["card_val"], fill=color)

    # Legend at very bottom (exact swatches matching processor.py HUD bracket colors)
    draw.rectangle([24, 1018, 34, 1028], fill=FACE_HUD_RGB)
    draw.text((44, 1011), "Лица (face)", font=fonts["card_lbl"], fill=MUTED_RGB)
    draw.rectangle([188, 1018, 198, 1028], fill=PLATE_HUD_RGB)
    draw.text((208, 1011), "Госномера (license_plate)", font=fonts["card_lbl"], fill=MUTED_RGB)
    draw.text(
        (WIDTH - 24, 1011),
        "КНИТУ · Кафедра ИСУИР · Демонстрация CV-конвейера",
        font=fonts["card_lbl"],
        fill=SUBTLE_RGB,
        anchor="ra",
    )
    return img


def compose_frame(
    backdrop: Image.Image,
    raw_bgr: np.ndarray,
    anon_bgr: np.ndarray,
    fonts: dict[str, ImageFont.FreeTypeFont],
    fps_ema: float,
    latency_ms: float,
    faces_count: int,
    plates_count: int,
    progress: float,
) -> np.ndarray:
    canvas = backdrop.copy()
    left_rgb = cv2.cvtColor(cv2.resize(raw_bgr, (PANE_W, PANE_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    right_rgb = cv2.cvtColor(cv2.resize(anon_bgr, (PANE_W, PANE_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    canvas.paste(Image.fromarray(left_rgb), (LEFT_X, PANE_Y))
    canvas.paste(Image.fromarray(right_rgb), (RIGHT_X, PANE_Y))

    draw = ImageDraw.Draw(canvas)

    # Dynamic top-right telemetry
    total_obj = faces_count + plates_count
    draw.text((1260, 36), "Скорость", font=fonts["stat_lbl"], fill=MUTED_RGB)
    draw.text((1260, 62), f"{fps_ema:5.1f} FPS", font=fonts["stat_val"], fill=INK_RGB)

    draw.text((1448, 36), "Задержка", font=fonts["stat_lbl"], fill=MUTED_RGB)
    draw.text((1448, 62), f"{latency_ms:5.1f} мс", font=fonts["stat_val"], fill=INK_RGB)

    draw.text((1636, 36), "Маскировано", font=fonts["stat_lbl"], fill=MUTED_RGB)
    obj_text = f"{total_obj} (Л:{faces_count} Н:{plates_count})"
    draw.text((1636, 62), obj_text, font=fonts["stat_val"], fill=TEAL_RGB if total_obj > 0 else MUTED_RGB)

    # Progress highlight line
    prog_x = int(round(24 + (WIDTH - 48) * max(0.0, min(1.0, progress))))
    if prog_x > 24:
        draw.line([(24, 118), (prog_x, 118)], fill=PULSE_RGB, width=3)

    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def decode_clip_frames(
    ffmpeg: str,
    clip: SceneClip,
) -> tuple[list[tuple[np.ndarray, float]], float]:
    """Decode exact clip window (+ preroll) via ffmpeg for reliable millisecond seeking on WebM & MP4."""
    read_start = max(0.0, clip.start_sec - clip.preroll_sec)
    total_dur = (clip.end_sec - read_start) + 0.05
    if clip.crop_4k_road:
        out_w, out_h, target_fps = 1920, 1080, 30.0
        vf = "crop=2560:1440:160:540,scale=1920:1080:flags=lanczos,fps=30"
    else:
        cap = cv2.VideoCapture(str(clip.video_path))
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 768
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 432
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
        cap.release()
        out_w, out_h, target_fps = src_w, src_h, float(src_fps)
        vf = f"fps={target_fps:.6f}"

    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-ss", f"{read_start:.3f}",
        "-i", str(clip.video_path),
        "-t", f"{total_dur:.3f}",
    ]
    if vf:
        cmd.extend(["-vf", vf])
    cmd.extend(["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])

    frame_bytes = out_w * out_h * 3
    frames: list[tuple[np.ndarray, float]] = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        idx = 0
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
            ts = read_start + idx / target_fps
            frames.append((arr, ts))
            idx += 1
        proc.wait()
    return frames, target_fps


def process_clip(
    ffmpeg: str,
    clip: SceneClip,
    pipeline: AnonymizationPipeline,
) -> tuple[list[tuple[FrameResult, float]], float]:
    """Run real AnonymizationPipeline over the clip window (with preroll) and return frames with timestamps."""
    decoded, eff_fps = decode_clip_frames(ffmpeg, clip)
    if not decoded:
        raise RuntimeError(f"FFmpeg decoded 0 frames for {clip.video_path}")

    pipeline.reset()
    emitted: list[tuple[FrameResult, float]] = []
    submitted_times: list[float] = []
    out_idx = 0

    for prep, cur_sec in decoded:
        submitted_times.append(cur_sec)
        res = pipeline.process_frame(prep, draw_hud=True)
        if not res.buffered and res.raw_frame is not None:
            ts = submitted_times[out_idx] if out_idx < len(submitted_times) else cur_sec
            out_idx += 1
            if ts >= clip.start_sec - 1e-3 and ts <= clip.end_sec + 0.05:
                emitted.append((res, ts))

    for res in pipeline.flush(draw_hud=True):
        ts = submitted_times[out_idx] if out_idx < len(submitted_times) else clip.end_sec
        out_idx += 1
        if res.raw_frame is not None and ts >= clip.start_sec - 1e-3 and ts <= clip.end_sec + 0.05:
            emitted.append((res, ts))

    return emitted, eff_fps


def resample_to_out_fps(
    emitted: list[tuple[FrameResult, float]],
    duration_sec: float,
    out_fps: int = OUT_FPS,
) -> list[FrameResult]:
    """Map native clip results onto constant OUT_FPS timeline without dropping detections."""
    target_count = max(1, int(round(duration_sec * out_fps)))
    if not emitted:
        raise RuntimeError("No frames emitted from clip.")
    n = len(emitted)
    out: list[FrameResult] = []
    for i in range(target_count):
        src_idx = min(n - 1, int(i * n / target_count))
        out.append(emitted[src_idx][0])
    return out


def count_classes(res: FrameResult) -> tuple[int, int]:
    faces = sum(1 for d in res.detections if d.class_code == "face")
    plates = sum(1 for d in res.detections if d.class_code == "license_plate")
    return faces, plates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "demo_anonymization_30s.mp4")
    parser.add_argument("--plots-dir", type=Path, default=ROOT / "benchmarks" / "plots")
    args = parser.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("FFmpeg with libx264 must be available on PATH.")

    weights_v2 = ROOT / "weights" / "yolo26s_pii_v2_best.pt"
    context_weights = ROOT / "weights" / "yolo26n.pt"
    if not weights_v2.exists():
        raise FileNotFoundError(f"Missing weights: {weights_v2}")

    print("Loading YOLO26s-PII v2 + SceneContextGate (2-Stage Mosaic + Person-Head + Lookahead=8)...", flush=True)
    detector = YoloPiiDetector(
        weights_path=weights_v2,
        device="cuda:0",
        use_fp16=True,
        imgsz=1280,
        name="yolo26s-pii-v2",
    )
    detector.load()

    context_gate = SceneContextGate(
        weights_path=context_weights,
        device="cuda:0",
        use_fp16=True,
        imgsz=640,
        stride=2,
        enable_vehicle_mosaic=True,
        enable_person_head_fallback=True,
    )
    context_gate.load()

    pipeline = AnonymizationPipeline(
        detector=detector,
        policy=PolicyConfig(
            method="blur",
            strength=8,
            target_objects={"face", "license_plate"},
            policy_name="Демо-политика 152-ФЗ",
        ),
        conf_threshold=0.17,
        iou_threshold=0.50,
        enable_tracking=True,
        anti_flicker_hold_frames=5,
        lookahead_frames=8,
        min_track_hits=3,
        context_gate=context_gate,
        max_latency_ms=500.0,
        fail_closed_strict=True,
        camera_label="DEMO-CAM",
    )

    plots_dir = args.plots_dir.resolve()
    plots_dir.mkdir(parents=True, exist_ok=True)

    clips = [
        SceneClip(
            key="traffic",
            video_path=ROOT / "data" / "demo" / "usa_traffic_4k_10min.webm",
            start_sec=292.8,
            end_sec=298.6,
            title="Сцена 1 / 4 · Трафик 4K (USA Traffic · Поток)",
            subtitle="Детекция встречных и попутных госномеров · 2-Stage Vehicle Mosaic + якорение к авто",
            still_path=plots_dir / "demo_split_traffic.png",
            still_min_progress=0.55,
            still_max_progress=0.92,
            crop_4k_road=True,
            preroll_sec=1.2,
        ),
        SceneClip(
            key="traffic_headlights",
            video_path=ROOT / "data" / "demo" / "usa_traffic_4k_10min.webm",
            start_sec=530.5,
            end_sec=532.75,
            title="Сцена 1 / 4 · Трафик 4K (USA Traffic · Фильтрация фар)",
            subtitle="Устойчивая маскировка госномеров при ярких фарах и оранжевых ДХО без ложных срабатываний",
            still_path=None,
            crop_4k_road=True,
            preroll_sec=0.8,
        ),
        SceneClip(
            key="people_duo",
            video_path=ROOT / "data" / "demo" / "real_cctv_people.mp4",
            start_sec=30.2,
            end_sec=35.7,
            title="Сцена 2 / 4 · Офисный коридор (Real CCTV · 2 чел.)",
            subtitle="Непрерывное сопровождение лиц с разной дистанции · ByteTrack + Lookahead=8",
            still_path=None,
            crop_4k_road=False,
            preroll_sec=1.2,
        ),
        SceneClip(
            key="people",
            video_path=ROOT / "data" / "demo" / "real_cctv_people.mp4",
            start_sec=55.6,
            end_sec=62.6,
            title="Сцена 3 / 4 · Офисный коридор (Real CCTV · Группа)",
            subtitle="Одновременное обезличивание группы лиц · YOLO26s-PII + Person-Head Fallback",
            still_path=plots_dir / "demo_split_people.png",
            still_min_progress=0.35,
            still_max_progress=0.85,
            crop_4k_road=False,
            preroll_sec=1.2,
        ),
        SceneClip(
            key="parking_gate",
            video_path=ROOT / "data" / "demo" / "cam2_parking_gates.mp4",
            start_sec=11.95,
            end_sec=14.15,
            title="Сцена 4 / 4 · КПП и Парковка (Real CCTV)",
            subtitle="Контроль шлагбаума и выезда с парковки · Чистая маскировка госномеров без мерцания",
            still_path=plots_dir / "demo_split_parking.png",
            still_min_progress=0.25,
            still_max_progress=0.85,
            crop_4k_road=False,
            preroll_sec=0.45,
        ),
        SceneClip(
            key="parking_lot",
            video_path=ROOT / "data" / "demo" / "real_cctv_parking.mp4",
            start_sec=17.35,
            end_sec=18.70,
            title="Сцена 4 / 4 · КПП и Парковка (Real CCTV)",
            subtitle="Контроль шлагбаума и выезда с парковки · Чистая маскировка госномеров без мерцания",
            still_path=None,
            crop_4k_road=False,
            preroll_sec=0.65,
        ),
    ]

    fonts = load_fonts()
    rendered_segments: list[tuple[SceneClip, Image.Image, list[FrameResult]]] = []
    total_frames = 0
    for clip in clips:
        duration = clip.end_sec - clip.start_sec
        print(f"Processing {clip.key}: {clip.video_path.name} [{clip.start_sec:.1f}s..{clip.end_sec:.1f}s]...", flush=True)
        emitted, eff_fps = process_clip(ffmpeg, clip, pipeline)
        frames = resample_to_out_fps(emitted, duration, OUT_FPS)
        det_frames = sum(1 for r in frames if r.objects_count > 0)
        max_obj = max((r.objects_count for r in frames), default=0)
        avg_ms = float(np.mean([r.latency_ms for r, _ in emitted if r.latency_ms > 0])) if emitted else 15.0
        print(
            f"  -> {len(emitted)} native frames ({eff_fps:.1f} fps) -> {len(frames)} out frames, "
            f"active={det_frames}/{len(frames)}, max_obj={max_obj}, avg_lat={avg_ms:.1f} ms",
            flush=True,
        )
        backdrop = make_scene_backdrop(clip, fonts)
        rendered_segments.append((clip, backdrop, frames))
        total_frames += len(frames)

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Encoding {total_frames} frames ({total_frames / OUT_FPS:.2f}s @ {OUT_FPS} fps) to {output}...", flush=True)

    with tempfile.TemporaryDirectory(dir=output.parent) as tmp_dir:
        tmp_mp4 = Path(tmp_dir) / "demo.mp4"
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "bgr24", "-r", str(OUT_FPS),
            "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(tmp_mp4),
        ]
        global_idx = 0
        lat_ema = 16.0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for clip, backdrop, frames in rendered_segments:
                    best_still_score = -1.0
                    best_still_bgr: np.ndarray | None = None
                    seg_len = len(frames)

                    for local_i, res in enumerate(frames):
                        lat = max(4.0, float(res.latency_ms)) if res.latency_ms > 0 else lat_ema
                        lat_ema = 0.88 * lat_ema + 0.12 * lat
                        fps_ema = min(120.0, 1000.0 / max(1.0, lat_ema))
                        faces, plates = count_classes(res)
                        progress = global_idx / max(1, total_frames - 1)

                        composed = compose_frame(
                            backdrop=backdrop,
                            raw_bgr=res.raw_frame,
                            anon_bgr=res.output_frame,
                            fonts=fonts,
                            fps_ema=fps_ema,
                            latency_ms=lat_ema,
                            faces_count=faces,
                            plates_count=plates,
                            progress=progress,
                        )
                        proc.stdin.write(composed.tobytes())

                        # Pick cleanest peak-detection frame inside the preferred window for report still
                        if clip.still_path is not None:
                            seg_prog = local_i / max(1, seg_len - 1)
                            if clip.still_min_progress <= seg_prog <= clip.still_max_progress:
                                score = (faces + plates) * 10.0 + float(res.avg_confidence)
                                if score > best_still_score:
                                    best_still_score = score
                                    best_still_bgr = composed.copy()

                        global_idx += 1

                    if clip.still_path is not None and best_still_bgr is not None:
                        cv2.imwrite(str(clip.still_path), best_still_bgr)
                        print(f"Saved still: {clip.still_path} (score={best_still_score:.2f})", flush=True)

                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError("FFmpeg failed to encode demo_anonymization_30s.mp4")
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                raise
        tmp_mp4.replace(output)

    print(f"Saved demo video: {output} ({total_frames / OUT_FPS:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
