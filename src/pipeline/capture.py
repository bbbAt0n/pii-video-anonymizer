"""Потоковый видеозахват (файл / папка кадров / веб-камера / RTSP / HLS .m3u8 / YouTube Live)."""

from __future__ import annotations

from collections import deque
import logging
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from src.config import settings

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DIRECT_STREAM_EXTS = (".m3u8", ".mp4", ".webm", ".mkv", ".avi", ".mov", ".ts", ".mjpg", ".mjpeg")


def is_remote_url(source: str | int | Path) -> bool:
    if not isinstance(source, str):
        return False
    low = source.strip().lower()
    return low.startswith(("http://", "https://", "rtsp://", "rtmp://"))


def needs_ytdlp_resolution(url: str) -> bool:
    """Определяет, нужно ли извлекать прямой видеопоток через yt-dlp (YouTube Live, Twitch, VK, Rutube и др.)."""
    low = url.strip().lower()
    if low.startswith(("rtsp://", "rtmp://")):
        return False
    base = low.split("?", 1)[0]
    if base.endswith(DIRECT_STREAM_EXTS):
        return False
    return any(
        host in low
        for host in ("youtube.com", "youtu.be", "twitch.tv", "vk.com", "vkvideo.ru", "rutube.ru", "vimeo.com")
    )


def _find_cookies_file(explicit: str | Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("YT_COOKIES_FILE"):
        candidates.append(Path(os.environ["YT_COOKIES_FILE"]))
    cfg_path = settings.yt_cookies_file
    resolved_cfg = cfg_path if cfg_path.is_absolute() else PROJECT_ROOT / cfg_path
    candidates.append(resolved_cfg)

    # Также подхватываем стандартное имя из расширений браузера (www.youtube.com_cookies.txt и др.)
    data_dir = PROJECT_ROOT / "data"
    if data_dir.is_dir():
        extra = [
            p for p in data_dir.glob("*cookie*.txt")
            if p.is_file() and p not in candidates
        ]
        # Самый свежий файл кук имеет приоритет
        existing = [p for p in candidates if p.exists() and p.is_file()] + extra
        if existing:
            existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return existing[0]

    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def _resolve_media_info(url: str, cookies_file: str | Path | None = None) -> tuple[str, str, float | None]:
    """Извлекает прямой HLS/MP4 URL, название и FPS для видеоплатформ через yt-dlp."""
    if not needs_ytdlp_resolution(url):
        return url, url, None

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("Для ссылок YouTube/Twitch установите yt-dlp (uv pip install yt-dlp)") from exc

    opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "js_runtimes": {"node": {}},
        "remote_components": ["ejs:github"],
        "format": "best[height<=1080][fps<=30][protocol*=m3u8]/best[height<=1080][protocol*=m3u8]/best[height<=1080]/best",
        "socket_timeout": 12,
    }
    cookie_path = _find_cookies_file(cookies_file)
    tmp_cookie_path: Path | None = None
    if cookie_path is not None:
        # Передаём yt-dlp временную копию, чтобы он никогда не перезаписывал и не урезал исходный файл кук
        with tempfile.NamedTemporaryFile(prefix="yt_cookies_", suffix=".txt", delete=False) as tf:
            tmp_cookie_path = Path(tf.name)
        shutil.copy2(cookie_path, tmp_cookie_path)
        opts["cookiefile"] = str(tmp_cookie_path)

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if not info:
                raise RuntimeError("Не удалось извлечь поток по указанной ссылке")
            stream_url = info.get("url")
            fps_val = info.get("fps")
            if not stream_url and info.get("requested_formats"):
                fmt0 = info["requested_formats"][0]
                stream_url = fmt0.get("url")
                fps_val = fps_val or fmt0.get("fps")
            if not stream_url:
                raise RuntimeError("Поток не содержит доступного видео-URL")
            title = str(info.get("title") or url)
            parsed_fps = float(fps_val) if fps_val and 5.0 <= float(fps_val) <= 60.0 else None
            return str(stream_url), title, parsed_fps
    except Exception as exc:
        msg = str(exc)
        if "confirm" in msg.lower() and "bot" in msg.lower():
            raise RuntimeError(
                "YouTube запросил авторизацию: обновите data/youtube_cookies.txt "
                "(или data/www.youtube.com_cookies.txt) свежим экспортом из браузера, "
                "либо выберите открытый HLS (.m3u8) / MP4 источник."
            ) from exc
        raise RuntimeError(f"Ошибка извлечения видеопотока: {msg[:180]}") from exc
    finally:
        if tmp_cookie_path is not None:
            try:
                tmp_cookie_path.unlink(missing_ok=True)
            except OSError:
                pass


def resolve_media_url(url: str, cookies_file: str | Path | None = None) -> tuple[str, str]:
    """Извлекает прямой HLS/MP4 URL для видеоплатформ через yt-dlp (+ Node.js runtime и cookies)."""
    stream_url, title, _ = _resolve_media_info(url, cookies_file=cookies_file)
    return stream_url, title


class VideoSource:
    """Потокобезопасный неблокирующий источник кадров OpenCV с поддержкой YouTube Live / HLS."""

    def __init__(
        self,
        source: str | int | Path,
        loop: bool = True,
        target_fps: float = 25.0,
        cookies_file: str | Path | None = None,
    ) -> None:
        self.raw_source = source
        self.loop = loop
        self.target_fps = max(1.0, float(target_fps))
        self.cookies_file = cookies_file
        self.resolved_title: str = str(source)
        self._resolved_url: str | None = None
        self._cap: cv2.VideoCapture | None = None
        self._image_paths: list[Path] = []
        self._image_idx = 0
        self._lock = threading.Lock()
        self._buf_cond = threading.Condition(self._lock)
        self._frame_buf: deque[tuple[int, np.ndarray]] = deque()
        self._buf_max = 180  # ~6 секунд буфера для сглаживания HLS-сегментов YouTube Live
        self._produced_seq = 0
        self._last_returned_seq = -1
        self._last_returned_frame: np.ndarray | None = None
        self._play_wall_t0: float | None = None
        self._play_seq_0 = 0
        self._last_pop_wall = 0.0
        self._need_reanchor = True
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._is_live = False
        self._opened = False

    @property
    def last_returned_seq(self) -> int:
        return self._last_returned_seq

    def mark_reanchor(self) -> None:
        """Сбрасывает фазу часов воспроизведения при подключении зрителя (чтобы не проигрывать старый буфер)."""
        with self._buf_cond:
            self._need_reanchor = True

    def _open_capture(self, target: str | int) -> cv2.VideoCapture:
        if isinstance(target, str) and is_remote_url(target):
            cap = cv2.VideoCapture(target, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            return cap
        return cv2.VideoCapture(target)

    def open(self) -> None:
        src = self.raw_source
        if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
            self._is_live = True
            self._cap = self._open_capture(int(src))
            if not self._cap.isOpened():
                raise RuntimeError(f"Не удалось открыть веб-камеру #{src}")
            self._opened = True
            return

        src_str = str(src).strip()
        if is_remote_url(src_str):
            self._is_live = True
            resolved, title, info_fps = _resolve_media_info(src_str, cookies_file=self.cookies_file)
            self._resolved_url = resolved
            self.resolved_title = title
            self._cap = self._open_capture(resolved)
            if not self._cap.isOpened():
                raise RuntimeError(f"Не удалось подключиться к видеопотоку: {src_str}")
            cap_fps = self._cap.get(cv2.CAP_PROP_FPS)
            if cap_fps and 10.0 <= cap_fps <= 60.0:
                self.target_fps = float(cap_fps)
            elif info_fps:
                self.target_fps = float(info_fps)
            else:
                self.target_fps = 25.0
            self._buf_max = max(90, int(round(self.target_fps * 4.5)))
            ok, first = self._cap.read()
            if ok and first is not None:
                with self._buf_cond:
                    self._produced_seq = 1
                    self._frame_buf.append((1, first))
                    self._last_returned_frame = first
            self._opened = True
            return

        p = Path(src_str)
        if p.is_dir():
            self._image_paths = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
            if not self._image_paths:
                raise RuntimeError(f"В директории нет изображений: {p}")
            self._opened = True
            return

        if not p.exists():
            raise FileNotFoundError(f"Источник видео не найден: {p}")

        if p.suffix.lower() in IMAGE_EXTS:
            self._image_paths = [p]
            self._opened = True
            return

        self._cap = self._open_capture(str(p))
        if not self._cap.isOpened():
            raise RuntimeError(f"Не удалось открыть видеофайл: {p}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        if fps and 1.0 < fps <= 60.0:
            self.target_fps = float(fps)
        self._opened = True

    def start_background_reader(self) -> None:
        if not self._opened:
            self.open()
        if not self._is_live or self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _safe_release_cap(self) -> None:
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _reconnect_live(self) -> None:
        self._safe_release_cap()
        if self._stop_event.is_set():
            return
        src = self.raw_source
        if isinstance(src, str) and is_remote_url(src):
            try:
                resolved, _ = resolve_media_url(src, cookies_file=self.cookies_file)
                self._resolved_url = resolved
                if not self._stop_event.is_set():
                    self._cap = self._open_capture(resolved)
            except Exception as exc:
                logger.warning("Переподключение к %s не удалось: %s", src, exc)

    def _reader_loop(self) -> None:
        """Единственный владелец self._cap во время live-чтения с джиттер-буфером против 5x-рывков HLS."""
        consecutive_misses = 0
        try:
            while not self._stop_event.is_set():
                # Backpressure: если уже накоплено ~6с декодированных кадров, ждём освобождения слота
                with self._buf_cond:
                    while len(self._frame_buf) >= self._buf_max and not self._stop_event.is_set():
                        self._buf_cond.wait(timeout=0.05)
                if self._stop_event.is_set():
                    break

                cap = self._cap
                if cap is None or not cap.isOpened():
                    self._stop_event.wait(1.0)
                    if not self._stop_event.is_set():
                        self._reconnect_live()
                    continue
                try:
                    ok, frame = cap.read()
                except Exception as exc:
                    logger.debug("OpenCV read error: %s", exc)
                    ok, frame = False, None

                if self._stop_event.is_set():
                    break
                if not ok or frame is None:
                    consecutive_misses += 1
                    if consecutive_misses >= 25:
                        consecutive_misses = 0
                        logger.info("Поток %s прервался — переподключение...", self.raw_source)
                        self._reconnect_live()
                    else:
                        self._stop_event.wait(0.04)
                    continue
                consecutive_misses = 0
                with self._buf_cond:
                    self._produced_seq += 1
                    self._frame_buf.append((self._produced_seq, frame))
                    self._buf_cond.notify_all()
        finally:
            self._safe_release_cap()

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened:
            self.open()

        if self._image_paths:
            if self._image_idx >= len(self._image_paths):
                if not self.loop:
                    return False, None
                self._image_idx = 0
            img_path = self._image_paths[self._image_idx]
            self._image_idx += 1
            frame = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                self._last_returned_seq += 1
            return (frame is not None), frame

        if self._is_live and self._thread is not None:
            now = time.perf_counter()
            with self._buf_cond:
                if not self._frame_buf:
                    if self._last_pop_wall > 0.0 and (now - self._last_pop_wall) > 0.25:
                        # Буфер опустел (сетевой лаг) -> перепривяжем часы, чтобы НЕ было ускорения 5x при догоне
                        self._need_reanchor = True
                    if self._last_returned_frame is None:
                        return False, None
                    return True, self._last_returned_frame.copy()

                if self._need_reanchor or self._play_wall_t0 is None:
                    # Не копим чрезмерную задержку: если в буфере > 3.5 сек, держим ~1.5 сек плавного запаса
                    keep_cushion = max(20, int(round(self.target_fps * 1.5)))
                    trim_thresh = max(45, int(round(self.target_fps * 3.5)))
                    if len(self._frame_buf) > trim_thresh:
                        while len(self._frame_buf) > keep_cushion:
                            self._frame_buf.popleft()
                    seq, frame = self._frame_buf.popleft()
                    self._buf_cond.notify_all()
                    self._play_wall_t0 = now
                    self._play_seq_0 = seq
                    self._last_pop_wall = now
                    self._need_reanchor = False
                    self._last_returned_seq = seq
                    self._last_returned_frame = frame
                    return True, frame.copy()

                target_seq = self._play_seq_0 + int((now - self._play_wall_t0) * self.target_fps)
                if self._frame_buf[0][0] > target_seq:
                    # Ещё рано для следующего кадра — держим точный темп 1.0x без ускорения
                    if self._last_returned_frame is None:
                        return False, None
                    return True, self._last_returned_frame.copy()

                popped_seq, popped_frame = self._frame_buf.popleft()
                while self._frame_buf and self._frame_buf[0][0] <= target_seq:
                    popped_seq, popped_frame = self._frame_buf.popleft()
                self._buf_cond.notify_all()
                self._last_pop_wall = now
                self._last_returned_seq = popped_seq
                self._last_returned_frame = popped_frame
                return True, popped_frame.copy()

        cap = self._cap
        if cap is None:
            return False, None
        try:
            ok, frame = cap.read()
            if not ok and self.loop and not self._is_live:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if ok and frame is not None:
                self._last_returned_seq += 1
            return ok, frame
        except Exception:
            return False, None

    def frames(self) -> Iterator[np.ndarray]:
        while True:
            ok, frame = self.read()
            if not ok or frame is None:
                break
            yield frame

    def close(self) -> None:
        self._stop_event.set()
        with self._buf_cond:
            self._buf_cond.notify_all()
        if self._thread is not None:
            # _reader_loop сам безопасно освободит self._cap в блоке finally
            self._thread.join(timeout=0.5)
            self._thread = None
        else:
            self._safe_release_cap()
        self._opened = False
