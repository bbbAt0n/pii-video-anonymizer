"""Render the YOLO26-PII 3D training evolution timelapse to a constant-frame-rate H.264 MP4."""

import argparse
import base64
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Thread
from urllib.parse import urlencode


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "docs" / "yolo26_pii_3d_evolution_1080p.mp4"
SYSTEM_BROWSERS = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)


class StudioHandler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript"}

    def log_message(self, format, *args):
        pass


@contextmanager
def serve_studio():
    handler = partial(StudioHandler, directory=ROOT)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/src/viz/pointcloud_studio/"
        finally:
            server.shutdown()
            thread.join()


def launch_browser(playwright):
    for candidate in SYSTEM_BROWSERS:
        if candidate.exists():
            return playwright.chromium.launch(executable_path=str(candidate))
    return playwright.chromium.launch()


def encode_frames(page, ffmpeg, output):
    fps, count = page.evaluate("[timelapse.fps, timelapse.frameCount]")
    print(f"Rendering {count} frames at {fps} fps ({count / fps:.2f}s).", flush=True)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "image2pipe", "-framerate", str(fps), "-c:v", "png", "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ]
    batch_size = 8
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for start in range(0, count, batch_size):
                batch = page.evaluate(
                    "([start, count]) => timelapse.renderFrames(start, count)",
                    [start, min(batch_size, count - start)],
                )
                for png in batch:
                    encoder.stdin.write(base64.b64decode(png))
                if start and start % 240 == 0:
                    print(f"{start}/{count} frames", flush=True)
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg could not encode the timelapse.")
        except BaseException:
            if encoder.poll() is None:
                encoder.kill()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stage", choices=("full", "stage1", "stage2", "stage3"), default="full")
    parser.add_argument("--speed", type=float, choices=(0.55, 1, 2, 5), default=None)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must have an .mp4 extension.")
    speed = args.speed if args.speed is not None else (5 if args.stage == "full" else 2)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("FFmpeg with libx264 must be available on PATH.")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        parser.error("Install Playwright with 'python -m pip install playwright'.")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    query = urlencode({
        "capture": "1",
        "static": "1",
        "render": "1",
        "stage": args.stage,
        "speed": speed,
    })
    with serve_studio() as url, sync_playwright() as playwright:
        browser = launch_browser(playwright)
        try:
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            page.goto(f"{url}?{query}")
            page.wait_for_function("window.timelapse || document.querySelector('#loading[data-error]')")
            error = page.locator("#loading[data-error]")
            if error.count():
                raise RuntimeError(error.inner_text())
            with tempfile.TemporaryDirectory(dir=output.parent) as temp_directory:
                temp_video = Path(temp_directory) / "timelapse.mp4"
                encode_frames(page, ffmpeg, temp_video)
                temp_video.replace(output)
        finally:
            browser.close()

    print(f"Saved {output}")


if __name__ == "__main__":
    main()
