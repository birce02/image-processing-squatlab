"""Video sources: a local file or a web link (YouTube etc.) downloaded with yt-dlp.
Every download is logged in data/videos/sources.csv (title, uploader, URL, access date) -> ready-made credits."""
import csv
import datetime
import os

from .ffmpeg_util import find_ffmpeg


def resolve(src, out_dir="data/videos", log=print):
    """Return a local video path for a file name or a URL."""
    if os.path.exists(src):
        return src
    if not src.lower().startswith(("http://", "https://")):
        raise FileNotFoundError(f"video not found: {src}")
    try:
        import yt_dlp
    except ImportError as e:
        raise SystemExit("Downloading links needs yt-dlp:  pip install yt-dlp") from e
    os.makedirs(out_dir, exist_ok=True)
    # Audio is not needed for pose estimation, so video-only formats are fine. YouTube often offers no single
    # pre-merged file any more; several format strings are tried, H.264 first (OpenCV decodes it everywhere).
    formats = ["bv*[height<=720][vcodec^=avc1]/b[height<=720][ext=mp4]",
               "bv*[height<=720][ext=mp4]/b[height<=720]",
               "bv*[height<=720]/b[height<=720]",
               "bv*/b"]
    last = None
    for fmt in formats:
        opts = {
            "format": fmt,
            "outtmpl": os.path.join(out_dir, "%(id)s.%(ext)s"),
            "noplaylist": True, "quiet": True, "no_warnings": True,
            # YouTube needs a JavaScript runtime (Deno or Node.js) plus the yt-dlp-ejs solver to list its formats
            "js_runtimes": {"deno": {}, "node": {}},
            "remote_components": ["ejs:github"],
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(src, download=True)
                path = ydl.prepare_filename(info)
            break
        except yt_dlp.utils.DownloadError as e:
            last = e
            if "format" not in str(e).lower():
                raise
    else:
        raise last
    path = _make_readable(path, log)
    log(f"  downloaded: {info.get('title')} ({info.get('uploader')}) -> {path}")
    _log_source(out_dir, path, src, info)
    return path


def _make_readable(path, log):
    """Re-encode to H.264 mp4 (needs ffmpeg) when OpenCV cannot read the downloaded file (VP9/AV1 or webm)."""
    import shutil
    import subprocess

    import cv2
    cap = cv2.VideoCapture(path)
    ok = cap.isOpened() and cap.read()[0] and path.lower().endswith(".mp4")
    cap.release()
    if ok:
        return path
    ff = find_ffmpeg()
    if not ff:
        if path.lower().endswith(".mp4"):
            return path
        raise RuntimeError("The downloaded video is not in a format OpenCV can read. Install ffmpeg (https://ffmpeg.org) and try again.")
    dst = os.path.splitext(path)[0] + "_h264.mp4"
    r = subprocess.run([ff, "-nostdin", "-y", "-loglevel", "error", "-i", path, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                        "-pix_fmt", "yuv420p", dst], capture_output=True, stdin=subprocess.DEVNULL, timeout=900)
    if r.returncode != 0 or not os.path.exists(dst):
        raise RuntimeError("ffmpeg could not convert the downloaded video.")
    log(f"  converted to H.264: {dst}")
    return dst


def _log_source(out_dir, path, url, info):
    f = os.path.join(out_dir, "sources.csv")
    new = not os.path.exists(f)
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["file", "title", "uploader", "url", "accessed"])
        w.writerow([os.path.basename(path), info.get("title", ""), info.get("uploader", ""), url,
                    datetime.date.today().isoformat()])
