"""Find an ffmpeg executable: the one on the PATH, otherwise the small binary that the pip package imageio-ffmpeg ships."""
import shutil


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None
