"""Ten seconds of a run beside ten seconds of a real walk (left real, right ours), and three frames of it as a picture.
python live/next_to_real.py <run> [start second] [real clip, default dubai_rigga_00579]   -> <run>/next_to_real.mp4, next_to_real.jpg"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
run, at, real = Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 5.0, ROOT / f"eval/reference/{sys.argv[3] if len(sys.argv) > 3 else 'dubai_rigga_00579'}.mp4"
one = "fps=24,scale=960:528:force_original_aspect_ratio=increase,crop=960:528,setsar=1"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-t", "10", "-i", str(real), "-ss", str(at), "-t", "10", "-i", str(run / "video.mp4"), "-filter_complex",
                f"[0:v]{one}[a];[1:v]{one}[b];[a][b]hstack[v]", "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(run / "next_to_real.mp4")], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(run / "next_to_real.mp4"), "-vf", "select='eq(n,24)+eq(n,120)+eq(n,216)',tile=1x3", "-frames:v", "1", "-q:v", "2", str(run / "next_to_real.jpg")], check=True)
print(run / "next_to_real.mp4")
