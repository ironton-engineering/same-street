"""Real first-person street footage to calibrate against, from Wikimedia Commons (CC BY). Writes eval/reference/*.mp4 + manifest.json.

Only the seconds we need are read from each file. One request at a time.
"""
import json, subprocess, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "reference"
UA = "research-video-sampler/1.0 (low-volume, serial)"
SECONDS, PER, PAUSE = 5, 4, 45
# short name -> Commons title. Daytime streets with shops; a mix of overcast brick and hot sun with palms and towers.
SOURCES = {
    "bristol": "File:Walking in BRISTOL - UK - 4K 60fps (UHD).webm",
    "dubai_rigga": "File:Dubai 4K Al Rigga Streets Walking Tour 2026 - Deira Dubai Daytime Walk.webm",
    "dubai_naif": "File:Dubai 4K Naif Deira & Gold Souk Day Walking Tour 2026 Old Dubai.webm",
    "kassel": "File:Walking in KASSEL, Germany 🇩🇪 - 4K-00.22.00.000-00.44.00.000.webm",
    "eskisehir": "File:Eskişehir Adalar District - Turkey Walking Tour October 2021 - 4k UHD 60fps.webm",
    "shanghai": "File:Explore Shanghai's Iconic Street- Shanxi South Street - China Walking Tour - 上海｜陕西南路.webm",
}


def info(title):
    q = urllib.parse.urlencode({"action": "query", "format": "json", "titles": title, "prop": "videoinfo", "viprop": "url|size|extmetadata|derivatives",
                                "viextmetadatafilter": "LicenseShortName|Artist|LicenseUrl"})
    r = urllib.request.Request("https://commons.wikimedia.org/w/api.php?" + q, headers={"User-Agent": UA})
    i = next(iter(json.load(urllib.request.urlopen(r, timeout=30))["query"]["pages"].values()))["videoinfo"][0]
    m = i["extmetadata"]
    # The 1080p playback version, not the multi-gigabyte original: far lighter on their servers, still finer than our 704 lines.
    d = max((x for x in i["derivatives"] if x.get("height", 0) <= 1080 and x.get("transcodekey")), key=lambda x: (x["height"], x.get("bandwidth", 0)))
    return dict(url=d["src"].split("?")[0], version=d["transcodekey"], page=i["descriptionurl"], seconds=i["duration"], license=m["LicenseShortName"]["value"], author=m.get("Artist", {}).get("value", ""))


def wait_until_allowed(url):
    """One tiny request first. If the server says slow down, wait as long as it asks."""
    for _ in range(6):
        try:
            urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-99"}), timeout=30).read(); return
        except urllib.error.HTTPError as e:
            if e.code != 429: raise
            s = int(e.headers.get("Retry-After") or 60); print("told to wait", s, "s", flush=True); time.sleep(min(s, 900) + 1)
    raise RuntimeError("still rate limited")


def cut(name, src, t):
    f = OUT / f"{name}_{int(t):05d}.mp4"
    if not f.exists():
        time.sleep(PAUSE); wait_until_allowed(src["url"])
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-user_agent", UA, "-ss", str(t), "-i", src["url"], "-t", str(SECONDS), "-an", "-vf",
                        "fps=24,scale=1280:720:force_original_aspect_ratio=increase:flags=lanczos,crop=1280:704", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(f)], check=True, timeout=500)
    return f.name


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    src = {k: info(v) for k, v in SOURCES.items()}
    jobs = [(k, s, s["seconds"] * (0.08 + 0.84 * i / (PER - 1))) for k, s in src.items() for i in range(PER)]
    clips = []
    for k, s, t in jobs:
        try:
            clips.append(dict(file=cut(k, s, t), source=k, start=round(t, 1))); print(clips[-1]["file"], flush=True)
        except Exception as e:
            (OUT / f"{k}_{int(t):05d}.mp4").unlink(missing_ok=True); print("failed", k, round(t), type(e).__name__, e if "Called" not in type(e).__name__ else "", flush=True)
    (OUT / "manifest.json").write_text(json.dumps(dict(sources=src, clips=clips), indent=1, ensure_ascii=False))
    print(len(clips), "clips")
