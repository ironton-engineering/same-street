"""Real first-person street footage to calibrate against, from Wikimedia Commons (CC BY). Writes eval/reference/*.mp4 + manifest.json.

Only the seconds we need are read from each file. One request at a time.
  python eval/fetch_reference.py         5 s clips for calibration
  python eval/fetch_reference.py vote    10 s clips for the vote on R1 and R2, at moments drawn at random, into eval/reference/vote/
"""
import json, random, subprocess, sys, tempfile, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "reference"
UA = "research-video-sampler/1.0 (low-volume, serial)"
SECONDS, PER, PAUSE = 5, 4, 20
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


LAST = [0.0]


def get(url, lo, hi):
    """Bytes lo..hi-1 in one request, at least PAUSE seconds after the previous one. If the server says wait, wait as long as it asks."""
    for _ in range(8):
        time.sleep(max(0, LAST[0] + PAUSE - time.time())); LAST[0] = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={lo}-{hi - 1}"}), timeout=120) as r:
                x = r.read(); size = int(r.headers["Content-Range"].split("/")[1])
            if len(x) != min(hi, size) - lo: raise IOError(f"got {len(x)} of {min(hi, size) - lo} bytes")
            return x, size
        except urllib.error.HTTPError as e:
            if e.code != 429: raise
            w = int(e.headers.get("Retry-After") or 60); print("told to wait", w, "s", flush=True); time.sleep(min(w, 1800) + 1)
    raise RuntimeError("still rate limited")


def elements(b, i, end):
    """Matroska elements in b[i:end] -> id, start and end of the content."""
    while i < end:
        n = 9 - b[i].bit_length(); k = int.from_bytes(b[i:i + n], "big"); i += n
        m = 9 - b[i].bit_length(); size = int.from_bytes(b[i:i + m], "big") & ((1 << 7 * m) - 1); i += m
        yield k, i, i + size; i += size


class Remote:
    """A sparse local copy of one remote video: its head, its index, and only the clusters we ask for."""
    HEAD, TAIL = 1 << 20, 3 << 20

    def __init__(self, url, folder):
        self.url, self.f = url, Path(folder) / "part.webm"; head, self.size = get(url, 0, self.HEAD); lo = max(0, self.size - self.TAIL); tail, _ = get(url, lo, self.size)
        with open(self.f, "wb") as h: h.truncate(self.size); h.seek(0); h.write(head); h.seek(lo); h.write(tail)
        seg = next(c for k, c, _ in elements(head, 0, len(head)) if k == 0x18538067); at = tail.rfind(b"\x1c\x53\xbb\x6b")
        if at < 0: raise IOError("no index at the end of the file")
        k, c, e = next(elements(tail, at, len(tail))); self.cues = []
        for k, c1, e1 in elements(tail, c, e):
            if k != 0xBB: continue
            t = pos = None
            for k2, c2, e2 in elements(tail, c1, e1):
                if k2 == 0xB3: t = int.from_bytes(tail[c2:e2], "big") / 1000
                if k2 == 0xB7: pos = next(int.from_bytes(tail[c3:e3], "big") for k3, c3, e3 in elements(tail, c2, e2) if k3 == 0xF1)
            self.cues.append((t, seg + pos))
        self.cues.sort()

    def clip(self, t, seconds):
        """Fetch the clusters that hold t..t+seconds in one request -> the first moment inside them at or after t."""
        a = max((q for q in self.cues if q[0] <= t), default=self.cues[0]); b = min((q for q in self.cues if q[0] > t + seconds + 1), default=(0, self.size)); x, _ = get(self.url, a[1], b[1])
        with open(self.f, "r+b") as h: h.seek(a[1]); h.write(x)


def check(f):
    """Frames that really decode, at the right size, and that are a moving picture. Raises if not."""
    r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries", "stream=width,height,nb_read_frames", "-of", "json", str(f)], capture_output=True, text=True)
    s = (json.loads(r.stdout or "{}").get("streams") or [{}])[0]; got = (s.get("width"), s.get("height"), int(s.get("nb_read_frames") or 0))
    if got != (1280, 704, SECONDS * 24): raise IOError(f"{f.name}: got {got}, wanted (1280, 704, {SECONDS * 24})")


def cut(name, remote, t):
    f = OUT / f"{name}_{int(t):05d}.mp4"
    if f.exists():
        try: check(f); return f.name
        except IOError: f.unlink()
    remote = remote(); remote.clip(t, SECONDS); tmp = f.with_suffix(".tmp.mp4")
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", str(remote.f), "-an", "-vf", "fps=24,scale=1280:720:force_original_aspect_ratio=increase:flags=lanczos,crop=1280:704",
                        "-frames:v", str(SECONDS * 24), "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(tmp)], check=True, timeout=300)
        check(tmp); tmp.rename(f)                              # it only gets its name once every frame has been decoded
    finally: tmp.unlink(missing_ok=True)
    return f.name


if __name__ == "__main__":
    VOTE = sys.argv[1:] == ["vote"]; draw = random.Random(20261223)
    if VOTE: OUT, SECONDS, PER = OUT / "vote", 10, 3
    OUT.mkdir(parents=True, exist_ok=True); src, clips = {}, []
    for k, title in SOURCES.items():
        with tempfile.TemporaryDirectory() as d:
            try:
                src[k] = info(title); have = []; remote = lambda: have[0] if have else have.append(Remote(src[k]["url"], d)) or have[0]
                for i in range(PER):
                    t = src[k]["seconds"] * (draw.uniform(.05 + .3 * i, .05 + .3 * i + .27) if VOTE else 0.08 + 0.84 * i / (PER - 1))
                    try: clips.append(dict(file=cut(k, remote, t), source=k, start=round(t, 1))); print(clips[-1]["file"], "ok", flush=True)
                    except (IOError, subprocess.SubprocessError, RuntimeError) as e: print("failed", k, round(t), type(e).__name__, e, flush=True)
            except Exception as e: print("failed", k, type(e).__name__, e, flush=True)
        (OUT / "manifest.json").write_text(json.dumps(dict(sources=src, clips=clips), indent=1, ensure_ascii=False))      # only clips that passed check()
    print(len(clips), "clips"); sys.exit(0 if len(clips) >= PER * len(SOURCES) * .75 else 1)
