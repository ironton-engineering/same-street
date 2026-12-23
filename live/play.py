"""Walk around in a stored street. Every frame on screen comes from the video model.

W A S D to walk, mouse or arrow keys to look, Esc to quit. Walls stop you (Neon's collision); people walk past (live/actors.py) and are never
stored. mode=draw (default): every pixel is drawn from noise and memory is only a guide. mode=keep: the older way, starting from memory's own
pixels, tears included. Options: street=folder chunk=2 people=9 test=1 (scripted keys, no window) secs=N. Speed and delay of every frame go to live/out/play_N.jsonl
"""
import os, sys, threading, time
from collections import deque
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "live/vendor")]
G = dict(a.split("=") for a in sys.argv[1:]); TEST = G.get("test") == "1"
if TEST: os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, pygame, torch
from live.actors import avenue
from live.gpu import gpu_lock
from live.render import LiveRenderer
from neural.memory import Memory, fill_holes, look_pose
from world.emergent import EmergentWorld
from world.telemetry import TelemetryLogger
FPS, WALK, TURN, MOUSE, REACH = 24, 1.4, 60.0, 0.12, 4.0    # frames/s, m/s, deg/s, deg/pixel, m from the painted spot
street = Path(G.get("street", ROOT / "live/out/streets/day")); n = int(G.get("chunk", 2)); draw = G.get("mode", "draw") == "draw"
crowd = int(G.get("people", 9 if street.resolve() == ROOT / "live/out/streets/day" else 0))          # their paths are drawn for that street only
R = LiveRenderer(chunk=n, window={1: 9, 2: 8, 3: 9}[n], sink={1: 3, 2: 2, 3: 3}[n], start=[1000.0, 625.0] if draw else 400.0)


class Player:
    def __init__(self, mem):
        """Starts where the first picture was taken. Walls and floor come from the depth in `mem`."""
        self.w = EmergentWorld.from_spec(ROOT / "specs/coral_mile", device="cpu", memory=mem); self.w.hydrate_from_memory(snap_player_to_first=True)
        self.w.WALK_SPEED, self.w.MAX_PITCH = WALK, np.radians(25); self.p = self.w.player; self.spots = np.stack([np.asarray(f.c2w.cpu())[:2, 3] for f in mem.frames]); self.z = self.p.pos[2]
        self.keys, self.mouse, self.lock = (0, 0, 0, 0), [0.0, 0.0], threading.Lock()

    def ahead(self, frames, extra=0):
        """Poses for the next frames if the keys stay as they are; `extra` more are only looked at, not walked."""
        with self.lock: (f, s, t, u), (mx, my) = self.keys, self.mouse; self.mouse = [0.0, 0.0]
        out, p, turn, look = [], self.p, np.radians(TURN / FPS), np.radians(MOUSE) / frames
        for i in range(frames + extra):
            if i == frames: keep = list(p.pos), p.yaw, p.pitch, p.sim_time, self.z
            was, mouse = list(p.pos), i < frames
            self.w.step(dict(forward=f, right=s, yaw_delta=-t * turn - mx * look * mouse, pitch_delta=u * turn - my * look * mouse), 1 / FPS)
            far = lambda q: np.hypot(*(self.spots - q[:2]).T).min()
            if far(p.pos) > max(REACH, far(was)): p.pos = was               # stay where the street has been painted
            self.z += (p.pos[2] - self.z) * .12                                # the stored floor is bumpy: ease the eye over it
            out.append(look_pose((p.pos[0], p.pos[1], self.z + p.eye_height), np.degrees(p.yaw), np.degrees(p.pitch)))
        if extra: p.pos, p.yaw, p.pitch, p.sim_time, self.z = keep
        return out


frames, quit_, log = deque(), threading.Event(), {"make": [], "late": 0, "delay": []}
def see(mem, K, folk, poses, t, h=704, w=1280):
    """Memory's picture for each (frame number, pose) with the people drawn over it, and which pixels are people."""
    pic, who = [], []; k = torch.as_tensor(K).clone().float(); k[0] *= w / 1280; k[1] *= h / 704
    for i, c in poses:
        r = mem.render(c, k, h, w); f = fill_holes(r["rgb"], r["known"], r["depth"]); m = None
        if folk: f, m = folk.over(f, r["depth"], c, k, t + i / FPS)
        pic.append(f); who.append(m)
    return torch.stack(pic).clamp(0, 1), torch.stack(who) if folk else None


def make(mem, K, folk, poses, t, m, first):
    """The next m finished frames. `poses` holds 3 more than that in keep mode: the small encoder looks that far ahead."""
    at = list(enumerate(poses))
    if draw: return R.draw(see(mem, K, folk, at[0::4] if first else at[3::4], t, 480, 832)[0], see(mem, K, folk, at[:1], t)[0][0] if first else None)
    pic, who = see(mem, K, folk, at, t); return R.chunk(pic[:m], pic[m:], masks=[(who[:m], .83333)] if folk else None)


def work(mem, K, me, folk):
    cost, first, t0 = 0.25, True, 0.0
    while not quit_.is_set():
        if len(frames) / FPS > cost + 0.03: time.sleep(0.002); continue            # look at the keys as late as we can afford
        t = time.perf_counter(); m = 4 * n - (3 if first else 0)
        o = make(mem, K, folk, me.ahead(m, 0 if draw else 3), t0, m, first).cpu().numpy(); first = False; t0 += m / FPS
        frames.extend((f, t) for f in o); dt = time.perf_counter() - t; cost = max(dt, 0.9 * cost + 0.1 * dt); log["make"].append(dt / m)


with gpu_lock():
    scene = (street / "scene.txt").read_text()
    if crowd: scene = scene.replace("The street is quiet and empty.", "").strip() + " People in summer clothes walk along the pavements and cross the road. Unedited documentary video, first-person walking view."
    R.set_prompt(scene); R.to_gpu(); mem = Memory.load(street / "mem"); K = mem.frames[0].K; folk = avenue(crowd) if crowd else None; me = Player(mem)
    print("warming up", flush=True)
    for k in range(2):
        R.begin()
        for i in range(R.window // n + 3):
            m = 4 * n - (3 if i == 0 else 0); make(mem, K, folk, [me.w.camera_pose()] * (m if draw else m + 3), 0.0, m, i == 0)
    R.begin(); torch.cuda.reset_peak_memory_stats()
    pygame.init(); win = pygame.display.set_mode((1280, 704), 0 if TEST else pygame.SCALED | pygame.RESIZABLE); pygame.display.set_caption("Same Street")
    if not TEST: pygame.event.set_grab(True); pygame.mouse.set_visible(False); pygame.mouse.get_rel()
    font = pygame.font.Font(None, 24); th = threading.Thread(target=work, args=(mem, K, me, folk), daemon=True); th.start()
    while len(frames) < 4 * n: time.sleep(0.005)
    nxt = t0 = time.perf_counter(); shown, pending, shots = 0, None, []; tel = TelemetryLogger(ROOT / f"live/out/play_{n}.jsonl", build_tag=f"live_chunk{n}")
    while not quit_.is_set():
        now = time.perf_counter(); el = now - t0
        if el > float(G.get("secs", 40 if TEST else 1e9)): quit_.set()
        for e in pygame.event.get():
            if e.type == pygame.QUIT or e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE: quit_.set()
        if TEST: keys = [(0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 0), (0, 0, -1, 0), (-1, 0, 0, 0), (0, 1, 0, 0)][int(el / 1.37) % 7]
        else:
            k = pygame.key.get_pressed(); keys = (k[pygame.K_w] - k[pygame.K_s], k[pygame.K_d] - k[pygame.K_a], k[pygame.K_RIGHT] - k[pygame.K_LEFT], k[pygame.K_UP] - k[pygame.K_DOWN])
            dx, dy = pygame.mouse.get_rel()
            with me.lock: me.mouse[0] += dx; me.mouse[1] += dy
        if keys != me.keys: pending = pending or now
        with me.lock: me.keys = keys
        if now < nxt: time.sleep(min(0.002, nxt - now)); continue
        if not frames: log["late"] += 1; nxt = now + 0.004; continue
        f, asked = frames.popleft(); nxt = max(nxt + 1 / FPS, now)
        if pending and asked >= pending: log["delay"].append(time.perf_counter() - pending); pending = None
        win.blit(pygame.image.frombuffer(f.tobytes(), (1280, 704), "RGB"), (0, 0)); shown += 1
        d = log["delay"][-8:]; win.blit(font.render(f"{shown / max(el, 1e-6):.1f} frames/s   key to screen {np.mean(d) * 1000 if d else 0:.0f} ms", True, (255, 255, 255), (0, 0, 0)), (8, 8)); pygame.display.flip()
        tel.log_frame(704, 1280, (time.perf_counter() - asked) * 1000)            # age of the keys this frame was drawn from
        if TEST and shown % 60 == 0: shots.append(f[::2, ::2])
    th.join(5); tel.close(); el = time.perf_counter() - t0; d = np.array(log["delay"] or [0]) * 1000
    print(f"chunk {n}: {shown / el:.1f} frames/s on screen, renderer could do {1 / np.mean(log['make'][5:]):.1f}; key to screen mean {d.mean():.0f} ms, worst {d.max():.0f} ({len(d)} presses); ran dry {log['late']} times; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    if shots:
        from PIL import Image
        q = len(shots) // 4 * 4; Image.fromarray(np.vstack([np.hstack(shots[i:i + 4]) for i in range(0, q, 4)])).save(ROOT / f"live/out/play_{n}_{'draw' if draw else 'keep'}.jpg", quality=88)
