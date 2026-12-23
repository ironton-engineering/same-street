"""Places nobody planned, painted while the player walks towards them.

When the way ahead leads out of what has been painted, the spot painter makes the next place from what memory shows of it (neural/spot.py),
beside the running game. The video model still draws every frame; a painted place only tells it what is there. Until it is ready, the
place is drawn from noise like any other new one."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

AHEAD, APART = 10.0, 5.5        # metres: how far ahead to paint (it takes 10 to 20 s beside the game), and how close a painted place makes another one pointless


class Beyond:
    def __init__(self, world, hint, lifter, painter, scene: str, K, say=print):
        from neural.imagine import Imaginer
        from neural.spot import Spots
        self.world, self.hint, self.scene, self.say = world, hint, scene, say
        self.spots = Spots(Imaginer(hint, K, 704, 1280, painter=painter, lifter=lifter), lambda *a: None)
        self.at = [tuple(q) for q in {f.spot: tuple(f.c2w[:2, 3].tolist()) for f in hint.frames if f.spot is not None}.values()]
        self.pool, self.job, self.made, self.error, self.was = ThreadPoolExecutor(1, thread_name_prefix="beyond"), None, [], None, None
        self.failed = 0
        hint.hot, world.film.hot = 84, 36                               # three places and the frames nearby: the painter needs the room

    @staticmethod
    def prompts(scene: str) -> list[str]:
        """What the painter has to have read before the game starts; its reader is too big to load during play."""
        from neural.pano import ENLARGE, TIDY
        from neural.spot import MEND
        return [MEND + scene, TIDY + scene, ENLARGE]

    def wanted(self, pos, yaw: float):
        """The place ahead that needs painting, or None."""
        p, u, f = np.asarray(pos[:2], float), np.array([np.cos(yaw), np.sin(yaw)]), self.world.field()
        free = 0.0
        while free < AHEAD:                                             # not into a wall we know
            x, y, hit = f.resolve_horizontal_collision(*(p + u * (free + .3)), pos[2])
            if hit:
                break
            free += .3
        q = p + u * min(AHEAD, max(0.0, free - 1.0))
        for q in (q, p):
            if min((np.hypot(*(q - s)) for s in self.at), default=99.0) > APART:
                return q
        return None

    def tend(self, player):
        """Once per chunk."""
        here = np.asarray(player.pos[:2], float)
        way, self.was = here - (here if self.was is None else self.was), here
        if self.job is not None and self.job.done():
            job, self.job = self.job, None
            if job.exception():                                         # a place that could not be painted is drawn from noise, as before
                self.error, self.failed = repr(job.exception()), self.failed + 1
                self.say(f"beyond: {self.error}")
            else:
                self.made.append(job.result())
                self.say(f"beyond: painted {self.made[-1]}")
        if self.job is None and self.failed < 3 and player.room_id is None and np.hypot(*way) > 0.2:
            q = self.wanted(player.pos, float(np.arctan2(way[1], way[0])))
            if q is not None:
                self.at.append(tuple(q))
                zone = self.world.router.route(room_id=None, pos_xyz=[*q, player.pos[2]], yaw=player.yaw)["zone_id"]
                self.job = self.pool.submit(self._paint, q, float(np.degrees(player.yaw)), zone, player.pos[2] + player.eye_height)

    def _paint(self, q, head, zone, eye):
        t, n = time.time(), len(self.hint.frames)
        torch.cuda.empty_cache()
        o = self.spots.along((*map(float, q), eye), head, self.scene, seeds=(len(self.at),), zone=zone)
        f = self.world.field(zone)
        for k in self.hint.frames[n:]:
            f.ingest_depth_frame(k.depth.float().cpu().numpy(), k.c2w.cpu().numpy(), k.K.cpu().numpy(), confidence=k.own.float().cpu().numpy(), stride=8, max_depth=14.0, min_confidence=.5, carve_freespace=False, allow=self.world.off_body)
        return dict(at=[round(float(v), 1) for v in q], spot=o["spot"], same=round(o["same"], 1), seconds=round(time.time() - t, 1))

    def close(self):
        self.pool.shutdown(wait=True)
