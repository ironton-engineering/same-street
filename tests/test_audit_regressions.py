"""CPU regressions for interaction, saved games, return scoring and timing."""
from pathlib import Path
import json
import cv2
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from neural.memory import Memory
from world import EmergentWorld, P2Verifier
from world.affordances import Affordance
from world.telemetry import TelemetryLogger


SPEC = Path(__file__).resolve().parents[1] / 'specs/coral_mile'


def world():
    return EmergentWorld.from_spec(SPEC, device='cpu')


def portal(w, y, key, target, source=None, locked=False):
    door = Affordance(key, 'door', 'shop door', .9, [-.6, y-.2, 0], [.6, y+.2, 2],
                      [-.6, y, 0], [-.6, y, 2], [0, -1, 0], [0, y, 1], 0,
                      [.6, .2, 1], locked=locked, target_room=target, source_room=source)
    w.affordances.register_affordance(door)
    w.toggle_affordance(key, False)


class AuditTests(unittest.TestCase):
    def test_cannot_create_door_or_descend_by_interacting_with_wall(self):
        for action in ({}, {'interact': True}, {'interact': True, 'action_intent': 'open sewer hatch'}):
            w = world()
            z = np.full((180, 320), 1.2, dtype=np.float32)
            for _ in range(2):
                w.occupancy.ingest_depth_frame(z, w.camera_pose(), w.default_intrinsics(*z.shape),
                                               stride=1, carve_freespace=False)
            start = w.player.pos[1]
            tick = w.step(action, 1/24)
            self.assertIsNone(tick['triggered_affordance'])
            self.assertEqual(tick['zone_kind'], 'street')
            for _ in range(48):
                w.step({'forward': 1}, 1/24)
            self.assertAlmostEqual(w.player.pos[1] - start, .8, places=3)
            self.assertFalse(w.state)
            self.assertFalse(w.occupancy.edits)

    def test_video_needs_two_views_and_matching_state(self):
        w = world()
        z = np.full((180, 320), 1.2, dtype=np.float32)
        frame = SimpleNamespace(depth=z, own=np.ones_like(z), K=w.default_intrinsics(*z.shape),
                                c2w=w.camera_pose(), zone=1, state={})
        self.assertFalse(w.absorb(frame)['accepted'])
        self.assertFalse(w.absorb(frame)['accepted'])
        frame.c2w[0, 3] += 0.2
        frame.state = {'door:1': 'open'}
        self.assertFalse(w.absorb(frame)['accepted'])
        frame.state = {}
        frame.dynamic_mask = torch.ones(z.shape, dtype=torch.bool)
        self.assertFalse(w.absorb(frame)['accepted'])
        self.assertEqual(len(w.occupancy), 0)
        frame.dynamic_mask = None
        self.assertTrue(w.absorb(frame)['accepted'])
        self.assertGreater(len(w.occupancy), 0)
        self.assertTrue(w.step({'forward': 1}, 2)['collided'])

    def test_background_interior_door(self):
        w = world()
        w.player.room_id = 5
        w.player.pos = [4.5, -10.5, 0]
        w.film = SimpleNamespace(frames=[])
        det = {'box_xyxy': [120, 50, 200, 176], 'label': 'interior door', 'score': .88}
        w.affordances.detector = SimpleNamespace(detect=lambda rgb: [det])
        # The second detection is 1 m further away. It must not confirm the first.
        for x, depth in [(4.5, 3.), (4.7, 4.), (4.5, 4.)]:
            z = np.full((180, 320), depth, dtype=np.float32)
            c = w.camera_pose()
            c[0, 3] = x
            frame = SimpleNamespace(rgb=np.zeros((180, 320, 3), np.uint8), depth=z,
                                    own=np.ones_like(z), c2w=c, K=w.default_intrinsics(*z.shape),
                                    zone=5, state={})
            w.film.frames.append(frame)
            w.absorb(frame)
            w._door_job.result(timeout=3)
            self.assertFalse(w.state)  # background work never mutates gameplay
            w.step({}, 0)
        door, = w.affordances.items.values()
        self.assertEqual((door.source_room, door.target_room), (5, 6))
        self.assertFalse(door.locked)
        w._door_worker.shutdown()

    def test_locked_door(self):
        w = world()
        portal(w, -18.5, 'door:1', 5, locked=True)
        self.assertIsNone(w.step({'interact': True}, 0)['triggered_affordance'])
        with self.assertRaises(PermissionError):
            w.toggle_affordance('door:1', True)
        self.assertTrue(w.step({'forward': 1}, 2)['collided'])
        self.assertEqual(w.state, {'door:1': 'closed'})

    def test_nested_door_and_prediction(self):
        w = world()
        portal(w, -18.5, 'door:1', 5)
        portal(w, -16.5, 'door:2', 6, 5)
        w.film = Mock()
        w.step({'interact': True}, 0)
        w.film.invalidate.assert_called_once()
        w.film = None
        w.step_chunk(forward=1, frames=20, extra=6, dt=1/24, walk_speed=1.65)
        self.assertIsNone(w.player.room_id)
        w.step({'forward': 1}, .5)
        self.assertEqual(w.player.room_id, 5)
        self.assertNotIn(6, w.visible_zone_ids())
        w.step({'interact': True, 'forward': 1}, 1.1)
        self.assertEqual(w.player.room_id, 6)
        self.assertNotIn(1, w.visible_zone_ids())
        with TemporaryDirectory() as path:
            w.save(path)
            w = EmergentWorld.load(path, device='cpu')
        self.assertEqual(w.player.room_id, 6)
        w.step({'forward': -1}, 1.1)
        self.assertEqual(w.player.room_id, 5)
        w.step({'forward': -1}, 1.4)
        self.assertIsNone(w.player.room_id)
        self.assertNotIn(6, w.visible_zone_ids())
        self.assertEqual(w.state, {'door:1': 'open', 'door:2': 'open'})

    def test_legacy_invented_carve_is_not_restored(self):
        w = world()
        portal(w, -18.5, 'door:1', 5)
        w.toggle_affordance('door:1', True)
        with TemporaryDirectory() as path:
            w.save(path)
            p = Path(path) / 'emergent_state.json'
            data = json.loads(p.read_text())
            item = data['affordances']['items']['door:1']
            for key in ('locked', 'source_room', 'target_room'):
                del item[key]
            item.update(score=1.0, source_kf_id=-1, caption='Opened doorway')
            p.write_text(json.dumps(data))
            old = p.read_bytes()
            loaded = EmergentWorld.load(path, device='cpu')
            self.assertFalse(loaded.state)
            self.assertFalse(loaded.occupancy.edits)
            self.assertEqual(old, p.read_bytes())

    def test_old_keyframe_survives_failed_write(self):
        with TemporaryDirectory() as path:
            old = Path(path) / 'kf_00000.npz'
            np.savez(old, old=np.arange(5))
            t = torch.zeros(1)
            frame = SimpleNamespace(rgb=t, depth=t, own=t, c2w=t, K=t, prompt='', state={}, zone=None)
            with patch('numpy.savez_compressed', side_effect=OSError('disk full')), self.assertRaises(OSError):
                Memory.save(SimpleNamespace(frames=[frame]), path)
            with np.load(old) as data:
                np.testing.assert_array_equal(data['old'], np.arange(5))

    def test_world_save_failure_and_retry(self):
        w = world()
        with TemporaryDirectory() as parent:
            dest = Path(parent) / 'save'
            w.save(dest)
            start = w.player.pos.copy()
            w.step({'forward': 1}, 1)
            with patch.object(w.memory, 'save', side_effect=OSError('disk full')), self.assertRaises(OSError):
                w.save(dest)
            self.assertEqual(EmergentWorld.load(dest, device='cpu').player.pos, start)
            broken_film = Mock()
            broken_film.save.side_effect = OSError('disk full while writing film')
            with self.assertRaises(OSError):
                w.save(dest, film=broken_film)
            self.assertEqual(EmergentWorld.load(dest, device='cpu').player.pos, start)
            with patch.object(w.memory, 'save', return_value=None), self.assertRaises(OSError):
                w.save(dest)
            self.assertEqual(EmergentWorld.load(dest, device='cpu').player.pos, start)
            w.save(dest)
            self.assertEqual(EmergentWorld.load(dest, device='cpu').player.pos, w.player.pos)
            keep = dest / 'notes'
            keep.write_text('keep')
            with self.assertRaises(ValueError):
                w.save(dest)
            self.assertEqual(keep.read_text(), 'keep')

    def test_objects_require_fresh_spatial_evidence(self):
        v = P2Verifier(SPEC)
        im = np.zeros((400, 500, 3), np.uint8)
        im[::2] = 255
        changed = np.zeros_like(im)
        changed[:, ::2] = 255
        z, pose = np.full(im.shape[:2], 3.), np.eye(4)
        k = np.array([[250, 0, 250], [0, 250, 200], [0, 0, 1]])
        for i, oid in enumerate(v.catalog):
            x, y = (i % 5)*100+50, (i // 5)*100+50
            self.assertIsNotNone(v.record_first_visit(oid, im, z, [x-30, y-30, x+30, y+30], pose, k))
        self.assertEqual(len(v.evaluate_return(changed, z, pose, k)), 20)
        self.assertEqual(v.summary()['revisit_passed'], 0)
        v.evaluate_return(im, z, pose, k)
        self.assertTrue(v.summary()['p2_pass_all_20'])
        v.evaluate_return(im, z*np.nan, pose, k)
        self.assertEqual(v.summary()['revisit_evaluated'], 0)
        self.assertFalse(v.summary()['p2_pass_all_20'])
        z[50, 50] = np.nan
        v.evaluate_return(im, z, pose, k, visit_id='second')
        self.assertEqual(v.summary()['revisit_passed'], 19)
        z[50, 50] = 1.
        v.evaluate_return(im, z, pose, k, visit_id='third')
        self.assertFalse(v.summary()['p2_pass_all_20'])

    def test_changed_sign_and_fine_stripes(self):
        v = P2Verifier(SPEC)
        z, pose = np.full((160, 160), 3.), np.eye(4)
        k = np.array([[100, 0, 80], [0, 100, 80], [0, 0, 1]])
        im = np.zeros((160, 160, 3), np.uint8)
        for label in ('sign', 'stripes'):
            a, b = im.copy(), im.copy()
            if label == 'sign':
                for image, word in [(a, 'SHOP'), (b, 'STOP')]:
                    cv2.putText(image, word, (26, 94), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255,)*3, 3)
            else:
                a[::2] = 255
                b[:, ::2] = 255
            v = P2Verifier(SPEC)
            oid = next(iter(v.catalog))
            for image in (a, b):  # repeated registration may not replace the baseline
                v.record_first_visit(oid, image, z, [16, 16, 144, 144], pose, k)
            self.assertFalse(v.evaluate_return(b, z, pose, k)[oid]['passed'], label)

    def test_interval_and_input_timing(self):
        with TemporaryDirectory() as path:
            logger = TelemetryLogger(Path(path) / 'test.jsonl', device='cpu')
            self.assertIsNone(logger.log_frame(90, 160, None)['fps'])
            logger.log_frame(90, 160, 12, 10)
            logger.log_frame(90, 160, frame_time_ms=30, input_delays_ms=[20, 10])
            result = logger.close()
            self.assertEqual(result['fps_mean'], 50)
            self.assertEqual(result['input_events'], 3)
            self.assertEqual(result['input_delay_ms_mean'], 14)
            self.assertEqual(result['input_delay_ms_p95'], 20)


if __name__ == '__main__':
    unittest.main()
