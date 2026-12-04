"""rt: real-time loops and the video pipeline."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from apsi import rt  # noqa: E402


class Frames(unittest.TestCase):
    def test_gray_matches_bt601(self):
        rng = np.random.default_rng(0)
        a = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        ref = a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114
        self.assertLessEqual(np.abs(rt.gray(a).astype(float) - ref).max(), 1.0)
        saved, rt._cv = rt._cv, None                         # the NumPy path gives the same image
        try:
            self.assertLessEqual(np.abs(rt.gray(a).astype(float) - ref).max(), 1.0)
        finally:
            rt._cv = saved

    def test_motion_finds_the_moving_block(self):
        a = np.zeros((480, 640), np.uint8)
        b = a.copy()
        b[100:140, 200:260] = 200
        for step in (1, 2):
            m = rt.motion(a, b, 25, step=step)
            self.assertTrue(m.moved)
            self.assertAlmostEqual(m.cx, 229.5, delta=1.0)
            self.assertAlmostEqual(m.cy, 119.5, delta=1.0)
            self.assertEqual(m.box[:2], [200, 100])
        self.assertFalse(rt.motion(a, a).moved)

    def test_box_blur_and_resize(self):
        img = np.arange(100, dtype=np.float32).reshape(10, 10)
        self.assertEqual(rt.resize(img, 5, 5).shape, (5, 5))
        self.assertEqual(rt.downsample(img, 2).shape, (5, 5))
        self.assertAlmostEqual(float(rt.box_blur(img, 1)[5, 5]), 55.0, places=3)


class Pipeline(unittest.TestCase):
    def test_video_keeps_up_and_reports(self):
        seen = []

        def process(frame, info):
            seen.append(rt.motion(info.prev_gray, info.gray).moved)
        r = rt.video(rt.synthetic(640, 480, fps=240), process, fps=120, seconds=1.0)
        # 120 fps target on a 240 fps source (shared macOS CI machines are slower: half the target there)
        self.assertGreater(r.fps, 100 if not sys.platform == "darwin" else 30)   # macOS runners: shared, slower CPUs
        self.assertEqual(r.errors, 0)
        self.assertLess(r.latency_p50_ms, 8.4)
        self.assertTrue(any(seen))

    def test_errors_are_isolated(self):
        n = [0]

        def bad(frame, info):
            n[0] += 1
            if n[0] % 5 == 0:
                raise ValueError("one bad frame")
        r = rt.video(rt.synthetic(320, 240, fps=0), bad, frames=40, warmup=0)
        self.assertGreater(r.errors, 0)
        self.assertGreaterEqual(r.frames, 39)

    def test_loop_rate(self):
        # the best of three runs: a shared CI machine can pause any one of them
        runs = [rt.loop(1000, lambda k, t: None, seconds=0.3) for _ in range(3)]
        self.assertGreater(max(st.hz for st in runs), 900)
        self.assertLess(min(st.jitter_p50_us for st in runs), 200)


class Sizes(unittest.TestCase):
    def test_named_and_custom_sizes(self):
        from apsi import rt
        self.assertEqual(rt.size("fhd"), (1920, 1080))
        self.assertEqual(rt.size("1600x900"), (1600, 900))
        self.assertEqual(rt.size("4K"), (3840, 2160))
        self.assertEqual(rt.size((800, 600)), (800, 600))
        self.assertEqual(rt.size(1366, 768), (1366, 768))
        with self.assertRaises(ValueError):
            rt.size("huge")
        for name in ("vga", "svga", "hd", "wxga", "hd+", "fhd", "qhd", "4k"):
            src = rt.synthetic(name, fps=0)
            self.assertEqual((src.width, src.height), rt.SIZES[name])
            self.assertEqual(src.read().shape[:2], (src.height, src.width))


class Detection(unittest.TestCase):
    def test_gray_bands_match_whole_frame(self):
        rng = np.random.default_rng(1)
        a = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
        saved, rt._cv = rt._cv, None
        try:
            g = rt.gray(a)                                    # banded, on several threads
            ref = (a[..., 0].astype(np.uint32) * 77 + a[..., 1].astype(np.uint32) * 150
                   + a[..., 2].astype(np.uint32) * 29 + 128) >> 8
            self.assertTrue(np.array_equal(g, ref.astype(np.uint8)))
        finally:
            rt._cv = saved

    def test_blobs_are_separate_and_tight(self):
        m = np.zeros((480, 640), bool)
        m[40:80, 50:90] = True
        m[300:420, 400:600] = True
        b = rt.blobs(m)
        self.assertEqual(len(b), 2)
        self.assertEqual(b[0].box, [400, 300, 599, 419])
        self.assertEqual(b[1].box, [50, 40, 89, 79])
        self.assertAlmostEqual(b[1].cx, 69.5)
        self.assertEqual(rt.blobs(np.zeros((480, 640), bool)), [])

    def test_background_ignores_lighting_and_finds_the_object(self):
        rng = np.random.default_rng(2)
        base = rng.integers(60, 120, (240, 320, 3)).astype(np.uint8)
        bg = rt.background(warmup=5)
        for _ in range(12):
            r = bg.update(base)
        self.assertFalse(r.moving)
        brighter = np.clip(base.astype(int) + 30, 0, 255).astype(np.uint8)
        r = bg.update(brighter)                                # a lamp switched on: not motion
        self.assertFalse(r.moving)
        self.assertAlmostEqual(r.light, 30, delta=2)
        f = brighter.copy()
        f[100:140, 150:200] = 255
        r = bg.update(f)
        self.assertTrue(r.moving)
        self.assertEqual(len(r.objects), 1)
        x0, y0, x1, y1 = r.objects[0].box
        self.assertTrue(abs(x0 - 150) <= 2 and abs(y0 - 100) <= 2 and abs(x1 - 199) <= 2 and abs(y1 - 139) <= 2)

    def test_people_side_by_side_are_two(self):
        m = np.zeros((240, 320), bool)
        m[100:180, 100:132] = True                  # two people shoulder to shoulder: one wide group
        m[102:180, 133:163] = True
        self.assertEqual(len(rt.blobs(m, split=False)), 1)
        self.assertEqual(len(rt.blobs(m, aspect=0.4)), 2)
        v = m.copy()
        v[100:140, 128:136] = False                 # a narrow place between them: split without an aspect
        b = rt.blobs(v)
        self.assertEqual(len(b), 2)

    def test_parts_of_one_body_stay_one(self):
        m = np.zeros((240, 320), bool)
        m[60:80, 150:166] = True                    # a head
        m[84:160, 144:172] = True                   # the body, the neck lost in the mask
        self.assertEqual(len(rt.blobs(m, cell=4)), 1)
        self.assertEqual(len(rt.blobs(m, cell=4, join=0)), 2)

    def test_shadow_and_local_light_are_not_objects(self):
        rng = np.random.default_rng(3)
        base = rng.integers(60, 120, (240, 320, 3)).astype(np.float32)
        bg = rt.background(warmup=5)
        for _ in range(10):
            r = bg.update(base)
        f = base.copy()
        f[150:200, 50:150] *= 0.65                  # a shadow
        f[:, 200:] += 40                            # a lamp on the right
        r = bg.update(f)
        self.assertEqual(r.objects, [])
        self.assertFalse(r.relearned)
        f[60:100, 230:260] = 250                    # a real thing in the lit part
        r = bg.update(f)
        self.assertEqual(len(r.objects), 1)
        r = bg.update(base * 0.4)                   # the lights dim: every pixel scaled, nothing moved
        self.assertEqual(r.objects, [])
        moved = rng.integers(0, 256, (240, 320, 3)).astype(np.float32)
        r = bg.update(moved)                        # the camera moved: learned again, not one giant object
        self.assertTrue(r.relearned)
        self.assertEqual(r.objects, [])

    def test_tracker_keeps_hidden_track(self):
        tr = rt.tracker(min_hits=2, max_missed=2)
        for k in range(5):
            out = tr.update([[10 + 5 * k, 50], [100 - 5 * k, 50]])
        ids = sorted(t.id for t in out)
        big = rt._record(box=[40, 30, 80, 70], cx=60, cy=50)
        for k in range(5):                          # one walks behind the other: only one thing is seen
            out = tr.update([big])
        self.assertTrue(any(t.occluded for t in out))
        for k in range(3):
            out = tr.update([[70 + 5 * k, 50], [40 - 5 * k, 50]])
        self.assertEqual(sorted(t.id for t in out), ids)

    def test_tracker_keeps_ids_and_velocity(self):
        tr = rt.tracker(min_hits=2)
        out = []
        for k in range(10):
            out = tr.update([[10 + 5 * k, 50], [300 - 4 * k, 200]])
        self.assertEqual(sorted(t.id for t in out), [1, 2])
        a = [t for t in out if t.id == 1][0]
        self.assertAlmostEqual(a.vx, 5, delta=0.3)
        out = tr.update([[300 - 40, 200]])                     # one hidden for a frame: it is predicted, kept
        self.assertEqual(sorted(t.id for t in out), [1, 2])
        self.assertEqual([t.missed for t in out if t.id == 1], [1])

    def test_video_tracks_the_synthetic_square(self):
        bg, tr, seen = rt.background(), rt.tracker(), []

        def proc(frame, info):
            tracks = tr.update(bg.update(frame).objects)
            if tracks:
                seen.append(tracks)
        rep = rt.video(rt.synthetic("hd", fps=0), proc, frames=100)
        self.assertEqual(rep.dropped, 0)                       # uncapped: every frame made is processed
        self.assertGreater(len(seen), 80)
        last = seen[-1]
        self.assertEqual(len(last), 1)                         # the ghost of where it stood while learning is gone
        self.assertAlmostEqual(abs(last[0].vx), 7, delta=0.15) # the square moves 7 pixels per frame
        self.assertEqual(last[0].box[3] - last[0].box[1] + 1, 120)
        self.assertLess(last[0].error, 2.0)

    def test_3d(self):
        K = rt.intrinsics(640, 480, fov=90)
        self.assertAlmostEqual(K[0, 0], 320.0)
        p = rt.locate(400, 300, 2.0, K)
        uv = rt.project([p], K)
        self.assertAlmostEqual(uv[0, 0], 400)
        self.assertAlmostEqual(uv[0, 1], 300)
        self.assertTrue(np.isnan(rt.project([[0, 0, -1.0]], K)).all())
        d = np.full((48, 64), 2.5, np.float32)
        d[0, :] = 0
        pts = rt.backproject(d, rt.intrinsics(64, 48))
        self.assertEqual(pts.shape, (47 * 64, 3))
        back = rt.project(pts, rt.intrinsics(64, 48))
        self.assertLess(np.abs(back[:, 1] - np.repeat(np.arange(1, 48), 64)).max(), 1e-3)
        R = rt.rotation(yaw=30, pitch=-10, roll=5)
        self.assertTrue(np.allclose(R @ R.T, np.eye(3)))
        self.assertAlmostEqual(float(rt.stereo_depth([[7.0]], 700, 0.1)[0, 0]), 10.0, places=5)


if __name__ == "__main__":
    unittest.main()
