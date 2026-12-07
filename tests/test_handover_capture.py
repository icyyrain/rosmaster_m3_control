import base64
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy

from pc_client.handover import capture


def stamp(seconds):
    sec = int(seconds)
    return {'sec': sec, 'nanosec': int(round((seconds - sec) * 1e9))}


def colour_message(seconds, bgr=None):
    bgr = numpy.full((36, 64, 3), (40, 40, 200), numpy.uint8) if bgr is None else bgr
    ok, jpeg = cv2.imencode('.jpg', bgr)
    assert ok
    return {'header': {'stamp': stamp(seconds), 'frame_id': 'colour'}, 'format': 'jpeg',
            'data': base64.b64encode(jpeg.tobytes()).decode('ascii')}


def depth_message(seconds, depth, pad=0):
    height, width = depth.shape
    rows = [depth[row].astype('<u2').tobytes() + b'\0' * pad for row in range(height)]
    return {'header': {'stamp': stamp(seconds), 'frame_id': 'depth'},
            'height': height, 'width': width, 'encoding': '16UC1', 'is_bigendian': 0,
            'step': width * 2 + pad, 'data': base64.b64encode(b''.join(rows)).decode('ascii')}


DEPTH = (numpy.arange(18 * 32, dtype=numpy.uint16).reshape(18, 32) * 7 + 300)


class FakeClock(object):
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


class FakeCamera(object):
    """Feeds a FrameBuffer colour at 30 Hz and depth at 10 Hz as fake time passes."""

    def __init__(self, buffer, clock):
        self.buffer, self.clock = buffer, clock
        self.next_colour = self.next_depth = clock.now

    def sleep(self, seconds):
        end = self.clock.now + seconds
        while min(self.next_colour, self.next_depth) <= end:
            if self.next_colour <= self.next_depth:
                self.clock.now = self.next_colour
                self.buffer.on_colour(colour_message(self.next_colour))
                self.next_colour += 1.0 / 30.0
            else:
                self.clock.now = self.next_depth
                self.buffer.on_depth(depth_message(self.next_depth, DEPTH))
                self.next_depth += 0.1
        self.clock.now = end


def quietly(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class HelperTests(unittest.TestCase):
    def test_a_zero_stamp_falls_back_to_the_arrival_time(self):
        self.assertEqual(capture.stamp_seconds({'header': {'stamp': stamp(0)}}, 12.5), 12.5)
        self.assertAlmostEqual(capture.stamp_seconds(colour_message(3.25), 9.0), 3.25)

    def test_depth_is_paired_by_stamp_within_the_tolerance(self):
        history = [(None, 0.0, 10.00), (None, 0.0, 10.10), (None, 0.0, 10.20)]
        entry, dt = capture.nearest(history, 10.13)
        self.assertEqual(entry[2], 10.10)
        self.assertAlmostEqual(dt, 30.0, places=6)
        entry, dt = capture.nearest(history, 10.45)
        self.assertIsNone(entry)
        self.assertAlmostEqual(dt, 250.0, places=6)
        self.assertEqual(capture.nearest([], 1.0), (None, None))

    def test_depth_decodes_through_row_padding(self):
        decoded = capture.decode_depth(depth_message(1.0, DEPTH, pad=6))
        numpy.testing.assert_array_equal(decoded, DEPTH)
        short = depth_message(1.0, DEPTH)
        short['data'] = short['data'][:40]
        self.assertIsNone(capture.decode_depth(short))

    def test_skin_like_chroma_passes_for_red_but_not_blue(self):
        lab = numpy.full((20, 20, 3), (170, 128 + 15, 128 + 20), numpy.uint8)
        bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        lightness, a, b = capture.chroma_at(bgr, 10, 10)
        self.assertAlmostEqual(a, 15.0, delta=2.5)
        self.assertAlmostEqual(b, 20.0, delta=2.5)
        values = dict(capture.projections(a, b))
        self.assertGreater(values['red-sat'], 20.0)
        self.assertGreater(values['red'], 12.0)
        self.assertLess(values['blue'], 0.0)
        self.assertLess(values['cyan'], -12.0)
        self.assertIsNone(capture.chroma_at(bgr, -50, 10))

    def test_depth_probe_scales_to_the_depth_image(self):
        self.assertEqual(capture.depth_at(DEPTH, (36, 64), 20, 10),
                         int(numpy.median(DEPTH[3:8, 8:13])))
        self.assertIsNone(capture.depth_at(numpy.zeros_like(DEPTH), (36, 64), 20, 10))

    def test_session_folder_name_is_safe(self):
        name = capture.session_dir_name(0, 'palm-up', 'p01')
        self.assertTrue(name.endswith('-palm-up-p01'))
        self.assertRegex(name, r'^[A-Za-z0-9._-]+$')


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name) / 'session'
        self.recorder = capture.Recorder(self.root, {'scene': 'palm-up'})

    def tearDown(self):
        self.recorder.frames.close()
        self.folder.cleanup()

    def test_keeps_the_cameras_jpeg_bytes_and_lossless_depth(self):
        colour = colour_message(5.0)
        depth = (depth_message(5.02, DEPTH), 5.03, 5.02)
        record = self.recorder.save((colour, 5.01, 5.0), depth, 20.0, 'snapshot',
                                    marks=[{'label': 'skin', 'x': 3, 'y': 4}])
        self.assertEqual((self.root / record['colour']).read_bytes(),
                         base64.b64decode(colour['data']))
        stored = cv2.imread(str(self.root / record['depth']), cv2.IMREAD_UNCHANGED)
        self.assertEqual(stored.dtype, numpy.uint16)
        numpy.testing.assert_array_equal(stored, DEPTH)
        line = json.loads((self.root / 'frames.jsonl').read_text(encoding='utf-8'))
        self.assertEqual(line['kind'], 'snapshot')
        self.assertEqual(line['marks'], [{'label': 'skin', 'x': 3, 'y': 4}])
        self.assertEqual(line['pair_dt_ms'], 20.0)
        self.recorder.close()
        meta = json.loads((self.root / 'session.json').read_text(encoding='utf-8'))
        self.assertEqual(meta['scene'], 'palm-up')
        self.assertEqual(meta['counts']['snapshots'], 1)
        self.assertIn('ended', meta)

    def test_a_depth_frame_is_written_once(self):
        depth = (depth_message(5.0, DEPTH), 5.0, 5.0)
        clip = self.recorder.start_clip()
        for offset in (0.0, 0.033, 0.066):
            self.recorder.save((colour_message(5.0 + offset), 5.0 + offset, 5.0 + offset),
                               depth, offset * 1000.0, 'clip', clip=clip)
        self.assertEqual(len(list((self.root / 'depth').iterdir())), 1)
        self.assertEqual(len(list((self.root / 'colour').iterdir())), 3)
        self.assertEqual(self.recorder.counts['clip_frames'], 3)
        self.assertEqual(self.recorder.clips[clip]['frames'], 3)

    def test_a_frame_without_close_depth_is_kept_colour_only(self):
        record = self.recorder.save((colour_message(5.0), 5.0, 5.0), None, 400.0, 'snapshot')
        self.assertIsNone(record['depth'])
        self.assertEqual(self.recorder.counts['without_depth'], 1)


class BufferAndHeadlessTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.buffer = capture.FrameBuffer(clock=self.clock)
        self.camera = FakeCamera(self.buffer, self.clock)
        self.folder = tempfile.TemporaryDirectory()
        self.recorder = capture.Recorder(Path(self.folder.name) / 's', {}, clock=self.clock)

    def tearDown(self):
        self.recorder.frames.close()
        self.folder.cleanup()

    def test_a_clip_queues_only_while_open_at_the_clip_rate(self):
        self.camera.sleep(0.5)
        self.assertFalse(self.buffer.clip_pending())
        self.buffer.start_clip(fps=15.0)
        self.camera.sleep(1.0)
        self.buffer.stop_clip()
        self.camera.sleep(0.5)
        taken = self.buffer.take_clip_frames(self.clock(), delay=0.0)
        self.assertTrue(14 <= len(taken) <= 16, len(taken))
        self.assertFalse(self.buffer.clip_pending())

    def test_recent_frames_wait_for_their_depth_partner(self):
        self.buffer.start_clip(fps=30.0)
        self.camera.sleep(0.1)
        old_enough = self.buffer.take_clip_frames(self.clock(), delay=0.15)
        self.assertEqual(old_enough, [])
        self.camera.sleep(0.2)
        self.assertGreater(len(self.buffer.take_clip_frames(self.clock(), delay=0.15)), 0)

    def test_headless_snapshot(self):
        self.camera.sleep(0.3)
        quietly(capture.run_headless, self.buffer, self.recorder, snapshot=True,
                clock=self.clock, sleep=self.camera.sleep)
        self.assertEqual(self.recorder.counts['snapshots'], 1)
        self.assertEqual(self.recorder.counts['without_depth'], 0)

    def test_headless_clip_pairs_every_frame_and_writes_depth_once(self):
        self.camera.sleep(0.3)
        quietly(capture.run_headless, self.buffer, self.recorder, clip_seconds=2.0,
                clip_fps=15.0, clock=self.clock, sleep=self.camera.sleep)
        frames = [json.loads(line) for line in
                  (self.recorder.path / 'frames.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertTrue(28 <= len(frames) <= 32, len(frames))
        self.assertTrue(all(frame['depth'] for frame in frames))
        self.assertTrue(all(frame['pair_dt_ms'] <= 50.0 + 1e-6 for frame in frames))
        self.assertLessEqual(self.recorder.counts['depth_frames'], 22)
        self.assertEqual(self.recorder.clips[0]['frames'], len(frames))
        self.assertAlmostEqual(self.recorder.clips[0]['seconds'], 2.0, delta=0.5)


class WindowTests(unittest.TestCase):
    """Drive run_window's key and mouse handling with OpenCV's GUI calls mocked."""

    def test_freeze_mark_snapshot_and_clip(self):
        from unittest import mock
        clock = FakeClock()
        buffer = capture.FrameBuffer(clock=clock)
        camera = FakeCamera(buffer, clock)
        camera.sleep(0.3)
        callbacks = {}
        # (key, mouse event to send before returning it)
        script = ([(-1, None)] * 5
                  + [(-1, ('move', 20, 12)), (ord('f'), None),
                     (-1, ('candy', 20, 12)), (-1, ('skin', 40, 20)), (ord(' '), None),
                     (ord('r'), None)]
                  + [(-1, None)] * 30
                  + [(ord('r'), None), (ord('q'), None)])
        steps = iter(script)
        events = {'move': capture.cv2.EVENT_MOUSEMOVE, 'candy': capture.cv2.EVENT_LBUTTONDOWN,
                  'skin': capture.cv2.EVENT_RBUTTONDOWN}

        def wait_key(delay):
            camera.sleep(1.0 / 30.0)
            key, mouse = next(steps)
            if mouse is not None:
                callbacks['mouse'](events[mouse[0]], mouse[1], mouse[2], 0, None)
            return key

        args = capture.parse_args(['--scene', 'hand-and-candy', '--subject', 'p01'])
        with tempfile.TemporaryDirectory() as folder:
            recorder = capture.Recorder(Path(folder) / 's', {})
            with mock.patch.object(capture.cv2, 'namedWindow'), \
                    mock.patch.object(capture.cv2, 'imshow'), \
                    mock.patch.object(capture.cv2, 'destroyAllWindows') as destroy, \
                    mock.patch.object(capture.cv2, 'getWindowProperty', return_value=1.0), \
                    mock.patch.object(capture.cv2, 'setMouseCallback',
                                      side_effect=lambda w, f: callbacks.update(mouse=f)), \
                    mock.patch.object(capture.cv2, 'waitKey', side_effect=wait_key):
                quietly(capture.run_window, buffer, recorder, args)
            recorder.frames.close()
            frames = [json.loads(line) for line in
                      (recorder.path / 'frames.jsonl').read_text(encoding='utf-8').splitlines()]
        snapshots = [frame for frame in frames if frame['kind'] == 'snapshot']
        self.assertEqual(len(snapshots), 1)
        self.assertEqual([mark['label'] for mark in snapshots[0]['marks']], ['candy', 'skin'])
        self.assertIn('a', snapshots[0]['marks'][0])
        self.assertIsNotNone(snapshots[0]['depth'])
        self.assertGreater(recorder.counts['clip_frames'], 5)
        self.assertEqual(recorder.counts['clips'], 1)
        destroy.assert_called_once_with()


class ArgumentTests(unittest.TestCase):
    def parse_fails(self, argv):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            capture.parse_args(argv)

    def test_subjects_are_anonymous_ids(self):
        self.assertEqual(capture.parse_args(['--scene', 'palm-up', '--subject', 'p01']).subject,
                         'p01')
        for name in ('Zhang San', '张三', 'alice'):
            self.parse_fails(['--scene', 'palm-up', '--subject', name])

    def test_headless_needs_something_to_do_and_window_mode_uses_keys(self):
        self.parse_fails(['--scene', 'palm-up', '--headless'])
        self.parse_fails(['--scene', 'palm-up', '--snapshot'])
        args = capture.parse_args(['--scene', 'hover-drift', '--headless', '--clip', '10'])
        self.assertEqual(args.clip, 10.0)

    def test_scene_is_required_and_from_the_list(self):
        self.parse_fails([])
        self.parse_fails(['--scene', 'beach'])


if __name__ == '__main__':
    unittest.main()
