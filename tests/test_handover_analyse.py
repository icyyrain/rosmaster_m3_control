import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy

from pc_client.handover import analyse_capture as analyse
from pc_client.handover import capture

reach_candy = analyse.reach_candy

TABLE_MM = 500
HAND_MM = 400          # 100 mm above the table for a camera looking straight down


def write_session(root, name, meta, frames, images=None, depths=None):
    folder = Path(root) / name
    (folder / 'colour').mkdir(parents=True)
    (folder / 'depth').mkdir()
    for path, image in (images or {}).items():
        cv2.imwrite(str(folder / path), image)
    for path, depth in (depths or {}).items():
        cv2.imwrite(str(folder / path), depth)
    (folder / 'session.json').write_text(json.dumps(meta), encoding='utf-8')
    (folder / 'frames.jsonl').write_text(
        ''.join(json.dumps(frame) + '\n' for frame in frames), encoding='utf-8')
    return folder


def hand_depth(u, v=150, width=60, height=80):
    depth = numpy.full((360, 640), TABLE_MM, numpy.uint16)
    depth[v:v + height, u:u + width] = HAND_MM
    return depth


def sample(label, a, b, candy=None):
    return {'label': label, 'candy': candy, 'a': a, 'b': b, 'projection': analyse.project(a, b)}


class ColourTests(unittest.TestCase):
    def test_projection_matches_the_detector(self):
        image = numpy.full((20, 20, 3), (60, 70, 190), numpy.uint8)
        _, a, b = capture.chroma_at(image, 10, 10)
        _, projection = reach_candy.chroma_mask(image, 'red-sat')
        self.assertAlmostEqual(analyse.project(a, b)['red-sat'], float(projection[10, 10]), delta=1.0)

    def test_marks_are_rescored_from_the_saved_image(self):
        image = numpy.full((40, 40, 3), (40, 40, 200), numpy.uint8)
        frame = {'index': 0, 'kind': 'snapshot', 'colour': 'colour/000000.jpg',
                 'marks': [{'label': 'candy', 'x': 20, 'y': 20, 'L': 1.0, 'a': 99.0, 'b': 99.0}]}
        with tempfile.TemporaryDirectory() as root:
            write_session(root, 's1', {'scene': 'candy-only', 'candy': 'red-round'}, [frame],
                          images={'colour/000000.jpg': image})
            samples = analyse.colour_samples(analyse.load_sessions(root))
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]['candy'], 'red-round')
        self.assertLess(abs(samples[0]['a'] - 99.0), 99.0)
        self.assertGreater(samples[0]['projection']['red'], analyse.THRESHOLD)

    def test_stored_chroma_is_used_when_the_image_is_gone(self):
        frame = {'index': 0, 'kind': 'snapshot', 'colour': 'colour/missing.jpg',
                 'marks': [{'label': 'skin', 'x': 5, 'y': 5, 'L': 150.0, 'a': 15.0, 'b': 20.0}]}
        with tempfile.TemporaryDirectory() as root:
            write_session(root, 's1', {'scene': 'palm-up', 'subject': 'p01'}, [frame])
            samples = analyse.colour_samples(analyse.load_sessions(root))
        self.assertEqual((samples[0]['a'], samples[0]['b']), (15.0, 20.0))
        self.assertEqual(samples[0]['subject'], 'p01')

    def test_report_separates_a_blue_candy_but_not_red_on_the_red_axis(self):
        samples = [sample('skin', 15.0 + d, 20.0) for d in (-2, 0, 2)]
        samples += [sample('candy', 20.0, -50.0, 'blue-round') for _ in range(3)]
        samples += [sample('candy', 40.0, 20.0, 'red-round') for _ in range(3)]
        report = analyse.colour_report(samples)
        self.assertFalse(report['directions']['red']['candies']['red-round']['suits'])
        self.assertLess(report['directions']['red']['skin_margin'], analyse.GOOD_MARGIN)
        self.assertEqual(report['candies']['blue-round']['best_direction'], 'blue')
        self.assertTrue(report['candies']['blue-round']['suits'])
        text = analyse.format_colour_report(report)
        self.assertIn('blue-round', text)
        self.assertIn('usable', text)

    def test_report_without_skin_says_so(self):
        report = analyse.colour_report([sample('candy', 40.0, 20.0, 'red-round')])
        self.assertIsNone(report['candies']['red-round']['best_direction'])
        self.assertIn('no skin marks', analyse.format_colour_report(report))


class DriftTests(unittest.TestCase):
    def test_locator_follows_a_raised_box(self):
        plane = analyse.table_plane.fit_plane(hand_depth(200), numpy.random.default_rng(0))
        self.assertIsNotNone(plane)
        first = analyse.locate_hand(hand_depth(200), plane)
        second = analyse.locate_hand(hand_depth(236), plane)
        expected_mm = 36 * HAND_MM / analyse.table_plane.FX_DEPTH
        self.assertAlmostEqual(second[0] - first[0], expected_mm, delta=2.0)
        self.assertAlmostEqual(second[1], first[1], delta=1.0)

    def test_locator_ignores_an_empty_table(self):
        depth = numpy.full((360, 640), TABLE_MM, numpy.uint16)
        plane = analyse.table_plane.fit_plane(depth, numpy.random.default_rng(0))
        self.assertIsNone(analyse.locate_hand(depth, plane))

    def test_still_hand_has_no_drift(self):
        times = numpy.arange(0, 3.0, 0.1)
        stats = analyse.drift_stats(times, [[1.0, 2.0, 3.0]] * len(times))
        self.assertAlmostEqual(stats['spread_max_mm'], 0.0)
        self.assertAlmostEqual(stats['window_move_mm']['1.0']['max'], 0.0)

    def test_steady_motion_gives_matching_speed_and_window_moves(self):
        times = numpy.arange(0, 4.0, 0.1)
        points = [[10.0 * t, 0.0, 0.0] for t in times]
        stats = analyse.drift_stats(times, points)
        self.assertAlmostEqual(stats['speed_p50_mm_s'], 10.0, delta=0.01)
        self.assertAlmostEqual(stats['window_move_mm']['1.0']['p95'], 10.0, delta=0.6)
        self.assertAlmostEqual(stats['window_move_mm']['2.0']['p95'], 20.0, delta=0.6)

    def test_clip_is_tracked_once_per_depth_frame(self):
        frames, depths = [], {}
        for i in range(12):
            name = 'depth/{:06d}.png'.format(i // 2)         # two colour frames per depth frame
            depths[name] = hand_depth(200 + 3 * (i // 2))
            frames.append({'index': i, 'kind': 'clip', 'clip': 0, 'colour': 'colour/x.jpg',
                           'depth': name, 'colour_stamp': 100.0 + i / 15.0,
                           'depth_stamp': 100.0 + (i // 2) / 10.0, 'marks': []})
        with tempfile.TemporaryDirectory() as root:
            write_session(root, 's1', {'scene': 'hover-drift', 'subject': 'p02'}, frames,
                          depths=depths)
            tracks = analyse.clip_tracks(analyse.load_sessions(root), numpy.random.default_rng(0))
        self.assertEqual(len(tracks), 1)
        track = tracks[('s1', 0)]
        self.assertEqual(len(track['times']), 6)
        report = analyse.drift_report(tracks)
        stats = report['clips']['s1#0']
        self.assertEqual(stats['subject'], 'p02')
        self.assertGreater(stats['spread_max_mm'], 5.0)
        self.assertIn('hover drift', analyse.format_drift_report(report).lower())


class CommandLineTests(unittest.TestCase):
    def test_runs_on_an_empty_folder(self):
        with tempfile.TemporaryDirectory() as root:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = analyse.main(['--root', root, '--json', str(Path(root) / 'r.json')])
            self.assertEqual(code, 0)
            self.assertTrue((Path(root) / 'r.json').exists())
        self.assertIn('0 sessions', out.getvalue())


if __name__ == '__main__':
    unittest.main()
