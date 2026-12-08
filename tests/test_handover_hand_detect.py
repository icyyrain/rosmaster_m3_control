import importlib.util
import math
import unittest

import numpy

from pc_client.handover import hand_detect as hd


def hand_points(wrist, index_mcp, pinky_mcp):
    points = numpy.zeros((21, 2))
    points[hd.WRIST] = wrist
    points[hd.INDEX_MCP] = index_mcp
    points[hd.PINKY_MCP] = pinky_mcp
    points[hd.MIDDLE_MCP] = (numpy.add(index_mcp, pinky_mcp) * 0.5 * 2 + index_mcp) / 3.0
    points[hd.RING_MCP] = (numpy.add(index_mcp, pinky_mcp) * 0.5 * 2 + pinky_mcp) / 3.0
    return points


# A right hand seen palm-on, fingers up: index knuckle on the viewer's right.
RIGHT_PALM = hand_points((100, 200), (130, 100), (70, 110))


def rotate(points, degrees, centre=(100, 150)):
    angle = math.radians(degrees)
    rotation = numpy.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    return (points - centre) @ rotation.T + centre


def mirror(points):
    flipped = points.copy()
    flipped[:, 0] = 400 - flipped[:, 0]
    return flipped


class OrientationTests(unittest.TestCase):
    def test_right_palm_turns_negative_and_reads_palm_up(self):
        winding = hd.palm_winding(RIGHT_PALM)
        self.assertLess(winding, -hd.MIN_WINDING)
        self.assertEqual(hd.palm_orientation(winding, 'Right'), 'palm-up')
        self.assertEqual(hd.palm_orientation(winding, 'Left'), 'palm-down')

    def test_mirror_image_flips_the_answer(self):
        winding = hd.palm_winding(mirror(RIGHT_PALM))
        self.assertGreater(winding, hd.MIN_WINDING)
        self.assertEqual(hd.palm_orientation(winding, 'Left'), 'palm-up')

    def test_rotation_in_the_image_does_not_matter(self):
        for degrees in (45, 90, 180, 270):
            winding = hd.palm_winding(rotate(RIGHT_PALM, degrees))
            self.assertEqual(hd.palm_orientation(winding, 'Right'), 'palm-up', degrees)

    def test_mirrored_flag_swaps_the_labels(self):
        winding = hd.palm_winding(RIGHT_PALM)
        self.assertEqual(hd.palm_orientation(winding, 'Right', mirrored=True), 'palm-down')

    def test_edge_on_hand_is_unsure(self):
        edge = hand_points((100, 200), (130, 100), (128, 104))
        self.assertLess(abs(hd.palm_winding(edge)), hd.MIN_WINDING)
        self.assertEqual(hd.palm_orientation(hd.palm_winding(edge), 'Right'), 'unsure')
        self.assertEqual(hd.palm_orientation(-0.9, 'Unknown'), 'unsure')

    def test_palm_centre_is_the_mean_of_wrist_and_knuckles(self):
        centre = hd.palm_centre(RIGHT_PALM)
        expected = RIGHT_PALM[list(hd.PALM_POINTS)].mean(axis=0)
        numpy.testing.assert_allclose(centre, expected)


class PalmIn3dTests(unittest.TestCase):
    def test_height_above_a_table_seen_straight_down(self):
        depth = numpy.full((360, 640), 500, numpy.uint16)
        plane = hd.table_plane.fit_plane(depth, numpy.random.default_rng(0))
        depth[150:210, 290:360] = 400
        place = hd.palm_in_3d((hd.table_plane.CX_COLOUR, hd.table_plane.CY_COLOUR), depth, (720, 1280), plane)
        self.assertAlmostEqual(place['camera_mm'][2], 400.0)
        self.assertAlmostEqual(place['camera_mm'][0], 0.0, delta=3.0)
        self.assertAlmostEqual(place['height_mm'], 100.0, delta=1.0)

    def test_no_depth_gives_nothing(self):
        depth = numpy.zeros((360, 640), numpy.uint16)
        self.assertIsNone(hd.palm_in_3d((640, 360), depth, (720, 1280)))
        self.assertIsNone(hd.palm_in_3d((640, 360), None, (720, 1280)))


@unittest.skipUnless(importlib.util.find_spec('mediapipe') and hd.MODEL_PATH.exists(),
                     'needs mediapipe and models/hand_landmarker.task')
class DetectorSmokeTests(unittest.TestCase):
    def test_blank_frame_has_no_hands(self):
        with hd.HandDetector() as detector:
            self.assertEqual(detector.detect(numpy.full((360, 640, 3), 128, numpy.uint8)), [])


if __name__ == '__main__':
    unittest.main()
