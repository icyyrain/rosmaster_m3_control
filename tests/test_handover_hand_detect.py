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


FLAT = numpy.zeros(21)


def rotate(points, degrees, centre=(100, 150)):
    angle = math.radians(degrees)
    rotation = numpy.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    return (points - centre) @ rotation.T + centre


def mirror(points):
    flipped = points.copy()
    flipped[:, 0] = 400 - flipped[:, 0]
    return flipped


def roll(points, degrees):
    """Turn the hand about the vertical image axis through the wrist: (points, z)."""
    angle = math.radians(degrees)
    dx = points[:, 0] - points[hd.WRIST, 0]
    turned = points.copy()
    turned[:, 0] = points[hd.WRIST, 0] + dx * math.cos(angle)
    return turned, dx * math.sin(angle)


class OrientationTests(unittest.TestCase):
    def test_right_palm_faces_negative_and_reads_palm_up(self):
        facing = hd.palm_facing(RIGHT_PALM, FLAT)
        self.assertAlmostEqual(facing, -1.0)
        self.assertEqual(hd.palm_orientation(facing, 'Right'), 'palm-up')
        self.assertEqual(hd.palm_orientation(facing, 'Left'), 'palm-down')

    def test_facing_has_the_same_sign_as_the_image_turn(self):
        self.assertLess(hd.palm_winding(RIGHT_PALM), 0)
        self.assertGreater(hd.palm_winding(mirror(RIGHT_PALM)), 0)

    def test_mirror_image_flips_the_answer(self):
        facing = hd.palm_facing(mirror(RIGHT_PALM), FLAT)
        self.assertGreater(facing, hd.MIN_FACING)
        self.assertEqual(hd.palm_orientation(facing, 'Left'), 'palm-up')

    def test_rotation_in_the_image_does_not_matter(self):
        for degrees in (45, 90, 180, 270):
            facing = hd.palm_facing(rotate(RIGHT_PALM, degrees), FLAT)
            self.assertEqual(hd.palm_orientation(facing, 'Right'), 'palm-up', degrees)

    def test_mirrored_flag_swaps_the_labels(self):
        facing = hd.palm_facing(RIGHT_PALM, FLAT)
        self.assertEqual(hd.palm_orientation(facing, 'Right', mirrored=True), 'palm-down')

    def test_tilted_palm_still_reads_palm_up(self):
        points, z = roll(RIGHT_PALM, 30)
        self.assertAlmostEqual(abs(hd.palm_facing(points, z)), math.cos(math.radians(30)))
        self.assertEqual(hd.palm_orientation(hd.palm_facing(points, z), 'Right'), 'palm-up')

    def test_edge_on_hand_is_unsure_even_when_the_image_turn_passes(self):
        # Seen 60 degrees off, the 2D turn is still about -0.31 (the old 0.3 bar
        # called this palm-up); the palm normal is only half towards the camera.
        points, z = roll(RIGHT_PALM, 60)
        self.assertGreater(abs(hd.palm_winding(points)), 0.3)
        self.assertLess(abs(hd.palm_facing(points, z)), hd.MIN_FACING)
        self.assertEqual(hd.palm_orientation(hd.palm_facing(points, z), 'Right'), 'unsure')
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

    def test_a_hole_at_the_centre_is_filled_from_the_rest_of_the_palm(self):
        depth = numpy.full((360, 640), 400, numpy.uint16)
        depth[170:190, 310:330] = 0                       # the centre has no depth
        depth[100:110, 350:360] = 150                     # one sample sees something near
        centre = (640.0, 360.0)
        self.assertIsNone(hd.palm_in_3d(centre, depth, (720, 1280)))
        extra = [(560.0, 300.0), (720.0, 300.0), (560.0, 420.0), (720.0, 420.0), (710.0, 210.0)]
        place = hd.palm_in_3d(centre, depth, (720, 1280), extra_px=extra)
        self.assertAlmostEqual(place['camera_mm'][2], 400.0)

    def test_palm_interior_lies_halfway_to_each_palm_point(self):
        interior = hd.palm_interior(RIGHT_PALM)
        self.assertEqual(len(interior), len(hd.PALM_POINTS))
        centre = hd.palm_centre(RIGHT_PALM)
        for point, index in zip(interior, hd.PALM_POINTS):
            numpy.testing.assert_allclose(point, (centre + RIGHT_PALM[index][:2]) / 2.0)

    def test_no_depth_gives_nothing(self):
        depth = numpy.zeros((360, 640), numpy.uint16)
        self.assertIsNone(hd.palm_in_3d((640, 360), depth, (720, 1280)))
        self.assertIsNone(hd.palm_in_3d((640, 360), None, (720, 1280)))


class ArgsTests(unittest.TestCase):
    def test_live_save_interval_defaults_to_one_second(self):
        self.assertEqual(hd.parse_args(['--live', '5']).every, 1.0)
        self.assertEqual(hd.parse_args(['--live', '5', '--every', '0.5']).every, 0.5)


@unittest.skipUnless(importlib.util.find_spec('mediapipe') and hd.MODEL_PATH.exists(),
                     'needs mediapipe and models/hand_landmarker.task')
class DetectorSmokeTests(unittest.TestCase):
    def test_blank_frame_has_no_hands(self):
        with hd.HandDetector() as detector:
            self.assertEqual(detector.detect(numpy.full((360, 640, 3), 128, numpy.uint8)), [])


if __name__ == '__main__':
    unittest.main()
