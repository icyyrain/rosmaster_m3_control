"""The batched step maths must choose exactly what the one-by-one version chose."""

import pathlib
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'pc_client'))

import kinematics
import reach_candy
import table_plane
from pc_client.red_rl import cartesian


def search_one_by_one(pose, target, pitch_sum, band, pitch_penalty):
    """The search as first written: one gripper_mm call per nearby pose."""
    def cost(candidate, position, delta):
        tilt = sum(candidate[1:4]) - pitch_sum
        return (float(np.sum((position - target) ** 2))
                + cartesian.MOTION_PENALTY * float(np.sum(np.square(delta)))
                + pitch_penalty * tilt ** 2
                + cartesian.FLOOR_PENALTY
                * max(0, cartesian.JOINT2_FLOOR_DEG - candidate[1]) ** 2)

    best_pose = list(pose)
    best_position = kinematics.gripper_mm(pose)
    best_cost = cost(pose, best_position, np.zeros(4))
    for delta in cartesian._DELTAS:
        candidate = [int(pose[j] + delta[j]) for j in range(4)] + list(pose[4:])
        if (not delta.any() or not cartesian.in_bounds(candidate)
                or abs(sum(candidate[1:4]) - pitch_sum) > band):
            continue
        position = kinematics.gripper_mm(candidate)
        candidate_cost = cost(candidate, position, delta)
        if candidate_cost < best_cost:
            best_pose, best_cost, best_position = candidate, candidate_cost, position
    return best_pose, best_position


def step_one_by_one(pose, request, pitch_sum):
    origin = kinematics.gripper_mm(pose)
    target = origin + cartesian.local_to_base(pose, request)
    best, position = search_one_by_one(pose, target, pitch_sum, cartesian.TIGHT_PITCH_DEG, 0.0)
    miss = float(np.linalg.norm(position - target))
    if miss > cartesian.FALLBACK_MM:
        wide, wide_position = search_one_by_one(
            pose, target, pitch_sum, cartesian.WIDE_PITCH_DEG, cartesian.PITCH_PENALTY)
        if float(np.linalg.norm(wide_position - target)) < miss - 0.5:
            best, position = wide, wide_position
    return best, cartesian.base_to_local(pose, position - origin)


class CartesianStepTests(unittest.TestCase):
    def test_neighbour_positions_match_forward_kinematics(self):
        pose = [87, 18, 62, 22, 90, 163]
        positions = kinematics.neighbour_grippers_mm(pose, cartesian.JOINT_REACH_DEG)
        self.assertEqual(positions.shape, (len(cartesian._DELTAS), 3))
        for row in (0, 7, 131, cartesian._STILL, 400, 624):
            moved = [pose[j] + int(cartesian._DELTAS[row][j]) for j in range(4)] + pose[4:]
            np.testing.assert_allclose(positions[row], kinematics.gripper_mm(moved), atol=1e-9)

    def test_step_chooses_the_same_pose_as_the_one_by_one_search(self):
        rng = np.random.default_rng(3)
        poses = [[87, 18, 62, 22, 90, 163], [90, 0, 74, 20, 90, 163],     # joint 2 on its stop
                 [90, 1, 88, 30, 90, 163]]
        poses += [[int(rng.integers(60, 121)), int(rng.integers(0, 50)),
                   int(rng.integers(20, 95)), int(rng.integers(0, 50)), 90, 163]
                  for _ in range(17)]
        for pose in poses:
            pitch_sum = sum(pose[1:4]) + int(rng.integers(-8, 9))
            request = rng.uniform(-cartesian.MAX_STEP_MM, cartesian.MAX_STEP_MM, 3)
            with self.subTest(pose=pose):
                expected, expected_move = step_one_by_one(pose, request, pitch_sum)
                chosen, move = cartesian.step(pose, request, pitch_sum)
                self.assertEqual(chosen, expected)
                self.assertTrue(all(type(value) is int for value in chosen))
                np.testing.assert_allclose(move, expected_move, atol=1e-9)


class SharedMaskTests(unittest.TestCase):
    def test_sharing_the_components_changes_nothing_and_masks_once(self):
        frame = np.full((720, 1280, 3), (165, 165, 165), np.uint8)
        cv2.ellipse(frame, (700, 620), (100, 70), 20, 0, 360, (40, 30, 200), -1)
        cv2.circle(frame, (200, 200), 25, (40, 30, 200), -1)
        found = reach_candy.find_target(frame, 140, 150, colour='red-sat')
        shape = reach_candy.target_blob_geometry(frame, 'red-sat', found[:2], 12)
        self.assertEqual(found[3], 1)
        with mock.patch.object(reach_candy, 'chroma_mask',
                               wraps=reach_candy.chroma_mask) as masked:
            shared = reach_candy.colour_components(frame, 'red-sat', 12)
            self.assertEqual(reach_candy.find_target(
                frame, 140, 150, colour='red-sat', components=shared), found)
            self.assertEqual(reach_candy.target_blob_geometry(
                frame, 'red-sat', found[:2], 12, components=shared), shape)
        self.assertEqual(masked.call_count, 1)


class PlaneFitTests(unittest.TestCase):
    def tilted_table(self):
        rng = np.random.default_rng(5)
        normal = np.array([0.05, 0.30, -0.95])
        normal /= np.linalg.norm(normal)
        us, vs = np.meshgrid(np.arange(640), np.arange(360))
        rays = np.stack([(us - table_plane.CX_DEPTH) / table_plane.FX_DEPTH,
                         (vs - table_plane.CY_DEPTH) / table_plane.FY_DEPTH,
                         np.ones(us.shape)], axis=2)
        depth = -250.0 / (rays @ normal) + rng.normal(0.0, 1.0, us.shape)
        depth[150:230, 280:380] -= 25.0          # something standing on it
        depth[:, :40] = 0                        # no return
        return depth.astype(np.uint16), normal

    def test_sampled_points_are_the_full_conversion_at_those_pixels(self):
        depth, _ = self.tilted_table()
        flat = np.array([0, 41, 5000, 123456, depth.size - 1])
        np.testing.assert_array_equal(table_plane.pixels_to_points(depth, flat),
                                      table_plane.to_points(depth).reshape(-1, 3)[flat])

    def test_plane_is_recovered(self):
        depth, truth = self.tilted_table()
        normal, offset, support = table_plane.fit_plane(depth, np.random.default_rng(0))
        self.assertGreater(float(normal @ truth), 0.9999)
        self.assertAlmostEqual(offset, 250.0, delta=1.0)
        self.assertGreater(support, 10000)

    def test_too_little_depth_or_no_plane_gives_none(self):
        depth = np.zeros((360, 640), np.uint16)
        self.assertIsNone(table_plane.fit_plane(depth, np.random.default_rng(0)))
        depth[0, :] = 300
        self.assertIsNone(table_plane.fit_plane(depth, np.random.default_rng(0)))


if __name__ == '__main__':
    unittest.main()
