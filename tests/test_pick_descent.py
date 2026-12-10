import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

from pc_client.handover import deliver as dl
from pc_client.handover import start_demo as sd

import pick_and_place as pick

ALIGNED = [92, 120, 0, 15, 90, 90]          # where the alignment left the arm
SWEET = dict(cx=707.0, cy=650.0, range_mm=150.0, area=9000)


class FakeSession(pick.Session):
    """The real send-free parts of Session; `looks` says what each look finds."""

    def __init__(self, looks=None, **args):
        values = dict(descent_steps=10, settle=0.6)
        values.update(args)
        self.args = SimpleNamespace(**values)
        self.pose = list(ALIGNED)
        self.last_px = (SWEET['cx'], SWEET['cy'])
        self.looks = looks
        self.looked = 0
        self.sent = []

    def send(self, pose, duration, settle):
        self.pose = list(pose)
        self.sent.append((list(pose), duration, settle * self.args.settle))

    def look(self, predicted=None):
        index, self.looked = self.looked, self.looked + 1
        found = True if self.looks is None else self.looks[min(index, len(self.looks) - 1)]
        if not found:
            return None
        return dict(SWEET, height=float(100 + self.pose[1]), clipped=(), compensation=None)


def descend(session):
    state = dict(SWEET, height=200.0)
    with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(pick.time, 'sleep'):
        return pick.descend(session, state)


class DescentTests(unittest.TestCase):
    def test_the_usual_descent_is_unchanged(self):
        session = FakeSession()
        state = descend(session)
        self.assertEqual(len(session.sent), 10)
        self.assertEqual({(ms, round(wait, 3)) for _, ms, wait in session.sent}, {(900, 0.96)})
        self.assertEqual([p[1] for p, _, _ in session.sent][:3], [110, 100, 89])   # as logged
        self.assertEqual(session.pose[1:3], [pick.GOAL_J2, pick.GOAL_J3])
        self.assertEqual(state['height'], 100.0 + pick.GOAL_J2)

    def test_the_quick_descent_ends_at_the_same_place_in_half_the_looks(self):
        session = FakeSession(quick_descent=True)
        state = descend(session)
        self.assertEqual(len(session.sent), 5)
        self.assertEqual(session.looked, 5)
        self.assertEqual(session.pose[1:3], [pick.GOAL_J2, pick.GOAL_J3])
        self.assertEqual(state['height'], 100.0 + pick.GOAL_J2)
        j2 = [ALIGNED[1]] + [p[1] for p, _, _ in session.sent]
        drops = [a - b for a, b in zip(j2, j2[1:])]
        self.assertEqual(drops, sorted(drops, reverse=True))     # shortest at the table
        self.assertLess(sum(wait for _, _, wait in session.sent), 6.0)      # was 9.6 s

    def test_every_quick_move_is_waited_out_at_a_known_speed(self):
        for settle in (0.6, 1.0):
            session = FakeSession(quick_descent=True, settle=settle)
            descend(session)
            before = ALIGNED
            for pose, ms, wait in session.sent:
                largest = max(abs(pose[j] - before[j]) for j in range(4))
                self.assertGreaterEqual(ms, pick.QUICK_MS_PER_DEG * largest)
                self.assertGreaterEqual(ms, pick.QUICK_MIN_MS)
                self.assertAlmostEqual(wait, ms / 1000.0 + pick.QUICK_WAIT_S, places=6)
                before = pose
        self.assertGreater(pick.QUICK_MS_PER_DEG, dl.MOVE_MS_PER_DEG)  # slower than the hand-over

    def test_a_last_look_that_misses_is_tried_again(self):
        session = FakeSession(looks=[True] * 4 + [False, False, True], quick_descent=True)
        state = descend(session)
        self.assertEqual(state['height'], 100.0 + pick.GOAL_J2)  # seen from the last pose
        self.assertEqual(len(session.sent), 5)                   # nothing sent while blind

    def test_never_returns_a_state_from_higher_up(self):
        # Its height, taken for the last pose's, would put the jaws into the table.
        for quick, steps in ((True, 5), (False, 10)):
            session = FakeSession(looks=[True] * (steps - 1) + [False], quick_descent=quick)
            self.assertIsNone(descend(session))

    def test_a_miss_on_the_way_is_passed_over(self):
        session = FakeSession(looks=[True, False, True], quick_descent=True)
        self.assertEqual(descend(session)['height'], 100.0 + pick.GOAL_J2)
        self.assertEqual(session.looked, 5)

    def test_three_misses_in_a_row_stop_it(self):
        session = FakeSession(looks=[True, False], quick_descent=True)
        self.assertIsNone(descend(session))
        self.assertEqual(len(session.sent), 4)


class OptionTests(unittest.TestCase):
    def settings(self, *argv):
        return dl.session_args(dl.parse_args(['--execute', '--pick'] + list(argv)), True)

    def test_the_hand_over_comes_down_quickly_unless_told_not_to(self):
        self.assertEqual(len(pick.descent_fractions(self.settings())), 5)

    def test_the_legacy_pick_is_the_one_training_uses(self):
        from pc_client.red_rl import env as red_env
        legacy, training = self.settings('--legacy-pick'), red_env.teacher_args()
        self.assertEqual(len(pick.descent_fractions(legacy)), 10)
        self.assertEqual(pick.descent_timing(legacy, (9, 9, 9, 9)), (900, 1.6))
        self.assertEqual(red_env.height_bias(legacy, -1.8), -1.8)
        training.squeeze_mm = legacy.squeeze_mm          # the hand-over's own
        self.assertEqual(vars(legacy), vars(training))

    def test_only_the_new_pick_asks_for_a_closer_alignment(self):
        from pc_client.red_rl import env as red_env
        from pc_client.red_rl import expert as expert_module
        self.assertEqual(red_env.RedSweetApproachEnv.GRASP_ALIGN_PX, 25.0)
        self.assertEqual(expert_module.ALIGN_PX, 25.0)
        for argv, expected in ((), 15.0), (('--legacy-pick',), 25.0):
            environment = SimpleNamespace(GRASP_ALIGN_PX=25.0)
            dl.tune_pick(environment, dl.parse_args(['--execute', '--pick'] + list(argv)))
            self.assertEqual(environment.GRASP_ALIGN_PX, expected)

    def test_training_and_evaluation_keep_the_old_descent(self):
        from pc_client.red_rl import env as red_env
        self.assertEqual(len(pick.descent_fractions(red_env.teacher_args())), 10)

    def test_only_the_hand_over_fixes_the_height_calibration(self):
        from pc_client.red_rl import env as red_env
        with contextlib.redirect_stdout(io.StringIO()):
            for measured in (-6.0, -1.8, 9.1):
                self.assertEqual(red_env.height_bias(self.settings(), measured), 7.3)
            for measured in (-6.0, 9.1):
                self.assertEqual(red_env.height_bias(red_env.teacher_args(), measured), measured)
                self.assertEqual(red_env.height_bias(mock.Mock(), measured), measured)

    def test_a_camera_that_disagrees_by_far_stops_the_pick(self):
        from pc_client.red_rl import env as red_env
        for measured in (-14.0, 28.0):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                red_env.height_bias(self.settings(), measured)

    def test_start_demo_passes_it_on(self):
        self.assertNotIn('--legacy-pick', sd.deliver_command(sd.parse_args([])))
        self.assertIn('--legacy-pick', sd.deliver_command(sd.parse_args(['--legacy-pick'])))


if __name__ == '__main__':
    unittest.main()
