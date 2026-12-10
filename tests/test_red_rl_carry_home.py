import contextlib
import io
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from pc_client.red_rl import collect
from pc_client.red_rl import env as red_env
from pc_client.red_rl import expert_pick

import arm_control
import gripper_state
import pick_and_place as pick

CLOSED = gripper_state.CLOSED_CMD
GRASP = [90, 18, 62, 24, 90, CLOSED]          # end of a typical descent
LIFT = [90, 33, 53, 24, 90, CLOSED]           # its short lift, 33 mm up


def quietly(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class StubSession(object):
    """Records every command; the arm 'arrives' at once."""

    def __init__(self, pose, frame='frame'):
        self.pose = list(pose)
        self.sent = []
        self.streams = SimpleNamespace(colour=lambda: frame)

    def send(self, pose, ms, wait):
        self.pose = list(pose)
        self.sent.append(list(pose))


class StubAudit(object):
    def _image(self, frame, name):
        return name


class CarryToHomeTests(unittest.TestCase):
    def test_home_keeps_the_jaws_closed(self):
        self.assertEqual(collect.holding_home_pose(CLOSED),
                         list(arm_control.HOME_POSE[:5]) + [CLOSED])
        # HOME_POSE itself would half-open them.
        self.assertLess(arm_control.HOME_POSE[5], CLOSED)

    def test_held_sweet_ends_at_home_still_closed(self):
        session = StubSession(LIFT)
        with mock.patch.object(collect.hold_check, 'judge_carry',
                               return_value=(True, {'reason': 'red_still_in_the_jaws'})):
            held, check = quietly(collect.carry_to_home, session, LIFT, GRASP, 'lift',
                                  StubAudit())
        self.assertTrue(held)
        self.assertEqual(session.sent, [collect.holding_home_pose(CLOSED)])
        self.assertEqual(check['image'], 'home-held.jpg')

    def test_lost_on_the_way_opens_at_home(self):
        session = StubSession(LIFT)
        with mock.patch.object(collect.hold_check, 'judge_carry',
                               return_value=(False, {'reason': 'red_gone_from_the_jaws'})):
            held, _ = quietly(collect.carry_to_home, session, LIFT, GRASP, 'lift', StubAudit())
        self.assertFalse(held)
        self.assertEqual(session.sent[1][:5], arm_control.HOME_POSE[:5])
        self.assertEqual(session.sent[1][5], gripper_state.OPEN_CMD)
        self.assertEqual(session.sent[-1], list(arm_control.HOME_POSE))

    def test_no_frame_counts_as_held(self):
        session = StubSession(LIFT, frame=None)
        held, check = quietly(collect.carry_to_home, session, LIFT, GRASP, 'lift', StubAudit())
        self.assertTrue(held)
        self.assertEqual(check['reason'], 'no_frame_to_judge_by')
        self.assertEqual(session.sent, [collect.holding_home_pose(CLOSED)])

    def test_low_path_is_refused_without_moving(self):
        session = StubSession(LIFT)
        with mock.patch.object(collect.relocate, 'path_clearance', return_value=5.0):
            result = quietly(collect.carry_to_home, session, LIFT, GRASP, 'lift', StubAudit())
        self.assertIsNone(result)
        self.assertEqual(session.sent, [])

    def test_real_path_from_a_lift_never_goes_below_it(self):
        # From a typical short-lift pose the lowest point is the start.
        clearance = collect.relocate.path_clearance(
            LIFT, collect.holding_home_pose(CLOSED),
            collect.kinematics.gripper_height_mm(GRASP))
        self.assertGreaterEqual(clearance, collect.relocate.MIN_TRAVEL_CLEARANCE_MM)

    def test_put_down_goes_back_over_the_grasp_then_releases(self):
        session = StubSession(collect.holding_home_pose(CLOSED))
        release = [90, 20, 60, 24, 90, CLOSED]
        with mock.patch.object(collect.pick, 'low_release_pose', return_value=(release, 5.0)):
            quietly(collect.put_down_held, session, LIFT, GRASP)
        self.assertEqual(session.sent[0], LIFT)
        self.assertEqual(session.sent[1], release)
        self.assertEqual(session.sent[2], release[:5] + [gripper_state.OPEN_CMD])
        self.assertEqual(session.sent[3], list(arm_control.HOME_POSE))


class FullWaitTests(unittest.TestCase):
    def test_fast_settle_still_waits_out_the_move(self):
        session = SimpleNamespace(args=SimpleNamespace(settle=0.6))
        wait = collect.full_wait(session, 5220)
        self.assertAlmostEqual(wait * session.args.settle, 5.72)

    def test_carry_goes_at_the_hand_over_speed(self):
        session = StubSession(LIFT, frame=None)
        session.args = SimpleNamespace(settle=0.6)
        waits = []
        original = session.send
        session.send = lambda pose, ms, wait: (waits.append(ms), original(pose, ms, wait))
        quietly(collect.carry_to_home, session, LIFT, GRASP, 'lift', StubAudit())
        largest = max(abs(LIFT[j] - arm_control.HOME_POSE[j]) for j in range(4))   # j2: 87 deg
        self.assertEqual(waits[0], 30 * largest)
        self.assertLess(waits[0], collect.relocate.move_ms(LIFT, collect.holding_home_pose(CLOSED)))

    def test_carry_waits_for_the_arm_to_arrive(self):
        session = StubSession(LIFT, frame=None)
        session.args = SimpleNamespace(settle=0.6)
        waits = []
        original = session.send
        session.send = lambda pose, ms, wait: (waits.append((ms, wait)), original(pose, ms, wait))
        quietly(collect.carry_to_home, session, LIFT, GRASP, 'lift', StubAudit())
        ms, wait = waits[0]
        self.assertGreaterEqual(wait * 0.6, ms / 1000.0)


class EnvHoldingTests(unittest.TestCase):
    def bare_env(self, holding):
        environment = red_env.RedSweetApproachEnv.__new__(red_env.RedSweetApproachEnv)
        environment.session = StubSession(collect.holding_home_pose(CLOSED))
        environment.holding = holding
        return environment

    def test_no_second_trip_home_when_it_was_sent_there(self):
        environment = self.bare_env(None)
        environment.session.pose = list(arm_control.HOME_POSE)
        environment.session.move_ends = time.monotonic() - 1.0     # the hand-over's return
        environment._go_home()
        self.assertEqual(environment.session.sent, [])
        environment.session.pose = list(LIFT)                         # anywhere else: go
        environment._go_home()
        self.assertEqual(environment.session.sent, [list(arm_control.HOME_POSE)])

    def test_a_pose_never_sent_is_not_trusted(self):
        session = StubSession(arm_control.HOME_POSE)                  # assumed, never sent
        self.assertFalse(red_env.already_sent(session, arm_control.HOME_POSE))
        session.move_ends = None
        self.assertFalse(red_env.already_sent(session, arm_control.HOME_POSE))

    def test_waits_out_the_rest_of_the_move(self):
        session, slept = StubSession(arm_control.HOME_POSE), []
        session.move_ends = 10.0
        self.assertTrue(red_env.already_sent(session, arm_control.HOME_POSE,
                                             clock=lambda: 9.25, sleep=slept.append))
        self.assertEqual(slept, [0.75])
        self.assertTrue(red_env.already_sent(session, arm_control.HOME_POSE,
                                             clock=lambda: 12.0, sleep=slept.append))
        self.assertEqual(slept, [0.75])

    def test_send_records_when_the_move_ends(self):
        session = pick.Session.__new__(pick.Session)
        session.link = SimpleNamespace(send=lambda pose, ms: True)
        session.args = SimpleNamespace(settle=0.0)
        with mock.patch.object(pick.time, 'sleep'):
            before = time.monotonic()
            session.send(list(arm_control.HOME_POSE), 3000, 4.0)
        self.assertAlmostEqual(session.move_ends - before, 3.0, delta=0.1)

    def test_go_home_while_holding_keeps_the_jaws(self):
        environment = self.bare_env(dict(lift_pose=LIFT, grasp_pose=GRASP))
        environment._go_home()
        self.assertEqual(environment.session.sent, [collect.holding_home_pose(CLOSED)])

    def test_put_down_uses_the_recorded_poses_once(self):
        environment = self.bare_env(dict(lift_pose=LIFT, grasp_pose=GRASP))
        with mock.patch.object(red_env.collect, 'put_down_held') as put_down:
            self.assertTrue(environment.put_down())
            self.assertFalse(environment.put_down())
        put_down.assert_called_once_with(environment.session, LIFT, GRASP)
        self.assertIsNone(environment.holding)

    def test_fake_holds_only_with_carry_home(self):
        environment = red_env.FakeRedSweetEnv(seed=0)
        for carry in (False, True):
            held = 0
            for seed in range(10):
                environment.reset(seed=seed, options={'start_offset': False,
                                                      'carry_home': carry})
                result = quietly(expert_pick.run_pick, environment, carry_home=carry)
                held += result['reward'] == 1.0
                self.assertEqual(result['holding'], carry and result['reward'] == 1.0)
            self.assertGreater(held, 0)
        environment.reset(seed=0)
        self.assertFalse(environment.holding)


class ExpertPickCarryTests(unittest.TestCase):
    def test_carry_home_is_asked_for_in_the_reset(self):
        environment = mock.Mock()
        environment.GRASP_AIM_IN_MM = 0.0
        environment.reset.return_value = (red_env.encode(
            (707.0, 680.0, 3000.0), 0.5, [90, 18, 62, 24], 0), {'episode': 'e1'})
        environment.step.return_value = (None, 1.0, True, False,
                                         {'outcome': 'held', 'holding': True})
        result = expert_pick.run_pick(environment, carry_home=True)
        options = environment.reset.call_args.kwargs['options']
        self.assertEqual(options, {'start_offset': False, 'relocate': False,
                                   'carry_home': True})
        self.assertTrue(result['holding'])

    def test_a_held_sweet_is_shown_then_put_back(self):
        held = dict(outcome='held', reward=1.0, steps=8, closed=True, holding=True,
                    height_above_grasp_mm=0.5, align_px=4.0, episode=None, reason=None)
        environment, waits = mock.Mock(), []
        with mock.patch.object(expert_pick, 'run_pick', return_value=held):
            results, stop = quietly(expert_pick.run, environment, 2, carry_home=True,
                                    hold_s=1.5, sleep=waits.append)
        self.assertEqual(len(results), 2)
        self.assertIsNone(stop)
        self.assertEqual(waits, [1.5, 1.5])
        self.assertEqual(environment.put_down.call_count, 2)


if __name__ == '__main__':
    unittest.main()
