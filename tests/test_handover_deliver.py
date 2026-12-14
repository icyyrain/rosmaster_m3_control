import contextlib
import io
import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy

from pc_client.handover import deliver as dl
from pc_client.handover import live

import arm_control
import gripper_state
import kinematics

GRIP = 160
HOME_HOLDING = list(arm_control.HOME_POSE[:5]) + [GRIP]


def quietly(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def palm_at(forward, left, up):
    return dl.parse_target('{},{},{}'.format(forward, left, up))


class StubSession(object):
    """Records every command; the arm 'arrives' at once."""

    def __init__(self, pose=HOME_HOLDING, frame=None):
        self.pose = list(pose)
        self.sent = []
        self.args = SimpleNamespace(settle=0.6)
        self.streams = SimpleNamespace(colour=lambda: frame, depth=lambda: None)

    def send(self, pose, ms, settle):
        self.pose = list(pose)
        self.sent.append((list(pose), ms, settle * self.args.settle))


class StubAudit(object):
    def __init__(self):
        self.plane = None
        self.records, self.pictures, self.frames = [], [], []

    def delivery(self, record):
        self.records.append(record)

    def picture(self, bgr, name):
        self.pictures.append(name)
        return name

    def frame(self, *values):
        self.frames.append(values)


class SweetPointTests(unittest.TestCase):
    def test_sweet_sits_grip_depth_beyond_the_gripper_origin(self):
        for pose in ([90, 38, 69, 16, 90, GRIP], [90, 120, 0, 0, 90, GRIP], [100, 24, 75, 27, 90, GRIP]):
            sweet, _ = dl.sweet_point(pose)
            origin = kinematics.gripper_mm(dl.model_angles(pose))
            self.assertAlmostEqual(numpy.linalg.norm(sweet - origin), dl.SWEET_BELOW_ORIGIN_MM, places=6)

    def test_joint_1_servo_turns_against_the_urdf(self):
        self.assertEqual(dl.model_angles([100, 30, 72, 18, 90, GRIP])[0], 80)
        right = dl.sweet_point([100, 30, 72, 18, 90, GRIP])[0]
        left = dl.sweet_point([80, 30, 72, 18, 90, GRIP])[0]
        self.assertLess(right[1], 0.0)
        self.assertGreater(left[1], 0.0)

    def test_pitch_matches_the_reach_check_poses(self):
        # Model pitch of the jaws at the poses checked on the arm (docs: 63/60/54/45 deg).
        for pose, pitch in (([90, 42, 66, 9, 90, 90], 63), ([90, 30, 72, 18, 90, 90], 60),
                            ([90, 24, 75, 27, 90, 90], 54), ([90, 24, 63, 48, 90, 90], 45)):
            self.assertAlmostEqual(dl.sweet_point(pose)[1], pitch, delta=2.0)


class SolveReleaseTests(unittest.TestCase):
    def check_plan(self, palm, plan, clearance=dl.RELEASE_CLEARANCE_MM):
        self.assertIsNotNone(plan)
        sweet, pitch = dl.sweet_point(plan['pose'])
        self.assertLessEqual(math.hypot(sweet[0] - palm[0], sweet[1] - palm[1]), dl.POSITION_CHECK_MM)
        expected = palm[2] + clearance + dl.COMMAND_MARGIN_MM
        self.assertAlmostEqual(dl.sweet_height(plan['pose']), expected, delta=2.0)
        self.assertGreaterEqual(pitch, dl.MIN_PITCH_DEG)
        self.assertGreaterEqual(plan['path_lowest_mm'],
                                min(expected, dl.sweet_height(HOME_HOLDING)) - dl.PATH_DIP_MM)
        self.assertEqual(plan['pose'][4], arm_control.HOME_POSE[4])
        self.assertEqual(plan['pose'][5], GRIP)
        self.assertLessEqual(plan['move_ms'], dl.MAX_MOVE_MS)

    def test_measured_palm_positions_are_reachable(self):
        for forward, left, up in ((200, 0, 70), (240, -30, 70), (270, 0, 41), (237, -32, 72)):
            palm = palm_at(forward, left, up)
            self.check_plan(palm, dl.solve_release(palm, GRIP, HOME_HOLDING))

    def test_jaws_point_further_down_for_nearer_palms(self):
        near = dl.solve_release(palm_at(200, 0, 70), GRIP, HOME_HOLDING)
        far = dl.solve_release(palm_at(270, 0, 70), GRIP, HOME_HOLDING)
        self.assertGreater(near['pitch_deg'], far['pitch_deg'])

    def test_larger_clearance_holds_the_sweet_higher(self):
        palm = palm_at(230, 0, 60)
        plan = dl.solve_release(palm, GRIP, HOME_HOLDING, clearance_mm=80.0)
        self.check_plan(palm, plan, clearance=80.0)

    def test_left_turns_the_joint_1_servo_down(self):
        # Cup test 2: a larger joint 1 command turns the real arm right.
        left = dl.solve_release(palm_at(240, 60, 70), GRIP, HOME_HOLDING)
        right = dl.solve_release(palm_at(240, -60, 70), GRIP, HOME_HOLDING)
        self.assertLess(left['pose'][0], 90)
        self.assertGreater(right['pose'][0], 90)
        self.assertEqual(left['model_pose'][0], 180 - left['pose'][0])

    def test_a_high_palm_close_in_is_reachable(self):
        # The sweet rises from HOME to get there; that is not a dip.
        palm = palm_at(200, 0, 140)
        plan = dl.solve_release(palm, GRIP, HOME_HOLDING)
        self.check_plan(palm, plan)
        self.assertGreater(plan['release_height_mm'], dl.sweet_height(HOME_HOLDING))

    def test_too_far_or_too_high_is_refused(self):
        self.assertIsNone(dl.solve_release(palm_at(330, 0, 70), GRIP, HOME_HOLDING))
        self.assertIsNone(dl.solve_release(palm_at(260, 0, 160), GRIP, HOME_HOLDING))

    def test_refused_when_the_jaws_cannot_point_down_enough(self):
        self.assertIsNone(dl.solve_release(palm_at(240, 0, 70), GRIP, HOME_HOLDING, min_pitch=85.0))


class MoveTimeTests(unittest.TestCase):
    def test_scaled_by_the_largest_joint_turn_and_clipped(self):
        self.assertEqual(dl.move_ms(HOME_HOLDING, [90, 115, 0, 0, 90, GRIP]), dl.MIN_MOVE_MS)
        self.assertEqual(dl.move_ms(HOME_HOLDING, [90, 38, 69, 16, 90, GRIP]), 82 * dl.MOVE_MS_PER_DEG)
        self.assertEqual(dl.move_ms(HOME_HOLDING, [90, 0, 130, 0, 90, GRIP]), dl.MAX_MOVE_MS)


def model_plane(pose, extra_down_deg=0.0):
    """Table plane as a camera tilted `extra_down_deg` below the model would fit it."""
    rotation, origin = dl.camera_pose(pose)
    rotation = dl.tilt_down(rotation, extra_down_deg)
    normal = rotation.T @ numpy.array([0.0, 0.0, 1.0])
    return normal, float(origin[2] - kinematics.MODEL_MINUS_MEASURED_MM), 5000


class CameraToBaseTests(unittest.TestCase):
    # A palm about 23 cm out from the j1 axis and 7 cm up, seen from HOME (camera 25 cm away).
    POINT = numpy.array([32.0, -23.0, 246.0])

    def test_plane_that_matches_the_model_changes_nothing(self):
        with_plane = dl.camera_to_base(self.POINT, HOME_HOLDING, model_plane(HOME_HOLDING))
        model = dl.camera_to_base(self.POINT, HOME_HOLDING, None, extra_down_deg=0.0)
        numpy.testing.assert_allclose(with_plane, model, atol=1e-6)

    def test_plane_tilt_and_model_tilt_agree(self):
        with_plane = dl.camera_to_base(self.POINT, HOME_HOLDING, model_plane(HOME_HOLDING, 5.0))
        model = dl.camera_to_base(self.POINT, HOME_HOLDING, None, extra_down_deg=5.0)
        # Not identical: the plane rotation turns about a horizontal axis, the model
        # tilt about the camera's own, which the URDF rolls very slightly.
        numpy.testing.assert_allclose(with_plane, model, atol=0.5)

    def test_looking_further_down_brings_points_nearer_and_lower(self):
        ahead = numpy.array([0.0, 0.0, 300.0])
        level = dl.camera_to_base(ahead, HOME_HOLDING, None, extra_down_deg=0.0)
        down = dl.camera_to_base(ahead, HOME_HOLDING, None, extra_down_deg=5.0)
        self.assertLess(down[0], level[0] - 10.0)
        self.assertLess(down[2], level[2])

    def test_home_palm_lands_in_the_delivery_zone(self):
        palm = dl.camera_to_base(self.POINT, HOME_HOLDING, None)
        forward, left, up = dl.from_j1(palm)
        self.assertAlmostEqual(forward, 230.0, delta=5.0)
        self.assertAlmostEqual(left, -30.0 + dl.CAMERA_LEFT_SHIFT_MM, delta=5.0)
        self.assertAlmostEqual(up, 70.0, delta=5.0)

    def test_measured_sideways_error_is_taken_out(self):
        shifted = dl.camera_to_base(self.POINT, HOME_HOLDING, None)
        old = dl.CAMERA_LEFT_SHIFT_MM
        try:
            dl.CAMERA_LEFT_SHIFT_MM = 0.0
            raw = dl.camera_to_base(self.POINT, HOME_HOLDING, None)
        finally:
            dl.CAMERA_LEFT_SHIFT_MM = old
        numpy.testing.assert_allclose(shifted - raw, [0.0, old, 0.0], atol=1e-9)

    def test_pixel_round_trip(self):
        plane = model_plane(HOME_HOLDING, 4.0)
        palm = dl.camera_to_base(self.POINT, HOME_HOLDING, plane)
        pixel = dl.base_to_pixel(palm, HOME_HOLDING, plane)
        import table_plane
        expected = (table_plane.FX_COLOUR * self.POINT[0] / self.POINT[2] + table_plane.CX_COLOUR,
                    table_plane.FY_COLOUR * self.POINT[1] / self.POINT[2] + table_plane.CY_COLOUR)
        self.assertAlmostEqual(pixel[0], expected[0], delta=1.0)
        self.assertAlmostEqual(pixel[1], expected[1], delta=1.0)


class ZoneTests(unittest.TestCase):
    def test_reasons(self):
        self.assertIsNone(dl.zone_problem(palm_at(230, -30, 70)))
        self.assertIsNone(dl.zone_problem(palm_at(145, 0, 110)))
        self.assertEqual(dl.zone_problem(palm_at(120, 0, 70)), 'too_close')
        self.assertEqual(dl.zone_problem(palm_at(300, 0, 70)), 'too_far')
        self.assertEqual(dl.zone_problem(palm_at(230, 130, 70)), 'off_to_side')
        self.assertEqual(dl.zone_problem(palm_at(230, 0, 10)), 'too_low')
        self.assertEqual(dl.zone_problem(palm_at(230, 0, 200)), 'too_high')


class ChooseTests(unittest.TestCase):
    def test_follows_the_previous_palm_else_the_zone_centre(self):
        a, b = ('a', palm_at(200, 60, 70)), ('b', palm_at(240, -30, 70))
        self.assertEqual(dl.choose([a, b])[0], 'b')
        self.assertEqual(dl.choose([a, b], previous=palm_at(205, 55, 70))[0], 'a')
        self.assertIsNone(dl.choose([]))


class SettleGateTests(unittest.TestCase):
    def feed(self, gate, start, seconds, position, jitter=2.0, step=0.1):
        rng = numpy.random.default_rng(1)
        t = start
        while t <= start + seconds + 1e-9:
            gate.add(t, numpy.asarray(position, float) + rng.uniform(-jitter, jitter, 3))
            t += step
        return t - step

    def test_still_palm_settles_after_the_window(self):
        gate = dl.SettleGate()
        t = self.feed(gate, 0.0, 1.0, [300, 0, 70])
        self.assertFalse(gate.check(t)[0])
        t = self.feed(gate, t + 0.1, 0.6, [300, 0, 70])
        settled, aim, moved, _ = gate.check(t)
        self.assertTrue(settled)
        self.assertLess(numpy.linalg.norm(aim - [300, 0, 70]), 3.0)
        self.assertLess(moved, dl.SETTLE_SPREAD_MM)

    def test_a_shift_restarts_the_wait(self):
        gate = dl.SettleGate()
        t = self.feed(gate, 0.0, 2.0, [300, 0, 70], jitter=1.0)
        self.assertTrue(gate.check(t)[0])
        t = self.feed(gate, t + 0.1, 0.5, [315, 0, 70], jitter=1.0)
        self.assertFalse(gate.check(t)[0])
        t = self.feed(gate, t + 0.1, 1.3, [315, 0, 70], jitter=1.0)
        self.assertTrue(gate.check(t)[0])

    def test_a_gap_starts_again(self):
        gate = dl.SettleGate()
        t = self.feed(gate, 0.0, 2.0, [300, 0, 70])
        gate.add(t + 0.2, None)
        self.assertTrue(gate.check(t + 0.2)[0])
        gate.add(t + 0.6, None)                      # lost for 0.6 s
        self.assertFalse(gate.check(t + 0.6)[0])
        t = self.feed(gate, t + 0.7, 0.5, [300, 0, 70])
        self.assertFalse(gate.check(t)[0])


class FakeClock(object):
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class FakeStreams(object):
    """A frame every 0.1 s of fake time."""

    def __init__(self, clock):
        self.clock = clock

    def colour(self):
        self.clock.now += 0.1
        return numpy.zeros((720, 1280, 3), numpy.uint8)

    def depth(self):
        return None


class FakeDetector(object):
    def detect(self, bgr, timestamp_ms=None):
        return ['hand']


def scripted(palms):
    """locate() that returns palms[i] (or nothing) on the i-th frame."""
    frames = iter(palms)

    def locate(hands, depth, shape, pose, plane):
        palm = next(frames, None)
        return [] if palm is None else [('hand', numpy.asarray(palm, float))]
    return locate


class WatchTests(unittest.TestCase):
    def run_watch(self, palms, solve=None, timeout_s=5.0):
        clock = FakeClock()
        reports = []
        solve = solve or (lambda palm: dl.solve_release(palm, GRIP, HOME_HOLDING))
        result = dl.watch(FakeStreams(clock), FakeDetector(), HOME_HOLDING, None, solve,
                          clock=clock, timeout_s=timeout_s, locate=scripted(palms),
                          report=lambda *values: reports.append(values))
        return result, clock.now - 100.0, reports

    def test_goes_once_a_reachable_palm_has_been_still(self):
        palm = palm_at(230, -20, 70)
        (plan, aim, status), elapsed, reports = self.run_watch([palm] * 40)
        self.assertEqual(status, 'go')
        self.assertIsNotNone(plan)
        self.assertGreaterEqual(elapsed, dl.SETTLE_WINDOW_S * 0.8)
        self.assertLess(elapsed, dl.SETTLE_WINDOW_S + 0.5)
        self.assertEqual(reports[-1][3], 'go')
        numpy.testing.assert_allclose(aim, palm, atol=1e-6)

    def test_waits_out_a_moving_palm(self):
        palms = [palm_at(230, 0, 70)] * 10 + [palm_at(260, 0, 70)] * 40
        (plan, aim, status), elapsed, _ = self.run_watch(palms)
        self.assertEqual(status, 'go')
        self.assertGreaterEqual(elapsed, 1.0 + dl.SETTLE_WINDOW_S * 0.8)
        self.assertAlmostEqual(dl.from_j1(aim)[0], 260.0, delta=0.5)

    def test_never_goes_for_a_palm_outside_the_zone(self):
        (plan, _, status), _, _ = self.run_watch([palm_at(320, 0, 70)] * 60)
        self.assertIsNone(plan)
        self.assertIn('too_far', status)

    def test_never_goes_without_a_palm(self):
        (plan, _, status), _, _ = self.run_watch([None] * 60)
        self.assertIsNone(plan)
        self.assertIn('palm_down_or_unsure', status)

    def test_a_palm_up_hand_without_depth_is_told_apart(self):
        class PalmUp(object):
            def detect(self, bgr, timestamp_ms=None):
                return [SimpleNamespace(orientation='palm-up')]
        clock = FakeClock()
        plan, _, status = dl.watch(FakeStreams(clock), PalmUp(), HOME_HOLDING, None,
                                   lambda palm: None, clock=clock, timeout_s=1.0,
                                   locate=scripted([]))
        self.assertIsNone(plan)
        self.assertIn('palm_no_depth', status)
        self.assertIn('palm_no_depth', dl.HINTS)

    def test_keeps_waiting_when_the_palm_is_out_of_reach(self):
        (plan, _, status), _, _ = self.run_watch([palm_at(230, 0, 70)] * 60, solve=lambda palm: None)
        self.assertIsNone(plan)
        self.assertIn('out_of_reach', status)


class PickAuditTests(unittest.TestCase):
    def test_robot_and_profile_are_saved_in_both_logs_even_on_a_miss(self):
        import tempfile
        from pc_client.red_rl import env

        for host, role, options, profile in (
                ('192.168.2.3', 'backup', [], (5, 7.3, 15, 2)),
                ('192.168.2.4', 'primary', [], (5, 7.3, 15, 2)),
                ('other', 'unknown', ['--legacy-pick', '--squeeze', '4'], (10, None, 25, 4))):
            with self.subTest(host=host), tempfile.TemporaryDirectory() as folder:
                args = dl.parse_args(['--execute', '--pick', '--host', host] + options)
                robot = env.RedSweetApproachEnv(session=StubSession(), args=dl.session_args(args, True),
                                                audit_root=Path(folder) / 'picks')
                dl.tune_pick(robot, args)
                audit = dl.Audit(folder, HOME_HOLDING, None)
                try:
                    dl.tag_pick_audits(audit, robot)
                    name = robot.audit.start({})
                    robot.audit.finish(outcome='not_held')
                    audit.delivery({'number': 1, 'outcome': 'no_sweet'})
                finally:
                    audit.close()
                delivery, = json.loads((Path(folder) / 'deliveries.json').read_text())
                episode = json.loads((Path(folder) / 'picks' / name / 'episode.json').read_text())
                for record in (delivery, episode):
                    self.assertEqual((record['host'], record['robot_role']), (host, role))
                    self.assertEqual(record['pick_profile'], dict(zip(
                        ('descent_steps', 'height_bias_mm', 'align_px', 'squeeze_mm'), profile)))


class AuditPictureTests(unittest.TestCase):
    def test_missing_depth_is_tinted_in_the_saved_picture(self):
        import tempfile
        import cv2
        with tempfile.TemporaryDirectory() as folder:
            clock = FakeClock()
            audit = dl.Audit(folder, HOME_HOLDING, None, every_s=1.0, clock=clock, quiet=True)
            depth = numpy.full((360, 640), 300, numpy.uint16)
            depth[:, :320] = 0
            bgr = numpy.full((720, 1280, 3), 200, numpy.uint8)
            audit.frame(clock() + 2.0, bgr, [], 'palm_no_depth', None, None, depth)
            audit.close()
            entry = json.loads((Path(folder) / 'frames.jsonl').read_text(encoding='utf-8'))
            self.assertAlmostEqual(entry['depth_valid'], 0.5)
            saved = list(Path(folder).glob('live_*.jpg'))
            self.assertEqual(len(saved), 1)
            picture = cv2.imread(str(saved[0]))
            self.assertGreater(int(picture[500, 300, 2]) - int(picture[500, 300, 0]), 50)
            self.assertLess(abs(int(picture[500, 1000, 2]) - int(picture[500, 1000, 0])), 10)


class LdpTests(unittest.TestCase):
    def test_switches_the_protection_off_and_reports_the_camera_answer(self):
        sent = []

        class Service(object):
            def call(self, request, timeout=None):
                sent.append(dict(request))
                return {'success': True, 'message': ''}
        self.assertTrue(dl.set_ldp(None, False, make_service=Service))
        self.assertEqual(sent, [{'data': False}])
        self.assertFalse(dl.parse_args([]).keep_ldp)
        self.assertTrue(dl.parse_args(['--keep-ldp']).keep_ldp)

    def test_a_camera_that_does_not_answer_is_not_fatal(self):
        class Silent(object):
            def call(self, request, timeout=None):
                raise RuntimeError('timed out')
        self.assertFalse(quietly(dl.set_ldp, None, False, make_service=Silent))


class GripTests(unittest.TestCase):
    def test_picks_squeeze_less_than_the_picker_default(self):
        args = dl.parse_args(['--execute', '--pick'])
        self.assertEqual(args.squeeze, dl.PICK_SQUEEZE_MM)
        settings = dl.session_args(args, False)
        self.assertEqual(settings.squeeze_mm, 2.0)
        self.assertEqual(gripper_state.grip_command(26.0, settings.squeeze_mm), 161)
        self.assertEqual(dl.session_args(dl.parse_args(['--execute', '--pick', '--squeeze', '4']),
                                         False).squeeze_mm, 4.0)

    def test_squeeze_is_bounded_and_loads_close_to_160(self):
        for bad in ('0.5', '7'):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                dl.parse_args(['--execute', '--pick', '--squeeze', bad])
        self.assertEqual(dl.parse_args(['--execute', '--load']).grip, 160)


class PrompterTests(unittest.TestCase):
    def test_a_verdict_is_shown_once_it_has_held(self):
        prompter = dl.Prompter(hold_s=0.6)
        self.assertIsNone(prompter.update(0.0, 'too_far'))
        self.assertIsNone(prompter.update(0.5, 'too_far'))
        self.assertEqual(prompter.update(0.7, 'too_far'), 'too_far')
        self.assertIsNone(prompter.update(1.0, 'too_far'))          # not repeated

    def test_flicker_shows_nothing_but_go_is_immediate(self):
        prompter = dl.Prompter(hold_s=0.6)
        for step, status in enumerate(['too_far', 'settling'] * 5):
            self.assertIsNone(prompter.update(step * 0.1, status))
        self.assertEqual(prompter.update(1.1, 'go'), 'go')

    def test_out_of_reach_advice_depends_on_height(self):
        self.assertEqual(dl.hint_key('out_of_reach', palm_at(285, 0, 90)), 'out_of_reach_far')
        self.assertEqual(dl.hint_key('out_of_reach', palm_at(250, 0, 150)), 'out_of_reach_high')
        self.assertEqual(dl.hint_key('timeout (x)'), 'timeout (x)')
        for key in ('no_hand', 'palm_down_or_unsure', 'too_close', 'too_far', 'off_to_side',
                    'too_low', 'too_high', 'settling', 'go'):
            self.assertIn(key, dl.HINTS)

    def test_said_with_the_key_and_survives_a_console_without_chinese(self):
        lines = []
        dl.say_hint('too_far', out=lambda text, flush=False: lines.append(text))
        self.assertIn('too_far', lines[0])

        def ascii_only(text, flush=False):
            text.encode('ascii')
            lines.append(text)
        dl.say_hint('too_far', out=ascii_only)
        self.assertEqual(lines[-1], '>> (too_far)')


class HandOverTests(unittest.TestCase):
    PLAN = dict(pose=[90, 38, 69, 16, 90, GRIP], move_ms=2460)

    def test_move_open_home_each_waited_out(self):
        session = StubSession()
        times = quietly(dl.hand_over, session, self.PLAN)
        poses = [sent[0] for sent in session.sent]
        self.assertEqual(poses[0], self.PLAN['pose'])
        self.assertEqual(poses[1], [90, 38, 69, 16, 90, gripper_state.OPEN_CMD])
        self.assertEqual(poses[2], list(arm_control.HOME_POSE))
        for pose, ms, waited in session.sent:
            self.assertGreaterEqual(waited, ms / 1000.0)
        self.assertGreaterEqual(session.sent[1][2], dl.OPEN_MS / 1000.0 + dl.DROP_WAIT_S - 1e-9)
        self.assertIsNone(times['hands_at_release'])

    def test_records_the_hands_seen_on_arrival(self):
        class Detector(object):
            def detect(self, bgr, timestamp_ms=None):
                return []
        session = StubSession(frame=numpy.zeros((720, 1280, 3), numpy.uint8))
        audit = StubAudit()
        times = quietly(dl.hand_over, session, self.PLAN, Detector(), audit, 'release_1.jpg')
        self.assertEqual(times['hands_at_release'], [])
        self.assertEqual(audit.pictures, ['release_1.jpg'])


class LoadTests(unittest.TestCase):
    def test_opens_waits_then_closes_without_going_half_open(self):
        session = StubSession(pose=list(arm_control.HOME_POSE))
        slept = []
        dl.load_sweet(session, 162, 8.0, sleep=slept.append, say=lambda text: None)
        self.assertEqual([s[0][5] for s in session.sent], [gripper_state.OPEN_CMD, 162])
        self.assertEqual([s[0][:5] for s in session.sent], [arm_control.HOME_POSE[:5]] * 2)
        self.assertEqual(slept, [8.0])


class ArgsTests(unittest.TestCase):
    def parse(self, *argv):
        with contextlib.redirect_stderr(io.StringIO()):
            return dl.parse_args(list(argv))

    def test_dry_run_is_the_default(self):
        args = self.parse()
        self.assertFalse(args.execute)

    def test_execute_needs_a_sweet_source_and_sources_need_execute(self):
        with self.assertRaises(SystemExit):
            self.parse('--execute')
        with self.assertRaises(SystemExit):
            self.parse('--load')
        with self.assertRaises(SystemExit):
            self.parse('--pick')
        self.assertTrue(self.parse('--execute', '--load').load)

    def test_clearance_floor(self):
        self.assertEqual(self.parse().clearance, dl.RELEASE_CLEARANCE_MM)
        self.assertEqual(self.parse('--clearance', '20').clearance, 20.0)
        with self.assertRaises(SystemExit):
            self.parse('--clearance', '5')

    def test_target_is_measured_from_the_j1_axis(self):
        args = self.parse('--target', '240,-20,40')
        numpy.testing.assert_allclose(dl.from_j1(args.target), (240, -20, 40), atol=1e-9)
        with self.assertRaises(SystemExit):
            self.parse('--target', '240,0')


class DeliverTests(unittest.TestCase):
    def args(self, **extra):
        values = dict(count=1, target=palm_at(240, 0, 40), clearance=dl.RELEASE_CLEARANCE_MM,
                      timeout=5.0, grip=GRIP)
        values.update(extra)
        return SimpleNamespace(**values)

    def test_target_delivery_moves_opens_and_marks_the_sweet_delivered(self):
        session, audit, released = StubSession(), StubAudit(), []
        records = quietly(dl.deliver, self.args(), session, None, audit, lambda number: True,
                          lambda: released.append(True))
        self.assertEqual(records[0]['outcome'], 'released')
        self.assertEqual(len(session.sent), 3)
        self.assertEqual(released, [True])
        self.assertEqual(audit.records, records)

    def test_unreachable_target_sends_nothing(self):
        session, audit, released = StubSession(), StubAudit(), []
        records = quietly(dl.deliver, self.args(target=palm_at(340, 0, 40)), session, None, audit,
                          lambda number: True, lambda: released.append(True))
        self.assertEqual(records[0]['outcome'], 'not_delivered')
        self.assertEqual(session.sent, [])
        self.assertEqual(released, [])

    def test_stops_when_no_sweet_was_picked(self):
        session, audit = StubSession(), StubAudit()
        records = quietly(dl.deliver, self.args(count=3), session, None, audit, lambda number: False)
        self.assertEqual([r['outcome'] for r in records], ['no_sweet'])
        self.assertEqual(session.sent, [])

    def test_keep_going_tries_every_round_with_a_pause_before_each_later_one(self):
        session, audit, slept = StubSession(), StubAudit(), []
        records = quietly(dl.deliver, self.args(count=3, keep_going=True, pause=20.0), session,
                          None, audit, lambda number: False, sleep=slept.append)
        self.assertEqual([r['outcome'] for r in records], ['no_sweet'] * 3)
        self.assertEqual(slept, [20.0, 20.0])

    def test_pause_comes_between_deliveries_not_before_the_first(self):
        session, audit, slept = StubSession(), StubAudit(), []
        records = quietly(dl.deliver, self.args(count=2, pause=5.0), session, None, audit,
                          lambda number: True, sleep=slept.append)
        self.assertEqual([r['outcome'] for r in records], ['released'] * 2)
        self.assertEqual(slept, [5.0])
        self.assertEqual(len(session.sent), 6)

    def test_the_screen_follows_each_round(self):
        class Screen(live.NullFeed):
            def __init__(self):
                self.said = []

            def phase(self, key, text=None, hint=None, **extra):
                self.said.append(key if 'countdown_until' not in extra else key + '+countdown')

            def round(self, number, count, delivered):
                self.said.append('round {}/{} ({})'.format(number, count, delivered))
        screen = live.install(Screen())
        try:
            sources = iter([False, True])
            quietly(dl.deliver, self.args(count=2, pause=5.0, keep_going=True, pick=True),
                    StubSession(), None, StubAudit(), lambda number: next(sources),
                    sleep=lambda s: None)
        finally:
            live.install(live.NullFeed())
        self.assertEqual(screen.said, [
            'round 1/2 (0)', 'picking', 'missed',
            'next_sweet+countdown', 'round 2/2 (0)', 'picking', 'watching', 'delivering',
            'released', 'round 2/2 (1)'])

    def test_keep_going_also_passes_a_palm_that_never_came(self):
        session, audit = StubSession(), StubAudit()
        records = quietly(dl.deliver, self.args(count=2, keep_going=True,
                                                target=palm_at(340, 0, 40)),
                          session, None, audit, lambda number: True, sleep=lambda s: None)
        self.assertEqual([r['outcome'] for r in records], ['not_delivered'] * 2)

    def test_a_pick_that_cannot_start_is_a_miss_not_a_crash(self):
        def fails(environment, carry_home):
            raise RuntimeError('Preflight failed; the scene needs a person')
        self.assertFalse(quietly(dl.picked_sweet, None, 1, run_pick=fails))
        held = quietly(dl.picked_sweet, None, 1,
                       run_pick=lambda environment, carry_home: {'holding': carry_home},
                       describe=lambda number, result: 'held')
        self.assertTrue(held)

    def test_pause_and_keep_going_arguments(self):
        self.assertEqual(dl.parse_args(['--execute', '--pick']).pause, dl.PICK_PAUSE_S)
        self.assertEqual(dl.parse_args(['--execute', '--load']).pause, 0.0)
        self.assertTrue(dl.parse_args(['--execute', '--pick', '--keep-going']).keep_going)
        for bad in (['--execute', '--load', '--keep-going'], ['--execute', '--pick', '--pause', '-1']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                dl.parse_args(bad)

    def test_palm_delivery_fits_the_table_at_home_then_goes(self):
        class Quiet(object):
            def detect(self, bgr, timestamp_ms=None):
                return []
        clock, audit, fitted = FakeClock(), StubAudit(), []
        session = StubSession()
        session.streams = FakeStreams(clock)
        plane = model_plane(HOME_HOLDING, 4.5)

        def fit(streams, rng):
            fitted.append(list(session.pose))
            return plane
        palm = dl.camera_to_base(CameraToBaseTests.POINT, HOME_HOLDING, plane)
        records = quietly(dl.deliver, self.args(target=None), session, Quiet(), audit,
                          lambda number: True, clock=clock, fit=fit,
                          locate=scripted([palm] * 40))
        self.assertEqual(fitted, [HOME_HOLDING])
        self.assertIs(audit.plane, plane)
        self.assertEqual(records[0]['outcome'], 'released')
        self.assertEqual(records[0]['times']['hands_at_release'], [])
        self.assertEqual(session.sent[0][0], records[0]['plan']['pose'])
        numpy.testing.assert_allclose(records[0]['palm_j1'], dl.from_j1(palm), atol=0.1)

    def test_dry_run_target_sends_nothing(self):
        session, audit = StubSession(), StubAudit()
        records = quietly(dl.dry_run, self.args(), session, None, audit)
        self.assertEqual(records[0]['outcome'], 'dry_run')
        self.assertEqual(session.sent, [])


if __name__ == '__main__':
    unittest.main()
