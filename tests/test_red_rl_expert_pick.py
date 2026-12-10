import contextlib
import io
import unittest
from unittest import mock

from pc_client.red_rl import env as red_env
from pc_client.red_rl import expert as expert_module
from pc_client.red_rl import expert_pick
from pc_client.red_rl.run_expert import MAX_MISSES


def quietly(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class FakeResetTests(unittest.TestCase):
    def test_without_offset_the_fake_starts_at_the_descent_pose(self):
        environment = red_env.FakeRedSweetEnv(seed=0)
        offset_starts = 0
        for seed in range(10):
            environment.reset(seed=seed, options={'start_offset': False})
            self.assertEqual(environment.pose[1:3], [18, 62])
            descent = list(environment.pose)
            environment.reset(seed=seed)
            offset_starts += environment.pose != descent
        self.assertGreaterEqual(offset_starts, 8)


class ExpertPickTests(unittest.TestCase):
    def test_fake_picks_close_where_the_expert_would(self):
        environment = red_env.FakeRedSweetEnv(seed=0)
        results = [quietly(expert_pick.run_pick, environment) for _ in range(20)]
        self.assertGreaterEqual(sum(r['reward'] for r in results), 18)
        for result in results:
            if not result['closed']:
                continue
            self.assertLessEqual(result['height_above_grasp_mm'],
                                 red_env.GRASP_REGION_HEIGHT_MM)
            if result['steps'] < red_env.MAX_STEPS:     # the last step may close off-centre
                self.assertLessEqual(result['align_px'], red_env.GRASP_REGION_PX)

    def test_a_tighter_tolerance_closes_nearer_the_aim(self):
        def errors(align):      # the fake is steadier than the arm, so 6 px, not 15
            environment = red_env.FakeRedSweetEnv(seed=0)
            environment.GRASP_ALIGN_PX = align
            results = [quietly(expert_pick.run_pick, environment) for _ in range(10)]
            self.assertGreaterEqual(sum(r['reward'] for r in results), 9)
            return [r['align_px'] for r in results if r['closed']]
        usual, tight = errors(25.0), errors(6.0)
        self.assertGreater(sum(usual) / len(usual), sum(tight) / len(tight))
        self.assertLessEqual(max(tight), 25.0)

    def test_tries_a_few_times_for_the_tighter_tolerance_then_closes(self):
        def seen(px, height=1.0):
            return red_env.encode((707.0, 680.0 - px, 3000.0), height, [90, 18, 62, 24], 5)

        def closes(policy, observation):
            return bool(policy(observation)[3] > red_env.CLOSE_THRESHOLD)
        environment = mock.Mock(GRASP_AIM_IN_MM=0.0, GRASP_ALIGN_PX=15.0)
        policy = expert_pick.expert_policy(environment)
        self.assertFalse(closes(policy, seen(20.0, height=9.0)))    # too high: not a try
        self.assertEqual([closes(policy, seen(20.0)) for _ in range(4)],
                         [False] * expert_pick.ALIGN_TRIES + [True])
        self.assertFalse(closes(policy, seen(30.0)))                # still not past the usual 25
        policy = expert_pick.expert_policy(environment)
        self.assertTrue(closes(policy, seen(12.0)))
        self.assertGreater(policy(seen(20.0))[0], 0.0)              # meanwhile it reaches further out
        for loose in (mock.Mock(GRASP_AIM_IN_MM=0.0), red_env.FakeRedSweetEnv()):
            self.assertTrue(closes(expert_pick.expert_policy(loose), seen(20.0)))

    def test_reset_asks_for_no_offset_and_no_relocation(self):
        environment = mock.Mock()
        environment.GRASP_AIM_IN_MM = 0.0
        environment.reset.return_value = (red_env.encode(
            (707.0, 680.0, 3000.0), 0.5, [90, 18, 62, 24], 0), {'episode': 'e1'})
        environment.step.return_value = (None, 1.0, True, False, {'outcome': 'held'})
        result = expert_pick.run_pick(environment)
        options = environment.reset.call_args.kwargs['options']
        self.assertEqual(options, {'start_offset': False, 'relocate': False})
        self.assertEqual(result['outcome'], 'held')
        self.assertEqual(result['episode'], 'e1')
        self.assertTrue(result['closed'])
        self.assertEqual(result['align_px'], 0.0)

    def test_real_grasps_are_aimed_in_and_the_fake_ones_are_not(self):
        self.assertEqual(red_env.RedSweetApproachEnv.GRASP_AIM_IN_MM, 5.0)
        self.assertEqual(red_env.FakeRedSweetEnv.GRASP_AIM_IN_MM, 0.0)
        shift = expert_module.aim_shift_px(5.0)
        self.assertAlmostEqual(shift, 5.0 / expert_module.MM_PER_PX)
        at_pixel = red_env.encode((707.0, 680.0, 3000.0), 0.5, [90, 18, 62, 24], 3)
        aimed = red_env.encode((707.0, 680.0 - shift, 3000.0), 0.5, [90, 18, 62, 24], 3)
        self.assertEqual(expert_module.expert(at_pixel)[3], 1.0)     # unaimed: close here
        action = expert_module.expert(at_pixel, aim_in_mm=5.0)
        self.assertEqual(action[3], -1.0)                             # aimed: not yet
        self.assertLess(action[0], 0.0)                               # move in, toward the car
        self.assertEqual(expert_module.expert(aimed, aim_in_mm=5.0)[3], 1.0)

    def test_run_pick_aims_where_the_environment_says(self):
        environment = mock.Mock()
        environment.GRASP_AIM_IN_MM = 5.0
        shift = expert_module.aim_shift_px(5.0)
        environment.reset.return_value = (red_env.encode(
            (707.0, 680.0 - shift, 3000.0), 0.5, [90, 18, 62, 24], 0), {'episode': 'e1'})
        environment.step.return_value = (None, 1.0, True, False, {'outcome': 'held'})
        result = expert_pick.run_pick(environment)
        self.assertEqual(environment.step.call_args.args[0][3], 1.0)  # closed on the aim
        self.assertEqual(result['align_px'], 0.0)
        self.assertIn('from the aim', expert_pick.describe(1, result))

    def test_two_misses_in_a_row_stop_the_run(self):
        miss = dict(outcome='not_held', reward=0.0, steps=12, closed=True,
                    height_above_grasp_mm=1.0, align_px=10.0, episode=None, reason=None)
        with mock.patch.object(expert_pick, 'run_pick', return_value=miss) as pick:
            results, stop = quietly(expert_pick.run, mock.Mock(), 10)
        self.assertEqual(pick.call_count, MAX_MISSES)
        self.assertEqual(len(results), MAX_MISSES)
        self.assertIn('misses in a row', stop)

    def test_a_reset_failure_stops_at_once(self):
        with mock.patch.object(expert_pick, 'run_pick',
                               side_effect=RuntimeError('Preflight failed')):
            results, stop = quietly(expert_pick.run, mock.Mock(), 5)
        self.assertEqual(results, [])
        self.assertTrue(stop.startswith('reset failed'))

    def test_fake_main_runs_and_summarises(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = expert_pick.main(['--fake', '--count', '3', '--seed', '1'])
        self.assertEqual(status, 0)
        self.assertIn('expert pick:', output.getvalue())
        self.assertIn('at the close: height', output.getvalue())

    def test_execute_needs_the_operator(self):
        with mock.patch.object(expert_pick.arm_control, 'confirm_execute',
                               return_value=False), \
                mock.patch.object(red_env, 'RedSweetApproachEnv') as real:
            status = quietly(expert_pick.main, ['--execute'])
        self.assertEqual(status, 0)
        real.assert_not_called()

    def test_count_is_bounded(self):
        for count in ('0', '51'):
            with self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()):
                expert_pick.parse_args(['--fake', '--count', count])


if __name__ == '__main__':
    unittest.main()
