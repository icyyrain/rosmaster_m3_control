import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy

from pc_client.handover import start_demo as sd
from jetson.autostart import boot_home

REPO = Path(__file__).resolve().parents[1]


def readings(**changes):
    found = dict(colour=True, depth_valid=0.85, camera_height_mm=285.8, ldp_enabled=False,
                 hand_model=True, sweet=dict(px=(676, 464), range_mm=272.0))
    found.update(changes)
    return found


def levels(rows):
    return {name: level for name, level, _ in rows}


def quietly(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class WaitTests(unittest.TestCase):
    def test_returns_as_soon_as_ready_and_says_it_is_waiting(self):
        now = [0.0]
        answers = iter([False] * 30 + [True])
        said = []
        ok = sd.wait_for(lambda: next(answers), 60, 'rosbridge', clock=lambda: now[0],
                         sleep=lambda s: now.__setitem__(0, now[0] + s), out=said.append)
        self.assertTrue(ok)
        self.assertEqual(now[0], 15.0)
        self.assertEqual(said, ['  still waiting for rosbridge (10 s)...'])

    def test_gives_up_after_the_timeout(self):
        now = [0.0]
        ok = sd.wait_for(lambda: False, 5, 'camera frames', clock=lambda: now[0],
                         sleep=lambda s: now.__setitem__(0, now[0] + s), out=lambda line: None)
        self.assertFalse(ok)
        self.assertEqual(now[0], 5.0)


class MeasureTests(unittest.TestCase):
    def test_depth_share_is_the_median_of_a_few_frames(self):
        frames = iter([numpy.zeros((2, 2)), numpy.ones((2, 2)), numpy.ones((2, 2)),
                       numpy.array([[0, 1], [1, 1]]), None])
        streams = SimpleNamespace(depth=lambda: next(frames))
        self.assertEqual(sd.sampled_depth_valid(streams, sleep=lambda s: None), 0.875)
        self.assertIsNone(sd.sampled_depth_valid(SimpleNamespace(depth=lambda: None),
                                                 samples=2, sleep=lambda s: None))

    def test_protection_status_from_the_camera(self):
        class Off(object):
            def call(self, request, timeout=None):
                return {'data': False, 'success': True, 'message': ''}

        class Silent(object):
            def call(self, request, timeout=None):
                raise RuntimeError('timed out')
        self.assertIs(sd.ldp_enabled(None, make_service=Off), False)
        self.assertIsNone(sd.ldp_enabled(None, make_service=Silent))


class AssessTests(unittest.TestCase):
    def test_a_normal_start_passes_everything(self):
        rows = sd.assess(readings())
        self.assertEqual(set(levels(rows).values()), {sd.OK})
        self.assertTrue(quietly(sd.report, rows))

    def test_an_arm_away_from_home_or_no_table_fails(self):
        self.assertEqual(levels(sd.assess(readings(camera_height_mm=330.0)))['table at HOME'],
                         sd.FAIL)
        self.assertEqual(levels(sd.assess(readings(camera_height_mm=None)))['table at HOME'],
                         sd.FAIL)
        self.assertFalse(quietly(sd.report, sd.assess(readings(camera_height_mm=330.0))))

    def test_thin_depth_warns_and_blank_depth_fails(self):
        self.assertEqual(levels(sd.assess(readings(depth_valid=0.45)))['depth'], sd.WARN)
        self.assertEqual(levels(sd.assess(readings(depth_valid=0.1)))['depth'], sd.FAIL)
        self.assertEqual(levels(sd.assess(readings(depth_valid=None)))['depth'], sd.FAIL)

    def test_what_the_demo_can_start_without_only_warns(self):
        found = readings(ldp_enabled=True, sweet=None)
        rows = sd.assess(found)
        self.assertEqual(levels(rows)['laser protection'], sd.WARN)
        self.assertEqual(levels(rows)['red sweet'], sd.WARN)
        self.assertTrue(quietly(sd.report, rows))
        far = sd.assess(readings(sweet=dict(px=(640, 200), range_mm=380.0)))
        self.assertEqual(levels(far)['red sweet'], sd.WARN)

    def test_no_frames_or_no_hand_model_fails(self):
        self.assertEqual(levels(sd.assess(readings(colour=False)))['colour frames'], sd.FAIL)
        self.assertEqual(levels(sd.assess(readings(hand_model=False)))['hand model'], sd.FAIL)


class DeliveryTests(unittest.TestCase):
    def test_runs_the_pick_hand_over_with_the_count(self):
        command = sd.deliver_command(sd.parse_args(['--count', '5']))
        self.assertEqual(command[1:7], ['-m', 'pc_client.handover.deliver', '--execute', '--pick',
                                        '--keep-going', '--count'])
        self.assertEqual(command[7], '5')
        self.assertNotIn('--squeeze', command)
        self.assertIn('--squeeze', sd.deliver_command(sd.parse_args(['--squeeze', '1.5'])))

    def test_arguments_are_bounded(self):
        for bad in (['--count', '0'], ['--count', '21'], ['--squeeze', '9'], ['--wait', '-1']):
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(io.StringIO()):
                    sd.parse_args(bad)
        self.assertEqual(sd.parse_args([]).count, sd.DEFAULT_COUNT)

    def test_types_move_once_and_waits_for_the_arm_after_ctrl_c(self):
        typed = []

        class Keys(object):
            def write(self, text):
                typed.append(text)

            def close(self):
                typed.append('<closed>')

        class Child(object):
            stdin = Keys()
            waits = 0

            def wait(self):
                Child.waits += 1
                if Child.waits == 1:
                    raise KeyboardInterrupt
                return 3
        code = quietly(sd.run_deliveries, ['deliver'], popen=lambda *a, **k: Child())
        self.assertEqual(code, 3)
        self.assertEqual(typed, ['MOVE\n', '<closed>'])
        self.assertEqual(Child.waits, 2)

    def test_enter_runs_another_group_a_number_sets_it_q_finishes(self):
        def answers(*typed):
            keys = list(typed)

            def ask(prompt):
                if not keys:
                    raise EOFError
                key = keys.pop(0)
                if isinstance(key, BaseException):
                    raise key
                return key
            return ask
        self.assertEqual(quietly(sd.ask_again, 10, ask=answers('')), 10)
        self.assertEqual(quietly(sd.ask_again, 10, ask=answers(' 5 ')), 5)
        self.assertEqual(quietly(sd.ask_again, 10, ask=answers('0', '21', 'x', 'Q')), None)
        self.assertEqual(quietly(sd.ask_again, 10, ask=answers(KeyboardInterrupt())), None)
        self.assertEqual(quietly(sd.ask_again, 10, ask=answers()), None)

    def test_groups_repeat_without_getting_ready_again(self):
        commands = []

        def run(command):
            commands.append(command[command.index('--count') + 1])
            return 0
        keys = iter(['', '7', 'q'])
        ready = mock.Mock(return_value=True)
        with mock.patch.object(sd, 'get_ready', ready), \
                mock.patch.object(sd, 'port_open', return_value=True):
            code = quietly(sd.main, ['--count', '3', '--no-ui'], ask=lambda prompt: next(keys), run=run)
        self.assertEqual(code, 0)
        self.assertEqual(commands, ['3', '3', '7'])
        self.assertEqual(ready.call_count, 1)

    def test_gets_ready_again_only_if_rosbridge_has_gone(self):
        ready = mock.Mock(side_effect=[True, False])
        with mock.patch.object(sd, 'get_ready', ready), \
                mock.patch.object(sd, 'port_open', return_value=False):
            code = quietly(sd.main, ['--no-ui'], ask=lambda prompt: '', run=lambda command: 0)
        self.assertEqual(code, 1)
        self.assertEqual(ready.call_count, 2)


class FakeParamiko(object):
    """Just enough of paramiko for connect_ssh: keys refused, the password accepted."""

    class SSHException(Exception):
        pass

    class AuthenticationException(SSHException):
        pass

    def __init__(self, known=True, key_ok=False, password='right'):
        self.known, self.key_ok, self.password = known, key_ok, password
        self.logins = []
        fake = self

        class Client(object):
            def load_host_keys(self, path):
                pass

            def set_missing_host_key_policy(self, policy):
                pass

            def get_host_keys(self):
                return SimpleNamespace(lookup=lambda host: {'ssh-ed25519': 'key'} if fake.known else None)

            def connect(self, host, username, password=None, **kwargs):
                fake.logins.append(password)
                if password is None and not fake.key_ok:
                    raise fake.AuthenticationException('no key accepted')
                if password is not None and password != fake.password:
                    raise fake.AuthenticationException('wrong password')

            def close(self):
                pass
        self.SSHClient = Client
        self.RejectPolicy = object


class FallbackTests(unittest.TestCase):
    def test_tries_this_pcs_keys_before_asking_for_the_password(self):
        asked = []
        fake = FakeParamiko(key_ok=True)
        sd.connect_ssh('car', 'jetson', ask_password=asked.append, ssh_module=fake)
        self.assertEqual((fake.logins, asked), ([None], []))
        fake = FakeParamiko(key_ok=False)
        sd.connect_ssh('car', 'jetson', ask_password=lambda prompt: 'right', ssh_module=fake)
        self.assertEqual(fake.logins, [None, 'right'])

    def test_a_wrong_password_or_an_unknown_car_is_an_error(self):
        with self.assertRaises(FakeParamiko.AuthenticationException):
            sd.connect_ssh('car', 'jetson', ask_password=lambda prompt: 'wrong',
                           ssh_module=FakeParamiko())
        with self.assertRaises(RuntimeError):
            sd.connect_ssh('car', 'jetson', ask_password=lambda prompt: 'right',
                           ssh_module=FakeParamiko(known=False))

    def test_sends_the_car_script_on_stdin_and_shows_its_output(self):
        sent, shown = [], []

        class Channel(object):
            def shutdown_write(self):
                sent.append('<eof>')

            def recv_exit_status(self):
                return 0

        class Stdin(object):
            channel = Channel()

            def write(self, text):
                sent.append(text)

        class Stdout(list):
            channel = Channel()

        class Ssh(object):
            def exec_command(self, command, timeout=None):
                sent.append(command)
                lines = ['rosbridge: started (try 1), pid 7\n', 'rosbridge: up\n']
                return Stdin(), Stdout(lines), None
        status = sd.run_services_script(Ssh(), out=shown.append)
        self.assertEqual(status, 0)
        self.assertEqual(sent[0], 'bash -s 2>&1')
        self.assertIn('ros2 launch orbbec_camera dabai_dcw2.launch.py', sent[1])
        self.assertNotIn(chr(13), sent[1])
        self.assertEqual(sent[2], '<eof>')
        self.assertEqual(shown, ['  car: rosbridge: started (try 1), pid 7', '  car: rosbridge: up'])

    def test_a_failed_login_is_reported_not_raised(self):
        def refuse(host, user):
            raise OSError('timed out')
        self.assertFalse(quietly(sd.start_from_pc, 'car', 'jetson', connect=refuse))
        closed = []
        ssh = SimpleNamespace(close=lambda: closed.append(True))
        self.assertTrue(quietly(sd.start_from_pc, 'car', 'jetson', connect=lambda h, u: ssh,
                                run=lambda s: 1))
        self.assertEqual(closed, [True])

    def test_falls_back_to_ssh_only_when_the_car_did_not_start_rosbridge(self):
        args = sd.parse_args(['--wait', '0'])
        with mock.patch.object(sd, 'wait_for', return_value=False),                 mock.patch.object(sd, 'start_from_pc', return_value=False) as fallback,                 mock.patch.object(sd.pick, 'Session') as session:
            self.assertFalse(quietly(sd.get_ready, args))
        fallback.assert_called_once_with('192.168.2.4', 'jetson')
        session.assert_not_called()
        with mock.patch.object(sd, 'wait_for', return_value=True),                 mock.patch.object(sd, 'start_from_pc') as fallback,                 mock.patch.object(sd.pick, 'Session', side_effect=RuntimeError('stop here')):
            with self.assertRaises(RuntimeError):
                quietly(sd.get_ready, args)
        fallback.assert_not_called()


class CarScriptTests(unittest.TestCase):
    def test_boot_home_matches_the_demo_and_can_only_claim_once(self):
        self.assertEqual(boot_home.HOME_POSE, sd.arm_control.HOME_POSE)
        self.assertEqual(boot_home.HOMING_TIME_MS, sd.arm_control.HOMING_TIME_MS)
        self.assertEqual(boot_home.TOPIC, sd.arm_control.COMMAND_TOPIC)
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'sent'
            self.assertFalse(boot_home.claim_boot(marker, boot_home.BOOT_WINDOW_S))
            self.assertTrue(boot_home.claim_boot(marker, 35))
            self.assertFalse(boot_home.claim_boot(marker, 36))

    def test_boot_home_requires_one_local_controller(self):
        node = mock.Mock()
        node.get_name.return_value = 'home'
        gid = bytes.fromhex('01 0f f2 9c 33 0e')
        controller = SimpleNamespace(node_name='YB_Node', endpoint_gid=gid)
        local = SimpleNamespace(node_name='home', endpoint_gid=gid[:4] + b'xx')
        node.get_publishers_info_by_topic.return_value = [local]
        with mock.patch.object(Path, 'read_text', return_value='micro_ros_agent\n') as read:
            for readers in ([], [controller, controller]):
                node.get_subscriptions_info_by_topic.return_value = readers
                self.assertFalse(boot_home.local_controller(node))
            node.get_subscriptions_info_by_topic.return_value = [controller]
            self.assertTrue(boot_home.local_controller(node))
            local.endpoint_gid = bytes.fromhex('01 0f ff ff 33 0e')
            self.assertFalse(boot_home.local_controller(node))
            # An agent started before the network keeps the loopback host id,
            # which matches no later node; its PID must still be the agent's.
            controller.endpoint_gid = bytes.fromhex('01 0f 7f 01 33 0e')
            self.assertTrue(boot_home.local_controller(node))
            read.return_value = 'another_process'
            self.assertFalse(boot_home.local_controller(node))
            controller.endpoint_gid = local.endpoint_gid = gid
            self.assertFalse(boot_home.local_controller(node))

    def test_the_car_starts_what_the_collector_starts(self):
        script = (REPO / 'jetson' / 'autostart' / 'rosmaster_demo_services.sh').read_text()
        session = (REPO / 'pc_client' / 'red_rl' / 'run_session.py').read_text()
        for launch in ('ros2 launch m3pro_arm_bringup rosbridge.launch.py',
                       'ros2 launch orbbec_camera dabai_dcw2.launch.py',
                       'camera_name:=high_camera color_width:=1280 color_height:=720'):
            self.assertIn(launch, script)
            self.assertIn(launch, session)
        installer = (REPO / 'jetson' / 'autostart' / 'install.sh').read_text()
        self.assertIn('@reboot', installer)
        self.assertIn('--remove', installer)


if __name__ == '__main__':
    unittest.main()
