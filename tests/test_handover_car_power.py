import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pc_client.handover import car_link
from pc_client.handover import car_power as cp

REPO = Path(__file__).resolve().parents[1]


def quietly(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class FakeSsh(object):
    """Answers exec_command from `respond(command, stdin_text) -> (status, output)`."""

    def __init__(self, respond):
        self.respond = respond
        self.commands = []
        self.closed = False

    def exec_command(self, command, timeout=None):
        fake = self
        typed = []

        class Channel(object):
            def shutdown_write(self):
                pass

            def recv_exit_status(self):
                return fake.result[0]

        class Stdin(object):
            channel = Channel()

            def write(self, text):
                typed.append(text)

            def flush(self):
                pass

        class Stdout(object):
            channel = Channel()

            def read(self):
                fake.commands.append((command, ''.join(typed)))
                fake.result = fake.respond(command, ''.join(typed))
                return fake.result[1].encode('utf-8')
        return Stdin(), Stdout(), None

    def close(self):
        self.closed = True


def polls(limit=50):
    """A wait_for that just polls `ready` up to `limit` times, without sleeping."""
    def wait_for(ready, timeout, what, **kwargs):
        return any(ready() for _ in range(limit))
    return wait_for


class LinkTests(unittest.TestCase):
    def test_only_a_real_reply_counts_as_a_ping(self):
        def answer(stdout, code=0):
            return lambda command, **kwargs: SimpleNamespace(returncode=code, stdout=stdout)
        self.assertTrue(car_link.pinged('car', run=answer(b'Reply from car: bytes=32 TTL=64')))
        self.assertFalse(car_link.pinged('car', run=answer(b'Destination host unreachable.')))
        self.assertFalse(car_link.pinged('car', run=answer(b'', code=1)))

        def broken(command, **kwargs):
            raise OSError('no ping')
        self.assertFalse(car_link.pinged('car', run=broken))

    def test_a_car_still_booting_is_tried_again_but_a_wrong_password_is_not(self):
        class SSHException(Exception):
            pass

        class AuthenticationException(SSHException):
            pass
        fake = SimpleNamespace(SSHException=SSHException,
                               AuthenticationException=AuthenticationException)
        failures = [ConnectionAbortedError('reset'), SSHException('no banner')]
        tries, now = [], [0.0]

        def connect(host, user, ask_password):
            tries.append(host)
            if failures:
                raise failures.pop(0)
            return 'ssh'

        def sleep(seconds):
            now[0] += seconds
        self.assertEqual(car_link.connect_when_ready('car', 'jetson', connect=connect,
                                                     ssh_module=fake, clock=lambda: now[0],
                                                     sleep=sleep), 'ssh')
        self.assertEqual(len(tries), 3)

        def refused(host, user, ask_password):
            tries.append(host)
            raise AuthenticationException('bad password')
        del tries[:]
        with self.assertRaises(AuthenticationException):
            car_link.connect_when_ready('car', 'jetson', connect=refused, ssh_module=fake,
                                        clock=lambda: now[0], sleep=sleep)
        self.assertEqual(len(tries), 1)

        def booting(host, user, ask_password):
            raise ConnectionRefusedError('not yet')
        with self.assertRaises(ConnectionRefusedError):
            car_link.connect_when_ready('car', 'jetson', timeout=30, connect=booting,
                                        ssh_module=fake, clock=lambda: now[0], sleep=sleep)

    def test_sudo_gets_the_password_on_stdin_ahead_of_the_input(self):
        ssh = FakeSsh(lambda command, typed: (0, 'done'))
        self.assertEqual(car_link.sudo(ssh, 'true', 'pw', stdin_text='more'), (0, 'done'))
        self.assertEqual(ssh.commands, [("sudo -S -p '' true 2>&1", 'pw\nmore')])


class LoginTests(unittest.TestCase):
    ARGS = SimpleNamespace(host='car', user='jetson')

    def test_asks_once_and_checks_sudo(self):
        asked = []
        ssh = FakeSsh(lambda command, typed: (0, ''))
        got, password = cp.login(self.ARGS, ask_password=lambda p: asked.append(p) or 'pw',
                                 connect=lambda host, user, ask_password: ssh)
        self.assertIs(got, ssh)
        self.assertEqual((password, len(asked)), ('pw', 1))

    def test_a_password_sudo_refuses_stops_with_the_link_closed(self):
        ssh = FakeSsh(lambda command, typed: (1, 'Sorry, try again.'))
        with self.assertRaises(RuntimeError):
            cp.login(self.ARGS, ask_password=lambda p: 'bad',
                     connect=lambda host, user, ask_password: ssh)
        self.assertTrue(ssh.closed)


class PowerTests(unittest.TestCase):
    def test_off_needs_ssh_closed_and_pings_gone(self):
        pings = iter([True, True, False, False, False])
        self.assertTrue(cp.wait_until_off('car', out=lambda line: None,
                                          port_open=lambda host, port: False,
                                          pinged=lambda host: next(pings),
                                          wait_for=polls(), sleep=lambda s: None))
        self.assertFalse(cp.wait_until_off('car', out=lambda line: None,
                                           port_open=lambda host, port: True,
                                           pinged=lambda host: False,
                                           wait_for=polls(), sleep=lambda s: None))
        self.assertFalse(cp.wait_until_off('car', out=lambda line: None,
                                           port_open=lambda host, port: False,
                                           pinged=lambda host: True,
                                           wait_for=polls(), sleep=lambda s: None))

    def test_a_link_dropping_as_the_car_goes_down_is_not_a_refusal(self):
        class Dropped(FakeSsh):
            def exec_command(self, command, timeout=None):
                raise EOFError('closed')
        ssh = Dropped(None)
        self.assertTrue(quietly(cp.power, ssh, 'poweroff', 'pw'))
        self.assertTrue(ssh.closed)
        refused = FakeSsh(lambda command, typed: (1, 'not allowed'))
        self.assertFalse(quietly(cp.power, refused, 'poweroff', 'pw'))
        self.assertIn('systemctl poweroff', refused.commands[0][0])


class FsckTests(unittest.TestCase):
    ARGS = SimpleNamespace(host='car', user='jetson')
    STATE = 'root=/dev/nvme0n1p1\nfstype=ext4\nerrors={}\nefi=vfat\nused=95%\nup=60\n'

    def respond(self, errors='11', log='e2fsck exit 1 (0 clean, 1 errors fixed, ...)\n'):
        def answer(command, typed):
            if command.startswith('root='):
                return 0, self.STATE.format(errors)
            if command.startswith('cat > '):
                return 0, '{}\n'.format(len(typed.encode('utf-8')))
            if command == 'cat /boot/efi/rosmaster-fsck-kmsg.log':
                return 0, '[  1.0] kernel line\n'
            if command.startswith('cat /boot/efi'):
                return 0, log
            return 0, 'Running as unit: rosmaster-fsck-root.service'
        return answer

    def test_stops_before_anything_on_another_layout_or_without_fsck_typed(self):
        ssh = FakeSsh(lambda command, typed: (0, self.STATE.replace('ext4', 'xfs').format(0)))
        self.assertEqual(quietly(cp.fsck, self.ARGS, ssh, 'pw', confirm=lambda p: 'FSCK'), 1)
        ssh = FakeSsh(self.respond())
        self.assertEqual(quietly(cp.fsck, self.ARGS, ssh, 'pw', confirm=lambda p: 'no'), 0)
        self.assertEqual(len(ssh.commands), 1)          # only the read-only state
        self.assertTrue(ssh.closed)

    def test_runs_the_script_from_ram_waits_and_keeps_the_log(self):
        first, second = FakeSsh(self.respond('11')), FakeSsh(self.respond('0'))
        with tempfile.TemporaryDirectory() as folder:
            code = quietly(cp.fsck, self.ARGS, first, 'pw', confirm=lambda p: 'FSCK',
                           wait_for=lambda ready, timeout, what, **k: True,
                           port_open=lambda host, port: True,
                           connect=lambda args, password: second,
                           out_root=folder, sleep=lambda s: None)
            logs = list(Path(folder).glob('*/rosmaster-fsck.log'))
            self.assertEqual(len(logs), 1)
            self.assertIn('e2fsck exit 1', logs[0].read_text(encoding='utf-8'))
            self.assertTrue((logs[0].parent / 'rosmaster-fsck-kmsg.log').is_file())
        self.assertEqual(code, 0)
        copy, launch = first.commands[1], first.commands[2]
        self.assertTrue(copy[0].startswith('cat > /dev/shm/'))
        self.assertIn('e2fsck -f -y', copy[1])
        self.assertIn('-p IgnoreOnIsolate=yes', launch[0])
        self.assertIn('-E ROSMASTER_FSCK=yes', launch[0])
        self.assertTrue(launch[1].startswith('pw\n'))
        self.assertTrue(first.closed and second.closed)

    def test_a_check_that_never_ran_is_not_reported_as_done(self):
        first = FakeSsh(self.respond('11'))
        second = FakeSsh(self.respond('11', log='remount read-only failed (attempt 1)\n'))
        with tempfile.TemporaryDirectory() as folder:
            lines = []
            code = cp.fsck(self.ARGS, first, 'pw', out=lines.append, confirm=lambda p: 'FSCK',
                           wait_for=lambda ready, timeout, what, **k: True,
                           port_open=lambda host, port: True,
                           connect=lambda args, password: second,
                           out_root=folder, sleep=lambda s: None)
        self.assertEqual(code, 1)
        self.assertIn('nothing was repaired', lines[-1])

    def test_the_car_script_never_checks_a_read_write_root(self):
        script = (REPO / 'jetson' / 'maintenance' / 'fsck_root.sh').read_text()
        self.assertIn('ROSMASTER_FSCK', script)
        isolate = script.index('systemctl isolate emergency.target')
        for before in ('--kill-who=all --signal=SIGTERM cron.service',
                       'journalctl --relinquish-var', 'ExecStart=/bin/sleep infinity',
                       'systemctl daemon-reload'):
            self.assertLess(script.index(before), isolate)
        code = [line for line in script.splitlines() if not line.lstrip().startswith('#')]
        self.assertFalse([line for line in code if 'killall' in line])
        self.assertIn('[ "$sid" = "$MY_SID" ] && continue', script)
        self.assertIn('swapoff', script)
        self.assertIn('mount -o remount,ro /', script)
        self.assertLess(script.index('if ! root_is_ro'), script.index('e2fsck -f -y "$ROOT_DEV"'))
        self.assertIn('/boot/efi/rosmaster-fsck.log', script)
        self.assertEqual(cp.parse_args(['fsck']).action, 'fsck')


if __name__ == '__main__':
    unittest.main()
