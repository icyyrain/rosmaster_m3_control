import asyncio
import base64
import contextlib
import io
import json
import os
import socket
import struct
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

from pc_client.handover import live
from pc_client.handover import live_hub as hub_module

import arm_control
import kinematics

HOME = list(arm_control.HOME_POSE)
JPEG = b'\xff\xd8\xff\xe0fake-jpeg\xff\xd9'


class Recorder(live.NullFeed):
    """A feed that keeps what it is told."""

    def __init__(self):
        self.events, self.frames, self.arms = [], [], []

    def phase(self, key, text=None, hint=None, **extra):
        self.events.append(('phase', key))

    def hint(self, key, text):
        self.events.append(('hint', key))

    def round(self, number, count, delivered):
        self.events.append(('round', number, count, delivered))

    def arm(self, pose, time_ms):
        self.arms.append((list(pose), time_ms))

    def frame_b64(self, data):
        self.frames.append(data)


class StateTests(unittest.TestCase):
    def test_joints_are_unknown_until_the_first_move_ends_then_follow_each_command(self):
        state = hub_module.LiveState(clock=lambda: 0.0)
        self.assertIsNone(state.joints(0.0))
        state.command(HOME, 3000, t=0.0)
        self.assertIsNone(state.joints(1.0))           # from wherever it was
        self.assertTrue(state.moving(1.0))
        self.assertEqual(state.joints(3.0), [float(v) for v in HOME])
        self.assertFalse(state.moving(3.5))
        target = [60, 100, 20, 0, 90, 150]
        state.command(target, 1000, t=10.0)
        self.assertEqual(state.joints(10.5), [75.0, 110.0, 10.0, 0.0, 90.0, 120.0])
        state.command(HOME, 1000, t=10.5)               # sent mid-move: starts from the estimate
        self.assertEqual(state.arm_from, [75.0, 110.0, 10.0, 0.0, 90.0, 120.0])
        self.assertEqual(state.joints(12.0), [float(v) for v in HOME])

    def test_a_phase_replaces_the_hint_and_countdown_a_hint_alone_does_not(self):
        state = hub_module.LiveState(clock=lambda: 5.0)
        state.apply(dict(event='status', phase=dict(key='next_sweet', text='放糖'),
                         countdown_until=25.0))
        state.apply(dict(event='status', hint=dict(key='no_hand', text='伸手')))
        self.assertEqual((state.phase['key'], state.hint['key'], state.countdown_until),
                         ('next_sweet', 'no_hand', 25.0))
        state.apply(dict(event='status', phase=dict(key='watching', text='等手')))
        self.assertEqual((state.hint, state.countdown_until), (None, None))
        self.assertEqual(state.snapshot()['headline'], '等手')
        state.apply(dict(event='status', hint=dict(key='too_far', text='近一点'),
                         round=dict(number=2, count=10, delivered=1)))
        snapshot = state.snapshot()
        self.assertEqual((snapshot['headline'], snapshot['round']['number']), ('近一点', 2))
        self.assertFalse(state.apply(dict(event='nonsense')))

    def test_idle_until_a_demo_says_otherwise_and_back_to_idle_if_it_goes_mid_run(self):
        state = hub_module.LiveState(clock=lambda: 0.0)
        snapshot = state.snapshot()
        self.assertEqual((snapshot['phase']['key'], snapshot['headline'], snapshot['demo']),
                         ('idle', live.PHASES['idle'], dict(connected=False)))
        state.demo_connected = True
        state.apply(dict(event='status', phase=dict(key='delivering', text='糖来了'),
                         round=dict(number=3, count=10, delivered=2),
                         checks=[dict(name='深度', level='ok', detail='')]))
        state.demo_gone()                               # Ctrl+C, a crash: not a resting phase
        snapshot = state.snapshot()
        self.assertEqual((snapshot['phase']['key'], snapshot['round'], snapshot['checks']),
                         ('idle', None, []))
        self.assertFalse(snapshot['demo']['connected'])
        state.apply(dict(event='status', phase=dict(key='finished', text='演示结束，谢谢观看'),
                         round=dict(number=10, count=10, delivered=9)))
        state.demo_gone()                               # finished: the audience keeps seeing it
        snapshot = state.snapshot()
        self.assertEqual((snapshot['phase']['key'], snapshot['round']['delivered']), ('finished', 9))

    def test_a_new_phase_drops_the_last_message(self):
        state = hub_module.LiveState(clock=lambda: 0.0)
        state.apply(dict(event='status', phase=dict(key='failed', text='暂停'), message='no camera'))
        self.assertEqual(state.message, 'no camera')
        state.apply(dict(event='status', phase=dict(key='starting', text='准备中'), round=None,
                         checks=[]))
        self.assertEqual((state.message, state.round, state.checks), (None, None, []))

    def test_the_arm_view_at_home(self):
        state = hub_module.LiveState(clock=lambda: 10.0)
        state.apply(dict(event='arm', pose=HOME, time_ms=3000, t=0.0))
        arm = state.snapshot()['arm']
        self.assertTrue(arm['known'] and arm['estimated'])
        self.assertEqual(arm['from_home_deg'], [0.0] * 6)
        self.assertEqual(arm['yaw_deg'], 0.0)
        self.assertEqual(arm['gripper_open'], 0.6)         # 90 between open 30 and closed 180
        self.assertEqual(len(arm['side_mm']), 7)
        tip = kinematics.gripper_mm(HOME)
        self.assertAlmostEqual(arm['side_mm'][-1][0], tip[0], delta=0.2)
        self.assertAlmostEqual(arm['side_mm'][-1][1], tip[2], delta=0.2)
        turned = list(HOME)
        turned[0] = 60
        state.apply(dict(event='arm', pose=turned, time_ms=0, t=10.0))
        arm = state.snapshot()['arm']
        self.assertEqual(arm['yaw_deg'], 30.0)             # J1 < 90 turns left (positive yaw)
        self.assertAlmostEqual(arm['side_mm'][-1][0], tip[0], delta=3.0)  # same reach, turned

    def test_video_goes_stale(self):
        now = [0.0]
        state = hub_module.LiveState(clock=lambda: now[0])
        for i in range(11):
            state.add_frame(i * 0.1)
        self.assertTrue(state.video_live(1.5))
        self.assertAlmostEqual(state.fps(1.5), 10.0, places=1)
        self.assertFalse(state.video_live(1.0 + hub_module.VIDEO_STALE_S + 0.1))


class WebSocketTests(unittest.TestCase):
    def test_accept_key_matches_the_rfc_example(self):
        self.assertEqual(hub_module.accept_key('dGhlIHNhbXBsZSBub25jZQ=='),
                         's3pPLMBiTxaQ9kYGzzhZRbK+xOo=')

    def test_frame_lengths(self):
        self.assertEqual(hub_module.ws_frame(b'x' * 125)[:2], b'\x81\x7d')
        self.assertEqual(hub_module.ws_frame(b'x' * 126, hub_module.OP_BINARY)[:4],
                         b'\x82\x7e\x00\x7e')
        long = hub_module.ws_frame(b'x' * 70000)
        self.assertEqual(long[:2], b'\x81\x7f')
        self.assertEqual(struct.unpack('>Q', long[2:10])[0], 70000)

    def test_reads_a_masked_client_frame(self):
        async def read():
            reader = asyncio.StreamReader()
            mask = b'\x01\x02\x03\x04'
            payload = b'bye'
            reader.feed_data(bytes([0x88, 0x80 | len(payload)]) + mask
                             + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
            return await hub_module.read_ws_frame(reader)
        self.assertEqual(asyncio.run(read()), (hub_module.OP_CLOSE, b'bye'))


def ws_connect(port, path):
    sock = socket.create_connection(('127.0.0.1', port), timeout=5)
    key = base64.b64encode(os.urandom(16)).decode()
    sock.sendall('GET {} HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n'
                 'Connection: Upgrade\r\nSec-WebSocket-Key: {}\r\n'
                 'Sec-WebSocket-Version: 13\r\n\r\n'.format(path, key).encode())
    head = b''
    while b'\r\n\r\n' not in head:
        head += sock.recv(1)
    assert b' 101 ' in head and hub_module.accept_key(key).encode() in head, head
    return sock


def recv_exact(sock, size):
    data = b''
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise EOFError
        data += chunk
    return data


def ws_read(sock):
    first, second = recv_exact(sock, 2)
    size = second & 0x7F
    if size == 126:
        size = struct.unpack('>H', recv_exact(sock, 2))[0]
    elif size == 127:
        size = struct.unpack('>Q', recv_exact(sock, 8))[0]
    return first & 0x0F, recv_exact(sock, size)


class HubTests(unittest.TestCase):
    def setUp(self):
        self.hub = hub_module.HubThread('127.0.0.1', 0, 0).start()
        self.base = 'http://127.0.0.1:{}'.format(self.hub.http_port)
        self.feed = live.LiveFeed(self.hub.ingest_port, retry_s=0.1)

    def tearDown(self):
        self.feed.close()
        self.hub.stop()

    def state(self):
        with urllib.request.urlopen(self.base + '/api/state', timeout=5) as reply:
            return json.loads(reply.read().decode('utf-8'))

    def wait_for(self, check, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if check():
                return True
            time.sleep(0.05)
        return False

    def test_what_the_demo_sends_reaches_every_kind_of_viewer(self):
        self.feed.phase('watching')
        self.feed.hint('no_hand', '请把手心朝上伸过来')
        self.feed.round(1, 10, 0)
        self.feed.arm(HOME, 0)
        self.feed.frame_b64(base64.b64encode(JPEG).decode())
        self.assertTrue(self.feed.flush(5.0))
        self.assertTrue(self.wait_for(lambda: self.state()['video']['frames'] == 1))
        state = self.state()
        self.assertEqual(state['headline'], '请把手心朝上伸过来')
        self.assertEqual(state['phase']['key'], 'watching')
        self.assertEqual(state['round'], dict(number=1, count=10, delivered=0))
        self.assertEqual(state['arm']['joints_deg'], [float(v) for v in HOME])

        status = ws_connect(self.hub.http_port, '/ws/status')
        opcode, data = ws_read(status)
        self.assertEqual(opcode, hub_module.OP_TEXT)
        self.assertEqual(json.loads(data.decode('utf-8'))['phase']['key'], 'watching')
        self.feed.phase('delivering')
        opcode, data = ws_read(status)
        self.assertEqual(json.loads(data.decode('utf-8'))['headline'], live.PHASES['delivering'])
        status.close()

        video = ws_connect(self.hub.http_port, '/ws/video')
        self.assertEqual(ws_read(video), (hub_module.OP_BINARY, JPEG))     # the latest at once
        self.feed.frame_jpeg(JPEG + b'2')
        self.assertEqual(ws_read(video), (hub_module.OP_BINARY, JPEG + b'2'))
        video.sendall(bytes([0x88, 0x80]) + b'\x00\x00\x00\x00')            # close
        self.assertEqual(ws_read(video)[0], hub_module.OP_CLOSE)
        video.close()

        mjpeg = socket.create_connection(('127.0.0.1', self.hub.http_port), timeout=5)
        mjpeg.sendall(b'GET /video.mjpg HTTP/1.1\r\nHost: localhost\r\n\r\n')
        received = b''
        while JPEG + b'2' not in received:
            received += mjpeg.recv(4096)
        self.assertIn(b'multipart/x-mixed-replace; boundary=frame', received)
        mjpeg.close()

        with urllib.request.urlopen(self.base + '/', timeout=5) as reply:
            self.assertIn('机械臂递糖演示', reply.read().decode('utf-8'))
        with self.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(self.base + '/nothing', timeout=5)

    def test_waits_idle_before_the_demo_and_goes_back_to_idle_when_it_vanishes(self):
        with socket.create_connection(('127.0.0.1', self.hub.ingest_port), timeout=5):
            pass                                        # ensure_hub's probe: not a demo
        time.sleep(0.2)
        state = self.state()
        self.assertEqual((state['phase']['key'], state['demo']['connected']), ('idle', False))
        self.feed.phase('delivering')
        self.feed.round(3, 10, 2)
        self.assertTrue(self.feed.flush(5.0))
        self.assertTrue(self.wait_for(lambda: self.state()['demo']['connected']))
        self.assertEqual(self.state()['phase']['key'], 'delivering')
        self.feed.close()                               # gone mid-run
        self.assertTrue(self.wait_for(lambda: self.state()['phase']['key'] == 'idle'))
        state = self.state()
        self.assertEqual((state['round'], state['demo']['connected']), (None, False))

        second = live.LiveFeed(self.hub.ingest_port, retry_s=0.1)
        second.phase('finished')
        second.close(timeout=2.0)
        self.assertTrue(self.wait_for(lambda: not self.state()['demo']['connected']))
        self.assertEqual(self.state()['phase']['key'], 'finished')

    def test_a_status_viewer_hears_of_every_change_while_the_arm_moves(self):
        status = ws_connect(self.hub.http_port, '/ws/status')
        ws_read(status)
        self.feed.arm(HOME, 0)
        self.feed.arm([60] + HOME[1:], 600)
        seen, deadline = [], time.time() + 3.0
        while time.time() < deadline:
            arm = json.loads(ws_read(status)[1].decode('utf-8'))['arm']
            if arm['known']:
                seen.append(arm['joints_deg'][0])
            if seen and seen[-1] == 60.0 and not arm['moving']:
                break
        status.close()
        between = [v for v in seen if 60.0 < v < 90.0]
        self.assertGreaterEqual(len(between), 2)       # ticks while moving, not just ends
        self.assertEqual(seen[-1], 60.0)


class CommandLineTests(unittest.TestCase):
    def run_main(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = hub_module.main(argv)
        return code, out.getvalue()

    def test_a_second_start_only_opens_the_page(self):
        opened = []
        with mock.patch.object(hub_module, 'listening', lambda port, *a, **k: True), \
                mock.patch.object(hub_module.webbrowser, 'open', opened.append):
            code, out = self.run_main(['--open'])
        self.assertEqual((code, opened), (0, ['http://localhost:8765/']))
        self.assertIn('already running', out)

    def test_a_port_in_use_is_said_plainly(self):
        with mock.patch.object(hub_module, 'listening', lambda port, *a, **k: False), \
                mock.patch.object(hub_module, 'HubThread', side_effect=OSError('in use')):
            code, out = self.run_main([])
        self.assertEqual(code, 1)
        self.assertIn('--port', out)

    def test_no_browser_is_not_an_error(self):
        def broken(url):
            raise RuntimeError('no browser')
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hub_module.open_page('http://localhost:8765/', opener=broken)
        self.assertIn('by hand', out.getvalue())


class FeedTests(unittest.TestCase):
    def test_with_no_hub_nothing_blocks_or_fails(self):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]               # nothing listens there afterwards
        feed = live.LiveFeed(port, retry_s=0.05)
        start = time.time()
        for _ in range(1000):
            feed.phase('picking')
            feed.frame_b64('AAAA')
        feed.close(timeout=0.5)
        self.assertLess(time.time() - start, 3.0)
        self.assertLessEqual(len(feed._events), live.MAX_EVENTS)

    def test_from_env_only_with_a_port(self):
        self.assertIs(type(live.from_env({})), live.NullFeed)
        self.assertIs(type(live.from_env({live.ENV_PORT: 'nope'})), live.NullFeed)
        feed = live.from_env({live.ENV_PORT: '1'})
        self.assertIsInstance(feed, live.LiveFeed)
        feed.close(timeout=0.1)

    def test_installed_feed_hears_every_published_arm_command(self):
        recorder = live.install(Recorder())
        try:
            class Topic(object):
                def publish(self, message):
                    pass
            link = arm_control.ArmLink(None, False)
            self.assertFalse(link.send(HOME, 3000))      # not executing: nothing to show
            link.execute, link.topic = True, Topic()
            self.assertTrue(link.send(HOME, 3000))
            self.assertEqual(recorder.arms, [(HOME, 3000)])
        finally:
            live.uninstall()
        self.assertNotIn(recorder.arm, arm_control._send_listeners)

    def test_a_failing_listener_never_stops_the_arm(self):
        def broken(pose, time_ms):
            raise RuntimeError('screen gone')
        arm_control.add_send_listener(broken)
        try:
            class Topic(object):
                def publish(self, message):
                    pass
            link = arm_control.ArmLink(None, False)
            link.execute, link.topic = True, Topic()
            self.assertTrue(link.send(HOME, 100))
        finally:
            arm_control.remove_send_listener(broken)

    def test_frames_go_on_to_the_feed_after_the_recorder(self):
        class Streams(object):
            colour_sink = None
        got, recorder = [], Recorder()
        streams = Streams()
        streams.colour_sink = got.append
        live.attach_streams(streams, recorder)
        streams.colour_sink('frame')
        self.assertEqual((got, recorder.frames), (['frame'], ['frame']))


if __name__ == '__main__':
    unittest.main()
