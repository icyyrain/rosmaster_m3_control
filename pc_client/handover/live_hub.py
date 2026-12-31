#!/usr/bin/env python3

"""The demo's screen server: a web page, plus the same data for any other UI.

    python -m pc_client.handover.live_hub            # serve http://localhost:8765/
    python -m pc_client.handover.live_hub --open     # and open it in the browser (start-screen.cmd)
    python -m pc_client.handover.live_hub --fake     # with made-up data, no car needed
    python -m pc_client.handover.live_hub --host 0.0.0.0   # reachable from other machines

Started on its own (start-screen.cmd) the page is there before the demo and
stays between runs: it shows the idle text until a demo program connects, and
goes back to it if they all go without saying they have finished. start_demo
sends to a hub already running here; with none, it starts one inside itself
(see --ui-port there), which goes when start_demo does.

Served on the HTTP port (docs/LIVE_API.md has the details):

    GET /             the page (pc_client/handover/webui/index.html)
    GET /api/state    the current state, JSON
    GET /video.mjpg   the camera, MJPEG (a browser <img>, VLC, OpenCV)
    WS  /ws/status    the state as JSON text messages: one now, then one per change
                      (10 per second while the arm moves)
    WS  /ws/video     the camera as binary messages, one JPEG each

The demo programs send to the ingest port (HTTP port + 1, 127.0.0.1 only):
see live.py. The arm has no position feedback, so the joint angles here are
where it was told to go, interpolated over each command's move time from the
last estimate; they are known once the first command (HOME) has finished.

Standard library only (asyncio), so nothing needs installing.
"""

import argparse
import asyncio
import webbrowser
import base64
import collections
import hashlib
import json
import math
import socket
import struct
import threading
import time
from pathlib import Path

import arm_control
import kinematics
from pc_client.handover import live

PAGE = Path(__file__).resolve().parent / 'webui' / 'index.html'
JOINT_NAMES = ['J1：底座旋转', 'J2：大臂', 'J3：小臂', 'J4：腕部俯仰', 'J5：腕部旋转', 'J6：夹爪']
# The physical J1 servo turns opposite to the URDF (larger command turns right;
# see deliver.J1_SERVO_SIGN and reach_candy.J_ALIGN).
J1_SERVO_SIGN = -1
VIDEO_STALE_S = 2.0
TICK_S = 0.1
MAX_INGEST_BYTES = 8 * 1024 * 1024
MAX_CLIENT_FRAME = 64 * 1024
WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'
# Where the screen may stay once the demo programs have gone; from any other
# phase it goes back to idle (the demo was stopped or crashed).
RESTING_PHASES = ('idle', 'finished', 'failed', 'group_done')
OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG = 0x1, 0x2, 0x8, 0x9, 0xA


# ---- the state ------------------------------------------------------------------------------

def _round_list(values, digits=1):
    return None if values is None else [round(float(v), digits) for v in values]


class LiveState(object):
    """What the demo last said, and where the arm should be by now."""

    def __init__(self, clock=time.time):
        self.clock = clock
        self.seq = 0
        self.phase = idle_phase()
        self.demo_connected = False
        self.hint = None
        self.round = None
        self.checks = []
        self.message = None
        self.countdown_until = None
        self.arm_from = None            # estimate when the last command was sent; None: unknown
        self.arm_to = None
        self.arm_t0 = None
        self.arm_ms = 0
        self.frame_times = collections.deque(maxlen=20)
        self.frames = 0

    def apply(self, event):
        kind = event.get('event')
        if kind == 'status':
            if 'phase' in event:
                self.phase = event['phase']
                self.hint = event.get('hint')
                self.countdown_until = event.get('countdown_until')
                self.message = event.get('message')
            elif 'hint' in event:
                self.hint = event['hint']
            for key in ('round', 'checks', 'message'):
                if key in event:
                    setattr(self, key, event[key])
        elif kind == 'arm':
            self.command(event['pose'], event.get('time_ms', 0), event.get('t'))
        else:
            return False
        self.seq += 1
        return True

    def demo_gone(self):
        """The demo programs have all disconnected: back to idle unless they said they were done."""
        self.demo_connected = False
        if (self.phase or {}).get('key') not in RESTING_PHASES:
            self.phase, self.round, self.checks = idle_phase(), None, []
        self.hint = self.countdown_until = self.message = None
        self.seq += 1

    def command(self, pose, time_ms, t=None):
        t = self.clock() if t is None else float(t)
        self.arm_from = self.joints(t)
        self.arm_to = [float(v) for v in pose]
        self.arm_t0 = t
        self.arm_ms = max(0.0, float(time_ms))

    def progress(self, t):
        if self.arm_to is None:
            return None
        if self.arm_ms <= 0:
            return 1.0
        return min(1.0, max(0.0, (t - self.arm_t0) * 1000.0 / self.arm_ms))

    def joints(self, t):
        """Estimated servo degrees at `t`, or None while the start is unknown."""
        progress = self.progress(t)
        if progress is None:
            return None
        if self.arm_from is None:
            return list(self.arm_to) if progress >= 1.0 else None
        return [a + (b - a) * progress for a, b in zip(self.arm_from, self.arm_to)]

    def moving(self, t):
        progress = self.progress(t)
        return progress is not None and progress < 1.0

    def add_frame(self, t=None):
        self.frame_times.append(self.clock() if t is None else t)
        self.frames += 1

    def video_live(self, t):
        return bool(self.frame_times) and t - self.frame_times[-1] <= VIDEO_STALE_S

    def fps(self, t):
        if len(self.frame_times) < 2 or not self.video_live(t):
            return 0.0
        span = self.frame_times[-1] - self.frame_times[0]
        return round((len(self.frame_times) - 1) / span, 1) if span > 0 else 0.0

    def arm_view(self, t):
        joints = self.joints(t)
        view = dict(known=joints is not None, moving=self.moving(t), estimated=True,
                    names=JOINT_NAMES, home_deg=list(arm_control.HOME_POSE),
                    joints_deg=_round_list(joints), target_deg=_round_list(self.arm_to),
                    from_home_deg=None, gripper_open=None, yaw_deg=None, side_mm=None)
        if joints is not None:
            view['from_home_deg'] = [round(j - h, 1) for j, h in zip(joints, arm_control.HOME_POSE)]
            span = float(arm_control.GRIPPER_CLOSED - arm_control.GRIPPER_OPEN)
            view['gripper_open'] = round(min(1.0, max(0.0, (arm_control.GRIPPER_CLOSED - joints[5])
                                                      / span)), 2)
            urdf_yaw = math.radians(joints[0] - kinematics.SERVO_ZERO_DEG)
            view['yaw_deg'] = round(J1_SERVO_SIGN * math.degrees(urdf_yaw), 1) + 0.0
            # Side view in the arm's own plane, measured along its heading from the
            # turntable axis (34 mm ahead of base_link), so turning does not shorten it.
            # chain_points_mm uses the URDF sign, so un-rotate with urdf_yaw.
            cos, sin = math.cos(urdf_yaw), math.sin(urdf_yaw)
            points = kinematics.chain_points_mm(joints)
            ax, ay = float(points[1][0]), float(points[1][1])
            view['side_mm'] = [[round(ax + (float(p[0]) - ax) * cos + (float(p[1]) - ay) * sin, 1),
                                round(float(p[2]), 1)] for p in points]
        return view

    def snapshot(self, t=None):
        t = self.clock() if t is None else t
        headline = (self.hint or {}).get('text') or (self.phase or {}).get('text') or ''
        return dict(type='state', seq=self.seq, time=round(t, 3), phase=self.phase,
                    hint=self.hint, headline=headline, round=self.round,
                    countdown_until=self.countdown_until, checks=self.checks,
                    message=self.message, demo=dict(connected=self.demo_connected),
                    arm=self.arm_view(t),
                    video=dict(live=self.video_live(t), fps=self.fps(t), frames=self.frames))


def idle_phase():
    return dict(key='idle', text=live.PHASES['idle'])


# ---- WebSocket, the little this needs of it (RFC 6455) -----------------------------------------

def accept_key(key):
    return base64.b64encode(hashlib.sha1((key + WS_GUID).encode('ascii')).digest()).decode('ascii')


def ws_frame(payload, opcode=OP_TEXT):
    """One unfragmented, unmasked server-to-client frame."""
    size = len(payload)
    if size < 126:
        head = struct.pack('>BB', 0x80 | opcode, size)
    elif size < 65536:
        head = struct.pack('>BBH', 0x80 | opcode, 126, size)
    else:
        head = struct.pack('>BBQ', 0x80 | opcode, 127, size)
    return head + payload


async def read_ws_frame(reader):
    """(opcode, payload) of the next client frame; clients' frames are small and masked."""
    first, second = await reader.readexactly(2)
    opcode, size = first & 0x0F, second & 0x7F
    if size == 126:
        size = struct.unpack('>H', await reader.readexactly(2))[0]
    elif size == 127:
        size = struct.unpack('>Q', await reader.readexactly(8))[0]
    if size > MAX_CLIENT_FRAME:
        raise ValueError('client frame too large')
    mask = await reader.readexactly(4) if second & 0x80 else None
    data = await reader.readexactly(size)
    if mask is not None:
        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    return opcode, data


class Client(object):
    """One viewer: the newest message waiting for it (each one replaces the last)."""

    def __init__(self, writer, encode):
        self.writer = writer
        self.encode = encode
        self.latest = None
        self.control = collections.deque()
        self.wake = asyncio.Event()
        self.closing = False

    def offer(self, payload):
        self.latest = payload
        self.wake.set()

    def send_control(self, frame, last=False):
        self.control.append(frame)
        self.closing = self.closing or last
        self.wake.set()

    async def pump(self):
        while True:
            await self.wake.wait()
            self.wake.clear()
            while self.control:
                self.writer.write(self.control.popleft())
            if self.closing:
                await self.writer.drain()
                return
            payload, self.latest = self.latest, None
            if payload is not None:
                self.writer.write(self.encode(payload))
            await self.writer.drain()


def mjpeg_part(jpeg):
    return (b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(jpeg)).encode()
            + b'\r\n\r\n' + jpeg + b'\r\n')


# ---- the server ---------------------------------------------------------------------------------

class Hub(object):
    def __init__(self, http_host='127.0.0.1', http_port=live.DEFAULT_HTTP_PORT,
                 ingest_port=live.DEFAULT_INGEST_PORT, page=PAGE, clock=time.time):
        self.http_host, self.http_port, self.ingest_port = http_host, http_port, ingest_port
        self.page = Path(page)
        self.state = LiveState(clock)
        self.clock = clock
        self.status_clients = set()
        self.video_clients = set()
        self.frame = None
        self.servers = []
        self.publishers = set()         # ingest connections that have sent something
        self._was_moving = False
        self._was_live = False

    async def start(self):
        http = await asyncio.start_server(self.serve_http, self.http_host, self.http_port)
        ingest = await asyncio.start_server(self.serve_ingest, '127.0.0.1', self.ingest_port)
        self.servers = [http, ingest]
        self.http_port = http.sockets[0].getsockname()[1]
        self.ingest_port = ingest.sockets[0].getsockname()[1]
        self.ticker = asyncio.ensure_future(self.tick())

    async def close(self):
        self.ticker.cancel()
        for server in self.servers:
            server.close()
            await server.wait_closed()

    # ---- telling viewers ----

    def publish_state(self):
        data = json.dumps(self.state.snapshot(), ensure_ascii=False).encode('utf-8')
        for client in list(self.status_clients):
            client.offer(data)

    def publish_frame(self, jpeg):
        self.frame = jpeg
        for client in list(self.video_clients):
            client.offer(jpeg)

    async def tick(self):
        while True:
            await asyncio.sleep(TICK_S)
            now = self.clock()
            moving, video = self.state.moving(now), self.state.video_live(now)
            if moving or self._was_moving or video != self._was_live:
                self.publish_state()
            self._was_moving, self._was_live = moving, video

    # ---- the demo programs ----

    async def serve_ingest(self, reader, writer):
        try:
            while True:
                head = await reader.readexactly(5)
                kind, size = head[:1], struct.unpack('>I', head[1:])[0]
                if size > MAX_INGEST_BYTES:
                    break
                payload = await reader.readexactly(size)
                if writer not in self.publishers:     # not a probe (ensure_hub): a demo program
                    self.publishers.add(writer)
                    if not self.state.demo_connected:
                        self.state.demo_connected = True
                        self.publish_state()
                if kind == live.KIND_JSON:
                    try:
                        event = json.loads(payload.decode('utf-8'))
                    except ValueError:
                        continue
                    if isinstance(event, dict) and self.state.apply(event):
                        self.publish_state()
                elif kind == live.KIND_FRAME:
                    self.state.add_frame()
                    self.publish_frame(payload)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            if writer in self.publishers:
                self.publishers.discard(writer)
                if not self.publishers:
                    self.state.demo_gone()
                    self.publish_state()

    # ---- viewers ----

    async def serve_http(self, reader, writer):
        try:
            request = await reader.readuntil(b'\r\n\r\n')
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
            writer.close()
            return
        lines = request.decode('latin-1').split('\r\n')
        parts = lines[0].split(' ')
        method, path = (parts[0], parts[1].split('?')[0]) if len(parts) >= 2 else ('', '')
        headers = {}
        for line in lines[1:]:
            key, sep, value = line.partition(':')
            if sep:
                headers[key.strip().lower()] = value.strip()
        try:
            if method != 'GET':
                await self.respond(writer, 405, b'GET only\n', 'text/plain')
            elif path in ('/ws/status', '/ws/video'):
                await self.serve_ws(reader, writer, headers, path)
                return
            elif path in ('/', '/index.html'):
                await self.respond(writer, 200, self.page.read_bytes(), 'text/html; charset=utf-8')
            elif path == '/api/state':
                body = json.dumps(self.state.snapshot(), ensure_ascii=False).encode('utf-8')
                await self.respond(writer, 200, body, 'application/json; charset=utf-8')
            elif path == '/video.mjpg':
                await self.serve_mjpeg(reader, writer)
                return
            else:
                await self.respond(writer, 404, b'not found\n', 'text/plain')
        except (ConnectionError, OSError):
            pass
        writer.close()

    async def respond(self, writer, code, body, content_type):
        reason = {200: 'OK', 400: 'Bad Request', 404: 'Not Found', 405: 'Method Not Allowed'}[code]
        writer.write('HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\n'
                     'Cache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\n'
                     'Connection: close\r\n\r\n'.format(code, reason, content_type, len(body))
                     .encode('latin-1') + body)
        await writer.drain()

    async def serve_ws(self, reader, writer, headers, path):
        key = headers.get('sec-websocket-key')
        if not key or 'websocket' not in headers.get('upgrade', '').lower():
            await self.respond(writer, 400, b'WebSocket upgrade expected\n', 'text/plain')
            writer.close()
            return
        writer.write('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n'
                     'Connection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n\r\n'
                     .format(accept_key(key)).encode('latin-1'))
        video = path == '/ws/video'
        opcode = OP_BINARY if video else OP_TEXT
        client = Client(writer, lambda payload: ws_frame(payload, opcode))
        clients = self.video_clients if video else self.status_clients
        clients.add(client)
        if video:
            if self.frame is not None:
                client.offer(self.frame)
        else:
            client.offer(json.dumps(self.state.snapshot(), ensure_ascii=False).encode('utf-8'))
        pump = asyncio.ensure_future(client.pump())
        try:
            while not pump.done():
                read = asyncio.ensure_future(read_ws_frame(reader))
                done, _ = await asyncio.wait({read, pump}, return_when=asyncio.FIRST_COMPLETED)
                if read not in done:
                    read.cancel()
                    break
                code, data = read.result()
                if code == OP_CLOSE:
                    client.send_control(ws_frame(data[:2], OP_CLOSE), last=True)
                    await asyncio.wait({pump}, timeout=1.0)
                    break
                if code == OP_PING:
                    client.send_control(ws_frame(data, OP_PONG))
        except (asyncio.IncompleteReadError, ConnectionError, ValueError, OSError):
            pass
        finally:
            clients.discard(client)
            pump.cancel()
            writer.close()

    async def serve_mjpeg(self, reader, writer):
        writer.write(b'HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame'
                     b'\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\n'
                     b'Connection: close\r\n\r\n')
        client = Client(writer, mjpeg_part)
        self.video_clients.add(client)
        if self.frame is not None:
            client.offer(self.frame)
        pump = asyncio.ensure_future(client.pump())
        gone = asyncio.ensure_future(reader.read())        # b'' when the viewer leaves
        try:
            await asyncio.wait({pump, gone}, return_when=asyncio.FIRST_COMPLETED)
        except (ConnectionError, OSError):
            pass
        finally:
            self.video_clients.discard(client)
            pump.cancel()
            gone.cancel()
            writer.close()


# ---- running it ---------------------------------------------------------------------------------

class HubThread(object):
    """A Hub on its own event loop in a background thread (start_demo uses this)."""

    def __init__(self, http_host='127.0.0.1', http_port=live.DEFAULT_HTTP_PORT,
                 ingest_port=None, page=PAGE):
        ingest_port = http_port + 1 if ingest_port is None and http_port else (ingest_port or 0)
        self.hub = Hub(http_host, http_port, ingest_port, page)
        self.ready = threading.Event()
        self.error = None
        self.loop = None
        self.thread = threading.Thread(target=self._run, name='live-hub', daemon=True)

    def _run(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self.hub.start())
        except OSError as error:
            self.error = error
            self.ready.set()
            return
        self.ready.set()
        try:
            self.loop.run_forever()
        finally:
            self.loop.run_until_complete(self.hub.close())
            self.loop.close()

    def start(self, timeout=5.0):
        self.thread.start()
        self.ready.wait(timeout)
        if self.error is not None:
            raise self.error
        return self

    def stop(self, timeout=2.0):
        if self.loop is not None and self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout)

    @property
    def http_port(self):
        return self.hub.http_port

    @property
    def ingest_port(self):
        return self.hub.ingest_port


def page_url(http_host, http_port):
    host = 'localhost' if http_host in ('127.0.0.1', '0.0.0.0', '', '::') else http_host
    return 'http://{}:{}/'.format(host, http_port)


def listening(port, host='127.0.0.1', timeout=0.5):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ensure_hub(http_host='127.0.0.1', http_port=live.DEFAULT_HTTP_PORT, out=print):
    """(HubThread or None, ingest port): start one unless a hub already listens there."""
    ingest_port = http_port + 1
    if listening(ingest_port):
        out('Screen: a hub is already running: {}'.format(page_url(http_host, http_port)))
        return None, ingest_port
    try:
        hub = HubThread(http_host, http_port, ingest_port).start()
    except OSError as error:
        out('Screen: could not start on port {} ({}); going on without it.'.format(http_port, error))
        return None, None
    out('Screen: open {} in a browser (F: full screen).'.format(page_url(http_host, hub.http_port)))
    return hub, hub.ingest_port


# ---- made-up data, to try the page without the car ----------------------------------------------

FAKE_SCRIPT = [
    ('ready', None, arm_control.HOME_POSE, 3000, 3.0),
    ('picking', None, [90, 70, 40, 40, 90, 30], 2500, 3.0),
    ('picking', None, [90, 70, 40, 40, 90, 150], 800, 1.5),
    ('picking', None, [90, 120, 0, 0, 90, 150], 2500, 3.0),
    ('watching', 'no_hand', None, 0, 2.5),
    ('watching', 'too_far', None, 0, 2.0),
    ('watching', 'settling', None, 0, 1.5),
    ('delivering', 'go', [70, 85, 30, 35, 90, 150], 1500, 2.0),
    ('released', None, [70, 85, 30, 35, 90, 30], 400, 1.5),
    ('released', None, arm_control.HOME_POSE, 1500, 2.0),
    ('next_sweet', 'next_sweet', None, 0, 4.0),
]
FAKE_HINTS = {'no_hand': '请把手心朝上伸过来', 'too_far': '手再近一点', 'settling': '请保持不动',
              'go': '糖来了', 'next_sweet': '请放下一颗新糖，然后把手拿开'}


def run_fake(ingest_port, stop, sleep=time.sleep):
    """Play FAKE_SCRIPT round after round into the hub, with drawn frames at 10 per second."""
    feed = live.LiveFeed(ingest_port)
    try:
        import cv2
        import numpy
    except ImportError:
        cv2 = None

    def frames():
        tick = 0
        while not stop.is_set():
            if cv2 is not None:
                picture = numpy.zeros((360, 640, 3), numpy.uint8)
                picture[:, :, 0] = numpy.linspace(40, 120, 640, dtype=numpy.uint8)[None, :]
                x = int(320 + 200 * math.sin(tick / 15.0))
                cv2.circle(picture, (x, 200), 30, (40, 40, 220), -1)
                cv2.putText(picture, 'FAKE CAMERA  {}'.format(time.strftime('%H:%M:%S')),
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                ok, jpeg = cv2.imencode('.jpg', picture)
                if ok:
                    feed.frame_jpeg(jpeg.tobytes())
            tick += 1
            sleep(0.1)
    threading.Thread(target=frames, daemon=True).start()
    count, number = 3, 0
    while not stop.is_set():
        number = number % count + 1
        feed.round(number, count, number - 1)
        for phase, hint, pose, time_ms, hold in FAKE_SCRIPT:
            if stop.is_set():
                break
            extra = {}
            if phase == 'next_sweet':
                extra['countdown_until'] = time.time() + hold
            feed.phase(phase, hint=dict(key=hint, text=FAKE_HINTS[hint]) if hint else None, **extra)
            if pose is not None:
                feed.arm(pose, time_ms)
            sleep(hold)
        feed.round(number, count, number)
    feed.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1',
                        help='Address for the page and the viewers\' sockets; 0.0.0.0 lets other '
                             'machines in (the camera shows the audience\'s hands).')
    parser.add_argument('--port', type=int, default=live.DEFAULT_HTTP_PORT)
    parser.add_argument('--fake', action='store_true', help='Play made-up data, no car needed.')
    parser.add_argument('--open', action='store_true', help='Open the page in the browser.')
    args = parser.parse_args(argv)
    url = page_url(args.host, args.port)
    if listening(args.port + 1):
        print('The screen is already running: {}'.format(url))
        if args.open:
            open_page(url)
        return 0
    try:
        hub = HubThread(args.host, args.port).start()
    except OSError as error:
        print('Could not serve on port {}: {}. Another program uses it; try --port.'.format(
            args.port, error))
        return 1
    print('Serving {} (state: /api/state, /ws/status; camera: /ws/video, /video.mjpg); '
          'the demo programs send to 127.0.0.1:{}. Ctrl+C stops.'.format(
              page_url(args.host, hub.http_port), hub.ingest_port))
    print('Keep this window open while the screen is in use; closing it stops the screen.')
    stop = threading.Event()
    if args.fake:
        threading.Thread(target=run_fake, args=(hub.ingest_port, stop), daemon=True).start()
    if args.open:
        open_page(page_url(args.host, hub.http_port))
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        hub.stop()
    return 0


def open_page(url, opener=None):
    try:
        (opener or webbrowser.open)(url)
    except Exception as error:      # no browser: the address is printed anyway
        print('Could not open a browser ({}); open {} by hand.'.format(error, url))


if __name__ == '__main__':
    raise SystemExit(main())
