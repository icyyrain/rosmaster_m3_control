"""Telling the screen what the demo is doing: phases, hints, rounds, arm commands, frames.

The demo programs (start_demo, deliver) publish here; live_hub.py serves it to
the web page and to anyone else (docs/LIVE_API.md). Publishing never blocks
and never fails the demo: with no hub listening, everything is dropped.

    from pc_client.handover import live
    feed = live.install(live.from_env())   # or live.LiveFeed(port)
    live.attach_streams(session.streams)   # camera frames, as they arrive
    feed.phase('picking')
    feed.hint('no_hand', '请把手心朝上伸过来')

Arm commands reach the feed by themselves once it is installed: every
ArmLink.send calls the listener installed here.

Wire format to the hub (TCP, 127.0.0.1 only): one byte kind, four bytes
big-endian length, then the payload. Kind b'J' is a UTF-8 JSON event, b'F' a
JPEG frame.
"""

import base64
import collections
import json
import os
import socket
import struct
import sys
import threading
import time

ENV_PORT = 'ROSMASTER_LIVE_PORT'
DEFAULT_HTTP_PORT = 8765
DEFAULT_INGEST_PORT = DEFAULT_HTTP_PORT + 1
KIND_JSON = b'J'
KIND_FRAME = b'F'
MAX_EVENTS = 500                # kept while no hub listens; the oldest go first

# What the audience sees for each phase, when no hint is more precise.
PHASES = {
    'idle': '机械臂递糖演示马上开始',
    'starting': '准备中：等待小车',
    'camera': '准备中：等待相机',
    'confirm': '准备中：等待操作员确认',
    'homing': '机械臂回到起始位置',
    'checking': '准备中：自检',
    'ready': '准备就绪',
    'failed': '暂停：请看操作员屏幕',
    'picking': '机械臂正在夹糖',
    'loading': '请把糖放进夹爪',
    'watching': '请把手心朝上伸过来',
    'delivering': '糖来了',
    'released': '请拿好你的糖',
    'missed': '这颗没夹到，换下一颗',
    'no_palm': '没等到手心，换下一颗',
    'next_sweet': '请放下一颗新糖，然后把手拿开',
    'group_done': '这一组结束了',
    'between_groups': '稍等，马上再来',
    'stopping': '正在停下',
    'finished': '演示结束，谢谢观看',
}


def pack(kind, payload):
    return kind + struct.pack('>I', len(payload)) + payload


class NullFeed(object):
    """Publishes nothing: the demo without a screen."""

    def send(self, event):
        pass

    def phase(self, key, text=None, hint=None, **extra):
        pass

    def hint(self, key, text):
        pass

    def round(self, number, count, delivered):
        pass

    def checks(self, rows):
        pass

    def arm(self, pose, time_ms):
        pass

    def frame_b64(self, data):
        pass

    def frame_jpeg(self, data):
        pass

    def flush(self, timeout=1.0):
        return True

    def close(self):
        pass


class LiveFeed(NullFeed):
    """Sends to the hub at 127.0.0.1:`port` from a background thread, reconnecting as needed."""

    def __init__(self, port, host='127.0.0.1', retry_s=1.0, connect=socket.create_connection):
        self.address = (host, int(port))
        self.retry_s = retry_s
        self.connect = connect
        self._events = collections.deque(maxlen=MAX_EVENTS)
        self._frame = None
        self._busy = False
        self._closed = False
        self._lock = threading.Condition()
        self._thread = threading.Thread(target=self._run, name='live-feed', daemon=True)
        self._thread.start()

    # ---- what the demo calls ----------------------------------------------------------

    def send(self, event):
        event = dict(event)
        event.setdefault('t', time.time())
        data = json.dumps(event, ensure_ascii=False).encode('utf-8')
        with self._lock:
            self._events.append(data)
            self._lock.notify()

    def phase(self, key, text=None, hint=None, **extra):
        """A new phase; its hint replaces the last one (none: the phase text is shown)."""
        event = dict(event='status', phase=dict(key=key, text=text or PHASES.get(key, key)),
                     hint=hint)
        event.update(extra)
        self.send(event)

    def hint(self, key, text):
        self.send(dict(event='status', hint=dict(key=key, text=text)))

    def round(self, number, count, delivered):
        self.send(dict(event='status', round=dict(number=number, count=count,
                                                  delivered=delivered)))

    def checks(self, rows):
        self.send(dict(event='status', checks=[dict(name=n, level=l, detail=d)
                                               for n, l, d in rows]))

    def arm(self, pose, time_ms):
        self.send(dict(event='arm', pose=[int(v) for v in pose], time_ms=int(time_ms)))

    def frame_b64(self, data):
        """A frame as rosbridge delivers it (base64 JPEG); only the newest is kept."""
        with self._lock:
            self._frame = data
            self._lock.notify()

    def frame_jpeg(self, data):
        self.frame_b64(bytes(data))

    def flush(self, timeout=1.0):
        """Wait until everything queued has been sent (or dropped). True if it was."""
        deadline = time.monotonic() + timeout
        with self._lock:
            while self._events or self._frame is not None or self._busy:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._lock.wait(left)
        return True

    def close(self, timeout=0.5):
        self.flush(timeout)
        with self._lock:
            self._closed = True
            self._lock.notify_all()
        self._thread.join(timeout)

    # ---- the sender ---------------------------------------------------------------------

    def _take(self):
        """Everything waiting, as wire bytes; blocks until there is something or closed."""
        with self._lock:
            while not self._events and self._frame is None and not self._closed:
                self._lock.wait()
            events = list(self._events)
            self._events.clear()
            frame, self._frame = self._frame, None
            self._busy = bool(events or frame is not None)
        chunks = [pack(KIND_JSON, e) for e in events]
        if frame is not None:
            try:
                jpeg = base64.b64decode(frame) if isinstance(frame, str) else frame
            except (ValueError, TypeError):
                jpeg = b''
            if jpeg:
                chunks.append(pack(KIND_FRAME, jpeg))
        return events, b''.join(chunks)

    def _done(self):
        with self._lock:
            self._busy = False
            self._lock.notify_all()

    def _run(self):
        link = None
        while True:
            with self._lock:
                if self._closed and not self._events and self._frame is None:
                    break
            if link is None:
                try:
                    link = self.connect(self.address, timeout=1.0)
                    link.settimeout(5.0)
                except OSError:
                    link = None
                    with self._lock:
                        self._frame = None          # stale by the time a hub comes
                        self._lock.notify_all()
                        if self._closed:
                            self._events.clear()    # nobody to tell: drop and go
                            break
                        self._lock.wait(self.retry_s)
                    continue
            events, data = self._take()
            if not data:
                self._done()
                continue
            try:
                link.sendall(data)
            except OSError:
                try:
                    link.close()
                except OSError:
                    pass
                link = None
                with self._lock:                    # put the events back, oldest first
                    self._events.extendleft(reversed(events))
            self._done()
        if link is not None:
            try:
                link.close()
            except OSError:
                pass


# ---- the feed this process publishes to ---------------------------------------------------

_current = [NullFeed()]


def feed():
    return _current[0]


def install(new_feed):
    """Make `new_feed` this process's feed and send it every arm command. Returns it."""
    arm_control = _arm_control()
    old = _current[0]
    if arm_control is not None:
        arm_control.remove_send_listener(old.arm)
        if type(new_feed) is not NullFeed:
            arm_control.add_send_listener(new_feed.arm)
    _current[0] = new_feed
    return new_feed


def uninstall():
    old = _current[0]
    install(NullFeed())
    old.close()


def from_env(environ=None):
    """A feed to the hub named by ROSMASTER_LIVE_PORT (start_demo sets it), else none."""
    port = (environ if environ is not None else os.environ).get(ENV_PORT)
    if not port:
        return NullFeed()
    try:
        return LiveFeed(int(port))
    except ValueError:
        return NullFeed()


def attach_streams(streams, target=None):
    """Pass every colour frame `streams` receives on to the feed, after any sink it had."""
    target = target or feed()
    previous = getattr(streams, 'colour_sink', None)

    def sink(data):
        if previous is not None:
            previous(data)
        target.frame_b64(data)
    streams.colour_sink = sink
    return sink


def _arm_control():
    try:
        import arm_control
    except ImportError:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if here not in sys.path:
            sys.path.insert(0, here)
        try:
            import arm_control
        except ImportError:
            return None
    return arm_control
