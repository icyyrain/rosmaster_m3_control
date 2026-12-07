"""Record hands and sweets from the wrist camera, for the hand-over demo.

Nothing here moves the arm. Put it where you want the camera first (leave it
at HOME, or jog it with teleop_view.py, which prints the last pose on exit) and
pass that pose with --pose so the recording knows where the camera was.

    python -m pc_client.handover.capture --scene candy-only --candy red-round
    python -m pc_client.handover.capture --subject p01 --scene palm-up
    python -m pc_client.handover.capture --subject p01 --scene hover-drift
    python -m pc_client.handover.capture --headless --snapshot --scene empty-table
    python -m pc_client.handover.capture --headless --clip 10 --subject p02 --scene hover-drift

Window keys:
    space   save a snapshot (the frozen frame, while frozen)
    r       start or stop a clip; it stops by itself after --clip-seconds
    f       freeze or unfreeze the view; while frozen, left-click marks candy,
            right-click marks skin, and the marks go into the next snapshot
    x       clear the marks
    h       show or hide the key help
    q, Esc  quit

The readout under the cursor gives the Lab chroma there and its projection on
each colour direction pick_and_place can track, against the detector's
threshold, so you can see on site whether skin would pass for a wrapper.

Saved under datasets/hand_capture/<time>-<scene>[-<subject>]/:
    session.json        labels, declared pose, both camera_info messages, counts
    frames.jsonl        one line per saved colour frame: files, stamps, marks
    colour/NNNNNN.jpg   the camera's own JPEG bytes, not re-encoded
    depth/NNNNNN.png    16-bit millimetres, lossless; the depth frame nearest
                        in time, written once however many colour frames use it

Use an anonymous subject id such as p01, never a name, and keep faces out of
view. datasets/ is ignored by Git; copy recordings off the robot PC yourself.
"""

import argparse
import base64
import collections
import json
import math
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy
import roslibpy

import camera_view
import reach_candy

CAPTURE_VERSION = 1
REPO = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO / 'datasets' / 'hand_capture'

COLOUR_TOPIC = reach_candy.COLOR_TOPIC
DEPTH_TOPIC = reach_candy.DEPTH_TOPIC
COLOUR_INFO_TOPIC = '/high_camera/color/camera_info'
DEPTH_INFO_TOPIC = '/high_camera/depth/camera_info'

SCENES = ('empty-table', 'candy-only', 'palm-up', 'palm-down', 'hand-and-candy',
          'hover-drift', 'two-hands', 'other')
PROBE_COLOURS = ('red', 'red-sat', 'orange', 'pink', 'purple', 'blue', 'cyan', 'green')
PROBE_RADIUS_PX = 4              # a 9 x 9 patch under the cursor or a mark
MAX_PAIR_MS = 100.0              # depth runs at about 10 Hz, so 50 ms is typical
PAIR_DELAY_S = 0.15              # let the next depth frame arrive before pairing
DEPTH_HISTORY = 30               # about three seconds of depth frames
DEFAULT_CLIP_SECONDS = 10.0
DEFAULT_CLIP_FPS = 15.0
SUBJECT_PATTERN = re.compile(r'^[A-Za-z]{1,4}\d{1,3}$')


# ---- pure helpers ----------------------------------------------------------

def stamp_seconds(message, fallback):
    """Header stamp in seconds, or `fallback` when the driver left it zero."""
    stamp = (message.get('header') or {}).get('stamp') or {}
    seconds = float(stamp.get('sec', 0)) + float(stamp.get('nanosec', 0)) * 1e-9
    return seconds if seconds > 0 else fallback


def nearest(history, stamp, max_ms=MAX_PAIR_MS):
    """(entry, dt_ms) of the history entry closest to `stamp`.

    entry is None when nothing lies within max_ms; dt_ms is None only when the
    history is empty. Entries are (message, received, stamp).
    """
    best, best_dt = None, None
    for entry in history:
        dt = abs(entry[2] - stamp)
        if best_dt is None or dt < best_dt:
            best, best_dt = entry, dt
    if best_dt is None:
        return None, None
    dt_ms = best_dt * 1000.0
    return (best if dt_ms <= max_ms else None), dt_ms


def colour_bytes(message):
    return base64.b64decode(message.get('data') or '')


def colour_extension(message):
    return '.png' if 'png' in (message.get('format') or '').lower() else '.jpg'


def decode_colour(message):
    raw = colour_bytes(message)
    if not raw:
        return None
    return cv2.imdecode(numpy.frombuffer(raw, numpy.uint8), cv2.IMREAD_COLOR)


def decode_depth(message):
    """16UC1 millimetres as a (height, width) uint16 array, or None if short."""
    height, width = int(message['height']), int(message['width'])
    step = int(message.get('step') or width * 2)
    raw = base64.b64decode(message.get('data') or '')
    if step < width * 2 or len(raw) < step * height:
        return None
    rows = numpy.frombuffer(raw[:step * height], numpy.uint8).reshape(height, step)
    return rows[:, :width * 2].copy().view('<u2').reshape(height, width)


def chroma_at(bgr, x, y, radius=PROBE_RADIUS_PX):
    """Median (L, a*, b*) around a pixel, with a* and b* zero at neutral grey.

    OpenCV's 8-bit Lab, the scale reach_candy thresholds on: L runs 0-255 and
    a*, b* are offset by 128.
    """
    height, width = bgr.shape[:2]
    x0, x1 = max(0, int(x) - radius), min(width, int(x) + radius + 1)
    y0, y1 = max(0, int(y) - radius), min(height, int(y) + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    patch = cv2.cvtColor(numpy.ascontiguousarray(bgr[y0:y1, x0:x1]), cv2.COLOR_BGR2LAB)
    lightness, a, b = numpy.median(patch.reshape(-1, 3).astype(float), axis=0)
    return float(lightness), float(a - 128.0), float(b - 128.0)


def projections(a, b, colours=PROBE_COLOURS):
    """[(name, projection)] on each named direction, as chroma_mask computes it."""
    result = []
    for name in colours:
        dx, dy = reach_candy.COLOUR_DIRECTIONS[name]
        length = math.hypot(dx, dy)
        result.append((name, (a * dx + b * dy) / length))
    return result


def depth_at(depth, colour_shape, x, y, radius=2):
    """Median non-zero depth near a colour pixel, by scaling to the depth image.

    Approximate: the two sensors sit about 12 mm apart and are not registered.
    """
    if depth is None:
        return None
    scale_x = depth.shape[1] / float(colour_shape[1])
    scale_y = depth.shape[0] / float(colour_shape[0])
    u, v = int(x * scale_x), int(y * scale_y)
    patch = depth[max(0, v - radius):v + radius + 1, max(0, u - radius):u + radius + 1]
    valid = patch[patch > 0]
    return int(numpy.median(valid)) if valid.size else None


def session_dir_name(when, scene, subject=None):
    parts = [time.strftime('%Y%m%d-%H%M%S', time.localtime(when)), scene]
    if subject:
        parts.append(subject)
    return re.sub(r'[^A-Za-z0-9._-]+', '_', '-'.join(parts))


def camera_info_summary(message):
    if message is None:
        return None
    keys = ('width', 'height', 'distortion_model', 'd', 'k', 'r', 'p')
    summary = {key: message.get(key) for key in keys}
    summary['frame_id'] = (message.get('header') or {}).get('frame_id')
    return summary


def git_commit():
    try:
        result = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=str(REPO),
                                capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


# ---- streams and recording -------------------------------------------------

class FrameBuffer(object):
    """Newest colour frame, recent depth frames, and a queue while a clip runs.

    The callbacks run on roslibpy's thread. Nothing here touches the disk, so a
    slow write on the caller's thread never stalls the bridge.
    """

    def __init__(self, clock=time.time, depth_history=DEPTH_HISTORY):
        self.clock = clock
        self.lock = threading.Lock()
        self.colour = None
        self.depth = collections.deque(maxlen=depth_history)
        self.n_colour = 0
        self.n_depth = 0
        self.clip_queue = None
        self.clip_open = False
        self.clip_period = 0.0
        self.last_queued = None

    def on_colour(self, message):
        received = self.clock()
        entry = (message, received, stamp_seconds(message, received))
        with self.lock:
            self.colour = entry
            self.n_colour += 1
            if self.clip_open and (self.last_queued is None
                                   or received - self.last_queued >= self.clip_period):
                self.clip_queue.append(entry)
                self.last_queued = received

    def on_depth(self, message):
        received = self.clock()
        with self.lock:
            self.depth.append((message, received, stamp_seconds(message, received)))
            self.n_depth += 1

    def latest_colour(self):
        with self.lock:
            return self.colour

    def nearest_depth(self, stamp, max_ms=MAX_PAIR_MS):
        with self.lock:
            history = list(self.depth)
        return nearest(history, stamp, max_ms)

    def start_clip(self, fps=DEFAULT_CLIP_FPS):
        with self.lock:
            self.clip_queue = collections.deque()
            self.clip_open = True
            # A little under the period, so arrival jitter does not halve the rate.
            self.clip_period = 0.9 / fps if fps > 0 else 0.0
            self.last_queued = None

    def stop_clip(self):
        with self.lock:
            self.clip_open = False

    def clip_pending(self):
        """True while a clip is open or still has frames waiting to be written."""
        with self.lock:
            if self.clip_queue is None:
                return False
            if not self.clip_open and not self.clip_queue:
                self.clip_queue = None
                return False
            return True

    def take_clip_frames(self, now, delay=PAIR_DELAY_S):
        """Queued frames old enough that their depth partner has had time to arrive."""
        taken = []
        with self.lock:
            queue = self.clip_queue
            while queue and (queue[0][1] <= now - delay):
                taken.append(queue.popleft())
        return taken


class Recorder(object):
    """One session folder: session.json, frames.jsonl, colour/ and depth/."""

    def __init__(self, path, meta, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        (self.path / 'colour').mkdir(parents=True, exist_ok=False)
        (self.path / 'depth').mkdir()
        self.meta = dict(meta)
        self.index = 0
        self.depth_files = {}
        self.counts = dict(snapshots=0, clips=0, clip_frames=0, without_depth=0,
                           depth_frames=0)
        self.clips = []
        self.frames = open(str(self.path / 'frames.jsonl'), 'a', encoding='utf-8')
        self.write_meta()

    def write_meta(self, **extra):
        self.meta.update(extra)
        self.meta['counts'] = dict(self.counts)
        self.meta['clips'] = [dict(clip) for clip in self.clips]
        (self.path / 'session.json').write_text(
            json.dumps(self.meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    def _depth_file(self, entry):
        key = (entry[2], entry[1])
        if key in self.depth_files:
            return self.depth_files[key]
        depth = decode_depth(entry[0])
        if depth is None:
            return None
        ok, png = cv2.imencode('.png', depth)
        if not ok:
            raise OSError('Could not encode a depth frame as PNG')
        name = 'depth/{:06d}.png'.format(len(self.depth_files))
        (self.path / name).write_bytes(png.tobytes())
        self.depth_files[key] = name
        self.counts['depth_frames'] += 1
        return name

    def save(self, colour_entry, depth_entry, pair_dt_ms, kind, clip=None, marks=None):
        """Write one colour frame (and its depth partner, once); returns the record."""
        message, received, stamp = colour_entry
        raw = colour_bytes(message)
        if not raw:
            return None
        index = self.index
        self.index += 1
        colour_name = 'colour/{:06d}{}'.format(index, colour_extension(message))
        (self.path / colour_name).write_bytes(raw)
        depth_name = self._depth_file(depth_entry) if depth_entry is not None else None
        if depth_name is None:
            self.counts['without_depth'] += 1
        record = dict(
            index=index, kind=kind, clip=clip, colour=colour_name, depth=depth_name,
            colour_stamp=round(stamp, 6),
            depth_stamp=round(depth_entry[2], 6) if depth_name else None,
            pair_dt_ms=None if pair_dt_ms is None else round(pair_dt_ms, 1),
            received=round(received, 6), marks=list(marks or []))
        self.frames.write(json.dumps(record) + '\n')
        self.frames.flush()
        if kind == 'snapshot':
            self.counts['snapshots'] += 1
        else:
            self.counts['clip_frames'] += 1
            self.clips[clip]['frames'] += 1
        return record

    def start_clip(self):
        clip_id = len(self.clips)
        self.clips.append(dict(id=clip_id, started=round(self.clock(), 3), frames=0))
        self.counts['clips'] += 1
        return clip_id

    def end_clip(self, clip_id):
        clip = self.clips[clip_id]
        clip['seconds'] = round(self.clock() - clip['started'], 2)
        self.write_meta()

    def close(self, **extra):
        self.frames.close()
        self.write_meta(ended=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **extra)


def save_snapshot(buffer, recorder, entry, marks=None, paired=None):
    """Save one colour frame as a snapshot; `paired` is a (depth, dt_ms) found earlier."""
    depth, dt_ms = paired if paired is not None else buffer.nearest_depth(entry[2])
    return recorder.save(entry, depth, dt_ms, 'snapshot', marks=marks)


def drain_clip(buffer, recorder, clip_id, now, delay=PAIR_DELAY_S):
    saved = 0
    for entry in buffer.take_clip_frames(now, delay):
        depth, dt_ms = buffer.nearest_depth(entry[2])
        if recorder.save(entry, depth, dt_ms, 'clip', clip=clip_id) is not None:
            saved += 1
    return saved


def finish_clip(buffer, recorder, clip_id, clock=time.time, sleep=time.sleep, timeout=2.0):
    """Close the clip, write what is still queued, and record its length."""
    buffer.stop_clip()
    deadline = clock() + timeout
    while buffer.clip_pending():
        drain_clip(buffer, recorder, clip_id, clock())
        if clock() > deadline:
            drain_clip(buffer, recorder, clip_id, clock(), delay=-1e9)
        else:
            sleep(0.02)
    recorder.end_clip(clip_id)


def wait_for(condition, timeout, clock=time.time, sleep=time.sleep):
    deadline = clock() + timeout
    while not condition():
        if clock() > deadline:
            return False
        sleep(0.05)
    return True


# ---- headless and window front ends -----------------------------------------

def run_headless(buffer, recorder, snapshot=False, clip_seconds=0.0,
                 clip_fps=DEFAULT_CLIP_FPS, clock=time.time, sleep=time.sleep):
    """One snapshot and/or one timed clip, without a window (for SSH use)."""
    if snapshot:
        entry = buffer.latest_colour()
        sleep(PAIR_DELAY_S)              # let the next depth frame arrive first
        record = save_snapshot(buffer, recorder, entry) if entry is not None else None
        if record is None:
            print('snapshot FAILED: no colour frame to save')
        else:
            print('snapshot {} ({})'.format(
                record['colour'], 'with depth' if record['depth'] else 'NO depth'))
    if clip_seconds > 0:
        clip_id = recorder.start_clip()
        buffer.start_clip(clip_fps)
        start = clock()
        print('recording a {:.1f} s clip ...'.format(clip_seconds))
        while clock() - start < clip_seconds:
            drain_clip(buffer, recorder, clip_id, clock())
            sleep(0.05)
        finish_clip(buffer, recorder, clip_id, clock, sleep)
        print('clip {}: {} frames'.format(clip_id, recorder.clips[clip_id]['frames']))


class Frozen(object):
    """A held frame with its depth partner, found when it was frozen.

    Marking can take longer than the depth history lasts, so the pairing is
    done at freeze time rather than when the snapshot is saved.
    """

    def __init__(self, buffer, entry, image):
        self.entry = entry
        self.image = image
        self.paired = buffer.nearest_depth(entry[2])
        depth_entry = self.paired[0]
        self.depth = decode_depth(depth_entry[0]) if depth_entry is not None else None


class WindowState(object):
    def __init__(self):
        self.cursor = None
        self.frozen = None
        self.marks = []
        self.show_help = True

    def on_mouse(self, event, x, y, flags, param):
        self.cursor = (x, y)
        if self.frozen is None:
            return
        label = {cv2.EVENT_LBUTTONDOWN: 'candy', cv2.EVENT_RBUTTONDOWN: 'skin'}.get(event)
        if label is None:
            return
        chroma = chroma_at(self.frozen.image, x, y)
        mark = dict(label=label, x=int(x), y=int(y))
        if chroma is not None:
            mark.update(L=round(chroma[0], 1), a=round(chroma[1], 1), b=round(chroma[2], 1))
        self.marks.append(mark)


def probe_lines(image, depth, x, y):
    chroma = chroma_at(image, x, y)
    if chroma is None:
        return []
    lightness, a, b = chroma
    distance = depth_at(depth, image.shape, x, y)
    first = '({}, {})  L {:.0f}  a* {:+.1f}  b* {:+.1f}  depth {}'.format(
        x, y, lightness, a, b, '{} mm (approx)'.format(distance) if distance else '--')
    marks = ['{} {:+.0f}{}'.format(name, value, '*' if value > reach_candy.DEFAULT_CHROMA else '')
             for name, value in projections(a, b)]
    second = '  '.join(marks) + '   (* passes the {} threshold)'.format(
        reach_candy.DEFAULT_CHROMA)
    return [first, second]


def draw_bottom(image, lines):
    height = image.shape[0]
    for index, text in enumerate(reversed(lines)):
        origin = (12, height - 14 - index * 26)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4,
                    cv2.LINE_AA)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)


def run_window(buffer, recorder, args):
    window = 'hand capture: {}'.format(args.scene)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    state = WindowState()
    cv2.setMouseCallback(window, state.on_mouse)
    shown_entry, shown_image = None, None
    depth_cache = [None, None]       # (entry, decoded array) for the live probe
    clip_id, clip_started = None, None
    rate_mark = (time.time(), buffer.n_colour, buffer.n_depth)
    rates = (0.0, 0.0)
    try:
        while True:
            now = time.time()
            if clip_id is not None:
                drain_clip(buffer, recorder, clip_id, now)
                if now - clip_started >= args.clip_seconds:
                    finish_clip(buffer, recorder, clip_id)
                    print('clip {}: {} frames'.format(clip_id, recorder.clips[clip_id]['frames']))
                    clip_id = None
            if now - rate_mark[0] >= 1.0:
                span = now - rate_mark[0]
                rates = ((buffer.n_colour - rate_mark[1]) / span,
                         (buffer.n_depth - rate_mark[2]) / span)
                rate_mark = (now, buffer.n_colour, buffer.n_depth)

            entry = buffer.latest_colour()
            if entry is not None and entry is not shown_entry:
                image = decode_colour(entry[0])
                if image is not None:
                    shown_entry, shown_image = entry, image
            if state.frozen is not None:
                view_entry, view = state.frozen.entry, state.frozen.image
            else:
                view_entry, view = shown_entry, shown_image
            if view is None:
                if (cv2.waitKey(20) & 0xFF) in (ord('q'), 27):
                    break
                continue

            canvas = view.copy()
            counts = recorder.counts
            hud = ['scene {}  subject {}  candy {}  lighting {}'.format(
                       args.scene, args.subject or '-', args.candy or '-', args.lighting or '-'),
                   'colour {:.1f} fps  depth {:.1f} fps   saved {} snapshots, {} clips '
                   '({} frames)  without depth {}'.format(
                       rates[0], rates[1], counts['snapshots'], counts['clips'],
                       counts['clip_frames'], counts['without_depth'])]
            if clip_id is not None:
                hud.append('REC clip {}  {:.1f} / {:.0f} s  {} frames'.format(
                    clip_id, now - clip_started, args.clip_seconds,
                    recorder.clips[clip_id]['frames']))
            if state.frozen is not None:
                hud.append('FROZEN: left-click candy, right-click skin, space saves, f live')
            if state.show_help:
                hud.append('space snapshot  r clip  f freeze  x clear marks  h help  q quit')
            camera_view.annotate(canvas, hud)
            for mark in state.marks:
                colour = (0, 0, 255) if mark['label'] == 'candy' else (0, 200, 255)
                cv2.circle(canvas, (mark['x'], mark['y']), PROBE_RADIUS_PX + 4, colour, 2)
                cv2.putText(canvas, mark['label'], (mark['x'] + 10, mark['y'] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
            if state.cursor is not None:
                if state.frozen is not None:
                    depth = state.frozen.depth
                else:
                    depth_entry, _ = buffer.nearest_depth(view_entry[2])
                    if depth_entry is not depth_cache[0]:
                        depth_cache[:] = [depth_entry, decode_depth(depth_entry[0])
                                          if depth_entry is not None else None]
                    depth = depth_cache[1]
                draw_bottom(canvas, probe_lines(view, depth, *state.cursor))
            cv2.imshow(window, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord(' '):
                if state.frozen is not None:
                    record = save_snapshot(buffer, recorder, state.frozen.entry, state.marks,
                                           paired=state.frozen.paired)
                    state.frozen, state.marks = None, []
                else:
                    record = save_snapshot(buffer, recorder, view_entry)
                if record is None:
                    print('snapshot FAILED: the colour frame was empty')
                else:
                    print('snapshot {} ({}, {} marks)'.format(
                        record['colour'], 'with depth' if record['depth'] else 'NO depth',
                        len(record['marks'])))
            elif key == ord('r'):
                if clip_id is None:
                    clip_id, clip_started = recorder.start_clip(), time.time()
                    buffer.start_clip(args.clip_fps)
                else:
                    finish_clip(buffer, recorder, clip_id)
                    print('clip {}: {} frames'.format(clip_id, recorder.clips[clip_id]['frames']))
                    clip_id = None
            elif key == ord('f'):
                if state.frozen is None:
                    state.frozen = Frozen(buffer, view_entry, view)
                else:
                    state.frozen, state.marks = None, []
            elif key == ord('x'):
                state.marks = []
            elif key == ord('h'):
                state.show_help = not state.show_help
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if clip_id is not None:
            finish_clip(buffer, recorder, clip_id)
        cv2.destroyAllWindows()


# ---- command line ------------------------------------------------------------

def subject_id(text):
    if not SUBJECT_PATTERN.match(text):
        raise argparse.ArgumentTypeError(
            'use an anonymous id such as p01 (1-4 letters, then 1-3 digits), never a name')
    return text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='192.168.2.4')
    parser.add_argument('--port', type=int, default=9090)
    parser.add_argument('--scene', choices=SCENES, required=True,
                        help='What the camera is looking at; use other plus --note for anything else.')
    parser.add_argument('--subject', type=subject_id,
                        help='Anonymous id of the person whose hand is in view, e.g. p01.')
    parser.add_argument('--candy', help='Which sweet is in view, e.g. red-round, blue-round.')
    parser.add_argument('--lighting', help='Short note on the light, e.g. office, window, venue.')
    parser.add_argument('--note', help='Anything else worth knowing later.')
    parser.add_argument('--pose', type=int, nargs=6, metavar=('J1', 'J2', 'J3', 'J4', 'J5', 'J6'),
                        help='The pose the arm was left in, as last commanded. Not measured.')
    parser.add_argument('--clip-seconds', type=float, default=DEFAULT_CLIP_SECONDS,
                        help='Length of a clip started with r (window mode).')
    parser.add_argument('--clip-fps', type=float, default=DEFAULT_CLIP_FPS,
                        help='Colour frames per second kept in a clip; the camera sends about 30.')
    parser.add_argument('--out', default=str(OUTPUT_ROOT), help='Folder for session folders.')
    parser.add_argument('--headless', action='store_true',
                        help='No window: take --snapshot and/or --clip SECONDS, then exit.')
    parser.add_argument('--snapshot', action='store_true', help='Headless: save one snapshot.')
    parser.add_argument('--clip', type=float, default=0.0, metavar='SECONDS',
                        help='Headless: record one clip this long.')
    args = parser.parse_args(argv)
    if args.headless and not (args.snapshot or args.clip > 0):
        parser.error('--headless needs --snapshot and/or --clip SECONDS')
    if not args.headless and (args.snapshot or args.clip):
        parser.error('--snapshot and --clip are for --headless; use the keys in the window')
    if args.clip_seconds <= 0 or args.clip < 0 or args.clip_fps <= 0:
        parser.error('clip lengths and --clip-fps must be positive')
    return args


def session_meta(args, when, colour_info, depth_info):
    return dict(
        capture_version=CAPTURE_VERSION, script='pc_client/handover/capture.py',
        commit=git_commit(), started=time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(when)),
        mode='headless' if args.headless else 'window', host=args.host, port=args.port,
        topics=dict(colour=COLOUR_TOPIC, depth=DEPTH_TOPIC,
                    colour_info=COLOUR_INFO_TOPIC, depth_info=DEPTH_INFO_TOPIC),
        scene=args.scene, subject=args.subject, candy=args.candy, lighting=args.lighting,
        note=args.note, declared_pose=args.pose,
        pose_note='as last commanded, declared by the operator; the arm reports no angles',
        clip_fps=args.clip_fps, max_pair_ms=MAX_PAIR_MS,
        colour_info=camera_info_summary(colour_info), depth_info=camera_info_summary(depth_info))


def fetch_once(client, topic, message_type, timeout=5.0):
    got = {}
    subscriber = roslibpy.Topic(client, topic, message_type)
    subscriber.subscribe(lambda message: got.setdefault('message', message))
    wait_for(lambda: 'message' in got, timeout)
    subscriber.unsubscribe()
    return got.get('message')


def main(argv=None):
    args = parse_args(argv)
    client = roslibpy.Ros(host=args.host, port=args.port)
    try:
        client.run(timeout=10)
    except Exception:            # roslibpy raises RosTimeoutError, older versions others
        pass
    if not client.is_connected:
        print('Cannot reach rosbridge at ws://{}:{}. Is the cable in car mode, and is '
              'rosbridge running on the robot?'.format(args.host, args.port))
        client.terminate()
        return 1
    buffer = FrameBuffer()
    colour_topic = roslibpy.Topic(client, COLOUR_TOPIC, 'sensor_msgs/msg/CompressedImage',
                                  queue_length=1, queue_size=1)
    depth_topic = roslibpy.Topic(client, DEPTH_TOPIC, 'sensor_msgs/msg/Image',
                                 queue_length=1, queue_size=1)
    try:
        colour_info = fetch_once(client, COLOUR_INFO_TOPIC, 'sensor_msgs/msg/CameraInfo')
        depth_info = fetch_once(client, DEPTH_INFO_TOPIC, 'sensor_msgs/msg/CameraInfo')
        if colour_info is None or depth_info is None:
            print('warning: no camera_info on {}; recording without it'.format(
                ' or '.join(topic for topic, info in ((COLOUR_INFO_TOPIC, colour_info),
                                                      (DEPTH_INFO_TOPIC, depth_info))
                            if info is None)))
        colour_topic.subscribe(buffer.on_colour)
        depth_topic.subscribe(buffer.on_depth)
        if not wait_for(lambda: buffer.latest_colour() is not None, 10.0):
            print('No colour frames on {}. Is the camera driver running?'.format(COLOUR_TOPIC))
            return 1
        if not wait_for(lambda: buffer.n_depth > 0, 5.0):
            print('warning: no depth frames on {}; frames will be saved without depth'.format(
                DEPTH_TOPIC))
        when = time.time()
        folder = Path(args.out) / session_dir_name(when, args.scene, args.subject)
        recorder = Recorder(folder, session_meta(args, when, colour_info, depth_info))
        print('recording to {}'.format(folder))
        try:
            if args.headless:
                run_headless(buffer, recorder, args.snapshot, args.clip, args.clip_fps)
            else:
                run_window(buffer, recorder, args)
        finally:
            recorder.close(colour_messages=buffer.n_colour, depth_messages=buffer.n_depth)
            counts = recorder.counts
            print('saved {} snapshots and {} clips ({} frames); {} depth frames; '
                  '{} colour frames without depth\n{}'.format(
                      counts['snapshots'], counts['clips'], counts['clip_frames'],
                      counts['depth_frames'], counts['without_depth'], folder))
    except KeyboardInterrupt:
        print('interrupted')
    finally:
        for topic in (colour_topic, depth_topic):
            try:
                topic.unsubscribe()
            except Exception:
                pass
        client.terminate()
    return 0


if __name__ == '__main__':
    sys.exit(main())
