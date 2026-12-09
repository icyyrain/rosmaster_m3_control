#!/usr/bin/env python3

"""Find hands with MediaPipe, decide palm up or down, and place the palm in 3D.

Uses MediaPipe's hand landmarker (Tasks API, `mediapipe` 1.3) on the colour
frame: 21 keypoints per hand plus a left/right label. Two things are built on
top of that:

* **Palm up or down.** Walk wrist -> index knuckle -> little-finger knuckle.
  For a right hand that turns one way when the palm faces the camera and the
  other way when the back does; a left hand is the mirror image. The camera
  looks down, so "palm faces the camera" means palm up. How squarely the palm
  faces the camera is the z share of the normal of those three points, using
  MediaPipe's per-point relative depth as well as x and y ("facing", sign as
  the image turn). Below MIN_FACING the hand is reported "unsure" rather than
  guessed. The turn in the image alone ("winding") is kept for comparison but
  not used: a hand held edge-on, little finger down, still turned -0.3 to
  -0.6 in the image because both knuckle vectors shrink together, and was
  called palm-up; its facing stayed at 0.25-0.49 (2026-12-08, palm_test2).

* **Where the palm is.** The palm centre (mean of the wrist and the four
  knuckles) is looked up in the depth frame and turned into a point in the
  camera frame, and its height above the fitted table.

The model file is not in Git (models/ is ignored). Fetch it once:

    curl -L -o models/hand_landmarker.task <MODEL_URL below>

Install MediaPipe with `--no-deps` plus the few packages it needs, so that it
does not pull `opencv-contrib-python` on top of the existing `opencv-python`
(both provide cv2 and break each other):

    pip install --no-deps mediapipe==1.3.0 absl-py flatbuffers sounddevice certifi
    pip install matplotlib

Run from the repository root:

    python -m pc_client.handover.hand_detect --images a.jpg b.jpg --out datasets/hand_check
    python -m pc_client.handover.hand_detect --live 15 --out datasets/hand_check
"""

import argparse
import json
import sys
import time
from collections import namedtuple
from pathlib import Path

import cv2
import numpy

import table_plane
from pc_client.handover import capture

REPO = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO / 'models' / 'hand_landmarker.task'
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
             'hand_landmarker/float16/1/hand_landmarker.task')
MODEL_SHA256 = 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'

WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 0, 5, 9, 13, 17
PALM_POINTS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
         (17, 18), (18, 19), (19, 20))

# |facing| below this means the palm is seen too edge-on to call. Measured
# 2026-12-08: flat palms 0.68-0.96, cupped 0.75-0.99, edge-on 0.10-0.49.
MIN_FACING = 0.6
# True would mean MediaPipe's left/right labels are swapped for this camera.
# They are not: right hands came back as Right, palm up and palm down.
MIRRORED = False

Hand = namedtuple('Hand', 'points z handedness handedness_score winding facing orientation palm')


# ---- pure geometry ---------------------------------------------------------------

def palm_winding(points):
    """Normalised turn wrist -> index knuckle -> little-finger knuckle, image coords."""
    points = numpy.asarray(points, float)
    v1 = points[INDEX_MCP] - points[WRIST]
    v2 = points[PINKY_MCP] - points[WRIST]
    norm = numpy.linalg.norm(v1) * numpy.linalg.norm(v2)
    if norm < 1e-9:
        return 0.0
    return float((v1[0] * v2[1] - v1[1] * v2[0]) / norm)


def palm_facing(points, z):
    """z share of the palm normal, signed like palm_winding; near 0 when edge-on.

    `points` are image pixels, `z` MediaPipe's relative depth per point scaled
    to the same pixels (landmark z times image width).
    """
    points = numpy.column_stack([numpy.asarray(points, float)[:, :2], numpy.asarray(z, float)])
    normal = numpy.cross(points[INDEX_MCP] - points[WRIST], points[PINKY_MCP] - points[WRIST])
    length = numpy.linalg.norm(normal)
    if length < 1e-9:
        return 0.0
    return float(normal[2] / length)


def palm_orientation(facing, handedness, mirrored=MIRRORED, min_facing=MIN_FACING):
    """'palm-up', 'palm-down' or 'unsure' for a camera looking down.

    With y pointing down the image, a right hand showing its palm turns
    negative (index knuckle on the viewer's right, little finger on the left);
    a left hand showing its palm turns positive.
    """
    if abs(facing) < min_facing or handedness not in ('Left', 'Right'):
        return 'unsure'
    right = (handedness == 'Right') != bool(mirrored)
    towards = facing < 0 if right else facing > 0
    return 'palm-up' if towards else 'palm-down'


def palm_centre(points):
    points = numpy.asarray(points, float)
    return points[list(PALM_POINTS)].mean(axis=0)


def palm_interior(points):
    """Pixels halfway between the palm centre and each palm point: inside the palm.

    Extra places to read the palm's depth. Near objects leave wide bands with
    no depth beside them; the sweet held at HOME sits just below the palm in
    the image and blanked the palm centre of near palms for whole rounds
    (2026-12-09, pick5).
    """
    points = numpy.asarray(points, float)[:, :2]
    palm = points[list(PALM_POINTS)]
    centre = palm.mean(axis=0)
    return [tuple((centre + p) / 2.0) for p in palm]


def palm_in_3d(centre_px, depth, colour_shape, plane=None, radius=3, extra_px=()):
    """{'camera_mm': [x, y, z], 'height_mm': h or None} for a colour pixel, or None.

    Depth is looked up by scaling the pixel to the depth image (the two sensors
    are about 12 mm apart and not registered), then back-projected with the
    depth intrinsics. With `extra_px` (other pixels on the same palm), the
    depth is the median over every one of them that has any.
    """
    if depth is None:
        return None
    readings = [capture.depth_at(depth, colour_shape, x, y, radius=radius)
                for x, y in [tuple(centre_px[:2])] + [tuple(p[:2]) for p in extra_px]]
    readings = [r for r in readings if r is not None]
    if not readings:
        return None
    z = float(numpy.median(readings))
    u = centre_px[0] * depth.shape[1] / float(colour_shape[1])
    v = centre_px[1] * depth.shape[0] / float(colour_shape[0])
    point = numpy.array([(u - table_plane.CX_DEPTH) * z / table_plane.FX_DEPTH,
                         (v - table_plane.CY_DEPTH) * z / table_plane.FY_DEPTH,
                         float(z)])
    height = None
    if plane is not None:
        normal, offset = plane[0], plane[1]
        height = float(normal @ point + offset)
    return {'camera_mm': [round(float(c), 1) for c in point],
            'height_mm': None if height is None else round(height, 1)}


# ---- MediaPipe ---------------------------------------------------------------------

class HandDetector(object):
    """Thin wrapper round MediaPipe's HandLandmarker. `video=True` tracks between frames."""

    def __init__(self, model_path=MODEL_PATH, num_hands=2, min_confidence=0.5, video=False):
        import mediapipe
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        if not Path(model_path).exists():
            raise FileNotFoundError('{} missing; download it from {}'.format(model_path, MODEL_URL))
        self._mp = mediapipe
        self.video = video
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence)
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_ms = -1

    def detect(self, bgr, timestamp_ms=None):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=numpy.ascontiguousarray(rgb))
        if self.video:
            stamp = int(timestamp_ms if timestamp_ms is not None else time.monotonic() * 1000)
            stamp = max(stamp, self.last_ms + 1)        # MediaPipe wants strictly increasing
            self.last_ms = stamp
            result = self.landmarker.detect_for_video(image, stamp)
        else:
            result = self.landmarker.detect(image)
        height, width = bgr.shape[:2]
        hands = []
        for index, landmarks in enumerate(result.hand_landmarks):
            points = numpy.array([[p.x * width, p.y * height] for p in landmarks])
            z = numpy.array([p.z * width for p in landmarks])
            category = result.handedness[index][0]
            facing = palm_facing(points, z)
            hands.append(Hand(points=points, z=z, handedness=category.category_name,
                              handedness_score=float(category.score), winding=palm_winding(points),
                              facing=facing, orientation=palm_orientation(facing, category.category_name),
                              palm=palm_centre(points)))
        return hands

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---- reporting -----------------------------------------------------------------------

def describe(hand, place=None):
    item = {'handedness': hand.handedness, 'handedness_score': round(hand.handedness_score, 2),
            'facing': round(hand.facing, 2), 'winding': round(hand.winding, 2),
            'orientation': hand.orientation,
            'palm_px': [round(float(v)) for v in hand.palm],
            'width_px': round(float(numpy.ptp(hand.points[:, 0])))}
    if place is not None:
        item.update(place)
    return item


def annotate(bgr, hands, places=None):
    colours = {'palm-up': (0, 200, 0), 'palm-down': (0, 0, 255), 'unsure': (0, 200, 255)}
    for index, hand in enumerate(hands):
        colour = colours[hand.orientation]
        points = hand.points.astype(int)
        for a, b in BONES:
            cv2.line(bgr, tuple(points[a]), tuple(points[b]), colour, 2)
        for point in points:
            cv2.circle(bgr, tuple(point), 4, (255, 255, 255), -1)
        cv2.circle(bgr, tuple(hand.palm.astype(int)), 9, colour, -1)
        label = '{} {} {:.2f} f{:+.2f}'.format(hand.orientation, hand.handedness,
                                              hand.handedness_score, hand.facing)
        place = (places or [None] * len(hands))[index]
        if place and place.get('height_mm') is not None:
            label += ' h{:.0f}mm'.format(place['height_mm'])
        x, y = int(points[:, 0].min()), max(25, int(points[:, 1].min()) - 12)
        cv2.putText(bgr, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    return bgr


def run_images(paths, out_dir):
    with HandDetector(min_confidence=0.3) as detector:
        for path in paths:
            bgr = cv2.imread(str(path))
            if bgr is None:
                print('{}: cannot read'.format(path))
                continue
            start = time.perf_counter()
            hands = detector.detect(bgr)
            ms = (time.perf_counter() - start) * 1000.0
            print(json.dumps({'image': str(path), 'ms': round(ms), 'hands': [describe(h) for h in hands]}))
            if out_dir is not None:
                cv2.imwrite(str(Path(out_dir) / (Path(path).stem + '_hands.jpg')), annotate(bgr, hands))


def run_live(seconds, out_dir, host, port, save_every_s=1.0, save_raw=False):
    import roslibpy
    client = roslibpy.Ros(host=host, port=port)
    try:
        client.run(timeout=10)
    except Exception:
        pass
    if not client.is_connected:
        print('cannot reach rosbridge at ws://{}:{}'.format(host, port))
        client.terminate()
        return 1
    buffer = capture.FrameBuffer()
    colour_topic = roslibpy.Topic(client, capture.COLOUR_TOPIC, 'sensor_msgs/msg/CompressedImage',
                                  queue_length=1)
    depth_topic = roslibpy.Topic(client, capture.DEPTH_TOPIC, 'sensor_msgs/msg/Image', queue_length=1)
    colour_topic.subscribe(buffer.on_colour)
    depth_topic.subscribe(buffer.on_depth)
    rng = numpy.random.default_rng(0)
    plane, last_entry, last_saved = None, None, -1e9
    counts = {'frames': 0, 'with_hand': 0, 'two_hands': 0, 'palm-up': 0, 'palm-down': 0, 'unsure': 0}
    heights, timings = [], []
    # Every processed frame, keypoints included, so rules can be re-scored later.
    log = open(Path(out_dir) / 'frames.jsonl', 'w', encoding='utf-8') if out_dir is not None else None
    try:
        with HandDetector(video=True) as detector:
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                entry = buffer.latest_colour()
                if entry is None or entry is last_entry:
                    time.sleep(0.01)
                    continue
                last_entry = entry
                bgr = capture.decode_colour(entry[0])
                if bgr is None:
                    continue
                depth_entry, _ = buffer.nearest_depth(entry[2])
                depth = capture.decode_depth(depth_entry[0]) if depth_entry is not None else None
                if depth is not None and plane is None:
                    plane = table_plane.fit_plane(depth, rng)
                start = time.perf_counter()
                hands = detector.detect(bgr, timestamp_ms=entry[2] * 1000.0)
                timings.append((time.perf_counter() - start) * 1000.0)
                places = [palm_in_3d(h.palm, depth, bgr.shape, plane) for h in hands]
                counts['frames'] += 1
                if hands:
                    counts['with_hand'] += 1
                if len(hands) > 1:
                    counts['two_hands'] += 1
                for hand, place in zip(hands, places):
                    counts[hand.orientation] += 1
                    if place and place.get('height_mm') is not None:
                        heights.append(place['height_mm'])
                now = time.monotonic()
                elapsed = seconds - (end - now)
                if log is not None:
                    items = []
                    for hand, place in zip(hands, places):
                        item = describe(hand, place)
                        item['points'] = [[round(float(x), 1), round(float(y), 1), round(float(z), 1)]
                                          for (x, y), z in zip(hand.points, hand.z)]
                        items.append(item)
                    log.write(json.dumps({'t': round(elapsed, 3), 'stamp': round(entry[2], 6), 'hands': items}) + '\n')
                if now - last_saved >= save_every_s:
                    last_saved = now
                    print('t={:5.1f} '.format(elapsed) + ('; '.join(
                        '{} {} f{:+.2f} h{}'.format(h.handedness, h.orientation, h.facing,
                                                    '-' if not p or p.get('height_mm') is None
                                                    else '{:.0f}'.format(p['height_mm']))
                        for h, p in zip(hands, places)) or 'no hand'), flush=True)
                    if out_dir is not None:
                        name = 'live_{:05.1f}'.format(elapsed)
                        if save_raw:
                            # The camera's own JPEG, before any overlay, for colour work.
                            (Path(out_dir) / (name + '_raw.jpg')).write_bytes(capture.colour_bytes(entry[0]))
                        cv2.imwrite(str(Path(out_dir) / (name + '.jpg')), annotate(bgr, hands, places))
    finally:
        if log is not None:
            log.close()
        colour_topic.unsubscribe()
        depth_topic.unsubscribe()
        client.terminate()
    summary = dict(counts)
    summary['table_plane'] = plane is not None
    if timings:
        summary['detect_ms_p50'] = round(float(numpy.percentile(timings, 50)), 1)
        summary['detect_ms_p95'] = round(float(numpy.percentile(timings, 95)), 1)
        summary['processed_fps'] = round(counts['frames'] / float(seconds), 1)
    if heights:
        summary['palm_height_mm_p50'] = round(float(numpy.median(heights)), 1)
    print('summary ' + json.dumps(summary), flush=True)
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='MediaPipe hand check: palm up/down and 3D palm.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--images', nargs='+', help='Saved colour frames to run on.')
    source.add_argument('--live', type=float, metavar='SECONDS',
                        help='Run on the camera through rosbridge for this long. Does not move the arm.')
    parser.add_argument('--out', help='Folder for annotated frames.')
    parser.add_argument('--raw', action='store_true',
                        help='Live: also keep the untouched camera frame next to each annotated one.')
    parser.add_argument('--every', type=float, default=1.0, metavar='SECONDS',
                        help='Live: print and save a frame this often (every frame is logged).')
    parser.add_argument('--host', default='192.168.2.4')
    parser.add_argument('--port', type=int, default=9090)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_dir = None
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
    if args.images:
        run_images(args.images, out_dir)
        return 0
    return run_live(args.live, out_dir, args.host, args.port,
                    save_every_s=max(0.1, args.every), save_raw=args.raw)


if __name__ == '__main__':
    sys.exit(main())
