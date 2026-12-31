#!/usr/bin/env python3

"""Drive the arm so a red object lands under the gripper, using vision only.

No learning, no joint feedback, no inverse kinematics and no calibration beyond
the three constants below. The loop is: find the target in the image, take the
error against the gripper's known image position, convert that error to joint
degrees through a measured Jacobian, command it, repeat.

Everything it relies on was measured on this robot and is recorded in
docs/MEASUREMENTS.md:

  * The camera is bolted to arm link arm4, so joints 1-4 move the image.
  * The gripper hangs off arm5, whose rotation axis is nearly collinear with
    the offset to it, so the gripper moves at most 0.88 mm through a full
    revolution of joint 5 and therefore projects to a FIXED pixel. Confirmed by
    lock-in detection at four very different poses: (707, 680) +- 1.1 px. The
    loop never has to find the gripper.
  * The image Jacobian near the working pose.

Two stages, because they carry different risk. "align" turns the arm until the
target sits under the gripper pixel, which only ever points the arm. "approach"
then reduces the remaining range, which drives the gripper towards the table
and can collide with it, so it is opt-in and step-limited.

Dry-run by default: it prints what it detects and what it would send, and
touches nothing.
"""

import argparse
import base64
import math
import sys
import time

import cv2
import numpy
import roslibpy

import arm_control

COLOR_TOPIC = '/high_camera/color/image_raw/compressed'
DEPTH_TOPIC = '/high_camera/depth/image_raw'

# Gripper image position. Measured by toggling the gripper through three
# open/close cycles at four poses and keeping only pixels that changed every
# time, which rejects anything else moving in the room.
GRIPPER_PX = (707.0, 680.0)

# Image Jacobian, px of image motion per degree of joint command, evaluated at
# the image centre near pose [90, 120, 10, 10, 90, 90]. Joint 1 pans, joints
# 2-4 tilt. Only joints 1 and 4 are used: all of 2, 3 and 4 do nearly the same
# thing, so any pair among them is degenerate (condition 88 to 212), while
# joint 1 with joint 4 conditions at 1.2.
J_ALIGN = numpy.array([[-11.70, 0.63],    # dx from joint1, joint4
                       [1.55, 14.34]])    # dy from joint1, joint4
ALIGN_JOINTS = (0, 3)   # joint1, joint4
APPROACH_JOINT = 1      # joint2 sets reach

# All four columns, needed to predict where the target will land after a
# commanded move. Gating a tracker on the *previous* position fails as soon as
# the arm makes a large move: one descent waypoint changes joints 2 and 3 by
# 17 and 11 degrees, which shifts the image by about 412 px, far beyond any
# sane jump limit. Predicting first keeps the gate tight without losing track.
J_FULL = numpy.array([[-11.70, 0.42, 0.86, 0.63],
                      [1.55, 13.80, 16.09, 14.34]])


def predict_target(previous_px, joint_delta):
    """Where a tracked point should move to after a joint change.

    joint_delta is degrees for joints 1-4. Returns the predicted pixel, or None
    if there was nothing to predict from.
    """
    if previous_px is None:
        return None
    shift = J_FULL @ numpy.asarray(joint_delta, dtype=numpy.float64)
    return previous_px[0] + float(shift[0]), previous_px[1] + float(shift[1])

# Depth intrinsics, for turning a depth pixel into millimetres.
DEPTH_SCALE = 2.0  # colour is 1280x720, depth 640x360, same field of view.

# Colour is thresholded in Lab rather than on HSV hue. The wrapper is dark
# (L about 47) and hue is unstable at low lightness: the sweet's median hue sat
# three degrees outside a 170-179 red band and only 105 px passed. Lab's a* and
# b* are chroma axes and do not care how dark the pixel is. At a* > 140 the
# sweet gave 938 px with zero false regions, while the whole frame's 99.5th
# percentile was 138.
DEFAULT_A_STAR = 140

# Generalised to any colour by treating it as a direction in the a*-b* plane
# and thresholding the projection onto it. OpenCV's 8-bit Lab puts neutral at
# 128 on both axes, with a* running green to red and b* blue to yellow, so:
#
#     chroma = (a - 128) * dx + (b - 128) * dy
#
# Directions taken from the actual Lab chroma of saturated sRGB colours, not
# guessed. Guessing got blue wrong: pure blue is a* = +79, b* = -108, so it
# leans towards red on the a* axis rather than sitting at (0, -1).
#
# 'red' is the exception and stays on the bare a* axis, because that is what
# was validated on the sweet and the true red direction would break it. The
# wrapper's chroma is (13, 0), which projects to 13 on the a* axis but only
# 10.0 on the true red direction of (0.767, 0.642), below the threshold of 12.
#
# The cost of that choice, stated plainly: the a* axis is really a "not green"
# test, and pure blue projects to +79 on it, so a strongly blue object would
# also pass --colour red. Nothing in the test scene did, but it is a real
# weakness. For any object that is not this sweet, prefer sampling its own
# direction with --colour @x,y.
COLOUR_DIRECTIONS = {
    'red': (1.000, 0.000),
    'red-sat': (0.767, 0.642),
    'green': (-0.720, 0.694),
    'blue': (0.590, -0.807),
    'yellow': (-0.226, 0.974),
    'orange': (0.442, 0.897),
    'pink': (0.973, -0.231),
    'cyan': (-0.960, -0.280),
    'purple': (0.732, -0.682),
    'magenta': (0.849, -0.528),
}
DEFAULT_CHROMA = DEFAULT_A_STAR - 128     # 12


def parse_colour(spec, bgr=None):
    """Turn a --colour argument into a chroma direction.

    Accepts a name from COLOUR_DIRECTIONS, a literal "dx,dy", or "@x,y" to
    sample the direction from that pixel of `bgr`. Sampling is the robust
    option for an object that is not one of the idealised colours, which is
    most objects: it asks the thing itself what colour it is.
    """
    spec = str(spec).strip()
    if spec.startswith('@'):
        if bgr is None:
            raise ValueError('sampling a colour needs a frame')
        x, y = (int(float(v)) for v in spec[1:].split(','))
        patch = cv2.cvtColor(bgr[max(0, y - 6):y + 7, max(0, x - 6):x + 7],
                             cv2.COLOR_BGR2LAB).astype(float)
        a = float(numpy.median(patch[:, :, 1])) - 128.0
        b = float(numpy.median(patch[:, :, 2])) - 128.0
        length = (a * a + b * b) ** 0.5
        if length < 3.0:
            raise ValueError(
                'that pixel is nearly neutral (chroma {:.1f}); pick a more '
                'colourful part of the object'.format(length))
        return (a / length, b / length), length
    if ',' in spec:
        dx, dy = (float(v) for v in spec.split(','))
        return (dx, dy), None
    if spec not in COLOUR_DIRECTIONS:
        raise ValueError('unknown colour {!r}; known: {}'.format(
            spec, ', '.join(sorted(COLOUR_DIRECTIONS))))
    return COLOUR_DIRECTIONS[spec], None


def colour_margin(bgr, colour, target_px, threshold=DEFAULT_CHROMA):
    """How far the target's chroma stands above the rest of the frame.

    Returns (target_projection, frame_99_5_percentile). A margin near zero means
    the colour choice will not separate the object from its background, which is
    worth knowing before the arm moves rather than after.

    Measured over the detected blob's own pixels, not a window at its centroid.
    That distinction matters: on a concave blob, such as the printing wrapped
    round a biscuit bar, the centroid lands off the object entirely and the
    window reported a chroma of zero for a blob that had clearly passed the
    threshold.
    """
    mask, projection = chroma_mask(bgr, colour, threshold)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, numpy.ones((5, 5), numpy.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, numpy.ones((9, 9), numpy.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        return None, float(numpy.percentile(projection, 99.5))
    best, best_distance = None, None
    for label in range(1, count):
        dx = centroids[label][0] - target_px[0]
        dy = centroids[label][1] - target_px[1]
        distance = dx * dx + dy * dy
        if best is None or distance < best_distance:
            best, best_distance = label, distance
    inside = projection[labels == best]
    if inside.size == 0:
        return None, float(numpy.percentile(projection, 99.5))
    # The background percentile must exclude the target, or a large target
    # dominates its own baseline. A blue biscuit filling 15000 px reported a
    # target chroma of 69 against a "background" of 68, a margin of +1, purely
    # because the biscuit was most of what the 99.5th percentile was measuring.
    outside = projection[labels != best]
    background = float(numpy.percentile(outside, 99.5)) if outside.size else 0.0
    return float(numpy.percentile(inside, 75)), background


def chroma_mask(bgr, colour='red', threshold=DEFAULT_CHROMA):
    """Pixels whose chroma points far enough towards `colour`.

    `colour` is a name from COLOUR_DIRECTIONS or a (dx, dy) pair in the a*-b*
    plane. The direction is normalised, so the threshold means the same thing
    whichever colour is asked for.
    """
    direction = COLOUR_DIRECTIONS[colour] if isinstance(colour, str) else colour
    length = (direction[0] ** 2 + direction[1] ** 2) ** 0.5
    if length <= 0:
        raise ValueError('colour direction must be non-zero')
    dx, dy = direction[0] / length, direction[1] / length

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(numpy.int16)
    projection = (lab[:, :, 1] - 128) * dx + (lab[:, :, 2] - 128) * dy
    return (projection > threshold).astype(numpy.uint8), projection


def parse_args():
    parser = argparse.ArgumentParser(
        description='Visual servo a red target under the gripper. Dry-run by default.')
    parser.add_argument('--host', default='192.168.2.4')
    parser.add_argument('--port', type=int, default=9090)
    parser.add_argument('--a-star', type=int, default=DEFAULT_A_STAR,
                        help='Lab a* threshold for "red". 128 is neutral.')
    parser.add_argument('--min-area', type=int, default=150,
                        help='Smallest blob in px accepted as the target.')
    parser.add_argument('--tolerance', type=float, default=25.0,
                        help='Alignment is done when the error falls below this, in px.')
    parser.add_argument('--gain', type=float, default=0.35,
                        help='Fraction of the computed correction applied per step.')
    parser.add_argument('--max-step', type=float, default=3.0,
                        help='Largest joint change per step, in degrees.')
    parser.add_argument('--max-steps', type=int, default=25)
    parser.add_argument('--min-range', type=float, default=180.0,
                        help='Abort if the measured range to the target falls below '
                             'this, in mm. Aligning tilts the wrist down, which '
                             'carries the gripper towards the table.')
    parser.add_argument('--approach', action='store_true',
                        help='After aligning, also close the remaining range. '
                             'This drives the gripper towards the table.')
    parser.add_argument('--approach-mm', type=float, default=150.0,
                        help='Stop approaching at this range, in mm.')
    parser.add_argument('--home', action='store_true',
                        help='Start by driving to the factory rest pose.')
    parser.add_argument('--assume-pose', type=int, nargs=6,
                        metavar=('J1', 'J2', 'J3', 'J4', 'J5', 'J6'),
                        help='Declare the pose the arm is already in.')
    parser.add_argument('--execute', action='store_true',
                        help='Actually move. Without this nothing is sent.')
    return parser.parse_args()


class Streams(object):
    """Latest colour and depth frame over one rosbridge connection."""

    def __init__(self, client, colour_sink=None):
        self._colour = None
        self._depth = None
        self.n_colour = 0
        self.colour_sink = colour_sink
        self.colour_topic = roslibpy.Topic(
            client, COLOR_TOPIC, 'sensor_msgs/msg/CompressedImage',
            throttle_rate=100, queue_length=1, queue_size=1)
        self.depth_topic = roslibpy.Topic(
            client, DEPTH_TOPIC, 'sensor_msgs/msg/Image',
            throttle_rate=200, queue_length=1, queue_size=1)
        self.colour_topic.subscribe(self._on_colour)
        self.depth_topic.subscribe(self._on_depth)

    def _on_colour(self, message):
        self._colour = message['data']
        self.n_colour += 1
        if self.colour_sink is not None:
            self.colour_sink(self._colour)

    def _on_depth(self, message):
        self._depth = message

    def wait(self, timeout=10.0):
        deadline = time.time() + timeout
        while self._colour is None and time.time() < deadline:
            time.sleep(0.02)
        return self._colour is not None

    def colour(self, timeout=5.0):
        """Next colour frame to arrive after this call, as BGR."""
        start = self.n_colour
        deadline = time.time() + timeout
        while self.n_colour == start and time.time() < deadline:
            time.sleep(0.005)
        if self._colour is None:
            return None
        raw = base64.b64decode(self._colour)
        if not raw:
            return None
        return cv2.imdecode(numpy.frombuffer(raw, numpy.uint8), cv2.IMREAD_COLOR)

    def depth(self):
        message = self._depth
        if message is None:
            return None
        height, width = message['height'], message['width']
        raw = base64.b64decode(message['data'])[:height * width * 2]
        if len(raw) < height * width * 2:
            return None
        return numpy.frombuffer(raw, numpy.uint16).reshape(height, width)

    def close(self):
        self.colour_topic.unsubscribe()
        self.depth_topic.unsubscribe()


def colour_components(bgr, colour, threshold=DEFAULT_CHROMA):
    """cv2.connectedComponentsWithStats of the cleaned-up colour mask.

    find_target and target_blob_geometry both start from this. It is most of
    what either costs (about 15 ms), so a caller that needs both on one frame
    computes it once and passes it to each as `components`.
    """
    mask, _ = chroma_mask(bgr, colour, threshold)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, numpy.ones((5, 5), numpy.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, numpy.ones((9, 9), numpy.uint8))
    return cv2.connectedComponentsWithStats(mask, connectivity=8)


def find_target(bgr, a_star, min_area, previous=None, max_jump=120.0,
                colour='red', components=None):
    """Locate the coloured target. Returns (cx, cy, area, rivals) or None.

    Picking simply the largest red blob is not enough. Human skin also sits
    high on a*, so a hand in the frame produces rival regions, and on one run a
    rival briefly grew larger than the target: the detection jumped 539 px
    across the frame and the loop issued a 3 degree command from it before
    recovering. So once the target has been seen, only blobs within max_jump of
    the last position are eligible, because a sweet on a table cannot
    teleport. Returning None is the honest answer when nothing qualifies; the
    caller skips the step rather than steering from a bad fix.

    `components` is colour_components(bgr, colour, a_star - 128), if the caller
    already has it.
    """
    # a_star keeps its name and its meaning for red, where a* > a_star is the
    # same test as chroma > a_star - 128 along the red direction.
    if components is None:
        components = colour_components(bgr, colour, a_star - 128)
    count, labels, stats, centroids = components
    blobs = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= min_area:
            blobs.append((area, centroids[label][0], centroids[label][1]))
    if not blobs:
        return None

    rivals = len(blobs) - 1
    if previous is not None:
        near = [b for b in blobs
                if ((b[1] - previous[0]) ** 2 + (b[2] - previous[1]) ** 2) ** 0.5 <= max_jump]
        if not near:
            return None
        blobs = near
    blobs.sort(reverse=True)
    area, cx, cy = blobs[0]
    return cx, cy, area, rivals


def target_blob_geometry(bgr, colour, target_px, threshold=DEFAULT_CHROMA,
                         components=None):
    """Shape of the colour component nearest ``target_px``.

    In addition to the axis-aligned bounds, return the component's principal
    axis and robust lengths along/across it.  Those quantities stay meaningful
    when a diagonal package touches the image edge, unlike the width and height
    of an axis-aligned box.  The principal axis is a line, so its sign is
    deliberately arbitrary; callers choose the sign that points towards the
    clipped edge.

    `components` is colour_components(bgr, colour, threshold), if the caller
    already has it.
    """
    if components is None:
        components = colour_components(bgr, colour, threshold)
    count, labels, stats, centroids = components
    if count < 2:
        return None
    candidates = range(1, count)
    label = min(candidates, key=lambda item: (
        (centroids[item][0] - target_px[0]) ** 2
        + (centroids[item][1] - target_px[1]) ** 2))
    rows, columns = numpy.nonzero(labels == label)
    if len(columns) < 5:
        return None
    points = numpy.column_stack((columns, rows)).astype(numpy.float64)
    centre = numpy.asarray(centroids[label], dtype=numpy.float64)
    covariance = numpy.cov(points - centre, rowvar=False)
    values, vectors = numpy.linalg.eigh(covariance)
    axis = vectors[:, int(numpy.argmax(values))]
    # Give repeated measurements a stable representation.  The line itself is
    # still unsigned: (-u) and (+u) describe the same object orientation.
    if axis[0] < 0.0 or (abs(axis[0]) < 1e-9 and axis[1] < 0.0):
        axis = -axis
    normal = numpy.array((-axis[1], axis[0]))
    along = points @ axis
    across = points @ normal
    long_px = float(numpy.percentile(along, 99) - numpy.percentile(along, 1))
    short_px = float(numpy.percentile(across, 99) - numpy.percentile(across, 1))
    angle_deg = math.degrees(math.atan2(axis[1], axis[0])) % 180.0
    return dict(
        bounds=tuple(int(value) for value in stats[label, :4]),
        centre=(float(centre[0]), float(centre[1])),
        axis=(float(axis[0]), float(axis[1])),
        angle_deg=angle_deg,
        long_px=long_px,
        short_px=short_px,
        area_px=int(stats[label, cv2.CC_STAT_AREA]))


def target_blob_bounds(bgr, colour, target_px, threshold=DEFAULT_CHROMA):
    """Compatibility wrapper returning only the nearest component's bounds."""
    geometry = target_blob_geometry(bgr, colour, target_px, threshold)
    return geometry['bounds'] if geometry is not None else None


def clipped_centre_offset(initial, current, edge, previous=(0.0, 0.0),
                          smoothing=0.5, max_offset_px=None):
    """Estimate the hidden-half correction for a clipped elongated blob.

    ``initial`` is a complete view and ``current`` is the visible component.
    The short side, which remains visible when a bar leaves through one end,
    estimates image scale.  The missing part of the long side then moves the
    visible centroid by half that missing length towards the clipped edge.

    The edge chooses the sign of the otherwise unsigned PCA axis.  A low-pass
    filter avoids commanding a discontinuity from one noisy segmentation.
    ``max_offset_px`` is only a safety envelope; the commanded magnitude comes
    from the measured missing length rather than that limit.
    """
    if initial is None or current is None or edge is None:
        return None
    initial_short = float(initial.get('short_px') or 0.0)
    current_short = float(current.get('short_px') or 0.0)
    if initial_short <= 1.0 or current_short <= 1.0:
        return None
    scale = max(0.5, min(4.0, current_short / initial_short))
    expected = float(initial['long_px']) * scale
    visible = float(current['long_px'])
    missing = max(0.0, expected - visible)
    magnitude = 0.5 * missing
    if max_offset_px is not None:
        magnitude = min(float(max_offset_px), magnitude)

    outward = {
        'left': numpy.array((-1.0, 0.0)),
        'right': numpy.array((1.0, 0.0)),
        'top': numpy.array((0.0, -1.0)),
        'bottom': numpy.array((0.0, 1.0)),
    }.get(edge)
    if outward is None:
        return None
    axis = numpy.asarray(current['axis'], dtype=numpy.float64)
    if float(axis @ outward) < 0.0:
        axis = -axis
    raw = axis * magnitude
    old = numpy.asarray(previous, dtype=numpy.float64)
    alpha = max(0.0, min(1.0, float(smoothing)))
    filtered = (1.0 - alpha) * old + alpha * raw
    return dict(
        offset=(float(filtered[0]), float(filtered[1])),
        raw_offset=(float(raw[0]), float(raw[1])),
        scale=scale,
        expected_long_px=expected,
        visible_long_px=visible,
        missing_long_px=missing,
        magnitude_px=float(numpy.linalg.norm(filtered)))


def line_angle_delta(target_deg, current_deg):
    """Shortest signed rotation between two unoriented image lines."""
    return (float(target_deg) - float(current_deg) + 90.0) % 180.0 - 90.0


def target_range_mm(depth, colour_px, search=30):
    """Range to the target in mm, or None.

    Depth is not registered to colour on this driver, so a colour pixel maps to
    a depth pixel only approximately: the two sensors are about 12 mm apart,
    which is tens of pixels of parallax at close range. Rather than trust the
    mapping, this searches a window and takes a low percentile, because the
    target stands proud of the table and is therefore nearer than everything
    around it.
    """
    if depth is None:
        return None
    height, width = depth.shape
    cx = int(colour_px[0] / DEPTH_SCALE)
    cy = int(colour_px[1] / DEPTH_SCALE)
    x0, x1 = max(0, cx - search), min(width, cx + search + 1)
    y0, y1 = max(0, cy - search), min(height, cy + search + 1)
    patch = depth[y0:y1, x0:x1]
    valid = patch[(patch > 100) & (patch < 1200)]
    if valid.size < 20:
        return None
    return float(numpy.percentile(valid, 10))


def solve_align(error_px, gain, max_step):
    """Joint degrees for joints 1 and 4 that reduce a pixel error."""
    # The Jacobian maps joint degrees to motion of image content. To bring the
    # target to the gripper pixel, content must move by (gripper - target),
    # which is the negative of the error.
    desired = -numpy.asarray(error_px, dtype=numpy.float64)
    delta = numpy.linalg.solve(J_ALIGN, desired) * gain
    largest = numpy.abs(delta).max()
    if largest > max_step:
        delta = delta * (max_step / largest)
    return delta


def main():
    args = parse_args()
    if bool(args.home) == bool(args.assume_pose):
        raise SystemExit('Choose exactly one of --home or --assume-pose.')
    if args.execute:
        print('This will MOVE the real arm under closed-loop visual control.')
        print('Clear the workspace and be ready to cut power.')
        if args.approach:
            print('--approach is on, so the gripper will be driven towards the table.')
        if not arm_control.confirm_execute():
            raise SystemExit('Cancelled.')

    client = arm_control.connect(args.host, args.port)
    link = arm_control.ArmLink(client, args.execute)
    streams = Streams(client)

    try:
        if not streams.wait():
            raise RuntimeError('No camera frames. Is the camera driver running?')

        if args.home:
            pose = list(arm_control.HOME_POSE)
            print('Homing to {}.'.format(pose))
            link.send(pose, arm_control.HOMING_TIME_MS)
            if args.execute:
                time.sleep(arm_control.HOMING_TIME_MS / 1000.0 + 1.0)
        else:
            pose = arm_control.clamp_pose(args.assume_pose)
            print('Assuming the arm is at {}.'.format(pose))

        print('Gripper pixel {}, tolerance {:.0f} px, gain {:.2f}, max step {:.1f} deg'.format(
            GRIPPER_PX, args.tolerance, args.gain, args.max_step))
        print('Mode: {}\n'.format('EXECUTE' if args.execute else 'DRY-RUN'))
        print('{:>4} {:>16} {:>7} {:>16} {:>8} {:>20}'.format(
            'step', 'target px', 'area', 'error px', 'range', 'command'))
        print('-' * 78)

        aligned = False
        previous = None
        lost = 0
        for step in range(1, args.max_steps + 1):
            bgr = streams.colour()
            if bgr is None:
                print('{:>4}  no colour frame'.format(step))
                break
            found = find_target(bgr, args.a_star, args.min_area, previous)
            if found is None:
                lost += 1
                print('{:>4}  no target within {:.0f} px of the last fix '
                      '(a* > {}, min area {}); skipping, {} in a row'.format(
                          step, 120.0, args.a_star, args.min_area, lost))
                if lost >= 4:
                    print('       lost for {} consecutive steps; stopping'.format(lost))
                    break
                if args.execute:
                    time.sleep(0.4)
                    continue
                break
            lost = 0
            cx, cy, area, rivals = found
            previous = (cx, cy)
            error = (cx - GRIPPER_PX[0], cy - GRIPPER_PX[1])
            magnitude = (error[0] ** 2 + error[1] ** 2) ** 0.5
            range_mm = target_range_mm(streams.depth(), (cx, cy))
            range_text = '{:.0f} mm'.format(range_mm) if range_mm else '--'

            if range_mm is not None and range_mm < args.min_range:
                print('{:>4} {:>8.1f},{:<7.1f} {:>7} {:>16} {:>8} {:>20}'.format(
                    step, cx, cy, area, 'RANGE STOP', range_text, ''))
                print('       range {:.0f} mm is below the {:.0f} mm floor; stopping '
                      'before the gripper reaches the table'.format(range_mm, args.min_range))
                break

            if magnitude <= args.tolerance:
                print('{:>4} {:>8.1f},{:<7.1f} {:>7} {:>16} {:>8} {:>20}'.format(
                    step, cx, cy, area, 'ALIGNED', range_text, ''))
                aligned = True
                break

            delta = solve_align(error, args.gain, args.max_step)
            target_pose = list(pose)
            for slot, index in enumerate(ALIGN_JOINTS):
                target_pose[index] = int(round(pose[index] + delta[slot]))
            target_pose = arm_control.clamp_pose(target_pose)
            command = 'j1 {:+d} j4 {:+d}'.format(
                target_pose[ALIGN_JOINTS[0]] - pose[ALIGN_JOINTS[0]],
                target_pose[ALIGN_JOINTS[1]] - pose[ALIGN_JOINTS[1]])
            print('{:>4} {:>8.1f},{:<7.1f} {:>7} {:>8.0f},{:<7.0f} {:>8} {:>20}'.format(
                step, cx, cy, area, error[0], error[1], range_text, command))
            if rivals:
                print('       note: {} other red region(s); using the largest'.format(rivals))

            if target_pose == pose:
                print('       correction rounded to zero; stopping')
                break
            pose = target_pose
            if args.execute:
                link.send(pose, 600)
                time.sleep(1.2)
            else:
                break  # One illustrative step is enough without moving.

        print('-' * 78)
        if not args.execute:
            print('Dry run: one step shown. Add --execute to close the loop.')
        elif aligned:
            print('Aligned within {:.0f} px.'.format(args.tolerance))
            if args.approach:
                print('\nApproach stage is not yet implemented; alignment only.')
                print('Remaining range is printed above: the target sits on the line')
                print('through the gripper, but still further along it.')
        else:
            print('Did not converge in {} steps.'.format(args.max_steps))
    finally:
        print('\nLast commanded pose: {}'.format(pose))
        print('Resume with --assume-pose {}'.format(' '.join(str(v) for v in pose)))
        streams.close()
        link.close()
        client.terminate()
    return 0


if __name__ == '__main__':
    sys.exit(main())
