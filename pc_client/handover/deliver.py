#!/usr/bin/env python3

"""Hand the held sweet over: find a raised palm from HOME, wait until it is still, move, open, come back.

    python -m pc_client.handover.deliver                          # dry run: camera only, nothing moves
    python -m pc_client.handover.deliver --target 240,0,40        # dry run: plan for a fixed spot
    python -m pc_client.handover.deliver --execute --load         # sweet put in the jaws by hand
    python -m pc_client.handover.deliver --execute --load --target 240,0,40   # drop into a cup there
    python -m pc_client.handover.deliver --execute --pick         # expert pick, carry HOME, deliver
python -m pc_client.handover.deliver --execute --pick --count 5 --keep-going   # a new sweet each round

Without --execute nothing is sent to the arm, which is assumed to be at HOME.

How a delivery goes, from the measurements in docs/HANDOVER_DEMO.md:

* **Find the palm from HOME.** At the release pose the palm is under the jaws
  and out of view, so it is found from HOME and the arm then moves without
  looking. hand_detect gives a palm-up hand and the palm centre in the camera
  frame; that is turned into base_link with the arm's forward kinematics, with
  the camera's tilt and height corrected by the table plane seen at the start
  (the model looks about 5 degrees too shallow).
* **Wait until it is still.** A hand that has just come in moves 3-8 cm for
  the first 4-8 s. The arm leaves only once the palm has stayed within
  SETTLE_SPREAD_MM for SETTLE_WINDOW_S; after that the measured drift was
  about 2 cm (p95) over the next 3 s, and at most 18 mm upwards.
* **Release just above it.** The sweet (GRIP_DEPTH_MM below the gripper
  origin) is put RELEASE_CLEARANCE_MM above the palm, plus COMMAND_MARGIN_MM
  because the real arm sits up to 9 mm below the model. The pose is solved by
  search over joints 2-4, preferring the jaws pointing down, and the joint
  path there is checked never to dip below the release height.
* **Move, open, return.** The move is timed at MOVE_MS_PER_DEG, capped at
  MAX_MOVE_MS, so it arrives within about 3 s. The jaws open, the sweet drops,
  the arm goes HOME.

What this does not do yet: watch the hand during the move, or decide from the
picture at the release pose whether to open (that picture is saved, with
whether a hand was seen, to decide later whether it can be trusted).
"""

import argparse
import json
import math
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy

import arm_control
import gripper_state
import kinematics
import pick_and_place as pick
import table_plane
from pc_client.handover import hand_detect
from pc_client.handover import live
from pc_client.red_rl import collect

REPO = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO / 'datasets' / 'handover_deliver'

# ---- geometry -------------------------------------------------------------------------

# Camera optical frame (x right, y down, z forward) to the camera link (x forward, y left, z up).
R_OPTICAL_TO_LINK = numpy.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
_ARM1 = kinematics.JOINTS['arm1_Joint']
_ARM1_ROTATION = kinematics._rpy(*_ARM1['rpy'])
_ARM1_ORIGIN_MM = numpy.asarray(_ARM1['xyz']) * 1000.0
J1_AXIS_MM = _ARM1_ORIGIN_MM[:2]

SWEET_BELOW_ORIGIN_MM = pick.GRIP_DEPTH_MM     # finger pads, and the held sweet, sit here
# Sweet centre above the palm (or a cup rim) when the jaws open. It was 50 mm
# so that the jaws could never touch a hand that rose (up to 18 mm in 3 s);
# on 2026-12-09 the user judged the arm light enough that a touch does no
# harm, and a 60 mm drop at 57-59 degrees landed 2 cm long in the cup test,
# so the sweet is now taken down to just above the palm for accuracy.
RELEASE_CLEARANCE_MM = 30.0
MIN_CLEARANCE_MM = 10.0         # lower would press the sweet into the palm
COMMAND_MARGIN_MM = 10.0        # the arm measured 0-9 mm below the model at release poses
# Jaws at least this far from horizontal, pointing down. 45 degrees left palms
# 28-29 cm out unreachable and the arm waiting with no visible reason
# (2026-12-09); deliveries at 48-51 degrees landed as well as steeper ones, so
# 40 buys 1-1.5 cm of reach.
MIN_PITCH_DEG = 40.0
# Measured at HOME and four release poses: the camera looks 4-5 degrees further
# down than the model says. Used only when no table plane is available.
CAMERA_EXTRA_DOWN_DEG = 4.5
# The camera puts things about 30 mm further right than they are, measured
# against the arm itself on 2026-12-09: palms held over marks on the arm's
# centre line came out 20-47 mm right (three marks), a cup 6 cm left came out
# about 27 mm right of that, while a cup drop at j1 = 90 landed with no
# sideways error. Provisional, to be checked by dropping into a real palm.
CAMERA_LEFT_SHIFT_MM = 30.0
# The joint 1 servo turns the arm the opposite way to the URDF joint: a larger
# command turns it right. Seen in the measured image Jacobian
# (reach_candy.J_ALIGN: +1 degree moves the picture 11.7 px left) and in cup
# test 2 (2026-12-09), where 105 meant for a cup on the left went right.
J1_SERVO_SIGN = -1

SEARCH_J2 = numpy.arange(0, 101)
SEARCH_J3 = numpy.arange(0, 131)
SEARCH_J4 = numpy.arange(0, 81)
J1_BAND = (60, 120)
RADIUS_TOLERANCE_MM = 2.0
HEIGHT_TOLERANCE_MM = 1.5
POSITION_CHECK_MM = 4.0         # after rounding joint 1: 0.5 degree at 280 mm is 2.4 mm
TRAVEL_WEIGHT = 0.1             # one degree of jaw pitch is worth ten of joint travel
PATH_DIP_MM = 5.0               # how far below the lower end the path may go

# Where palms are taken, from the j1 axis. Measured palms: 196-270 mm out,
# -73..+9 mm sideways, 41-120 mm up (p5-p95); poses beyond about 280 mm out
# or high and far cannot keep the jaws pointing down. The inner edge was
# 170 mm, which rejected first-time hands placed straight under the held sweet
# at HOME (~117 mm forward, palms at 140-160 mm on 2026-12-10); 140 mm stays
# clear of the chassis and solves with jaws 60+ deg down.
ZONE_RADIUS_MM = (140.0, 290.0)
ZONE_LATERAL_MM = 110.0
ZONE_HEIGHT_MM = (25.0, 170.0)
ZONE_CENTRE_MM = numpy.array([J1_AXIS_MM[0] + 230.0, J1_AXIS_MM[1] - 30.0, 70.0])

# ---- timing ---------------------------------------------------------------------------

SETTLE_WINDOW_S = 1.5
SETTLE_SPREAD_MM = 10.0
SETTLE_MIN_SAMPLES = 5
MAX_GAP_S = 0.4                 # palm missing longer than this starts the wait again
AIM_S = 0.5                     # aim at the mean of the newest half second
MOVE_MS_PER_DEG = 30
MIN_MOVE_MS = 1200
MAX_MOVE_MS = 3000
OPEN_MS = 300
DROP_WAIT_S = 0.6
RETURN_MS = 2000
WAIT_TIMEOUT_S = 60.0
# Grip on a sweet put in by hand: aperture 24.4 mm. 162 (23 mm) held every
# delivery but sweets came out flattened after repeated grips (2026-12-09).
LOAD_GRIP_CMD = 160
# How much narrower than the measured sweet the expert pick closes. The
# picker's 5 mm (165 on a 26 mm sweet) squashed sweets; 3 mm (162) held 11 of 11
# but still dented them; 2 mm (161) held 3 of 3 with less denting (2026-12-10).
PICK_SQUEEZE_MM = 2.0
# Added to the model's gripper height, instead of reading it off the camera at
# the end of every descent: the median of 36 picks. The reading swings with how
# far the arm and the depth picture have settled (-1.8 to 11.4 mm just after the
# move, -6 at rest), and the jaws close that much higher or lower; all four closes
# with it below 0 missed (2026-12-10). Find it again on another table.
PICK_HEIGHT_BIAS_MM = 7.3
# Close with the sweet this close to the aim (training: 25). Its lower edge is cut
# off by the picture, so 25 px here was about 6 mm on the table; that far back on
# top of GRASP_AIM_IN_MM the jaws squeezed a sweet out forwards (2026-12-10).
PICK_ALIGN_PX = 15.0
SQUEEZE_RANGE_MM = (1.0, 6.0)
LOAD_S = 15.0                   # 10 s was too short to put the sweet in and step back
# Between picked deliveries: time to put the next sweet down and take the hand
# away before the next pick looks for it (picking does not yet pause for hands).
PICK_PAUSE_S = 20.0
# The depth camera's laser distance protection (LDP) switches the laser off
# while anything is within about 13 cm, and whole depth frames come back empty
# until it leaves: a palm held high, or a hand near the lens, stalled deliveries
# for 15-60 s (2026-12-09). The arm looks down at the table, not at faces, so
# it is switched off at start (the user's decision, 2026-12-09). The camera
# turns it back on whenever it restarts.
LDP_SERVICE = '/high_camera/set_ldp_enable'
LOAD_CLOSE_MS = 2000            # slow enough to see the jaws coming and pull a hand away

_TABLE = None


def _stack(name, values):
    joint = kinematics.JOINTS[name]
    return numpy.stack([kinematics._transform(joint, math.radians(v - kinematics.SERVO_ZERO_DEG))
                        for v in values])


def _sweet_table():
    """Held-sweet position (arm1 frame, mm) and jaw pitch (degrees, + down) over the search grid."""
    global _TABLE
    if _TABLE is None:
        joints = kinematics.JOINTS
        upper = numpy.einsum('aij,bjk->abik', _stack('arm2_Joint', SEARCH_J2),
                             _stack('arm3_Joint', SEARCH_J3))
        arm4 = _stack('arm4_Joiint', SEARCH_J4)
        arm5 = kinematics._transform(joints['arm5_Joint'], math.radians(
            arm_control.HOME_POSE[4] - kinematics.SERVO_ZERO_DEG))
        grip = arm5 @ kinematics._transform(joints['Gripping_Joint'])
        origin = numpy.einsum('abij,cj->abci', upper, arm4 @ grip[:, 3])[..., :3] * 1000.0
        wrist = numpy.einsum('abij,cj->abci', upper, arm4 @ arm5[:, 3])[..., :3] * 1000.0
        axis = origin - wrist
        axis /= numpy.linalg.norm(axis, axis=-1, keepdims=True)
        sweet = origin + SWEET_BELOW_ORIGIN_MM * axis
        pitch = numpy.degrees(numpy.arcsin(numpy.clip(-axis[..., 2], -1.0, 1.0)))
        _TABLE = (sweet, pitch)
    return _TABLE


def model_angles(pose):
    """Servo commands -> the URDF's joint angles in servo degrees (joint 1 turns the other way)."""
    model = list(pose)
    model[0] = kinematics.SERVO_ZERO_DEG + J1_SERVO_SIGN * (pose[0] - kinematics.SERVO_ZERO_DEG)
    return model


def sweet_point(pose):
    """(position, pitch): where a held sweet sits in base_link (mm, model z) and the jaw pitch (+ down).

    `pose` is servo commands, like every pose in this module.
    """
    joints = kinematics.JOINTS
    pose = model_angles(pose)
    arm5 = kinematics.arm4_frame(pose) @ kinematics._transform(
        joints['arm5_Joint'], math.radians(pose[4] - kinematics.SERVO_ZERO_DEG))
    origin = (arm5 @ kinematics._transform(joints['Gripping_Joint']))[:3, 3] * 1000.0
    wrist = arm5[:3, 3] * 1000.0
    axis = (origin - wrist) / numpy.linalg.norm(origin - wrist)
    return origin + SWEET_BELOW_ORIGIN_MM * axis, math.degrees(math.asin(-axis[2]))


def sweet_height(pose):
    """Held sweet above the table, mm, in table_plane terms."""
    return float(sweet_point(pose)[0][2]) - kinematics.MODEL_MINUS_MEASURED_MM


def path_lowest(start, end, samples=12):
    """Lowest held-sweet height along a joint-space move, mm above the table."""
    return min(sweet_height([start[j] + (end[j] - start[j]) * i / float(samples) for j in range(6)])
               for i in range(samples + 1))


def move_ms(start, end):
    largest = max(abs(end[j] - start[j]) for j in range(4))
    return int(min(MAX_MOVE_MS, max(MIN_MOVE_MS, MOVE_MS_PER_DEG * largest)))


def solve_release(palm, gripper_cmd, start_pose=arm_control.HOME_POSE,
                  clearance_mm=RELEASE_CLEARANCE_MM, margin_mm=COMMAND_MARGIN_MM,
                  min_pitch=MIN_PITCH_DEG):
    """Pose that holds the sweet `clearance + margin` straight above `palm`, or None.

    `palm` is [x, y, height above the table] in base_link mm. Among the poses
    that fit, the jaws pointing furthest down win, less TRAVEL_WEIGHT per
    degree the slowest joint has to turn from `start_pose`.
    """
    release_height = float(palm[2]) + clearance_mm + margin_mm
    target = numpy.array([palm[0], palm[1], release_height + kinematics.MODEL_MINUS_MEASURED_MM])
    local = _ARM1_ROTATION.T @ (target - _ARM1_ORIGIN_MM)
    sweet, pitch = _sweet_table()
    radius_error = numpy.hypot(sweet[..., 0], sweet[..., 1]) - math.hypot(local[0], local[1])
    height_error = sweet[..., 2] - local[2]
    fits = ((numpy.abs(radius_error) <= RADIUS_TOLERANCE_MM)
            & (numpy.abs(height_error) <= HEIGHT_TOLERANCE_MM) & (pitch >= min_pitch))
    if not fits.any():
        return None
    travel = numpy.maximum(numpy.maximum(
        numpy.abs(SEARCH_J2 - start_pose[1])[:, None, None],
        numpy.abs(SEARCH_J3 - start_pose[2])[None, :, None]),
        numpy.abs(SEARCH_J4 - start_pose[3])[None, None, :])
    cost = (-pitch + TRAVEL_WEIGHT * travel
            + 0.2 * (radius_error ** 2 + height_error ** 2))
    a, b, c = numpy.unravel_index(numpy.argmin(numpy.where(fits, cost, numpy.inf)), cost.shape)
    vector = sweet[a, b, c]
    turn = math.atan2(local[1], local[0]) - math.atan2(vector[1], vector[0])
    j1 = int(round(kinematics.SERVO_ZERO_DEG + J1_SERVO_SIGN * math.degrees(turn)))
    if not J1_BAND[0] <= j1 <= J1_BAND[1]:
        return None
    pose = [j1, int(SEARCH_J2[a]), int(SEARCH_J3[b]), int(SEARCH_J4[c]),
            arm_control.HOME_POSE[4], int(gripper_cmd)]
    reached, reached_pitch = sweet_point(pose)
    height = float(reached[2]) - kinematics.MODEL_MINUS_MEASURED_MM
    if (math.hypot(reached[0] - palm[0], reached[1] - palm[1]) > POSITION_CHECK_MM
            or abs(height - release_height) > HEIGHT_TOLERANCE_MM + 0.5):
        return None
    # Never lower than the lower end of the move: from HOME down to a palm that
    # is the release pose, but a high palm close in sits above the sweet at HOME.
    lowest = path_lowest(start_pose, pose)
    if lowest < min(release_height, sweet_height(start_pose)) - PATH_DIP_MM:
        return None
    return dict(pose=pose, model_pose=[round(v, 1) for v in model_angles(pose)],
                pitch_deg=round(reached_pitch, 1),
                sweet_mm=[round(float(reached[0]), 1), round(float(reached[1]), 1), round(height, 1)],
                release_height_mm=round(release_height, 1), path_lowest_mm=round(lowest, 1),
                travel_deg=int(max(abs(pose[j] - start_pose[j]) for j in range(4))),
                move_ms=move_ms(start_pose, pose))


# ---- camera to base -------------------------------------------------------------------

def camera_pose(pose):
    """(rotation optical -> base_link, camera origin in mm) from the model, for servo commands."""
    camera = kinematics.arm4_frame(model_angles(pose)) @ kinematics._transform(
        kinematics.JOINTS['DCW2_Joint'])
    return camera[:3, :3] @ R_OPTICAL_TO_LINK, camera[:3, 3] * 1000.0


def _rotation_between(a, b):
    """Smallest rotation taking direction a onto direction b."""
    a = numpy.asarray(a, float) / numpy.linalg.norm(a)
    b = numpy.asarray(b, float) / numpy.linalg.norm(b)
    v = numpy.cross(a, b)
    s, c = numpy.linalg.norm(v), float(a @ b)
    if s < 1e-12:
        return numpy.eye(3)
    vx = numpy.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return numpy.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))


def tilt_down(rotation, degrees):
    """Turn the camera `degrees` further down about its own left-right axis."""
    angle = math.radians(degrees)
    return rotation @ numpy.array([[1.0, 0.0, 0.0],
                                   [0.0, math.cos(angle), math.sin(angle)],
                                   [0.0, -math.sin(angle), math.cos(angle)]])


def corrected_camera(pose, plane=None, extra_down_deg=CAMERA_EXTRA_DOWN_DEG):
    """Camera rotation and origin, with the tilt taken from the table plane when there is one."""
    rotation, origin = camera_pose(pose)
    if plane is not None:
        rotation = _rotation_between(rotation @ numpy.asarray(plane[0], float),
                                     [0.0, 0.0, 1.0]) @ rotation
    else:
        rotation = tilt_down(rotation, extra_down_deg)
    return rotation, origin


def camera_to_base(point, pose, plane=None, extra_down_deg=CAMERA_EXTRA_DOWN_DEG):
    """[x, y, height above the table] in base_link mm for a point in the camera optical frame.

    With `plane` (table_plane.fit_plane's normal and offset, camera frame) the
    camera is turned so that the table normal points straight up and the
    height is measured from the table itself; the model supplies only the
    camera's position and its heading. Without it the model is used with the
    measured extra downward tilt. Either way the result is moved
    CAMERA_LEFT_SHIFT_MM to the left, the measured sideways error.
    """
    rotation, origin = corrected_camera(pose, plane, extra_down_deg)
    p = numpy.asarray(point, float)
    q = rotation @ p + origin
    if plane is not None:
        height = float(numpy.asarray(plane[0], float) @ p + float(plane[1]))
    else:
        height = float(q[2]) - kinematics.MODEL_MINUS_MEASURED_MM
    return numpy.array([q[0], q[1] + CAMERA_LEFT_SHIFT_MM, height])


def base_to_pixel(xyz, pose, plane=None, extra_down_deg=CAMERA_EXTRA_DOWN_DEG):
    """Colour pixel of a base_link point given as [x, y, height above table], or None if behind."""
    rotation, origin = corrected_camera(pose, plane, extra_down_deg)
    q = numpy.array([xyz[0], xyz[1] - CAMERA_LEFT_SHIFT_MM,
                     xyz[2] + kinematics.MODEL_MINUS_MEASURED_MM])
    p = rotation.T @ (q - origin)
    if p[2] <= 1.0:
        return None
    return (table_plane.FX_COLOUR * p[0] / p[2] + table_plane.CX_COLOUR,
            table_plane.FY_COLOUR * p[1] / p[2] + table_plane.CY_COLOUR)


def from_j1(xyz):
    """(forward, left, height) relative to the j1 axis, for printing and --target."""
    return (float(xyz[0] - J1_AXIS_MM[0]), float(xyz[1] - J1_AXIS_MM[1]), float(xyz[2]))


def zone_problem(palm):
    """None when the palm is where deliveries are made, else a short reason."""
    forward, left, height = from_j1(palm)
    radius = math.hypot(forward, left)
    if radius < ZONE_RADIUS_MM[0]:
        return 'too_close'
    if radius > ZONE_RADIUS_MM[1]:
        return 'too_far'
    if abs(left) > ZONE_LATERAL_MM:
        return 'off_to_side'
    if height < ZONE_HEIGHT_MM[0]:
        return 'too_low'
    if height > ZONE_HEIGHT_MM[1]:
        return 'too_high'
    return None


# ---- choosing and waiting -------------------------------------------------------------

def locate_palms(hands, depth, colour_shape, pose, plane):
    """[(hand, palm_xyz)] for every palm-up hand whose palm has depth."""
    found = []
    for hand in hands:
        if hand.orientation != 'palm-up':
            continue
        place = hand_detect.palm_in_3d(hand.palm, depth, colour_shape,
                                       extra_px=hand_detect.palm_interior(hand.points))
        if place is None:
            continue
        found.append((hand, camera_to_base(place['camera_mm'], pose, plane)))
    return found


def choose(found, previous=None):
    """The palm nearest the one being followed, or nearest the zone centre."""
    if not found:
        return None
    reference = ZONE_CENTRE_MM if previous is None else numpy.asarray(previous, float)
    return min(found, key=lambda item: math.hypot(item[1][0] - reference[0],
                                                  item[1][1] - reference[1]))


class SettleGate(object):
    """Has the palm stayed put? Every sample of the last `window_s` within `spread_mm` of the newest.

    The same rule the drift analysis used ("moved less than 10 mm over the
    previous 1.5 s"). A gap longer than `max_gap_s` (hand lost, turned over,
    left the zone) starts the wait again.
    """

    def __init__(self, window_s=SETTLE_WINDOW_S, spread_mm=SETTLE_SPREAD_MM,
                 max_gap_s=MAX_GAP_S, aim_s=AIM_S, min_samples=SETTLE_MIN_SAMPLES):
        self.window_s, self.spread_mm = window_s, spread_mm
        self.max_gap_s, self.aim_s, self.min_samples = max_gap_s, aim_s, min_samples
        self.samples = deque()

    def reset(self):
        self.samples.clear()

    def add(self, t, palm):
        if self.samples and t - self.samples[-1][0] > self.max_gap_s:
            self.reset()
        if palm is None:
            return
        self.samples.append((float(t), numpy.asarray(palm, float)))
        while self.samples and self.samples[0][0] < t - self.window_s - 1.0:
            self.samples.popleft()

    def check(self, t):
        """(settled, aim, moved_mm, held_s)."""
        if not self.samples or t - self.samples[-1][0] > self.max_gap_s:
            return False, None, None, 0.0
        newest_t, newest = self.samples[-1]
        window = [(s, p) for s, p in self.samples if s >= newest_t - self.window_s - 1e-9]
        moved = max(float(numpy.linalg.norm(p - newest)) for _, p in window)
        held_s = newest_t - self.samples[0][0]
        aim = numpy.mean([p for s, p in window if s >= newest_t - self.aim_s - 1e-9], axis=0)
        span = newest_t - window[0][0]
        settled = (span >= 0.8 * self.window_s and len(window) >= self.min_samples
                   and moved <= self.spread_mm)
        return settled, aim, moved, held_s


def watch(streams, detector, pose, plane, solve, clock=time.monotonic, timeout_s=WAIT_TIMEOUT_S,
          gate=None, locate=locate_palms, report=None):
    """Watch from `pose` until a settled palm the arm can reach.

    `solve(palm)` returns a plan or None. Returns (plan, palm, status); plan is
    None on timeout. `report(t, bgr, hands, status, palm, moved, depth)` sees every
    frame, for printing and the audit log.
    """
    gate = gate or SettleGate()
    previous, status = None, 'no_frame'
    start = clock()
    while clock() - start < timeout_s:
        bgr = streams.colour()
        if bgr is None:
            status = 'no_frame'
            continue
        depth = streams.depth()
        t = clock()
        hands = detector.detect(bgr, timestamp_ms=t * 1000.0)
        chosen = choose(locate(hands, depth, bgr.shape, pose, plane), previous)
        palm, moved = None, None
        if chosen is None:
            if not hands:
                status = 'no_hand'
            elif any(getattr(h, 'orientation', None) == 'palm-up' for h in hands):
                status = 'palm_no_depth'        # seen palm up, but nowhere to put it
            else:
                status = 'palm_down_or_unsure'
            gate.add(t, None)
        else:
            palm = chosen[1]
            problem = zone_problem(palm)
            if problem is not None:
                status = problem
                gate.add(t, None)
            else:
                previous = palm
                gate.add(t, palm)
                settled, aim, moved, _ = gate.check(t)
                status = 'settling'
                if settled:
                    plan = solve(aim)
                    if plan is not None:
                        if report is not None:
                            report(t, bgr, hands, 'go', palm, moved, depth)
                        return plan, aim, 'go'
                    status = 'out_of_reach'
        if report is not None:
            report(t, bgr, hands, status, palm, moved, depth)
    return None, None, 'timeout ({})'.format(status)


# ---- moving ---------------------------------------------------------------------------

def hand_over(session, plan, detector=None, audit=None, name='release.jpg', clock=time.monotonic):
    """Move to the release pose with the jaws closed, open, let the sweet drop, go HOME.

    With a detector, one picture is taken on arrival (before opening) and the
    hands MediaPipe finds in it are recorded: the palm is mostly hidden under
    the jaws there, and these pictures decide whether that view can later be
    used to hold back a release. Returns the times, s from the start of the move.
    """
    start = clock()
    duration = plan['move_ms']
    session.send(plan['pose'], duration, collect.full_wait(session, duration, 0.2))
    arrived = clock() - start
    seen = None
    if detector is not None:
        frame = session.streams.colour()
        if frame is not None:
            hands = detector.detect(frame, timestamp_ms=clock() * 1000.0)
            seen = [hand_detect.describe(h) for h in hands]
            if audit is not None:
                audit.picture(hand_detect.annotate(frame.copy(), hands), name)
    opened = list(plan['pose'])
    opened[5] = gripper_state.OPEN_CMD
    session.send(opened, OPEN_MS, collect.full_wait(session, OPEN_MS, DROP_WAIT_S))
    released = clock() - start
    session.send(list(arm_control.HOME_POSE), RETURN_MS, collect.full_wait(session, RETURN_MS, 0.3))
    return dict(arrived_s=round(arrived, 2), released_s=round(released, 2),
                home_s=round(clock() - start, 2), hands_at_release=seen)


def load_sweet(session, grip_cmd=LOAD_GRIP_CMD, seconds=LOAD_S, sleep=time.sleep, say=print,
               close_ms=LOAD_CLOSE_MS):
    """Open at HOME, give `seconds` to put the sweet between the jaws, close on it."""
    session.send(collect.holding_home_pose(gripper_state.OPEN_CMD), arm_control.HOMING_TIME_MS,
                 collect.full_wait(session, arm_control.HOMING_TIME_MS, 0.3))
    live.feed().phase('loading')
    say('Jaws open: put the sweet between them and take your hand away. '
        'Closing in {:.0f} s.'.format(seconds))
    sleep(seconds)
    session.send(collect.holding_home_pose(grip_cmd), close_ms, collect.full_wait(session, close_ms, 0.4))
    say('Jaws closed on the sweet ({}).'.format(grip_cmd))


def let_go_at_home(session, say=print, sleep=time.sleep, warn_s=5.0):
    """A sweet still held at the end: warn, then open the jaws at HOME."""
    say('Still holding the sweet: opening the jaws at HOME in {:.0f} s, catch it.'.format(warn_s))
    sleep(warn_s)
    session.send(list(arm_control.HOME_POSE), 800, collect.full_wait(session, 800, 0.3))


# ---- telling the person what to do ----------------------------------------------------

# What to say for each verdict. The arm standing still gives no clue why;
# these are printed now and are meant for the screen later.
HINTS = {
    'no_hand': '请把手心朝上伸过来',
    'palm_down_or_unsure': '手心朝上，摊平',
    'palm_no_depth': '手稍微挪一下',
    'too_close': '手再远一点',
    'too_far': '手再近一点',
    'off_to_side': '手往中间一点',
    'too_low': '手再抬高一点',
    'too_high': '手放低一点',
    'out_of_reach_far': '手再近一点',
    'out_of_reach_high': '手放低一点',
    'settling': '请保持不动',
    'go': '糖来了',
    'next_sweet': '请放下一颗新糖，然后把手拿开',
}
HINT_HOLD_S = 0.6               # a verdict must last this long before it is shown
OUT_OF_REACH_HIGH_MM = 120.0    # out of reach and this high: lower is the better advice


def hint_key(status, palm=None):
    """The HINTS key for a watch verdict; 'out_of_reach' is split into far and high."""
    if status == 'out_of_reach':
        if palm is not None and from_j1(palm)[2] > OUT_OF_REACH_HIGH_MM:
            return 'out_of_reach_high'
        return 'out_of_reach_far'
    return status


class Prompter(object):
    """Which hint to show, once a verdict has held for `hold_s` (go at once), never twice running."""

    def __init__(self, hold_s=HINT_HOLD_S):
        self.hold_s = hold_s
        self.candidate, self.since, self.shown = None, None, None

    def update(self, t, status, palm=None):
        """The HINTS key to show now, or None if nothing new is to be shown."""
        key = hint_key(status, palm)
        if key not in HINTS:
            return None
        if key != self.candidate:
            self.candidate, self.since = key, t
        if key == self.shown:
            return None
        if key == 'go' or t - self.since >= self.hold_s:
            self.shown = key
            return key
        return None


def say_hint(key, out=print):
    line = '>> {}  ({})'.format(HINTS[key], key)
    try:
        out(line, flush=True)
    except UnicodeEncodeError:              # a console that cannot show Chinese
        out('>> ({})'.format(key), flush=True)


# ---- audit ----------------------------------------------------------------------------

class Audit(object):
    """Every frame's verdict in frames.jsonl, an annotated picture every `every_s`, deliveries.json."""

    def __init__(self, out_dir, pose, plane, every_s=1.0, clock=time.monotonic, quiet=False):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.pose, self.plane, self.every_s, self.clock = list(pose), plane, every_s, clock
        self.quiet = quiet
        self.start = clock()
        self.last_saved = -1e9
        self.log = open(self.out_dir / 'frames.jsonl', 'a', encoding='utf-8')
        self.deliveries = []
        self.run_metadata = {}
        self.prompter = Prompter()

    def frame(self, t, bgr, hands, status, palm, moved, depth=None, plan=None):
        elapsed = t - self.start
        entry = {'t': round(elapsed, 3), 'status': status,
                 'hands': [hand_detect.describe(h) for h in hands]}
        if palm is not None:
            entry['palm_j1'] = [round(v, 1) for v in from_j1(palm)]
        if moved is not None:
            entry['moved_mm'] = round(moved, 1)
        if depth is not None:
            # Whole frames have come back with almost no depth for seconds on end
            # while a sweet was held at HOME (2026-12-09, pick6 round 2).
            entry['depth_valid'] = round(float((numpy.asarray(depth) > 0).mean()), 3)
        hint = self.prompter.update(t, status, palm)
        if hint is not None:
            entry['hint'] = hint
            live.feed().hint(hint, HINTS[hint])
            if not self.quiet:
                say_hint(hint)
        self.log.write(json.dumps(entry) + '\n')
        if t - self.last_saved < self.every_s and status != 'go':
            return
        self.last_saved = t
        text = 't={:5.1f} {:<20}'.format(elapsed, status)
        if palm is not None:
            forward, left, height = from_j1(palm)
            text += ' palm fwd {:4.0f} left {:+4.0f} up {:4.0f} mm'.format(forward, left, height)
            if moved is not None:
                text += '  moved {:4.1f}'.format(moved)
        if not self.quiet:
            print(text, flush=True)
        picture = bgr.copy()
        if depth is not None:
            # Tint where depth is missing: a palm seen but not placed shows why.
            holes = cv2.resize((numpy.asarray(depth) == 0).astype(numpy.uint8),
                               (picture.shape[1], picture.shape[0]),
                               interpolation=cv2.INTER_NEAREST).astype(bool)
            picture[holes] = (0.6 * picture[holes] + 0.4 * numpy.array([0, 0, 255])).astype(numpy.uint8)
        picture = hand_detect.annotate(picture, hands)
        if palm is not None:
            pixel = base_to_pixel(palm, self.pose, self.plane)
            if pixel is not None:
                cv2.drawMarker(picture, (int(pixel[0]), int(pixel[1])), (255, 0, 255),
                               cv2.MARKER_CROSS, 30, 2)
        cv2.putText(picture, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        name = 'go_{:05.1f}.jpg' if status == 'go' else 'live_{:05.1f}.jpg'
        cv2.imwrite(str(self.out_dir / name.format(elapsed)), picture)

    def delivery(self, record):
        self.deliveries.append({**self.run_metadata, **record})
        (self.out_dir / 'deliveries.json').write_text(json.dumps(self.deliveries, indent=2),
                                                      encoding='utf-8')

    def picture(self, bgr, name):
        if bgr is not None:
            cv2.imwrite(str(self.out_dir / name), bgr)
        return name

    def close(self):
        self.log.close()


# ---- running --------------------------------------------------------------------------

def parse_target(text):
    """'forward,left,height' in mm from the j1 axis -> base_link [x, y, height]."""
    try:
        forward, left, height = (float(v) for v in text.split(','))
    except ValueError:
        raise argparse.ArgumentTypeError('expected forward,left,height in mm, e.g. 240,0,40')
    return numpy.array([J1_AXIS_MM[0] + forward, J1_AXIS_MM[1] + left, height])


def describe_plan(plan):
    forward, left, height = from_j1(plan['sweet_mm'])
    return ('release pose {} | sweet at fwd {:.0f} left {:+.0f} up {:.0f} mm | jaws {:.0f} deg down | '
            'turn {} deg in {:.1f} s'.format(plan['pose'], forward, left, height, plan['pitch_deg'],
                                            plan['travel_deg'], plan['move_ms'] / 1000.0))


def fit_table(streams, rng, tries=10, pause=0.3, sleep=time.sleep):
    for _ in range(tries):
        depth = streams.depth()
        if depth is not None:
            plane = table_plane.fit_plane(depth, rng)
            if plane is not None:
                return plane
        sleep(pause)
    return None


def session_args(args, execute):
    from pc_client.red_rl import env as red_env
    settings = red_env.teacher_args(args.host, args.port, execute=execute)
    settings.squeeze_mm = getattr(args, 'squeeze', PICK_SQUEEZE_MM)
    if not getattr(args, 'legacy_pick', False):
        settings.quick_descent = True
        settings.height_bias_mm = PICK_HEIGHT_BIAS_MM
    return settings


def tune_pick(environment, args):
    """The hand-over's own settings on the pick environment."""
    if not args.legacy_pick:
        environment.GRASP_ALIGN_PX = PICK_ALIGN_PX


def tag_pick_audits(audit, environment):
    """Identify the robot and configured pick in both logs, including missed rounds."""
    settings = environment.args
    roles = {'192.168.2.4': 'primary', '192.168.2.3': 'backup'}
    metadata = {
        'host': settings.host,
        'robot_role': roles.get(settings.host, 'unknown'),
        'pick_profile': {
            'descent_steps': len(pick.descent_fractions(settings)),
            'height_bias_mm': getattr(settings, 'height_bias_mm', None),
            'align_px': environment.GRASP_ALIGN_PX,
            'squeeze_mm': settings.squeeze_mm,
        },
    }
    audit.run_metadata = metadata
    environment.audit.run_metadata = metadata


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--execute', action='store_true',
                        help='Move the real arm. Without it nothing is sent and the arm is assumed at HOME.')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--load', action='store_true',
                        help='With --execute: open the jaws at HOME, wait --load-s for the sweet to be '
                             'put in, close.')
    source.add_argument('--pick', action='store_true',
                        help='With --execute: pick the red sweet with the expert and carry it HOME first.')
    parser.add_argument('--pause', type=float,
                        help='Seconds to wait before each round after the first, to put the next '
                             'sweet down (default {:.0f} with --pick, else 0).'.format(PICK_PAUSE_S))
    parser.add_argument('--keep-going', action='store_true',
                        help='With --pick: after a missed pick or a palm that never came, go on '
                             'with the next round instead of stopping.')
    parser.add_argument('--target', type=parse_target, metavar='FWD,LEFT,UP',
                        help='Deliver above this point (mm from the j1 axis, left positive, height '
                             'above the table) instead of a palm.')
    parser.add_argument('--count', type=int, default=1, help='With --execute: deliveries to make (1-20).')
    parser.add_argument('--timeout', type=float, default=WAIT_TIMEOUT_S,
                        help='Seconds to wait for a settled palm; in a dry run, how long to watch.')
    parser.add_argument('--load-s', type=float, default=LOAD_S)
    parser.add_argument('--grip', type=int, default=LOAD_GRIP_CMD,
                        help='Gripper command to close on a loaded sweet.')
    parser.add_argument('--keep-ldp', action='store_true',
                        help="Leave the depth camera's laser distance protection as it is "
                             '(by default it is switched off at start).')
    parser.add_argument('--legacy-pick', action='store_true',
                        help='With --pick: the original pick. Down to the sweet in 10 looks, not 5, '
                             'the height calibration from the camera, not fixed, and a '
                             'looser alignment before closing (25 px, not {:.0f}).'.format(PICK_ALIGN_PX))
    parser.add_argument('--squeeze', type=float, default=PICK_SQUEEZE_MM,
                        help='With --pick: close this much narrower than the sweet, mm ({:.0f}-{:.0f}).'.format(
                            *SQUEEZE_RANGE_MM))
    parser.add_argument('--clearance', type=float, default=RELEASE_CLEARANCE_MM,
                        help='Sweet centre above the palm or cup rim when the jaws open, mm '
                             '(at least {:.0f}).'.format(MIN_CLEARANCE_MM))
    parser.add_argument('--every', type=float, default=1.0, help='Print and save a picture this often.')
    parser.add_argument('--out', help='Audit folder (default datasets/handover_deliver/<time>).')
    parser.add_argument('--host', default='192.168.2.4')
    parser.add_argument('--port', type=int, default=9090)
    args = parser.parse_args(argv)
    if not 1 <= args.count <= 20:
        parser.error('--count must be 1-20')
    if args.execute and not (args.load or args.pick):
        parser.error('--execute needs a sweet in the jaws: add --load or --pick')
    if (args.load or args.pick) and not args.execute:
        parser.error('--load and --pick move the arm: they need --execute')
    if args.keep_going and not args.pick:
        parser.error('--keep-going is for --pick: a loaded sweet would be dropped at HOME')
    if args.pause is None:
        args.pause = PICK_PAUSE_S if args.pick else 0.0
    if not 0.0 <= args.pause <= 120.0:
        parser.error('--pause must be 0-120 s')
    if not SQUEEZE_RANGE_MM[0] <= args.squeeze <= SQUEEZE_RANGE_MM[1]:
        parser.error('--squeeze must be {:.0f}-{:.0f} mm'.format(*SQUEEZE_RANGE_MM))
    if args.clearance < MIN_CLEARANCE_MM:
        parser.error('--clearance below {:.0f} mm would press the sweet into the palm'.format(
            MIN_CLEARANCE_MM))
    return args


def dry_run(args, session, detector, audit, clock=time.monotonic):
    """Watch for --timeout seconds and log every moment the arm would have gone. Sends nothing."""
    start_pose = collect.holding_home_pose(args.grip)

    def solve(palm):
        return solve_release(palm, args.grip, start_pose, clearance_mm=args.clearance)

    records = []
    if args.target is not None:
        plan = solve(args.target)
        print(describe_plan(plan) if plan is not None else 'Target out of reach.')
        record = dict(number=1, status='target', plan=plan, palm_j1=list(from_j1(args.target)),
                      outcome='dry_run' if plan is not None else 'not_delivered')
        audit.delivery(record)
        return [record]
    end = clock() + args.timeout
    while clock() < end:
        t0 = clock()
        plan, palm, status = watch(session.streams, detector, start_pose, audit.plane, solve,
                                   clock=clock, timeout_s=end - clock(), report=audit.frame)
        if plan is None:
            break
        print('  would go: ' + describe_plan(plan))
        record = dict(number=len(records) + 1, status=status, waited_s=round(clock() - t0, 2),
                      palm_j1=[round(v, 1) for v in from_j1(palm)], plan=plan, outcome='dry_run')
        audit.delivery(record)
        records.append(record)
    return records


def set_ldp(client, enable, make_service=None):
    """Switch the depth camera's laser distance protection; True if the camera accepted."""
    import roslibpy
    make_service = make_service or (lambda: roslibpy.Service(client, LDP_SERVICE, 'std_srvs/srv/SetBool'))
    try:
        reply = make_service().call(roslibpy.ServiceRequest({'data': bool(enable)}), timeout=5)
    except Exception as error:
        print("Could not switch the camera's laser distance protection: {}".format(error))
        return False
    return bool(reply.get('success'))


def pause_for_next(seconds, sleep=time.sleep):
    """Ask for the next sweet and wait `seconds` for it to be put down."""
    say_hint('next_sweet')
    live.feed().phase('next_sweet', countdown_until=time.time() + seconds)
    print('  next pick in {:.0f} s'.format(seconds), flush=True)
    sleep(seconds)


def picked_sweet(environment, number, run_pick=None, describe=None):
    """Pick and carry HOME; True if the sweet arrived in the jaws.

    A pick that cannot start (no sweet in view, alignment lost, out of the
    band) raises in the environment's reset, which has already sent the arm
    HOME: that is a miss, not a crash, so a run can go on to the next sweet.
    """
    from pc_client.red_rl import expert_pick
    run_pick = run_pick or expert_pick.run_pick
    describe = describe or expert_pick.describe
    try:
        result = run_pick(environment, carry_home=True)
    except RuntimeError as error:
        print('  pick {}: could not start: {}'.format(number, error))
        return False
    print(describe(number, result))
    return bool(result.get('holding'))


def deliver(args, session, detector, audit, holding_source, on_released=None, clock=time.monotonic,
            rng=None, fit=fit_table, locate=locate_palms, sleep=time.sleep):
    """Up to --count real deliveries. Returns the records.

    Stops at the first that does not happen, unless --keep-going (picked
    sweets only), which goes on to the next round. With --pause, waits that
    long before every round after the first for the next sweet to be put down.
    """
    rng = rng if rng is not None else numpy.random.default_rng(7)
    keep_going = getattr(args, 'keep_going', False)
    pause_s = getattr(args, 'pause', 0.0) or 0.0
    records = []
    screen = live.feed()
    for number in range(1, args.count + 1):
        if number > 1 and pause_s > 0:
            pause_for_next(pause_s, sleep)
        print('\n=== delivery {}/{} ==='.format(number, args.count))
        delivered = sum(1 for r in records if r.get('outcome') == 'released')
        screen.round(number, args.count, delivered)
        screen.phase('picking' if getattr(args, 'pick', False) else 'loading')
        record = dict(number=number, started=datetime.now().isoformat(timespec='seconds'))
        records.append(record)
        if not holding_source(number):
            screen.phase('missed')
            record['outcome'] = 'no_sweet'
            audit.delivery(record)
            if keep_going:
                continue
            break
        if args.target is None:
            # Fitted here, at HOME with the sweet held: the camera model needs the HOME view.
            audit.plane = fit(session.streams, rng) or audit.plane
            record['table_plane'] = audit.plane is not None
        grip = session.pose[5]
        start_pose = collect.holding_home_pose(grip)

        def solve(palm):
            return solve_release(palm, grip, start_pose, clearance_mm=args.clearance)

        t0 = clock()
        screen.phase('watching')
        if args.target is not None:
            palm = args.target
            plan = solve(palm)
            status = 'target' if plan is not None else 'target out of reach'
        else:
            plan, palm, status = watch(session.streams, detector, start_pose, audit.plane, solve,
                                       clock=clock, timeout_s=args.timeout, report=audit.frame,
                                       locate=locate)
        record.update(status=status, waited_s=round(clock() - t0, 2))
        if palm is not None:
            record['palm_j1'] = [round(v, 1) for v in from_j1(palm)]
        if plan is None:
            print('No delivery: {}'.format(status))
            screen.phase('no_palm')
            record['outcome'] = 'not_delivered'
            audit.delivery(record)
            if keep_going:
                continue        # the next pick first puts this sweet back where it was
            break
        record['plan'] = plan
        print(describe_plan(plan))
        screen.phase('delivering')
        record['times'] = hand_over(session, plan, detector, audit,
                                    'release_{}.jpg'.format(number), clock)
        record['outcome'] = 'released'
        screen.phase('released')
        screen.round(number, args.count, delivered + 1)
        if on_released is not None:
            on_released()
        print('Released: arrived {arrived_s} s, opened {released_s} s, HOME {home_s} s '
              'after leaving.'.format(**record['times']))
        audit.delivery(record)
    return records


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out) if args.out else OUTPUT_ROOT / datetime.now().strftime('%Y%m%d-%H%M%S')
    if args.execute:
        what = ('drop it above {:.0f},{:+.0f},{:.0f} mm (forward, left, up from the j1 axis)'.format(
            *from_j1(args.target)) if args.target is not None
            else 'wait for a still, palm-up hand and drop it {:.0f} mm above the palm'.format(args.clearance))
        how = ('pick the red sweet with the expert and carry it HOME' if args.pick
               else 'open the jaws at HOME for {:.0f} s to have the sweet put in, then close'.format(args.load_s))
        print('The REAL arm will {}, then {}, open the jaws and return HOME{}.'.format(
            how, what, ', {} times'.format(args.count) if args.count > 1 else ''))
        print('Someone must watch. Keep hands away from the jaws until they have closed.')
        if not arm_control.confirm_execute():
            print('Cancelled.')
            return 0
    screen = live.install(live.from_env())      # start_demo's screen, if it has one
    environment = None
    if args.pick:
        from pc_client.red_rl import env as red_env
        from pc_client.red_rl import expert_pick
        environment = red_env.RedSweetApproachEnv(args=session_args(args, True),
                                                  audit_root=str(out_dir / 'picks'))
        tune_pick(environment, args)
        session = environment.session
    else:
        session = pick.Session(session_args(args, args.execute))
    closer = environment if environment is not None else session
    live.attach_streams(session.streams, screen)
    if not args.keep_ldp:
        if set_ldp(session.client, False):
            print("Camera laser distance protection: off (a near hand no longer blanks the depth).")
        else:
            print("Camera laser distance protection: could not switch it off; depth may blank "
                  'while a hand is near the lens.')
    if not session.streams.wait(10.0):
        print('No camera frames from ws://{}:{}'.format(args.host, args.port))
        closer.close()
        return 1
    detector = None if args.target is not None else hand_detect.HandDetector(video=True)
    audit = Audit(out_dir, collect.holding_home_pose(args.grip), None, every_s=args.every)
    if environment is not None:
        tag_pick_audits(audit, environment)
    print('Audit: {}'.format(out_dir))
    if not args.execute:
        print('Dry run: nothing is sent; the arm is assumed to be at HOME.')
        audit.plane = fit_table(session.streams, numpy.random.default_rng(7))
        if audit.plane is None:
            print('No table plane: using the model with {:.1f} deg extra tilt.'.format(
                CAMERA_EXTRA_DOWN_DEG))
        else:
            print('Table plane: camera {:.0f} mm above the table.'.format(audit.plane[1]))

    def holding_source(number):
        if args.pick:
            return picked_sweet(environment, number)
        if number == 1:
            session.send(list(arm_control.HOME_POSE), arm_control.HOMING_TIME_MS,
                         collect.full_wait(session, arm_control.HOMING_TIME_MS, 0.5))
        load_sweet(session, args.grip, args.load_s)
        return True

    def on_released():
        if environment is not None:
            environment.holding = None      # delivered: nothing left to put back

    records = []
    try:
        if args.execute:
            records = deliver(args, session, detector, audit, holding_source, on_released)
        else:
            records = dry_run(args, session, detector, audit)
    finally:
        try:
            # A picked sweet that was not delivered is put back by environment.close();
            # a loaded one is let go at HOME.
            last = records[-1] if records else None
            if (args.load and last is not None and last.get('outcome') == 'not_delivered'):
                let_go_at_home(session)
        finally:
            audit.close()
            if detector is not None:
                detector.close()
            closer.close()
            screen.phase('group_done')
            live.uninstall()
    done = sum(1 for r in records if r.get('outcome') in ('released', 'dry_run'))
    if args.execute:
        print('\n{} of {} delivered.'.format(done, args.count))
        return 0 if done == args.count else 1
    print('\nDry run: {} moment(s) the arm would have gone.'.format(done))
    return 0


if __name__ == '__main__':
    sys.exit(main())
