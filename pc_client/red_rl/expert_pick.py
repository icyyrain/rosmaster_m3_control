"""Pick the red sweet with the step expert, from where the descent ends.

    python -m pc_client.red_rl.expert_pick --check              # camera only, no motion
    python -m pc_client.red_rl.expert_pick --fake               # kinematic fake, no robot
    python -m pc_client.red_rl.expert_pick --execute            # one real pick
    python -m pc_client.red_rl.expert_pick --execute --count 10
    python -m pc_client.red_rl.expert_pick --execute --carry-home   # hold it at HOME

The rule phases are run_expert's (HOME, preflight, alignment to 30 px, fast
descent to about 50 mm), and the step expert then takes the last centimetres
straight from where the descent ended: no random start offset. After the
short lift and the camera verdict the sweet is lowered back where it was
picked up and the arm goes HOME, so --count repeats from nearly the same spot.

With --carry-home a confirmed hold is instead carried to HOME with the jaws
closed and checked there, as the hand-over will need. Until the hand-over
exists the arm then waits --hold-s seconds and puts the sweet back where it
was picked up.

This is the entry for comparing the expert with pick_and_place.py's adaptive
creep, and the one to build the demo on. It writes no training data; each pick
leaves an audit folder (photos and episode.json) under --audit-root.

For every pick that closed it prints the calibrated height above the grasp
height and the sweet's distance from the point the expert aims at (the gripper
pixel moved by the environment's GRASP_AIM_IN_MM), both as the expert saw
them when it decided to close.
"""

import argparse
import math
import statistics
import sys
import time

import numpy as np

import arm_control
from pc_client.red_rl import env as red_env
from pc_client.red_rl import env_server
from pc_client.red_rl import expert as expert_module
from pc_client.red_rl.run_expert import MAX_MISSES

PICK_OPTIONS = {'start_offset': False, 'relocate': False}
# With a tighter GRASP_ALIGN_PX: low enough and inside the usual tolerance but not
# yet the tighter one, this many more steps to get there before closing anyway.
# Far out the arm's whole degrees are a few mm apart and it may never get closer.
ALIGN_TRIES = 3


def aim_of(environment):
    """How far in from the gripper pixel this environment's grasps are aimed, mm."""
    return float(getattr(environment, 'GRASP_AIM_IN_MM', 0.0))


def expert_policy(environment):
    """The step expert for one pick, with this environment's aim and close tolerance."""
    aim = aim_of(environment)
    align = getattr(environment, 'GRASP_ALIGN_PX', None)
    if not isinstance(align, (int, float)):
        align = expert_module.ALIGN_PX
    tries = 0

    def policy(observation):
        nonlocal tries
        action = expert_module.expert(observation, aim, align)
        if action[3] <= red_env.CLOSE_THRESHOLD:
            usual = expert_module.expert(observation, aim)
            if usual[3] > red_env.CLOSE_THRESHOLD:
                tries += 1
                if tries > ALIGN_TRIES:
                    return usual
        return action

    return policy


def close_metrics(observation, aim_in_mm=0.0):
    """Height above the grasp height and pixel error from the aim the close was based on."""
    dx, dy, visible, height, _ = expert_module.read(observation)
    dy += expert_module.aim_shift_px(aim_in_mm)
    return dict(height_above_grasp_mm=round(float(height), 2),
                align_px=round(math.hypot(dx, dy), 1) if visible else None)


def run_pick(environment, policy=None, carry_home=False):
    """One episode without the start offset; returns a summary dict.

    The default policy is the expert aimed GRASP_AIM_IN_MM in from the gripper pixel,
    closing within GRASP_ALIGN_PX of that aim.
    """
    aim = aim_of(environment)
    if policy is None:
        policy = expert_policy(environment)
    options = dict(PICK_OPTIONS)
    if carry_home:
        options['carry_home'] = True
    observation, info = environment.reset(options=options)
    episode = info.get('episode')
    steps = 0
    while True:
        action = np.asarray(policy(observation), dtype=np.float32)
        closing = bool(action[3] > red_env.CLOSE_THRESHOLD)
        decided_on = observation
        observation, reward, terminated, truncated, info = environment.step(action)
        steps += 1
        if terminated or truncated:
            result = dict(outcome=info.get('outcome'), reward=float(reward),
                          steps=steps, closed=closing,
                          episode=info.get('episode', episode),
                          reason=info.get('reason'),
                          holding=bool(info.get('holding', False)))
            if closing:
                result.update(close_metrics(decided_on, aim))
            return result


def describe(number, result):
    text = '  pick {}: {} after {} steps'.format(number, result['outcome'], result['steps'])
    if result['closed']:
        align = result.get('align_px')
        text += '; closed {:+.1f} mm from the grasp height, {} from the aim'.format(
            result['height_above_grasp_mm'],
            'sweet not in view' if align is None else '{:.0f} px'.format(align))
    if result.get('episode'):
        text += '  [{}]'.format(result['episode'])
    return text


def summarise(results):
    held = sum(1 for r in results if r['reward'] == 1.0)
    lines = ['expert pick: {}/{} held'.format(held, len(results))]
    heights = [r['height_above_grasp_mm'] for r in results if r['closed']]
    aligns = [r['align_px'] for r in results if r['closed'] and r.get('align_px') is not None]
    if heights:
        lines.append('  at the close: height {:+.1f} mm median ({:+.1f} to {:+.1f})'.format(
            statistics.median(heights), min(heights), max(heights)))
    if aligns:
        lines.append('                gripper-pixel error {:.0f} px median ({:.0f} to {:.0f})'.format(
            statistics.median(aligns), min(aligns), max(aligns)))
    return lines


def run(environment, count, carry_home=False, hold_s=3.0, sleep=time.sleep):
    """Up to `count` picks; stops on a reset failure or MAX_MISSES in a row.

    With `carry_home`, a sweet held at HOME is shown for `hold_s` seconds and
    then put back where it was picked up, so the next pick starts as usual.
    """
    results, misses, stop_reason = [], 0, None
    for number in range(1, count + 1):
        print('\n=== expert pick {}/{} ==='.format(number, count))
        try:
            result = run_pick(environment, carry_home=carry_home)
        except RuntimeError as error:
            stop_reason = 'reset failed: {}'.format(error)
            print('Stopping: {}'.format(stop_reason))
            break
        results.append(result)
        print(describe(number, result))
        if result.get('holding'):
            print('  holding the sweet at HOME for {:.0f} s, then putting it back'.format(hold_s))
            sleep(hold_s)
            environment.put_down()
        misses = 0 if result['reward'] == 1.0 else misses + 1
        if misses >= MAX_MISSES and number < count:
            stop_reason = '{} misses in a row'.format(misses)
            print('Stopping: {}. Check the sweet and the table.'.format(stop_reason))
            break
    return results, stop_reason


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true',
                      help='Camera, depth and preflight once, from where the arm is; no motion.')
    mode.add_argument('--fake', action='store_true', help='Kinematic fake environment, no robot.')
    mode.add_argument('--execute', action='store_true', help='Drive the real arm.')
    parser.add_argument('--count', type=int, default=1,
                        help='Picks to run, each from where the last one put the sweet (1-50).')
    parser.add_argument('--carry-home', action='store_true',
                        help='Carry a held sweet to HOME with the jaws closed and check it '
                             'there, then put it back after --hold-s.')
    parser.add_argument('--hold-s', type=float, default=3.0,
                        help='With --carry-home: seconds to hold the sweet at HOME.')
    parser.add_argument('--robot', default='192.168.2.4')
    parser.add_argument('--robot-port', type=int, default=9090)
    parser.add_argument('--audit-root', default='datasets/expert_pick')
    parser.add_argument('--seed', type=int, default=0, help='Fake environment only.')
    args = parser.parse_args(argv)
    if not 1 <= args.count <= 50:
        parser.error('--count must be 1-50')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.check:
        return env_server.check(args)
    if args.fake:
        environment = red_env.FakeRedSweetEnv(seed=args.seed)
    else:
        then = ('carry it to HOME with the jaws closed, hold it {:.0f} s, put it back '
                'where it was'.format(args.hold_s) if args.carry_home
                else 'put the sweet back where it was')
        print('The REAL arm will go HOME, approach the red sweet with the step expert, '
              'close, lift about 35 mm, {} and return HOME{}.'.format(
                  then, ', {} times'.format(args.count) if args.count > 1 else ''))
        print('Clear the work area, keep the gamepad down and be ready to cut power.')
        if not arm_control.confirm_execute():
            print('Cancelled.')
            return 0
        environment = red_env.RedSweetApproachEnv(
            args=red_env.teacher_args(args.robot, args.robot_port, execute=True),
            audit_root=args.audit_root)
    try:
        results, stop_reason = run(environment, args.count, carry_home=args.carry_home,
                                   hold_s=args.hold_s)
    finally:
        if not args.fake:
            environment.close()
    print()
    for line in summarise(results):
        print(line)
    return 1 if stop_reason and stop_reason.startswith('reset failed') else 0


if __name__ == '__main__':
    sys.exit(main())
