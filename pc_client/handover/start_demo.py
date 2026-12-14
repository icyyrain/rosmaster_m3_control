#!/usr/bin/env python3

"""One command for the hand-over demo, run on the PC next to the car.

    python -m pc_client.handover.start_demo                 # get ready, check, then deliver
    python -m pc_client.handover.start_demo --count 5       # five rounds (default 10)
    python -m pc_client.handover.start_demo --check-only    # get ready and check; no deliveries
    start-demo.cmd                                          # the same, double-clicked

In order:

1. Wait for the car. It starts rosbridge and the depth camera by itself at boot
   (jetson/autostart, about a minute after power-on); this only waits for them.
   If they do not come, it starts them from this PC over SSH: the same script,
   sent to the car's bash on stdin, so nothing is written to the car's damaged
   disk. That asks for the car's password unless a key of this PC is accepted.
2. Switch the depth camera's laser distance protection off. The camera turns it
   back on at every restart, and while it is on a hand near the lens blanks the
   depth (docs/HANDOVER_DEMO.md).
3. Once MOVE is typed: send the arm HOME, open loop, over 3 s from wherever it is.
4. Check what can be checked standing still: colour and depth frames, how much of
   the picture has depth, the table where it should be below the camera (so the
   arm really is at HOME and the car stands on the table), the protection off,
   the hand model on disk, a red sweet in reach.
5. If nothing failed, run `deliver --execute --pick --keep-going` for --count
   rounds in a new process, answering its MOVE prompt with the one typed here.
   roslibpy cannot connect a second time in one process, hence the new process.
6. When the rounds are over (or Ctrl+C stopped them): Enter runs another group
   at once, without steps 1-4 (only if rosbridge has gone does it get ready
   again); a number runs that many rounds instead; q finishes.

Throughout, a screen for the audience is served at http://localhost:8765/
(live_hub.py): the hint, the round, the arm's estimated joint angles and the
camera. Other UIs can take the same data from its sockets (docs/LIVE_API.md).
To have the page up before this starts, and kept between runs, double-click
start-screen.cmd first; this then sends to it.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy

import arm_control
import pick_and_place as pick
from pc_client.handover import deliver as dl
from pc_client.handover.car_link import connect_ssh, port_open, wait_for
from pc_client.handover import hand_detect
from pc_client.handover import live
from pc_client.red_rl import collect

REPO = Path(__file__).resolve().parents[2]
ROSBRIDGE_PORT = 9090
CAR_USER = 'jetson'
# Power-on to rosbridge listening is about 70 s (boot, 20 s delay, launch) and the
# camera follows about 30 s later; after these the services are started from here.
CAR_WAIT_S = 120.0
CAMERA_WAIT_S = 60.0
AFTER_SSH_WAIT_S = 30.0
SERVICES_SCRIPT = REPO / 'jetson' / 'autostart' / 'rosmaster_demo_services.sh'
SSH_SCRIPT_TIMEOUT_S = 300.0     # the script tries each service up to 3 x 30 s
# The table seen from HOME: 285.5 mm below the camera in the reach check
# (docs/HANDOVER_DEMO.md), 285.8 mm on 2026-12-10. Further off means the arm
# is not at HOME, or the car is not standing on the table the hands are over.
HOME_CAMERA_HEIGHT_MM = 285.5
HOME_HEIGHT_TOLERANCE_MM = 20.0
# Share of the picture with depth at HOME: 0.71-0.87 in normal runs. Frames
# blanked by the protection, or a hand on the lens, are near 0.
DEPTH_VALID_OK = 0.6
DEPTH_VALID_FAIL = 0.3
DEPTH_SAMPLES = 5
DEFAULT_COUNT = 10
MAX_COUNT = 20
LDP_STATUS_SERVICE = '/high_camera/get_ldp_status'
CHECK_NAMES_ZH = {'colour frames': '彩色画面', 'depth': '深度', 'table at HOME': '桌面距离',
                  'laser protection': '激光保护', 'hand model': '手部模型', 'red sweet': '红糖'}

OK, WARN, FAIL = 'ok', 'warn', 'FAIL'


# ---- waiting for the car ------------------------------------------------------------

def camera_ready(streams):
    return streams.wait(0.5) and streams.depth() is not None


# ---- starting the car's services from here -----------------------------------------

def run_services_script(ssh, script=SERVICES_SCRIPT, out=print):
    """Run the car's start script on the car from its text here; returns its exit status."""
    text = Path(script).read_text(encoding='utf-8').replace('\r\n', '\n')
    stdin, stdout, _ = ssh.exec_command('bash -s 2>&1', timeout=SSH_SCRIPT_TIMEOUT_S)
    stdin.write(text)
    stdin.channel.shutdown_write()
    for line in stdout:
        out('  car: {}'.format(line.rstrip()))
    return stdout.channel.recv_exit_status()


def start_from_pc(host, user, connect=connect_ssh, run=run_services_script):
    """The fallback when the car did not start its services. True if the script ran."""
    print('Starting them from this PC over SSH ({}@{})...'.format(user, host))
    try:
        ssh = connect(host, user)
    except ImportError:
        print('  paramiko is missing: pip install -r pc_client/requirements.txt')
        return False
    except Exception as error:      # refused, wrong password, no route: say which
        print('  could not log in: {}'.format(error))
        return False
    try:
        status = run(ssh)
    except Exception as error:
        print('  the start script did not finish: {}'.format(error))
        return False
    finally:
        ssh.close()
    if status != 0:
        print('  the car\'s script says a service would not stay up (see above)')
    return True


# ---- measuring at HOME --------------------------------------------------------------

def ldp_enabled(client, make_service=None):
    """The camera's laser distance protection: True/False, or None if it did not answer."""
    import roslibpy
    make_service = make_service or (lambda: roslibpy.Service(
        client, LDP_STATUS_SERVICE, 'orbbec_camera_msgs/srv/GetBool'))
    try:
        reply = make_service().call(roslibpy.ServiceRequest(), timeout=5)
    except Exception:
        return None
    if not reply.get('success', True):
        return None
    return bool(reply.get('data'))


def depth_valid(depth):
    return float((numpy.asarray(depth) > 0).mean())


def sampled_depth_valid(streams, samples=DEPTH_SAMPLES, pause=0.2, sleep=time.sleep):
    """Median share of the picture with depth over a few frames, None without depth."""
    shares = []
    for _ in range(samples):
        depth = streams.depth()
        if depth is not None:
            shares.append(depth_valid(depth))
        sleep(pause)
    return float(numpy.median(shares)) if shares else None


def measure(session, rng, model_path=None):
    """What the checks look at, read standing still at HOME. Moves nothing."""
    streams = session.streams
    found = dict(colour=streams.colour() is not None,
                 depth_valid=sampled_depth_valid(streams))
    plane = dl.fit_table(streams, rng)
    found['camera_height_mm'] = None if plane is None else float(plane[1])
    found['ldp_enabled'] = ldp_enabled(session.client)
    found['hand_model'] = Path(model_path or hand_detect.MODEL_PATH).is_file()
    found['sweet'] = None
    try:
        session.resolve_colour()
        state = session.look()
    except Exception as error:          # reported as no sweet; the pick checks again
        print('  red sweet detector: {}'.format(error))
        state = None
    if state is not None:
        found['sweet'] = dict(px=(int(round(float(state['cx']))), int(round(float(state['cy'])))),
                              range_mm=state.get('range_mm'))
    return found


def assess(found):
    """[(check, level, detail)] from measure()'s readings; level is OK, WARN or FAIL."""
    rows = []

    def row(name, level, detail):
        rows.append((name, level, detail))

    row('colour frames', OK if found['colour'] else FAIL,
        'arriving' if found['colour'] else 'none: is the camera running on the car?')

    share = found['depth_valid']
    if share is None:
        row('depth', FAIL, 'no depth frame')
    else:
        level = OK if share >= DEPTH_VALID_OK else WARN if share >= DEPTH_VALID_FAIL else FAIL
        row('depth', level, '{:.0%} of the picture has depth (usually 71-87%){}'.format(
            share, '' if level == OK else '; something near the lens?'))

    height = found['camera_height_mm']
    if height is None:
        row('table at HOME', FAIL, 'no table in the depth')
    else:
        at_home = abs(height - HOME_CAMERA_HEIGHT_MM) <= HOME_HEIGHT_TOLERANCE_MM
        row('table at HOME', OK if at_home else FAIL,
            'camera {:.0f} mm above the table, expected {:.0f} +/- {:.0f}{}'.format(
                height, HOME_CAMERA_HEIGHT_MM, HOME_HEIGHT_TOLERANCE_MM,
                '' if at_home else ': the arm is not at HOME, or the car is not on the table'))

    ldp = found['ldp_enabled']
    row('laser protection', OK if ldp is False else WARN,
        {False: 'off',
         True: 'still ON: a hand near the lens will blank the depth and stall the hand-over',
         None: 'the camera did not say whether it is on'}[ldp])

    row('hand model', OK if found['hand_model'] else FAIL,
        'on disk' if found['hand_model'] else
        '{} missing; download it from {}'.format(hand_detect.MODEL_PATH, hand_detect.MODEL_URL))

    sweet = found['sweet']
    if sweet is None:
        row('red sweet', WARN, 'none seen: put one in reach before the first round')
    else:
        range_mm = sweet['range_mm']
        low, high = pick.REACH_BAND_MM
        in_reach = range_mm is not None and low <= range_mm <= high
        row('red sweet', OK if in_reach else WARN, 'at pixel ({}, {}), {}{}'.format(
            sweet['px'][0], sweet['px'][1],
            'no depth there' if range_mm is None else '{:.0f} mm away'.format(range_mm),
            '' if in_reach else '; the pick reaches {:.0f}-{:.0f} mm'.format(low, high)))
    return rows


def report(rows, out=print):
    """Print the checks; True if none failed."""
    out('\nSelf-check:')
    width = max(len(name) for name, _, _ in rows)
    for name, level, detail in rows:
        out('  [{:4}] {:{}}  {}'.format(level, name, width, detail))
    failed = [name for name, level, _ in rows if level == FAIL]
    if failed:
        out('Not ready: {}.'.format(', '.join(failed)))
    else:
        warned = [name for name, level, _ in rows if level == WARN]
        out('Ready{}.'.format(' (check: {})'.format(', '.join(warned)) if warned else ''))
    return not failed


# ---- moving -------------------------------------------------------------------------

def send_home(session):
    """Arm the session's link and send HOME, waiting out the whole move."""
    session.link.close()
    session.link = arm_control.ArmLink(session.client, True)
    time.sleep(0.5)                     # let the advertisement reach the bridge
    session.send(list(arm_control.HOME_POSE), arm_control.HOMING_TIME_MS,
                 collect.full_wait(session, arm_control.HOMING_TIME_MS, 1.0))


def deliver_command(args):
    command = [sys.executable, '-m', 'pc_client.handover.deliver', '--execute', '--pick',
               '--keep-going', '--count', str(args.count), '--host', args.host,
               '--port', str(args.port)]
    if args.squeeze is not None:
        command += ['--squeeze', str(args.squeeze)]
    if args.legacy_pick:
        command.append('--legacy-pick')
    return command


def run_deliveries(command, popen=subprocess.Popen):
    """Run deliver in a new process, typing MOVE for it; Ctrl+C lets it tidy up first."""
    child = popen(command, cwd=str(REPO), stdin=subprocess.PIPE, text=True)
    child.stdin.write('MOVE\n')
    child.stdin.close()
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:
            # The console sent Ctrl+C to deliver too; wait while it puts the arm away.
            print('\nStopping: waiting for the hand-over to put the arm away...')


def ask_again(count, ask=input, out=print):
    """Rounds for one more group: `count` on Enter, a number as typed, None to finish."""
    prompt = ('\nAnother {} rounds: press Enter (the arm moves at once; someone must watch). '
              'Another number of rounds: type it. Finish: q. '.format(count))
    while True:
        try:
            answer = ask(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if answer == '':
            return count
        if answer in ('q', 'quit', 'exit'):
            return None
        if answer.isdigit() and 1 <= int(answer) <= MAX_COUNT:
            return int(answer)
        out('  Press Enter, type a number from 1 to {}, or q.'.format(MAX_COUNT))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check-only', action='store_true',
                        help='Get ready (wait, protection off, HOME) and check; deliver nothing.')
    parser.add_argument('--count', type=int, default=DEFAULT_COUNT,
                        help='Hand-over rounds, a new sweet each (1-20, default {}).'.format(
                            DEFAULT_COUNT))
    parser.add_argument('--legacy-pick', action='store_true',
                        help='Passed to deliver: the original, slower pick (10 looks, height '
                             'from the camera, looser alignment).')
    parser.add_argument('--squeeze', type=float,
                        help='Passed to deliver (default: its own, {:.0f} mm).'.format(
                            dl.PICK_SQUEEZE_MM))
    parser.add_argument('--wait', type=float, default=CAR_WAIT_S,
                        help='Seconds to wait for the car to start its services before '
                             'starting them from here (default {:.0f}).'.format(CAR_WAIT_S))
    parser.add_argument('--host', default='192.168.2.4')
    parser.add_argument('--port', type=int, default=ROSBRIDGE_PORT)
    parser.add_argument('--user', default=CAR_USER, help='SSH user on the car, for the fallback.')
    parser.add_argument('--ui-port', type=int, default=live.DEFAULT_HTTP_PORT,
                        help='Port of the audience screen (the demo programs use the next one).')
    parser.add_argument('--ui-host', default='127.0.0.1',
                        help='0.0.0.0 lets other machines open the screen and its sockets '
                             '(the camera shows the audience\'s hands).')
    parser.add_argument('--no-ui', action='store_true', help='No audience screen.')
    args = parser.parse_args(argv)
    if not 1 <= args.count <= MAX_COUNT:
        parser.error('--count must be 1-{}'.format(MAX_COUNT))
    if args.squeeze is not None and not dl.SQUEEZE_RANGE_MM[0] <= args.squeeze <= dl.SQUEEZE_RANGE_MM[1]:
        parser.error('--squeeze must be {:.0f}-{:.0f} mm'.format(*dl.SQUEEZE_RANGE_MM))
    if args.wait < 0:
        parser.error('--wait must not be negative')
    return args


def get_ready(args):
    """Steps 1-4. True if the self-check passed and the arm is at HOME."""
    screen = live.feed()
    screen.phase('starting', round=None, checks=[])    # a screen left on keeps the last run's
    print('1/4 Waiting for the car at {}:{} (it starts its services about a minute after '
          'power-on)...'.format(args.host, args.port))
    bridge_up = lambda: port_open(args.host, args.port)     # noqa: E731
    if not wait_for(bridge_up, args.wait, 'rosbridge'):
        print('No rosbridge after {:.0f} s: the car did not start it by itself.'.format(args.wait))
        if not (start_from_pc(args.host, args.user)
                and wait_for(bridge_up, AFTER_SSH_WAIT_S, 'rosbridge')):
            print('Still no rosbridge. Check the car is on, the cable is in and this PC is in '
                  'car mode (car-mode.cmd); on the car, /tmp/rosmaster_autostart.log and '
                  '/tmp/rosmaster_rosbridge.log.')
            screen.phase('failed', message='no rosbridge')
            return False
    session = pick.Session(dl.session_args(dl.parse_args(['--host', args.host,
                                                          '--port', str(args.port)]), False))
    try:
        screen.phase('camera')
        live.attach_streams(session.streams, screen)
        camera_up = lambda: camera_ready(session.streams)    # noqa: E731
        if not wait_for(camera_up, CAMERA_WAIT_S, 'camera frames'):
            print('No colour and depth frames after {:.0f} s.'.format(CAMERA_WAIT_S))
            if not (start_from_pc(args.host, args.user)
                    and wait_for(camera_up, AFTER_SSH_WAIT_S, 'camera frames')):
                print('Still no camera frames. On the car: /tmp/rosmaster_camera.log; if the '
                      'camera process runs but sends nothing, power the car off and on.')
                screen.phase('failed', message='no camera frames')
                return False
        print('2/4 Camera laser distance protection...')
        print('  {}'.format('switched off' if dl.set_ldp(session.client, False)
                            else 'could not switch it off (the self-check will say if it is on)'))
        print('3/4 The REAL arm goes HOME [90,120,0,0,90,90] over {:.0f} s from wherever it '
              'is{}.'.format(arm_control.HOMING_TIME_MS / 1000.0,
                             '' if args.check_only else
                             ', then picks a red sweet, waits for a palm-up hand and drops '
                             'the sweet into it, {} rounds'.format(args.count)))
        print('Someone must watch. Clear the arm\'s swept area.')
        screen.phase('confirm')
        if not arm_control.confirm_execute():
            print('Cancelled; nothing moved.')
            screen.phase('failed', message='cancelled')
            return False
        screen.phase('homing')
        send_home(session)
        print('4/4 Checking at HOME (nothing moves)...')
        screen.phase('checking')
        rows = assess(measure(session, numpy.random.default_rng(7)))
        screen.checks([(CHECK_NAMES_ZH.get(name, name), level, detail)
                       for name, level, detail in rows])
        ready = report(rows)
        screen.phase('ready' if ready else 'failed')
        return ready
    finally:
        session.close()


def start_screen(args, out=print):
    """Serve the audience screen from this process; this process and deliver send to it."""
    from pc_client.handover import live_hub
    _, ingest_port = live_hub.ensure_hub(args.ui_host, args.ui_port, out=out)
    if ingest_port is None:
        return
    live.install(live.LiveFeed(ingest_port))
    os.environ[live.ENV_PORT] = str(ingest_port)     # deliver, started below, sends there too


def main(argv=None, ask=input, run=run_deliveries):
    args = parse_args(argv)
    if not args.no_ui:
        start_screen(args)
    screen = live.feed()
    try:
        if not get_ready(args):
            return 1
        if args.check_only:
            print('\n--check-only: not delivering. To start: python -m pc_client.handover.start_demo '
                  '--host {} --port {}'.format(args.host, args.port))
            return 0
        while True:
            print('\nStarting the hand-over: {} rounds, 20 s between rounds for the next sweet. '
                  'Ctrl+C stops it.\n'.format(args.count))
            code = run(deliver_command(args))
            screen.phase('between_groups')
            count = ask_again(args.count, ask=ask)
            if count is None:
                screen.phase('finished')
                return code
            args.count = count
            if not port_open(args.host, args.port):
                print('rosbridge has gone: getting ready again.')
                if not get_ready(args):
                    return 1
    finally:
        live.uninstall()


if __name__ == '__main__':
    sys.exit(main())
