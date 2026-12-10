#!/usr/bin/env python3

"""Shut the car down cleanly, reboot it, or repair its root filesystem, from the PC.

    python -m pc_client.handover.car_power shutdown   # or double-click shutdown-car.cmd
    python -m pc_client.handover.car_power reboot     # and wait until rosbridge is back
    python -m pc_client.handover.car_power fsck       # repair the root filesystem in place

The car's root filesystem was damaged by power cuts (docs/HANDOVER_DEMO.md):
switch the car's power off only after `shutdown` says it is safe.

Each needs the car's password once, because powering off over SSH needs sudo.
It is asked here, used for this run only and never stored.

`fsck` copies jetson/maintenance/fsck_root.sh to the car's RAM and runs it as
root: it stops every service, remounts the root filesystem read-only, runs
e2fsck -f -y on it and reboots. The PC waits for the car to come back, then
shows the log the car left on its EFI partition and keeps a copy under
datasets/car_maintenance/.
"""

import argparse
import getpass
import sys
import time
from datetime import datetime
from pathlib import Path

from pc_client.handover import car_link

REPO = Path(__file__).resolve().parents[2]
FSCK_SCRIPT = REPO / 'jetson' / 'maintenance' / 'fsck_root.sh'
CAR_FSCK_COPY = '/dev/shm/rosmaster-fsck.sh'
CAR_FSCK_LOG = '/boot/efi/rosmaster-fsck.log'
CAR_KMSG_LOG = '/boot/efi/rosmaster-fsck-kmsg.log'   # kernel messages during the check
OUT_ROOT = REPO / 'datasets' / 'car_maintenance'
SSH_PORT = 22
ROSBRIDGE_PORT = 9090
DOWN_WAIT_S = 120.0             # SSH stops early in a shutdown
QUIET_PINGS = 3                 # pings in a row unanswered: the Jetson is off
OFF_MARGIN_S = 10.0
BOOT_WAIT_S = 300.0
SSH_READY_S = 120.0             # SSH answers a little before it accepts logins
ROSBRIDGE_WAIT_S = 180.0        # the boot entry waits 20 s, then rosbridge starts
FSCK_WAIT_S = 1500.0            # stopping everything, e2fsck on ~95 GB, booting

# Read-only facts about the car's root filesystem, one key=value per line.
STATE_COMMAND = (
    'root=$(findmnt -n -o SOURCE /); echo root=$root; '
    'echo fstype=$(findmnt -n -o FSTYPE /); '
    'echo errors=$(cat /sys/fs/ext4/$(basename $root)/errors_count 2>/dev/null); '
    'echo efi=$(findmnt -n -o FSTYPE /boot/efi); '
    "echo used=$(df -h --output=pcent / | tail -1 | tr -d ' '); "
    'echo up=$(cut -d. -f1 /proc/uptime)')


def parse_state(text):
    state = {}
    for line in text.splitlines():
        key, sep, value = line.partition('=')
        if sep:
            state[key.strip()] = value.strip()
    return state


def car_state(ssh):
    return parse_state(car_link.run(ssh, STATE_COMMAND)[1])


def login(args, ask_password=getpass.getpass, connect=car_link.connect_ssh):
    """(ssh, password): the password is asked once, for the login if no key works and for sudo."""
    password = ask_password('Password for {}@{} (for sudo; used for this run only): '.format(
        args.user, args.host))
    ssh = connect(args.host, args.user, ask_password=lambda prompt: password)
    status, output = car_link.sudo(ssh, 'true', password)
    if status != 0:
        ssh.close()
        raise RuntimeError('sudo refused the password: {}'.format(output.strip() or status))
    return ssh, password


def wait_until_off(host, out=print, port_open=car_link.port_open, pinged=car_link.pinged,
                   wait_for=car_link.wait_for, sleep=time.sleep):
    """True once SSH has closed and the car has stopped answering pings."""
    if not wait_for(lambda: not port_open(host, SSH_PORT), DOWN_WAIT_S, 'SSH to close'):
        out('The car still accepts SSH {:.0f} s later: it did not shut down.'.format(DOWN_WAIT_S))
        return False
    quiet = [0]

    def silent():
        quiet[0] = 0 if pinged(host) else quiet[0] + 1
        return quiet[0] >= QUIET_PINGS
    if not wait_for(silent, DOWN_WAIT_S, 'the car to stop answering pings'):
        out('The car still answers pings. Wait until its screen is dark and the fan has '
            'stopped before switching the power off.')
        return False
    sleep(OFF_MARGIN_S)
    return True


def power(ssh, verb, password, out=print):
    """`systemctl poweroff` or `reboot` as root; False only if the car said no."""
    try:
        status, output = car_link.sudo(ssh, 'sh -c "sync; systemctl {}"'.format(verb), password,
                                       timeout=20.0)
    except Exception as error:      # the link can drop as the car goes down
        out('  (the connection closed: {})'.format(error))
        return True
    finally:
        ssh.close()
    if status != 0:
        out('The car refused: {}'.format(output.strip() or status))
        return False
    return True


def shutdown(args, ssh, password, out=print):
    out('Shutting the car down...')
    if not power(ssh, 'poweroff', password, out=out):
        return 1
    if wait_until_off(args.host, out=out):
        out('\nThe car is off. It is now safe to switch off its power.')
        return 0
    return 1


def wait_for_return(args, up_wait_s, out=print, wait_for=car_link.wait_for,
                    port_open=car_link.port_open, clock=time.monotonic):
    """Seconds until SSH answers again after going away, or None."""
    start = clock()
    if not wait_for(lambda: not port_open(args.host, SSH_PORT), DOWN_WAIT_S, 'the car to go down'):
        out('The car never went down.')
        return None
    if not wait_for(lambda: port_open(args.host, SSH_PORT), up_wait_s, 'the car to come back',
                    every_s=30.0):
        out('The car has not come back yet. Check its screen; while a disk check may still '
            'be running, do not switch it off.')
        return None
    return clock() - start


def reboot(args, ssh, password, out=print, wait_for=car_link.wait_for,
           port_open=car_link.port_open):
    out('Rebooting the car (the arm takes its factory start pose while it boots)...')
    if not power(ssh, 'reboot', password, out=out):
        return 1
    back = wait_for_return(args, BOOT_WAIT_S, out=out, wait_for=wait_for, port_open=port_open)
    if back is None:
        return 1
    out('SSH back after {:.0f} s; waiting for rosbridge (started by the car at boot)...'.format(
        back))
    if not wait_for(lambda: port_open(args.host, ROSBRIDGE_PORT), ROSBRIDGE_WAIT_S, 'rosbridge'):
        out('No rosbridge: the boot entry did not start it (on the car: '
            '/tmp/rosmaster_autostart.log). start-demo.cmd can still start it over SSH.')
        return 1
    out('rosbridge is back. The camera follows about 30 s later.')
    return 0


def reconnect(args, password):
    return car_link.connect_when_ready(args.host, args.user, ask_password=lambda prompt: password,
                                       timeout=SSH_READY_S)


def fsck(args, ssh, password, out=print, confirm=input, wait_for=car_link.wait_for,
         port_open=car_link.port_open, connect=reconnect, out_root=OUT_ROOT,
         sleep=time.sleep):
    before = car_state(ssh)
    out('Root filesystem: {root} ({fstype}), {used} used, kernel error count {errors}; '
        'EFI partition: {efi}.'.format(**{k: before.get(k, '?') for k in
                                          ('root', 'fstype', 'used', 'errors', 'efi')}))
    if before.get('fstype') != 'ext4' or before.get('efi') != 'vfat':
        out('Not the layout this was written for (ext4 root, vfat EFI partition): stopping.')
        ssh.close()
        return 1
    out('\nThe car will stop every service (SSH, desktop, ROS), make its root filesystem '
        'read-only, run e2fsck -f -y on it and reboot.\nThat takes a few minutes; do not switch '
        'it off meanwhile. e2fsck may delete damaged files: the disk has been backed up.\n'
        'The arm takes its factory start pose while the car boots.')
    if confirm('Type FSCK to continue: ').strip() != 'FSCK':
        out('Cancelled; nothing was changed.')
        ssh.close()
        return 0
    text = FSCK_SCRIPT.read_text(encoding='utf-8').replace('\r\n', '\n')
    status, output = car_link.run(ssh, 'cat > {0} && wc -c < {0}'.format(CAR_FSCK_COPY), text)
    if status != 0 or output.strip() != str(len(text.encode('utf-8'))):
        out('Copying the script to the car failed: {}'.format(output.strip()))
        ssh.close()
        return 1
    status, output = car_link.sudo(
        ssh, 'systemd-run --unit=rosmaster-fsck-root --collect -p IgnoreOnIsolate=yes '
             '-p DefaultDependencies=no -E ROSMASTER_FSCK=yes /bin/bash {}'.format(CAR_FSCK_COPY),
        password)
    ssh.close()
    if status != 0:
        out('The car refused to start it: {}'.format(output.strip()))
        return 1
    out('Started on the car. Waiting for it to go down and come back (several minutes)...')
    back = wait_for_return(args, FSCK_WAIT_S, out=out, wait_for=wait_for, port_open=port_open)
    if back is None:
        return 1
    sleep(5)
    ssh = connect(args, password)
    try:
        log = car_link.run(ssh, 'cat {}'.format(CAR_FSCK_LOG))[1]
        kmsg = car_link.run(ssh, 'cat {}'.format(CAR_KMSG_LOG))[1]
        after = car_state(ssh)
    finally:
        ssh.close()
    folder = Path(out_root) / datetime.now().strftime('%Y%m%d-%H%M%S')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'rosmaster-fsck.log').write_text(log, encoding='utf-8')
    (folder / 'rosmaster-fsck-kmsg.log').write_text(kmsg, encoding='utf-8')
    out('\nBack after {:.0f} s. The car\'s log (a copy and its kernel messages in {}):\n'.format(
        back, folder))
    out(log.rstrip())
    out('\nKernel error count now {}, {} used; the car has been up {} s.'.format(
        after.get('errors', '?'), after.get('used', '?'), after.get('up', '?')))
    if 'e2fsck exit' not in log:
        out('e2fsck did not run to the end: nothing was repaired. Send the folder above.')
        return 1
    return 0 if after.get('errors') == '0' else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('shutdown', 'reboot', 'fsck'))
    parser.add_argument('--host', default='192.168.2.4')
    parser.add_argument('--user', default='jetson')
    return parser.parse_args(argv)


ACTIONS = {'shutdown': shutdown, 'reboot': reboot, 'fsck': fsck}


def main(argv=None):
    args = parse_args(argv)
    if not car_link.wait_for(lambda: car_link.port_open(args.host, SSH_PORT), 15.0, 'SSH'):
        print('The car does not answer SSH at {}: is it on, and is this PC in car mode '
              '(car-mode.cmd)?'.format(args.host))
        return 1
    try:
        ssh, password = login(args)
    except Exception as error:      # refused, wrong password, unknown host key
        print('Could not log in to the car: {}'.format(error))
        return 1
    try:
        return ACTIONS[args.action](args, ssh, password)
    finally:
        del password


if __name__ == '__main__':
    sys.exit(main())
