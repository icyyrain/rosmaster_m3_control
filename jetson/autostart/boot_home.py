"""One open-loop HOME before the demo starts. Without --execute only check readiness."""

import argparse
import os
from pathlib import Path
import time


HOME_POSE = [90, 120, 0, 0, 90, 90]
HOMING_TIME_MS = 3000
TOPIC = '/arm6_joints'
BOOT_WINDOW_S = 90
LOOPBACK_HOST_ID = b'\x7f\x01'


def claim_boot(marker, uptime):
    # /dev/shm is local to this boot. Claim before sending, even if the process
    # is interrupted immediately afterwards. A cron restart must not retry.
    if uptime >= BOOT_WINDOW_S:
        return False
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        return False
    return True


def local_controller(node):
    readers = node.get_subscriptions_info_by_topic(TOPIC)
    if len(readers) != 1 or readers[0].node_name != 'YB_Node':
        return False
    # Both cars use domain 30. Check the Fast DDS vendor/host prefix against
    # our own participant, and the agent PID field against the local process.
    # An agent started before the network was up keeps the loopback host id.
    reader = readers[0]
    gid = bytes(reader.endpoint_gid)
    if gid[:2] != b'\x01\x0f':
        return False
    agent_pid = int.from_bytes(gid[4:6], 'little')
    try:
        if Path('/proc/{}/comm'.format(agent_pid)).read_text().strip() != 'micro_ros_agent':
            return False
    except OSError:
        return False
    if gid[2:4] == LOOPBACK_HOST_ID:
        return True
    local = node.get_publishers_info_by_topic('/rosout')
    return any(p.node_name == node.get_name() and bytes(p.endpoint_gid)[:4] == gid[:4]
               for p in local)


def home(node, execute):
    import rclpy
    from arm_msgs.msg import ArmJoints
    from std_msgs.msg import Float32

    if rclpy.get_rmw_implementation_identifier() != 'rmw_fastrtps_cpp':
        print('HOME: cannot check controller locality with this middleware')
        return False
    last_battery = None

    def heartbeat(message):
        nonlocal last_battery
        if message.data > 0:
            last_battery = time.monotonic()

    node.create_subscription(Float32, '/battery', heartbeat, 1)
    publisher = node.create_publisher(ArmJoints, TOPIC, 1)
    deadline = time.monotonic() + 15
    ready_since = None
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        now = time.monotonic()
        if (last_battery is None or now - last_battery > 2
                or publisher.get_subscription_count() != 1 or not local_controller(node)):
            ready_since = None
            continue
        if ready_since is None:
            ready_since = now
        if now - ready_since >= 2:
            break
    else:
        print('HOME: timed out waiting for one local YB_Node and live battery messages')
        return False

    angles = {'joint{}'.format(i): angle for i, angle in enumerate(HOME_POSE, 1)}
    command = ArmJoints(**angles, time=HOMING_TIME_MS)
    if not execute:
        print('HOME: ready (dry run),', command)
        return True
    marker = Path('/dev/shm/rosmaster-home-{}'.format(os.getuid()))
    if not claim_boot(marker, time.clock_gettime(time.CLOCK_BOOTTIME)):
        print('HOME: already attempted or outside the boot window')
        return False
    publisher.publish(command)
    print('HOME: sent once,', command, flush=True)
    time.sleep(HOMING_TIME_MS / 1000 + 1)
    print('HOME: motion time elapsed; no joint feedback')
    return True


def main():
    import rclpy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Move the real arm during boot')
    args = parser.parse_args()
    rclpy.init(args=[])
    node = rclpy.create_node('rosmaster_boot_home_{}'.format(os.getpid()))
    try:
        return 0 if home(node, args.execute) else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
