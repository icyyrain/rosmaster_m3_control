#!/usr/bin/env python3

"""Camera stream + single-axis calibration walkthrough pushed to live_hub.

Use this tool to verify the M3 Pro camera stream and J1-J6 axis mapping on
the showcase dashboard (or audience screen) without running a full handover.
Dry-run by default: connects to the car and streams the live camera, but
does not move the arm unless --execute is passed and MOVE is confirmed.

Examples:
    python pc_client/calibrate_live.py --mode home
    python pc_client/calibrate_live.py --mode sweep --execute
    python pc_client/calibrate_live.py --host 192.168.2.3 --mode sweep --execute
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / 'pc_client') not in sys.path:
    sys.path.insert(0, str(REPO / 'pc_client'))

import roslibpy

import arm_control
import camera_view
from pc_client.handover import live

SWEEP_STEPS = [
    ('J1 底座向右 (90°→115°)', [115, 120, 0, 0, 90, 90], 1600, 2.0),
    ('J1 底座向左 (90°→65°)', [65, 120, 0, 0, 90, 90], 2000, 2.0),
    ('回 HOME', [90, 120, 0, 0, 90, 90], 1600, 1.5),
    ('J2 大臂前倾 (120°→85°)', [90, 85, 0, 0, 90, 90], 1800, 2.2),
    ('回 HOME', [90, 120, 0, 0, 90, 90], 1600, 1.5),
    ('J3 小臂抬起 (0°→35°)', [90, 120, 35, 0, 90, 90], 1800, 2.2),
    ('回 HOME', [90, 120, 0, 0, 90, 90], 1600, 1.5),
    ('J4 腕部抬起 (0°→35°)', [90, 120, 0, 35, 90, 90], 1800, 2.2),
    ('回 HOME', [90, 120, 0, 0, 90, 90], 1600, 1.5),
    ('J5 腕部左转 (+40°)', [90, 120, 0, 0, 130, 90], 1500, 1.8),
    ('J5 腕部右转 (-40°)', [90, 120, 0, 0, 50, 90], 1800, 1.8),
    ('回 HOME', [90, 120, 0, 0, 90, 90], 1500, 1.5),
    ('J6 夹爪全开 (30°)', [90, 120, 0, 0, 90, 30], 1200, 1.8),
    ('J6 夹爪闭合 (160°)', [90, 120, 0, 0, 90, 160], 1400, 1.8),
    ('模拟前伸张爪', [90, 65, 35, 30, 90, 30], 2200, 2.0),
    ('模拟低位闭爪抓糖', [90, 65, 35, 30, 90, 155], 1200, 2.0),
    ('校准完成 · 回 HOME', [90, 120, 0, 0, 90, 90], 2200, 2.0),
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--host', default='192.168.2.4', help='Robot rosbridge host.')
    parser.add_argument('--port', type=int, default=9090, help='Robot rosbridge port.')
    parser.add_argument('--live-port', type=int, default=live.DEFAULT_INGEST_PORT,
                        help='live_hub ingest port (default: 8766).')
    parser.add_argument('--mode', choices=('home', 'sweep'), default='sweep',
                        help='home: move HOME and hold camera; sweep: test J1-J6 one by one.')
    parser.add_argument('--hold-after', type=float, default=5.0,
                        help='Seconds to keep streaming camera after motion completes.')
    parser.add_argument('--execute', action='store_true',
                        help='Actually publish arm commands (prompts for MOVE confirmation).')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.execute and not arm_control.confirm_execute():
        print('Cancelled; nothing moved.')
        return 1

    feed = live.install(live.LiveFeed(args.live_port))
    feed.phase('starting', '正在连接小车 {}…'.format(args.host))
    client = arm_control.connect(args.host, args.port, timeout=10)
    print('Connected to ws://{}:{}'.format(args.host, args.port), flush=True)

    spec = camera_view.STREAMS['color']
    frame_count = [0]

    def on_frame(msg):
        data = msg.get('data')
        if data:
            feed.frame_b64(data)
            frame_count[0] += 1

    cam_topic = roslibpy.Topic(
        client,
        spec['topic'],
        spec['type'],
        throttle_rate=100,
        queue_length=1,
        queue_size=1,
    )
    cam_topic.subscribe(on_frame)
    link = arm_control.ArmLink(client, execute=args.execute)

    try:
        if args.execute:
            feed.phase('homing', '实车回 HOME 基准位')
            print('Homing to', arm_control.HOME_POSE, flush=True)
            link.send(arm_control.HOME_POSE, arm_control.HOMING_TIME_MS)
            time.sleep(arm_control.HOMING_TIME_MS / 1000.0 + 0.6)
        else:
            feed.phase('ready', '只读模式（未加 --execute）：仅推送实车相机')
            print('Dry-run mode: streaming camera without moving the arm.', flush=True)

        if args.mode == 'sweep':
            for label, pose, move_ms, pause_s in SWEEP_STEPS:
                print('[SWEEP] {}: {} ({}ms){}'.format(
                    label, pose, move_ms, '' if args.execute else ' [dry-run]'), flush=True)
                feed.phase('picking', '逐轴核对：{}'.format(label))
                if args.execute:
                    link.send(pose, move_ms)
                    time.sleep(move_ms / 1000.0 + pause_s)
                else:
                    feed.arm(pose, move_ms)
                    time.sleep(move_ms / 1000.0 + 0.5)
            feed.phase('ready', '6 轴核对演示完成')
        else:
            feed.phase('ready', '实车已回 HOME · 相机流在线')

        if args.hold_after > 0:
            time.sleep(args.hold_after)
        print('Done. Total camera frames streamed: {}'.format(frame_count[0]), flush=True)
        return 0
    finally:
        try:
            cam_topic.unsubscribe()
        except Exception:
            pass
        try:
            client.terminate()
        except Exception:
            pass
        feed.flush(1.0)
        feed.close()
        live.uninstall()


if __name__ == '__main__':
    raise SystemExit(main())
