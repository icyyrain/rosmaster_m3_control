# 观众屏幕的数据接口（`live_hub`）

递糖演示运行时，会一直往外推两种数据：**状态**（提示、阶段、轮数、机械臂关节角）和
**相机画面**。仓库自带的网页（`pc_client/handover/webui/index.html`）就是用下面这些接口做的；
要换成别的界面，直接连这些接口就行，不用改演示程序。

## 怎么起来

| 方式 | 命令 | 说明 |
| --- | --- | --- |
| 提前起好，一直开着 | 双击 `start-screen.cmd` | 起服务并打开浏览器；窗口开着服务就在，关掉窗口服务就停。之后的 `start-demo` 都往这里推 |
| 跟着演示一起起 | 双击 `start-demo.cmd` | 没有已经开着的服务时才起；默认端口 8765，只允许本机访问 |
| 让别的机器也能连 | `start-demo.cmd --ui-host 0.0.0.0` | 第一次可能弹出 Windows 防火墙提示；画面里有观众的手 |
| 不要屏幕 | `start-demo.cmd --no-ui` | |
| 不连小车，用假数据开发界面 | `python -m pc_client.handover.live_hub --fake` | 循环播放一套假的阶段、关节角和画面 |
| 只起服务 | `python -m pc_client.handover.live_hub [--open] [--host 0.0.0.0] [--port 8765]` | `--open` 顺便打开浏览器。再单独运行递送程序时，设环境变量 `ROSMASTER_LIVE_PORT=8766` |

- 用 `start-screen.cmd` 起的服务，演示没开始时就在，两次演示之间也不停：还没有演示程序连上时
  是待机画面（`phase.key` 为 `idle`）；演示程序全部断开时，如果最后的阶段是 `finished`、
  `failed` 或 `group_done`，就停在那里，否则（被 Ctrl+C 或出错中断）回到待机，轮数和自检清空。
  已经开着时再双击一次，只会再打开一次浏览器。
- 由 `start-demo` 自己起的服务，`start-demo` 退出时一起停，页面显示"未连接"，下次启动时自己
  重新连上。

## 接口

都在同一个 HTTP 端口上（默认 8765）：

| 地址 | 内容 |
| --- | --- |
| `GET /` | 自带的网页 |
| `GET /api/state` | 当前状态，一个 JSON（格式见下） |
| `WS /ws/status` | 状态推送：连上马上收到一条，之后每次变化一条；机械臂运动时每秒 10 条 |
| `WS /ws/video` | 画面推送：每条是一个二进制消息，内容是一张 JPEG |
| `GET /video.mjpg` | 同样的画面，MJPEG 流（浏览器 `<img>`、VLC、OpenCV 都能直接打开） |

- 每条状态消息都是**完整的当前状态**，不是增量，收到哪条就显示哪条。
- 画面跟随相机：约 10 帧/秒，1280×720，每帧约 110 KB（2026-12-10 实测）。界面来不及处理时，
  中间的帧会被丢掉，只发最新的一帧。
- 都是只读的，接口不接收控制命令。
- `/api/state` 和 `/video.mjpg` 带 `Access-Control-Allow-Origin: *`，别的网页也能直接取。

## 状态格式

```json
{
  "type": "state",
  "seq": 128,
  "time": 1765356000.123,
  "headline": "请把手心朝上伸过来",
  "phase": {"key": "watching", "text": "请把手心朝上伸过来"},
  "hint": {"key": "no_hand", "text": "请把手心朝上伸过来"},
  "round": {"number": 2, "count": 10, "delivered": 1},
  "countdown_until": null,
  "checks": [{"name": "深度", "level": "ok", "detail": "86% of the picture has depth ..."}],
  "message": null,
  "demo": {"connected": true},
  "arm": {
    "known": true,
    "moving": false,
    "estimated": true,
    "names": ["J1：底座旋转", "J2：大臂", "J3：小臂", "J4：腕部俯仰", "J5：腕部旋转", "J6：夹爪"],
    "home_deg": [90, 120, 0, 0, 90, 90],
    "joints_deg": [90.0, 120.0, 0.0, 0.0, 90.0, 161.0],
    "from_home_deg": [0.0, 0.0, 0.0, 0.0, 0.0, 71.0],
    "target_deg": [90.0, 120.0, 0.0, 0.0, 90.0, 161.0],
    "gripper_open": 0.13,
    "yaw_deg": 0.0,
    "side_mm": [[0.0, 0.0], [33.6, 185.0], [31.4, 218.0], [-10.2, 290.4], [62.0, 331.3], [99.4, 266.0], [145.9, 186.4]]
  },
  "video": {"live": true, "fps": 9.9, "frames": 1830}
}
```

| 字段 | 含义 |
| --- | --- |
| `headline` | 给观众的那一句：有 `hint` 用 `hint.text`，没有就用 `phase.text`。只想显示一句话，用它就够了 |
| `phase` | 现在在做什么，`key` 见下表，`text` 是中文 |
| `hint` | 等手心时更具体的提示（如 `too_far` "手再近一点"），换阶段时清空 |
| `round` | 第几轮、一共几轮、已送出几颗；还没开始递送时是 `null` |
| `countdown_until` | 放下一颗糖的倒计时结束时刻（Unix 秒，和 `time` 同一个时钟），没有倒计时时是 `null` |
| `checks` | 最近一次自检，`level` 是 `ok`、`warn` 或 `FAIL` |
| `message` | 给操作员看的原因（如 `failed` 时的 `no camera frames`），换阶段时清空 |
| `demo.connected` | 有演示程序连着为 `true`；屏幕服务单独开着、演示没在运行时为 `false` |
| `arm.known` | `false`：机械臂第一次回 HOME 之前，位置未知，`joints_deg` 等字段是 `null` |
| `arm.joints_deg` | 6 个舵机角度（度），第 6 个是夹爪 |
| `arm.from_home_deg` | 相对 HOME 的变化 |
| `arm.target_deg` | 正在去的目标；`moving` 为 `true` 时和 `joints_deg` 不同 |
| `arm.gripper_open` | 夹爪张开程度，0 合紧到 1 全开 |
| `arm.yaw_deg` | 底座朝向，0 是正前方，向左为正 |
| `arm.side_mm` | 侧视图上各点（底盘原点、转台、肩、肘、腕、腕转、夹爪），单位 mm：`[沿机械臂朝向的水平距离, 离桌面高度]`，水平距离从转台轴心量（底座转动时长度不变）。直接连成折线就是机械臂的样子 |
| `video.live` | 2 秒内有新画面为 `true`（两组递送之间画面会暂停） |

**关节角是估算值。** 机械臂没有位置反馈，读不到真实角度。这里的值是这样推算的：从 HOME
开始，按每条发出去的指令的目标角度和移动时间线性插值。实际的舵机大致是这样运动的，但
有约 1° 的回差，被挡住时也不会知道。

`phase.key` 的取值：

| key | 文字 | 什么时候 |
| --- | --- | --- |
| `idle` | 机械臂递糖演示马上开始 | 演示还没开始，或者中途断开了（见上） |
| `starting` | 准备中：等待小车 | 等 rosbridge |
| `camera` | 准备中：等待相机 | 等相机画面 |
| `confirm` | 准备中：等待操作员确认 | 等操作员输入 `MOVE` |
| `homing` | 机械臂回到起始位置 | 回 HOME |
| `checking` | 准备中：自检 | 原地自检 |
| `ready` | 准备就绪 | 自检通过 |
| `failed` | 暂停：请看操作员屏幕 | 自检不通过、服务没起来、取消；原因在 `message` |
| `picking` | 机械臂正在夹糖 | 夹糖并带回 HOME |
| `loading` | 请把糖放进夹爪 | 手动装糖模式（`--load`） |
| `watching` | 请把手心朝上伸过来 | 等稳定的手心，具体提示看 `hint` |
| `delivering` | 糖来了 | 机械臂伸向手心 |
| `released` | 请拿好你的糖 | 松开、回 HOME |
| `missed` | 这颗没夹到，换下一颗 | 夹空了 |
| `no_palm` | 没等到手心，换下一颗 | 等手心超时 |
| `next_sweet` | 请放下一颗新糖，然后把手拿开 | 两轮之间，带倒计时 |
| `group_done` | 这一组结束了 | 一组跑完 |
| `between_groups` | 稍等，马上再来 | 等操作员决定要不要再来一组 |
| `finished` | 演示结束，谢谢观看 | 操作员结束 |

`hint.key` 的取值和文字见 `pc_client/handover/deliver.py` 里的 `HINTS`。

## 示例

浏览器里：

```js
const status = new WebSocket("ws://localhost:8765/ws/status");
status.onmessage = (e) => { const s = JSON.parse(e.data); console.log(s.headline, s.arm.joints_deg); };

const video = new WebSocket("ws://localhost:8765/ws/video");
video.binaryType = "blob";
video.onmessage = (e) => { img.src = URL.createObjectURL(e.data); };   // 记得 revoke 上一张
```

Python（用 `websockets` 库）：

```python
import asyncio, json, websockets

async def main():
    async with websockets.connect('ws://localhost:8765/ws/status') as ws:
        async for message in ws:
            state = json.loads(message)
            print(state['headline'], state['arm']['joints_deg'])

asyncio.run(main())
```

只要画面也可以用 OpenCV：`cv2.VideoCapture('http://localhost:8765/video.mjpg')`。

## 演示程序怎么往里发（一般不用管）

演示程序连本机的 8766 端口（HTTP 端口 + 1，只监听 `127.0.0.1`）。每条消息格式：1 字节类型、
4 字节大端长度、内容。类型 `J` 是 UTF-8 JSON 事件，`F` 是一张 JPEG。见
`pc_client/handover/live.py`。没有服务在听时，演示程序会把数据直接丢掉，不会因此卡住或出错。
