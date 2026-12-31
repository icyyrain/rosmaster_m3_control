#!/bin/bash
# Bring up rosbridge and the Orbbec depth camera for the hand-over demo, each
# only if it is not already running. Run at boot from the jetson user's crontab
# (install.sh puts it there). Only the optional --boot-home entry moves the arm.
#
# Same launch commands as pc_client/red_rl/run_session.py. Each is started
# detached, so it keeps running after this script ends. Logs:
#   /tmp/rosmaster_autostart.log   this script
#   /tmp/rosmaster_rosbridge.log   rosbridge
#   /tmp/rosmaster_camera.log      camera
# A launch that dies within STAY_S is started again, up to TRIES times.

BRIDGE_ENV="source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ws/install/setup.bash && source /home/jetson/m3pro_ext_ws/install/setup.bash && export ROS_DOMAIN_ID=30"
CAMERA_ENV="source /opt/ros/humble/setup.bash && source /home/jetson/yahboomcar_ws/install/setup.bash && export ROS_DOMAIN_ID=30"
BRIDGE_LAUNCH="ros2 launch m3pro_arm_bringup rosbridge.launch.py"
# Factory images differ in their default camera name and colour resolution.
CAMERA_LAUNCH="ros2 launch orbbec_camera dabai_dcw2.launch.py"
CAMERA_ARGS="camera_name:=high_camera color_width:=1280 color_height:=720"
BOOT_DELAY_S=${BOOT_DELAY_S:-0}
STAY_S=30
TRIES=3

say() { echo "$(date '+%F %T') $*"; }
bridge_up() { ss -ltn | grep -q ':9090 '; }
camera_up() { pgrep -f "$CAMERA_LAUNCH" > /dev/null; }

start() {   # name env launch log check
  local name=$1 env=$2 launch=$3 log=$4 check=$5 try
  if $check; then
    say "$name: already running, left alone"
    return 0
  fi
  for try in $(seq 1 $TRIES); do
    setsid nohup bash -lc "$env && exec $launch" > "$log" 2>&1 < /dev/null &
    say "$name: started (try $try), pid $!"
    sleep $STAY_S
    if $check; then
      say "$name: up"
      return 0
    fi
    say "$name: not up after ${STAY_S} s; last lines of $log:"
    tail -5 "$log"
  done
  say "$name: gave up after $TRIES tries"
  return 1
}

sleep "$BOOT_DELAY_S"
# The PC fallback runs this script via bash -s without arguments. Keep homing
# ahead of rosbridge so the demo can't start while the arm is moving.
if [[ ${1:-} == --boot-home ]] && ! bridge_up; then
  home_script="$(dirname "$0")/boot_home.py"
  say "HOME: checking the controller before starting rosbridge"
  timeout 25s bash -c "$CAMERA_ENV"' && exec python3 "$1" --execute' _ "$home_script" ||
    say "HOME: skipped or failed; continuing with the demo services"
fi
start rosbridge "$BRIDGE_ENV" "$BRIDGE_LAUNCH" /tmp/rosmaster_rosbridge.log bridge_up
bridge=$?
start camera "$CAMERA_ENV" "$CAMERA_LAUNCH $CAMERA_ARGS" /tmp/rosmaster_camera.log camera_up
camera=$?
exit $((bridge | camera))
