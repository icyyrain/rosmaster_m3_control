#!/bin/bash
# Start the demo's rosbridge and camera at every boot, from the jetson user's
# crontab (no sudo, nothing of the factory's is changed):
#   bash install.sh            services only (also turns boot homing off)
#   bash install.sh --with-home   move the real arm once at the next and later boots
#   bash install.sh --remove   take it out
# The entry runs rosmaster_demo_services.sh next to this file, 20 s after boot.
set -e
DIR=$(cd "$(dirname "$0")" && pwd)
SCRIPT="$DIR/rosmaster_demo_services.sh"
TAG='# rosmaster-demo-autostart'
case "$*" in
  "") option="" ;;
  --with-home)
    test -r "$DIR/boot_home.py" || { echo "Missing $DIR/boot_home.py" >&2; exit 1; }
    option=" --boot-home" ;;
  --remove) option="" ;;
  *) echo "Usage: bash install.sh [--with-home|--remove]" >&2; exit 2 ;;
esac
if ! current=$(LC_ALL=C crontab -l 2>&1); then
  [[ "$current" == "no crontab for "* ]] || { echo "$current" >&2; exit 1; }
  current=""
fi
others=$(printf '%s\n' "$current" | grep -vF "$TAG" || true)
if [ "$1" = "--remove" ]; then
  printf '%s\n' "$others" | sed '/^$/d' | crontab -
  echo "Removed the boot entry."
  exit 0
fi
chmod +x "$SCRIPT"
{ printf '%s\n' "$others" | sed '/^$/d'
  echo "@reboot BOOT_DELAY_S=20 $SCRIPT$option >> /tmp/rosmaster_autostart.log 2>&1 $TAG"; } | crontab -
echo "Boot entry:"
crontab -l | grep -F "$TAG"
