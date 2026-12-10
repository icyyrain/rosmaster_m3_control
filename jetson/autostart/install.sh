#!/bin/bash
# Start the demo's rosbridge and camera at every boot, from the jetson user's
# crontab (no sudo, nothing of the factory's is changed):
#   bash install.sh            add the entry (again: replaces it)
#   bash install.sh --remove   take it out
# The entry runs rosmaster_demo_services.sh next to this file, 20 s after boot.
set -e
DIR=$(cd "$(dirname "$0")" && pwd)
SCRIPT="$DIR/rosmaster_demo_services.sh"
TAG='# rosmaster-demo-autostart'
others=$(crontab -l 2>/dev/null | grep -vF "$TAG" || true)
if [ "$1" = "--remove" ]; then
  printf '%s\n' "$others" | sed '/^$/d' | crontab -
  echo "Removed the boot entry."
  exit 0
fi
chmod +x "$SCRIPT"
{ printf '%s\n' "$others" | sed '/^$/d'
  echo "@reboot BOOT_DELAY_S=20 $SCRIPT >> /tmp/rosmaster_autostart.log 2>&1 $TAG"; } | crontab -
echo "Boot entry:"
crontab -l | grep -F "$TAG"
