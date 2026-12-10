#!/bin/bash
# Check and repair the car's root filesystem in place, then reboot.
#
# Started by `python -m pc_client.handover.car_power fsck` on the PC, which
# copies this file to /dev/shm (RAM) and runs it as root through systemd-run
# with ROSMASTER_FSCK=yes and IgnoreOnIsolate=yes. Do not run it in a shell you
# need: it stops every service, SSH and the desktop included.
#
# The root filesystem cannot be repaired while it is mounted read-write, and
# this car's initrd always mounts it read-write and has no e2fsck. So:
#   1. stop what cron started at boot (rosbridge, the camera: cron's KillMode is
#      'process', so they would outlive cron), move the journal to RAM, make
#      emergency.service only wait (its root login prompt, once left, would
#      bring every service back), then isolate emergency.target: every service
#      stops; this unit survives.
#   2. switch off the swap file on the root filesystem.
#   3. remount / read-only, stopping only processes that still write to it or
#      hold deleted files on it (never this unit, never PID 1). If it stays
#      read-write nothing is checked: log why, reboot normally.
#   4. e2fsck -f -y the root device (allowed on a read-only root).
#   5. reboot at once, without ever remounting it read-write.
# Everything is logged to the EFI partition, a separate vfat filesystem, and
# flushed as it goes, kernel messages too:
#   /boot/efi/rosmaster-fsck.log, /boot/efi/rosmaster-fsck-kmsg.log
# Changes under /run (the emergency.service drop-in) are in RAM and gone at boot.
#
# 2026-12-10, first run: the boot services still wrote to /, and after a
# kill-everything (killall5 -9) the car rebooted before the log said more
# (reset reason MAINSWRST), nothing checked; hence steps 1 and 3 as above.

set -u
LOG=/boot/efi/rosmaster-fsck.log
KMSG=/boot/efi/rosmaster-fsck-kmsg.log
DROPIN=/run/systemd/system/emergency.service.d

if [ "$(id -u)" -ne 0 ] || [ "${ROSMASTER_FSCK:-}" != "yes" ]; then
  echo "Run through car_power.py fsck, not by hand." >&2
  exit 2
fi

# Our own output goes to RAM: once the journal is stopped, writing to it would fail.
exec >> /dev/shm/rosmaster-fsck.out 2>&1
trap '' HUP PIPE

ROOT_DEV=$(findmnt -n -o SOURCE /)
ROOT_NAME=$(basename "$ROOT_DEV")
MY_SID=$(ps -o sid= -p $$ | tr -d ' ')

for f in "$LOG" "$KMSG"; do [ -f "$f" ] && mv -f "$f" "$f.old"; done
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; sync "$LOG"; }

root_is_ro() { findmnt -n -o OPTIONS / | tr ',' '\n' | grep -qx ro; }

blockers() {   # PIDs that keep / from going read-only: files open for writing, deleted files
  {
    lsof -w -n -F pa / 2>/dev/null | awk '/^p/ {pid = substr($0, 2)} /^a[wu]/ {print pid}'
    lsof -w -n -F p +aL1 / 2>/dev/null | sed -n 's/^p//p'
  } | sort -u
}

stop_blockers() {   # $1: signal; never PID 1, never this unit's session
  local pid sid
  for pid in $(blockers); do
    [ "$pid" = 1 ] && continue
    sid=$(ps -o sid= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -z "$sid" ] || [ "$sid" = "$MY_SID" ] && continue
    say "kill -$1 $pid $(cat /proc/$pid/comm 2>/dev/null) ($(ls -l /proc/$pid/fd 2>/dev/null | awk '$NF ~ /^\// {print $NF}' | head -3 | tr '\n' ' '))"
    kill -"$1" "$pid" 2>/dev/null
  done
}

finish() {   # $1: 'force' once e2fsck has run on the read-only root
  say "rebooting ($1)"
  sync
  mount -o remount,ro /boot/efi 2>/dev/null
  if [ "$1" = force ]; then
    systemctl reboot -ff
  else
    systemctl reboot
  fi
  sleep 30
  echo b > /proc/sysrq-trigger
}

# Kernel messages to the EFI partition; both logs flushed every 2 s.
dmesg -w > "$KMSG" 2>&1 &
( while sleep 2; do sync "$KMSG" "$LOG" 2>/dev/null; done ) &

say "start: root $ROOT_DEV, kernel error count $(cat /sys/fs/ext4/$ROOT_NAME/errors_count 2>/dev/null), up $(cut -d' ' -f1 /proc/uptime) s"
df -h / | tee -a "$LOG"

say "stopping what cron started at boot"
systemctl kill --kill-who=all --signal=SIGTERM cron.service 2>&1 | tee -a "$LOG"
sleep 3
systemctl kill --kill-who=all --signal=SIGKILL cron.service 2>/dev/null

# The journal's sockets survive the isolate and can start it again; once it has
# let go of /var it keeps to /run (RAM), so it cannot block the remount.
say "journal: move to RAM (relinquish /var)"
journalctl --relinquish-var 2>&1 | tee -a "$LOG"

say "emergency.service: wait only, no login prompt (drop-in in $DROPIN, RAM)"
mkdir -p "$DROPIN"
cat > "$DROPIN/rosmaster-fsck.conf" <<'EOF'
[Service]
ExecStartPre=
ExecStart=
ExecStart=/bin/sleep infinity
StandardInput=null
StandardOutput=null
StandardError=null
EOF
systemctl daemon-reload 2>&1 | tee -a "$LOG"

sync
say "stopping every service (isolate emergency.target)"
timeout 180 systemctl isolate emergency.target
say "isolate finished with status $?; still running:"
systemctl list-units --type=service,scope --state=active --no-legend --plain 2>&1 \
  | awk '{print $1}' | tr '\n' ' ' | tee -a "$LOG"
echo | tee -a "$LOG"
ps -eo pid=,ppid=,sid=,comm= | awk '$1 != 2 && $2 != 2' | tr -s ' ' | tr '\n' ';' | tee -a "$LOG"
echo | tee -a "$LOG"

for swap in $(awk '$2 == "file" {print $1}' /proc/swaps); do
  say "swapoff $swap"
  swapoff "$swap" 2>&1 | tee -a "$LOG"
done

sync
for attempt in 1 2 3 4 5 6; do
  if mount -o remount,ro / 2>&1 | tee -a "$LOG" && root_is_ro; then
    break
  fi
  say "remount read-only failed (attempt $attempt)"
  if [ "$attempt" -le 2 ]; then stop_blockers TERM; else stop_blockers KILL; fi
  sleep 3
  sync
done

if ! root_is_ro; then
  say "root is still read-write: NOT checked."
  finish normal
  exit 1
fi

say "root is read-only; e2fsck -f -y $ROOT_DEV"
e2fsck -f -y "$ROOT_DEV" 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
say "e2fsck exit $status (0 clean, 1 errors fixed, 2 fixed and reboot needed, 4 or more: errors left)"
finish force
