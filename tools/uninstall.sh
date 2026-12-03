#!/bin/sh
# uninstall.sh: unload LaunchAgent (wait for clean firmware unload),
# remove plists, and remove the installed binaries and GeForce RTX firmware.
set -eu

if [ "$(id -u)" -eq 0 ]; then
  echo "uninstall.sh: run as your normal user, not with sudo (sudo is used for the system-wide binaries and firmware)" >&2
  exit 1
fi

LAUNCH_AGENTS_DIR="$HOME/Library/LaunchAgents"
BROKER_LABEL="com.intel-mac-cuda.gpu-broker"
FW_LABEL="com.intel-mac-cuda.fw-server"
FW_SHARE=/usr/local/share/tinygpu-fw
FW_DEST="$FW_SHARE/firmware/nvidia"
FW_VERSION=570.144
UID_NUM=$(id -u)

wait_procs_exit() {
  pat=$1
  timeout_s=$2
  max_ticks=$((timeout_s * 5))
  i=0
  while [ "$i" -lt "$max_ticks" ]; do
    pids=$(pgrep -f "$pat" 2>/dev/null || true)
    alive=0
    for p in $pids; do
      [ "$p" = "$$" ] && continue
      if kill -0 "$p" 2>/dev/null; then
        alive=1
        break
      fi
    done
    [ "$alive" -eq 0 ] && return 0
    sleep 0.2
    i=$((i + 1))
  done
  return 1
}

# Confirm sudo is available before stopping the running service.
sudo -v
launchctl bootout "gui/$UID_NUM/$FW_LABEL" 2>/dev/null || true
if ! wait_procs_exit "tinygpu-fw-server" 30; then
  echo "uninstall.sh: tinygpu-fw-server still running after 30s" >&2
  exit 1
fi

launchctl bootout "gui/$UID_NUM/$BROKER_LABEL" 2>/dev/null || true
wait_procs_exit "tinygpu-compat-server" 10 || true

rm -f "$LAUNCH_AGENTS_DIR/$FW_LABEL.plist" "$LAUNCH_AGENTS_DIR/$BROKER_LABEL.plist"

echo "Removing binaries and GeForce RTX firmware from /usr/local (sudo required)..."
sudo rm -f \
  /usr/local/bin/tinygpu-compat-server \
  /usr/local/bin/tinygpu-fw-server \
  /usr/local/bin/tinygpu-fw-status \
  /usr/local/bin/tinygpu-launch \
  "$FW_DEST/ga102/gsp/gsp-$FW_VERSION.bin" \
  "$FW_DEST/ga102/gsp/bootloader-$FW_VERSION.bin" \
  "$FW_DEST/ga102/gsp/booter_load-$FW_VERSION.bin" \
  "$FW_DEST/ga102/gsp/booter_unload-$FW_VERSION.bin" \
  "$FW_DEST/ad102/gsp/bootloader-$FW_VERSION.bin" \
  "$FW_DEST/ad102/gsp/booter_load-$FW_VERSION.bin" \
  "$FW_DEST/ad102/gsp/booter_unload-$FW_VERSION.bin" \
  "$FW_DEST/ad102/gsp/scrubber-$FW_VERSION.bin" \
  "$FW_DEST/gb202/gsp/bootloader-$FW_VERSION.bin" \
  "$FW_DEST/gb202/gsp/fmc-$FW_VERSION.bin"
for chip in ga102 ad102 gb202; do
  sudo rmdir "$FW_DEST/$chip/gsp" "$FW_DEST/$chip" 2>/dev/null || true
done
sudo rmdir "$FW_DEST" "$FW_SHARE/firmware" "$FW_SHARE" 2>/dev/null || true

echo "Uninstalled LaunchAgents, tinygpu binaries, and GeForce RTX firmware."
