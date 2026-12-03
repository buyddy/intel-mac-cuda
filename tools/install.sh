#!/bin/sh
# install.sh: install tinygpu-fw-server and its GeForce RTX firmware, and register the fw-server LaunchAgent
# (run as normal user, NOT with sudo).
# Usage: sh tools/install.sh [path-to-binaries-dir]
# TINYNV_FW_DIR overrides the local source directory for firmware files.
set -eu

if [ "$(id -u)" -eq 0 ]; then
  echo "install.sh: run as your normal user, not with sudo (sudo is used for the system-wide binary and firmware)" >&2
  exit 1
fi

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -d "$script_dir/firmware-server/launchd" ]; then
  REPO=$script_dir
  guide="$REPO/README.md"
  launchd_dir="$REPO/firmware-server/launchd"
  firmware_fetch="$REPO/macuda/tools/fetch_firmware.sh"
else
  REPO=$(dirname "$script_dir")
  guide="$REPO/docs/kext-install.md"
  launchd_dir="$REPO/launchd"
  firmware_fetch="$REPO/tools/fetch_firmware.sh"
fi

# A matched, active IOService exists only after this driver has loaded and
# attached. Reading the registry leaves a running firmware session alone.
if ! registry=$(ioreg -r -c TinyGPUCompat -d 1 -w0); then
  echo "install.sh: could not inspect the I/O Registry. Verify the kext using $guide and retry." >&2
  exit 1
fi
if ! printf '%s\n' "$registry" | grep -Eq '<class TinyGPUCompat, [^>]*, matched, active,'; then
  echo "Install TinyGPUCompat.kext first. The driver must be loaded and attached to a supported GeForce RTX GPU." >&2
  echo "Follow the kext steps in $guide, reboot, then run this installer again." >&2
  exit 1
fi
echo "TinyGPUCompat is loaded and attached. Continuing with firmware installation."
BUILD=${BUILD:-$HOME/Library/Developer/intel-mac-cuda-build}
BIN_SRC=${1:-$BUILD/servers}
if [ "$#" -eq 0 ] && [ -x "$REPO/firmware-server/bin/tinygpu-fw-server" ]; then
  BIN_SRC=$REPO/firmware-server/bin
fi
FW_DEST=/usr/local/share/tinygpu-fw/firmware
LAUNCH_AGENTS_DIR="$HOME/Library/LaunchAgents"
LOG_DIR="$HOME/Library/Logs/intel-mac-cuda"
BROKER_LABEL="com.intel-mac-cuda.gpu-broker"
FW_LABEL="com.intel-mac-cuda.fw-server"
BROKER_PLIST="$LAUNCH_AGENTS_DIR/$BROKER_LABEL.plist"
FW_PLIST="$LAUNCH_AGENTS_DIR/$FW_LABEL.plist"
UID_NUM=$(id -u)

if [ ! -x "$BIN_SRC/tinygpu-fw-server" ]; then
  echo "install.sh: missing executable $BIN_SRC/tinygpu-fw-server. Extract the complete driver ZIP or build the server with sh driver/fw-server/build.sh and pass its output directory as the first argument." >&2
  exit 1
fi
if [ ! -f "$launchd_dir/$FW_LABEL.plist" ]; then
  echo "install.sh: missing $launchd_dir/$FW_LABEL.plist" >&2
  exit 1
fi

# Stage and verify the entire set before asking for sudo or stopping a live service.
FW_STAGE=$(mktemp -d "${TMPDIR:-/tmp}/tinygpu-firmware.XXXXXX")
trap 'rm -rf "$FW_STAGE"' EXIT
trap 'exit 1' HUP INT TERM
if [ -n "${TINYNV_FW_DIR:-}" ]; then
  set -- --offline "$TINYNV_FW_DIR"
else
  set -- "$FW_DEST" "$BUILD/firmware" \
    "$BUILD/macuda/cuda-shim/libtinynv/third_party/firmware" \
    "$REPO/vendor/macuda/cuda-shim/libtinynv/third_party/firmware" \
    "$REPO/third_party/macuda/cuda-shim/libtinynv/third_party/firmware"
fi
sh "$firmware_fetch" --all "$FW_STAGE" "$@"

stop_procs() {
  pat=$1
  timeout_s=$2
  pids=$(pgrep -f "$pat" 2>/dev/null || true)
  filtered=""
  for p in $pids; do
    [ "$p" = "$$" ] && continue
    filtered="$filtered $p"
  done
  [ -z "$filtered" ] && return 0

  echo "Stopping running $pat (SIGINT to PIDs:$filtered)..."
  for p in $filtered; do
    kill -INT "$p" 2>/dev/null || true
  done

  max_ticks=$((timeout_s * 5))
  i=0
  while [ "$i" -lt "$max_ticks" ]; do
    alive=0
    for p in $filtered; do
      if kill -0 "$p" 2>/dev/null; then
        alive=1
        break
      fi
    done
    [ "$alive" -eq 0 ] && return 0
    sleep 0.2
    i=$((i + 1))
  done

  # A process started in the background by a non-interactive shell has SIGINT
  # ignored, so fall back to SIGTERM before giving up.
  echo "No exit after SIGINT; sending SIGTERM to PIDs:$filtered"
  for p in $filtered; do
    kill -TERM "$p" 2>/dev/null || true
  done
  i=0
  while [ "$i" -lt 25 ]; do
    alive=0
    for p in $filtered; do
      if kill -0 "$p" 2>/dev/null; then alive=1; break; fi
    done
    [ "$alive" -eq 0 ] && return 0
    sleep 0.2
    i=$((i + 1))
  done
  echo "install.sh: $pat did not exit within ${timeout_s}s + 5s after SIGTERM (PIDs:$filtered)" >&2
  return 1
}

# Confirm sudo is available before stopping the running service.
sudo -v

# Stop any running fw-server cleanly (wait up to 30s on SIGINT, then SIGTERM fallback) before replacing binaries.
launchctl bootout "gui/$UID_NUM/$FW_LABEL" 2>/dev/null || true
stop_procs "tinygpu-fw-server" 30

# Migrate away from older two-server installs: unload/remove the old gpu-broker agent and stop any tinygpu-compat-server.
launchctl bootout "gui/$UID_NUM/$BROKER_LABEL" 2>/dev/null || true
rm -f "$BROKER_PLIST"
stop_procs "tinygpu-compat-server" 10

echo "Installing tinygpu-fw-server and firmware into /usr/local..."
sudo mkdir -p /usr/local/bin
for chip in ga102 ad102 gb202; do
  relative=nvidia/$chip/gsp
  sudo mkdir -p "$FW_DEST/$relative"
  sudo install -m 644 "$FW_STAGE/$relative/"*.bin "$FW_DEST/$relative/"
done
sudo rm -f /usr/local/bin/tinygpu-compat-server /usr/local/bin/tinygpu-fw-status /usr/local/bin/tinygpu-launch
sudo install -m 755 "$BIN_SRC/tinygpu-fw-server" /usr/local/bin/

mkdir -p "$LAUNCH_AGENTS_DIR" "$LOG_DIR"
sed "s|__HOME__|$HOME|g" "$launchd_dir/$FW_LABEL.plist" > "$FW_PLIST"
chmod 644 "$FW_PLIST"

launchctl bootstrap "gui/$UID_NUM" "$FW_PLIST"

echo ""
echo "Installed tinygpu-fw-server to /usr/local/bin, copied Ampere, Ada, and Blackwell firmware to $FW_DEST, and loaded LaunchAgent."
echo "Check status with:"
echo "  tinygpu-fw-server --status"
echo "  launchctl print gui/$UID_NUM/$FW_LABEL | grep state"
echo "Log:"
echo "  $LOG_DIR/fw-server.log"
