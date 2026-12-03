#!/bin/bash
# RTX 3090 monitor for SwiftBar - reads TinyGPU-* values published by tinygpu-fw-server (kext >= 1.3.0)

RAW=$(ioreg -l -w0 -r -c TinyGPUCompat | grep -o '"TinyGPU-[A-Za-z]*" = [^,}]*')

get() { echo "$RAW" | grep -m1 "\"TinyGPU-$1\" = " | sed 's/^[^=]*= //; s/^"//; s/"$//'; }

if [ -z "$RAW" ]; then
  echo "NV card off | color=gray font=Menlo sfimage=cpu"
  echo "---"
  echo "fw-server not running | font=Menlo"
  echo "(start a model in ToshLLM, or run llama-server-cuda) | font=Menlo size=11"
  echo "---"
  echo "Refresh | refresh=true"
  exit 0
fi

TEMP=$(get GPUTempC)
PW=$(get PowerMilliWatts);       POWER=$(( ${PW:-0} / 1000 ))
PL=$(get PowerLimitMilliWatts);  LIMIT=$(( ${PL:-0} / 1000 ))
MODE=$(get PowerMode)
UTIL=$(get GPUUtilPct)
MUTIL=$(get MemUtilPct)
CORE=$(get GraphicsClockMHz)
MEM=$(get MemoryClockMHz)
VUSED=$(get VRAMUsedMiB)
VFREE=$(get VRAMFreeMiB)
VTOTAL=$(get VRAMTotalMiB)
NAME=$(get GPUName)
FW=$(get FirmwareVersion)
STATE=$(get State)
CLIENT=$(get ClientConnected)
BOOTS=$(get BootCount)
RESETS=$(get ResetCount)

COLOR="green"
[ "${TEMP:-0}" -gt 50 ] && COLOR="orange"
[ "${TEMP:-0}" -gt 75 ] && COLOR="red"

echo "${TEMP}°C \\n ${POWER}W | color=$COLOR size=7 font=Helvetica sfimage=cpu valign=-3"
echo "---"
echo "${NAME} | font=Menlo size=12"
echo "---"
echo "Temperature: ${TEMP}°C | font=Menlo"
echo "Power draw: ${POWER} W (limit ${LIMIT} W) | font=Menlo"
echo "Power mode: ${MODE} | font=Menlo"
echo "GPU activity: ${UTIL}%  memory: ${MUTIL}% | font=Menlo"
echo "Core clock: ${CORE} MHz | font=Menlo"
echo "Memory clock: ${MEM} MHz | font=Menlo"
echo "VRAM used: ${VUSED} MB | font=Menlo"
echo "VRAM free: ${VFREE} MB of ${VTOTAL} MB | font=Menlo"
echo "---"
echo "State: ${STATE}  client connected: ${CLIENT} | font=Menlo size=11"
echo "Firmware ${FW}  boots ${BOOTS}  resets ${RESETS} | font=Menlo size=11"
echo "---"
echo "Refresh | refresh=true"