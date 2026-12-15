#!/bin/sh
# Build into a private directory. Never launch the driver or contact a GPU.
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT
BUILD="$tmp" sh driver/fw-server/build.sh
nv=vendor/macuda/cuda-shim/libtinynv
fw="$tmp/fw-server"
clang -std=c11 -arch x86_64 -Wall -Wextra -Werror -Wno-unused-parameter \
  -Idriver/fw-server -I"$nv/src" -I"$nv/include" -Ivendor/macuda/cuda-shim/include \
  tools/test_smi_clients.c "$fw/obj/fw_status.o" "$fw/obj/plat_iokit.o" \
  "$fw/obj/ioreg_pub.o" "$fw/libfw_core.a" -framework IOKit -framework CoreFoundation \
  -o "$tmp/test_smi_clients"
"$tmp/test_smi_clients"
