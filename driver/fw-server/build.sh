#!/bin/sh
# Build tinygpu-fw-server into ~/Library/Developer/intel-mac-cuda-build.
# Pass --with-tests in a development tree to also build the test tools.
set -eu

case "${1:-}" in
  ""|--with-tests) ;;
  *) echo "Usage: sh $0 [--with-tests]" >&2; exit 2 ;;
esac

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
NVDIR="vendor/macuda/cuda-shim/libtinynv"
BUILD=${BUILD:-$HOME/Library/Developer/intel-mac-cuda-build}
OUT="$BUILD/fw-server"
OBJ="$OUT/obj"

mkdir -p "$OBJ"
cd "$REPO"

SDK=""
if [ -x "vendor/macuda/cuda-shim/build/sdk.sh" ]; then
  SDK=$(sh "vendor/macuda/cuda-shim/build/sdk.sh" 2>/dev/null || true)
fi
if [ -z "$SDK" ]; then
  SDK=$(xcrun --show-sdk-path)
fi

# Keep the compiled default independent of the build tree. Use TINYNV_FW_DIR at runtime for uninstalled tests.
FW_DIR=/usr/local/share/tinygpu-fw/firmware

BUILD_ID="fw-server"
if command -v git >/dev/null 2>&1; then
  GSHA=$(git -C "$NVDIR" rev-parse --short HEAD 2>/dev/null || true)
  if [ -n "$GSHA" ]; then
    BUILD_ID="fw-server-$GSHA"
  fi
fi

CC=${CC:-clang}
CFLAGS="-std=c11 -O2 -g -arch x86_64 -Wall -Wextra -Werror -Wno-unused-parameter"

CORE_SRCS="
  driver/fw-server/fw_core.c
  driver/fw-server/fw_session.c
  $NVDIR/src/err.c
  $NVDIR/src/build_id.c
  $NVDIR/src/sha256.c
  $NVDIR/src/fw.c
  $NVDIR/src/vbios.c
  $NVDIR/src/dev.c
  $NVDIR/src/flcn.c
  $NVDIR/src/tlsf.c
  $NVDIR/src/pt.c
  $NVDIR/src/mmu.c
  $NVDIR/src/gsp.c
  $NVDIR/src/gpu.c
"

CORE_OBJS=""
for src in $CORE_SRCS; do
  name=$(basename "$src" .c)
  obj="$OBJ/${name}.o"
  if [ "$name" = "fw" ]; then
    $CC $CFLAGS -isysroot "$SDK" \
      -Idriver/fw-server -I"$NVDIR/src" -I"$NVDIR/include" -Ivendor/macuda/cuda-shim/include \
      "-DTINYNV_FW_DEFAULT_DIR=\"$FW_DIR\"" \
      -c "$src" -o "$obj"
  elif [ "$name" = "build_id" ]; then
    $CC $CFLAGS -isysroot "$SDK" \
      -Idriver/fw-server -I"$NVDIR/src" -I"$NVDIR/include" -Ivendor/macuda/cuda-shim/include \
      "-DTINYNV_BUILD_ID=\"$BUILD_ID\"" \
      -c "$src" -o "$obj"
  else
    $CC $CFLAGS -isysroot "$SDK" \
      -Idriver/fw-server -I"$NVDIR/src" -I"$NVDIR/include" -Ivendor/macuda/cuda-shim/include \
      -c "$src" -o "$obj"
  fi
  CORE_OBJS="$CORE_OBJS $obj"
done

rm -f "$OUT/libfw_core.a"
ar rcs "$OUT/libfw_core.a" $CORE_OBJS

$CC $CFLAGS -isysroot "$SDK" -Idriver/fw-server -c "driver/fw-server/plat_iokit.c" -o "$OBJ/plat_iokit.o"
$CC $CFLAGS -isysroot "$SDK" -Idriver/fw-server -I"$NVDIR/src" -I"$NVDIR/include" -Ivendor/macuda/cuda-shim/include -c "driver/fw-server/ioreg_pub.c" -o "$OBJ/ioreg_pub.o"
$CC $CFLAGS -isysroot "$SDK" -Idriver/fw-server -c "driver/fw-server/fw_status.c" -o "$OBJ/fw_status.o"
$CC $CFLAGS -isysroot "$SDK" \
  -Idriver/fw-server -I"$NVDIR/src" -I"$NVDIR/include" -Ivendor/macuda/cuda-shim/include \
  -c "driver/fw-server/fw_server.c" -o "$OBJ/fw_server.o"

$CC $CFLAGS -isysroot "$SDK" \
  "$OBJ/fw_server.o" "$OBJ/fw_status.o" "$OBJ/plat_iokit.o" "$OBJ/ioreg_pub.o" "$OUT/libfw_core.a" \
  -framework IOKit -framework CoreFoundation \
  -o "$OUT/tinygpu-fw-server"

ln -sfn "fw-server/tinygpu-fw-server" "$BUILD/tinygpu-fw-server"
if [ "${1:-}" != --with-tests ]; then
  echo "built: $OUT/tinygpu-fw-server (fw=$FW_DIR)"
  exit 0
fi

$CC $CFLAGS -isysroot "$SDK" -Idriver/fw-server -c "driver/fw-server/plat_sysfs.c" -o "$OBJ/plat_sysfs.o"
$CC $CFLAGS -isysroot "$SDK" -Idriver/fw-server -c "driver/fw-server/plat_stub.c" -o "$OBJ/plat_stub.o"
$CC $CFLAGS -isysroot "$SDK" -Idriver/fw-server -I"$NVDIR/src" -I"$NVDIR/include" -Ivendor/macuda/cuda-shim/include -c "driver/fw-server/ioreg_stub.c" -o "$OBJ/ioreg_stub.o"

$CC $CFLAGS -isysroot "$SDK" \
  -DFW_USE_STUB_PLAT \
  -Idriver/fw-server -I"$NVDIR/src" -I"$NVDIR/include" -Ivendor/macuda/cuda-shim/include \
  -c "driver/fw-server/fw_server.c" -o "$OBJ/fw_server_stub.o"

$CC $CFLAGS -isysroot "$SDK" \
  "$OBJ/fw_server_stub.o" "$OBJ/fw_status.o" "$OBJ/plat_stub.o" "$OBJ/plat_sysfs.o" "$OBJ/ioreg_stub.o" "$OUT/libfw_core.a" \
  -o "$OUT/tinygpu-fw-server-stub"

$CC $CFLAGS -isysroot "$SDK" \
  -Idriver/fw-server -I"$NVDIR/src" -I"$NVDIR/include" -Ivendor/macuda/cuda-shim/include \
  "driver/fw-server/test_portability.c" "$OBJ/plat_stub.o" "$OBJ/plat_sysfs.o" "$OUT/libfw_core.a" \
  -o "$OUT/test_portability"

$CC $CFLAGS -isysroot "$SDK" \
  -Idriver/fw-server \
  "driver/fw-server/fw_probe.c" \
  -o "$OUT/tinygpu-fw-probe"

$CC $CFLAGS -isysroot "$SDK" \
  -Idriver/fw-server -I"$NVDIR/src" -I"$NVDIR/include" -Ivendor/macuda/cuda-shim/include \
  -DFW_USE_STUB_PLAT -Dmain=fw_server_cli_main \
  -c "driver/fw-server/fw_server.c" -o "$OBJ/fw_server_test.o"

$CC $CFLAGS -isysroot "$SDK" \
  -Idriver/fw-server -I"$NVDIR/src" -I"$NVDIR/include" -Ivendor/macuda/cuda-shim/include \
  "driver/fw-server/test_fw_session.c" "$NVDIR/src/rm_client.c" "$OBJ/fw_server_test.o" "$OBJ/fw_status.o" \
  "$OBJ/plat_stub.o" "$OBJ/plat_sysfs.o" "$OBJ/ioreg_stub.o" "$OUT/libfw_core.a" \
  -o "$OUT/test_fw_session"

ln -sfn "fw-server/tinygpu-fw-probe" "$BUILD/tinygpu-fw-probe"
echo "built: $OUT/tinygpu-fw-server, $OUT/tinygpu-fw-server-stub, $OUT/test_portability, $OUT/tinygpu-fw-probe, $OUT/test_fw_session (fw=$FW_DIR)"
