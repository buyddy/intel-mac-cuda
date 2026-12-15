#!/bin/sh
# Build a redistributable driver kit on macOS using Command Line Tools.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
version=$(cat "$repo/VERSION")
case "$version" in
  ''|*[!0-9.]*) echo 'VERSION must be a numeric release version.' >&2; exit 1 ;;
esac
name=intel-mac-cuda-driver-v$version
work=$(mktemp -d "${TMPDIR:-/tmp}/imc-driver.XXXXXX")
archive=
trap 'rm -rf "$work"; if [ -n "$archive" ]; then rm -f "$archive"; fi' EXIT
trap 'exit 1' HUP INT TERM
kit=$work/intel-mac-cuda-driver
cd "$repo"

# Keep the kext builder's local build/ output isolated from developer builds.
mkdir -p "$work/kext"
cp driver/kext/build.sh driver/kext/TinyGPUCompat.cpp driver/kext/kmod_info.c driver/kext/Info.plist "$work/kext/"
sh "$work/kext/build.sh"
BUILD="$work" sh driver/fw-server/build.sh

mkdir -p "$kit/firmware-server/bin" "$kit/firmware-server/launchd" "$kit/SwiftBar" \
  "$kit/macuda/tools"
install -m 755 tools/tinygpu-smi "$kit/"
mkdir -p "$kit/tinygpu_smi"
install -m 644 tools/tinygpu_smi/*.py "$kit/tinygpu_smi/"
install -m 755 tools/Swiftbar/nv.5s.sh "$kit/SwiftBar/"
cp -R "$work/kext/build/TinyGPUCompat.kext" "$kit/"
cp "$work/fw-server/tinygpu-fw-server" "$kit/firmware-server/bin/"
cp tools/install.sh tools/uninstall.sh "$kit/"
cp launchd/com.intel-mac-cuda.fw-server.plist "$kit/firmware-server/launchd/"
sed 's|](build-llama-cpp.md)|](macuda/BUILD.md)|g' docs/kext-install.md > "$kit/README.md"
cp docs/build-llama-cpp.md "$kit/macuda/BUILD.md"
cp LICENSE "$kit/firmware-server/"
cp vendor/macuda/LICENSE "$kit/firmware-server/LICENSE.macuda"
cp vendor/macuda/LICENSE.tinygrad "$kit/firmware-server/"
cp LICENSE "$kit/macuda/LICENSE.intel-mac-cuda"
cp tools/build_macuda_x86_64.sh tools/build_engine_dl.sh \
  tools/macuda_paths.sh tools/fetch_firmware.sh "$kit/macuda/tools/"
# The downstream macuda build uses this header to talk to the prebuilt server.
cp driver/fw-server/fw_proto.h "$kit/macuda/"

# Keep the fork, its compatibility headers, and the project's kernels. Exclude
# downloaded NVIDIA dependencies and generated build products.
rsync -a --exclude '.git' --exclude '.DS_Store' --exclude '/llama.cpp' --exclude '/stable-diffusion.cpp' \
  --exclude '/cuda-shim/cuda-13' --exclude '/cuda-shim/libtinynv/third_party' \
  --exclude '/cuda-shim/libtinynv/test' --exclude '/cuda-shim/libtinynv/build' \
  --include '/cuda-shim/spike/tinycudart_compat.h' --exclude '/cuda-shim/spike/*' --exclude '/patches' \
  --include '/cuda-shim/libtinynv/tools/fetch_*.sh' --include '/cuda-shim/libtinynv/tools/SHA256SUMS' \
  --include '/cuda-shim/libtinynv/tools/tinynv_smi.c' --exclude '/cuda-shim/libtinynv/tools/*' \
  --include '/cuda-shim/test/cublas_contract.c' --include '/cuda-shim/test/link_smoke.c' \
  --include '/cuda-shim/test/splitk_dispatch.c' --include '/cuda-shim/test/splitk_card.c' \
  --include '/cuda-shim/test/vmm_card.c' --include '/cuda-shim/test/mapped_sync_card.c' --exclude '/cuda-shim/test/*' \
  --include '/cuda-shim/build/*.sh' --include '/cuda-shim/build/tinycc' \
  --include '/cuda-shim/build/mc-defaults.c' --exclude '/cuda-shim/build/*' \
  --exclude '*.o' --exclude '*.a' --exclude '*.so' --exclude '*.dylib' --exclude '*.dSYM' \
  --exclude '*.fatbin' --exclude '*.cu.cpp' --exclude '__pycache__' --exclude '*.pyc' \
  vendor/macuda/ "$kit/macuda/"
sed -i '' -e 's|../../driver/fw-server/fw_proto.h|fw_proto.h|g' \
  -e 's|../../docs/build-llama-cpp.md|BUILD.md|g' "$kit/macuda/README.md"

mkdir -p dist
archive=$(mktemp "dist/$name.XXXXXX")
# ditto preserves the enclosing directory and executable modes for Finder users.
ditto -c -k --norsrc --keepParent "$kit" "$archive"
chmod 644 "$archive"
mv -f "$archive" "dist/$name.zip"
archive=
echo "Built $repo/dist/$name.zip"
