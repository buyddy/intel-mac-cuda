#!/bin/sh
# Build macuda (libtinynv + CUDA shims) and llama.cpp's CUDA backend for an Intel Mac, then link the llama.cpp
# binaries (llama-server-null, llama-bench-null, ...).
#
# Usage: sh tools/build_macuda_x86_64.sh [--prepare-only] [sm_86|sm_89|sm_120a]
# --prepare-only fetches headers and prepares native Demangle for the dynamic engine builds.
#
# Needs: Command Line Tools, Docker Desktop running (nvcc runs in nvidia/cuda:13.0.3-devel-ubuntu24.04, amd64), and the
# LLVM 20.1.7 macOS-X64 (LLVM_PREFIX or .toolchain/llvm) and CMake.
# macuda's Makefiles can't handle spaces in paths, so the build happens in a space-free mirror ($BUILD below).
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
. "$REPO/tools/macuda_paths.sh"
prepare_only=false
if [ "${1:-}" = --prepare-only ]; then
  prepare_only=true
  shift
fi
ARCH=${1:-sm_86}
BUILD=${BUILD:-$HOME/Library/Developer/intel-mac-cuda-build}
LLVM_PREFIX=${LLVM_PREFIX:-$REPO/.toolchain/llvm}
case "$BUILD" in *" "*) echo "BUILD must not contain spaces: $BUILD" >&2; exit 1;; esac
if [ ! -x "$LLVM_PREFIX/bin/clang" ] || [ ! -r "$LLVM_PREFIX/lib/libLLVMDemangle.a" ]; then
  echo "Set LLVM_PREFIX to the Intel LLVM 20 toolchain (including libLLVMDemangle.a)." >&2
  exit 1
fi

mkdir -p "$BUILD"
rsync -a --exclude .git "$MACUDA_SRC/" "$BUILD/macuda/"
cp "$FW_PROTO" "$BUILD/macuda/cuda-shim/libtinynv/src/fw_proto.h"
if [ "$LLVM_PREFIX" != "$BUILD/llvm" ]; then
  ln -sfn "$LLVM_PREFIX" "$BUILD/llvm"
fi

# The official LLVM release ships libLLVMDemangle.a as LLVM 20 ThinLTO bitcode, which Apple's ld (older libLTO) can't
# read ("Invalid summary version 12"). Compile it to a native x86_64 archive once.
D="$BUILD/native-demangle"
if [ ! -f "$D/libLLVMDemangle.a" ]; then
  rm -rf "$D" && mkdir -p "$D/o" && ( cd "$D/o" && ar x "$BUILD/llvm/lib/libLLVMDemangle.a" &&
    for f in *.o; do "$BUILD/llvm/bin/clang" -c -O2 -x ir "$f" -o "n_$f" 2>/dev/null; done && ar rcs ../libLLVMDemangle.a n_*.o )
fi

export LLVM_PREFIX="$BUILD/llvm" ARCH LLAMA_OPENSSL=OFF LLAMA_BUILD_UI=OFF DEMANGLE_LIB="$D/libLLVMDemangle.a"
# Parallel jobs = logical CPUs (setup.sh uses it for cmake; build-ggml-cuda.sh defaults to 8 unless JOBS is exported).
# nvcc jobs run inside Docker Desktop's VM: give it ~1.5 GB of memory per job (Settings > Resources) or lower JOBS.
export JOBS=${JOBS:-$(sysctl -n hw.ncpu)}
export PATH="$REPO/.toolchain/cmake/CMake.app/Contents/bin:/Applications/Docker.app/Contents/Resources/bin:$PATH"
cd "$BUILD/macuda"
if "$prepare_only"; then
  sh setup.sh headers
  exit 0
fi
for step in deps llama shim cuda link; do
  echo "=== $step"
  sh setup.sh "$step"
done
echo "binaries: $BUILD/macuda/cuda-shim/build/bin-$ARCH"
