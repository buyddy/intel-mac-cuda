#!/bin/sh
# Build llama.cpp or whisper.cpp with a dynamic CUDA backend for an Intel Mac:
#   - llama.cpp at a chosen commit, shared libraries, GGML_BACKEND_DL=ON (CPU variants load as libggml-cpu-*.so)
#   - ggml-cuda compiled through macuda (nvcc in Docker for device code, LLVM clang for host code)
#   - libggml-cuda.so = ggml-cuda + macuda's cudart/cublas shims + libtinynv, loaded by ggml_backend_load_all()
# Result: $BUILD/engine/{llama-server,llama-bench,llama-cli,libggml-*.dylib,libggml-*.so}, self-contained (@executable_path).
#
# Usage: sh tools/build_engine_dl.sh [llama.cpp commit] [sm_86|sm_89|sm_120a]
#        sh tools/build_engine_dl.sh --whisper [whisper.cpp ref] [sm_86|sm_89|sm_120a]
#   default llama.cpp commit b1b770d90 (build 12359), default arch sm_86.
# Prerequisite: sh tools/build_macuda_x86_64.sh has run once (it fetches deps, builds the shim and native Demangle).
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
. "$REPO/tools/macuda_paths.sh"
if [ "${1:-}" = --whisper ]; then
  shift
  project=whisper.cpp
  engine=engine-whisper
  COMMIT=${1:-v1.9.5}
  targets="whisper-cli whisper-server"
  set -- "${2:-sm_86}" -DWHISPER_BUILD_EXAMPLES=ON -DWHISPER_BUILD_SERVER=ON -DWHISPER_BUILD_TESTS=OFF
else
  project=llama.cpp
  engine=engine
  COMMIT=${1:-b1b770d90}
  targets="llama-server llama-bench llama-cli"
  set -- "${2:-sm_86}" -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF
fi
ARCH=$1
shift
BUILD=${BUILD:-$HOME/Library/Developer/intel-mac-cuda-build}
T="$BUILD/$engine-src/macuda"
export LLVM_PREFIX="$BUILD/llvm" ARCH JOBS=${JOBS:-8}
export PATH="$REPO/.toolchain/cmake/CMake.app/Contents/bin:/Applications/Docker.app/Contents/Resources/bin:$PATH"

# 1) a macuda tree (with its fetched deps) whose llama.cpp is checked out at $COMMIT
mkdir -p "$T"
rsync -a --exclude .git --exclude llama.cpp --exclude 'cuda-shim/build/obj-*' --exclude 'cuda-shim/build/logs-*' \
      --exclude 'cuda-shim/build/bin*' --exclude 'cuda-shim/build/libggml-cuda*' "$BUILD/macuda/" "$T/"
rsync -a "$MACUDA_SRC/cuda-shim/" "$T/cuda-shim/" --exclude build --exclude 'cuda-1*' --exclude libtinynv/third_party
cp "$FW_PROTO" "$T/cuda-shim/libtinynv/src/fw_proto.h"
L="$T/$project"
[ -d "$L/.git" ] || git clone -q "https://github.com/ggml-org/$project.git" "$L"
git -C "$L" cat-file -e "$COMMIT^{commit}" 2>/dev/null || git -C "$L" fetch -q origin "$COMMIT"
git -C "$L" checkout -q --detach "$COMMIT"

# 2) Build the application with shared libraries and dynamic backends.
cmake -S "$L" -B "$L/build-dl" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON \
      -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=ON \
      "$@" > "$BUILD/$engine-cmake.log"
cmake --build "$L/build-dl" -j"$JOBS" --target $targets > "$BUILD/$engine-build.log"

# 3) the shim (includes compat_newer.c for newer llama.cpp) and ggml-cuda compiled as a dynamic backend
( cd "$T/cuda-shim" && make -s BUILD="build/shim-$ARCH" CUBIN_ARCH="${ARCH%a}" )
TINYCC_GGML_MAC="$L/ggml" DEFS_EXTRA="-DGGML_BACKEND_DL -DGGML_BACKEND_SHARED -DGGML_BACKEND_BUILD -DGGML_SHARED" sh "$T/cuda-shim/build/build-ggml-cuda.sh"

# 4) link libggml-cuda.so
S="$T/cuda-shim/build/shim-$ARCH"; BIN="$L/build-dl/bin"; SDK=$(sh "$T/cuda-shim/build/sdk.sh")
/usr/bin/clang++ -isysroot "$SDK" -dynamiclib -install_name @rpath/libggml-cuda.so -o "$BIN/libggml-cuda.so" \
  -Wl,-force_load,"$T/cuda-shim/build/libggml-cuda.$ARCH.a" "$S/libtinycudart.a" "$S/libtinycublas.a" "$S/nv/libtinynv.a" \
  "$BUILD/native-demangle/libLLVMDemangle.a" -L"$BIN" -lggml-base -lc++

# 5) self-contained engine folder
E="$BUILD/$engine"; rm -rf "$E"; mkdir -p "$E"
for f in $targets; do cp -a "$BIN/$f" "$E/"; done
cp -a "$BIN"/*.dylib "$BIN"/*.so "$E/"
cd "$E"
for f in $targets; do install_name_tool -delete_rpath "$BIN" "$f" 2>/dev/null || true; install_name_tool -add_rpath @executable_path "$f"; done
for f in *.dylib *.so; do if otool -l "$f" | grep -q "path $BIN"; then install_name_tool -delete_rpath "$BIN" "$f"; install_name_tool -add_rpath @loader_path "$f"; fi; done
for f in $targets *.dylib *.so; do codesign -f -s - "$f" 2>/dev/null; done
echo "engine ready: $E"
