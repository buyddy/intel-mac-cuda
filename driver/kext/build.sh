#!/bin/sh
# Builds TinyGPUCompat.kext with the Command Line Tools. Installs nothing.
set -e
cd "$(dirname "$0")"
SDK="$(xcrun --show-sdk-path)"
rm -rf build && mkdir -p build/TinyGPUCompat.kext/Contents/MacOS
cp Info.plist build/TinyGPUCompat.kext/Contents/Info.plist
clang++ -arch x86_64 -mmacosx-version-min=10.15 -mkernel -fapple-kext -fno-rtti -fno-exceptions -O2 -nostdlib \
  -Wall -Wno-inconsistent-missing-override -DKERNEL \
  -I"$SDK/System/Library/Frameworks/Kernel.framework/Headers" -isysroot "$SDK" \
  -x c++ TinyGPUCompat.cpp -x c kmod_info.c \
  -Wl,-kext -lkmodc++ -lkmod -lcc_kext \
  -o build/TinyGPUCompat.kext/Contents/MacOS/TinyGPUCompat
plutil -lint build/TinyGPUCompat.kext/Contents/Info.plist
nm -m build/TinyGPUCompat.kext/Contents/MacOS/TinyGPUCompat | grep -E "kmod_info|gMetaClass|undefined" | head -40
echo "built: $(pwd)/build/TinyGPUCompat.kext"
