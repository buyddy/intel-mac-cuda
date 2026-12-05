# Build llama.cpp or whisper.cpp with CUDA on Intel macOS

From the extracted driver kit, enter the `macuda/` folder and run the commands there. From a Git checkout, run them from the checkout root. Both builds use the Intel macuda fork to link their ggml CUDA backend to the installed `tinygpu-fw-server`.

For a prebuilt llama.cpp engine that works with this driver, see [llama-mc on GitHub](https://github.com/buyddy/llama-mc).

## Requirements

- An Intel Mac or Hackintosh and an NVIDIA GPU supported by the driver. Build setup can run before installing the driver. To use the result, complete the [driver installation](../README.md) and confirm that `/usr/local/bin/tinygpu-fw-server status` sees the GPU.
- Apple Command Line Tools (`xcode-select --install`), Git, and CMake on your `PATH`.
- The Intel macOS LLVM **20.1.7** toolchain with `bin/clang`, `bin/llvm-ar`, and `lib/libLLVMDemangle.a`. Set `LLVM_PREFIX` to its installation directory.
- Docker Desktop running on the Intel Mac and internet access for the first build. The scripts use `nvidia/cuda:13.0.3-devel-ubuntu24.04` for Linux `nvcc` and extract the matching CUDA Toolkit headers. The container compiles device code. The Mac runs the finished engine through the installed driver.

In the release kit, `macuda/` contains the compatibility headers under `cuda-shim/`, the CUDA runtime and cuBLAS shims, and the shared protocol header `fw_proto.h`. The scripts stage that header automatically and fetch the pinned NVIDIA Open GPU Kernel Modules and CUDA Toolkit headers. The installer handles GPU firmware before you build either app.

## Build the CUDA engine

Choose the target for your GPU:

| GPU | Build target |
| --- | --- |
| GeForce RTX 30 (Ampere) | `sm_86` |
| GeForce RTX 40 (Ada) | `sm_89` |
| GeForce RTX 50 (Blackwell) | `sm_120a` |

The verified hardware setup used an RTX 3090. Each engine build targets one GPU architecture.

```sh
export LLVM_PREFIX="/absolute/path/to/llvm-20.1.7-macos-x64"
export BUILD="$HOME/Library/Developer/intel-mac-cuda-build"
export CONTAINER_RUNTIME=docker
export JOBS=4
gpu_arch=sm_86

sh tools/build_macuda_x86_64.sh --prepare-only "$gpu_arch"
sh tools/build_engine_dl.sh b1b770d90 "$gpu_arch"
```

Replace the LLVM path and set `gpu_arch` from the table. Keep `BUILD` free of spaces. Reduce `JOBS` if the container runs out of memory. The scripts prepare the compiler libraries, check out llama.cpp at `b1b770d90`, then build `libggml-cuda.so` against that checkout's ggml headers. The plugin links the bundled macuda shims and ships alongside its matching ggml dylibs.

## Verify the build

```sh
/usr/local/bin/tinygpu-fw-server status
TINYNV_FW_SERVER=1 TINYNV_SOCKET=/tmp/tinygpu-fw.sock \
  "$BUILD/engine/llama-server" --list-devices
```

Expect `CUDA0` in the device list. If you configured a custom firmware socket, use that path in `TINYNV_SOCKET`. To try a model you already downloaded:

```sh
TINYNV_FW_SERVER=1 TINYNV_SOCKET=/tmp/tinygpu-fw.sock \
  "$BUILD/engine/llama-cli" -m /path/to/model.gguf --device CUDA0 -ngl 99 -p "Hello" -n 32
```

Keep the files in `$BUILD/engine` together if you move the engine.

## Build whisper.cpp

Set the same environment and run the `--prepare-only` command above, then build Whisper against its own ggml headers:

```sh
sh tools/build_engine_dl.sh --whisper v1.9.5 "$gpu_arch"

TINYNV_FW_SERVER=1 TINYNV_SOCKET=/tmp/tinygpu-fw.sock \
  "$BUILD/engine-whisper/whisper-cli" -m /path/to/ggml-base.en.bin -f /path/to/audio.wav
```

The output directory contains `whisper-cli`, `whisper-server`, and their matching backend libraries. Check the startup log for the CUDA device. Keep this engine with its own ggml libraries.
