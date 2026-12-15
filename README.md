# CUDA on Intel Mac

Run local AI on NVIDIA GeForce RTX GPUs in Intel Macs and Hackintoshes. The driver kit includes a prebuilt kernel extension, a user-space firmware server, and the Intel macuda fork for building llama.cpp for language models and whisper.cpp for transcription. Stable Diffusion image generation via stable-diffusion.cpp is an additional integration target. [Upstream macuda integration](https://github.com/Davinchy/macuda#image-generation)

**[Download the driver ZIP](https://github.com/buyddy/intel-mac-cuda/releases/download/v0.2.2/intel-mac-cuda-driver-v0.2.2.zip)** · [Installation guide](docs/kext-install.md) · [Build guide](docs/build-llama-cpp.md)

## What this project adds

| Feature | How it works |
| --- | --- |
| **Internal PCIe and eGPU configurations** | TinyGPUCompat attaches to supported NVIDIA PCI devices for compute. Use a separate GPU for macOS displays. Internal PCIe verified to work, eGPU should also work (to be tested). |
| **Sleep and power management** | The kext keeps the NVIDIA card out of the macOS display-driver path. System sleep and wake worked on the test Hackintosh. The firmware server manages idle clocks, sets the board power limit in watts, and supports `default`, `limit`, and `lock` power modes. |
| **Firmware in user space** | `tinygpu-fw-server` boots and shuts down the GPU firmware, manages memory and queues, and reclaims resources when a client exits. |
| **Live card stats** | Query temperature, power, clocks, utilization, and VRAM from the command line in text or JSON. The included SwiftBar script shows temperature and power in the menu bar. |
| **Multiple GPUs and concurrent jobs** | The server launches one worker per card, with independent CUDA device selection and four compute jobs per card by default. Set `--max-clients` up to eight per card. Four overlapping jobs were verified on the RTX 3090. One process can also drive several cards through `cudaSetDevice` and share mapped host memory between them; see [Several CUDA devices in one process](#several-cuda-devices-in-one-process). |
| **More than ggml engines** | Besides llama.cpp, whisper.cpp and stable-diffusion.cpp, the shim now runs two engines with their own CUDA code: PolyStrata and QEngine. See [Changes for PolyStrata and QEngine](#changes-for-polystrata-and-qengine). |
| **CUDA and Metal together** | A compatible llama.cpp engine can split one LLM across NVIDIA CUDA and AMD Metal devices in the same process. Verified with an RTX 3090 and Radeon RX Vega 64. |

The driver matches supported **GeForce RTX 30, 40, and 50 series** PCI IDs. The worker design allows mixed generations in one machine, with each application process using an engine built for its selected GPU. Simultaneous operation on multiple NVIDIA cards and mixed RTX generations still needs verification.

| GeForce family | CUDA build target |
| --- | --- |
| RTX 30 (Ampere) | `sm_86` |
| RTX 40 (Ada) | `sm_89` |
| RTX 50 (Blackwell) | `sm_120a` |

## CUDA and Metal on macOS

The device list from the same llama.cpp process shows the Radeon RX Vega 64 as `MTL0` and the RTX 3090 as `CUDA0`. A build with both backends can take `--device CUDA0,MTL0 --split-mode layer` to distribute a model across the two GPUs.

![Available devices on macOS: Radeon RX Vega 64 on Metal and RTX 3090 on CUDA](assets/llama-available-devices-macos.png)

## llama-mc engine

llama-mc v1.1.1 is built from the fork's `codex/llama-mc` branch, based on llama.cpp v1.1.0. The release adds Qwen4-35B-A3B GGUF support with optional vision and a separate MTP draft on Intel macOS. Install the driver kit first for NVIDIA CUDA, then install the separate `llama-X86-mac-metal-cuda-v1.1.1.zip` engine package. [Upstream Qwen4 support](https://github.com/ggml-org/llama.cpp/pull/33626)

## llama.cpp performance

On the internal **RTX 3090**, Qwen3.5-9B Q4_K_M reached about **3,680–3,720 tokens/s** in prompt processing (`pp512`) and **110–113 tokens/s** in generation (`tg128`) on macOS. These are single-card results. A matched Linux benchmark with the same card, model, and settings is still needed to quantify parity.

## Changes for PolyStrata and QEngine

The original macuda targets ggml engines: llama.cpp, whisper.cpp and stable-diffusion.cpp. Two engines with their own
CUDA kernels use parts of the CUDA runtime that ggml never touches, so this fork extends the shim (libtinycudart and
libtinynv) and the firmware server for them:

- **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** runs Qwen4-35B-A3B and Inkling 2 Mini with MTP and
  DFlash2 speculative decoding. Its macOS port is PolyStrata-mc.
- **[QEngine](https://github.com/bpx03/QEngine)** runs Qwen4-35B-A3B in INT4 with CUDA graphs, mapped host memory and
  DFlash2 drafting. Its macOS port is QEmac.

ggml engines are unaffected: llama.cpp still runs on the same card at the same speed with the current firmware server.

Measured on one internal RTX 3090 with its board power limit lowered to **300 W** (the card's default is 350 W), Qwen4-35B-A3B. The engines reach that cap while decoding, so speed is likely lower than on an uncapped card. Host RAM and the rest of the machine also differ from other test systems, so compare these figures only with each other:

| Engine | Decode | Context with every expert in VRAM |
| --- | --- | --- |
| llama.cpp (llama-mc), IQ4_NL | 85 tokens/s at 8K, 60 at 110K | 150K |
| PolyStrata-mc, IQ4_NL, DFlash2 drafting | 184-189 tokens/s; MTP 157 at 8K, 141 at 110K | 168K with Q8 KV cache |
| QEmac, INT4, no drafting | 181 tokens/s | 308K |
| QEmac, INT4, DFlash2 drafting | 370 tokens/s on code, 3.4 tokens per step | 215K |

### What PolyStrata needed

- **Device and host pointers told apart.** `cudaMalloc` ranges are tracked, so copies and `cudaMemcpyDefault` know which
  side is which. Before, any pointer outside the pinned pool was taken for device memory, and a copy aimed at pageable
  host memory faulted the card's MMU.
- **Bad copies refused instead of faulting.** A copy or memset whose device side is host memory, or runs past the end
  of its allocation, is refused with the caller's stack. `TINYCUDART_CHECK_PTRS=1` also reports kernel arguments that
  point into host memory.
- **More of the runtime API.** `__cudaRegisterVar` records device variables. `cudaLaunchKernel`, `cudaStreamQuery`
  and `cudaEventQuery` are real functions. `cublasSetStream` and `cublasGetStream` accept the default stream handles.
- **Live free memory.** `cudaMemGetInfo` asks the firmware server each time instead of reporting the figure read at
  start-up, so an engine sizing its expert cache sees what is really left.

### What QEngine needed

- **Mapped host memory.** `cudaHostAlloc(cudaHostAllocMapped)` returns memory the card addresses directly: pages the
  firmware server pins, maps into the job's GPU address space and shares with the process. `cudaHostGetDevicePointer`
  returns their GPU address. `cudaHostRegister(cudaHostRegisterMapped)` maps an existing range the same way, and the
  caller's pointer keeps working. The GPU address differs from the host one, so
  `cudaDevAttrCanUseHostPointerForRegisteredMem` reports 0. QEngine keeps its 970 MiB embedding table, its
  128 MB exchange buffer and its drafter's row requests in such memory.
  `cudaStreamSynchronize` and `cudaStreamQuery` wait for launches still being chained (driver kit 0.2.6). Before,
  they only handed those over, so the host could read mapped memory a kernel had not written yet; PolyStrata's
  DFlash2 drafter read the step before's guesses and decoded at 140 tok/s in place of 235. Card test:
  `make build/shim/mapped_sync_card` in `vendor/macuda/cuda-shim`.
- **A larger pinned-memory quota.** Firmware server 1.4.1 adds `--client-dma-mib`, the pinned host memory one job
  may hold (default 1024 MiB, was a fixed 512 MiB). QEmac's standard setup uses 2560.
  [Startup options](docs/kext-install.md#set-startup-options)
- **Modules ggml never builds.** A cubin with no kernels loads, and its globals become device buffers initialised from
  the image. A `__device__` variable in an anonymous namespace is found by its demangled name, because clang and nvcc
  spell the namespace differently. References to `cudaGraphSetConditional` resolve to 0, as `vprintf` does: only
  kernels inside conditional graph nodes call it, and the shim builds none.
- **Events that do not stall the card.** `cudaStreamWaitEvent` no longer waits on the host, because every batch already
  orders itself after the work before it. `cudaEventRecord` no longer submits the pending work at once. Together these
  took QEngine's decode step from 9.8 to 6.4 ms.
- **CUDA graphs that span streams.** A stream that waits on an event recorded inside a capture joins the capture, as
  in CUDA. QEngine's decode graph, 581 launches across two streams, captures as one graph.
- **Resident replay with copies inside.** With `TINYNV_GRAPH_RESIDENT=1` a replayed graph stays on the card as one
  chain. Copies may now come after the last launch, and zero-fills and device-to-device copies between launches run
  inside the chain as copy kernels. QEngine's decode replays this way: 5.5 ms a token, with tokens identical to
  running without graphs. A fix keeps outgrown zero-fill buffers allocated, because recorded graphs still read from
  them.

### Several CUDA devices in one process

QEngine splits a model across cards by tensor parallelism. It runs as one process that switches cards with
`cudaSetDevice` and exchanges data through host memory both cards map. llama-mc runs a separate copy of the CUDA
backend for each card instead, and does not need this.

- **One context per device.** Each device gets its own context and default stream, and its own lock, boot state and
  module uploads in libtinynv. The current device is tracked per thread, as in CUDA.
- **Work across cards.** A stream can wait on an event from another card. `cudaMemcpyPeer` copies between cards
  through host memory. `cudaFree` and pointer queries find the card that owns an address. Up to eight graph captures
  can run at once.
- **Host memory shared between cards.** Mapped host memory one card allocated gets a GPU address on the other card
  too. The firmware server hands the buffer's file descriptor out again (`RM_CMD_SYSMEM_EXPORT`), and the other card's
  server pins the same pages and maps them into its job (`RM_CMD_SYSMEM_IMPORT`). The kext writes its page list over
  the start of whatever it pins, so the server pins a scratch area in front of the buffer together with it and never
  touches the buffer's contents. The kext cannot unpin, so an imported buffer stays pinned until the server restarts;
  importing the same buffer again reuses its slot.

Status: tested with two jobs on one RTX 3090 standing in for two cards. Kernels on each device, peer copies,
cross-device events, concurrent captures, and both devices reading and writing the same host memory all pass. Two
physical cards and QEngine's tensor parallelism are not tested yet. Sharing host memory between cards needs
firmware server 1.4.2 or later (driver kit 0.2.2). With an older server, single-card use is unchanged, and the shared
mapping fails with a message saying the server needs updating.

### Virtual memory management (cuMem*)

An engine can reserve card addresses first and put memory behind them later, in pieces, as CUDA's `cuMem*` calls do.
PolyStrata uses this to grow its attention cache with the conversation and give the room back afterwards, moving
experts out of the card's memory and back in.

- **The shim:** `include/tinycudart_vmm.h` (libtinycudart) carries reserve / free, create / release, map / unmap and
  set-access on 2 MiB pieces, from video memory or pinned host memory. An engine's compat layer exposes them as the
  driver API, with `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` from `tinycudart_vmm_supported()`.
- **The firmware server** owns the card's page tables, so it does the work: `RM_CMD_VA_RESERVE`, `RM_CMD_VA_FREE`,
  `RM_CMD_MEM_MAP` and `RM_CMD_MEM_UNMAP`, offered as the `FW_RM_CAP_VMM` capability. It refuses overlapping maps,
  unmaps that cut a mapping, and freeing memory or addresses still mapped, and gives back what a job left mapped when
  it ends.

Needs firmware server 1.5.0 or later (driver kit 0.2.5). With an older server, `tinycudart_vmm_supported()` is 0 and
engines take their path without VMM. The protocol version is unchanged, so older clients work with the new server.
Card test: `make build/shim/vmm_card` in `vendor/macuda/cuda-shim` (reserve, map, alias, host memory, grow, shrink, cleanup).

### New switches

| Variable | Effect |
| --- | --- |
| `TINYCUDART_CHECK_PTRS=1` | Report kernel arguments that point into host memory |
| `TINYCUDART_HOST_MAP_ALL=1` | Map every pinned allocation into the card, not only those asking for it |
| `TINYCUDART_HOST_REGISTER=0` | Refuse `cudaHostRegister`, as the original shim did |
| `TINYCUDART_MAPPED_CACHED=1` | Let the card cache mapped host memory in L2. The default is uncached, for flags polled across the bus |
| `TINYNV_HOST_EVENT_WAIT=1` | Make `cudaStreamWaitEvent` wait on the host again |
| `TINYNV_EVENT_FLUSH=1` | Make `cudaEventRecord` submit the pending work at once again |
| `TINYCUDART_GRAPH_NODES=1` | List the non-launch nodes of each captured graph |
| `TINYCUDART_DEVICES=sock,sock` | List the CUDA devices by firmware-server socket. One card may appear twice, as two jobs |
| `TINYCUDART_DEVICE_MIB=N` | Cap the memory each device reports |
| `TINYCUDART_VMM=0` | Report no virtual memory management, so engines take their path without it |

## Install

1. Download and extract `intel-mac-cuda-driver-v0.2.2.zip`. Open its `README.md` and install `TinyGPUCompat.kext` for your boot method, then reboot. OpenCore requires Intel VT-d enabled and the documented IOMMU and GPU BAR settings. Clover and native Intel Mac installation are untested. Test native installation at your own risk. [Kext setup for each boot method](docs/kext-install.md#step-1-install-the-kext-for-your-system)
2. From the extracted folder, run `sh ./install.sh` as your login user. It checks that the kext is attached, reuses verified firmware from installed files or caches, fetches missing files, and registers the firmware service with launchd.
3. Enter `macuda/` and follow `BUILD.md` to build llama.cpp or whisper.cpp for your card. [Build instructions](docs/build-llama-cpp.md)

## Check and configure the GPU

```sh
tinygpu-fw-server --list-cards                       # Cards with their names (card0, card1), GPU, and socket
tinygpu-fw-server status                             # VRAM, temperature, power, limit, and clocks for every card
tinygpu-fw-server status card1                       # Only the second card (CUDA1), if present
tinygpu-fw-server status --json                      # Machine-readable telemetry, one line per card
tinygpu-fw-server --version                          # Firmware server version
```

`status` only displays information. `set` changes power settings. Without a card name, both cover every card. `card0` is `CUDA0`, `card1` is `CUDA1`, and so on.

### Monitor the GPU in Terminal

Run `tools/tinygpu-smi` from this checkout or `./tinygpu-smi` from the extracted driver kit.
The optional monitor uses Python 3.7+ and the running firmware service.

```sh
tools/tinygpu-smi -l 1                               # Refresh the table every second
tools/tinygpu-smi dmon -s pucm -c 5                  # Sample power, utilization, clocks and memory
tools/tinygpu-smi -i 0 --query-gpu=utilization.gpu,memory.used,power.draw --format=csv
```

See [monitor options and telemetry limits](docs/kext-install.md#optional-terminal-monitor).

### Set the power limit

Firmware server 1.4.0 sets the board power limit in watts, like `nvidia-smi -pl`:

```sh
tinygpu-fw-server set --power-limit 300              # Every card: 300 W
tinygpu-fw-server set card1 --power-limit 250        # Only the second card (CUDA1)
tinygpu-fw-server set --power-limit default          # Restore each card's default limit
tinygpu-fw-server status --power-get                 # Power draw, the limit, and its supported range
```

Each card checks the value against its own supported range, which `status` shows. On the RTX 3090 the range is 100-385 W with a 350 W default. A value outside the range is refused and the card keeps its current limit. The service starts every card at its default limit. A change made with `set` lasts until the service restarts, and a clean shutdown restores the default.

To apply a limit at every start, add `--power-limit` and the wattage as two separate strings to the `ProgramArguments` in `~/Library/LaunchAgents/com.intel-mac-cuda.fw-server.plist`, then reload the service. The startup limit applies to every card. [Startup options](docs/kext-install.md#set-startup-options)

### Power modes

```sh
tinygpu-fw-server set --power limit                  # Request the card's rated-TDP limit mode
tinygpu-fw-server set --power lock                   # Request the rated-TDP lock mode
tinygpu-fw-server set --power default                # Restore the default power mode
```

The firmware can accept a mode and report its readback as unconfirmed. To set the startup power mode, max clients, or a per-client VRAM limit, edit the LaunchAgent arguments. [Firmware server command and configuration guide](docs/kext-install.md#use-the-firmware-server)

With the firmware server running, run `TINYNV_FW_SERVER=1 TINYNV_SOCKET=/tmp/tinygpu-fw.sock llama-server --list-devices` to see device names. Pass `--device CUDA1` to select the second NVIDIA GPU for a process.

For menu bar telemetry, copy `SwiftBar/nv.5s.sh` from the ZIP into your SwiftBar plugin folder. [SwiftBar setup](docs/kext-install.md#optional-swiftbar-monitor)

![SwiftBar menu on macOS showing live RTX 3090 temperature, power, clock speeds, VRAM, and firmware status](assets/swiftbar-rtx3090.png)

To remove the service and firmware, run `sh ./uninstall.sh` from the extracted folder. Follow the guide to remove the kext and reboot. [Uninstall instructions](docs/kext-install.md#uninstall)

## Build the release ZIP

From the source checkout on Intel macOS with Apple Command Line Tools:

```sh
sh tools/package_driver.sh
```

The output is `dist/intel-mac-cuda-driver-v0.2.2.zip`. The packager reads the release number from [`VERSION`](VERSION) and includes the driver binaries, install scripts, SwiftBar monitor, and downstream build sources.

## Credits and licenses

The original project code is [MIT](LICENSE). Davinchy's macuda and the tinygrad-derived portions of libtinynv retain their upstream MIT copyright and license notices. TinyGPU provided the original macOS GPU access work. [macuda and tinygrad notices](vendor/macuda/NOTICE)

NVIDIA firmware and the CUDA Toolkit are obtained separately under their respective terms. [NVIDIA firmware license](https://kernel.googlesource.com/pub/scm/linux/kernel/git/firmware/linux-firmware/+/refs/tags/20250917/LICENCE.nvidia)

## Development tools

Developed with AI-assisted coding and debugging using OpenAI Codex, Anthropic Claude, and Google Antigravity (with the Gemini model).
