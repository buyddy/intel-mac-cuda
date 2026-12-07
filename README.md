# CUDA on Intel Mac

Run local AI on NVIDIA GeForce RTX GPUs in Intel Macs and Hackintoshes. The driver kit includes a prebuilt kernel extension, a user-space firmware server, and the Intel macuda fork for building llama.cpp for language models and whisper.cpp for transcription. Stable Diffusion image generation via stable-diffusion.cpp is an additional integration target. [Upstream macuda integration](https://github.com/Davinchy/macuda#image-generation)

**[Download the driver ZIP](https://github.com/buyddy/intel-mac-cuda/releases/download/v0.2.0/intel-mac-cuda-driver-v0.2.0.zip)** · [Installation guide](docs/kext-install.md) · [Build guide](docs/build-llama-cpp.md)

## What this project adds

| Feature | How it works |
| --- | --- |
| **Internal PCIe and eGPU configurations** | TinyGPUCompat attaches to supported NVIDIA PCI devices for compute. Use a separate GPU for macOS displays. Internal PCIe verified to work, eGPU should also work (to be tested). |
| **Sleep and power management** | The kext keeps the NVIDIA card out of the macOS display-driver path. System sleep and wake worked on the test Hackintosh. The firmware server manages idle clocks, sets the board power limit in watts, and supports `default`, `limit`, and `lock` power modes. |
| **Firmware in user space** | `tinygpu-fw-server` boots and shuts down the GPU firmware, manages memory and queues, and reclaims resources when a client exits. |
| **Live card stats** | Query temperature, power, clocks, utilization, and VRAM from the command line in text or JSON. The included SwiftBar script shows temperature and power in the menu bar. |
| **Multiple GPUs and concurrent jobs** | The server launches one worker per card, with independent CUDA device selection and four compute jobs per card by default. Set `--max-clients` up to eight per card. Four overlapping jobs were verified on the RTX 3090. |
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

## Install

1. Download and extract `intel-mac-cuda-driver-v0.2.1.zip`. Open its `README.md` and install `TinyGPUCompat.kext` for your boot method, then reboot. OpenCore requires Intel VT-d enabled and the documented IOMMU and GPU BAR settings. Clover and native Intel Mac installation are untested. Test native installation at your own risk. [Kext setup for each boot method](docs/kext-install.md#step-1-install-the-kext-for-your-system)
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

The output is `dist/intel-mac-cuda-driver-v0.2.1.zip`. The packager reads the release number from [`VERSION`](VERSION) and includes the driver binaries, install scripts, SwiftBar monitor, and downstream build sources.

## Credits and licenses

The original project code is [MIT](LICENSE). Davinchy's macuda and the tinygrad-derived portions of libtinynv retain their upstream MIT copyright and license notices. TinyGPU provided the original macOS GPU access work. [macuda and tinygrad notices](vendor/macuda/NOTICE)

NVIDIA firmware and the CUDA Toolkit are obtained separately under their respective terms. [NVIDIA firmware license](https://kernel.googlesource.com/pub/scm/linux/kernel/git/firmware/linux-firmware/+/refs/tags/20250917/LICENCE.nvidia)

## Development tools

Developed with AI-assisted coding and debugging using OpenAI Codex, Anthropic Claude, and Google Antigravity.
