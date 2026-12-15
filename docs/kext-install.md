# Install TinyGPUCompat on Intel macOS

TinyGPUCompat 1.3.2 is designed for GeForce RTX 30, 40, and 50 series GPUs on Intel macOS. After the standard kext and firmware installation, the included PCI IDs are matched automatically. Use a separate GPU for your display. Hardware testing used an RTX 3090 (`10de:2204`) on internal PCIe with OpenCore, VT-d enabled, and a 256 MB BAR1. Other cards, Clover, and native Intel Mac configurations still need hardware verification.

The launcher gives each attached card its own CUDA device ID. Simultaneous operation with multiple physical cards still needs testing. Each card accepts four jobs by default and can be configured for up to eight using `--max-clients`. Four concurrent inference jobs were verified on the RTX 3090.

The driver kit includes a prebuilt `TinyGPUCompat.kext` and firmware server. To rebuild the driver, use the GitHub source checkout. Choose the section for your boot method and keep a single active copy of the bundle. It already includes the TinyGPUNoFB personality. When upgrading from an earlier kit, replace the old bundle in the same location and reboot before running the installer.

## Step 1. Install the kext for your system

### OpenCore

1. Identify the EFI partition used to boot macOS with `diskutil list`, then mount that partition with `sudo diskutil mount <EFI-identifier>`. Replace the placeholder with the identifier you verified. Keep a bootable copy of your known-good EFI on another disk.
2. Copy the entire kext bundle into `EFI/OC/Kexts/` on the mounted partition. For an upgrade, move the previous bundle to your backup first.
3. In `EFI/OC/config.plist`, add or update one entry under **Kernel → Add**. Set **BundlePath** to `TinyGPUCompat.kext`, **ExecutablePath** to `Contents/MacOS/TinyGPUCompat`, **PlistPath** to `Contents/Info.plist`, **Arch** to `x86_64`, and **Enabled** to true.
4. In the motherboard's BIOS/UEFI setup, **enable Intel VT-d**. Look under **Advanced**, **CPU Configuration**, **Chipset**, or **System Agent Configuration**. The setting may be called **Intel VT-d** or **Intel Virtualization Technology for Directed I/O**. Save the firmware settings.
5. In the active `EFI/OC/config.plist`, set these OpenCore quirks:

   | Path in `config.plist` | Required value |
   | --- | --- |
   | **Kernel → Quirks →** `DisableIoMapper` | **Unchecked** (Boolean `false`) |
   | **Kernel → Quirks →** `DisableIoMapperMapping` | **Unchecked** (Boolean `false`) |
   | **Booter → Quirks →** `ResizeAppleGpuBars` | Integer `-1` |
   | **UEFI → Quirks →** `ResizeGpuBars` | Integer `8` |

   Both unchecked boxes preserve macOS IOMMU mapping. The BAR settings select a 256 MiB BAR size and preserve it when booting macOS.

6. Save `config.plist`, validate it with the `ocvalidate` from your OpenCore version, then eject the EFI volume and reboot from the updated EFI. Continue with **Verify the driver** below.

### Clover

1. Identify and mount the EFI partition your Clover installation boots from using `diskutil list` and `sudo diskutil mount <EFI-identifier>`. Keep a bootable copy of the working EFI.
2. Copy the bundle into `EFI/CLOVER/kexts/Other/` in your active Clover configuration. If you use an OEM-specific configuration, use its active kext directory. Move any previous copy to your backup.
3. Check that kext injection is enabled for the macOS boot entry you use. Clover's **SystemParameters → InjectKexts** and per-entry settings control injection. [Clover configuration](https://github.com/CloverHackyColor/CloverBootloader/wiki/Configuration)
4. Follow the same VT-d and GPU BAR requirements as in the [OpenCore section](#opencore). Enable **Intel VT-d** in BIOS/UEFI, keep macOS IOMMU and IOMMU mapping enabled, and use a **256 MiB NVIDIA BAR1** that stays at that size when macOS boots. Use the equivalent settings in your Clover version. The key paths above are specific to OpenCore, and the Clover setup is untested.
5. Eject the EFI volume, reboot through that Clover entry, and continue with **Verify the driver**.

### Native Intel Mac using /Library/Extensions

**Native Intel Mac installation is untested. Test at your own risk.**

1. This route is for an administrator on a native Intel Mac with SIP disabled and support for unsigned development kexts. Check `uname -m` for `x86_64` and confirm the expected SIP state with `csrutil status`. Have a working recovery boot option. Machine security policy and macOS version can also affect whether the kext loads.
2. In Terminal, change to the directory containing `TinyGPUCompat.kext`. If replacing an older bundle, move it to a backup outside `/Library/Extensions` before copying. Install the complete bundle with system ownership and permissions:

   ```sh
   sudo ditto TinyGPUCompat.kext /Library/Extensions/TinyGPUCompat.kext
   sudo chown -R root:wheel /Library/Extensions/TinyGPUCompat.kext
   sudo chmod -R u+rwX,go+rX,go-w /Library/Extensions/TinyGPUCompat.kext
   ```

3. On macOS 11 or later, request loading with `sudo kmutil load -p /Library/Extensions/TinyGPUCompat.kext`. Follow any macOS approval prompt in System Settings. Wait for the kernel collection update, then restart. If macOS reports a policy or build error, resolve that error before starting the firmware service. [Apple’s kext installation guide](https://developer.apple.com/documentation/apple-silicon/installing-a-custom-kernel-extension)

### Verify the driver

After reboot, run:

```sh
kmutil showloaded | grep -F com.buyddy.TinyGPUCompat
ioreg -r -c TinyGPUCompat -w0
```

The first command should list version 1.3.2. The second should show an attached TinyGPUCompat service. If only the first succeeds, check the GPU's PCI ID, slot visibility, and boot configuration before continuing.

## Step 2. Run the installer

From the root of the extracted kit, quit any inference session using the card and run:

```sh
sh ./install.sh
```

Run this as your login user. The installer first checks for a matched, active TinyGPUCompat service in the I/O Registry. If it cannot find one, it directs you back to Step 1 and exits before downloading firmware or making system changes. Once the kext is attached, the installer checks the installed firmware directory and local caches, including the tinygrad download cache. It verifies SHA-256 and downloads only missing or invalid files from the pinned linux-firmware revision. After verification, it requests admin access, installs the firmware under `/usr/local/share/tinygpu-fw/firmware/`, installs `/usr/local/bin/tinygpu-fw-server`, and registers the per-user LaunchAgent. First-time online installation downloads about 61 MiB. Firmware use is subject to [NVIDIA's firmware license](https://kernel.googlesource.com/pub/scm/linux/kernel/git/firmware/linux-firmware/+/refs/tags/20250917/LICENCE.nvidia).

After installing the firmware server, enter the kit’s `macuda/` folder to build llama.cpp or whisper.cpp. It contains the Intel macuda fork, compatibility headers, and build scripts. [Separate build guide](build-llama-cpp.md)

## Use the firmware server

Run these commands as your login user. The installer registers the service with launchd. The `status` subcommand connects to the running service.

```sh
tinygpu-fw-server --list-cards                         # Cards with their card0/card1 names, GPU and socket
tinygpu-fw-server status                               # GPU, firmware, VRAM, temperature, power, and clocks
tinygpu-fw-server status --json                        # Machine-readable status
tinygpu-fw-server status --power-get                   # Current power mode and firmware readback
tinygpu-fw-server status card1                         # Status for the second card (CUDA1), if present
tinygpu-fw-server status --help                        # Status options
tinygpu-fw-server --version                            # Firmware server version and build
```

If `tinygpu-fw-server` is missing from your shell's PATH, use `/usr/local/bin/tinygpu-fw-server`. The default socket is `/tmp/tinygpu-fw.sock`. If the service does not answer, check `launchctl print "gui/$(id -u)/com.intel-mac-cuda.fw-server"` and `~/Library/Logs/intel-mac-cuda/fw-server.log`.

### Change power settings while the service is running

`status` only displays information. Use `set` to change the power limit or power mode:

```sh
tinygpu-fw-server set --power-limit 300      # Set every card's power limit to 300 W
tinygpu-fw-server set card1 --power-limit 250  # Set only the second card (CUDA1)
tinygpu-fw-server set --power-limit default  # Restore the board's default limit
tinygpu-fw-server set --power limit          # Request the card's firmware-defined rated-TDP limit
tinygpu-fw-server set --power lock           # Request the firmware's rated-TDP lock mode
tinygpu-fw-server set --power default        # Restore the default mode
tinygpu-fw-server status --power-get         # Show power, the limit and its supported range
```

Name a card (`card0`, `card1`, ...) to change only that card; without a name, `set` and `status` cover every card. Card numbers match CUDA device numbers. The power limit works like `nvidia-smi -pl`, and each card checks the value against its own range. The server refuses a value outside the card's supported range, which `status` shows (100-385 W on an RTX 3090). The firmware can report a mode request as unconfirmed even after accepting it. Use `status --power-get --json` to see the reported mode and confirmation state. Live changes apply to the running worker. A service restart uses its configured startup settings, and a clean shutdown restores the defaults.

### Set startup options

For the installed service, edit the `ProgramArguments` array in `~/Library/LaunchAgents/com.intel-mac-cuda.fw-server.plist`. Keep each flag and value as a separate string. The installed configuration uses `--launch` to start one worker per attached card.

| Option | Effect |
| --- | --- |
| `--power default\|limit\|lock` | Sets the initial power mode. The installer uses `default`. |
| `--power-limit WATTS` | Sets the initial board power limit for every card, for example `300`. A card that cannot accept the value keeps its default. Omit it to keep each card's default. |
| `--max-clients N` | Sets the number of concurrent compute jobs per card, from 1 to 8. The default is 4. |
| `--client-vram-mib N` | Caps VRAM allocations per compute client in MiB. Omit it to leave the cap unset. |
| `--client-dma-mib N` | Caps the pinned host memory one compute client may hold, in MiB, when more than one client is allowed. The default is 1024, enough for engines that keep a large table in host memory the GPU reads directly (CUDA mapped or registered memory, such as QEngine's 970 MiB of Qwen4 embeddings); raise it if a job reports that the driver has no mapped memory for it. Pinned memory stays reserved in the server for reuse until it restarts. |
| `--no-publish-ioreg` | Turns off IORegistry telemetry used by SwiftBar. Publishing is enabled by default. |

Quit GPU workloads before restarting the service. Validate the edited plist with `plutil -lint`, then reload it so launchd reads the new arguments.

```sh
launchctl bootout "gui/$(id -u)/com.intel-mac-cuda.fw-server"
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/com.intel-mac-cuda.fw-server.plist"
```

Run `tinygpu-fw-server --help` for the full startup syntax. Running the binary with startup options starts a server.

## Optional Terminal monitor

From the extracted kit, run `./tinygpu-smi` with the firmware service running. From source, use
`tools/tinygpu-smi`. Keep the `tinygpu_smi/` directory beside the executable. Python 3.7+ and
the standard library are sufficient. The monitor looks for `tinygpu-fw-server` on your PATH,
then in `/usr/local/bin`. It does not start a service or require NVML.

```sh
./tinygpu-smi -L                           # List cards and PCI addresses
./tinygpu-smi -l 1                         # Refresh every second until Ctrl+C
./tinygpu-smi -i 0 -q -d MEMORY,POWER      # Select report sections
./tinygpu-smi -q -x -f report.xml          # Save a TinyGPU XML report
./tinygpu-smi --json                       # One JSON array per sample
./tinygpu-smi --raw                        # Native firmware status
./tinygpu-smi dmon -s pucm -o DT -c 10     # Ten timestamped device samples
./tinygpu-smi pmon -s m -c 5               # Five process memory samples
./tinygpu-smi --query-gpu=index,name,temperature.gpu,memory.used,power.draw --format=csv
./tinygpu-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
./tinygpu-smi -i 0 -lms 500 --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits
```

Use `--help-query-gpu` or `--help-query-compute-apps` for field names. Select one or more cards
with `-i 0,1` or a PCI address such as `-i 01:00.0`. CSV prints a single header per run.
Use `dmon -h` and `pmon -h` for metric groups. The summary fits terminals at least 80 columns wide.

- The card name uses the PCI device ID when available and falls back to the firmware chip name.
  `driver_version` refers to the loaded TinyGPUCompat kext. `memory.total` is the managed VRAM pool.
- Process rows cover visible compute clients for the current user. With session data, memory
  is summed per PID, including BAR-visible allocations. Device totals also reflect driver overhead
  and use a different pool. With older services, the monitor matches Unix socket peers using
  macOS `lsof`. Per-process memory remains unavailable. Lack of visibility differs from an empty list.
- Missing counters show `N/A` in reports and `-` in streams. For example, device utilization
  cannot be attributed to individual processes. NVIDIA-specific features such as MIG, ECC
  management and persistence mode are unavailable. The XML format is specific to TinyGPU.

Monitoring commands only read status. The explicit `-i N -pl WATTS` option changes one card's
power limit through `tinygpu-fw-server set`. Use `-i N -pl default` to restore the board default.
The service validates supported limits. Power changes require a single numeric index.

## Optional SwiftBar monitor

Open SwiftBar and copy `SwiftBar/nv.5s.sh` from the extracted kit into the plugin folder you selected in SwiftBar. The menu bar shows GPU temperature and power draw every five seconds. Click it for VRAM usage, clocks, and firmware service status. When telemetry is unavailable, the plugin displays **NV card off**. To remove the monitor, delete `nv.5s.sh` from your SwiftBar plugin folder. [Get SwiftBar](https://github.com/swiftbar/SwiftBar#how-to-get-swiftbar)

## Uninstall

1. Quit GPU workloads. From the extracted kit run `sh ./uninstall.sh` to stop and remove the service and installed firmware.
2. For OpenCore or Clover, restore your backed-up EFI and reboot. For a native install, move TinyGPUCompat.kext out of `/Library/Extensions`, restore the previous bundle if applicable, run `sudo kmutil install --volume-root / --update-all` on macOS 11 or later, and reboot after the collection update completes.
