"""Shared field definitions and human-readable, XML and CSV reports."""
import csv
import time
import xml.etree.ElementTree as ET

from .backend import clean

# Query name, key in the status sample, unit, and label for -q.
GROUPS = {
    "IDENTITY": [
        ("index", "index", "", "GPU Index"),
        ("name", "name", "", "Product Name"),
        ("chip", "chip", "", "Chip"),
        ("chip_id", "chip_id", "", "Chip ID"),
        ("compute_cap", "compute_cap", "", "Compute Capability"),
        ("firmware_version", "fw", "", "Firmware Version"),
        ("driver_version", "driver_version", "", "TinyGPUCompat Version"),
        ("display_active", "display_active", "", "Display Active"),
    ],
    "PERFORMANCE": [
        ("pstate", "perf", "", "Performance State"),
        ("clocks_event_reasons.active", "throttle_mask", "", "TinyGPU Throttle Mask"),
        ("throttle_reasons", "throttle", "", "Clock Event Reasons"),
        ("state", "state", "", "Firmware State"),
        ("client_connected", "client_connected", "", "Compute Client Connected"),
        ("session_seq", "session_seq", "", "Session Sequence"),
        ("boots", "boots", "", "Firmware Boots"),
        ("resets", "resets", "", "Resets"),
    ],
    "PCI": [
        ("pci.bus_id", "bus_id", "", "Bus Id"),
        ("pci.device_id", "device_id", "", "Device Id"),
        ("pcie.link.gen.current", "link_gen_current", "", "Link Generation"),
        ("pcie.link.gen.max", "link_gen_max", "", "Max Link Generation"),
        ("pcie.link.width.current", "link_width_current", "x", "Link Width"),
        ("pcie.link.width.max", "link_width_max", "x", "Max Link Width"),
    ],
    "MEMORY": [
        ("memory.total", "vram_total_mib", "MiB", "Total"),
        ("memory.used", "vram_used_mib", "MiB", "Used"),
        ("memory.free", "vram_free_mib", "MiB", "Free"),
        ("memory.physical", "physical_mib", "MiB", "Physical Memory"),
        ("bar1_memory.total", "bar1_mib", "MiB", "BAR1 Aperture"),
        ("bar_visible.total", "bar_vis_total_mib", "MiB", "BAR-visible Pool"),
        ("bar_visible.used", "bar_vis_used_mib", "MiB", "BAR-visible Used"),
        ("bar_visible.free", "bar_vis_free_mib", "MiB", "BAR-visible Free"),
        ("dma.pinned", "dma_pinned_mib", "MiB", "Pinned Host Memory"),
        ("dma.slots_used", "dma_slots_in_use", "", "DMA Slots in Use"),
        ("dma.slots_total", "dma_slots_total", "", "DMA Slots"),
        ("gsp.free", "gsp_free_heap_mib", "MiB", "GSP Heap Free"),
    ],
    "UTILIZATION": [
        ("utilization.gpu", "gpu_busy_pct", "%", "GPU"),
        ("utilization.memory", "mem_busy_pct", "%", "Memory"),
    ],
    "TEMPERATURE": [
        ("fan.speed", "fan_speed", "%", "Fan Speed"),
        ("temperature.gpu", "gpu_temp_c", "C", "GPU Current Temp"),
        ("temperature.memory", "mem_temp_c", "C", "Memory Current Temp"),
    ],
    "POWER": [
        ("power.draw", "gpu_power_w", "W", "Power Draw"),
        ("power.limit", "power_limit_w", "W", "Power Limit"),
        ("power.default_limit", "power_limit_default_w", "W", "Default Power Limit"),
        ("power.min_limit", "power_limit_min_w", "W", "Min Power Limit"),
        ("power.max_limit", "power_limit_max_w", "W", "Max Power Limit"),
        ("power.requested_limit", "power_limit_set_w", "W", "Requested Power Limit"),
        ("power.mode", "power_mode", "", "Firmware Power Mode"),
        ("power.readback", "power_readback", "", "Firmware Mode Readback"),
        ("power.confirmed", "power_confirmed", "", "Mode Confirmed"),
    ],
    "CLOCK": [
        ("clocks.current.graphics", "graphics_mhz", "MHz", "Graphics"),
        ("clocks.current.sm", "sm_mhz", "MHz", "SM"),
        ("clocks.current.memory", "memory_mhz", "MHz", "Memory"),
        ("clocks.current.video", "video_mhz", "MHz", "Video"),
    ],
}
FIELDS = {name: (key, unit) for group in GROUPS.values() for name, key, unit, _ in group}
FIELDS.update({
    "timestamp": ("timestamp", ""), "gpu_name": ("name", ""),
    "uuid": ("uuid", ""), "gpu_uuid": ("uuid", ""), "serial": ("serial", ""),
    "persistence_mode": ("persistence_mode", ""), "compute_mode": ("compute_mode", ""),
    "bar1_memory.used": ("bar1_used_mib", "MiB"), "bar1_memory.free": ("bar1_free_mib", "MiB"),
    "mig.mode.current": ("mig_mode", ""), "ecc.mode.current": ("ecc_mode", ""),
    "utilization.encoder": ("encoder_pct", "%"), "utilization.decoder": ("decoder_pct", "%"),
})
for short, long in (("gr", "graphics"), ("sm", "sm"), ("mem", "memory"), ("video", "video")):
    FIELDS["clocks." + short] = FIELDS["clocks.current." + long]
    FIELDS["clocks.current." + short] = FIELDS["clocks.current." + long]

APP_FIELDS = {
    "timestamp": ("timestamp", ""), "gpu_index": ("index", ""),
    "gpu_name": ("name", ""), "gpu_bus_id": ("bus_id", ""),
    "gpu_uuid": ("uuid", ""),
    "pid": ("pid", ""), "process_name": ("process_name", ""),
    "used_memory": ("used_memory", "MiB"), "used_gpu_memory": ("used_memory", "MiB"),
}
TITLES = {"MEMORY": "FB Memory Usage", "PCI": "PCI", "CLOCK": "Clocks",
          "POWER": "GPU Power Readings", "IDENTITY": "Device"}


def reading(data, key, unit="", integer=False):
    value = data.get(key)
    if value is None:
        return "N/A"
    if integer:
        return f"{value:.0f}{unit}"
    return clean(value) + (f" {unit}" if unit else "")


def write_csv(out, cards, columns, apps, header, units):
    table = APP_FIELDS if apps else FIELDS
    writer = csv.writer(out, lineterminator="\n")
    if header:
        writer.writerow(k + (f" [{table[k][1]}]" if table[k][1] else "") for k in columns)
    for card in cards:
        rows = (dict(card, **app) for app in card["apps"]) if apps else [card]
        for row in rows:
            writer.writerow(reading(row, key, unit if units else "")
                            for key, unit in (table[c] for c in columns))


def clipped(text, width):
    # Keep terminal columns stable even for wide or combining characters.
    text = clean(text).encode("ascii", "replace").decode()
    return text[:width] if width < 4 or len(text) <= width else text[:width - 3] + "..."


def summary(cards, version, width):
    narrow = width < 89
    a, b, c = (35, 22, 19) if narrow else (40, 24, 21)
    inside = a + b + c + 2

    def rule(fill="-"):
        return "+" + "+".join(fill * size for size in (a, b, c)) + "+"

    def full(text):
        return "| " + clipped(text, inside - 2).ljust(inside - 2) + " |"

    def pair(left, right, size):
        right = clipped(right, size - 2)
        left = clipped(left, max(0, size - len(right) - 3))
        return " " + left.ljust(size - len(right) - 2) + right + " "

    def row(left, middle, right):
        return "|" + "|".join(pair(*p, n) for p, n in zip((left, middle, right), (a, b, c))) + "|"

    border = "+" + "-" * inside + "+"
    firmware = {d["fw"] for d in cards}
    fw = next(iter(firmware)) if len(firmware) == 1 else "mixed"
    driver = cards[0].get("driver_version") or "N/A"
    gap = "   " if narrow else "     "
    banner = gap.join(("TinyGPU-SMI", f"TinyGPUCompat: {driver}", f"FW Server: {version}", f"Firmware: {fw}"))
    lines = [time.strftime("%a %b %d %H:%M:%S %Y"), border,
             full(banner),
             rule(), row(("GPU  Name", "Persist-M" if narrow else "Persistence-M"),
                         ("Bus-Id", "Disp.A"), ("", "Uncorr. ECC")),
             row(("Fan  Temp  Perf", "Pwr:Usage/Cap"), ("", "Memory-Usage"),
                 ("GPU-Util", "Compute M." if not narrow else "Compute")),
             row(("", ""), ("", ""), ("", "MIG M.")), rule("=")]
    for i, d in enumerate(cards):
        def val(key, suffix):
            return reading(d, key, suffix, integer=True)
        label = d["name"]
        if len(label) > a - 11:
            label = label.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", " Laptop")
        name = f"{d['index']:>3}  {label}"
        bus = d.get("bus_id", "N/A")
        if narrow:
            bus = bus[4:] if bus.startswith("00000000:") else bus
        temp = val("gpu_temp_c", "C")
        power = val("gpu_power_w", "W") + " / " + val("power_limit_w", "W")
        memory = val("vram_used_mib", "MiB") + " / " + val("vram_total_mib", "MiB")
        if len(memory) > b - 2:
            memory = memory.replace(" / ", "/")
        if i:
            lines.append(rule())
        display = "Off" if d.get("display_active") == "Disabled" else "N/A"
        lines.extend([row((name, "N/A"), (bus, display), ("", "N/A")),
                      row((f"{val('fan_speed', '%'):>3}  {temp:>4}  {reading(d, 'perf'):>4}", power),
                          ("", memory), (val("gpu_busy_pct", "%"), "N/A")),
                      row(("", ""), ("", ""), ("", "N/A"))])
    lines.extend([rule(), "", border, full("Processes:"), full(
        " GPU   GI   CI      PID   Type   Process name".ljust(inside - 13) + "GPU Memory"),
        full("       ID   ID".ljust(inside - 13) + "     Usage"), "+" + "=" * inside + "+"])
    for d in cards:
        apps = d.get("apps")
        if apps is None:
            lines.append(full(f" GPU {d['index']}: process information unavailable"))
        for app in apps or ():
            used = reading(app, "used_memory", "MiB", integer=True)
            prefix = f" {d['index']:>3}  N/A  N/A  {app['pid']:>7}      C   "
            length = inside - len(prefix) - 14
            name = clipped(app.get("process_name") or "N/A", length)
            lines.append(full(f"{prefix}{name:<{length}}{used:>12}"))
    if all(d.get("apps") == [] for d in cards):
        lines.append(full(" No visible compute processes"))
    return "\n".join(lines + [border])


def details(cards, groups, xml=False):
    root = ET.Element("tinygpu_smi_log")
    lines = ["============== TinyGPU-SMI LOG ==============", ""]

    def item(parent, tag, label, value, indent=0):
        lines.append(" " * indent + f"{label:<29} : {value}")
        ET.SubElement(parent, tag).text = str(value)

    item(root, "timestamp", "Timestamp", cards[0]["timestamp"])
    item(root, "attached_gpus", "Selected GPUs", len(cards))
    for card in cards:
        ident = card.get("bus_id", card["card"])
        node = ET.SubElement(root, "gpu", id=ident)
        lines.append(f"\nGPU {ident}")
        for group in groups:
            section = ET.SubElement(node, group.lower())
            lines.append("    " + TITLES.get(group, group.title()))
            if group == "PROCESSES":
                if not card.get("apps"):
                    item(section, "status", "Compute clients",
                         "None visible" if card.get("apps") == [] else "N/A", 8)
                for app in card.get("apps") or []:
                    process = ET.SubElement(section, "process_info")
                    item(process, "pid", "Process ID", app["pid"], 8)
                    item(process, "process_name", "Name", reading(app, "process_name"), 12)
                    item(process, "used_memory", "Used GPU Memory", reading(app, "used_memory", "MiB"), 12)
            else:
                for name, key, unit, label in GROUPS[group]:
                    item(section, name.replace(".", "_"), label, reading(card, key, unit), 8)
    if xml:
        if hasattr(ET, "indent"):
            ET.indent(root)
        return ET.tostring(root, encoding="utf-8", xml_declaration=True).decode()
    return "\n".join(lines)
