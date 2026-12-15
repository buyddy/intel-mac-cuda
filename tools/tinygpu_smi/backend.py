"""TinyGPU CLI and macOS inventory. Only status is needed for numeric queries."""
import datetime
from functools import lru_cache
import json
import os
import plistlib
import re
import shutil
import subprocess
from collections import defaultdict
from xml.parsers.expat import ExpatError

from .pci import MODELS

SERVER = shutil.which("tinygpu-fw-server") or "/usr/local/bin/tinygpu-fw-server"


def run(*args):
    return subprocess.check_output(args, timeout=10, text=True, errors="replace")


def optional(*args):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return b""


def clean(text):
    return "".join(c if c.isprintable() else "?" for c in str(text))


@lru_cache(maxsize=1)
def driver_version():
    loaded = optional("kmutil", "showloaded")
    match = re.search(rb"com\.buyddy\.TinyGPUCompat\s+\(([0-9.]+)\)", loaded)
    return match.group(1).decode() if match else None


def registry(cls, depth):
    raw = optional("ioreg", "-a", "-r", "-c", cls, "-d", str(depth), "-w0")
    if not raw:
        return []
    try:
        entries = plistlib.loads(raw)
        return entries if isinstance(entries, list) else []
    except (ValueError, ExpatError, plistlib.InvalidFileException):
        return []


def pci_info(node):
    info = {}
    addr = node.get("pcidebug", "").split(":")
    if len(addr) == 3 and all(v.isdigit() for v in addr):
        bus, dev, fn = map(int, addr)
        info["bus_id"] = f"00000000:{bus:02X}:{dev:02X}.{fn:X}"
    device = int.from_bytes(node.get("device-id", b""), "little")
    vendor = int.from_bytes(node.get("vendor-id", b""), "little")
    if vendor == 0x10DE and device:
        info["device_id"] = f"0x{device:04X}{vendor:04X}"
        if device in MODELS:
            info["name"] = "NVIDIA GeForce RTX " + MODELS[device]
    for prop, suffix in (("LinkStatus", "current"), ("LinkCapabilities", "max")):
        bits = node.get("IOPCIExpress" + prop, 0)
        if bits:
            info["link_gen_" + suffix] = bits & 15
            info["link_width_" + suffix] = (bits >> 4) & 63
    return info


def inventory():
    # Join by IORegistry entry ID, never by the enumeration order of PCI devices.
    hardware = {}
    for node in registry("IOPCIDevice", 2):
        for child in node.get("IORegistryEntryChildren", []):
            if child.get("IOObjectClass") == "TinyGPUCompat":
                info = pci_info(node)
                if any(c.get("IOObjectClass") == "TinyGPUNoFB" for c in node["IORegistryEntryChildren"]):
                    info["display_active"] = "Disabled"
                hardware[child["IORegistryEntryID"]] = info
    for node in registry("TinyGPUCompat", 1):
        info = hardware.setdefault(node["IORegistryEntryID"], {})
        sm = re.search(r"sm_(\d+)(\d)\b", node.get("TinyGPU-GPUName", ""))
        if sm:
            info["compute_cap"] = ".".join(sm.groups())
        for prop, key in (("VideoClockMHz", "video_mhz"), ("State", "state"),
                          ("ClientConnected", "client_connected"), ("SessionSeq", "session_seq")):
            if "TinyGPU-" + prop in node:
                info[key] = node["TinyGPU-" + prop]
    return hardware


def card_map():
    rows = optional(SERVER, "--list-cards").decode(errors="replace").splitlines()
    result = {}
    for row in rows:
        m = re.match(r"^(card\d+)\s+\S+\s+(/.+?)\s+([0-9a-fA-F]{16}|-)\s+", row)
        if m:
            card, sock, ident = m.groups()
            result[card] = (sock, int(ident, 16) if ident != "-" else None)
    return result


def socket_clients():
    # Darwin lsof reports the server endpoint as 'd0x...' and its peer as 'n->0x...'.
    # Restrict to this user's Unix sockets, exclude unrelated processes and .mon traffic.
    raw = optional("lsof", "-nP", "-a", "-U", "-u", str(os.getuid()), "-Fpcfdn")
    owners, peers = {}, []
    pid = name = device = None
    for line in raw.decode(errors="replace").splitlines():
        tag, value = line[:1], line[1:]
        if tag == "p":
            pid, name, device = int(value) if value.isdigit() else None, None, None
        elif tag == "c":
            name = clean(value)
        elif tag == "f":
            device = None
        elif tag == "d":
            device = value
        elif tag == "n" and value.startswith("->0x") and pid:
            peers.append((value[2:], pid, name))
        elif tag == "n" and value.startswith("/") and device and device.startswith("0x"):
            owners[device] = value
    result = {path: {} for path in owners.values()}
    for device, pid, name in peers:
        if device in owners:
            result[owners[device]][pid] = {"pid": pid, "process_name": name}
    return {path: list(rows.values()) for path, rows in result.items()}


def session_clients(sessions):
    # More than one CUDA context can belong to the same process.
    totals = defaultdict(int)
    for session in sessions:
        pid = int(session["pid"])
        if pid > 0:
            totals[pid] += session["vram_bytes"]
    result = []
    for pid, size in sorted(totals.items()):
        path = optional("ps", "-p", str(pid), "-o", "comm=").decode(errors="replace").strip()
        result.append({"pid": pid, "process_name": clean(os.path.basename(path)) or None,
                       "used_memory": round(size / 1048576, 1)})
    return result


def normalize(data, timestamp):
    if not isinstance(data, dict) or not re.fullmatch(r"card[0-9]+", str(data.get("card"))):
        raise ValueError("missing or invalid card in firmware status")
    data["index"] = int(data["card"][4:])
    data["timestamp"] = timestamp
    data["chip"] = clean(data["chip"])
    data["name"] = data["chip"]
    data["fw"] = clean(data["fw"])
    # RUSD reports a one-hot performance state. Preserve unknown values in raw JSON.
    mask = data.get("pstate")
    if isinstance(mask, int) and 0 < mask <= 0x8000 and not mask & (mask - 1):
        data["perf"] = f"P{mask.bit_length() - 1}"
    if "bar_vis_total_mib" in data and "bar_vis_free_mib" in data:
        data["bar_vis_used_mib"] = round(data["bar_vis_total_mib"] - data["bar_vis_free_mib"], 1)
    mask = data.get("throttle_mask")
    if mask is not None:
        reasons = ("Idle", "Application clocks", "Power cap", "Hardware slowdown", "Sync boost",
                   "Software thermal", "Hardware thermal", "Power brake", "Display clock")
        flags = [name for i, name in enumerate(reasons) if mask & (1 << i)]
        unknown = mask & ~((1 << len(reasons)) - 1)
        if unknown:
            flags.append(f"Unknown ({unknown:#x})")
        data["throttle"] = ", ".join(flags) or "None"

    return data


class Monitor:
    def __init__(self, index=None):
        self.index = index
        self.mapping = None

    def sample(self, metadata=True, processes=True):
        cmd = [SERVER, "status"]
        if self.index is not None:
            cmd.append("card" + str(self.index))
        output = run(*cmd, "--json")
        if not output.strip():
            raise ValueError("empty firmware status")
        now = datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
        cards = [normalize(json.loads(line), now) for line in output.splitlines()]
        fallback = processes and any("clients" not in d for d in cards)
        if (metadata or fallback) and (not self.mapping or any(d["card"] not in self.mapping for d in cards)):
            self.mapping = card_map()
        hardware = inventory() if metadata else {}
        peers = socket_clients() if fallback and self.mapping else {}
        for data in cards:
            sock, ident = (self.mapping or {}).get(data["card"], (None, None))
            if metadata:
                info = hardware.get(ident, {})
                for key, value in info.items():
                    if key == "name" or key not in data:
                        data[key] = value
            if processes:
                if "clients" in data:
                    data["apps"] = session_clients(data["clients"])
                else:
                    data["apps"] = peers.get(sock)
        return cards
