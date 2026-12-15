"""Scrolling device and compute-process samples."""
import csv

# Each tuple contains the column heading, unit and source field. Unavailable
# hardware counters use a dash, including per-process utilization.
DEVICE = {
    "p": [("pwr", "W", "gpu_power_w"), ("gtemp", "C", "gpu_temp_c"), ("mtemp", "C", "mem_temp_c")],
    "u": [("sm", "%", "gpu_busy_pct"), ("mem", "%", "mem_busy_pct"),
          ("enc", "%", None), ("dec", "%", None), ("jpg", "%", None), ("ofa", "%", None)],
    "c": [("mclk", "MHz", "memory_mhz"), ("pclk", "MHz", "graphics_mhz")],
    "m": [("fb", "MiB", "vram_used_mib"), ("bar1", "MiB", "bar1_used_mib"), ("ccpm", "MiB", None)],
    "v": [("viol", "%", None), ("thm", "bool", "thermal")],
    "e": [("sbecc", "errs", None), ("dbecc", "errs", None), ("pci", "errs", None)],
    "t": [("rxpci", "MB/s", None), ("txpci", "MB/s", None)],
}
PROCESS = {
    "u": [(heading, unit, None) for heading, unit, _ in DEVICE["u"]],
    "m": [("fb", "MiB", "used_memory"), ("ccpm", "MiB", None)],
}


def stream(out, cards, args, first):
    processes = args.mode == "pmon"
    metrics = PROCESS if processes else DEVICE
    fields = []
    if "D" in args.options:
        fields.append(("Date", "YYYYMMDD", "date"))
    if "T" in args.options:
        fields.append(("Time", "HH:MM:SS", "time"))
    fields.append(("gpu", "Idx", "index"))
    if processes:
        fields += [("pid", "#", "pid"), ("type", "-", "type")]
    for group in args.select:
        fields.extend(metrics[group])
    if processes:
        fields.append(("command", "name", "process_name"))
    writer = csv.writer(out, lineterminator="\n")

    def emit(values, heading=False):
        if args.csv:
            writer.writerow(values)
        else:
            cells = [str(value).rjust(max(len(title), len(unit), 6))
                     for value, (title, unit, _) in zip(values, fields)]
            print("# " if heading else "  ", "  ".join(cells), sep="", file=out)

    if first and args.header:
        emit([f[0] for f in fields], True)
        if args.units:
            emit([f[1] for f in fields], True)
    for data in cards:
        rows = data.get("apps") if processes else None
        for app in rows or [{}]:
            row = dict(data, **app)
            date, clock = data["timestamp"].split()
            row.update(date=date.replace("/", ""), time=clock[:8])
            if app:
                row["type"] = "C"
            if data.get("throttle_mask") is not None:
                row["thermal"] = int(bool(data["throttle_mask"] & 0x60))
            emit([row[key] if row.get(key) is not None else "-" for _, _, key in fields])
