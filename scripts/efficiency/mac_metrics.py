"""macOS process resource accounting and system VM context for efficiency runs."""
from __future__ import annotations

import platform
import re
import subprocess
import sys
import tempfile
import time


def command_output(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        return {"command": command, "returncode": result.returncode,
                "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}


def parse_time_output(output):
    fields = {}
    for name, pattern in {
        "maximum_resident_set_size_bytes": r"^\s*(\d+)\s+maximum resident set size\s*$",
        "peak_memory_footprint_bytes": r"^\s*(\d+)\s+peak memory footprint\s*$",
        "page_reclaims": r"^\s*(\d+)\s+page reclaims\s*$",
        "page_faults": r"^\s*(\d+)\s+page faults\s*$",
        "swaps": r"^\s*(\d+)\s+swaps\s*$",
    }.items():
        match = re.search(pattern, output, re.MULTILINE)
        fields[name] = int(match[1]) if match else None
    return fields


def vm_snapshot():
    return {"vm_stat": command_output(["/usr/bin/vm_stat"]),
            "swapusage": command_output(["/usr/sbin/sysctl", "vm.swapusage"])}


def run_process(command, env):
    mac = sys.platform == "darwin"
    before = vm_snapshot() if mac else None
    started = time.perf_counter()
    # time -l reports the child process high-water marks, including model loading
    # and warmup. Phase-local peaks come from Mach task_info inside the runner.
    with tempfile.TemporaryFile(mode="w+") as log:
        result = subprocess.run((["/usr/bin/time", "-l"] if mac else []) + command,
                                env=env, stderr=log)
        elapsed = time.perf_counter() - started
        log.seek(0)
        output = log.read()
    sys.stderr.write(output)
    result.check_returncode()
    return {"runner_command": command, "process_wall_seconds": elapsed,
            "time_l": parse_time_output(output) if mac else None,
            "system_vm_before": before, "system_vm_after": vm_snapshot() if mac else None,
            "platform": platform.platform(), "architecture": platform.machine(),
            "hardware": command_output(["/usr/sbin/sysctl", "hw.model", "hw.memsize", "machdep.cpu.brand_string"]) if mac else None,
            "scope": "Whole runner lifetime including load, warmup and all repetitions; system VM snapshots include other apps"}
