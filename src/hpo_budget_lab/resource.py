"""Conservative Windows admission monitor; never signals a foreign process."""

import ctypes
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .records import append_json


def configure_worker(affinity):
    if type(affinity) is not int or not 0 <= affinity < min(os.cpu_count() or 1, 64):
        raise ValueError("invalid CPU affinity")
    if os.name != "nt":
        raise ValueError("M1b resource protocol is Windows-only")
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.GetCurrentProcess.restype = wintypes.HANDLE
    api.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    api.GetProcessAffinityMask.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    api.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    api.GetPriorityClass.argtypes = [wintypes.HANDLE]
    process = api.GetCurrentProcess()
    if not api.SetProcessAffinityMask(process, 1 << affinity):
        raise OSError(ctypes.get_last_error(), "SetProcessAffinityMask")
    if not api.SetPriorityClass(process, 0x4000):
        raise OSError(ctypes.get_last_error(), "SetPriorityClass")
    actual, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not api.GetProcessAffinityMask(process, ctypes.byref(actual), ctypes.byref(system)):
        raise OSError(ctypes.get_last_error(), "GetProcessAffinityMask")
    priority = api.GetPriorityClass(process)
    if actual.value != 1 << affinity or priority != 0x4000:
        raise ValueError("effective process settings mismatch")
    return {"pid": os.getpid(), "affinity_mask": actual.value, "priority_class": priority}


def collect_resources():
    """CPU counters and compute classification only; command lines never leave collector."""
    if os.name != "nt":
        raise ValueError("Windows collector required")
    script = r"""
$ErrorActionPreference='Stop'
$items=@(Get-CimInstance Win32_Process)
$owned=[Collections.Generic.HashSet[int]]::new()
[void]$owned.Add(OWNER_PID)
$selfItem=$items | Where-Object ProcessId -eq OWNER_PID
$launcher=$items | Where-Object ProcessId -eq $selfItem.ParentProcessId
$firstToken='^\s*("[^"]*"|\S+)\s*'
if($launcher -and $launcher.ExecutablePath -eq 'LAUNCHER_PATH' -and
 $launcher.CommandLine -and
 ($launcher.CommandLine -replace $firstToken,'') -eq
 ($selfItem.CommandLine -replace $firstToken,'')){
 [void]$owned.Add([int]$launcher.ProcessId)
}
do {
 $changed=$false
 foreach($item in $items){
  if($owned.Contains([int]$item.ParentProcessId) -and $owned.Add([int]$item.ProcessId)){
   $changed=$true
  }
 }
} while($changed)
$rows=@(foreach($item in $items){
 if($item.ProcessId -eq 0 -or $owned.Contains([int]$item.ProcessId)){continue}
 $compute=$item.Name -match '^(python(w)?|pytest|uv|nvcc|gcc|clang|rustc|cargo|wsl|vmmem.*)\.exe$'
 if($item.Name -match '^(node|docker)\.exe$' -and
    $item.CommandLine -match 'test|train|bench|build|eval'){ $compute=$true }
 [pscustomobject]@{pid=[int]$item.ProcessId;born=$item.CreationDate.ToUniversalTime().ToString('o');
 name=$item.Name;cpu=([double]$item.KernelModeTime+[double]$item.UserModeTime)/1e7;compute=[bool]$compute}
})
ConvertTo-Json -InputObject $rows -Depth 3 -Compress
""".replace("OWNER_PID", str(os.getpid())).replace(
        "LAUNCHER_PATH", sys.executable.replace("'", "''")
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=8,
        creationflags=0x08000000,
        check=True,
    )
    rows = json.loads(result.stdout)
    if not isinstance(rows, list) or not rows:
        raise ValueError("missing process inventory")
    return {"time": time.time(), "processes": rows}


def assess(previous, current):
    if not isinstance(current.get("processes"), list) or not math.isfinite(current["time"]):
        raise ValueError("invalid resource sample")
    old = {(p["pid"], p["born"]): p for p in previous["processes"]} if previous else {}
    interval = current["time"] - previous["time"] if previous else None
    if interval is not None and interval <= 0:
        raise ValueError("nonmonotonic resource samples")
    reasons = []
    for p in current["processes"]:
        if not math.isfinite(p["cpu"]) or p["cpu"] < 0 or type(p["compute"]) is not bool:
            raise ValueError("invalid process counters")
        before = old.get((p["pid"], p["born"]))
        if p["compute"]:
            reasons.append(f"compute process {p['pid']}")
        elif before and (p["cpu"] - before["cpu"]) / interval > 0.2:
            reasons.append(f"busy process {p['pid']}")
    return reasons


def validate_clearance(clearance, campaign_hash):
    now = time.time()
    if (
        clearance.get("campaign_sha256") != campaign_hash
        or not now - 300 <= clearance.get("created", 0) <= now
        or not now < clearance.get("expires", 0) <= clearance["created"] + 15300
        or type(clearance.get("affinity")) is not int
        or not 0 <= clearance["affinity"] < min(os.cpu_count() or 1, 64)
        or not clearance.get("sessions")
        or any(
            not s.get("id") or s.get("clear") is not True or not s.get("evidence")
            for s in clearance["sessions"]
        )
    ):
        raise ValueError("missing, stale, conflicting or mismatched resource clearance")


class ResourceGuard:
    """Background collector cannot delay the supervisor's monotonic hard deadline."""

    def __init__(self, clearance, campaign_hash, directory):
        validate_clearance(clearance, campaign_hash)
        self.clearance = clearance
        self.path = Path(directory) / "resources.jsonl"
        self.last_success = 0.0
        self.previous = None
        self.reasons = ["no resource evidence"]
        self.failed = False
        self.stop = threading.Event()
        self.thread = None

    def record(self, sample):
        reasons = assess(self.previous, sample)
        append_json(self.path, {**sample, "reasons": reasons})
        self.previous = sample
        self.reasons = reasons
        self.failed = self.failed or bool(reasons)
        self.last_success = time.monotonic()

    def check(self):
        return (
            not self.failed
            and not self.reasons
            and time.monotonic() - self.last_success <= 12
            and time.time() < self.clearance["expires"]
        )

    def start(self):
        self.record(collect_resources())
        if not self.check():
            return
        time.sleep(1)
        self.record(collect_resources())
        if self.check():
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _loop(self):
        while not self.stop.wait(3):
            try:
                self.record(collect_resources())
            except Exception as exc:
                self.failed = True
                self.reasons = [f"collector failed: {type(exc).__name__}"]
                append_json(self.path, {"time": time.time(), "reasons": self.reasons})
                return

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=10)
