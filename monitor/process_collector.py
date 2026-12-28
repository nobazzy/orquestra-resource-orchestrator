"""
monitor/process_collector.py
────────────────────────────
Coleta VRAM, RAM, CPU e tipo (compute/graphics) por processo no Windows/Linux.
Usa NVML (nvidia-ml-py) + Windows PDH (\\GPU Process Memory(*)\\Local Usage) + psutil.
"""

import ctypes
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import psutil

logger = logging.getLogger(__name__)

_PID_RE = re.compile(r"^pid_(\d+)(?:_|$)", re.IGNORECASE)
_PDH_FMT_LARGE = 0x00000400
_PDH_MORE_DATA = 0x800007D2
_NVML_MAX_VALID_VRAM = 1 << 60

DESKTOP_SHELL_PROCESSES = frozenset(
    {
        "dwm.exe",
        "explorer.exe",
        "shellexperiencehost.exe",
        "searchhost.exe",
        "startmenuexperiencehost.exe",
        "textinputhost.exe",
        "tabtip.exe",
        "crossdeviceresume.exe",
        "applicationframehost.exe",
        "lockapp.exe",
        "systemsettings.exe",
        "widgets.exe",
        "csrss.exe",
    }
)

BROWSER_UI_PROCESSES = frozenset(
    {
        "chrome.exe",
        "msedge.exe",
        "msedgewebview2.exe",
        "firefox.exe",
        "brave.exe",
        "opera.exe",
        "discord.exe",
        "spotify.exe",
        "code.exe",
        "antigravity.exe",
        "language_server_windows_x64.exe",
    }
)


@dataclass
class ProcessTelemetry:
    pid: int
    name: str
    kind: str                  # compute | graphics | compute+graphics | unknown
    vram_mb: float
    vram_percent: float
    ram_mb: float
    ram_percent: float
    cpu_percent: float
    gpu_util: Optional[float] = None
    temperature_c: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


def parse_pdh_gpu_instance(instance_name: str) -> Optional[int]:
    """Extrai o PID de instâncias PDH como 'pid_18656_luid_0x00000000_0x0000AEF4_phys_0'."""
    if not instance_name:
        return None
    match = _PID_RE.match(instance_name.strip())
    return int(match.group(1)) if match else None


def select_dominant_process(processes: List[ProcessTelemetry]) -> Optional[ProcessTelemetry]:
    """
    Seleciona o processo GPU dominante evitando ruído do compositor/shell do Windows
    sempre que houver uma aplicação real (compute ou gráfica) ativa na GPU.
    """
    if not processes:
        return None

    def _priority(proc: ProcessTelemetry) -> Tuple[int, int, int, float, float]:
        lname = proc.name.lower()
        non_shell = 0 if lname in DESKTOP_SHELL_PROCESSES else 1
        non_browser = 0 if lname in BROWSER_UI_PROCESSES else 1
        is_compute = 1 if "compute" in proc.kind and "graphics" not in proc.kind else 0
        return (non_shell, is_compute, non_browser, proc.vram_mb, proc.ram_mb)

    return max(processes, key=_priority)


class _WindowsPdhVramReader:
    """Leitor persistente via pdh.dll para '\\GPU Process Memory(*)\\Local Usage'."""

    COUNTER_PATH = r"\GPU Process Memory(*)\Local Usage"

    def __init__(self) -> None:
        self._pdh = None
        self._query = None
        self._counter = None
        self._wintypes = None
        self._item_struct = None
        self._available = False
        if sys.platform == "win32":
            self._init_pdh()

    def _init_pdh(self) -> None:
        from ctypes import wintypes

        class PDH_FMT_COUNTERVALUE(ctypes.Structure):
            class _U(ctypes.Union):
                _fields_ = [
                    ("longValue", ctypes.c_long),
                    ("doubleValue", ctypes.c_double),
                    ("largeValue", ctypes.c_longlong),
                ]

            _fields_ = [
                ("CStatus", wintypes.DWORD),
                ("_pad", wintypes.DWORD),
                ("u", _U),
            ]

        class PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
            _fields_ = [
                ("szName", wintypes.LPWSTR),
                ("FmtValue", PDH_FMT_COUNTERVALUE),
            ]

        try:
            pdh = ctypes.WinDLL("pdh")
            for fn_name in (
                "PdhOpenQueryW",
                "PdhAddEnglishCounterW",
                "PdhCollectQueryData",
                "PdhGetFormattedCounterArrayW",
                "PdhCloseQuery",
            ):
                getattr(pdh, fn_name).restype = wintypes.DWORD
            query = wintypes.HANDLE()
            counter = wintypes.HANDLE()
            if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
                return
            if pdh.PdhAddEnglishCounterW(query, self.COUNTER_PATH, 0, ctypes.byref(counter)) != 0:
                pdh.PdhCloseQuery(query)
                return
            pdh.PdhCollectQueryData(query)
            self._pdh = pdh
            self._query = query
            self._counter = counter
            self._wintypes = wintypes
            self._item_struct = PDH_FMT_COUNTERVALUE_ITEM_W
            self._available = True
        except Exception as e:
            logger.debug(f"PDH GPU counter indisponível: {e}")
            self.close()

    @property
    def available(self) -> bool:
        return self._available

    def read_vram_mb_by_pid(self) -> Dict[int, float]:
        if not self._available:
            return {}
        wintypes = self._wintypes
        if self._pdh.PdhCollectQueryData(self._query) != 0:
            return {}

        buf_size = wintypes.DWORD(0)
        item_count = wintypes.DWORD(0)
        rc = self._pdh.PdhGetFormattedCounterArrayW(
            self._counter, _PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), None
        )
        if rc not in (0, _PDH_MORE_DATA) or buf_size.value == 0:
            return {}

        buf = ctypes.create_string_buffer(buf_size.value)
        rc = self._pdh.PdhGetFormattedCounterArrayW(
            self._counter, _PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), buf
        )
        if rc != 0:
            return {}

        items = ctypes.cast(buf, ctypes.POINTER(self._item_struct))
        by_pid: Dict[int, float] = {}
        for i in range(item_count.value):
            val = items[i].FmtValue.u.largeValue
            if val <= 0 or items[i].FmtValue.CStatus not in (0, 1):
                continue
            pid = parse_pdh_gpu_instance(items[i].szName or "")
            if pid and pid > 0:
                by_pid[pid] = round(by_pid.get(pid, 0.0) + (val / (1024 ** 2)), 2)
        return by_pid

    def close(self) -> None:
        if self._pdh is not None and self._query is not None:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except Exception:
                pass
        self._query = None
        self._counter = None
        self._available = False


class ProcessCollector:
    """
    Coleta telemetria por processo (VRAM, RAM, CPU, utilização GPU) sem depender
    de cliente externo empurrando métricas.
    """

    def __init__(
        self,
        gpu_monitor=None,
        pdh_reader: Optional[Callable[[], Dict[int, float]]] = None,
        max_processes: int = 10,
    ):
        self._gpu = gpu_monitor
        self._pdh_handle = _WindowsPdhVramReader() if pdh_reader is None else None
        self._pdh_reader = pdh_reader or self._pdh_handle.read_vram_mb_by_pid
        self._max_processes = max_processes
        self._proc_cache: Dict[int, psutil.Process] = {}
        self._last_util_ts_us = int((time.time() - 2) * 1_000_000)

    def collect(
        self,
        vram_total_gb: float = 8.0,
        temperature_c: Optional[float] = None,
    ) -> Tuple[List[ProcessTelemetry], Optional[ProcessTelemetry]]:
        vram_total_mb = max(vram_total_gb * 1024.0, 1.0)
        nvml_info = self._read_nvml_processes()
        pdh_vram = self._safe_read_pdh()

        all_pids = set(nvml_info.keys()) | set(pdh_vram.keys())
        self._prune_cache(all_pids)

        entries: List[ProcessTelemetry] = []
        for pid in all_pids:
            if pid <= 0:
                continue
            meta = nvml_info.get(pid, {})
            kind = self._merge_kind(meta.get("compute", False), meta.get("graphics", False))

            nvml_mb = meta.get("vram_mb")
            vram_mb = nvml_mb if nvml_mb is not None else pdh_vram.get(pid, 0.0)
            vram_mb = round(float(vram_mb), 2)
            vram_pct = round((vram_mb / vram_total_mb) * 100.0, 2)

            os_stats = self._read_os_process(pid)
            if os_stats is None:
                continue

            entries.append(
                ProcessTelemetry(
                    pid=pid,
                    name=os_stats["name"],
                    kind=kind,
                    vram_mb=vram_mb,
                    vram_percent=vram_pct,
                    ram_mb=os_stats["ram_mb"],
                    ram_percent=os_stats["ram_percent"],
                    cpu_percent=os_stats["cpu_percent"],
                    gpu_util=meta.get("gpu_util"),
                    temperature_c=temperature_c,
                )
            )

        entries.sort(key=lambda p: (p.vram_mb, p.ram_mb), reverse=True)
        dominant = select_dominant_process(entries)
        return entries[: self._max_processes], dominant

    def _safe_read_pdh(self) -> Dict[int, float]:
        try:
            return self._pdh_reader() or {}
        except Exception as e:
            logger.debug(f"Erro ao ler PDH GPU: {e}")
            return {}

    def _read_nvml_processes(self) -> Dict[int, dict]:
        if not self._gpu or not self._gpu.nvml_available or self._gpu.handle is None:
            return {}
        pynvml = self._gpu._nvml
        handle = self._gpu.handle
        info: Dict[int, dict] = {}

        def _ingest(items: list, key: str) -> None:
            for item in items:
                pid = int(item.pid)
                entry = info.setdefault(pid, {"compute": False, "graphics": False, "vram_mb": None, "gpu_util": None})
                entry[key] = True
                raw = getattr(item, "usedGpuMemory", None)
                if isinstance(raw, int) and 0 <= raw < _NVML_MAX_VALID_VRAM:
                    mb = round(raw / (1024 ** 2), 2)
                    entry["vram_mb"] = max(entry["vram_mb"] or 0.0, mb)

        try:
            _ingest(pynvml.nvmlDeviceGetComputeRunningProcesses(handle), "compute")
        except Exception:
            pass
        try:
            _ingest(pynvml.nvmlDeviceGetGraphicsRunningProcesses(handle), "graphics")
        except Exception:
            pass

        try:
            samples = pynvml.nvmlDeviceGetProcessUtilization(handle, self._last_util_ts_us)
            max_ts = self._last_util_ts_us
            for s in samples or []:
                pid = int(s.pid)
                if pid in info:
                    prev = info[pid].get("gpu_util") or 0.0
                    info[pid]["gpu_util"] = max(prev, float(s.smUtil))
                if getattr(s, "timeStamp", 0) > max_ts:
                    max_ts = int(s.timeStamp)
            self._last_util_ts_us = max(max_ts, int((time.time() - 2) * 1_000_000))
        except Exception:
            self._last_util_ts_us = int((time.time() - 2) * 1_000_000)

        return info

    def _read_os_process(self, pid: int) -> Optional[dict]:
        proc = self._proc_cache.get(pid)
        try:
            if proc is None:
                proc = psutil.Process(pid)
                proc.cpu_percent(interval=None)  # priming non-blocking
                self._proc_cache[pid] = proc
            with proc.oneshot():
                name = proc.name()
                rss_mb = round(proc.memory_info().rss / (1024 ** 2), 2)
                ram_pct = round(proc.memory_percent(), 2)
                cpu_pct = round(proc.cpu_percent(interval=None), 1)
            return {"name": name, "ram_mb": rss_mb, "ram_percent": ram_pct, "cpu_percent": cpu_pct}
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            self._proc_cache.pop(pid, None)
            return None
        except psutil.AccessDenied:
            return {"name": f"pid:{pid}", "ram_mb": 0.0, "ram_percent": 0.0, "cpu_percent": 0.0}

    def _prune_cache(self, active_pids: set) -> None:
        stale = [pid for pid in self._proc_cache if pid not in active_pids]
        for pid in stale:
            self._proc_cache.pop(pid, None)

    @staticmethod
    def _merge_kind(compute: bool, graphics: bool) -> str:
        if compute and graphics:
            return "compute+graphics"
        if compute:
            return "compute"
        if graphics:
            return "graphics"
        return "unknown"

    def shutdown(self) -> None:
        if self._pdh_handle is not None:
            self._pdh_handle.close()
        self._proc_cache.clear()
