"""
monitor/state_collector.py
──────────────────────────
Agrega métricas de GPU, RAM, processos locais e workload em um único SystemState.
Alimenta o WorkloadDetector localmente sem depender de cliente externo.
"""

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import yaml

from monitor.gpu_monitor import GPUMetrics, GPUMonitor
from monitor.process_collector import ProcessCollector
from monitor.ram_monitor import RAMMetrics, RAMMonitor
from monitor.workload_detector import WorkloadDetector, WorkloadProfile

logger = logging.getLogger(__name__)


@dataclass
class SystemState:
    vram_used_gb:        float
    vram_percent:        float
    ram_percent:         float
    gpu_util:            float
    batch_time:          float
    throughput:          float
    offload_active:      bool
    temperature_c:       Optional[float]
    workload_name:       str
    workload_confidence: float
    vram_tolerance:      float
    gpu_target_min:      float
    gpu_target_max:      float
    vram_total_gb:       float
    ram_used_gb:         float
    ram_total_gb:        float
    swap_percent:        float
    gpu_available:       bool
    timestamp:           float
    processes:           List[dict] = field(default_factory=list)
    process_count:       int = 0
    dominant_process:    Optional[dict] = None
    collector_overhead_ms: float = 0.0

    def to_llm_payload(self) -> dict:
        payload = {
            "vram_used_gb":   self.vram_used_gb,
            "vram_percent":   self.vram_percent,
            "ram_percent":    self.ram_percent,
            "gpu_util":       self.gpu_util,
            "batch_time":     self.batch_time,
            "throughput":     self.throughput,
            "offload_active": self.offload_active,
        }
        if self.temperature_c is not None:
            payload["temperature_c"] = self.temperature_c
        if self.dominant_process is not None:
            payload["dominant_process"] = self.dominant_process
        payload["process_count"] = self.process_count
        payload["workload"] = {
            "name":           self.workload_name,
            "confidence":     self.workload_confidence,
            "vram_tolerance": self.vram_tolerance,
            "gpu_target_min": self.gpu_target_min,
            "gpu_target_max": self.gpu_target_max,
        }
        return payload

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        temp_str = f" | {self.temperature_c:.0f}C" if self.temperature_c is not None else ""
        proc_str = (
            f" | top={self.dominant_process['name']}({self.dominant_process['vram_mb']:.0f}MB)"
            if self.dominant_process
            else ""
        )
        return (
            f"VRAM {self.vram_percent:.0f}% ({self.vram_used_gb:.1f}/{self.vram_total_gb:.1f}GB) | "
            f"RAM {self.ram_percent:.0f}% | GPU {self.gpu_util:.0f}%{temp_str} | "
            f"procs={self.process_count}{proc_str} | "
            f"workload={self.workload_name} ({self.workload_confidence:.0%}) | "
            f"overhead={self.collector_overhead_ms:.2f}ms"
        )


class StateCollector:
    def __init__(
        self,
        config_path: str = "config.yaml",
        collect_processes: bool = True,
        process_collector: Optional[ProcessCollector] = None,
    ):
        self._config = self._load_config(config_path)
        self._gpu = GPUMonitor(device_index=0)
        self._ram = RAMMonitor(total_gb_override=self._config["system"].get("ram_gb"))
        self._detector = WorkloadDetector(window_size=5)
        self._collect_processes = collect_processes
        self._process_collector = process_collector or (
            ProcessCollector(gpu_monitor=self._gpu) if collect_processes else None
        )
        self._batch_time: float = 0.0
        self._throughput: float = 0.0
        self._offload_active: bool = self._config["training"]["offload_device"] != "disable"
        self._injected: dict = {}
        self._external_metrics_active: bool = False
        self._overhead_samples_ms: List[float] = []
        logger.info("StateCollector inicializado.")

    @staticmethod
    def _load_config(path: str) -> dict:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)

    def update_training_metrics(self, batch_time: float, throughput: float, offload_active: Optional[bool] = None) -> None:
        self._batch_time = batch_time
        self._throughput = throughput
        self._external_metrics_active = True
        if offload_active is not None:
            self._offload_active = offload_active

    def inject_telemetry(self, telemetry: dict) -> None:
        self._injected = telemetry
        if "batch_time" in telemetry or "throughput" in telemetry:
            self._external_metrics_active = True
        self._batch_time = telemetry.get("batch_time", self._batch_time)
        self._throughput = telemetry.get("throughput", self._throughput)
        self._offload_active = telemetry.get("offload_active", self._offload_active)

    def collect(self) -> SystemState:
        t0 = time.perf_counter()
        gpu: GPUMetrics = self._gpu.read()
        ram: RAMMetrics = self._ram.read()

        vram_pct = self._injected.get("vram_percent", gpu.vram_percent)
        gpu_util = self._injected.get("gpu_util", gpu.gpu_util)
        ram_pct = self._injected.get("ram_percent", ram.percent)
        temp_c = self._injected.get("temperature_c", gpu.temperature_c)

        proc_dicts: List[dict] = []
        dom_dict: Optional[dict] = None
        if self._process_collector is not None:
            procs, dominant = self._process_collector.collect(
                vram_total_gb=gpu.vram_total_gb,
                temperature_c=temp_c,
            )
            proc_dicts = [p.to_dict() for p in procs]
            dom_dict = dominant.to_dict() if dominant is not None else None

        if self._external_metrics_active:
            state_for_detection = {
                "vram_percent": vram_pct,
                "gpu_util": gpu_util,
                "ram_percent": ram_pct,
                "batch_time": self._batch_time,
                "throughput": self._throughput,
                "offload_active": self._offload_active,
            }
        else:
            state_for_detection = {
                "vram_percent": vram_pct,
                "gpu_util": gpu_util,
                "ram_percent": ram_pct,
                "offload_active": self._offload_active,
                "local_passive": True,
                "dominant_process": dom_dict,
                "processes": proc_dicts,
            }

        profile: WorkloadProfile = self._detector.update(state_for_detection)
        overhead_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._overhead_samples_ms.append(overhead_ms)

        state = SystemState(
            vram_used_gb=gpu.vram_used_gb,
            vram_percent=vram_pct,
            ram_percent=ram_pct,
            gpu_util=gpu_util,
            batch_time=self._batch_time,
            throughput=self._throughput,
            offload_active=self._offload_active,
            temperature_c=temp_c,
            workload_name=profile.name,
            workload_confidence=self._detector.confidence,
            vram_tolerance=profile.vram_tolerance,
            gpu_target_min=profile.gpu_target_min,
            gpu_target_max=profile.gpu_target_max,
            vram_total_gb=gpu.vram_total_gb,
            ram_used_gb=ram.used_gb,
            ram_total_gb=ram.total_gb,
            swap_percent=ram.swap_percent,
            gpu_available=gpu.available,
            timestamp=time.time(),
            processes=proc_dicts,
            process_count=len(proc_dicts),
            dominant_process=dom_dict,
            collector_overhead_ms=overhead_ms,
        )
        logger.debug(f"Estado coletado: {state.summary()}")
        return state

    def overhead_stats(self) -> dict:
        if not self._overhead_samples_ms:
            return {"samples": 0, "last_ms": 0.0, "avg_ms": 0.0, "max_ms": 0.0}
        return {
            "samples": len(self._overhead_samples_ms),
            "last_ms": self._overhead_samples_ms[-1],
            "avg_ms": round(sum(self._overhead_samples_ms) / len(self._overhead_samples_ms), 3),
            "max_ms": max(self._overhead_samples_ms),
        }

    def shutdown(self) -> None:
        if self._process_collector is not None:
            self._process_collector.shutdown()
        self._gpu.shutdown()
        logger.info("StateCollector encerrado.")
