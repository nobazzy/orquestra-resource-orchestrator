"""
monitor/state_collector.py
──────────────────────────
Agrega métricas de GPU, RAM e workload em um único SystemState.
Inclui temperatura da GPU e detecção automática de workload.
"""

import logging
import time
from dataclasses import dataclass, asdict
from typing import Optional

import yaml

from monitor.gpu_monitor import GPUMonitor, GPUMetrics
from monitor.ram_monitor import RAMMonitor, RAMMetrics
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
        temp_str = f" | {self.temperature_c:.0f}C" if self.temperature_c else ""
        return (
            f"VRAM {self.vram_percent:.0f}% ({self.vram_used_gb:.1f}/{self.vram_total_gb:.1f}GB) | "
            f"RAM {self.ram_percent:.0f}% | GPU {self.gpu_util:.0f}%{temp_str} | "
            f"batch {self.batch_time:.2f}s | throughput {self.throughput:.1f}/s | "
            f"workload={self.workload_name} ({self.workload_confidence:.0%})"
        )


class StateCollector:
    def __init__(self, config_path: str = "config.yaml"):
        self._config   = self._load_config(config_path)
        self._gpu      = GPUMonitor(device_index=0)
        self._ram      = RAMMonitor(total_gb_override=self._config["system"].get("ram_gb"))
        self._detector = WorkloadDetector(window_size=5)
        self._batch_time:     float = 0.0
        self._throughput:     float = 0.0
        self._offload_active: bool  = self._config["training"]["offload_device"] != "disable"
        self._injected: dict = {}
        logger.info("StateCollector inicializado.")

    @staticmethod
    def _load_config(path: str) -> dict:
        with open(path) as f:
            return yaml.safe_load(f)

    def update_training_metrics(self, batch_time: float, throughput: float, offload_active: Optional[bool] = None) -> None:
        self._batch_time = batch_time
        self._throughput = throughput
        if offload_active is not None:
            self._offload_active = offload_active

    def inject_telemetry(self, telemetry: dict) -> None:
        self._injected = telemetry
        self._batch_time     = telemetry.get("batch_time",     self._batch_time)
        self._throughput     = telemetry.get("throughput",     self._throughput)
        self._offload_active = telemetry.get("offload_active", self._offload_active)

    def collect(self) -> SystemState:
        gpu: GPUMetrics = self._gpu.read()
        ram: RAMMetrics = self._ram.read()

        vram_pct = self._injected.get("vram_percent", gpu.vram_percent)
        gpu_util = self._injected.get("gpu_util",     gpu.gpu_util)
        ram_pct  = self._injected.get("ram_percent",  ram.percent)
        temp_c   = self._injected.get("temperature_c", gpu.temperature_c)

        state_for_detection = {
            "vram_percent": vram_pct, "gpu_util": gpu_util,
            "ram_percent": ram_pct, "batch_time": self._batch_time,
            "throughput": self._throughput, "offload_active": self._offload_active,
        }
        profile: WorkloadProfile = self._detector.update(state_for_detection)

        state = SystemState(
            vram_used_gb=gpu.vram_used_gb, vram_percent=vram_pct,
            ram_percent=ram_pct, gpu_util=gpu_util,
            batch_time=self._batch_time, throughput=self._throughput,
            offload_active=self._offload_active, temperature_c=temp_c,
            workload_name=profile.name, workload_confidence=self._detector.confidence,
            vram_tolerance=profile.vram_tolerance,
            gpu_target_min=profile.gpu_target_min, gpu_target_max=profile.gpu_target_max,
            vram_total_gb=gpu.vram_total_gb, ram_used_gb=ram.used_gb,
            ram_total_gb=ram.total_gb, swap_percent=ram.swap_percent,
            gpu_available=gpu.available, timestamp=time.time(),
        )
        logger.debug(f"Estado coletado: {state.summary()}")
        return state

    def shutdown(self) -> None:
        self._gpu.shutdown()
        logger.info("StateCollector encerrado.")
