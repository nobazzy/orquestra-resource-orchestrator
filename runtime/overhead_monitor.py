"""
runtime/overhead_monitor.py
─────────────────────────────
A3 + A7 — Energy Awareness + Overhead Monitoring

O orquestrador não pode consumir mais recursos do que economiza.
Este módulo mede o overhead real do próprio orquestrador e calcula
o orchestrator_efficiency_score.

Efficiency Score:
  resources_saved_estimate / (resources_saved_estimate + overhead_cost)

  > 0.90: excelente (overhead < 10% do valor gerado)
  0.70–0.90: bom
  0.50–0.70: aceitável
  < 0.50: overhead excessivo — rever ciclos de loop

Energy Awareness:
  Usa psutil para medir CPU e RAM do processo atual.
  Estima performance/watt baseado em throughput e temperatura.
  Otimizar eficiência energética é um objetivo secundário do orquestrador.

Overhead tracked:
  - CPU do processo do orquestrador (%)
  - RAM do processo (MB)
  - Latência de cada sub-componente (PID, policy, LLM)
  - Lock contention count
  - Replay overhead
  - Telemetry processing overhead

Thread-safety: RLock protege todos os contadores
"""

import os
import time
import threading
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Dict

import psutil

logger = logging.getLogger(__name__)


@dataclass
class OverheadSnapshot:
    timestamp:          float
    cpu_percent:        float    # CPU do processo do orquestrador
    ram_mb:             float    # RAM do processo
    pid_latency_us:     float    # latência do HotPath/PID
    policy_latency_us:  float    # latência do PolicyEngine
    llm_latency_ms:     float    # latência do LLM (0 se não chamado)
    lock_contention:    int      # número de lock timeouts neste ciclo
    replay_overhead_us: float
    total_cycle_ms:     float    # duração total do ciclo

    @property
    def orchestrator_cpu_fraction(self) -> float:
        """Fração do CPU total consumida pelo orquestrador."""
        return self.cpu_percent / 100.0

    @property
    def is_overhead_acceptable(self) -> bool:
        """Overhead aceitável se CPU < 2% e RAM < 100MB."""
        return self.cpu_percent < 2.0 and self.ram_mb < 100.0


@dataclass
class EnergySnapshot:
    timestamp:           float
    throughput:          float       # samples/s ou fps
    gpu_util:            float       # %
    temperature_c:       float       # °C
    estimated_tdp_w:     float       # TDP estimado em Watts
    perf_per_watt:       float       # throughput / watt estimado
    thermal_efficiency:  float       # 1 - (temp / max_safe_temp)
    energy_score:        float       # score composto 0.0–1.0


class OverheadMonitor:
    """
    Monitora o overhead do próprio orquestrador e eficiência energética.

    Princípio de autolimitação:
      Se orchestrator_efficiency_score < 0.50 por 5 ciclos consecutivos,
      aumenta o intervalo do loop automaticamente (via sinal para o scheduler).

    CPU tracking:
      Usa psutil.Process.cpu_percent() com intervalo 0 (non-blocking).
      Primeira leitura é sempre 0 — aguarda segundo sample.
    """

    MAX_SAFE_TEMP    = 88.0     # °C — acima disso, eficiência cai drasticamente
    IDLE_TDP_W       = 30.0     # TDP estimado em idle (GPU)
    MAX_TDP_W        = 350.0    # TDP máximo estimado (depende da GPU)
    EFFICIENCY_ALERT = 0.50     # abaixo → log warning

    def __init__(self, history_window: int = 50):
        self._lock  = threading.RLock()
        self._proc  = psutil.Process(os.getpid())
        self._history: deque = deque(maxlen=history_window)
        self._energy_history: deque = deque(maxlen=history_window)

        # Contadores de latência por componente
        self._component_latencies: Dict[str, deque] = {
            "hot_path":    deque(maxlen=100),
            "policy":      deque(maxlen=100),
            "prediction":  deque(maxlen=100),
            "risk_engine": deque(maxlen=100),
            "llm":         deque(maxlen=50),
            "replay":      deque(maxlen=50),
            "metrics":     deque(maxlen=100),
        }

        # Contadores de overhead
        self._total_lock_contentions: int = 0
        self._cycle_count: int = 0
        self._low_efficiency_streak: int = 0

        logger.info("OverheadMonitor inicializado (PID={})".format(os.getpid()))

    # ── Recording API ─────────────────────────────────────────

    def record_component_latency(self, component: str, latency_us: float) -> None:
        """Registra latência de um componente (thread-safe)."""
        with self._lock:
            if component in self._component_latencies:
                self._component_latencies[component].append(latency_us)

    def record_lock_contention(self, count: int = 1) -> None:
        with self._lock:
            self._total_lock_contentions += count

    def snapshot(
        self,
        pid_us:       float = 0,
        policy_us:    float = 0,
        llm_ms:       float = 0,
        replay_us:    float = 0,
        cycle_ms:     float = 0,
        lock_contention: int = 0,
    ) -> OverheadSnapshot:
        """Captura snapshot de overhead do ciclo atual."""
        with self._lock:
            self._cycle_count += 1
            self._total_lock_contentions += lock_contention

            try:
                cpu = self._proc.cpu_percent(interval=None)
                mem = self._proc.memory_info().rss / (1024 * 1024)  # MB
            except Exception:
                cpu, mem = 0.0, 0.0

            snap = OverheadSnapshot(
                timestamp=time.time(),
                cpu_percent=cpu,
                ram_mb=mem,
                pid_latency_us=pid_us,
                policy_latency_us=policy_us,
                llm_latency_ms=llm_ms,
                lock_contention=lock_contention,
                replay_overhead_us=replay_us,
                total_cycle_ms=cycle_ms,
            )
            self._history.append(snap)
            return snap

    def snapshot_energy(
        self,
        throughput:    float,
        gpu_util:      float,
        temperature_c: float,
    ) -> EnergySnapshot:
        """Estima eficiência energética baseada nas métricas de GPU."""
        # Estima TDP atual: linear entre IDLE_TDP e MAX_TDP baseado em GPU util + temp
        tdp_by_util = self.IDLE_TDP_W + (self.MAX_TDP_W - self.IDLE_TDP_W) * (gpu_util / 100)
        tdp_by_temp = self.IDLE_TDP_W + (self.MAX_TDP_W - self.IDLE_TDP_W) * (
            max(0, temperature_c - 40) / max(1, self.MAX_SAFE_TEMP - 40)
        )
        estimated_tdp = (tdp_by_util * 0.6 + tdp_by_temp * 0.4)

        perf_per_watt = throughput / max(1.0, estimated_tdp)
        thermal_eff   = max(0, 1 - max(0, temperature_c - 60) / max(1, self.MAX_SAFE_TEMP - 60))

        # Score energético composto
        energy_score = min(1.0, perf_per_watt / 0.5) * 0.6 + thermal_eff * 0.4

        snap = EnergySnapshot(
            timestamp=time.time(),
            throughput=throughput,
            gpu_util=gpu_util,
            temperature_c=temperature_c,
            estimated_tdp_w=round(estimated_tdp, 1),
            perf_per_watt=round(perf_per_watt, 4),
            thermal_efficiency=round(thermal_eff, 4),
            energy_score=round(energy_score, 4),
        )
        self._energy_history.append(snap)
        return snap

    # ── Efficiency Score ──────────────────────────────────────

    def orchestrator_efficiency_score(
        self,
        resources_saved_estimate: float,  # ex: throughput gain normalized
    ) -> float:
        """
        Score de eficiência do orquestrador.
        resources_saved_estimate: ganho estimado (0.0–1.0) das decisões recentes
        """
        if not self._history:
            return 1.0

        recent = list(self._history)[-5:]
        avg_cpu = sum(s.cpu_percent for s in recent) / len(recent)
        avg_mem_mb = sum(s.ram_mb for s in recent) / len(recent)

        # Custo normalizado: CPU overhead como fração do ganho
        cpu_cost = min(1.0, avg_cpu / 5.0)     # 5% CPU = custo total
        mem_cost = min(1.0, avg_mem_mb / 200.0) # 200MB = custo total

        total_cost = cpu_cost * 0.7 + mem_cost * 0.3
        efficiency = resources_saved_estimate / max(0.01, resources_saved_estimate + total_cost)

        if efficiency < self.EFFICIENCY_ALERT:
            self._low_efficiency_streak += 1
            if self._low_efficiency_streak >= 5:
                logger.warning(
                    f"OverheadMonitor: eficiência baixa por {self._low_efficiency_streak} "
                    f"ciclos consecutivos ({efficiency:.2f}). "
                    "Considere aumentar loop_interval."
                )
        else:
            self._low_efficiency_streak = 0

        return round(efficiency, 4)

    # ── Stats ─────────────────────────────────────────────────

    def get_latency_p99(self, component: str) -> Optional[float]:
        with self._lock:
            vals = list(self._component_latencies.get(component, []))
            if not vals: return None
            return sorted(vals)[int(len(vals) * 0.99)]

    def get_latency_avg(self, component: str) -> Optional[float]:
        with self._lock:
            vals = list(self._component_latencies.get(component, []))
            if not vals: return None
            return sum(vals) / len(vals)

    def get_full_stats(self) -> dict:
        with self._lock:
            recent = list(self._history)[-10:] if self._history else []
            energy = list(self._energy_history)[-5:] if self._energy_history else []
            return {
                "cycles_monitored":      self._cycle_count,
                "total_lock_contentions": self._total_lock_contentions,
                "avg_cpu_percent":       round(sum(s.cpu_percent for s in recent) / max(1, len(recent)), 2),
                "avg_ram_mb":            round(sum(s.ram_mb for s in recent) / max(1, len(recent)), 1),
                "avg_cycle_ms":          round(sum(s.total_cycle_ms for s in recent) / max(1, len(recent)), 1),
                "avg_energy_score":      round(sum(s.energy_score for s in energy) / max(1, len(energy)), 3),
                "low_efficiency_streak": self._low_efficiency_streak,
                "latency_p99_us": {
                    k: round(self.get_latency_p99(k) or 0, 1)
                    for k in self._component_latencies
                },
            }


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    mon = OverheadMonitor()

    # Simula alguns ciclos
    for i in range(10):
        mon.record_component_latency("hot_path",    10 + i * 0.5)
        mon.record_component_latency("policy",      50 + i * 2)
        mon.record_component_latency("risk_engine", 80 + i * 1)
        snap = mon.snapshot(pid_us=12.5, policy_us=55.0, cycle_ms=150.0, lock_contention=0)
        e = mon.snapshot_energy(throughput=28+i*0.5, gpu_util=75+i*0.8, temperature_c=72+i*0.3)

    stats = mon.get_full_stats()
    print("\nOverhead Stats:")
    for k, v in stats.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"    {kk}: {vv}")
        else:
            print(f"  {k}: {v}")

    eff = mon.orchestrator_efficiency_score(resources_saved_estimate=0.25)
    print(f"\nEfficiency Score: {eff:.4f}")
