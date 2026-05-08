"""
observability/metrics.py
─────────────────────────
Camada de observabilidade — exporta métricas no formato Prometheus.

Sem dependência de prometheus_client para manter zero deps extras.
Gera o formato text exposition que Prometheus entende nativamente.
Um scraper em /metrics (HTTP) ou um arquivo .prom é suficiente.

Uso:
  metrics = MetricsRegistry()
  metrics.gauge("vram_percent", 87.5, labels={"workload":"gaming"})
  metrics.counter("decisions_total", 1)
  print(metrics.to_prometheus())   # formato text exposition
  metrics.export_to_file("logs/metrics.prom")
"""

import time
import logging
import os
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict

logger = logging.getLogger(__name__)


@dataclass
class MetricSample:
    name:      str
    value:     float
    labels:    dict
    timestamp: float = field(default_factory=time.time)
    help_text: str = ""
    metric_type: str = "gauge"   # gauge | counter | histogram


class MetricsRegistry:
    """
    Registro central de métricas no estilo Prometheus.

    Métricas exportadas pelo MEM ORCHESTRATOR:
      Gauges (valor atual):
        mem_orch_vram_percent          VRAM atual em %
        mem_orch_ram_percent           RAM atual em %
        mem_orch_gpu_util              Utilização GPU em %
        mem_orch_temperature_c         Temperatura GPU em °C
        mem_orch_batch_size            batch_size atual
        mem_orch_grad_accum            gradient_accumulation_steps atual
        mem_orch_throughput            samples/s ou fps atual
        mem_orch_batch_time_s          tempo de batch em segundos
        mem_orch_prediction_eta_s      ETA para próximo breach (seconds)
        mem_orch_pid_vram_error        erro do controlador PID VRAM
        mem_orch_policy_avg_score      score médio das políticas aprendidas
        mem_orch_llm_efficiency        % de ciclos sem chamar o LLM

      Counters (acumulativos):
        mem_orch_decisions_total       total de decisões tomadas
        mem_orch_actions_applied_total ações aplicadas com sucesso
        mem_orch_actions_skipped_total ações bloqueadas pelo guard
        mem_orch_llm_calls_total       chamadas ao LLM supervisor
        mem_orch_llm_cycles_saved      ciclos em que LLM foi dispensado
        mem_orch_rollbacks_total       rollbacks executados
        mem_orch_emergency_actions     ações de emergência (bypass LLM)
        mem_orch_improved_total        decisões classificadas como improved
        mem_orch_worse_total           decisões classificadas como worse

      Histograms:
        mem_orch_decision_latency_us   latência de decisão em microsegundos
        mem_orch_llm_latency_ms        latência do LLM em millisegundos
    """

    NAMESPACE = "mem_orch"

    def __init__(self):
        self._gauges:   dict[str, MetricSample]      = {}
        self._counters: dict[str, float]             = defaultdict(float)
        self._histograms: dict[str, list]            = defaultdict(list)
        self._help:     dict[str, str]               = {}
        self._labels:   dict[str, dict]              = {}
        self._start_time = time.time()
        self._register_help()

    def _register_help(self):
        helps = {
            "vram_percent":          "VRAM utilization percentage",
            "ram_percent":           "System RAM utilization percentage",
            "gpu_util":              "GPU compute utilization percentage",
            "temperature_c":         "GPU temperature in Celsius",
            "batch_size":            "Current training batch size",
            "grad_accum":            "Current gradient accumulation steps",
            "throughput":            "Current throughput (samples/s or fps)",
            "batch_time_s":          "Current batch processing time in seconds",
            "prediction_eta_s":      "Estimated seconds until next metric breach",
            "pid_vram_error":        "PID controller VRAM error signal",
            "policy_avg_score":      "Average score of learned policies",
            "llm_efficiency":        "Fraction of cycles where LLM was not needed",
            "decisions_total":       "Total orchestrator decisions made",
            "actions_applied_total": "Total actions successfully applied",
            "actions_skipped_total": "Total actions blocked by safety guard",
            "llm_calls_total":       "Total LLM supervisor API calls",
            "llm_cycles_saved":      "Total cycles where LLM was bypassed",
            "rollbacks_total":       "Total parameter rollbacks executed",
            "emergency_actions":     "Total emergency actions (bypass LLM)",
            "improved_total":        "Total decisions classified as improved",
            "worse_total":           "Total decisions classified as worse",
            "decision_latency_us":   "Decision latency in microseconds",
            "llm_latency_ms":        "LLM API call latency in milliseconds",
        }
        self._help = {f"{self.NAMESPACE}_{k}": v for k, v in helps.items()}

    # ── Writers ───────────────────────────────────────────────

    def gauge(self, name: str, value: float, labels: Optional[dict] = None) -> None:
        full = f"{self.NAMESPACE}_{name}"
        self._gauges[full] = MetricSample(
            name=full, value=value,
            labels=labels or {}, metric_type="gauge",
        )

    def counter(self, name: str, increment: float = 1.0, labels: Optional[dict] = None) -> None:
        full = f"{self.NAMESPACE}_{name}"
        self._counters[full] += increment
        self._labels[full] = labels or {}

    def histogram(self, name: str, value: float) -> None:
        full = f"{self.NAMESPACE}_{name}"
        self._histograms[full].append(value)
        if len(self._histograms[full]) > 1000:
            self._histograms[full] = self._histograms[full][-500:]

    def observe_latency(self, name: str, latency_us: float) -> None:
        self.histogram(name, latency_us)

    # ── Bulk update from system state ─────────────────────────

    def update_from_state(self, state: dict, workload: str = "unknown") -> None:
        """Atualiza todos os gauges de estado em uma chamada."""
        lbl = {"workload": workload}
        self.gauge("vram_percent",  state.get("vram_percent",  0), lbl)
        self.gauge("ram_percent",   state.get("ram_percent",   0), lbl)
        self.gauge("gpu_util",      state.get("gpu_util",      0), lbl)
        self.gauge("throughput",    state.get("throughput",    0), lbl)
        self.gauge("batch_time_s",  state.get("batch_time",    0), lbl)
        if state.get("temperature_c"):
            self.gauge("temperature_c", state["temperature_c"], lbl)

    def update_from_params(self, params) -> None:
        """Atualiza gauges de parâmetros de treinamento."""
        self.gauge("batch_size", params.batch_size)
        self.gauge("grad_accum", params.gradient_accumulation_steps)

    def update_from_prediction(self, features: dict) -> None:
        """Atualiza métricas preditivas."""
        eta = features.get("vram_eta_breach_s")
        if eta is not None:
            self.gauge("prediction_eta_s", eta)
        pid_err = features.get("vram_trend_per_s", 0)
        self.gauge("pid_vram_error", pid_err)

    def update_from_policy(self, stats: dict) -> None:
        self.gauge("policy_avg_score", stats.get("avg_score", 0))

    def update_llm_efficiency(self, calls: int, saved: int) -> None:
        total = calls + saved
        eff   = saved / total if total > 0 else 1.0
        self.gauge("llm_efficiency", eff)

    # ── Exportação ────────────────────────────────────────────

    def to_prometheus(self) -> str:
        """Gera texto no formato Prometheus text exposition."""
        lines = []
        lines.append(f"# HELP {self.NAMESPACE}_uptime_seconds Orchestrator uptime in seconds")
        lines.append(f"# TYPE {self.NAMESPACE}_uptime_seconds gauge")
        lines.append(f"{self.NAMESPACE}_uptime_seconds {time.time() - self._start_time:.1f}")
        lines.append("")

        # Gauges
        for name, sample in self._gauges.items():
            help_text = self._help.get(name, name)
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
            label_str = self._format_labels(sample.labels)
            lines.append(f"{name}{label_str} {sample.value:.6g} {int(sample.timestamp*1000)}")
            lines.append("")

        # Counters
        for name, value in self._counters.items():
            help_text = self._help.get(name, name)
            labels    = self._labels.get(name, {})
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} counter")
            label_str = self._format_labels(labels)
            lines.append(f"{name}_total{label_str} {value:.0f}")
            lines.append("")

        # Histograms (simplificado — percentis)
        for name, values in self._histograms.items():
            if not values:
                continue
            help_text = self._help.get(name, name)
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} histogram")
            sorted_v = sorted(values)
            n = len(sorted_v)
            quantiles = {
                "0.5":  sorted_v[int(n*0.50)],
                "0.9":  sorted_v[int(n*0.90)],
                "0.95": sorted_v[int(n*0.95)],
                "0.99": sorted_v[int(n*0.99)],
            }
            for q, v in quantiles.items():
                lines.append(f'{name}{{quantile="{q}"}} {v:.4g}')
            lines.append(f"{name}_sum {sum(values):.4g}")
            lines.append(f"{name}_count {n}")
            lines.append("")

        return "\n".join(lines)

    def export_to_file(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        try:
            with open(path, "w") as f:
                f.write(self.to_prometheus())
        except Exception as e:
            logger.error(f"Metrics: erro ao exportar: {e}")

    def snapshot(self) -> dict:
        """Snapshot JSON para dashboard ou logging."""
        return {
            "gauges":   {k: v.value for k, v in self._gauges.items()},
            "counters": dict(self._counters),
            "histogram_p99": {
                k: sorted(v)[int(len(v)*0.99)] if v else 0
                for k, v in self._histograms.items()
            },
        }

    @staticmethod
    def _format_labels(labels: dict) -> str:
        if not labels:
            return ""
        parts = [f'{k}="{v}"' for k, v in labels.items()]
        return "{" + ",".join(parts) + "}"


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    reg = MetricsRegistry()

    # Simula alguns updates
    reg.update_from_state(
        {"vram_percent":87,"ram_percent":62,"gpu_util":88,
         "throughput":28,"batch_time":0.9,"temperature_c":76},
        workload="scientific"
    )
    reg.counter("decisions_total")
    reg.counter("actions_applied_total", 2)
    reg.counter("llm_calls_total")
    reg.counter("llm_cycles_saved", 4)
    reg.observe_latency("decision_latency_us", 8.4)
    reg.observe_latency("decision_latency_us", 11.2)
    reg.observe_latency("llm_latency_ms", 920.0)
    reg.gauge("batch_size", 4)
    reg.gauge("grad_accum", 8)
    reg.update_llm_efficiency(calls=1, saved=4)

    print(reg.to_prometheus())
    reg.export_to_file("logs/metrics.prom")
    print("\nSnapshot:", reg.snapshot())
