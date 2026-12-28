"""
observability/v2/tracing.py
─────────────────────────────
A6 — Observability V2

Adiciona tracing distribuído, correlation IDs e decision timeline
ao sistema de observabilidade existente.

Conceito:
  Cada ciclo do orquestrador gera um trace_id único.
  Cada componente que age naquele ciclo registra um span com:
    - trace_id (identifica o ciclo)
    - span_id  (identifica o componente)
    - parent_span_id (hierarquia de chamadas)
    - latência
    - metadata (risk_score, workload, etc.)

  Ao final do ciclo, o trace completo pode ser:
    - Exportado para Jaeger/Zipkin (via JSON)
    - Salvo em disco para replay
    - Analisado para latency heatmaps

Decision Timeline:
  Sequência temporal de todas as decisões com quem as tomou,
  quando, e qual foi o resultado. Permite visualizar:
    "hot_path agiu em emergência → recovery tentou 3 ciclos depois → LLM revisou"

Correlation IDs:
  Todas as ações são rastreáveis do trigger até o resultado:
    WebSocket message → StateCollector → RiskEngine → HotPath → Applier → Feedback
"""

import time
import uuid
import json
import logging
import threading
import os
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)


# ── Span ─────────────────────────────────────────────────────

@dataclass
class Span:
    trace_id:      str
    span_id:       str
    parent_id:     Optional[str]
    component:     str
    operation:     str
    start_time:    float
    end_time:      Optional[float]  = None
    duration_us:   Optional[float]  = None
    status:        str              = "ok"   # ok | error | timeout
    metadata:      dict             = field(default_factory=dict)
    tags:          dict             = field(default_factory=dict)

    def finish(self, status: str = "ok") -> None:
        self.end_time   = time.perf_counter()
        self.duration_us = (self.end_time - self.start_time) * 1e6
        self.status     = status

    def to_dict(self) -> dict:
        d = asdict(self)
        d["start_time_wall"] = self.start_time  # unix ts
        return d


# ── Decision Event ────────────────────────────────────────────

@dataclass
class DecisionEvent:
    trace_id:    str
    cycle:       int
    timestamp:   float
    source:      str       # hot_path | policy | llm | recovery
    parameter:   str
    change:      str
    value:       float
    risk_score:  float
    workload:    str
    applied:     bool
    outcome:     str = "pending"  # pending | improved | worse | neutral
    latency_us:  float = 0.0


# ── Tracer ────────────────────────────────────────────────────

class OrchestratorTracer:
    """
    Tracer para o orquestrador.

    Uso:
        tracer = OrchestratorTracer()

        # Inicia trace de ciclo
        trace_id = tracer.start_cycle(cycle=42, workload="gaming")

        # Cria span para componente
        with tracer.span(trace_id, "risk_engine", "evaluate") as s:
            s.metadata["risk_score"] = 0.75
            result = risk_engine.evaluate(state)

        # Finaliza ciclo
        tracer.finish_cycle(trace_id, {"actions_applied": 2})
    """

    MAX_TRACES     = 500
    MAX_TIMELINE   = 1000

    def __init__(self, export_dir: Optional[str] = None):
        self._lock      = threading.RLock()
        self._active_traces: Dict[str, List[Span]] = {}
        self._completed_traces: deque = deque(maxlen=self.MAX_TRACES)
        self._timeline: deque = deque(maxlen=self.MAX_TIMELINE)
        self._export_dir = export_dir
        if export_dir:
            os.makedirs(export_dir, exist_ok=True)
        self._cycle_count = 0

    # ── Cycle-level API ───────────────────────────────────────

    def start_cycle(self, cycle: int, workload: str = "unknown") -> str:
        """Inicia um novo trace de ciclo. Retorna o trace_id."""
        trace_id = f"t{cycle:06d}-{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._active_traces[trace_id] = []
            self._cycle_count += 1
        return trace_id

    def finish_cycle(self, trace_id: str, summary: dict = None) -> None:
        """Finaliza o trace e move para o histórico de completados."""
        with self._lock:
            spans = self._active_traces.pop(trace_id, [])
            trace = {
                "trace_id":   trace_id,
                "spans":      [s.to_dict() for s in spans],
                "summary":    summary or {},
                "span_count": len(spans),
                "total_duration_us": sum(
                    s.duration_us or 0 for s in spans
                ),
            }
            self._completed_traces.append(trace)

        if self._export_dir:
            self._export_trace(trace_id, trace)

    # ── Span context manager ──────────────────────────────────

    class SpanContext:
        """Context manager para criar e finalizar spans automaticamente."""
        def __init__(self, tracer, trace_id, component, operation, parent_id=None):
            self._tracer    = tracer
            self._trace_id  = trace_id
            self.span       = Span(
                trace_id=trace_id,
                span_id=uuid.uuid4().hex[:12],
                parent_id=parent_id,
                component=component,
                operation=operation,
                start_time=time.perf_counter(),
            )

        def __enter__(self):
            return self.span

        def __exit__(self, exc_type, *_):
            self.span.finish(status="error" if exc_type else "ok")
            self._tracer._add_span(self._trace_id, self.span)

    def span(
        self, trace_id: str, component: str, operation: str,
        parent_id: Optional[str] = None,
    ) -> "SpanContext":
        return self.SpanContext(self, trace_id, component, operation, parent_id)

    def _add_span(self, trace_id: str, span: Span) -> None:
        with self._lock:
            if trace_id in self._active_traces:
                self._active_traces[trace_id].append(span)

    # ── Decision Timeline ─────────────────────────────────────

    def record_decision(self, event: DecisionEvent) -> None:
        """Registra um evento de decisão na timeline."""
        with self._lock:
            self._timeline.append(event)

    def update_decision_outcome(self, trace_id: str, outcome: str) -> None:
        """Atualiza o outcome de decisões do trace."""
        with self._lock:
            for event in reversed(list(self._timeline)):
                if event.trace_id == trace_id:
                    event.outcome = outcome
                    break

    def get_timeline(self, last_n: int = 50) -> List[DecisionEvent]:
        with self._lock:
            return list(self._timeline)[-last_n:]

    def get_timeline_summary(self) -> dict:
        """Resumo da decision timeline para o dashboard."""
        with self._lock:
            events = list(self._timeline)[-100:]
            sources = {}
            outcomes = {"improved": 0, "worse": 0, "neutral": 0, "pending": 0}
            for e in events:
                sources[e.source] = sources.get(e.source, 0) + 1
                outcomes[e.outcome] = outcomes.get(e.outcome, 0) + 1
            return {
                "total_decisions": len(events),
                "by_source":       sources,
                "outcomes":        outcomes,
            }

    # ── Latency Heatmap ───────────────────────────────────────

    def get_latency_heatmap(self, component: str) -> dict:
        """
        Distribui latências em buckets para heatmap.
        Útil para visualizar onde o tempo está sendo gasto.
        """
        with self._lock:
            buckets = {
                "< 100µs":   0,
                "100–500µs": 0,
                "500µs–1ms": 0,
                "1–10ms":    0,
                "10–100ms":  0,
                "> 100ms":   0,
            }
            for trace in self._completed_traces:
                for span_dict in trace.get("spans", []):
                    if span_dict.get("component") != component:
                        continue
                    d = span_dict.get("duration_us", 0) or 0
                    if d < 100:          buckets["< 100µs"] += 1
                    elif d < 500:        buckets["100–500µs"] += 1
                    elif d < 1000:       buckets["500µs–1ms"] += 1
                    elif d < 10000:      buckets["1–10ms"] += 1
                    elif d < 100000:     buckets["10–100ms"] += 1
                    else:                buckets["> 100ms"] += 1
            return buckets

    # ── Export ────────────────────────────────────────────────

    def _export_trace(self, trace_id: str, trace: dict) -> None:
        """Exporta trace para arquivo JSON (para Jaeger/Zipkin import)."""
        path = os.path.join(self._export_dir, f"{trace_id}.json")
        try:
            with open(path, "w") as f:
                json.dump(trace, f, indent=2, default=str)
        except Exception as e:
            logger.debug(f"Tracer: erro ao exportar trace {trace_id}: {e}")

    def export_timeline_json(self, path: str) -> None:
        """Exporta timeline completa para arquivo."""
        with self._lock:
            events = [asdict(e) for e in self._timeline]
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(events, f, indent=2, default=str)

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "cycles_traced":     self._cycle_count,
                "completed_traces":  len(self._completed_traces),
                "active_traces":     len(self._active_traces),
                "timeline_events":   len(self._timeline),
            }


# ── Correlation ID helper ─────────────────────────────────────

class CorrelationContext:
    """
    Context thread-local para propagar correlation IDs entre componentes.
    Permite rastrear uma telemetry message desde a chegada até o resultado.
    """
    _local = threading.local()

    @classmethod
    def set(cls, correlation_id: str) -> None:
        cls._local.cid = correlation_id

    @classmethod
    def get(cls) -> Optional[str]:
        return getattr(cls._local, "cid", None)

    @classmethod
    def new(cls) -> str:
        cid = uuid.uuid4().hex[:16]
        cls.set(cid)
        return cid

    @classmethod
    def clear(cls) -> None:
        cls._local.cid = None


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import time as _time

    tracer = OrchestratorTracer(export_dir="logs/traces")

    # Simula um ciclo
    trace_id = tracer.start_cycle(cycle=42, workload="scientific")
    cid = CorrelationContext.new()

    with tracer.span(trace_id, "risk_engine", "evaluate") as s:
        _time.sleep(0.0001)
        s.metadata["risk_score"] = 0.35
        s.tags["workload"] = "scientific"

    with tracer.span(trace_id, "hot_path", "evaluate") as s:
        _time.sleep(0.00002)
        s.metadata["triggered_by"] = "normal_pid"

    with tracer.span(trace_id, "policy", "query") as s:
        _time.sleep(0.00005)
        s.metadata["hit"] = False

    tracer.record_decision(DecisionEvent(
        trace_id=trace_id, cycle=42, timestamp=_time.time(),
        source="hot_path", parameter="batch_size", change="decrease",
        value=1, risk_score=0.35, workload="scientific",
        applied=True, latency_us=25.4,
    ))

    tracer.finish_cycle(trace_id, {"actions_applied": 1, "risk_score": 0.35})

    print(f"Stats: {tracer.get_stats()}")
    print(f"Timeline: {tracer.get_timeline_summary()}")
    print(f"Heatmap hot_path: {tracer.get_latency_heatmap('hot_path')}")
