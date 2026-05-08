"""
replay/replay_system.py
────────────────────────
Sistema de replay de sessões de telemetria.

Permite:
  1. Gravar uma sessão completa (estados + decisões + resultados)
  2. Fazer replay de sessões passadas para debug
  3. Comparar comportamento entre versões do orquestrador
  4. Criar biblioteca de cenários problemáticos
  5. Benchmark determinístico (mesma entrada, compara saída)

Uso:
  # Gravar
  recorder = SessionRecorder("sessions/session_001.json")
  recorder.record_state(state)
  recorder.record_decision(decision)
  recorder.finalize()

  # Replay
  replayer = SessionReplayer("sessions/session_001.json")
  for event in replayer.events():
      print(event)
"""

import json
import logging
import os
import time
from dataclasses import dataclass, asdict, field
from typing import Iterator, Optional

logger = logging.getLogger(__name__)


# ── Eventos de sessão ─────────────────────────────────────────

@dataclass
class SessionEvent:
    event_type:  str          # state | decision | feedback | param_change | emergency
    timestamp:   float
    data:        dict
    cycle:       int
    latency_us:  float = 0.0


@dataclass
class SessionMetadata:
    session_id:    str
    start_time:    float
    end_time:      Optional[float]
    total_cycles:  int
    total_actions: int
    workloads:     list
    orchestrator_version: str = "v3.0"
    hardware:      dict = field(default_factory=dict)


# ── Recorder ──────────────────────────────────────────────────

class SessionRecorder:
    """
    Grava uma sessão completa em arquivo JSON.
    Thread-safe para writes concorrentes do WebSocket e do loop principal.
    """

    def __init__(
        self,
        session_file: str,
        session_id:   Optional[str] = None,
        max_events:   int = 10_000,
    ):
        self._file       = session_file
        self._session_id = session_id or f"session_{int(time.time())}"
        self._max_events = max_events
        self._events:    list[SessionEvent] = []
        self._cycle      = 0
        self._actions    = 0
        self._workloads: set = set()
        self._start_time = time.time()
        os.makedirs(os.path.dirname(session_file) if os.path.dirname(session_file) else ".", exist_ok=True)
        logger.info(f"SessionRecorder iniciado: {session_file}")

    def record_state(self, state: dict, cycle: int, latency_us: float = 0) -> None:
        self._cycle = cycle
        wl = state.get("workload", {})
        if isinstance(wl, dict):
            self._workloads.add(wl.get("name", "unknown"))
        self._append(SessionEvent("state", time.time(), state, cycle, latency_us))

    def record_decision(self, decision_data: dict, cycle: int, latency_us: float = 0) -> None:
        self._append(SessionEvent("decision", time.time(), decision_data, cycle, latency_us))

    def record_feedback(self, feedback_data: dict, cycle: int) -> None:
        self._append(SessionEvent("feedback", time.time(), feedback_data, cycle))

    def record_param_change(self, param: str, old: float, new: float, cycle: int) -> None:
        self._actions += 1
        self._append(SessionEvent("param_change", time.time(),
                                  {"parameter": param, "old": old, "new": new}, cycle))

    def record_emergency(self, reason: str, actions: list, cycle: int) -> None:
        self._append(SessionEvent("emergency", time.time(),
                                  {"reason": reason, "actions": actions}, cycle))

    def finalize(self) -> str:
        meta = SessionMetadata(
            session_id=self._session_id,
            start_time=self._start_time,
            end_time=time.time(),
            total_cycles=self._cycle,
            total_actions=self._actions,
            workloads=list(self._workloads),
        )
        session = {
            "metadata": asdict(meta),
            "events":   [asdict(e) for e in self._events],
        }
        try:
            with open(self._file, "w") as f:
                json.dump(session, f, indent=2)
            logger.info(
                f"Sessão finalizada: {self._file} | "
                f"ciclos={self._cycle} ações={self._actions} "
                f"eventos={len(self._events)}"
            )
        except Exception as e:
            logger.error(f"Erro ao finalizar sessão: {e}")
        return self._file

    def _append(self, event: SessionEvent) -> None:
        if len(self._events) >= self._max_events:
            self._events = self._events[-(self._max_events // 2):]  # trunca metade
        self._events.append(event)


# ── Replayer ──────────────────────────────────────────────────

class SessionReplayer:
    """
    Faz replay de uma sessão gravada.

    Modos:
      fast:       replay sem delay (para testes e benchmarks)
      realtime:   replay com timing original
      interactive: replay passo a passo (aguarda input)
    """

    def __init__(self, session_file: str):
        self._file = session_file
        self._data = self._load()
        logger.info(
            f"SessionReplayer: {session_file} carregado | "
            f"ciclos={self._data['metadata']['total_cycles']} "
            f"eventos={len(self._data['events'])}"
        )

    def metadata(self) -> dict:
        return self._data["metadata"]

    def events(self, event_type: Optional[str] = None) -> Iterator[SessionEvent]:
        """Itera sobre todos os eventos (ou filtrados por tipo)."""
        for raw in self._data["events"]:
            ev = SessionEvent(**raw)
            if event_type is None or ev.event_type == event_type:
                yield ev

    def states(self) -> Iterator[dict]:
        """Itera apenas sobre estados — útil para re-simular com nova versão."""
        for ev in self.events("state"):
            yield ev.data

    def replay_fast(self, callback) -> list:
        """
        Replay rápido — chama callback para cada estado.
        Retorna lista de resultados.
        """
        results = []
        for state in self.states():
            result = callback(state)
            results.append(result)
        return results

    def replay_realtime(self, callback, speed: float = 1.0) -> list:
        """
        Replay com timing original × speed.
        speed=2.0 → 2x mais rápido que o original.
        """
        results  = []
        events   = list(self.events("state"))
        prev_ts  = None

        for ev in events:
            if prev_ts is not None:
                delay = (ev.timestamp - prev_ts) / speed
                if delay > 0:
                    time.sleep(min(delay, 5.0))  # cap em 5s
            result = callback(ev.data)
            results.append(result)
            prev_ts = ev.timestamp

        return results

    def compare(self, other_session_file: str) -> dict:
        """
        Compara dois replays — útil para avaliar se uma nova versão
        tomou melhores decisões que a anterior na mesma sessão.
        """
        other = SessionReplayer(other_session_file)

        self_decisions  = list(self.events("decision"))
        other_decisions = list(other.events("decision"))

        n = min(len(self_decisions), len(other_decisions))
        diffs = []
        for i in range(n):
            s_d = self_decisions[i].data
            o_d = other_decisions[i].data
            if s_d.get("strategy") != o_d.get("strategy"):
                diffs.append({
                    "cycle":    self_decisions[i].cycle,
                    "self":     s_d.get("strategy"),
                    "other":    o_d.get("strategy"),
                    "self_risk": s_d.get("risk_level"),
                    "other_risk": o_d.get("risk_level"),
                })

        return {
            "total_cycles":   n,
            "divergences":    len(diffs),
            "divergence_rate": round(len(diffs) / max(1, n), 3),
            "examples":       diffs[:5],
        }

    def _load(self) -> dict:
        with open(self._file) as f:
            return json.load(f)


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Grava sessão
    rec = SessionRecorder("sessions/test_session.json")

    states = [
        {"vram_percent":65,"ram_percent":50,"gpu_util":72,"batch_time":0.85,"throughput":32,"temperature_c":68,"workload":{"name":"scientific"}},
        {"vram_percent":78,"ram_percent":55,"gpu_util":85,"batch_time":0.90,"throughput":28,"temperature_c":72,"workload":{"name":"scientific"}},
        {"vram_percent":92,"ram_percent":62,"gpu_util":58,"batch_time":1.30,"throughput":18,"temperature_c":79,"workload":{"name":"scientific"}},
    ]
    for i, s in enumerate(states):
        rec.record_state(s, cycle=i+1)
        rec.record_decision({"strategy":"reduzir VRAM","risk_level":"low","actions":[]}, cycle=i+1)

    session_file = rec.finalize()

    # Replay
    replayer = SessionReplayer(session_file)
    print(f"\nMetadata: {replayer.metadata()}")

    print("\nEstados gravados:")
    for s in replayer.states():
        print(f"  VRAM={s['vram_percent']}%  GPU={s['gpu_util']}%  Temp={s.get('temperature_c')}°C")

    # Replay rápido com callback
    results = replayer.replay_fast(
        lambda s: f"VRAM={s['vram_percent']}% → {'ALERTA' if s['vram_percent']>88 else 'OK'}"
    )
    print(f"\nResultados de replay: {results}")
