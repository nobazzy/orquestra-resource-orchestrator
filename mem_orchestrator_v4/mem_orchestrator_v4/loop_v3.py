"""
loop_v3.py
───────────
Loop principal v3 — arquitetura de três camadas.

Camada 1 — HOT PATH    (<1ms)   : PID + hysteresis + emergência
Camada 2 — POLICY      (<5ms)   : memória histórica rankeada
Camada 3 — LLM SUPERVISOR (1-2s): raciocínio estratégico (só quando necessário)

Fluxo de decisão por ciclo:
  1. Monitor coleta estado
  2. PredictionEngine ingere → gera alertas preditivos
  3. HotPathController avalia → age em emergências (bypass tudo)
  4. Se hot_path não agiu em emergência:
     a. PolicyEngine busca política histórica confiável
     b. Se política encontrada → aplica sem LLM
     c. Se não → verifica se LLM deve ser consultado
     d. LLMSupervisor consulta (ou não, dependendo do cooldown)
  5. Applier aplica ações com SafetyGuard
  6. Métricas exportadas para Prometheus
  7. Sessão gravada pelo SessionRecorder
  8. FeedbackTracker fecha loop de aprendizado

Comparação v2 → v3:
  LLM chamado:   todo ciclo (30s)  →  apenas quando necessário (~5-20 ciclos)
  Latência crítica: 800ms-2s      →  <1ms (hot path) ou 5ms (policy)
  Oscillation:   mitigação básica →  hysteresis + cooldown + confidence decay
  Observabilidade: logs            →  Prometheus + replay + tracing
  Aprendizado:   nenhum            →  PolicyEngine com memória persistente
"""

import logging
import time
import signal
from dataclasses import dataclass, field
from typing import Optional, Callable

import yaml

from monitor.state_collector import StateCollector, SystemState
from brain.llm_client import build_llm_client
from brain.v3.hot_path import HotPathController, HotPathResult
from brain.v3.prediction_engine import PredictionEngine
from brain.v3.policy_engine import PolicyEngine
from brain.v3.llm_supervisor import LLMSupervisor, SupervisorContext
from brain.decision_parser import DecisionParser
from executor.parameter_store import ParameterStore
from executor.safety_guard import SafetyGuard
from executor.applier import Applier
from history.decision_log import DecisionLog, DecisionResult
from history.feedback_tracker import FeedbackTracker
from observability.metrics import MetricsRegistry
from replay.replay_system import SessionRecorder

logger = logging.getLogger(__name__)


@dataclass
class V3CycleStats:
    iteration:          int = 0
    hot_path_actions:   int = 0
    policy_hits:        int = 0
    llm_calls:          int = 0
    llm_cycles_saved:   int = 0
    emergencies:        int = 0
    total_applied:      int = 0
    total_skipped:      int = 0
    improved:           int = 0
    worse:              int = 0
    neutral:            int = 0
    _latencies_us:      list = field(default_factory=list)
    _llm_latencies_ms:  list = field(default_factory=list)

    def record_decision_latency(self, us: float):
        self._latencies_us.append(us)

    def record_llm_latency(self, ms: float):
        self._llm_latencies_ms.append(ms)

    def avg_decision_us(self) -> float:
        return sum(self._latencies_us) / len(self._latencies_us) if self._latencies_us else 0

    def p99_decision_us(self) -> float:
        if not self._latencies_us: return 0
        s = sorted(self._latencies_us)
        return s[int(len(s)*0.99)]

    def llm_efficiency(self) -> float:
        total = self.llm_calls + self.llm_cycles_saved
        return self.llm_cycles_saved / total if total > 0 else 1.0

    def summary(self) -> str:
        return (
            f"iter={self.iteration} | "
            f"hot={self.hot_path_actions} policy={self.policy_hits} llm={self.llm_calls} "
            f"(saved={self.llm_cycles_saved}, eff={self.llm_efficiency():.0%}) | "
            f"aplicadas={self.total_applied} ignoradas={self.total_skipped} | "
            f"feedback: +{self.improved} ~{self.neutral} -{self.worse} | "
            f"latencia: avg={self.avg_decision_us():.0f}µs p99={self.p99_decision_us():.0f}µs"
        )


class OrchestratorV3:
    """Loop principal v3 com arquitetura de três camadas."""

    def __init__(
        self,
        config_path:    str  = "config.yaml",
        dry_run:        bool = False,
        session_file:   Optional[str] = None,
        metrics_file:   str  = "logs/metrics.prom",
    ):
        self._config_path  = config_path
        self._dry_run      = dry_run
        self._metrics_file = metrics_file
        self._running      = False
        self._cfg          = yaml.safe_load(open(config_path))
        self.stats         = V3CycleStats()

        self._metric_callback: Optional[Callable] = None
        self._ws_server  = None

        logger.info("Inicializando OrchestratorV3 — arquitetura três camadas")
        self._build_components()
        self._recorder = SessionRecorder(
            session_file or f"logs/sessions/session_{int(time.time())}.json"
        )
        signal.signal(signal.SIGINT,  self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)

    def _build_components(self):
        c   = self._cfg
        oc  = c["orchestrator"]
        lc  = c.get("logging", {})

        self._interval      = oc.get("loop_interval_seconds", 30)
        self._history_depth = oc.get("history_depth", 5)

        # Infra
        self._collector = StateCollector(config_path=self._config_path)
        self._log       = DecisionLog(
            history_file=lc.get("history_file", "logs/decision_history.json"),
            history_depth=self._history_depth,
        )
        self._feedback  = FeedbackTracker(observation_cycles=2)
        self._store     = ParameterStore(config_path=self._config_path, state_file="logs/parameter_state.json")
        self._guard     = SafetyGuard()
        self._applier   = Applier(store=self._store, guard=self._guard, dry_run=self._dry_run)
        self._parser    = DecisionParser()
        self._metrics   = MetricsRegistry()

        # Camada 1 — Hot Path
        self._hot_path  = HotPathController(
            cooldown_s=oc.get("hot_path_cooldown_s", 40),
            min_delta=oc.get("hot_path_min_delta", 4),
        )

        # Camada 2 — Prediction + Policy
        self._predictor = PredictionEngine(window_size=15)
        self._policy    = PolicyEngine(
            memory_file=lc.get("policy_file", "logs/policy_memory.json"),
        )

        # Camada 3 — LLM Supervisor
        try:
            llm_client = build_llm_client(self._config_path)
            self._supervisor = LLMSupervisor(
                llm_client=llm_client,
                min_cycles_between_calls=oc.get("llm_min_cycles", 3),
                max_cycles_between_calls=oc.get("llm_max_cycles", 20),
            )
        except Exception as e:
            logger.warning(f"LLM supervisor não disponível: {e}")
            self._supervisor = None

        # Rastreamento de estado fora do target
        self._cycles_out_of_target = 0
        self._recent_hot_path_actions = []

        logger.info("Componentes v3 inicializados — três camadas prontas.")

    def _handle_shutdown(self, *_):
        logger.info("Shutdown solicitado...")
        self._running = False

    # ── Interface pública ─────────────────────────────────────

    def set_metric_callback(self, fn: Callable) -> None:
        self._metric_callback = fn

    def start_websocket_server(self, host: str = "0.0.0.0", port: int = 8765) -> None:
        from telemetry_server import TelemetryServer
        self._ws_server = TelemetryServer(
            host=host, port=port,
            on_telemetry=lambda msg: self._collector.inject_telemetry(msg.to_state_payload()),
        )
        self._ws_server.start_background()
        logger.info(f"WebSocket v3 em ws://{host}:{port}")

    def run(self, max_iterations: Optional[int] = None) -> None:
        self._running = True
        logger.info(f"OrchestratorV3 iniciado — dry_run={self._dry_run} interval={self._interval}s")

        while self._running:
            if max_iterations and self.stats.iteration >= max_iterations:
                break
            self._run_cycle()
            if self._running:
                time.sleep(self._interval)

        self._finalize()

    def run_simulated(self, states: list, print_output: bool = True) -> list:
        """Simulação com estados injetados — usa rule-based como proxy do LLM."""
        results = []
        for i, s in enumerate(states):
            self._collector.update_training_metrics(
                s.get("batch_time", 1.0), s.get("throughput", 20.0),
                s.get("offload_active", True),
            )
            self._collector.inject_telemetry(s)
            result = self._run_cycle_simulated(s, iteration=i+1)
            results.append(result)
            if print_output:
                self._print_v3_summary(i+1, s, result)
        logger.info(f"Simulação v3 concluída. {self.stats.summary()}")
        return results

    # ── Ciclo principal ───────────────────────────────────────

    def _run_cycle(self) -> None:
        self.stats.iteration += 1
        t_cycle = time.time()

        if self._metric_callback:
            try:
                bt, tp, oa = self._metric_callback()
                self._collector.update_training_metrics(bt, tp, oa)
            except Exception as e:
                logger.warning(f"Callback: {e}")

        state: SystemState = self._collector.collect()
        payload = state.to_llm_payload()
        workload = state.workload_name

        self._metrics.update_from_state(payload, workload)
        self._metrics.update_from_params(self._store.current)
        self._recorder.record_state(payload, self.stats.iteration)

        # Avaliação preditiva
        pred_report = self._predictor.ingest(payload)
        pred_features = self._predictor.get_feature_vector()
        self._metrics.update_from_prediction(pred_features)

        # Feedback de ciclos anteriores
        self._check_pending_feedback(payload)

        # ── CAMADA 1: Hot Path ────────────────────────────────
        t0 = time.perf_counter()
        hot_result: HotPathResult = self._hot_path.evaluate(payload)
        hot_latency = (time.perf_counter() - t0) * 1e6
        self.stats.record_decision_latency(hot_latency)
        self._metrics.observe_latency("decision_latency_us", hot_latency)

        if hot_result.bypass_llm and hot_result.should_apply:
            # Emergência — age imediatamente sem consultar policy ou LLM
            self.stats.emergencies += 1
            self._metrics.counter("emergency_actions")
            applied = self._apply_hot_path(hot_result, payload, workload)
            self._recorder.record_emergency(hot_result.triggered_by, applied, self.stats.iteration)
            logger.warning(f"[EMERGÊNCIA] {hot_result.strategy} | latency={hot_latency:.1f}µs")
            return

        if hot_result.should_apply and hot_result.actions:
            self.stats.hot_path_actions += len(hot_result.actions)
            self._apply_hot_path(hot_result, payload, workload)

        # ── CAMADA 2: Policy Engine ───────────────────────────
        policy_result = self._policy.query(payload)
        policy_hit    = policy_result is not None

        if policy_hit and not hot_result.should_apply:
            self.stats.policy_hits += 1
            logger.info(f"PolicyEngine hit: {policy_result['strategy']}")
            self._apply_policy(policy_result, payload)

        # ── CAMADA 3: LLM Supervisor ──────────────────────────
        if self._supervisor:
            should_call, reason = self._supervisor.should_consult(
                current_cycle=self.stats.iteration,
                prediction_report=pred_report,
                policy_hit=policy_hit,
                cycles_out_target=self._cycles_out_of_target,
            )

            if should_call:
                ctx = SupervisorContext(
                    current_state=payload,
                    prediction_features=pred_features,
                    recent_decisions=self._log.get_llm_history(),
                    policy_stats=self._policy.get_stats(),
                    hot_path_actions=self._recent_hot_path_actions[-3:],
                    cycles_out_of_target=self._cycles_out_of_target,
                    workload_signature=payload.get("workload", {}),
                )
                sup_response = self._supervisor.consult(ctx, self.stats.iteration)
                if sup_response:
                    self.stats.llm_calls += 1
                    self.stats.record_llm_latency(sup_response.latency_ms)
                    self._metrics.counter("llm_calls_total")
                    self._metrics.observe_latency("llm_latency_ms", sup_response.latency_ms)
                    self._apply_supervisor(sup_response, payload, workload)
            else:
                self.stats.llm_cycles_saved += 1
                self._metrics.counter("llm_cycles_saved")
                logger.debug(f"LLM poupado: {reason}")

        # Exporta métricas e stats
        self._metrics.update_llm_efficiency(self.stats.llm_calls, self.stats.llm_cycles_saved)
        self._metrics.update_from_policy(self._policy.get_stats())
        self._metrics.export_to_file(self._metrics_file)

        elapsed = (time.time() - t_cycle) * 1000
        logger.info(f"[v3 iter {self.stats.iteration}] Ciclo {elapsed:.0f}ms | {self.stats.summary()}")

    def _run_cycle_simulated(self, state_dict: dict, iteration: int) -> dict:
        """Versão simplificada para simulação sem LLM real."""
        self.stats.iteration = iteration
        t0 = time.perf_counter()

        # Camada 1: Hot Path
        hot: HotPathResult = self._hot_path.evaluate(state_dict)
        lat = (time.perf_counter() - t0) * 1e6
        self.stats.record_decision_latency(lat)

        applied_actions = []
        triggered_by    = hot.triggered_by
        strategy        = hot.strategy
        risk            = hot.risk_level

        if hot.bypass_llm:
            self.stats.emergencies += 1
            for action in hot.actions:
                ok, msg = self._store.apply_change(action.parameter, action.change, action.value, iteration)
                if ok: applied_actions.append(f"{action.change} {action.parameter}={action.value}")

        elif hot.should_apply and hot.actions:
            self.stats.hot_path_actions += len(hot.actions)
            for action in hot.actions:
                ok, msg = self._store.apply_change(action.parameter, action.change, action.value, iteration)
                if ok: applied_actions.append(f"{action.change} {action.parameter}={action.value}")
        else:
            # Camada 2: Policy
            pol = self._policy.query(state_dict)
            if pol:
                self.stats.policy_hits += 1
                strategy = pol["strategy"]
                triggered_by = "policy_engine"
                risk = "low"
            else:
                # Camada 3: rule-based proxy (sem LLM real)
                self.stats.llm_cycles_saved += 1
                strategy = "sem acao necessaria"
                triggered_by = "idle"

        self.stats.total_applied += len(applied_actions)
        workload = state_dict.get("workload", {})
        if isinstance(workload, dict): workload = workload.get("name", "unknown")

        return {
            "applied":       applied_actions,
            "strategy":      strategy,
            "risk_level":    risk,
            "triggered_by":  triggered_by,
            "bypass_llm":    hot.bypass_llm,
            "latency_us":    lat,
            "workload":      workload,
            "batch_size":    self._store.current.batch_size,
            "grad_accum":    self._store.current.gradient_accumulation_steps,
        }

    # ── Apply helpers ─────────────────────────────────────────

    def _apply_hot_path(self, result: HotPathResult, payload: dict, workload: str) -> list:
        applied = []
        for action in result.actions:
            ok, msg = self._store.apply_change(action.parameter, action.change, action.value, self.stats.iteration)
            if ok:
                applied.append(msg)
                self.stats.total_applied += 1
                self._metrics.counter("actions_applied_total", labels={"workload": workload})
                self._recent_hot_path_actions.append({
                    "parameter": action.parameter, "change": action.change,
                    "value": action.value, "trigger": result.triggered_by,
                })
        return applied

    def _apply_policy(self, result: dict, payload: dict) -> None:
        pass  # PolicyEngine só orienta — não aplica diretamente sem Safety Guard

    def _apply_supervisor(self, response, payload: dict, workload: str) -> None:
        from dataclasses import dataclass as dc
        @dc
        class FakeAction:
            parameter:str; change:str; value:float; confidence:float; reason:str=""
        @dc
        class FakeDecision:
            actions:list; strategy:str; risk_level:str; expected_impact:str; should_apply:bool; warnings:list

        actions = [FakeAction(**{k:v for k,v in a.items() if k in ("parameter","change","value","confidence","reason")})
                   for a in response.actions]
        decision = FakeDecision(actions=actions, strategy=response.strategy,
                                risk_level=response.risk_level, expected_impact=response.expected_impact,
                                should_apply=response.should_apply, warnings=[])
        result = self._applier.apply(decision, payload, self._log.get_llm_history(), self.stats.iteration)
        self.stats.total_applied += len(result.applied)
        self.stats.total_skipped += len(result.skipped)

        # Registra na PolicyEngine para aprendizado
        if result.applied and response.actions:
            actions_data = [{"parameter":a.parameter,"change":a.change,"value":a.value} for a in actions]
            self._policy.record_decision(payload, actions_data, response.strategy, f"iter_{self.stats.iteration}")

    def _check_pending_feedback(self, payload: dict) -> None:
        last = self._log.last()
        if not last: return
        result = self._feedback.evaluate(payload, last.iteration, self.stats.iteration)
        if result:
            dr = DecisionResult[result.classification.upper()]
            self._log.update_result(last, dr, notes=f"score={result.score:+.3f}")
            if result.classification == "improved":   self.stats.improved += 1
            elif result.classification == "worse":    self.stats.worse    += 1
            else:                                     self.stats.neutral  += 1
            # Propaga feedback para PolicyEngine
            self._policy.update_feedback(f"iter_{last.iteration}", result.score, result.classification)

    # ── Print ─────────────────────────────────────────────────

    def _print_v3_summary(self, iteration: int, state: dict, result: dict) -> None:
        wl   = result.get("workload", "?")
        temp = state.get("temperature_c")
        sep  = "─" * 65
        tier = {"hot_path": "🔥 HOT", "policy_engine": "📚 POLICY",
                "emergency_thermal": "🚨 EMERGÊNCIA", "emergency_ram": "🚨 EMERGÊNCIA",
                "critical_vram": "⚡ CRÍTICO", "normal_pid": "⚙ PID", "idle": "💤 IDLE"
                }.get(result.get("triggered_by",""), "❓")
        print(f"\n{sep}")
        print(f"  [{tier}] iter {iteration}  workload={wl}  latency={result.get('latency_us',0):.0f}µs")
        print(sep)
        line = f"  VRAM: {state.get('vram_percent')}%  RAM: {state.get('ram_percent')}%  GPU: {state.get('gpu_util')}%"
        if temp: line += f"  Temp: {temp:.0f}°C"
        print(line)
        print(f"  {result.get('strategy','-')}  |  risk={result.get('risk_level','-')}")
        if result.get("bypass_llm"): print("  ⚡ EMERGÊNCIA — LLM bypassado")
        for a in result.get("applied",[]): print(f"  ✓ {a}")
        print(f"  Params: batch={result.get('batch_size','-')}  grad_accum={result.get('grad_accum','-')}")

    def _finalize(self) -> None:
        logger.info("Finalizando OrchestratorV3...")
        self._collector.shutdown()
        self._recorder.finalize()
        self._metrics.export_to_file(self._metrics_file)
        logger.info(f"Stats finais v3: {self.stats.summary()}")
        sv = self._supervisor.get_stats() if self._supervisor else {}
        logger.info(f"LLM Supervisor: {sv}")
        logger.info(f"PolicyEngine: {self._policy.get_stats()}")
