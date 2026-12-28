"""
loop_v4.py
───────────
Loop principal v4 — arquitetura de quatro camadas.

Camada 1 — HOT PATH           (<1ms)  : PID + hysteresis + emergência
Camada 2 — POLICY+RISK+RECOV  (<5ms)  : risk engine, recovery, policy, confidence
Camada 3 — LLM SUPERVISOR     (1–2s)  : consulta estratégica (rara)
Camada 4 — OBSERVABILITY      (async) : tracing, métricas, benchmark, replay

Novidades v4 vs v3:
  G1 ParameterRecovery:   recuperação gradual após drift
  G3 RiskEngine:          score contínuo 0.0–1.0 substituindo enum
  G4 CausalFeedback:      causalidade real vs correlação
  G5 Thread safety:       RLock em StateCollector e FeedbackTracker
  G6 AdaptiveScheduler:   intervalos 0.5s–120s por workload/estado
  G7 EffectiveBatchGuard: floor dinâmico de effective batch
  A1 DecisionAuthority:   prioridade e lock entre camadas
  A2 ConfidenceEngine:    "vale a pena agir?" antes de agir
  A3 EnergyMonitor:       performance/watt tracking
  A6 Tracing:             correlation IDs e decision timeline
  A7 OverheadMonitor:     garante que orquestrador não consome mais do que economiza
"""

import logging
import time
import signal
import threading
from dataclasses import dataclass, field
from typing import Optional, Callable

import yaml

# ── v3 preservados ────────────────────────────────────────────
from monitor.state_collector import StateCollector, SystemState
from monitor.workload_detector import PROFILES as WORKLOAD_PROFILES
from brain.llm_client import build_llm_client
from brain.v3.hot_path import HotPathController, HotPathResult
from brain.v3.prediction_engine import PredictionEngine
from brain.v3.policy_engine import PolicyEngine
from brain.v3.llm_supervisor import LLMSupervisor, SupervisorContext
from brain.decision_parser import DecisionParser
from brain.prompt_builder import PromptBuilder
from executor.parameter_store import ParameterStore
from executor.safety_guard import SafetyGuard
from executor.applier import Applier
from history.decision_log import DecisionLog, DecisionResult
from history.feedback_tracker import FeedbackTracker
from observability.metrics import MetricsRegistry
from replay.replay_system import SessionRecorder

# ── v4 novos ──────────────────────────────────────────────────
from brain.v4.risk_engine import RiskEngine, RiskAssessment
from brain.v4.parameter_recovery import ParameterRecoveryEngine
from brain.v4.causal_feedback import CausalFeedbackEngine
from brain.v4.decision_authority import DecisionAuthority, DecisionSource
from brain.v4.confidence_engine import ConfidenceEngine
from executor.effective_batch_guard import EffectiveBatchGuard, ThreadSafeInjectedState
from runtime.adaptive_scheduler import AdaptiveLoopScheduler
from runtime.overhead_monitor import OverheadMonitor
from observability.v2.tracing import OrchestratorTracer, DecisionEvent, CorrelationContext

logger = logging.getLogger(__name__)


@dataclass
class V4Stats:
    iteration:           int   = 0
    # Camada 1
    hot_path_actions:    int   = 0
    emergencies:         int   = 0
    # Camada 2
    policy_hits:         int   = 0
    recovery_steps:      int   = 0
    confidence_skips:    int   = 0    # ações rejeitadas pelo ConfidenceEngine
    # Camada 3
    llm_calls:           int   = 0
    llm_cycles_saved:    int   = 0
    # Resultados
    total_applied:       int   = 0
    total_skipped:       int   = 0
    improved:            int   = 0
    worse:               int   = 0
    neutral:             int   = 0
    # Overhead
    avg_cycle_ms:        float = 0.0
    _cycle_times:        list  = field(default_factory=list)

    def record_cycle(self, ms: float):
        self._cycle_times.append(ms)
        self.avg_cycle_ms = sum(self._cycle_times) / len(self._cycle_times)

    def llm_efficiency(self) -> float:
        total = self.llm_calls + self.llm_cycles_saved
        return self.llm_cycles_saved / total if total > 0 else 1.0

    def summary(self) -> str:
        return (
            f"iter={self.iteration} | "
            f"L1: hot={self.hot_path_actions} emrg={self.emergencies} | "
            f"L2: pol={self.policy_hits} rec={self.recovery_steps} skip={self.confidence_skips} | "
            f"L3: llm={self.llm_calls}(eff={self.llm_efficiency():.0%}) | "
            f"applied={self.total_applied} skip={self.total_skipped} | "
            f"feedback: +{self.improved} ~{self.neutral} -{self.worse} | "
            f"avg_cycle={self.avg_cycle_ms:.0f}ms"
        )


class OrchestratorV4:
    """
    Loop principal v4 — sistema adaptativo, estável, recuperável, causal.
    """

    def __init__(
        self,
        config_path:   str  = "config.yaml",
        dry_run:       bool = False,
        session_file:  Optional[str] = None,
        metrics_file:  str  = "logs/metrics_v4.prom",
        traces_dir:    str  = "logs/traces",
    ):
        self._config_path  = config_path
        self._dry_run      = dry_run
        self._metrics_file = metrics_file
        self._running      = False
        self._cfg          = yaml.safe_load(open(config_path))
        self.stats         = V4Stats()
        self._metric_callback: Optional[Callable] = None
        self._ws_server    = None

        logger.info("Inicializando OrchestratorV4 — quatro camadas")
        self._build_v3_components()
        self._build_v4_components(session_file, traces_dir)
        signal.signal(signal.SIGINT,  self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)
        logger.info("OrchestratorV4 pronto.")

    # ── Setup ─────────────────────────────────────────────────

    def _build_v3_components(self):
        c   = self._cfg
        oc  = c["orchestrator"]
        lc  = c.get("logging", {})
        self._history_depth = oc.get("history_depth", 5)

        # Thread-safe injected state (G5)
        self._safe_injected = ThreadSafeInjectedState()

        self._collector = StateCollector(config_path=self._config_path)
        self._log       = DecisionLog(
            history_file=lc.get("history_file", "logs/decision_history.json"),
            history_depth=self._history_depth,
        )
        self._feedback_v2 = FeedbackTracker(observation_cycles=2)
        self._store     = ParameterStore(config_path=self._config_path, state_file="logs/parameter_state.json")
        self._guard     = SafetyGuard()
        self._applier   = Applier(store=self._store, guard=self._guard, dry_run=self._dry_run)
        self._builder   = PromptBuilder()
        self._parser    = DecisionParser()
        self._metrics   = MetricsRegistry()
        self._predictor = PredictionEngine(window_size=15)
        self._policy    = PolicyEngine(memory_file="logs/policy_memory_v4.json")

        try:
            llm_client = build_llm_client(self._config_path)
            self._supervisor = LLMSupervisor(
                llm_client=llm_client,
                min_cycles_between_calls=self._cfg["orchestrator"].get("llm_min_cycles", 3),
                max_cycles_between_calls=self._cfg["orchestrator"].get("llm_max_cycles", 20),
            )
        except Exception as e:
            logger.warning(f"LLM não disponível: {e}")
            self._supervisor = None

    def _build_v4_components(self, session_file, traces_dir):
        lc = self._cfg.get("logging", {})

        # Camada 2 — novos módulos
        self._risk_engine  = RiskEngine(window_size=20)
        self._recovery     = ParameterRecoveryEngine(config=self._cfg)
        self._causal_fb    = CausalFeedbackEngine(min_observation_cycles=2)
        self._confidence   = ConfidenceEngine(history_window=30)
        self._hot_path     = HotPathController(
            cooldown_s=self._cfg["orchestrator"].get("hot_path_cooldown_s", 40),
            min_delta=self._cfg["orchestrator"].get("hot_path_min_delta", 4),
        )

        # Autoridade e scheduler (A1, G6)
        self._authority    = DecisionAuthority()
        self._scheduler    = AdaptiveLoopScheduler()

        # Batch guard (G7)
        self._batch_guard  = EffectiveBatchGuard(
            config=self._cfg,
            training_stage=0.0,
        )

        # Observabilidade (A6, A7)
        self._tracer       = OrchestratorTracer(export_dir=traces_dir)
        self._overhead     = OverheadMonitor()

        # Replay
        self._recorder     = SessionRecorder(
            session_file or f"logs/sessions/v4_{int(time.time())}.json"
        )

        # Estado de controle
        self._current_workload    = "unknown"
        self._oscillation_count   = 0
        self._cycles_out_target   = 0
        self._recent_hp_actions   = []

    def _handle_shutdown(self, *_):
        logger.info("Shutdown v4 solicitado...")
        self._running = False

    # ── WebSocket ─────────────────────────────────────────────

    def start_websocket_server(self, host: str = "0.0.0.0", port: int = 8765) -> None:
        from telemetry_server import TelemetryServer
        def on_tel(msg):
            data = msg.to_state_payload()
            self._safe_injected.update(data)
            self._collector.inject_telemetry(data)
        self._ws_server = TelemetryServer(host=host, port=port, on_telemetry=on_tel)
        self._ws_server.start_background()
        logger.info(f"WebSocket v4 em ws://{host}:{port}")

    def set_metric_callback(self, fn: Callable) -> None:
        self._metric_callback = fn

    # ── Run ───────────────────────────────────────────────────

    def run(self, max_iterations: Optional[int] = None) -> None:
        if not self._supervisor:
            raise RuntimeError("LLM não disponível. Use --simulate para testes.")
        self._running = True
        logger.info(f"OrchestratorV4 iniciado — dry_run={self._dry_run}")

        while self._running:
            if max_iterations and self.stats.iteration >= max_iterations:
                break
            t_cycle = time.time()
            self._run_cycle()
            cycle_ms = (time.time() - t_cycle) * 1000
            self.stats.record_cycle(cycle_ms)
            self._overhead.record_component_latency("total_cycle", cycle_ms * 1000)

            # G6: Intervalo adaptativo
            pred_features = self._predictor.get_feature_vector()
            eta = pred_features.get("vram_eta_breach_s")
            sched = self._scheduler.compute_next_interval(
                risk_score=0.3, eta_breach_s=eta,
                oscillation_count=self._oscillation_count,
                workload=self._current_workload,
                recovery_active=(self._recovery.get_state().value == "recovering"),
                last_cycle_duration=cycle_ms / 1000,
            )
            if sched.interval_s > 0 and self._running:
                time.sleep(sched.interval_s)

        self._finalize()

    def run_simulated(self, states: list, print_output: bool = True) -> list:
        """Simulação determinística com estados injetados."""
        results = []
        for i, s in enumerate(states):
            self._collector.update_training_metrics(
                s.get("batch_time", 1.0), s.get("throughput", 20.0),
                s.get("offload_active", True),
            )
            self._safe_injected.update(s)
            self._collector.inject_telemetry(s)
            result = self._run_cycle_simulated(s, iteration=i+1)
            results.append(result)
            if print_output:
                self._print_v4_summary(i+1, s, result)
        logger.info(f"Simulação v4 concluída. {self.stats.summary()}")
        return results

    # ── Ciclo principal ───────────────────────────────────────

    def _run_cycle(self) -> None:
        self.stats.iteration += 1
        t0 = time.perf_counter()

        if self._metric_callback:
            try:
                bt, tp, oa = self._metric_callback()
                self._collector.update_training_metrics(bt, tp, oa)
            except Exception as e:
                logger.warning(f"Callback: {e}")

        state = self._collector.collect()
        payload = state.to_llm_payload()
        workload = state.workload_name
        self._current_workload = workload

        # Novo epoch no authority
        self._authority.new_epoch(self.stats.iteration)

        # Trace do ciclo
        cid = CorrelationContext.new()
        trace_id = self._tracer.start_cycle(self.stats.iteration, workload)

        # Prediction
        with self._tracer.span(trace_id, "prediction", "ingest") as span:
            pred_report = self._predictor.ingest(payload)
            pred_features = self._predictor.get_feature_vector()
            span.metadata["highest_severity"] = pred_report.highest_severity

        # Risk Engine (G3)
        with self._tracer.span(trace_id, "risk_engine", "evaluate") as span:
            t_risk = time.perf_counter()
            risk = self._risk_engine.evaluate(
                state=payload,
                prediction_features=pred_features,
                oscillation_count=self._oscillation_count,
                workload=workload,
            )
            risk_lat = (time.perf_counter() - t_risk) * 1e6
            self._overhead.record_component_latency("risk_engine", risk_lat)
            span.metadata["risk_score"] = risk.risk_score
            span.metadata["hard_lock"] = risk.hard_lock

        # Causal feedback check
        causal_effects = self._causal_fb.evaluate_all_ready(payload, self.stats.iteration)
        for effect in causal_effects:
            self._confidence.update_historical(effect.parameter, effect.net_causal)
            self._policy.update_feedback(f"causal_{effect.decision_id}", effect.net_causal, effect.classification)
            dr = DecisionResult[effect.classification.upper()] if effect.classification in ("improved","worse","neutral") else DecisionResult.NEUTRAL
            last = self._log.last()
            if last and not last.result_timestamp:
                self._log.update_result(last, dr, notes=f"causal={effect.net_causal:+.3f}")
            feedback_result = effect.classification
            if feedback_result == "improved": self.stats.improved += 1
            elif feedback_result == "worse":  self.stats.worse += 1
            else:                             self.stats.neutral += 1

        # Métricas
        self._metrics.update_from_state(payload, workload)
        self._metrics.update_from_params(self._store.current)
        self._recorder.record_state(payload, self.stats.iteration)

        # ── CAMADA 1: Hot Path ─────────────────────────────
        with self._tracer.span(trace_id, "hot_path", "evaluate") as span:
            t_hp = time.perf_counter()
            hot: HotPathResult = self._hot_path.evaluate(payload)
            hp_lat = (time.perf_counter() - t_hp) * 1e6
            self._overhead.record_component_latency("hot_path", hp_lat)
            span.metadata["triggered_by"] = hot.triggered_by
            span.metadata["latency_us"] = hp_lat

        if hot.bypass_llm and hot.should_apply:
            self.stats.emergencies += 1
            token = self._authority.request_authority(
                DecisionSource.EMERGENCY,
                [vars(a) for a in hot.actions],
                risk_context=risk.risk_score,
                force=True,
            )
            if token:
                self._apply_hot_path_actions(hot, payload, workload, trace_id)
                self._authority.consume_token(token)
            self._tracer.finish_cycle(trace_id, {"layer": 1, "emergency": True})
            return

        if hot.should_apply and hot.actions:
            if self._authority.can_source_act(DecisionSource.HOT_PATH):
                # A2: Confidence check para hot path normal
                for action in hot.actions:
                    val = self._confidence.evaluate(
                        action.parameter, action.change, float(action.value),
                        risk.risk_score, payload, self._oscillation_count,
                    )
                    if val.should_act:
                        self.stats.hot_path_actions += 1
                        self._apply_single_action_dict(
                            {"parameter": action.parameter, "change": action.change,
                             "value": action.value, "reason": action.reason},
                            payload, workload, trace_id, source="hot_path"
                        )
                    else:
                        self.stats.confidence_skips += 1
                        logger.debug(f"ConfidenceEngine skip hot_path: {val.reason}")

        # ── CAMADA 2: Policy + Recovery + Risk ────────────
        if not risk.should_block_all:
            # Policy
            with self._tracer.span(trace_id, "policy", "query") as span:
                t_pol = time.perf_counter()
                policy_result = self._policy.query(payload)
                pol_lat = (time.perf_counter() - t_pol) * 1e6
                self._overhead.record_component_latency("policy", pol_lat)
                span.metadata["hit"] = policy_result is not None

            if policy_result and self._authority.can_source_act(DecisionSource.POLICY):
                self.stats.policy_hits += 1

            # G1: Recovery
            with self._tracer.span(trace_id, "recovery", "evaluate") as span:
                recovery_action = self._recovery.evaluate(
                    state=payload,
                    current_batch=self._store.current.batch_size,
                    risk_score=risk.risk_score,
                    risk_assessment=risk,
                    oscillation_count=self._oscillation_count,
                    workload=workload,
                )
                if recovery_action:
                    span.metadata["recovery_score"] = recovery_action.get("recovery_score")

            if recovery_action and self._authority.can_source_act(DecisionSource.RECOVERY):
                val = self._confidence.evaluate(
                    recovery_action["parameter"], recovery_action["change"],
                    float(recovery_action["value"]), risk.risk_score, payload,
                    self._oscillation_count, recovery_mode=True,
                )
                if val.should_act:
                    self.stats.recovery_steps += 1
                    self._apply_single_action_dict(recovery_action, payload, workload, trace_id, "recovery")
                else:
                    self.stats.confidence_skips += 1

        # ── CAMADA 3: LLM Supervisor ───────────────────────
        if self._supervisor and not self._authority.is_emergency_locked():
            should_call, reason = self._supervisor.should_consult(
                current_cycle=self.stats.iteration,
                prediction_report=pred_report,
                policy_hit=bool(policy_result) if 'policy_result' in dir() else False,
                cycles_out_target=self._cycles_out_target,
            )
            if should_call and self._authority.can_source_act(DecisionSource.LLM):
                ctx = SupervisorContext(
                    current_state=payload,
                    prediction_features=pred_features,
                    recent_decisions=self._log.get_llm_history(),
                    policy_stats=self._policy.get_stats(),
                    hot_path_actions=self._recent_hp_actions[-3:],
                    cycles_out_of_target=self._cycles_out_target,
                    workload_signature=payload.get("workload", {}),
                )
                with self._tracer.span(trace_id, "llm_supervisor", "consult") as span:
                    t_llm = time.perf_counter()
                    sup_resp = self._supervisor.consult(ctx, self.stats.iteration)
                    llm_lat = (time.perf_counter() - t_llm) * 1000
                    self._overhead.record_component_latency("llm", llm_lat * 1000)
                    span.metadata["latency_ms"] = llm_lat
                if sup_resp:
                    self.stats.llm_calls += 1
            else:
                self.stats.llm_cycles_saved += 1

        # ── CAMADA 4: Observabilidade ──────────────────────
        snap = self._overhead.snapshot(
            pid_us=hp_lat if 'hp_lat' in dir() else 0,
            policy_us=pol_lat if 'pol_lat' in dir() else 0,
            cycle_ms=(time.perf_counter() - t0) * 1000,
        )
        eff = self._overhead.orchestrator_efficiency_score(
            resources_saved_estimate=max(0, 0.9 - risk.risk_score)
        )
        self._metrics.gauge("llm_efficiency", self.stats.llm_efficiency())
        self._metrics.gauge("orchestrator_efficiency", eff)
        self._metrics.export_to_file(self._metrics_file)
        self._tracer.finish_cycle(trace_id, {
            "risk_score": risk.risk_score, "workload": workload,
            "applied": self.stats.total_applied,
        })

        logger.info(f"[v4 iter {self.stats.iteration}] {self.stats.summary()}")

    def _run_cycle_simulated(self, state: dict, iteration: int) -> dict:
        """Ciclo simplificado para simulação sem LLM real."""
        self.stats.iteration = iteration
        t0 = time.perf_counter()

        self._authority.new_epoch(iteration)

        # Risk Engine
        workload = state.get("workload", {})
        if isinstance(workload, dict): workload = workload.get("name", "unknown")
        self._current_workload = workload

        risk = self._risk_engine.evaluate(
            state, workload=workload, oscillation_count=self._oscillation_count
        )

        applied_actions = []
        triggered_by    = "idle"
        strategy        = "sistema em equilibrio"

        # Camada 1: Hot Path
        hot: HotPathResult = self._hot_path.evaluate(state)
        lat_us = (time.perf_counter() - t0) * 1e6

        if hot.bypass_llm:
            self.stats.emergencies += 1
            triggered_by = "emergency"
            strategy     = hot.strategy
            for action in hot.actions:
                # G7: Effective batch guard
                if action.parameter == "batch_size" and action.change == "decrease":
                    v = int(action.value)
                    floor_check = self._batch_guard.check_batch_reduction(
                        self._store.current.batch_size,
                        self._store.current.gradient_accumulation_steps,
                        v, workload,
                    )
                    if floor_check.would_violate and not floor_check.can_compensate:
                        continue
                ok, msg = self._store.apply_change(action.parameter, action.change, action.value, iteration)
                if ok:
                    applied_actions.append(f"{action.change} {action.parameter}={action.value}")
                    self.stats.hot_path_actions += 1
                    self.stats.total_applied += 1

        elif hot.should_apply and not risk.hard_lock:
            for action in hot.actions:
                # A2: Confidence check
                val = self._confidence.evaluate(
                    action.parameter, action.change, float(action.value),
                    risk.risk_score, state, self._oscillation_count,
                )
                if not val.should_act:
                    self.stats.confidence_skips += 1
                    continue
                ok, msg = self._store.apply_change(action.parameter, action.change, action.value, iteration)
                if ok:
                    applied_actions.append(f"{action.change} {action.parameter}={action.value}")
                    self.stats.hot_path_actions += 1
                    self.stats.total_applied += 1
                    triggered_by = hot.triggered_by
                    strategy     = hot.strategy

        elif not risk.hard_lock and risk.risk_score < 0.45:
            # G1: Recovery
            recovery_action = self._recovery.evaluate(
                state=state, current_batch=self._store.current.batch_size,
                risk_score=risk.risk_score, risk_assessment=risk,
                oscillation_count=self._oscillation_count, workload=workload,
            )
            if recovery_action:
                val = self._confidence.evaluate(
                    recovery_action["parameter"], recovery_action["change"],
                    float(recovery_action["value"]), risk.risk_score, state,
                    self._oscillation_count, recovery_mode=True,
                )
                if val.should_act:
                    ok, _ = self._store.apply_change(
                        recovery_action["parameter"], recovery_action["change"],
                        recovery_action["value"], iteration,
                    )
                    if ok:
                        applied_actions.append(f"recovery {recovery_action['parameter']}+{recovery_action['value']}")
                        self.stats.recovery_steps += 1
                        self.stats.total_applied += 1
                        triggered_by = "recovery"
                        strategy = recovery_action["reason"]
                else:
                    self.stats.confidence_skips += 1

        return {
            "applied":      applied_actions,
            "strategy":     strategy,
            "risk_score":   round(risk.risk_score, 3),
            "risk_label":   risk.label,
            "triggered_by": triggered_by,
            "bypass_llm":   hot.bypass_llm,
            "latency_us":   round(lat_us, 1),
            "workload":     workload,
            "batch_size":   self._store.current.batch_size,
            "grad_accum":   self._store.current.gradient_accumulation_steps,
            "recovery_state": self._recovery.get_state().value,
            "hard_lock":    risk.hard_lock,
        }

    # ── Apply helpers ─────────────────────────────────────────

    def _apply_hot_path_actions(self, result, payload, workload, trace_id):
        for action in result.actions:
            ok, msg = self._store.apply_change(action.parameter, action.change, action.value, self.stats.iteration)
            if ok:
                self.stats.total_applied += 1
                self._causal_fb.record_action(
                    f"hp_{self.stats.iteration}_{action.parameter}",
                    action.parameter, action.change, float(action.value),
                    payload, workload, self.stats.iteration,
                )

    def _apply_single_action_dict(self, action, payload, workload, trace_id, source):
        param  = action["parameter"]
        change = action["change"]
        value  = action["value"]

        # G7: Effective batch guard antes de reducer batch
        if param == "batch_size" and change == "decrease":
            floor_check = self._batch_guard.check_batch_reduction(
                self._store.current.batch_size,
                self._store.current.gradient_accumulation_steps,
                int(value), workload,
            )
            if floor_check.would_violate:
                if not floor_check.can_compensate:
                    logger.warning(f"EffectiveBatchGuard bloqueou redução: {floor_check.block_reason}")
                    self.stats.total_skipped += 1
                    return
                # Adiciona compensação
                comp = self._batch_guard.get_compensation_actions(floor_check)
                for c in comp:
                    self._store.apply_change(c["parameter"], c["change"], c["value"], self.stats.iteration)

        did = f"{source}_{self.stats.iteration}_{param}"
        self._causal_fb.record_action(did, param, change, float(value), payload, workload, self.stats.iteration)

        ok, msg = self._store.apply_change(param, change, value, self.stats.iteration)
        if ok:
            self.stats.total_applied += 1
            self._tracer.record_decision(DecisionEvent(
                trace_id=trace_id, cycle=self.stats.iteration,
                timestamp=time.time(), source=source, parameter=param,
                change=change, value=float(value),
                risk_score=0.0, workload=workload, applied=True,
            ))
        else:
            self.stats.total_skipped += 1

    def _print_v4_summary(self, iteration, state, result):
        temp = state.get("temperature_c")
        sep  = "─" * 68
        tier = {
            "emergency":        "🚨 EMERGÊNCIA",
            "critical_vram":    "⚡ CRÍTICO",
            "hot_path":         "🔥 HOT PATH",
            "policy_engine":    "📚 POLICY",
            "recovery":         "♻ RECOVERY",
            "idle":             "💤 IDLE",
            "normal_pid":       "⚙ PID",
        }.get(result.get("triggered_by",""), "❓")

        print(f"\n{sep}")
        print(f"  [{tier}] iter {iteration}  workload={result.get('workload','?')}  "
              f"risk={result.get('risk_score',0):.3f}({result.get('risk_label','?')})  "
              f"lat={result.get('latency_us',0):.0f}µs")
        print(sep)
        line = f"  VRAM: {state.get('vram_percent')}%  RAM: {state.get('ram_percent')}%  GPU: {state.get('gpu_util')}%"
        if temp: line += f"  Temp: {temp:.0f}°C"
        print(line)
        if result.get("hard_lock"): print("  🔒 HARD LOCK ativo — todas as ações bloqueadas")
        print(f"  {result.get('strategy','-')}")
        for a in result.get("applied",[]): print(f"  ✓ {a}")
        print(f"  Params: batch={result.get('batch_size')}  grad={result.get('grad_accum')}  "
              f"recovery={result.get('recovery_state','?')}")

    def _finalize(self):
        logger.info("Finalizando OrchestratorV4...")
        self._collector.shutdown()
        self._recorder.finalize()
        self._metrics.export_to_file(self._metrics_file)
        self._tracer.export_timeline_json("logs/v4_timeline.json")
        logger.info(f"Stats finais v4: {self.stats.summary()}")
        logger.info(f"Authority: {self._authority.get_stats()}")
        logger.info(f"Recovery:  {self._recovery.get_state().value}")
        logger.info(f"Overhead:  {self._overhead.get_full_stats()}")
