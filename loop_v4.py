"""
loop_v4.py
───────────
Loop principal v4 — arquitetura de quatro camadas com SafetyGuard obrigatório.

Camada 1 — HOT PATH           (<1ms)  : PID + hysteresis + emergência
Camada 2 — POLICY+RISK+RECOV  (<5ms)  : risk engine, policy, recovery, confidence
Camada 3 — LLM SUPERVISOR     (1–2s)  : consulta estratégica dentro de clamps
Camada 4 — OBSERVABILITY      (async) : tracing, métricas, benchmark, replay, auditoria

Garantia de segurança:
  Nenhuma alteração de parâmetro ocorre fora de `Applier.apply(...)`, que impõe
  `SafetyGuard.validate(...)`, rollback em falha de runtime e trilha em `DecisionLog`.
"""

import logging
import time
import signal
from dataclasses import dataclass, field
from typing import Optional, Callable, List

import yaml

# ── v3 preservados ────────────────────────────────────────────
from monitor.state_collector import StateCollector
from brain.llm_client import build_llm_client
from brain.v3.hot_path import HotPathController, HotPathResult
from brain.v3.prediction_engine import PredictionEngine
from brain.v3.policy_engine import PolicyEngine
from brain.v3.llm_supervisor import LLMSupervisor, SupervisorContext
from brain.decision_parser import ParsedAction, ParsedDecision, clamp_actions
from brain.prompt_builder import PromptBuilder
from executor.parameter_store import ParameterStore
from executor.safety_guard import SafetyGuard
from executor.applier import Applier, ApplyResult
from history.decision_log import DecisionLog, DecisionResult
from history.feedback_tracker import FeedbackTracker
from observability.metrics import MetricsRegistry
from replay.replay_system import SessionRecorder

# ── v4 novos ──────────────────────────────────────────────────
from brain.v4.risk_engine import RiskEngine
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
    total_errors:        int   = 0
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
            f"applied={self.total_applied} skip={self.total_skipped} err={self.total_errors} | "
            f"feedback: +{self.improved} ~{self.neutral} -{self.worse} | "
            f"avg_cycle={self.avg_cycle_ms:.0f}ms"
        )


class OrchestratorV4:
    """
    Loop principal v4 — adaptativo, determinístico primeiro e protegido por SafetyGuard.
    """

    def __init__(
        self,
        config_path:   str = "config.yaml",
        dry_run:       bool = False,
        session_file:  Optional[str] = None,
        metrics_file:  str = "logs/metrics_v4.prom",
        traces_dir:    str = "logs/traces",
        history_file:  Optional[str] = None,
        db_file:       Optional[str] = "logs/decision_history.db",
        state_file:    str = "logs/parameter_state.json",
        policy_file:   str = "logs/policy_memory_v4.json",
        timeline_file: str = "logs/v4_timeline.json",
        engine=None,
        llm_client=None,
    ):
        self._config_path   = config_path
        self._dry_run       = dry_run
        self._metrics_file  = metrics_file
        self._timeline_file = timeline_file
        self._running       = False
        with open(config_path, encoding="utf-8") as f:
            self._cfg = yaml.safe_load(f)
        self.stats = V4Stats()
        self._metric_callback: Optional[Callable] = None
        self._ws_server = None
        self._last_risk_score = 0.0

        logger.info("Inicializando OrchestratorV4 — quatro camadas (SafetyGuard obrigatório)")
        self._build_v3_components(
            history_file=history_file,
            db_file=db_file,
            state_file=state_file,
            policy_file=policy_file,
            engine=engine,
            llm_client=llm_client,
        )
        self._build_v4_components(session_file, traces_dir)
        signal.signal(signal.SIGINT,  self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)
        logger.info("OrchestratorV4 pronto.")

    # ── Setup ─────────────────────────────────────────────────

    def _build_v3_components(
        self,
        history_file: Optional[str],
        db_file: Optional[str],
        state_file: str,
        policy_file: str,
        engine,
        llm_client,
    ):
        c   = self._cfg
        oc  = c["orchestrator"]
        lc  = c.get("logging", {})
        self._history_depth = oc.get("history_depth", 5)

        self._safe_injected = ThreadSafeInjectedState()

        self._collector = StateCollector(config_path=self._config_path)
        self._log       = DecisionLog(
            history_file=history_file or lc.get("history_file", "logs/decision_history.json"),
            history_depth=self._history_depth,
            db_file=db_file,
        )
        self._feedback_v2 = FeedbackTracker(observation_cycles=2)
        self._store       = ParameterStore(config_path=self._config_path, state_file=state_file)
        self._guard       = SafetyGuard()
        self._applier     = Applier(
            store=self._store,
            guard=self._guard,
            dry_run=self._dry_run,
            engine=engine,
            audit_log=self._log,
        )
        self._builder   = PromptBuilder()
        self._metrics   = MetricsRegistry()
        self._predictor = PredictionEngine(window_size=15)
        self._policy    = PolicyEngine(memory_file=policy_file)

        if llm_client is not None:
            self._supervisor = LLMSupervisor(
                llm_client=llm_client,
                min_cycles_between_calls=oc.get("llm_min_cycles", 3),
                max_cycles_between_calls=oc.get("llm_max_cycles", 20),
            )
        else:
            try:
                client = build_llm_client(self._config_path)
                self._supervisor = LLMSupervisor(
                    llm_client=client,
                    min_cycles_between_calls=oc.get("llm_min_cycles", 3),
                    max_cycles_between_calls=oc.get("llm_max_cycles", 20),
                )
            except Exception as e:
                logger.warning(f"LLM não disponível: {e}")
                self._supervisor = None

    def _build_v4_components(self, session_file, traces_dir):
        self._risk_engine  = RiskEngine(window_size=20)
        self._recovery     = ParameterRecoveryEngine(config=self._cfg)
        self._causal_fb    = CausalFeedbackEngine(min_observation_cycles=2)
        self._confidence   = ConfidenceEngine(history_window=30)
        self._hot_path     = HotPathController(
            cooldown_s=self._cfg["orchestrator"].get("hot_path_cooldown_s", 40),
            min_delta=self._cfg["orchestrator"].get("hot_path_min_delta", 4),
        )

        self._authority    = DecisionAuthority()
        self._scheduler    = AdaptiveLoopScheduler()
        self._batch_guard  = EffectiveBatchGuard(config=self._cfg, training_stage=0.0)
        self._tracer       = OrchestratorTracer(export_dir=traces_dir)
        self._overhead     = OverheadMonitor()
        self._recorder     = SessionRecorder(
            session_file or f"logs/sessions/v4_{int(time.time())}.json"
        )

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

            pred_features = self._predictor.get_feature_vector()
            eta = pred_features.get("vram_eta_breach_s")
            sched = self._scheduler.compute_next_interval(
                risk_score=self._last_risk_score,
                eta_breach_s=eta,
                oscillation_count=self._oscillation_count,
                workload=self._current_workload,
                recovery_active=(self._recovery.get_state().value == "recovering"),
                last_cycle_duration=cycle_ms / 1000,
            )
            if sched.interval_s > 0 and self._running:
                time.sleep(sched.interval_s)

        self._finalize()

    def run_simulated(self, states: list, print_output: bool = True) -> list:
        """Simulação determinística com estados injetados — protegida pelo SafetyGuard."""
        results = []
        for i, s in enumerate(states):
            self._collector.update_training_metrics(
                s.get("batch_time", 1.0),
                s.get("throughput", 20.0),
                s.get("offload_active", True),
            )
            self._safe_injected.update(s)
            self._collector.inject_telemetry(s)
            result = self._run_cycle_simulated(s, iteration=i + 1)
            results.append(result)
            if print_output:
                self._print_v4_summary(i + 1, s, result)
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

        self._authority.new_epoch(self.stats.iteration)

        CorrelationContext.new()
        trace_id = self._tracer.start_cycle(self.stats.iteration, workload)

        with self._tracer.span(trace_id, "prediction", "ingest") as span:
            pred_report = self._predictor.ingest(payload)
            pred_features = self._predictor.get_feature_vector()
            span.metadata["highest_severity"] = pred_report.highest_severity

        with self._tracer.span(trace_id, "risk_engine", "evaluate") as span:
            t_risk = time.perf_counter()
            risk = self._risk_engine.evaluate(
                state=payload,
                prediction_features=pred_features,
                oscillation_count=self._oscillation_count,
                workload=workload,
            )
            self._last_risk_score = risk.risk_score
            risk_lat = (time.perf_counter() - t_risk) * 1e6
            self._overhead.record_component_latency("risk_engine", risk_lat)
            span.metadata["risk_score"] = risk.risk_score
            span.metadata["hard_lock"] = risk.hard_lock

        causal_effects = self._causal_fb.evaluate_all_ready(payload, self.stats.iteration)
        for effect in causal_effects:
            self._confidence.update_historical(effect.parameter, effect.net_causal)
            self._policy.update_feedback(f"causal_{effect.decision_id}", effect.net_causal, effect.classification)
            dr = DecisionResult[effect.classification.upper()] if effect.classification in ("improved", "worse", "neutral") else DecisionResult.NEUTRAL
            last = self._log.last()
            if last and not last.result_timestamp:
                self._log.update_result(last, dr, notes=f"causal={effect.net_causal:+.3f}")
            if effect.classification == "improved":
                self.stats.improved += 1
            elif effect.classification == "worse":
                self.stats.worse += 1
            else:
                self.stats.neutral += 1

        self._metrics.update_from_state(payload, workload)
        self._metrics.update_from_params(self._store.current)
        self._recorder.record_state(payload, self.stats.iteration)

        # ── CAMADA 1: Hot Path (determinístico primeiro) ─────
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
                self._apply_guarded_actions(
                    raw_actions=hot.actions,
                    payload=payload,
                    workload=workload,
                    iteration=self.stats.iteration,
                    source="emergency",
                    strategy=hot.strategy,
                    risk_level=hot.risk_level,
                    risk_score=risk.risk_score,
                    trace_id=trace_id,
                )
                self._authority.consume_token(token)
            self._tracer.finish_cycle(trace_id, {"layer": 1, "emergency": True})
            return

        deterministic_acted = False
        if hot.should_apply and hot.actions and not risk.hard_lock:
            if self._authority.can_source_act(DecisionSource.HOT_PATH):
                approved_hp = []
                for action in hot.actions:
                    val = self._confidence.evaluate(
                        action.parameter,
                        action.change,
                        float(action.value) if isinstance(action.value, (int, float)) else 1.0,
                        risk.risk_score,
                        payload,
                        self._oscillation_count,
                    )
                    if val.should_act:
                        approved_hp.append(action)
                    else:
                        self.stats.confidence_skips += 1
                        logger.debug(f"ConfidenceEngine skip hot_path: {val.reason}")
                if approved_hp:
                    res = self._apply_guarded_actions(
                        raw_actions=approved_hp,
                        payload=payload,
                        workload=workload,
                        iteration=self.stats.iteration,
                        source="hot_path",
                        strategy=hot.strategy,
                        risk_level=hot.risk_level,
                        risk_score=risk.risk_score,
                        trace_id=trace_id,
                    )
                    self.stats.hot_path_actions += len(res.applied)
                    if res.applied:
                        deterministic_acted = True
                        self._recent_hp_actions.extend(
                            {"parameter": a.parameter, "change": a.change, "value": a.value}
                            for a in approved_hp
                        )

        # ── CAMADA 2: Policy + Recovery (determinístico) ─────
        policy_result = None
        pol_lat = 0.0
        if not risk.should_block_all:
            with self._tracer.span(trace_id, "policy", "query") as span:
                t_pol = time.perf_counter()
                policy_result = self._policy.query(payload)
                pol_lat = (time.perf_counter() - t_pol) * 1e6
                self._overhead.record_component_latency("policy", pol_lat)
                span.metadata["hit"] = policy_result is not None

            if not deterministic_acted and policy_result and self._authority.can_source_act(DecisionSource.POLICY):
                res = self._apply_guarded_actions(
                    raw_actions=policy_result.get("actions", []),
                    payload=payload,
                    workload=workload,
                    iteration=self.stats.iteration,
                    source="policy_engine",
                    strategy=policy_result.get("strategy", "policy"),
                    risk_level=risk.label if risk.label != "critical" else "high",
                    risk_score=risk.risk_score,
                    trace_id=trace_id,
                    clamp=True,
                )
                if res.applied:
                    self.stats.policy_hits += 1
                    deterministic_acted = True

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

            if not deterministic_acted and recovery_action and self._authority.can_source_act(DecisionSource.RECOVERY):
                val = self._confidence.evaluate(
                    recovery_action["parameter"],
                    recovery_action["change"],
                    float(recovery_action["value"]),
                    risk.risk_score,
                    payload,
                    self._oscillation_count,
                    recovery_mode=True,
                )
                if val.should_act:
                    res = self._apply_guarded_actions(
                        raw_actions=[recovery_action],
                        payload=payload,
                        workload=workload,
                        iteration=self.stats.iteration,
                        source="recovery",
                        strategy=recovery_action.get("reason", "recovery"),
                        risk_level="low",
                        risk_score=risk.risk_score,
                        trace_id=trace_id,
                    )
                    if res.applied:
                        self.stats.recovery_steps += 1
                        deterministic_acted = True
                else:
                    self.stats.confidence_skips += 1

        # ── CAMADA 3: LLM Supervisor (só se determinístico não agiu + clamps) ──
        if (
            self._supervisor
            and not deterministic_acted
            and not risk.should_block_all
            and not self._authority.is_emergency_locked()
        ):
            should_call, reason = self._supervisor.should_consult(
                current_cycle=self.stats.iteration,
                prediction_report=pred_report,
                policy_hit=bool(policy_result),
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
                    self._apply_guarded_actions(
                        raw_actions=sup_resp.actions,
                        payload=payload,
                        workload=workload,
                        iteration=self.stats.iteration,
                        source="llm_supervisor",
                        strategy=sup_resp.strategy,
                        risk_level=sup_resp.risk_level,
                        risk_score=risk.risk_score,
                        trace_id=trace_id,
                        should_apply=sup_resp.should_apply,
                        clamp=True,
                        record_to_policy=True,
                    )
            else:
                self.stats.llm_cycles_saved += 1
                logger.debug(f"LLM poupado: {reason}")
        else:
            self.stats.llm_cycles_saved += 1

        # ── CAMADA 4: Observabilidade ──────────────────────
        self._overhead.snapshot(
            pid_us=hp_lat,
            policy_us=pol_lat,
            cycle_ms=(time.perf_counter() - t0) * 1000,
        )
        eff = self._overhead.orchestrator_efficiency_score(
            resources_saved_estimate=max(0, 0.9 - risk.risk_score)
        )
        self._metrics.gauge("llm_efficiency", self.stats.llm_efficiency())
        self._metrics.gauge("orchestrator_efficiency", eff)
        self._metrics.export_to_file(self._metrics_file)
        self._tracer.finish_cycle(trace_id, {
            "risk_score": risk.risk_score,
            "workload": workload,
            "applied": self.stats.total_applied,
        })

        logger.info(f"[v4 iter {self.stats.iteration}] {self.stats.summary()}")

    def _run_cycle_simulated(self, state: dict, iteration: int) -> dict:
        """Ciclo determinístico para simulação sem LLM real — 100% protegido pelo SafetyGuard."""
        self.stats.iteration = iteration
        t0 = time.perf_counter()

        self._authority.new_epoch(iteration)

        workload = state.get("workload", {})
        if isinstance(workload, dict):
            workload = workload.get("name", "unknown")
        self._current_workload = workload

        risk = self._risk_engine.evaluate(
            state, workload=workload, oscillation_count=self._oscillation_count
        )
        self._last_risk_score = risk.risk_score

        applied_actions: List[str] = []
        skipped_actions: List[str] = []
        errors: List[str] = []
        triggered_by = "idle"
        strategy = "sistema em equilibrio"

        hot: HotPathResult = self._hot_path.evaluate(state)
        lat_us = (time.perf_counter() - t0) * 1e6

        if hot.bypass_llm and hot.should_apply:
            self.stats.emergencies += 1
            triggered_by = "emergency"
            strategy = hot.strategy
            res = self._apply_guarded_actions(
                raw_actions=hot.actions,
                payload=state,
                workload=workload,
                iteration=iteration,
                source="emergency",
                strategy=hot.strategy,
                risk_level=hot.risk_level,
                risk_score=risk.risk_score,
            )
            self.stats.hot_path_actions += len(res.applied)
            applied_actions.extend(res.applied)
            skipped_actions.extend(res.skipped)
            errors.extend(res.errors)

        elif hot.should_apply and hot.actions and not risk.hard_lock:
            approved = []
            for action in hot.actions:
                val = self._confidence.evaluate(
                    action.parameter,
                    action.change,
                    float(action.value) if isinstance(action.value, (int, float)) else 1.0,
                    risk.risk_score,
                    state,
                    self._oscillation_count,
                )
                if val.should_act:
                    approved.append(action)
                else:
                    self.stats.confidence_skips += 1
            if approved:
                res = self._apply_guarded_actions(
                    raw_actions=approved,
                    payload=state,
                    workload=workload,
                    iteration=iteration,
                    source="hot_path",
                    strategy=hot.strategy,
                    risk_level=hot.risk_level,
                    risk_score=risk.risk_score,
                )
                self.stats.hot_path_actions += len(res.applied)
                applied_actions.extend(res.applied)
                skipped_actions.extend(res.skipped)
                errors.extend(res.errors)
                if res.applied:
                    triggered_by = hot.triggered_by
                    strategy = hot.strategy

        elif not risk.hard_lock:
            policy_result = self._policy.query(state)
            if policy_result:
                res = self._apply_guarded_actions(
                    raw_actions=policy_result.get("actions", []),
                    payload=state,
                    workload=workload,
                    iteration=iteration,
                    source="policy_engine",
                    strategy=policy_result.get("strategy", "policy"),
                    risk_level="low",
                    risk_score=risk.risk_score,
                    clamp=True,
                )
                applied_actions.extend(res.applied)
                skipped_actions.extend(res.skipped)
                errors.extend(res.errors)
                if res.applied:
                    self.stats.policy_hits += 1
                    triggered_by = "policy_engine"
                    strategy = policy_result.get("strategy", "policy")
            elif risk.risk_score < 0.45:
                recovery_action = self._recovery.evaluate(
                    state=state,
                    current_batch=self._store.current.batch_size,
                    risk_score=risk.risk_score,
                    risk_assessment=risk,
                    oscillation_count=self._oscillation_count,
                    workload=workload,
                )
                if recovery_action:
                    val = self._confidence.evaluate(
                        recovery_action["parameter"],
                        recovery_action["change"],
                        float(recovery_action["value"]),
                        risk.risk_score,
                        state,
                        self._oscillation_count,
                        recovery_mode=True,
                    )
                    if val.should_act:
                        res = self._apply_guarded_actions(
                            raw_actions=[recovery_action],
                            payload=state,
                            workload=workload,
                            iteration=iteration,
                            source="recovery",
                            strategy=recovery_action.get("reason", "recovery"),
                            risk_level="low",
                            risk_score=risk.risk_score,
                        )
                        applied_actions.extend(res.applied)
                        skipped_actions.extend(res.skipped)
                        errors.extend(res.errors)
                        if res.applied:
                            self.stats.recovery_steps += 1
                            triggered_by = "recovery"
                            strategy = recovery_action.get("reason", "recovery")
                    else:
                        self.stats.confidence_skips += 1

        return {
            "applied":        applied_actions,
            "skipped":        skipped_actions,
            "errors":         errors,
            "strategy":       strategy,
            "risk_score":     round(risk.risk_score, 3),
            "risk_label":     risk.label,
            "triggered_by":   triggered_by,
            "bypass_llm":     hot.bypass_llm,
            "latency_us":     round(lat_us, 1),
            "workload":       workload,
            "batch_size":     self._store.current.batch_size,
            "grad_accum":     self._store.current.gradient_accumulation_steps,
            "recovery_state": self._recovery.get_state().value,
            "hard_lock":      risk.hard_lock,
        }

    # ── Pipeline único de aplicação segura + auditoria ────────

    def _to_parsed_action(self, raw) -> ParsedAction:
        if isinstance(raw, ParsedAction):
            return raw
        if isinstance(raw, dict):
            return ParsedAction(
                parameter=str(raw["parameter"]),
                change=str(raw["change"]),
                value=raw["value"],
                confidence=float(raw.get("confidence", 0.85)),
                reason=str(raw.get("reason", "")),
            )
        return ParsedAction(
            parameter=str(raw.parameter),
            change=str(raw.change),
            value=raw.value,
            confidence=float(getattr(raw, "confidence", 0.85)),
            reason=str(getattr(raw, "reason", "")),
        )

    def _apply_guarded_actions(
        self,
        raw_actions: list,
        payload: dict,
        workload: str,
        iteration: int,
        source: str,
        strategy: str,
        risk_level: str = "low",
        risk_score: float = 0.0,
        trace_id: Optional[str] = None,
        should_apply: bool = True,
        clamp: bool = False,
        record_to_policy: bool = False,
    ) -> ApplyResult:
        """
        Único caminho permitido para alterar parâmetros no v4:
          clamp opcional → EffectiveBatchGuard → DecisionLog → Applier (SafetyGuard + rollback + auditoria).
        """
        parsed = [self._to_parsed_action(a) for a in raw_actions]
        warnings: List[str] = []

        if clamp and parsed:
            parsed, clamp_warnings = clamp_actions(parsed, max_actions=2)
            warnings.extend(clamp_warnings)

        # G7: EffectiveBatchGuard antes de enviar o lote ao SafetyGuard + Applier
        guarded_actions: List[ParsedAction] = []
        for action in parsed:
            if action.parameter == "batch_size" and action.change == "decrease":
                floor_check = self._batch_guard.check_batch_reduction(
                    self._store.current.batch_size,
                    self._store.current.gradient_accumulation_steps,
                    int(round(float(action.value))),
                    workload,
                )
                if floor_check.would_violate:
                    if not floor_check.can_compensate:
                        logger.warning(f"EffectiveBatchGuard bloqueou redução: {floor_check.block_reason}")
                        self.stats.total_skipped += 1
                        continue
                    for comp in self._batch_guard.get_compensation_actions(floor_check):
                        guarded_actions.append(self._to_parsed_action(comp))
            guarded_actions.append(action)

        norm_risk = risk_level if risk_level in ("low", "medium", "high") else "high"
        decision = ParsedDecision(
            actions=guarded_actions,
            strategy=strategy,
            risk_level=norm_risk,
            expected_impact="balanced",
            should_apply=should_apply and bool(guarded_actions),
            warnings=warnings,
        )

        record = self._log.record(
            payload,
            {
                "actions": [
                    {
                        "parameter": a.parameter,
                        "change": a.change,
                        "value": a.value,
                        "confidence": a.confidence,
                        "reason": a.reason,
                    }
                    for a in decision.actions
                ],
                "strategy": f"[{source}] {strategy}",
                "risk_level": decision.risk_level,
                "expected_impact": decision.expected_impact,
                "should_apply": decision.should_apply,
            },
        )

        history = self._log.get_llm_history()
        apply_result = self._applier.apply(
            decision=decision,
            current_state=payload,
            history=history,
            iteration=iteration,
            source=source,
        )

        self.stats.total_applied += len(apply_result.applied)
        self.stats.total_skipped += len(apply_result.skipped)
        self.stats.total_errors  += len(apply_result.errors)

        if apply_result.errors:
            self._log.update_result(record, DecisionResult.WORSE, notes="; ".join(apply_result.errors))
        elif apply_result.skipped and not apply_result.applied:
            self._log.update_result(record, DecisionResult.NEUTRAL, notes="; ".join(apply_result.skipped))

        if apply_result.applied:
            for action in decision.actions:
                num_val = float(action.value) if isinstance(action.value, (int, float)) else 0.0
                self._causal_fb.record_action(
                    f"{source}_{iteration}_{action.parameter}",
                    action.parameter,
                    action.change,
                    num_val,
                    payload,
                    workload,
                    iteration,
                )
                if trace_id is not None:
                    self._tracer.record_decision(
                        DecisionEvent(
                            trace_id=trace_id,
                            cycle=iteration,
                            timestamp=time.time(),
                            source=source,
                            parameter=action.parameter,
                            change=action.change,
                            value=num_val,
                            risk_score=risk_score,
                            workload=workload,
                            applied=True,
                        )
                    )
            if record_to_policy:
                actions_data = [
                    {"parameter": a.parameter, "change": a.change, "value": a.value}
                    for a in decision.actions
                ]
                self._policy.record_decision(payload, actions_data, strategy, f"iter_{iteration}")
        elif trace_id is not None and decision.actions:
            for action in decision.actions:
                num_val = float(action.value) if isinstance(action.value, (int, float)) else 0.0
                self._tracer.record_decision(
                    DecisionEvent(
                        trace_id=trace_id,
                        cycle=iteration,
                        timestamp=time.time(),
                        source=source,
                        parameter=action.parameter,
                        change=action.change,
                        value=num_val,
                        risk_score=risk_score,
                        workload=workload,
                        applied=False,
                    )
                )

        return apply_result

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
        }.get(result.get("triggered_by", ""), "❓")

        print(f"\n{sep}")
        print(f"  [{tier}] iter {iteration}  workload={result.get('workload', '?')}  "
              f"risk={result.get('risk_score', 0):.3f}({result.get('risk_label', '?')})  "
              f"lat={result.get('latency_us', 0):.0f}µs")
        print(sep)
        line = f"  VRAM: {state.get('vram_percent')}%  RAM: {state.get('ram_percent')}%  GPU: {state.get('gpu_util')}%"
        if temp:
            line += f"  Temp: {temp:.0f}°C"
        print(line)
        if result.get("hard_lock"):
            print("  🔒 HARD LOCK ativo — todas as ações bloqueadas")
        print(f"  {result.get('strategy', '-')}")
        for a in result.get("applied", []):
            print(f"  ✓ {a}")
        print(f"  Params: batch={result.get('batch_size')}  grad={result.get('grad_accum')}  "
              f"recovery={result.get('recovery_state', '?')}")

    def _finalize(self):
        logger.info("Finalizando OrchestratorV4...")
        self._collector.shutdown()
        self._recorder.finalize()
        self._metrics.export_to_file(self._metrics_file)
        self._tracer.export_timeline_json(self._timeline_file)
        logger.info(f"Stats finais v4: {self.stats.summary()}")
        logger.info(f"Authority: {self._authority.get_stats()}")
        logger.info(f"Recovery:  {self._recovery.get_state().value}")
        logger.info(f"Overhead:  {self._overhead.get_full_stats()}")
