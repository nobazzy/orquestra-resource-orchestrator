"""
loop.py — v2.0
Ciclo principal com WorkloadDetector, FeedbackTracker e WebSocket integrados.
"""
import logging, time, signal
from dataclasses import dataclass, field
from typing import Optional, Callable
import yaml
from monitor.state_collector import StateCollector, SystemState
from brain.llm_client import build_llm_client, BaseLLMClient
from brain.prompt_builder import PromptBuilder
from brain.decision_parser import DecisionParser
from executor.parameter_store import ParameterStore
from executor.safety_guard import SafetyGuard
from executor.applier import Applier
from history.decision_log import DecisionLog, DecisionResult
from history.feedback_tracker import FeedbackTracker

logger = logging.getLogger(__name__)

@dataclass
class CycleStats:
    iteration: int = 0; total_applied: int = 0; total_skipped: int = 0
    total_errors: int = 0; llm_calls: int = 0; llm_errors: int = 0
    improved: int = 0; worse: int = 0; neutral: int = 0
    avg_latency_ms: float = 0.0; _latencies: list = field(default_factory=list)
    def record_latency(self, ms):
        self._latencies.append(ms)
        self.avg_latency_ms = sum(self._latencies)/len(self._latencies)
    def summary(self):
        return (f"iter={self.iteration} | aplicadas={self.total_applied} ignoradas={self.total_skipped} "
                f"erros={self.total_errors} | feedback: +{self.improved} ~{self.neutral} -{self.worse} | "
                f"llm: calls={self.llm_calls} erros={self.llm_errors} latencia={self.avg_latency_ms:.0f}ms")

class OrchestratorLoop:
    def __init__(self, config_path="config.yaml", dry_run=False):
        self._config_path = config_path; self._dry_run = dry_run
        self._running = False; self._ws_server = None
        self._metric_callback: Optional[Callable] = None
        self._cfg = yaml.safe_load(open(config_path))
        self.stats = CycleStats()
        self._build_components()
        signal.signal(signal.SIGINT, self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)

    def _build_components(self):
        c = self._cfg; oc = c["orchestrator"]; lc = c.get("logging",{})
        self._interval = oc.get("loop_interval_seconds",30)
        self._history_depth = oc.get("history_depth",5)
        self._collector = StateCollector(config_path=self._config_path)
        self._log = DecisionLog(history_file=lc.get("history_file","logs/decision_history.json"), history_depth=self._history_depth)
        self._feedback = FeedbackTracker(observation_cycles=2)
        self._store = ParameterStore(config_path=self._config_path, state_file="logs/parameter_state.json")
        self._guard = SafetyGuard(); self._applier = Applier(store=self._store, guard=self._guard, dry_run=self._dry_run, audit_log=self._log)
        self._builder = PromptBuilder(); self._parser = DecisionParser()
        try: self._llm: Optional[BaseLLMClient] = build_llm_client(self._config_path)
        except Exception as e: logger.warning(f"LLM client nao inicializado: {e}"); self._llm = None
        logger.info("Componentes v2.0 inicializados.")

    def _handle_shutdown(self, *_): self._running = False

    def start_websocket_server(self, host="0.0.0.0", port=8765):
        from telemetry_server import TelemetryServer
        self._ws_server = TelemetryServer(host=host, port=port, on_telemetry=self._on_ws_telemetry)
        self._ws_server.start_background()
        logger.info(f"WebSocket pronto em ws://{host}:{port}")

    def _on_ws_telemetry(self, msg):
        self._collector.inject_telemetry(msg.to_state_payload())
        logger.info(f"Telemetria via WS de '{msg.source}': VRAM={msg.vram_percent:.0f}% GPU={msg.gpu_util:.0f}% Temp={msg.temperature_c}C")

    def set_metric_callback(self, fn): self._metric_callback = fn

    def run(self, max_iterations=None):
        if not self._llm: raise RuntimeError("LLM nao disponivel. Configure API key ou use --simulate.")
        self._running = True
        while self._running:
            if max_iterations and self.stats.iteration >= max_iterations: break
            self._check_pending_feedback(); self._run_cycle()
            if self._running: time.sleep(self._interval)
        self._shutdown()

    def run_simulated(self, simulated_states, print_output=True):
        logger.info(f"Modo SIMULATED v2.0: {len(simulated_states)} estados")
        results = []
        for i, s in enumerate(simulated_states):
            self._collector.update_training_metrics(s.get("batch_time",1.0), s.get("throughput",20.0), s.get("offload_active",True))
            self._collector.inject_telemetry(s)
            result = self._execute_cycle_with_response(s, self._rule_based_decision(s), i+1)
            results.append(result)
            if print_output: self._print_cycle_summary(i+1, s, result)
        logger.info(f"Simulacao concluida. {self.stats.summary()}")
        return results

    def _run_cycle(self):
        self.stats.iteration += 1
        if self._metric_callback:
            try: bt,tp,oa = self._metric_callback(); self._collector.update_training_metrics(bt,tp,oa)
            except Exception as e: logger.warning(f"Callback falhou: {e}")
        self._check_pending_feedback()
        state = self._collector.collect(); payload = state.to_llm_payload()
        logger.info(f"[iter {self.stats.iteration}] {state.summary()}")
        history = self._log.get_llm_history()
        try:
            t0 = time.time()
            resp = self._llm.call(self._builder.get_system_prompt(), self._builder.build_user_message(payload, history))
            lat = (time.time()-t0)*1000; self.stats.llm_calls += 1; self.stats.record_latency(lat)
            logger.info(f"LLM {lat:.0f}ms | in={resp.input_tokens} out={resp.output_tokens}")
        except Exception as e: self.stats.llm_errors += 1; logger.error(f"Erro LLM: {e}"); return
        self._feedback.record_before(payload, decision_id=self.stats.iteration, cycle=self.stats.iteration)
        self._execute_cycle_with_response(payload, resp.raw_text, self.stats.iteration)

    def _execute_cycle_with_response(self, state_payload, llm_text, iteration):
        history = self._log.get_llm_history()
        try: decision = self._parser.parse(llm_text, current_state=state_payload)
        except DecisionParser.ParseError as e: logger.error(f"Parse falhou: {e}"); return {"success":False,"error":str(e)}
        record = self._log.record(state_payload, {"actions":[vars(a) for a in decision.actions],
            "strategy":decision.strategy,"risk_level":decision.risk_level,
            "expected_impact":decision.expected_impact,"should_apply":decision.should_apply})
        apply_result = self._applier.apply(decision=decision, current_state=state_payload, history=history, iteration=iteration, source="v2")
        self.stats.total_applied += len(apply_result.applied)
        self.stats.total_skipped += len(apply_result.skipped)
        self.stats.total_errors  += len(apply_result.errors)
        if apply_result.errors: self._log.update_result(record, DecisionResult.WORSE); self.stats.worse += 1
        elif apply_result.applied: self._log.update_result(record, DecisionResult.NEUTRAL, notes="aguardando feedback")
        else: self._log.update_result(record, DecisionResult.NEUTRAL); self.stats.neutral += 1
        if self._ws_server:
            self._ws_server.broadcast_decision({"iteration":iteration,"strategy":decision.strategy,
                "risk_level":decision.risk_level,"actions":len(decision.actions),
                "applied":len(apply_result.applied),"workload":state_payload.get("workload",{}).get("name","unknown")})
        return {"success":apply_result.success,"applied":apply_result.applied,"skipped":apply_result.skipped,
                "errors":apply_result.errors,"strategy":decision.strategy,"risk_level":decision.risk_level,
                "workload":state_payload.get("workload",{}).get("name","unknown")}

    def _check_pending_feedback(self):
        if not self._feedback.pending_count(): return
        state = self._collector.collect(); last = self._log.last()
        if not last: return
        result = self._feedback.evaluate(state.to_llm_payload(), last.iteration, self.stats.iteration)
        if result:
            dr = DecisionResult[result.classification.upper()]
            self._log.update_result(last, dr, notes=f"score={result.score:+.3f}|{result.details}")
            if result.classification == "improved": self.stats.improved += 1
            elif result.classification == "worse": self.stats.worse += 1
            else: self.stats.neutral += 1
            logger.info(f"Feedback: {result.classification} (score={result.score:+.3f})")

    def _rule_based_decision(self, state):
        import json
        vram=state.get("vram_percent",0); ram=state.get("ram_percent",0)
        gpu=state.get("gpu_util",0); temp=state.get("temperature_c",0) or 0
        wl=state.get("workload",{}); tol=wl.get("vram_tolerance",90)
        gpu_min=wl.get("gpu_target_min",60); actions=[]
        if temp > 85:
            actions.append({"parameter":"batch_size","change":"decrease","value":1,"confidence":0.95,"reason":f"Temp={temp:.0f}C > 85C — throttle iminente"})
            return json.dumps({"actions":actions,"strategy":"reducao termica urgente","risk_level":"high","expected_impact":"thermal","should_apply":True})
        if vram > tol:
            actions += [{"parameter":"batch_size","change":"decrease","value":1,"confidence":0.92,"reason":f"VRAM={vram}% > {tol}%"},
                        {"parameter":"gradient_accumulation_steps","change":"increase","value":1,"confidence":0.80,"reason":"compensar throughput"}]
            strat,risk = "reduzir pressao VRAM","low"
        elif vram < 70 and gpu < gpu_min:
            actions.append({"parameter":"batch_size","change":"increase","value":1,"confidence":0.75,"reason":f"VRAM={vram}% GPU={gpu}% subutilizados"})
            strat,risk = "aumentar carga","low"
        elif gpu < gpu_min and vram <= 85:
            actions.append({"parameter":"gradient_accumulation_steps","change":"decrease","value":1,"confidence":0.65,"reason":f"GPU={gpu}% baixo"})
            strat,risk = "aumentar frequencia updates","low"
        elif ram > 80:
            actions.append({"parameter":"offload_device","change":"set","value":"disable","confidence":0.70,"reason":f"RAM={ram}% > 80%"})
            strat,risk = "reduzir offload","medium"
        elif temp > 78:
            actions.append({"parameter":"batch_size","change":"decrease","value":1,"confidence":0.60,"reason":f"Temp={temp:.0f}C subindo"})
            strat,risk = "reducao preventiva termica","low"
        else:
            strat,risk = "sistema em equilibrio","low"
        impact = "thermal" if temp > 75 else ("balanced" if actions else "stability")
        return json.dumps({"actions":actions,"strategy":strat,"risk_level":risk,"expected_impact":impact,"should_apply":len(actions)>0})

    def _print_cycle_summary(self, iteration, state, result):
        wl=state.get("workload",{}); temp=state.get("temperature_c")
        sep="─"*62
        print(f"\n{sep}")
        print(f"  ITERAÇÃO {iteration}  |  workload: {wl.get('name','?')} ({wl.get('confidence',0):.0%})")
        print(sep)
        line = f"  VRAM: {state.get('vram_percent')}%   RAM: {state.get('ram_percent')}%   GPU: {state.get('gpu_util')}%"
        if temp: line += f"   Temp: {temp:.0f}°C"
        print(line)
        print(f"  Estratégia: {result.get('strategy','-')}  |  Risco: {result.get('risk_level','-')}")
        for a in result.get("applied",[]): print(f"  ✓ {a.replace('[DRY-RUN] ','')}")
        p=self._store.current
        print(f"  Params: batch={p.batch_size}  grad_accum={p.gradient_accumulation_steps}  precision={p.precision}  offload={p.offload_device}")

    def _shutdown(self):
        logger.info("Encerrando..."); self._collector.shutdown()
        logger.info(f"Stats finais: {self.stats.summary()}")
