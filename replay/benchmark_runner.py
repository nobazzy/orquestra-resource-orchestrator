"""
replay/benchmark_runner.py
────────────────────────────
A4 — Replay System Evolution + Benchmark Runner

Expande o ReplaySystem v1 com:
  - Benchmark determinístico (mesma entrada, diferentes estratégias)
  - Policy competition (PID vs heurística vs policy engine vs LLM)
  - Regression validation (nova versão não piora cenários conhecidos)
  - Synthetic scenario injection
  - Replay diff (o que mudou entre duas sessões?)

Benchmark modes:
  PID_ONLY:      apenas hot_path PID, sem policy ou LLM
  HEURISTIC:     rule-based determinístico
  POLICY_ENGINE: apenas PolicyEngine, sem LLM
  LLM_ONLY:      apenas LLM, sem hot_path (simulação)
  HYBRID:        arquitetura completa v4

Métricas de comparação:
  - actions_applied (menos = mais estável)
  - oscillations (zero é ideal)
  - avg_risk_reduction (maior = melhor)
  - parameter_drift (batch_size final vs inicial — menor = melhor)
  - emergency_count (zero é ideal)
  - throughput_preservation (maior = melhor)
"""

import json
import time
import logging
import statistics
import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Callable
from enum import Enum
from collections import deque

logger = logging.getLogger(__name__)


class BenchmarkMode(str, Enum):
    PID_ONLY      = "pid_only"
    HEURISTIC     = "heuristic"
    POLICY_ENGINE = "policy_engine"
    LLM_ONLY      = "llm_only"
    HYBRID        = "hybrid"


@dataclass
class BenchmarkResult:
    mode:                BenchmarkMode
    scenario_name:       str
    iterations:          int
    actions_applied:     int
    oscillations:        int
    emergency_count:     int
    final_batch:         int
    initial_batch:       int
    avg_risk_score:      float
    final_risk_score:    float
    throughput_start:    float
    throughput_end:      float
    throughput_ratio:    float    # end / start (> 1 = improved)
    avg_latency_us:      float
    total_time_ms:       float
    stability_score:     float    # composite: lower oscillation + lower risk
    decisions:           List[dict] = field(default_factory=list)


@dataclass
class RegressionResult:
    scenario:      str
    baseline_mode: str
    new_mode:      str
    passed:        bool
    regressions:   List[str]     # lista de regressões detectadas
    improvements:  List[str]


class BenchmarkRunner:
    """
    Runner de benchmarks determinísticos para o orquestrador.

    Permite comparar estratégias numa mesma sequência de estados sintéticos.
    Garante determinismo: mesma seed de estados, mesma sequência.

    Uso:
        runner = BenchmarkRunner()
        results = runner.run_competition(GAMING_AAA_SCENARIO)
        report = runner.generate_report(results)
    """

    # Thresholds para regression detection
    REGRESSION_THRESHOLDS = {
        "oscillations":     1.5,    # novo modo tem 50% mais oscilações → regressão
        "emergency_count":  2.0,    # 2× mais emergências → regressão
        "stability_score": -0.15,   # score cai mais de 0.15 → regressão
        "parameter_drift":  2.0,    # drift 2× maior → regressão
    }

    def __init__(self, results_dir: str = "logs/benchmarks"):
        self._results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)

    # ── API pública ───────────────────────────────────────────

    def run_mode(
        self,
        scenario_name:   str,
        states:          List[dict],
        mode:            BenchmarkMode,
        decision_fn:     Callable,      # função que recebe state e retorna action
        initial_batch:   int = 4,
    ) -> BenchmarkResult:
        """
        Executa um benchmark para um modo específico.

        decision_fn(state: dict, cycle: int, current_batch: int) -> dict | None
        """
        t0 = time.time()
        current_batch = initial_batch
        actions_applied = 0
        oscillations = 0
        emergency_count = 0
        risk_scores = []
        latencies = []
        decisions = []
        prev_direction = None
        throughput_start = states[0].get("throughput", 0) if states else 0
        throughput_end = 0

        for i, state in enumerate(states):
            t_iter = time.perf_counter()
            risk_approx = self._approximate_risk(state)
            risk_scores.append(risk_approx)

            action = decision_fn(state, i+1, current_batch)
            lat_us = (time.perf_counter() - t_iter) * 1e6
            latencies.append(lat_us)

            if action and action.get("applied", True):
                param   = action.get("parameter", "")
                change  = action.get("change", "")
                value   = int(action.get("value", 0))
                actions_applied += 1

                if param == "batch_size":
                    direction = 1 if change == "increase" else -1
                    if prev_direction is not None and direction != prev_direction:
                        oscillations += 1
                    prev_direction = direction
                    current_batch = max(1, current_batch + (value if change == "increase" else -value))

                if action.get("bypass_llm") or action.get("emergency"):
                    emergency_count += 1

                decisions.append({
                    "cycle": i+1, "parameter": param, "change": change,
                    "value": value, "risk": round(risk_approx, 3),
                })

            throughput_end = state.get("throughput", throughput_start)

        total_ms = (time.time() - t0) * 1000
        avg_risk = statistics.mean(risk_scores) if risk_scores else 0.0
        final_risk = risk_scores[-1] if risk_scores else 0.0
        stability = max(0, 1.0 - oscillations * 0.2 - avg_risk * 0.5)
        tp_ratio = throughput_end / max(1, throughput_start)

        return BenchmarkResult(
            mode=mode, scenario_name=scenario_name,
            iterations=len(states), actions_applied=actions_applied,
            oscillations=oscillations, emergency_count=emergency_count,
            final_batch=current_batch, initial_batch=initial_batch,
            avg_risk_score=round(avg_risk, 3), final_risk_score=round(final_risk, 3),
            throughput_start=throughput_start, throughput_end=throughput_end,
            throughput_ratio=round(tp_ratio, 3),
            avg_latency_us=round(statistics.mean(latencies) if latencies else 0, 2),
            total_time_ms=round(total_ms, 2),
            stability_score=round(stability, 3),
            decisions=decisions[:20],  # limita para armazenamento
        )

    def run_competition(
        self,
        scenario_name: str,
        states:        List[dict],
        modes:         Optional[List[BenchmarkMode]] = None,
    ) -> Dict[BenchmarkMode, BenchmarkResult]:
        """
        Executa todos os modos na mesma sequência de estados.
        Retorna dict com resultado por modo.
        """
        modes = modes or list(BenchmarkMode)
        results = {}

        for mode in modes:
            fn = self._get_decision_fn(mode)
            r  = self.run_mode(scenario_name, states, mode, fn)
            results[mode] = r
            logger.info(
                f"Benchmark [{mode.value}] {scenario_name}: "
                f"osc={r.oscillations} stab={r.stability_score:.3f} "
                f"batch={r.initial_batch}→{r.final_batch} lat={r.avg_latency_us:.1f}µs"
            )

        self._save_results(scenario_name, results)
        return results

    def validate_regression(
        self,
        baseline:  BenchmarkResult,
        candidate: BenchmarkResult,
    ) -> RegressionResult:
        """
        Compara dois resultados e detecta regressões.
        """
        regressions = []
        improvements = []

        # Oscilações
        if baseline.oscillations > 0:
            ratio = candidate.oscillations / baseline.oscillations
            if ratio > self.REGRESSION_THRESHOLDS["oscillations"]:
                regressions.append(
                    f"oscillations: {baseline.oscillations}→{candidate.oscillations} ({ratio:.1f}×)"
                )
            elif ratio < 0.7:
                improvements.append(f"oscillations reduced: {baseline.oscillations}→{candidate.oscillations}")

        # Emergências
        if baseline.emergency_count > 0:
            ratio = candidate.emergency_count / baseline.emergency_count
            if ratio > self.REGRESSION_THRESHOLDS["emergency_count"]:
                regressions.append(
                    f"emergencies: {baseline.emergency_count}→{candidate.emergency_count}"
                )

        # Stability score
        delta_stab = candidate.stability_score - baseline.stability_score
        if delta_stab < self.REGRESSION_THRESHOLDS["stability_score"]:
            regressions.append(
                f"stability: {baseline.stability_score:.3f}→{candidate.stability_score:.3f} (Δ={delta_stab:+.3f})"
            )
        elif delta_stab > 0.10:
            improvements.append(f"stability improved: {baseline.stability_score:.3f}→{candidate.stability_score:.3f}")

        # Parameter drift
        baseline_drift = abs(candidate.final_batch - baseline.initial_batch)
        candidate_drift = abs(baseline.final_batch - baseline.initial_batch)
        if baseline_drift > 0 and candidate_drift / baseline_drift > self.REGRESSION_THRESHOLDS["parameter_drift"]:
            regressions.append(f"parameter_drift worsened: {baseline_drift}→{candidate_drift}")

        return RegressionResult(
            scenario=baseline.scenario_name,
            baseline_mode=baseline.mode.value,
            new_mode=candidate.mode.value,
            passed=len(regressions) == 0,
            regressions=regressions,
            improvements=improvements,
        )

    def generate_report(self, results: Dict[BenchmarkMode, BenchmarkResult]) -> str:
        """Gera relatório texto comparativo."""
        lines = []
        lines.append(f"\n{'═'*72}")
        scenario = next(iter(results.values())).scenario_name if results else "?"
        lines.append(f"  BENCHMARK: {scenario}")
        lines.append(f"{'═'*72}")
        lines.append(
            f"  {'Mode':<16} {'Osc':>4} {'Emrg':>5} {'Stab':>6} "
            f"{'Batch':>7} {'Risk':>6} {'TP Ratio':>9} {'Latµs':>8}"
        )
        lines.append(f"  {'─'*68}")
        for mode, r in sorted(results.items(), key=lambda x: x[1].stability_score, reverse=True):
            batch_str = f"{r.initial_batch}→{r.final_batch}"
            lines.append(
                f"  {mode.value:<16} {r.oscillations:>4} {r.emergency_count:>5} "
                f"{r.stability_score:>6.3f} {batch_str:>7} {r.avg_risk_score:>6.3f} "
                f"{r.throughput_ratio:>9.3f} {r.avg_latency_us:>8.1f}"
            )
        lines.append(f"{'═'*72}")
        return "\n".join(lines)

    # ── Decision functions por mode ───────────────────────────

    def _get_decision_fn(self, mode: BenchmarkMode) -> Callable:
        if mode == BenchmarkMode.PID_ONLY:
            return self._pid_decision
        elif mode == BenchmarkMode.HEURISTIC:
            return self._heuristic_decision
        elif mode == BenchmarkMode.POLICY_ENGINE:
            return self._policy_decision
        elif mode == BenchmarkMode.HYBRID:
            return self._hybrid_decision
        else:
            return self._heuristic_decision  # fallback para LLM_ONLY sem API

    def _pid_decision(self, state: dict, cycle: int, batch: int) -> Optional[dict]:
        """Decisão baseada apenas em PID sem hysteresis (baseline simples)."""
        vram = state.get("vram_percent", 0)
        gpu  = state.get("gpu_util", 0)
        if vram > 90:
            return {"parameter": "batch_size", "change": "decrease", "value": 1, "applied": True}
        if vram < 65 and gpu < 55:
            return {"parameter": "batch_size", "change": "increase", "value": 1, "applied": True}
        return None

    def _heuristic_decision(self, state: dict, cycle: int, batch: int) -> Optional[dict]:
        """Decisão rule-based com hysteresis (similar ao v2 rule_based)."""
        vram = state.get("vram_percent", 0)
        ram  = state.get("ram_percent",  0)
        gpu  = state.get("gpu_util",     0)
        temp = state.get("temperature_c", 0) or 0

        if temp > 85:
            return {"parameter": "batch_size", "change": "decrease", "value": 1, "applied": True, "emergency": True}
        if vram > 90:
            return {"parameter": "batch_size", "change": "decrease", "value": 1, "applied": True}
        if vram < 70 and gpu < 60:
            return {"parameter": "batch_size", "change": "increase", "value": 1, "applied": True}
        if ram > 80:
            return {"parameter": "offload_device", "change": "set", "value": "disable", "applied": True}
        return None

    def _policy_decision(self, state: dict, cycle: int, batch: int) -> Optional[dict]:
        """Decisão com policy engine simplificado (sem LLM)."""
        # Usa heuristic como proxy do policy engine para benchmark
        return self._heuristic_decision(state, cycle, batch)

    def _hybrid_decision(self, state: dict, cycle: int, batch: int) -> Optional[dict]:
        """Hybrid: PID para emergências, heurística para normal."""
        vram = state.get("vram_percent", 0)
        temp = state.get("temperature_c", 0) or 0

        # Emergência → PID
        if vram > 95 or temp > 88:
            return {"parameter": "batch_size", "change": "decrease", "value": 2,
                    "applied": True, "emergency": True, "bypass_llm": True}

        # Normal → heurística com hysteresis simulado
        if cycle > 1 and vram < 72:
            return None  # hysteresis: aguarda estabilidade
        return self._heuristic_decision(state, cycle, batch)

    def _approximate_risk(self, state: dict) -> float:
        """Aproximação rápida de risk score para benchmarks sem RiskEngine completo."""
        vram = state.get("vram_percent", 0) / 100
        ram  = state.get("ram_percent",  0) / 100
        temp_raw = state.get("temperature_c", 0) or 0
        temp = max(0, temp_raw - 60) / 30
        return min(1.0, vram * 0.4 + ram * 0.3 + min(1.0, temp) * 0.3)

    def _save_results(self, name: str, results: dict) -> None:
        path = os.path.join(self._results_dir, f"benchmark_{name}_{int(time.time())}.json")
        data = {k.value: asdict(v) for k, v in results.items()}
        try:
            with open(path, "w") as f:
                json.dump(data, f, indent=2, default=str)
        except Exception as e:
            logger.debug(f"BenchmarkRunner: erro ao salvar: {e}")


# ── Cenários sintéticos embutidos ─────────────────────────────

GAMING_AAA_SCENARIO = [
    {"vram_percent":38,"ram_percent":40,"gpu_util":22,"batch_time":0.008,"throughput":125,"temperature_c":52},
    {"vram_percent":94,"ram_percent":68,"gpu_util":55,"batch_time":0.045,"throughput":22,"temperature_c":74},
    {"vram_percent":87,"ram_percent":71,"gpu_util":91,"batch_time":0.016,"throughput":62,"temperature_c":79},
    {"vram_percent":96,"ram_percent":75,"gpu_util":98,"batch_time":0.028,"throughput":35,"temperature_c":84},
    {"vram_percent":89,"ram_percent":74,"gpu_util":72,"batch_time":0.022,"throughput":45,"temperature_c":88},
    {"vram_percent":82,"ram_percent":70,"gpu_util":83,"batch_time":0.017,"throughput":58,"temperature_c":77},
    {"vram_percent":72,"ram_percent":65,"gpu_util":41,"batch_time":0.033,"throughput":30,"temperature_c":70},
    {"vram_percent":93,"ram_percent":77,"gpu_util":95,"batch_time":0.019,"throughput":52,"temperature_c":85},
]

SCIENTIFIC_SCENARIO = [
    {"vram_percent":28,"ram_percent":35,"gpu_util":42,"batch_time":0.55,"throughput":6,"temperature_c":55},
    {"vram_percent":54,"ram_percent":52,"gpu_util":68,"batch_time":0.78,"throughput":5,"temperature_c":67},
    {"vram_percent":82,"ram_percent":64,"gpu_util":79,"batch_time":1.10,"throughput":4,"temperature_c":75},
    {"vram_percent":91,"ram_percent":71,"gpu_util":85,"batch_time":1.45,"throughput":3,"temperature_c":78},
    {"vram_percent":86,"ram_percent":68,"gpu_util":81,"batch_time":1.20,"throughput":4,"temperature_c":76},
    {"vram_percent":65,"ram_percent":85,"gpu_util":52,"batch_time":1.80,"throughput":2,"temperature_c":68},
    {"vram_percent":88,"ram_percent":72,"gpu_util":83,"batch_time":1.25,"throughput":3,"temperature_c":77},
    {"vram_percent":79,"ram_percent":76,"gpu_util":61,"batch_time":2.10,"throughput":2,"temperature_c":72},
]


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    runner = BenchmarkRunner(results_dir="logs/benchmarks")

    print("\n── Gaming AAA — Comparação de Estratégias ───────────────")
    results_gaming = runner.run_competition("gaming_aaa", GAMING_AAA_SCENARIO)
    print(runner.generate_report(results_gaming))

    print("\n── Scientific — Comparação de Estratégias ───────────────")
    results_sci = runner.run_competition("scientific", SCIENTIFIC_SCENARIO)
    print(runner.generate_report(results_sci))

    # Regression check: heuristic vs hybrid
    baseline  = results_gaming[BenchmarkMode.HEURISTIC]
    candidate = results_gaming[BenchmarkMode.HYBRID]
    reg = runner.validate_regression(baseline, candidate)
    print(f"\n── Regression: HEURISTIC vs HYBRID ─────────────────────")
    print(f"  Passed:       {reg.passed}")
    print(f"  Regressions:  {reg.regressions or 'none'}")
    print(f"  Improvements: {reg.improvements or 'none'}")
