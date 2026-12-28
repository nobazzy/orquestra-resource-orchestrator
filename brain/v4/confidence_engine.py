"""
brain/v4/confidence_engine.py
───────────────────────────────
A2 — Decision Confidence Engine

Transforma a pergunta de "o que fazer?" para "vale a pena agir?"

O sistema atualmente age quando detecta pressão. Mas agir tem um custo:
  - Risco de piora (rollback cost)
  - Risco de instabilidade (oscillation)
  - Overhead de mudança de parâmetro no runtime

Este módulo calcula, para cada ação proposta:
  - confidence:             0.0–1.0 (quão certo estamos do benefício)
  - expected_gain:          ganho esperado normalizado
  - rollback_cost:          custo de reverter se der errado
  - stability_probability:  probabilidade de o sistema ficar estável após
  - risk_delta:             mudança esperada no risk_score
  - uncertainty:            entropia da decisão

A decisão de agir só é tomada se:
  expected_gain - rollback_cost * uncertainty > ACT_THRESHOLD

Isso previne microajustes constantes quando o benefício esperado é marginal.
"""

import math
import logging
from dataclasses import dataclass
from typing import Optional, List
from collections import deque

logger = logging.getLogger(__name__)

# Threshold para "vale a pena agir?"
ACT_THRESHOLD = 0.12    # expected_value deve ser > 12% do ganho máximo

# Custo base de rollback por parâmetro (reflita custo real de re-configuração)
ROLLBACK_COSTS = {
    "batch_size":                  0.15,   # baixo — fácil de reverter
    "gradient_accumulation_steps": 0.10,   # baixo
    "offload_device":              0.45,   # alto — requer reinicialização parcial
    "precision":                   0.60,   # muito alto — checkpoint necessário
    "prefetch_size":               0.20,
    "cache_size":                  0.20,
    "scheduling_strategy":         0.35,
}


@dataclass
class ActionValuation:
    """Avaliação completa de uma ação proposta."""
    parameter:             str
    change:                str
    value:                 float
    confidence:            float    # 0.0–1.0
    expected_gain:         float    # ganho esperado normalizado
    rollback_cost:         float    # custo de reverter
    stability_probability: float    # prob de sistema ficar estável
    risk_delta:            float    # mudança esperada no risk_score (negativo = melhora)
    uncertainty:           float    # entropia da decisão
    expected_value:        float    # expected_gain - rollback_cost * uncertainty
    should_act:            bool
    reason:                str


class ConfidenceEngine:
    """
    Avalia se vale a pena executar uma ação proposta.

    Inputs:
      - ação proposta (parameter, change, value)
      - estado atual (risk_score, vram, gpu, temp, throughput)
      - histórico de ações similares (causal feedback)
      - contexto de oscillation

    Output:
      ActionValuation com should_act e expected_value
    """

    def __init__(self, history_window: int = 30):
        self._action_history: deque = deque(maxlen=history_window)
        # {param: [net_causal_scores]} — acumulado do CausalFeedbackEngine
        self._causal_scores: dict = {}

    # ── Interface pública ─────────────────────────────────────

    def evaluate(
        self,
        parameter:         str,
        change:            str,
        value:             float,
        current_risk:      float,
        state:             dict,
        oscillation_count: int = 0,
        historical_score:  Optional[float] = None,
        recovery_mode:     bool = False,
    ) -> ActionValuation:
        """
        Avalia o valor esperado de executar uma ação.

        Args:
            parameter:         nome do parâmetro
            change:            increase | decrease | set
            value:             magnitude da mudança
            current_risk:      risk_score atual (0.0–1.0)
            state:             estado do sistema
            oscillation_count: oscilações recentes
            historical_score:  score histórico do CausalFeedback para esta ação
            recovery_mode:     True se é um recovery step (custo diferente)

        Returns:
            ActionValuation com should_act e justificativa
        """
        vram = float(state.get("vram_percent",  0))
        ram  = float(state.get("ram_percent",   0))
        gpu  = float(state.get("gpu_util",      0))
        temp = float(state.get("temperature_c", 0) or 0)
        tp   = float(state.get("throughput",    0))

        # ── Expected Gain ─────────────────────────────────────
        expected_gain = self._estimate_gain(
            parameter, change, value, vram, ram, gpu, temp, tp, current_risk
        )

        # ── Rollback Cost ─────────────────────────────────────
        base_cost = ROLLBACK_COSTS.get(parameter, 0.25)
        rollback_cost = base_cost
        if recovery_mode:
            rollback_cost *= 0.7  # recovery é mais fácil de reverter
        if current_risk > 0.7:
            rollback_cost *= 1.3  # em risco alto, reverter é mais caro

        # ── Stability Probability ─────────────────────────────
        stability_prob = self._estimate_stability(
            current_risk, oscillation_count, vram, temp, parameter, change
        )

        # ── Risk Delta ────────────────────────────────────────
        risk_delta = self._estimate_risk_delta(
            parameter, change, value, vram, ram, temp, current_risk
        )

        # ── Uncertainty ───────────────────────────────────────
        uncertainty = self._compute_uncertainty(
            oscillation_count, current_risk, historical_score
        )

        # ── Confidence ────────────────────────────────────────
        confidence = self._compute_confidence(
            expected_gain, uncertainty, stability_prob, historical_score
        )

        # ── Expected Value ────────────────────────────────────
        # EV = gain × stability_prob - rollback_cost × uncertainty
        expected_value = (
            expected_gain * stability_prob -
            rollback_cost * uncertainty * (1 - stability_prob)
        )

        should_act = expected_value > ACT_THRESHOLD and confidence > 0.35

        # Em emergência, abaixa o threshold (agir é melhor que não agir)
        if current_risk > 0.80 and change == "decrease":
            should_act = True
            expected_value = max(expected_value, ACT_THRESHOLD + 0.01)

        reason = (
            f"EV={expected_value:.3f} (gain={expected_gain:.3f}, "
            f"rollback={rollback_cost:.3f}, uncertainty={uncertainty:.3f}, "
            f"stability={stability_prob:.2f}) "
            f"{'→ ACT' if should_act else '→ SKIP'}"
        )

        logger.debug(f"ConfidenceEngine: {parameter} {change}={value}: {reason}")

        return ActionValuation(
            parameter=parameter, change=change, value=value,
            confidence=round(confidence, 4),
            expected_gain=round(expected_gain, 4),
            rollback_cost=round(rollback_cost, 4),
            stability_probability=round(stability_prob, 4),
            risk_delta=round(risk_delta, 4),
            uncertainty=round(uncertainty, 4),
            expected_value=round(expected_value, 4),
            should_act=should_act,
            reason=reason,
        )

    def update_historical(self, parameter: str, net_causal_score: float) -> None:
        """Atualiza histórico com resultado do CausalFeedbackEngine."""
        if parameter not in self._causal_scores:
            self._causal_scores[parameter] = deque(maxlen=20)
        self._causal_scores[parameter].append(net_causal_score)

    def evaluate_batch(
        self, actions: List[dict], state: dict, current_risk: float, **kwargs
    ) -> List[ActionValuation]:
        """Avalia múltiplas ações e retorna apenas as que valem a pena."""
        valuations = []
        for a in actions:
            hist = None
            if a.get("parameter") in self._causal_scores:
                scores = list(self._causal_scores[a["parameter"]])
                hist = sum(scores) / len(scores) if scores else None
            val = self.evaluate(
                parameter=a.get("parameter", ""),
                change=a.get("change", "decrease"),
                value=float(a.get("value", 1)),
                current_risk=current_risk,
                state=state,
                historical_score=hist,
                **kwargs,
            )
            valuations.append(val)
        return valuations

    # ── Estimadores ───────────────────────────────────────────

    def _estimate_gain(
        self, param: str, change: str, value: float,
        vram: float, ram: float, gpu: float, temp: float,
        throughput: float, risk: float,
    ) -> float:
        """Estima o ganho normalizado de uma ação."""
        if param == "batch_size":
            if change == "decrease":
                # Ganho = alívio de VRAM proporcional à pressão atual
                pressure = max(0, vram - 70) / 30
                return min(1.0, pressure * 0.8 * value)
            else:  # increase
                # Ganho = melhora de throughput proporcional ao headroom
                headroom = max(0, 90 - vram) / 30
                gpu_need  = max(0, 82 - gpu) / 30
                return min(1.0, (headroom + gpu_need) * 0.4 * value)

        if param == "gradient_accumulation_steps":
            if change == "increase":
                pressure = max(0, vram - 70) / 30
                return min(1.0, pressure * 0.5 * value)
            else:
                gpu_need = max(0, 82 - gpu) / 30
                return min(1.0, gpu_need * 0.5 * value)

        if param == "offload_device":
            if change == "set" and str(value) in ("cpu", "nvme"):
                return min(1.0, max(0, ram - 70) / 30 * 0.7)
            elif change == "set" and str(value) == "disable":
                return min(1.0, max(0, vram - 70) / 30 * 0.6)

        if param == "precision":
            return 0.3  # mudança de precisão tem ganho moderado mas incerto

        return 0.15  # default para parâmetros desconhecidos

    def _estimate_stability(
        self, risk: float, osc_count: int, vram: float, temp: float,
        param: str, change: str,
    ) -> float:
        """Probabilidade de sistema ficar estável após a ação."""
        base = 1.0 - risk * 0.4   # risco alto = menor probabilidade de estabilidade
        osc_penalty = min(0.40, osc_count * 0.10)
        temp_penalty = max(0.0, (temp - 80) / 20 * 0.15) if temp > 80 else 0.0
        # Reduzir batch é mais estável que aumentar
        direction_bonus = 0.1 if change == "decrease" else -0.05
        return max(0.1, min(0.98, base - osc_penalty - temp_penalty + direction_bonus))

    def _estimate_risk_delta(
        self, param: str, change: str, value: float,
        vram: float, ram: float, temp: float, current_risk: float,
    ) -> float:
        """Delta esperado no risk_score. Negativo = melhora."""
        if param == "batch_size" and change == "decrease":
            return -min(0.20, current_risk * 0.25 * value)
        if param == "batch_size" and change == "increase":
            return +min(0.15, (vram / 100) * 0.20 * value)
        if param == "offload_device":
            return -min(0.15, max(0, ram - 70) / 100 * 0.4)
        return 0.0

    def _compute_uncertainty(
        self, osc_count: int, risk: float, historical: Optional[float]
    ) -> float:
        """Incerteza da decisão. Alta = menos confiança no resultado previsto."""
        base = 0.30
        osc_factor = min(0.35, osc_count * 0.08)
        hist_factor = 0.0
        if historical is not None:
            # Histórico negativo aumenta incerteza
            if historical < -0.1:
                hist_factor = min(0.25, abs(historical) * 0.5)
        risk_factor = risk * 0.10  # risco alto = mais incerteza
        return max(0.05, min(0.90, base + osc_factor + hist_factor + risk_factor))

    def _compute_confidence(
        self, gain: float, uncertainty: float,
        stability: float, historical: Optional[float],
    ) -> float:
        base = gain * 0.4 + stability * 0.3 + (1 - uncertainty) * 0.3
        if historical is not None and historical > 0:
            base = min(0.95, base + historical * 0.15)
        return max(0.05, min(0.95, base))


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engine = ConfidenceEngine()

    cases = [
        ("VRAM 93%, reduzir batch",   "batch_size","decrease",1, 0.78, {"vram_percent":93,"ram_percent":62,"gpu_util":58,"throughput":20,"temperature_c":74}, 0),
        ("VRAM 68%, aumentar batch",  "batch_size","increase",1, 0.20, {"vram_percent":68,"ram_percent":50,"gpu_util":55,"throughput":28,"temperature_c":68}, 0),
        ("Oscillation + aumentar",    "batch_size","increase",1, 0.30, {"vram_percent":72,"ram_percent":52,"gpu_util":60,"throughput":26,"temperature_c":70}, 3),
        ("RAM 85%, ativar offload",   "offload_device","set","cpu", 0.55, {"vram_percent":80,"ram_percent":85,"gpu_util":65,"throughput":18,"temperature_c":74}, 0),
        ("Precisão: fp16→bf16",       "precision","set","bf16", 0.40, {"vram_percent":88,"ram_percent":62,"gpu_util":80,"throughput":22,"temperature_c":78}, 1),
    ]

    print(f"\n{'─'*90}")
    print(f"{'Caso':<30} {'EV':>6} {'Conf':>6} {'Gain':>6} {'Roll':>6} {'Uncert':>7} {'Act':<5}")
    print(f"{'─'*90}")
    for label, param, change, val, risk, state, osc in cases:
        v = engine.evaluate(param, change, val, risk, state, osc)
        print(f"{label:<30} {v.expected_value:>6.3f} {v.confidence:>6.3f} {v.expected_gain:>6.3f} "
              f"{v.rollback_cost:>6.3f} {v.uncertainty:>7.3f} {'YES' if v.should_act else 'NO':<5}")
