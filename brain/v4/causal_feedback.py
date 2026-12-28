"""
brain/v4/causal_feedback.py
─────────────────────────────
G4 — Causal Feedback Engine

Resolve a confusão entre correlação e causalidade do FeedbackTracker v2.

Problema original:
  O FeedbackTracker comparava TODAS as métricas antes/depois, atribuindo
  melhora de temperatura (causada por decay natural) à ação de reduzir batch.
  Isso gerava scores inflados e políticas equivocadas.

Solução:
  Action Attribution Graph — cada ação tem exatamente as métricas que
  ela pode influenciar causalmente. Apenas essas métricas são medidas.
  Métricas não causalmente relacionadas são filtradas do score.

Attribution Graph fundamentado em física do hardware:
  batch_size:    VRAM (direto), throughput (direto), GPU util (indireto)
  offload:       RAM (direto), swap (direto), VRAM (indireto)
  precision:     VRAM (direto), throughput (direto), temperatura (leve)
  grad_accum:    throughput (direto, freq de update), GPU util (indireto)
  cache_size:    RAM (direto), batch_time (indireto)

Delayed Effect Tracking:
  Algumas ações têm efeito imediato (batch_size → VRAM: 1 ciclo)
  Outras têm efeito delayed (precision → temperatura: 3-5 ciclos)

Noise Filtering:
  Variação < NOISE_THRESHOLD não é considerada efeito causal
  (pode ser flutuação natural do workload)

Workload-aware Attribution:
  Para mining, mudança de GPU util tem peso maior
  Para scientific, throughput tem peso menor (convergência importa mais)
"""

import time
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple

logger = logging.getLogger(__name__)

# ── Action Attribution Graph ──────────────────────────────────

# {action_param: [(metric, causal_weight, delay_cycles, noise_threshold)]}
ACTION_ATTRIBUTION: Dict[str, List[Tuple[str, float, int, float]]] = {
    "batch_size": [
        ("vram_percent",  0.50, 1, 1.5),    # efeito direto e imediato
        ("throughput",    0.30, 1, 2.0),    # direto
        ("gpu_util",      0.20, 1, 3.0),    # indireto
    ],
    "gradient_accumulation_steps": [
        ("throughput",    0.55, 1, 2.0),    # direto (frequência de update muda)
        ("gpu_util",      0.30, 1, 3.0),    # indireto
        ("batch_time",    0.15, 1, 0.05),   # leve efeito em tempo por step
    ],
    "offload_device": [
        ("ram_percent",   0.55, 1, 2.0),    # direto e imediato
        ("vram_percent",  0.30, 1, 1.5),    # libera VRAM ao ativar offload
        ("throughput",    0.15, 2, 2.0),    # delay: transferência CPU↔GPU
    ],
    "precision": [
        ("vram_percent",  0.45, 1, 1.5),    # direto (fp16 usa ~50% de fp32)
        ("throughput",    0.40, 1, 2.0),    # direto (tensor cores mais eficientes)
        ("temperature_c", 0.15, 3, 1.0),   # delayed: menor compute → menos calor
    ],
    "prefetch_size": [
        ("batch_time",    0.60, 2, 0.05),
        ("gpu_util",      0.25, 2, 3.0),
        ("throughput",    0.15, 2, 2.0),
    ],
    "cache_size": [
        ("ram_percent",   0.70, 1, 2.0),
        ("batch_time",    0.20, 2, 0.05),
        ("throughput",    0.10, 2, 2.0),
    ],
    "scheduling_strategy": [
        ("throughput",    0.60, 3, 2.0),
        ("gpu_util",      0.40, 3, 3.0),
    ],
}

# Pesos de métricas por workload para score final
WORKLOAD_METRIC_WEIGHTS: Dict[str, Dict[str, float]] = {
    "gaming": {
        "vram_percent": 0.25, "throughput": 0.35, "gpu_util": 0.20,
        "ram_percent": 0.10, "temperature_c": 0.10, "batch_time": 0.0,
    },
    "render_3d": {
        "vram_percent": 0.30, "throughput": 0.30, "gpu_util": 0.20,
        "ram_percent": 0.10, "temperature_c": 0.10, "batch_time": 0.0,
    },
    "scientific": {
        "vram_percent": 0.20, "throughput": 0.20, "gpu_util": 0.15,
        "ram_percent": 0.20, "temperature_c": 0.15, "batch_time": 0.10,
    },
    "mining": {
        "vram_percent": 0.15, "throughput": 0.45, "gpu_util": 0.30,
        "ram_percent": 0.05, "temperature_c": 0.05, "batch_time": 0.0,
    },
    "inference": {
        "vram_percent": 0.25, "throughput": 0.30, "gpu_util": 0.15,
        "ram_percent": 0.15, "temperature_c": 0.10, "batch_time": 0.05,
    },
}


# ── Estruturas de dados ───────────────────────────────────────

@dataclass
class CausalRecord:
    """Registro de uma ação pendente de avaliação causal."""
    decision_id:   str
    parameter:     str
    change:        str
    value:         float
    workload:      str
    state_before:  dict              # snapshot antes da ação
    cycle_applied: int
    max_delay:     int               # máximo de ciclos para aguardar
    timestamp:     float = field(default_factory=time.time)
    evaluated:     bool  = False


@dataclass
class CausalEffect:
    """Efeito causal medido de uma ação."""
    decision_id:          str
    parameter:            str
    workload:             str
    causal_score:         float         # -1.0 a +1.0
    coincidental_score:   float         # score que teria se não fosse causal
    net_causal:           float         # causal - coincidental
    metric_contributions: Dict[str, float]   # por métrica
    noise_filtered:       List[str]     # métricas filtradas por ruído
    confidence:           float
    cycles_elapsed:       int
    classification:       str           # improved | worse | neutral | inconclusive


# ── Causal Feedback Engine ────────────────────────────────────

class CausalFeedbackEngine:
    """
    Motor de feedback causal com Action Attribution Graph.

    Diferença fundamental do FeedbackTracker v2:
      v2: compara ALL métricas → mistura correlação e causalidade
      v4: compara APENAS métricas causalmente relacionadas à ação

    Exemplo prático:
      Ação: reduzir batch_size
      Métricas causais: VRAM, throughput, gpu_util
      Métricas NÃO causais: temperatura, RAM (não medidas para esta ação)

      Se temperatura melhorou depois: coincidência (workload mudou)
      Se VRAM melhorou: efeito causal real → score positivo

    Thread-safety: usa deque + dict com lock externo recomendado
    """

    IMPROVED_THRESHOLD     = 0.08
    WORSE_THRESHOLD        = -0.08
    INCONCLUSIVE_THRESHOLD = 0.04    # variação muito pequena = inconclusivo

    def __init__(self, min_observation_cycles: int = 2):
        self._min_cycles = min_observation_cycles
        self._pending: Dict[str, CausalRecord] = {}
        self._effects: deque = deque(maxlen=200)
        self._cycle = 0

    # ── Interface pública ─────────────────────────────────────

    def record_action(
        self,
        decision_id:   str,
        parameter:     str,
        change:        str,
        value:         float,
        state_before:  dict,
        workload:      str,
        current_cycle: int,
    ) -> None:
        """
        Registra uma ação para avaliação causal futura.
        Deve ser chamado ANTES de aplicar a ação.
        """
        # Determina delay máximo baseado na ação
        attribution = ACTION_ATTRIBUTION.get(parameter, [])
        max_delay = max((d for _, _, d, _ in attribution), default=2) + 2

        record = CausalRecord(
            decision_id=decision_id,
            parameter=parameter,
            change=change,
            value=value,
            workload=workload,
            state_before={k: float(v) for k, v in state_before.items()
                          if isinstance(v, (int, float))},
            cycle_applied=current_cycle,
            max_delay=max_delay,
        )
        self._pending[decision_id] = record
        logger.debug(f"CausalFeedback: registrado {decision_id} ({parameter}={change})")

    def evaluate(
        self,
        decision_id:   str,
        state_after:   dict,
        current_cycle: int,
    ) -> Optional[CausalEffect]:
        """
        Avalia o efeito causal de uma ação.

        Retorna CausalEffect ou None se ainda não passou tempo suficiente.
        """
        self._cycle = current_cycle
        record = self._pending.get(decision_id)
        if not record:
            return None

        cycles_elapsed = current_cycle - record.cycle_applied
        if cycles_elapsed < self._min_cycles:
            return None

        if record.evaluated:
            self._pending.pop(decision_id, None)
            return None

        attribution = ACTION_ATTRIBUTION.get(record.parameter, [])
        if not attribution:
            self._pending.pop(decision_id, None)
            return None

        effect = self._compute_causal_effect(
            record, state_after, attribution, cycles_elapsed
        )
        record.evaluated = True
        self._effects.append(effect)
        self._pending.pop(decision_id, None)

        logger.info(
            f"CausalFeedback: {record.parameter}={record.change} → "
            f"{effect.classification} (score={effect.causal_score:+.3f}, "
            f"net={effect.net_causal:+.3f}, conf={effect.confidence:.2f})"
        )
        return effect

    def evaluate_all_ready(
        self, state_after: dict, current_cycle: int
    ) -> List[CausalEffect]:
        """Avalia todas as ações pendentes prontas para avaliação."""
        results = []
        expired = []
        for did, record in list(self._pending.items()):
            cycles = current_cycle - record.cycle_applied
            if cycles >= self._min_cycles:
                effect = self.evaluate(did, state_after, current_cycle)
                if effect:
                    results.append(effect)
            if cycles > record.max_delay + 3:
                expired.append(did)
        for did in expired:
            self._pending.pop(did, None)
        return results

    def get_parameter_reliability(self, parameter: str) -> float:
        """
        Score médio de confiabilidade de uma ação baseado em histórico.
        Usado pelo PolicyEngine para rankear políticas.
        """
        relevant = [e for e in self._effects if e.parameter == parameter
                    and e.confidence > 0.4]
        if len(relevant) < 2:
            return 0.5  # neutro sem dados
        return sum(e.net_causal for e in relevant) / len(relevant)

    def pending_count(self) -> int:
        return len(self._pending)

    # ── Cálculo de efeito causal ──────────────────────────────

    def _compute_causal_effect(
        self,
        record:           CausalRecord,
        state_after:      dict,
        attribution:      List[Tuple[str, float, int, float]],
        cycles_elapsed:   int,
    ) -> CausalEffect:
        """
        Computa o efeito causal isolando a contribuição da ação.

        Algoritmo:
          1. Para cada métrica causal:
             a. Mede delta antes → depois
             b. Filtra ruído (delta < noise_threshold → 0)
             c. Aplica penalty de delay (ação com delay longo = menos confiança)
             d. Multiplica por peso causal
          2. Score final = média ponderada dos deltas causais
          3. Confiança = f(elapsed cycles, noise ratio, workload stability)
        """
        before = record.state_before
        after  = {k: float(v) for k, v in state_after.items()
                  if isinstance(v, (int, float))}

        wl_weights = WORKLOAD_METRIC_WEIGHTS.get(
            record.workload, WORKLOAD_METRIC_WEIGHTS.get("inference", {})
        )

        metric_contributions = {}
        noise_filtered = []
        total_weight = 0.0
        causal_sum   = 0.0
        confidence_factors = []

        for metric, causal_weight, delay, noise_thresh in attribution:
            b_val = before.get(metric)
            a_val = after.get(metric)
            if b_val is None or a_val is None or b_val == 0:
                continue

            raw_delta = b_val - a_val  # positivo = métrica melhorou (menor)

            # Para throughput/gpu_util: subir é melhor
            if metric in ("throughput", "gpu_util"):
                raw_delta = a_val - b_val

            # Filtro de ruído
            if abs(raw_delta) < noise_thresh:
                noise_filtered.append(metric)
                continue

            # Normalização: delta como fração do valor original
            normalized = raw_delta / max(abs(b_val), 1.0)
            normalized = max(-1.0, min(1.0, normalized))

            # Penalty de delay: ação com delay > cycles_elapsed é incerta
            delay_confidence = min(1.0, cycles_elapsed / max(1, delay))

            # Peso workload-aware
            wl_w = wl_weights.get(metric, 0.10)
            combined_weight = causal_weight * 0.6 + wl_w * 0.4

            metric_contributions[metric] = round(normalized * delay_confidence, 4)
            causal_sum   += normalized * combined_weight * delay_confidence
            total_weight += combined_weight
            confidence_factors.append(delay_confidence)

        # Score causal normalizado
        causal_score = causal_sum / max(total_weight, 0.01)
        causal_score = max(-1.0, min(1.0, causal_score))

        # Score "coincidental" — o que seria esperado por variação natural
        # Aproximamos como: mudanças em métricas NÃO causais / total métricas
        non_causal_changes = []
        causal_metrics = {m for m, _, _, _ in attribution}
        for k in before:
            if k not in causal_metrics and k in after and before[k] != 0:
                delta = abs(after[k] - before[k]) / abs(before[k])
                non_causal_changes.append(delta)
        coincidental = sum(non_causal_changes) / max(1, len(non_causal_changes)) * 0.3

        net_causal = causal_score - coincidental * (1 if causal_score > 0 else -1)

        # Confiança
        confidence = (
            (sum(confidence_factors) / max(1, len(confidence_factors))) * 0.5 +
            (len(metric_contributions) / max(1, len(attribution))) * 0.3 +
            min(1.0, cycles_elapsed / 3) * 0.2
        )
        confidence = max(0.1, min(0.95, confidence))

        # Classificação
        if abs(net_causal) < self.INCONCLUSIVE_THRESHOLD:
            classification = "inconclusive"
        elif net_causal > self.IMPROVED_THRESHOLD:
            classification = "improved"
        elif net_causal < self.WORSE_THRESHOLD:
            classification = "worse"
        else:
            classification = "neutral"

        return CausalEffect(
            decision_id=record.decision_id,
            parameter=record.parameter,
            workload=record.workload,
            causal_score=round(causal_score, 4),
            coincidental_score=round(coincidental, 4),
            net_causal=round(net_causal, 4),
            metric_contributions=metric_contributions,
            noise_filtered=noise_filtered,
            confidence=round(confidence, 4),
            cycles_elapsed=cycles_elapsed,
            classification=classification,
        )


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engine = CausalFeedbackEngine(min_observation_cycles=1)

    print("── Teste 1: reduzir batch_size (deve ser improved) ─────")
    before = {"vram_percent":93,"ram_percent":62,"gpu_util":58,"throughput":20,"temperature_c":74}
    engine.record_action("d001","batch_size","decrease",1,before,"scientific",cycle=1)
    after  = {"vram_percent":81,"ram_percent":63,"gpu_util":70,"throughput":24,"temperature_c":73}
    fx = engine.evaluate("d001", after, current_cycle=2)
    print(f"  score={fx.causal_score:+.4f}  net={fx.net_causal:+.4f}  "
          f"class={fx.classification}  conf={fx.confidence:.2f}")
    print(f"  contributions={fx.metric_contributions}")
    print(f"  noise_filtered={fx.noise_filtered}")

    print("\n── Teste 2: temperatura melhora por decay natural ──────")
    before2 = {"vram_percent":80,"ram_percent":60,"gpu_util":72,"throughput":28,"temperature_c":82}
    engine.record_action("d002","batch_size","decrease",1,before2,"gaming",cycle=1)
    # VRAM melhorou mas throughput caiu — temperatura melhorou por natural cooling
    after2  = {"vram_percent":75,"ram_percent":61,"gpu_util":68,"throughput":22,"temperature_c":78}
    fx2 = engine.evaluate("d002", after2, current_cycle=2)
    print(f"  score={fx2.causal_score:+.4f}  net={fx2.net_causal:+.4f}  "
          f"class={fx2.classification}")
    print(f"  nota: temperatura melhorou mas NAO esta nas metricas causais de batch_size")

    print("\n── Teste 3: offload ativado (ram deve melhorar) ────────")
    before3 = {"vram_percent":88,"ram_percent":85,"gpu_util":65,"throughput":18,"temperature_c":74}
    engine.record_action("d003","offload_device","set","cpu",before3,"scientific",cycle=1)
    after3  = {"vram_percent":82,"ram_percent":70,"gpu_util":63,"throughput":15,"temperature_c":73}
    fx3 = engine.evaluate("d003", after3, current_cycle=3)
    print(f"  score={fx3.causal_score:+.4f}  net={fx3.net_causal:+.4f}  "
          f"class={fx3.classification}")
    print(f"  contributions={fx3.metric_contributions}")
