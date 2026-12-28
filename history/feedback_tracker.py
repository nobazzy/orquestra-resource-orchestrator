"""
history/feedback_tracker.py
────────────────────────────
Fecha o loop de feedback medindo o impacto real de cada decisão.

Problema original: o result era sempre "neutral" porque não havia
forma de comparar o estado antes e depois de uma ação.

Solução: compara snapshots de telemetria N ciclos após a ação
e classifica automaticamente como improved / worse / neutral.

Métricas avaliadas (ponderadas):
  - VRAM:       peso 0.35 — principal preocupação
  - GPU util:   peso 0.30 — eficiência
  - RAM:        peso 0.20 — estabilidade
  - Throughput: peso 0.15 — performance
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, List

logger = logging.getLogger(__name__)


# ── Snapshot para comparação ──────────────────────────────────

@dataclass
class TelemetrySnapshot:
    vram_percent:   float
    gpu_util:       float
    ram_percent:    float
    throughput:     float
    batch_time:     float
    timestamp:      float = field(default_factory=time.time)

    @classmethod
    def from_state(cls, state: dict) -> "TelemetrySnapshot":
        return cls(
            vram_percent=state.get("vram_percent",  0),
            gpu_util=    state.get("gpu_util",      0),
            ram_percent= state.get("ram_percent",   0),
            throughput=  state.get("throughput",    0),
            batch_time=  state.get("batch_time",    1),
        )


# ── Resultado de feedback ─────────────────────────────────────

@dataclass
class FeedbackResult:
    classification: str        # improved | worse | neutral
    score:          float      # -1.0 (péssimo) a +1.0 (ótimo)
    details:        dict       # breakdown por métrica
    elapsed_cycles: int


# ── Tracker ───────────────────────────────────────────────────

class FeedbackTracker:
    """
    Compara o estado antes e depois de uma decisão e classifica
    automaticamente o resultado.

    Uso:
        tracker = FeedbackTracker()

        # Antes de aplicar a decisão
        tracker.record_before(state_before, decision_id=42)

        # N ciclos depois
        result = tracker.evaluate(state_after, decision_id=42)
        log.update_result(record, DecisionResult[result.classification.upper()])
    """

    # Pesos por métrica (somam 1.0)
    WEIGHTS = {
        "vram":       0.35,
        "gpu":        0.30,
        "ram":        0.20,
        "throughput": 0.15,
    }

    # Thresholds para classificação
    IMPROVED_THRESHOLD = 0.08   # score > +0.08 → improved
    WORSE_THRESHOLD    = -0.08  # score < -0.08 → worse

    def __init__(self, observation_cycles: int = 2):
        """
        Args:
            observation_cycles: quantos ciclos esperar antes de avaliar.
                                2 ciclos = ~60s com intervalo padrão de 30s.
        """
        self._observation_cycles = observation_cycles
        self._pending: dict[int, dict] = {}   # decision_id → {before, cycle_applied}

    # ── Interface pública ─────────────────────────────────────

    def record_before(self, state: dict, decision_id: int, cycle: int) -> None:
        """Registra snapshot antes de aplicar a decisão."""
        self._pending[decision_id] = {
            "before":        TelemetrySnapshot.from_state(state),
            "cycle_applied": cycle,
        }
        logger.debug(f"[feedback] Snapshot 'before' registrado para decisão {decision_id}")

    def evaluate(self, state: dict, decision_id: int, current_cycle: int) -> Optional[FeedbackResult]:
        """
        Avalia o impacto da decisão comparando com o snapshot anterior.

        Retorna None se ainda não passou ciclos suficientes.
        """
        entry = self._pending.get(decision_id)
        if not entry:
            return None

        cycles_elapsed = current_cycle - entry["cycle_applied"]
        if cycles_elapsed < self._observation_cycles:
            logger.debug(
                f"[feedback] Aguardando {self._observation_cycles - cycles_elapsed} "
                f"ciclo(s) para avaliar decisão {decision_id}"
            )
            return None

        before  = entry["before"]
        after   = TelemetrySnapshot.from_state(state)
        result  = self._compute_score(before, after, cycles_elapsed)

        del self._pending[decision_id]
        logger.info(
            f"[feedback] Decisão {decision_id}: {result.classification} "
            f"(score={result.score:+.3f}, ciclos={cycles_elapsed})"
        )
        return result

    def pending_count(self) -> int:
        return len(self._pending)

    # ── Cálculo de score ──────────────────────────────────────

    def _compute_score(
        self,
        before: TelemetrySnapshot,
        after:  TelemetrySnapshot,
        elapsed: int,
    ) -> FeedbackResult:
        """
        Score positivo = melhora, negativo = piora.

        Lógica por métrica:
          VRAM:       baixar é bom (se estava > 80%), subir com espaço é ok
          GPU:        aproximar de 80% é bom, afastar é ruim
          RAM:        baixar é sempre bom
          Throughput: subir é bom
        """
        details = {}
        total_score = 0.0

        # VRAM — penaliza aumento se estava alta, premia redução
        vram_delta = before.vram_percent - after.vram_percent   # positivo = melhorou
        if before.vram_percent > 85:
            vram_score = vram_delta / 20       # redução de 20pp = score +1.0
        elif before.vram_percent < 65:
            # Se estava baixa e aumentou um pouco, é ok
            vram_score = -vram_delta / 30 if vram_delta < 0 else 0
        else:
            vram_score = vram_delta / 30
        details["vram"] = round(min(1.0, max(-1.0, vram_score)), 3)
        total_score += details["vram"] * self.WEIGHTS["vram"]

        # GPU — target 75–90%, penaliza desvio
        gpu_target = 82.0
        dist_before = abs(before.gpu_util - gpu_target)
        dist_after  = abs(after.gpu_util  - gpu_target)
        gpu_score   = (dist_before - dist_after) / 30
        details["gpu"] = round(min(1.0, max(-1.0, gpu_score)), 3)
        total_score += details["gpu"] * self.WEIGHTS["gpu"]

        # RAM — baixar é sempre bom
        ram_delta  = before.ram_percent - after.ram_percent
        ram_score  = ram_delta / 20
        details["ram"] = round(min(1.0, max(-1.0, ram_score)), 3)
        total_score += details["ram"] * self.WEIGHTS["ram"]

        # Throughput — aumento proporcional
        if before.throughput > 0:
            thru_change = (after.throughput - before.throughput) / before.throughput
            thru_score  = thru_change * 2    # +10% throughput = +0.2 score
        else:
            thru_score = 0.0
        details["throughput"] = round(min(1.0, max(-1.0, thru_score)), 3)
        total_score += details["throughput"] * self.WEIGHTS["throughput"]

        total_score = round(max(-1.0, min(1.0, total_score)), 4)

        if total_score > self.IMPROVED_THRESHOLD:
            classification = "improved"
        elif total_score < self.WORSE_THRESHOLD:
            classification = "worse"
        else:
            classification = "neutral"

        return FeedbackResult(
            classification=classification,
            score=total_score,
            details=details,
            elapsed_cycles=elapsed,
        )


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tracker = FeedbackTracker(observation_cycles=1)

    scenarios = [
        ("VRAM reduziu (melhorou)",
         {"vram_percent":93,"gpu_util":58,"ram_percent":62,"throughput":20,"batch_time":1.2},
         {"vram_percent":81,"gpu_util":70,"ram_percent":60,"throughput":24,"batch_time":1.0}),
        ("VRAM subiu (piorou)",
         {"vram_percent":80,"gpu_util":70,"ram_percent":55,"throughput":28,"batch_time":0.9},
         {"vram_percent":94,"gpu_util":55,"ram_percent":58,"throughput":18,"batch_time":1.4}),
        ("Mudança mínima (neutro)",
         {"vram_percent":78,"gpu_util":75,"ram_percent":58,"throughput":30,"batch_time":0.85},
         {"vram_percent":79,"gpu_util":76,"ram_percent":59,"throughput":30,"batch_time":0.86}),
    ]

    for label, before, after in scenarios:
        tracker.record_before(before, decision_id=1, cycle=1)
        result = tracker.evaluate(after, decision_id=1, current_cycle=2)
        print(f"\n{label}")
        print(f"  Classificação: {result.classification}  score={result.score:+.4f}")
        print(f"  Detalhes:      {result.details}")
