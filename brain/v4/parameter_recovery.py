"""
brain/v4/parameter_recovery.py
────────────────────────────────
G1 — Parameter Drift Recovery

Resolve o problema mais crítico identificado nos benchmarks:
todos os cenários terminavam com batch_size=1 porque o sistema
sabia reduzir mas não sabia recuperar.

Algoritmo de Recovery:
  1. Detecta janela de estabilidade (VRAM, Temp, Throughput dentro dos targets)
  2. Calcula Recovery Score composto (0.0–1.0)
  3. Determina target de recovery baseado em histórico ótimo do workload
  4. Agenda incrementos graduais com aceleração controlada por workload
  5. Monitora resultado a cada step e cancela se métricas pioram (anti-thrashing)

Anti-Thrashing:
  - Mínimo de STABILITY_WINDOW ciclos antes de tentar qualquer recovery
  - Aceleração máxima limitada por workload (scientific: muito lento)
  - Rollback automático se throughput cai > ROLLBACK_THRESHOLD após step
  - Cooldown entre tentativas de recovery

Complexidade: O(1) por avaliação
Overhead: < 100µs
"""

import time
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple
from enum import Enum

logger = logging.getLogger(__name__)


class RecoveryState(Enum):
    IDLE          = "idle"           # sem recovery necessário
    MONITORING    = "monitoring"     # aguardando estabilidade
    RECOVERING    = "recovering"     # incrementos ativos
    PAUSED        = "paused"         # pause temporário após piora
    ROLLBACK      = "rollback"       # revertendo recovery
    BLOCKED       = "blocked"        # condições não permitem recovery


# ── Perfil de recovery por workload ──────────────────────────

@dataclass
class RecoveryProfile:
    name:                str
    stability_window:    int    # ciclos mínimos de estabilidade
    step_size:           int    # incremento por step (batch units)
    max_acceleration:    float  # máx steps por ciclo (throttle)
    vram_ceiling:        float  # VRAM máxima para iniciar recovery
    temp_ceiling:        float  # temperatura máxima para recovery
    gpu_ceiling:         float  # GPU máxima para recovery
    cooldown_cycles:     int    # ciclos entre tentativas
    rollback_threshold:  float  # queda de throughput que cancela recovery (%)
    confidence_min:      float  # confiança mínima para iniciar


RECOVERY_PROFILES: Dict[str, RecoveryProfile] = {
    "gaming": RecoveryProfile(
        name="gaming",
        stability_window=4,         # rápido
        step_size=1,
        max_acceleration=1.0,
        vram_ceiling=75.0,          # conservador com VRAM
        temp_ceiling=76.0,          # muito conservador com temperatura
        gpu_ceiling=85.0,
        cooldown_cycles=3,
        rollback_threshold=0.12,    # 12% queda de throughput → rollback
        confidence_min=0.55,
    ),
    "render_3d": RecoveryProfile(
        name="render_3d",
        stability_window=5,
        step_size=1,
        max_acceleration=0.8,
        vram_ceiling=85.0,          # tolera VRAM mais alta
        temp_ceiling=80.0,
        gpu_ceiling=88.0,
        cooldown_cycles=4,
        rollback_threshold=0.15,
        confidence_min=0.50,
    ),
    "scientific": RecoveryProfile(
        name="scientific",
        stability_window=10,        # extremamente lento
        step_size=1,
        max_acceleration=0.3,       # muito gradual
        vram_ceiling=72.0,          # conservador
        temp_ceiling=74.0,
        gpu_ceiling=78.0,
        cooldown_cycles=8,
        rollback_threshold=0.08,    # muito sensível a piora
        confidence_min=0.70,        # alta confiança necessária
    ),
    "mining": RecoveryProfile(
        name="mining",
        stability_window=3,
        step_size=1,
        max_acceleration=1.2,
        vram_ceiling=80.0,
        temp_ceiling=82.0,
        gpu_ceiling=95.0,           # GPU alta é ok para mining
        cooldown_cycles=2,
        rollback_threshold=0.10,
        confidence_min=0.45,
    ),
    "inference": RecoveryProfile(
        name="inference",
        stability_window=5,
        step_size=1,
        max_acceleration=0.7,
        vram_ceiling=78.0,
        temp_ceiling=78.0,
        gpu_ceiling=85.0,
        cooldown_cycles=4,
        rollback_threshold=0.10,
        confidence_min=0.60,
    ),
    "unknown": RecoveryProfile(
        name="unknown",
        stability_window=7,
        step_size=1,
        max_acceleration=0.5,
        vram_ceiling=72.0,
        temp_ceiling=76.0,
        gpu_ceiling=82.0,
        cooldown_cycles=5,
        rollback_threshold=0.12,
        confidence_min=0.60,
    ),
}


# ── Snapshot de parâmetro para anti-thrash ────────────────────

@dataclass
class RecoveryStep:
    cycle:         int
    parameter:     str
    old_value:     float
    new_value:     float
    throughput_before: float
    workload:      str
    timestamp:     float = field(default_factory=time.time)


# ── Histórico ótimo por workload ──────────────────────────────

@dataclass
class WorkloadOptimalHistory:
    """Mantém o melhor batch_size observado para cada workload."""
    workload:         str
    best_batch:       int = 4
    best_throughput:  float = 0.0
    observations:     int = 0
    last_updated:     float = field(default_factory=time.time)

    def update(self, batch: int, throughput: float) -> None:
        self.observations += 1
        if throughput > self.best_throughput * 0.95:  # within 5% of best
            if batch > self.best_batch:
                self.best_batch = batch
                self.best_throughput = throughput
            elif throughput > self.best_throughput:
                self.best_throughput = throughput
        self.last_updated = time.time()


# ── Parameter Recovery Engine ─────────────────────────────────

class ParameterRecoveryEngine:
    """
    Motor de recuperação inteligente de parâmetros após drift.

    Responsabilidade única: aumentar parâmetros gradualmente quando seguro.
    NÃO reduz parâmetros (isso é responsabilidade do HotPath/SafetyGuard).

    Integração:
      - Chamado pelo loop_v4 na camada 2 (Policy + Recovery)
      - Consulta RiskEngine para verificar segurança
      - Notifica ParameterStore via retorno (não acessa diretamente)
      - Registra steps no FeedbackTracker causal para learning

    Thread-safety: stateful mas chamado apenas do loop principal
    """

    def __init__(self, config: Optional[dict] = None):
        self._cfg = config or {}
        self._state = RecoveryState.IDLE
        self._stable_cycles: int = 0
        self._cooldown_remaining: int = 0
        self._current_workload: str = "unknown"
        self._recovery_steps: deque = deque(maxlen=20)
        self._history: Dict[str, WorkloadOptimalHistory] = {}
        self._cycle: int = 0
        self._last_throughput: float = 0.0
        self._throughput_window: deque = deque(maxlen=8)
        self._oscillation_cycles_clear: int = 0  # ciclos sem oscillation

    # ── Interface pública ─────────────────────────────────────

    def evaluate(
        self,
        state:              dict,
        current_batch:      int,
        risk_score:         float,
        risk_assessment,             # RiskAssessment
        oscillation_count:  int,
        workload:           str = "unknown",
    ) -> Optional[dict]:
        """
        Avalia se é seguro e benéfico recuperar parâmetros.

        Returns:
            dict com action se recovery é recomendado, None caso contrário.
            Formato: {parameter, change, value, confidence, reason, recovery_step}
        """
        self._cycle += 1
        self._current_workload = workload
        profile = RECOVERY_PROFILES.get(workload, RECOVERY_PROFILES["unknown"])

        vram  = float(state.get("vram_percent",  0))
        temp  = float(state.get("temperature_c", 0) or 0)
        gpu   = float(state.get("gpu_util",      0))
        tp    = float(state.get("throughput",    0))
        self._throughput_window.append(tp)
        self._last_throughput = tp

        # Atualiza histórico ótimo
        self._update_optimal_history(workload, current_batch, tp)

        # Decrementa cooldown
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        # Oscilação limpa
        if oscillation_count == 0:
            self._oscillation_cycles_clear += 1
        else:
            self._oscillation_cycles_clear = 0

        # ── Verificações de bloqueio ──────────────────────────
        if risk_assessment.hard_lock or risk_assessment.emergency:
            self._state = RecoveryState.BLOCKED
            self._stable_cycles = 0
            return None

        if risk_score > 0.45:  # risco moderado-alto bloqueia recovery
            self._state = RecoveryState.MONITORING
            self._stable_cycles = 0
            return None

        if self._cooldown_remaining > 0:
            self._state = RecoveryState.PAUSED
            return None

        # ── Verifica se já está no ótimo ──────────────────────
        optimal = self._get_optimal_batch(workload)
        if current_batch >= optimal:
            self._state = RecoveryState.IDLE
            return None

        # ── Avalia estabilidade ───────────────────────────────
        is_stable = self._check_stability(vram, temp, gpu, tp, profile)

        if is_stable:
            self._stable_cycles += 1
        else:
            self._stable_cycles = max(0, self._stable_cycles - 1)

        # ── Calcula Recovery Score ────────────────────────────
        recovery_score, confidence = self._compute_recovery_score(
            vram, temp, gpu, tp, risk_score, profile, workload
        )

        if recovery_score < 0.40 or confidence < profile.confidence_min:
            if self._stable_cycles < profile.stability_window // 2:
                self._state = RecoveryState.MONITORING
            return None

        # ── Verifica janela de estabilidade ──────────────────
        if self._stable_cycles < profile.stability_window:
            self._state = RecoveryState.MONITORING
            logger.debug(
                f"Recovery monitoring: {self._stable_cycles}/{profile.stability_window} "
                f"ciclos estáveis (workload={workload})"
            )
            return None

        if self._oscillation_cycles_clear < profile.stability_window:
            self._state = RecoveryState.MONITORING
            return None

        # ── Gera step de recovery ─────────────────────────────
        self._state = RecoveryState.RECOVERING
        step_size = self._compute_step_size(profile, recovery_score)
        new_batch = min(optimal, current_batch + step_size)

        if new_batch <= current_batch:
            self._state = RecoveryState.IDLE
            return None

        reason = (
            f"Recovery {workload}: batch {current_batch}→{new_batch} "
            f"(target={optimal}, score={recovery_score:.2f}, conf={confidence:.2f}, "
            f"VRAM={vram:.0f}%, Temp={temp:.0f}°C, stable={self._stable_cycles}c)"
        )

        # Registra step para anti-thrash check
        step = RecoveryStep(
            cycle=self._cycle, parameter="batch_size",
            old_value=current_batch, new_value=new_batch,
            throughput_before=tp, workload=workload,
        )
        self._recovery_steps.append(step)

        logger.info(f"ParameterRecovery: {reason}")
        return {
            "parameter":  "batch_size",
            "change":     "increase",
            "value":      step_size,
            "confidence": round(confidence, 3),
            "reason":     reason,
            "recovery_step": True,
            "recovery_score": round(recovery_score, 3),
        }

    def notify_throughput_after_recovery(
        self,
        new_throughput: float,
        step: RecoveryStep,
    ) -> bool:
        """
        Verifica se o último step de recovery causou piora de throughput.
        Retorna True se deveria fazer rollback.
        """
        if not self._recovery_steps:
            return False

        profile = RECOVERY_PROFILES.get(step.workload, RECOVERY_PROFILES["unknown"])
        if step.throughput_before <= 0:
            return False

        drop = (step.throughput_before - new_throughput) / step.throughput_before
        if drop > profile.rollback_threshold:
            logger.warning(
                f"Recovery rollback: throughput caiu {drop:.1%} "
                f"(threshold={profile.rollback_threshold:.1%})"
            )
            self._state = RecoveryState.ROLLBACK
            self._cooldown_remaining = profile.cooldown_cycles * 2
            self._stable_cycles = 0
            return True

        return False

    def get_optimal_batch(self, workload: str) -> int:
        return self._get_optimal_batch(workload)

    def get_state(self) -> RecoveryState:
        return self._state

    def get_stable_cycles(self) -> int:
        return self._stable_cycles

    # ── Internos ──────────────────────────────────────────────

    def _check_stability(
        self, vram: float, temp: float, gpu: float,
        throughput: float, profile: RecoveryProfile,
    ) -> bool:
        """Verifica se as métricas estão em zona segura para recovery."""
        if vram > profile.vram_ceiling: return False
        if temp > profile.temp_ceiling: return False
        if gpu > profile.gpu_ceiling:   return False
        # Throughput estável (sem queda recente)
        if len(self._throughput_window) >= 3:
            recent = list(self._throughput_window)[-3:]
            if max(recent) > 0 and min(recent) / max(recent) < 0.80:
                return False  # variância alta
        return True

    def _compute_recovery_score(
        self, vram: float, temp: float, gpu: float,
        throughput: float, risk: float,
        profile: RecoveryProfile, workload: str,
    ) -> Tuple[float, float]:
        """
        Calcula score de recuperação (0.0–1.0) e confiança.
        Score alto = condições favoráveis para recovery.
        """
        # Headroom disponível
        vram_headroom  = max(0, profile.vram_ceiling - vram) / max(1, profile.vram_ceiling)
        temp_headroom  = max(0, profile.temp_ceiling - temp) / max(1, profile.temp_ceiling) if temp > 0 else 1.0
        gpu_headroom   = max(0, profile.gpu_ceiling  - gpu)  / max(1, profile.gpu_ceiling)

        # Throughput estável
        tp_stability = 1.0
        if len(self._throughput_window) >= 4:
            vals = list(self._throughput_window)[-4:]
            if max(vals) > 0:
                tp_stability = min(vals) / max(vals)

        # Score composto (headroom * estabilidade * (1 - risk))
        score = (
            vram_headroom * 0.35 +
            temp_headroom * 0.25 +
            gpu_headroom  * 0.15 +
            tp_stability  * 0.15 +
            (1.0 - min(1.0, risk * 2)) * 0.10
        )

        # Confiança baseada em ciclos de estabilidade
        confidence = min(0.95, self._stable_cycles / max(1, profile.stability_window) * 0.8 +
                          (self._oscillation_cycles_clear / max(1, profile.stability_window * 2)) * 0.15)

        return round(score, 4), round(confidence, 4)

    def _compute_step_size(self, profile: RecoveryProfile, score: float) -> int:
        """
        Tamanho do incremento baseado no score e perfil do workload.
        score alto + workload rápido = incremento maior
        """
        base = profile.step_size
        accel = profile.max_acceleration
        # Nunca mais que 2 de uma vez, mesmo com score perfeito
        size = max(1, min(2, round(base * accel * score)))
        return size

    def _get_optimal_batch(self, workload: str) -> int:
        """Target de batch size baseado no histórico ótimo."""
        hist = self._history.get(workload)
        if hist and hist.observations >= 3:
            return hist.best_batch
        # Default por workload se não há histórico
        defaults = {
            "gaming": 6, "render_3d": 4, "scientific": 4,
            "mining": 8, "inference": 8, "unknown": 4,
        }
        return defaults.get(workload, 4)

    def _update_optimal_history(self, workload: str, batch: int, tp: float) -> None:
        if workload not in self._history:
            self._history[workload] = WorkloadOptimalHistory(workload=workload)
        if batch > 1 and tp > 0:
            self._history[workload].update(batch, tp)


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from brain.v4.risk_engine import RiskEngine, RiskAssessment

    engine = ParameterRecoveryEngine()
    risk_e = RiskEngine()

    print("\n── Scientific: Recovery extremamente lento ─────────────")
    batch = 1
    for i in range(20):
        state = {"vram_percent": 68+i*0.3, "ram_percent": 55, "gpu_util": 65+i*0.2,
                 "throughput": 22+i*0.1, "temperature_c": 71+i*0.1}
        risk = risk_e.evaluate(state, workload="scientific")
        action = engine.evaluate(state, current_batch=batch, risk_score=risk.risk_score,
                                 risk_assessment=risk, oscillation_count=0, workload="scientific")
        if action:
            batch += action["value"]
            print(f"  ciclo {i+1:2d}: batch {int(action['old_value'] if 'old_value' in action else batch-action['value'])}→{batch}  "
                  f"score={action['recovery_score']:.2f}  state={engine.get_state().value}")
        else:
            print(f"  ciclo {i+1:2d}: {engine.get_state().value:12s}  batch={batch}  "
                  f"stable_cycles={engine.get_stable_cycles()}")
