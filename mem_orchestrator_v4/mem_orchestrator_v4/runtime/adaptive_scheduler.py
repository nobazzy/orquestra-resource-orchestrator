"""
runtime/adaptive_scheduler.py
───────────────────────────────
G6 — Adaptive Loop Scheduler

Substitui o loop fixo de 30s por um scheduler que adapta o intervalo
baseado no estado atual do sistema.

Princípio: ciclos curtos quando o sistema está instável ou em risco,
ciclos longos quando está estável. Isso reduz overhead em sistemas
estáveis e aumenta reatividade em situações críticas.

Intervalos por cenário:
  emergency:  0.5s  — reação imediata
  gaming:     1–5s  — alta volatilidade de frame time
  inference:  2–10s — latência sensível
  scientific: 20–60s — ciclos longos, estabilidade prioritária
  idle:       60–120s — quase sem workload

Anti-spam:
  Mesmo em emergência, não executa mais de 1 ciclo por segundo
  (previne loop infinito que consome mais recursos do que economiza)

Burst Mode:
  Quando ETA de breach < 30s, entra em burst (intervalo mínimo × 0.5)
  por no máximo 5 ciclos consecutivos

Stability Window:
  Sistema só retorna ao intervalo normal após N ciclos consecutivos
  dentro dos targets (evita flutuação do próprio intervalo)
"""

import time
import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ── Perfis por workload ───────────────────────────────────────

@dataclass
class ScheduleProfile:
    name:               str
    min_interval_s:     float   # mínimo absoluto
    max_interval_s:     float   # máximo em estado estável
    volatile_interval_s: float  # quando em volatilidade
    emergency_interval_s: float # quando em emergência
    stability_window:   int     # ciclos para voltar ao max_interval
    burst_multiplier:   float   # fator de aceleração em burst mode


SCHEDULE_PROFILES = {
    "gaming": ScheduleProfile(
        name="gaming", min_interval_s=1.0, max_interval_s=5.0,
        volatile_interval_s=1.5, emergency_interval_s=0.5,
        stability_window=4, burst_multiplier=0.4,
    ),
    "render_3d": ScheduleProfile(
        name="render_3d", min_interval_s=5.0, max_interval_s=30.0,
        volatile_interval_s=8.0, emergency_interval_s=2.0,
        stability_window=5, burst_multiplier=0.5,
    ),
    "scientific": ScheduleProfile(
        name="scientific", min_interval_s=20.0, max_interval_s=60.0,
        volatile_interval_s=25.0, emergency_interval_s=5.0,
        stability_window=10, burst_multiplier=0.6,
    ),
    "mining": ScheduleProfile(
        name="mining", min_interval_s=5.0, max_interval_s=30.0,
        volatile_interval_s=8.0, emergency_interval_s=2.0,
        stability_window=4, burst_multiplier=0.5,
    ),
    "inference": ScheduleProfile(
        name="inference", min_interval_s=2.0, max_interval_s=10.0,
        volatile_interval_s=3.0, emergency_interval_s=1.0,
        stability_window=5, burst_multiplier=0.4,
    ),
    "idle": ScheduleProfile(
        name="idle", min_interval_s=60.0, max_interval_s=120.0,
        volatile_interval_s=60.0, emergency_interval_s=10.0,
        stability_window=8, burst_multiplier=0.8,
    ),
    "unknown": ScheduleProfile(
        name="unknown", min_interval_s=10.0, max_interval_s=30.0,
        volatile_interval_s=15.0, emergency_interval_s=3.0,
        stability_window=6, burst_multiplier=0.5,
    ),
}


@dataclass
class ScheduleDecision:
    interval_s:     float
    reason:         str
    mode:           str          # normal | volatile | emergency | burst | idle
    workload:       str
    stability_cycles: int
    burst_remaining: int


class AdaptiveLoopScheduler:
    """
    Scheduler adaptativo que ajusta o intervalo do loop em tempo real.

    Lógica de decisão (hierárquica):
      1. Emergency:  ETA < 15s OR risk > 0.85 → interval mínimo
      2. Burst:      ETA < 30s → interval mínimo × burst_multiplier
      3. Volatile:   risk > 0.50 OR oscillation > 0 → volatile_interval
      4. Recovering: recovery ativo → intervalo levemente maior que normal
      5. Stable:     todos os targets OK → max_interval (economia de recursos)

    Hysteresis:
      Intervalo não aumenta até STABILITY_WINDOW ciclos consecutivos estáveis
      Intervalo pode diminuir imediatamente

    Anti-spam:
      Minimum absolute interval = 0.5s independente do workload
      Anti-contention: se o ciclo anterior levou > interval atual, espera 0s
    """

    ABSOLUTE_MIN_INTERVAL_S = 0.5    # nunca mais de 2 ciclos/segundo
    MAX_BURST_CYCLES         = 5     # burst por no máximo N ciclos

    def __init__(self):
        self._lock = threading.RLock()
        self._current_interval: float = 30.0
        self._workload: str = "unknown"
        self._stable_cycles: int = 0
        self._burst_remaining: int = 0
        self._volatility_window: deque = deque(maxlen=6)
        self._last_cycle_duration: float = 0.0
        self._last_schedule_time: float = 0.0
        self._cycle: int = 0

    # ── Interface pública ─────────────────────────────────────

    def compute_next_interval(
        self,
        risk_score:          float,
        eta_breach_s:        Optional[float],
        oscillation_count:   int,
        workload:            str,
        recovery_active:     bool = False,
        last_cycle_duration: float = 0.0,
    ) -> ScheduleDecision:
        """
        Calcula o próximo intervalo de ciclo.

        Args:
            risk_score:          score de risco atual (0.0–1.0)
            eta_breach_s:        segundos até próximo breach (None = sem breach)
            oscillation_count:   oscilações detectadas recentemente
            workload:            nome do workload atual
            recovery_active:     True se recovery está em andamento
            last_cycle_duration: duração do último ciclo em segundos

        Returns:
            ScheduleDecision com o intervalo e justificativa
        """
        with self._lock:
            self._cycle += 1
            self._workload = workload
            self._last_cycle_duration = last_cycle_duration
            profile = SCHEDULE_PROFILES.get(workload, SCHEDULE_PROFILES["unknown"])

            # Volatilidade: risco alto OU oscilação
            is_volatile = risk_score > 0.45 or oscillation_count > 0
            self._volatility_window.append(1 if is_volatile else 0)

            # ── Nível 1: Emergência ───────────────────────────
            if risk_score > 0.85 or (eta_breach_s is not None and eta_breach_s < 15):
                self._stable_cycles = 0
                self._burst_remaining = 0
                interval = max(
                    self.ABSOLUTE_MIN_INTERVAL_S,
                    profile.emergency_interval_s,
                )
                reason = (
                    f"EMERGÊNCIA: risk={risk_score:.2f}"
                    if risk_score > 0.85
                    else f"ETA={eta_breach_s:.0f}s < 15s"
                )
                return self._make_decision(interval, reason, "emergency", profile, workload)

            # ── Nível 2: Burst mode ───────────────────────────
            if eta_breach_s is not None and eta_breach_s < 30:
                if self._burst_remaining <= 0:
                    self._burst_remaining = self.MAX_BURST_CYCLES
                self._burst_remaining -= 1
                self._stable_cycles = 0
                interval = max(
                    self.ABSOLUTE_MIN_INTERVAL_S,
                    profile.volatile_interval_s * profile.burst_multiplier,
                )
                return self._make_decision(
                    interval, f"BURST: ETA={eta_breach_s:.0f}s < 30s ({self._burst_remaining} restantes)",
                    "burst", profile, workload
                )
            else:
                self._burst_remaining = 0

            # ── Nível 3: Volatilidade ─────────────────────────
            recent_volatile = sum(self._volatility_window)
            if recent_volatile >= 2 or is_volatile:
                self._stable_cycles = 0
                # Intervalo proporcional à volatilidade
                vol_ratio = recent_volatile / max(1, len(self._volatility_window))
                interval = (
                    profile.volatile_interval_s +
                    (profile.min_interval_s - profile.volatile_interval_s) * vol_ratio
                )
                interval = max(profile.min_interval_s, interval)
                return self._make_decision(
                    interval, f"VOLÁTIL: risk={risk_score:.2f}, osc={oscillation_count}",
                    "volatile", profile, workload
                )

            # ── Nível 4: Recovery ─────────────────────────────
            if recovery_active:
                self._stable_cycles = 0
                interval = profile.volatile_interval_s * 1.3
                return self._make_decision(
                    interval, "recovery ativo — monitoramento frequente",
                    "recovering", profile, workload
                )

            # ── Nível 5: Estável ──────────────────────────────
            self._stable_cycles += 1

            if self._stable_cycles < profile.stability_window:
                # Ainda na janela de estabilização — usa intervalo intermediário
                progress = self._stable_cycles / profile.stability_window
                interval = (
                    profile.volatile_interval_s +
                    (profile.max_interval_s - profile.volatile_interval_s) * progress
                )
            else:
                # Totalmente estável — intervalo máximo (mínimo overhead)
                interval = profile.max_interval_s

            # Hysteresis: limita aumento apenas quando JÁ está em zona normal
            # (não aplica ao transitar de emergência/burst para estável)
            profile_min = profile.min_interval_s
            if (self._current_interval > profile_min * 0.9 and
                    interval > self._current_interval * 2.0):
                interval = self._current_interval * 2.0

            reason = f"estável ({self._stable_cycles} ciclos) workload={workload}"
            mode = "stable" if self._stable_cycles >= profile.stability_window else "stabilizing"
            return self._make_decision(interval, reason, mode, profile, workload)

    def record_cycle_duration(self, duration_s: float) -> None:
        with self._lock:
            self._last_cycle_duration = duration_s

    def get_current_interval(self) -> float:
        with self._lock:
            return self._current_interval

    def force_emergency_interval(self) -> None:
        """Força intervalo mínimo imediatamente (chamado pelo hot path em emergência)."""
        with self._lock:
            self._current_interval = self.ABSOLUTE_MIN_INTERVAL_S
            self._stable_cycles = 0

    # ── Interno ───────────────────────────────────────────────

    def _make_decision(
        self, interval: float, reason: str, mode: str,
        profile: "ScheduleProfile", workload: str,
    ) -> ScheduleDecision:
        # Anti-spam: nunca menor que absolute min
        interval = max(self.ABSOLUTE_MIN_INTERVAL_S, interval)
        # Se ciclo anterior demorou mais que o intervalo, não precisa esperar
        if self._last_cycle_duration >= interval:
            interval = 0.1  # next cycle immediately
        self._current_interval = interval
        return ScheduleDecision(
            interval_s=round(interval, 2),
            reason=reason,
            mode=mode,
            workload=workload,
            stability_cycles=self._stable_cycles,
            burst_remaining=self._burst_remaining,
        )


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    scheduler = AdaptiveLoopScheduler()

    scenarios = [
        ("Gaming estável",    0.25, None, 0, "gaming",     False),
        ("Gaming volátil",    0.55, None, 1, "gaming",     False),
        ("ETA breach 25s",    0.60, 25.0, 0, "gaming",     False),
        ("Emergência",        0.88, 8.0,  2, "gaming",     False),
        ("Scientific estável",0.20, None, 0, "scientific", False),
        ("Scientific volátil",0.48, None, 0, "scientific", False),
        ("Inference normal",  0.30, None, 0, "inference",  False),
        ("Recovery ativo",    0.28, None, 0, "scientific", True),
        ("Idle",              0.05, None, 0, "idle",       False),
    ]

    print(f"\n{'─'*75}")
    print(f"{'Cenário':<25} {'Interval':>9} {'Mode':<14} {'Stable':>7} {'Reason'}")
    print(f"{'─'*75}")
    for label, risk, eta, osc, wl, rec in scenarios:
        d = scheduler.compute_next_interval(risk, eta, osc, wl, rec)
        print(f"{label:<25} {d.interval_s:>8.1f}s {d.mode:<14} {d.stability_cycles:>7}  {d.reason[:35]}")
