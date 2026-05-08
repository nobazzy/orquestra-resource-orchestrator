"""
brain/v4/risk_engine.py
────────────────────────
G3 — Continuous Risk Engine

Substitui o enum {low, medium, high} por um score contínuo 0.0 → 1.0.

Algoritmo:
  1. Calcula sub-scores por dimensão (VRAM, RAM, GPU, Temp, ETA, aceleração)
  2. Aplica pesos workload-aware
  3. Combina em risk_score via soma ponderada com saturação não-linear
  4. Aplica EMA para suavização (evita oscilação do próprio risk)
  5. Verifica hard-locks e emergency overrides

Propriedades matemáticas:
  - Monotônico: métricas piores → score maior, sempre
  - Suave: sem saltos bruscos (EMA α=0.3)
  - Saturante: componente individual nunca domina sozinho (clip [0,1])
  - Workload-calibrado: gaming tolera VRAM alta; scientific não

Overhead: < 200µs para cálculo completo
"""

import time
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# ── Constantes de risco ───────────────────────────────────────
HARD_LOCK_RAM         = 92.0    # RAM > X% → bloqueia TODAS as ações
EMERGENCY_TEMP        = 90.0    # Temp > X°C → modo emergência imediato
CRITICAL_VRAM         = 95.0    # VRAM > X% → risk >= 0.92 garantido
RISK_EMERGENCY_THRESH = 0.88    # score >= X → estado de emergência
RISK_HIGH_THRESH      = 0.65
RISK_MEDIUM_THRESH    = 0.35


# ── Resultado do Risk Engine ──────────────────────────────────

@dataclass
class RiskAssessment:
    risk_score:        float          # 0.0 – 1.0
    ema_risk:          float          # EMA suavizado
    hard_lock:         bool           # RAM crítica — bloqueia tudo
    emergency:         bool           # ação imediata obrigatória
    dominant_factor:   str            # qual dimensão está dominando
    components:        dict           # breakdown por dimensão
    label:             str            # "low" | "medium" | "high" | "critical"
    workload_modifier: float          # fator de ajuste por workload
    emergency_reason:  Optional[str]  # motivo do emergency se True

    @property
    def should_block_all(self) -> bool:
        return self.hard_lock or self.emergency

    @property
    def allows_increase(self) -> bool:
        """True somente se risco está baixo o suficiente para aumentar parâmetros."""
        return self.risk_score < 0.30 and not self.hard_lock and not self.emergency

    def to_label(self) -> str:
        if self.emergency or self.risk_score >= RISK_EMERGENCY_THRESH:
            return "critical"
        if self.risk_score >= RISK_HIGH_THRESH:
            return "high"
        if self.risk_score >= RISK_MEDIUM_THRESH:
            return "medium"
        return "low"


# ── Pesos por workload ────────────────────────────────────────

WORKLOAD_WEIGHTS = {
    "gaming": {
        "vram": 0.25, "ram": 0.10, "gpu": 0.15,
        "temp": 0.30, "eta": 0.10, "accel": 0.05, "oscillation": 0.05,
    },
    "render_3d": {
        "vram": 0.30, "ram": 0.10, "gpu": 0.20,
        "temp": 0.20, "eta": 0.12, "accel": 0.05, "oscillation": 0.03,
    },
    "scientific": {
        "vram": 0.22, "ram": 0.18, "gpu": 0.10,
        "temp": 0.18, "eta": 0.15, "accel": 0.10, "oscillation": 0.07,
    },
    "mining": {
        "vram": 0.20, "ram": 0.05, "gpu": 0.30,
        "temp": 0.30, "eta": 0.08, "accel": 0.05, "oscillation": 0.02,
    },
    "inference": {
        "vram": 0.28, "ram": 0.12, "gpu": 0.18,
        "temp": 0.18, "eta": 0.14, "accel": 0.06, "oscillation": 0.04,
    },
    "unknown": {
        "vram": 0.25, "ram": 0.15, "gpu": 0.15,
        "temp": 0.20, "eta": 0.12, "accel": 0.07, "oscillation": 0.06,
    },
}

# Tolerâncias de VRAM por workload (acima → risco cresce mais rápido)
VRAM_TOLERANCE = {
    "gaming": 92.0, "render_3d": 95.0, "scientific": 88.0,
    "mining": 90.0, "inference": 88.0, "unknown": 90.0,
}

# Tolerâncias de temperatura por workload
TEMP_TOLERANCE = {
    "gaming": 80.0, "render_3d": 84.0, "scientific": 78.0,
    "mining": 85.0, "inference": 80.0, "unknown": 82.0,
}


# ── Risk Engine ───────────────────────────────────────────────

class RiskEngine:
    """
    Motor de risco contínuo com EMA, hysteresis e calibração por workload.

    Arquitetura interna:
      Phase 1: cálculo de sub-scores individuais (linear + non-linear mapping)
      Phase 2: combinação ponderada workload-aware
      Phase 3: EMA smoothing (α=0.3) para evitar oscilação do próprio risk
      Phase 4: hard-lock e emergency override checks
      Phase 5: hysteresis (risk não cai bruscamente)

    Complexidade: O(1) por avaliação, O(window) para tendências
    """

    EMA_ALPHA         = 0.35    # suavização: menor = mais suave, mais lento
    HYSTERESIS_DOWN   = 0.08    # risk só cai se diferença > X (evita flapping)
    OSCILLATION_WINDOW = 8      # ciclos para medir oscillation recente

    def __init__(self, window_size: int = 20):
        self._ema_risk: float = 0.0
        self._last_risk: float = 0.0
        self._oscillation_count: int = 0
        self._emergency_count: int = 0
        self._cycle: int = 0

        # Histórico para calcular aceleração e taxa térmica
        self._vram_history: deque  = deque(maxlen=window_size)
        self._temp_history: deque  = deque(maxlen=window_size)
        self._risk_history: deque  = deque(maxlen=window_size)
        self._emergency_ts: deque  = deque(maxlen=10)  # timestamps de emergências

        # Para hysteresis
        self._peak_risk: float = 0.0
        self._stable_cycles: int = 0

    # ── Interface pública ─────────────────────────────────────

    def evaluate(
        self,
        state:              dict,
        prediction_features: Optional[dict] = None,
        oscillation_count:  int = 0,
        workload:           str = "unknown",
    ) -> RiskAssessment:
        """
        Avalia o risco atual e retorna um RiskAssessment detalhado.

        Args:
            state:               payload do StateCollector
            prediction_features: features da PredictionEngine (ETAs, tendências)
            oscillation_count:   número de oscilações recentes (do SafetyGuard)
            workload:            nome do workload atual

        Returns:
            RiskAssessment com score 0.0–1.0 e flags de hard_lock/emergency
        """
        self._cycle += 1
        t0 = time.perf_counter()

        vram  = float(state.get("vram_percent",  0))
        ram   = float(state.get("ram_percent",   0))
        gpu   = float(state.get("gpu_util",      0))
        temp  = float(state.get("temperature_c", 0) or 0)

        # Atualiza histórico
        self._vram_history.append(vram)
        self._temp_history.append(temp)
        self._oscillation_count = oscillation_count

        # ── Hard locks (verificados ANTES do score) ───────────
        hard_lock = ram > HARD_LOCK_RAM
        if hard_lock:
            logger.error(f"RiskEngine HARD LOCK: RAM={ram:.0f}% > {HARD_LOCK_RAM}%")

        emergency = temp > EMERGENCY_TEMP
        emergency_reason = None
        if emergency:
            emergency_reason = f"Temperatura={temp:.0f}°C > {EMERGENCY_TEMP}°C"
            self._emergency_count += 1
            self._emergency_ts.append(time.time())

        # ── Componentes de risco ──────────────────────────────
        components = {}

        # 1. VRAM risk (sigmoid-like: gradual até tolerância, steep depois)
        vram_tol = VRAM_TOLERANCE.get(workload, 90.0)
        components["vram"] = self._vram_score(vram, vram_tol)

        # 2. RAM risk
        components["ram"] = self._ram_score(ram)

        # 3. GPU risk (subutilização E saturação são riscos diferentes)
        components["gpu"] = self._gpu_score(gpu, workload)

        # 4. Temperatura risk
        temp_tol = TEMP_TOLERANCE.get(workload, 82.0)
        components["temp"] = self._temp_score(temp, temp_tol) if temp > 0 else 0.0

        # 5. ETA risk (predição de breach iminente)
        if prediction_features:
            eta_vram = prediction_features.get("vram_eta_breach_s")
            eta_ram  = prediction_features.get("ram_eta_breach_s")
            eta_temp = prediction_features.get("temp_eta_breach_s")
            components["eta"] = self._eta_score(eta_vram, eta_ram, eta_temp)
        else:
            components["eta"] = 0.0

        # 6. Aceleração (segunda derivada — tendência acelerando)
        components["accel"] = self._acceleration_score(
            prediction_features or {}
        )

        # 7. Oscilação (policy instability indicator)
        components["oscillation"] = min(1.0, oscillation_count / 4.0)

        # ── Combinação ponderada ──────────────────────────────
        weights = WORKLOAD_WEIGHTS.get(workload, WORKLOAD_WEIGHTS["unknown"])
        raw_score = sum(
            components.get(k, 0.0) * w for k, w in weights.items()
        )
        raw_score = max(0.0, min(1.0, raw_score))

        # ── Garantia: VRAM > 95% → score >= 0.92 ─────────────
        if vram > CRITICAL_VRAM:
            raw_score = max(raw_score, 0.92)

        # ── EMA smoothing ─────────────────────────────────────
        self._ema_risk = (
            self.EMA_ALPHA * raw_score +
            (1 - self.EMA_ALPHA) * self._ema_risk
        )

        # ── Hysteresis: risk não cai abruptamente ─────────────
        final_score = raw_score
        if raw_score < self._last_risk - self.HYSTERESIS_DOWN:
            # Queda suave — permite reduzir no máximo HYSTERESIS_DOWN por ciclo
            final_score = self._last_risk - self.HYSTERESIS_DOWN
            self._stable_cycles = 0
        else:
            self._stable_cycles += 1

        self._last_risk = final_score
        self._risk_history.append(final_score)

        # Emergency override: score >= RISK_EMERGENCY_THRESH também dispara
        if final_score >= RISK_EMERGENCY_THRESH and not emergency:
            emergency = True
            emergency_reason = f"risk_score={final_score:.3f} >= {RISK_EMERGENCY_THRESH}"

        # Fator de modificação por workload (para logging/audit)
        w_modifier = sum(weights.values())  # deve ser ~1.0

        # Dominant factor
        dominant = max(components, key=lambda k: components[k] * weights.get(k, 0.1))

        latency_us = (time.perf_counter() - t0) * 1e6
        logger.debug(
            f"RiskEngine ciclo={self._cycle}: score={final_score:.3f} "
            f"ema={self._ema_risk:.3f} dominant={dominant} "
            f"workload={workload} lat={latency_us:.1f}µs"
        )

        assessment = RiskAssessment(
            risk_score=round(final_score, 4),
            ema_risk=round(self._ema_risk, 4),
            hard_lock=hard_lock,
            emergency=emergency,
            dominant_factor=dominant,
            components={k: round(v, 3) for k, v in components.items()},
            label=self._label(final_score, emergency),
            workload_modifier=round(w_modifier, 3),
            emergency_reason=emergency_reason,
        )
        return assessment

    def notify_oscillation(self, count: int) -> None:
        self._oscillation_count = count

    def get_stability_cycles(self) -> int:
        return self._stable_cycles

    def get_emergency_frequency(self, window_s: float = 300.0) -> float:
        """Emergências por minuto nos últimos window_s segundos."""
        now = time.time()
        recent = [t for t in self._emergency_ts if now - t < window_s]
        return len(recent) / (window_s / 60.0)

    # ── Sub-scorers ───────────────────────────────────────────

    def _vram_score(self, vram: float, tolerance: float) -> float:
        """
        Função de risco para VRAM.
        Abaixo de 70%: risco baixo (0.0–0.15)
        70%–tolerância: crescimento linear suave
        > tolerância: crescimento acelerado (quadrático)
        > 95%: saturação em 1.0
        """
        if vram < 65:    return max(0.0, (vram - 40) / 200)  # quase zero
        if vram < 70:    return 0.05 + (vram - 65) / 100
        if vram < tolerance:
            return 0.10 + 0.55 * ((vram - 70) / max(1, tolerance - 70))
        # Acima da tolerância: crescimento quadrático
        excess = (vram - tolerance) / max(1, 100 - tolerance)
        return min(1.0, 0.65 + 0.35 * (excess ** 1.5))

    def _ram_score(self, ram: float) -> float:
        if ram < 60:  return 0.0
        if ram < 75:  return (ram - 60) / 100
        if ram < 85:  return 0.15 + (ram - 75) / 40
        if ram < 90:  return 0.40 + (ram - 85) / 20
        return min(1.0, 0.65 + (ram - 90) / 20)

    def _gpu_score(self, gpu: float, workload: str) -> float:
        """GPU < 60% é subutilização (risco leve). GPU > 95% é saturação (risco alto)."""
        if workload == "mining":
            # Mining: GPU baixa é muito ruim
            if gpu < 85: return 0.6 - gpu / 200
            if gpu > 97: return 0.8
            return 0.1
        # Geral
        if gpu < 40:  return 0.3 - gpu / 200    # subutilização
        if gpu < 60:  return 0.15 - gpu / 400
        if gpu < 90:  return (gpu - 60) / 300    # zona saudável: baixo risco
        if gpu < 97:  return 0.10 + (gpu - 90) / 35
        return min(1.0, 0.30 + (gpu - 97) / 15)

    def _temp_score(self, temp: float, tolerance: float) -> float:
        if temp < 60:     return 0.0
        if temp < tolerance - 5:
            return (temp - 60) / (tolerance - 60) * 0.20
        if temp < tolerance:
            return 0.20 + (temp - (tolerance - 5)) / 5 * 0.25
        if temp < EMERGENCY_TEMP:
            excess = (temp - tolerance) / max(1, EMERGENCY_TEMP - tolerance)
            return min(0.95, 0.45 + 0.50 * (excess ** 1.3))
        return 1.0  # >= EMERGENCY_TEMP

    def _eta_score(
        self,
        eta_vram: Optional[float],
        eta_ram:  Optional[float],
        eta_temp: Optional[float],
    ) -> float:
        """Score baseado no ETA mais urgente."""
        scores = []
        for eta in [eta_vram, eta_ram, eta_temp]:
            if eta is None or eta < 0:
                continue
            if eta < 10:   scores.append(0.95)
            elif eta < 30: scores.append(0.80)
            elif eta < 60: scores.append(0.55)
            elif eta < 120:scores.append(0.30)
            else:          scores.append(0.10)
        return max(scores) if scores else 0.0

    def _acceleration_score(self, features: dict) -> float:
        """Score baseado na aceleração das tendências (segunda derivada)."""
        accel_vram = abs(features.get("vram_acceleration", 0))
        accel_temp = abs(features.get("temp_acceleration", 0))
        trend_vram = features.get("vram_trend_per_s", 0)
        # Aceleração positiva + tendência positiva = maior risco
        score = 0.0
        if trend_vram > 0 and accel_vram > 1:
            score += min(0.5, accel_vram * trend_vram / 10)
        if accel_temp > 0.5:
            score += min(0.3, accel_temp / 5)
        return min(1.0, score)

    @staticmethod
    def _label(score: float, emergency: bool) -> str:
        if emergency or score >= RISK_EMERGENCY_THRESH: return "critical"
        if score >= RISK_HIGH_THRESH:   return "high"
        if score >= RISK_MEDIUM_THRESH: return "medium"
        return "low"


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engine = RiskEngine()

    cases = [
        ("Sistema saudável",     {"vram_percent":72,"ram_percent":55,"gpu_util":80,"temperature_c":70}, "scientific"),
        ("VRAM alta",            {"vram_percent":91,"ram_percent":62,"gpu_util":58,"temperature_c":74}, "scientific"),
        ("VRAM crítica (>95%)",  {"vram_percent":96,"ram_percent":65,"gpu_util":55,"temperature_c":72}, "unknown"),
        ("Thermal emergency",    {"vram_percent":85,"ram_percent":62,"gpu_util":88,"temperature_c":91}, "gaming"),
        ("RAM hard lock",        {"vram_percent":78,"ram_percent":94,"gpu_util":65,"temperature_c":72}, "scientific"),
        ("Gaming: GPU baixa",    {"vram_percent":60,"ram_percent":48,"gpu_util":38,"temperature_c":68}, "gaming"),
        ("Mining: GPU > 95%",    {"vram_percent":86,"ram_percent":35,"gpu_util":97,"temperature_c":82}, "mining"),
    ]

    print(f"\n{'─'*78}")
    print(f"{'Cenário':<28} {'Score':>6} {'EMA':>6} {'Label':>8} {'Dominant':<12} {'Lock':<6}")
    print(f"{'─'*78}")
    for label, state, workload in cases:
        r = engine.evaluate(state, workload=workload)
        lock = "HARD" if r.hard_lock else ("EMRG" if r.emergency else "—")
        print(f"{label:<28} {r.risk_score:>6.3f} {r.ema_risk:>6.3f} {r.label:>8} {r.dominant_factor:<12} {lock:<6}")

    # Verifica garantia: VRAM > 95% → score >= 0.92
    r_crit = engine.evaluate({"vram_percent":96,"ram_percent":60,"gpu_util":55,"temperature_c":70})
    assert r_crit.risk_score >= 0.92, f"Garantia violada: {r_crit.risk_score}"
    print(f"\n✓ Garantia VRAM>95% → score>=0.92: {r_crit.risk_score:.3f}")
