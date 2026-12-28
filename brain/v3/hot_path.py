"""
brain/v3/hot_path.py
─────────────────────
Camada 1 do pipeline v3: controlador ultra-rápido (<1ms).

Responsabilidade: reagir a eventos críticos ANTES do LLM ser consultado.
O LLM nunca entra no hot path. Ele é o supervisor estratégico.

Implementa:
  - Controlador PID para VRAM, GPU util e temperatura
  - Hysteresis para evitar oscillation
  - Cooldown windows por parâmetro
  - Thresholds de emergência (bypass tudo, ação imediata)

Latência alvo: < 500µs para decisão + < 2ms para geração da ação.

Filosofia:
  "Prevenir é melhor que reagir. Reagir rápido é melhor que reagir certo."
  O hot path prioriza velocidade e segurança sobre otimização.
"""

import time
import logging
from dataclasses import dataclass, field
from typing import Optional
from collections import deque

logger = logging.getLogger(__name__)


# ── Resultado do hot path ─────────────────────────────────────

@dataclass
class HotPathAction:
    parameter:  str
    change:     str       # increase | decrease | set
    value:      float
    confidence: float
    reason:     str
    source:     str = "hot_path"
    latency_us: float = 0.0

@dataclass
class HotPathResult:
    actions:        list          # List[HotPathAction]
    strategy:       str
    risk_level:     str           # low | medium | high | critical
    should_apply:   bool
    triggered_by:   str           # qual regra ativou
    latency_us:     float         # latência total da decisão
    bypass_llm:     bool = False  # True = emergência, não espera LLM


# ── Controlador PID ───────────────────────────────────────────

class PIDController:
    """
    Controlador PID para um único parâmetro contínuo.

    Usado para: VRAM pressure, GPU utilization, temperatura.
    Converte desvio do target em magnitude de ajuste sugerida.
    """

    def __init__(
        self,
        target:   float,
        kp:       float = 0.8,
        ki:       float = 0.05,
        kd:       float = 0.2,
        max_out:  float = 3.0,
        min_out:  float = -3.0,
        window:   int   = 10,
    ):
        self.target   = target
        self.kp       = kp
        self.ki       = ki
        self.kd       = kd
        self.max_out  = max_out
        self.min_out  = min_out
        self._errors: deque = deque(maxlen=window)
        self._integral: float = 0.0
        self._last_error: Optional[float] = None
        self._last_time:  Optional[float] = None

    def update(self, measured: float) -> float:
        """
        Retorna output do PID.
        Positivo = pressão acima do target (precisa reduzir).
        Negativo = pressão abaixo do target (pode aumentar).
        """
        now   = time.time()
        error = measured - self.target
        self._errors.append(error)

        # Integral com anti-windup
        dt = (now - self._last_time) if self._last_time else 1.0
        self._integral = max(-10.0, min(10.0, self._integral + error * dt))

        # Derivativa
        derivative = 0.0
        if self._last_error is not None:
            derivative = (error - self._last_error) / max(dt, 0.001)

        output = (self.kp * error + self.ki * self._integral + self.kd * derivative)
        output = max(self.min_out, min(self.max_out, output))

        self._last_error = error
        self._last_time  = now
        return output

    def trend(self) -> float:
        """Tendência recente: positivo = subindo, negativo = caindo."""
        if len(self._errors) < 3:
            return 0.0
        recent = list(self._errors)[-3:]
        return recent[-1] - recent[0]

    def reset(self) -> None:
        self._integral  = 0.0
        self._last_error = None
        self._errors.clear()


# ── Hysteresis ────────────────────────────────────────────────

class HysteresisGuard:
    """
    Implementa janela de hysteresis por parâmetro.
    Impede mudanças frequentes que causam thrashing.

    cooldown_s: segundos mínimos entre ações no mesmo parâmetro.
    delta_min:  mudança mínima necessária para justificar ação.
    """

    def __init__(self, cooldown_s: float = 45.0, delta_min: float = 5.0):
        self._cooldown   = cooldown_s
        self._delta_min  = delta_min
        self._last_action: dict[str, tuple[float, float]] = {}  # param → (timestamp, value)

    def can_act(self, parameter: str, current_value: float) -> tuple[bool, str]:
        if parameter not in self._last_action:
            return True, "first action"

        last_ts, last_val = self._last_action[parameter]
        elapsed = time.time() - last_ts
        delta   = abs(current_value - last_val)

        if elapsed < self._cooldown:
            remaining = self._cooldown - elapsed
            return False, f"cooldown: {remaining:.0f}s restantes"
        if delta < self._delta_min:
            return False, f"delta={delta:.1f} < mínimo={self._delta_min}"
        return True, "ok"

    def record(self, parameter: str, value: float) -> None:
        self._last_action[parameter] = (time.time(), value)

    def reset(self, parameter: str) -> None:
        self._last_action.pop(parameter, None)


# ── Hot Path Controller ───────────────────────────────────────

class HotPathController:
    """
    Controlador de tempo real ultra-rápido.

    Hierarquia de decisão (do mais para o menos urgente):
      1. EMERGÊNCIA — temperatura > 90°C ou RAM > 93% → ação imediata, bypass LLM
      2. CRÍTICO    — VRAM > 95% → redução imediata sem esperar confirmação
      3. ALERTA     — VRAM > 88% com tendência crescente → ação preventiva
      4. NORMAL     — PID sugere ajuste gradual
      5. IDLE       — dentro dos targets → sem ação

    O LLM só é consultado em decisões nível NORMAL e IDLE.
    Em EMERGÊNCIA e CRÍTICO, o hot path age sozinho.
    """

    # Limiares absolutos (hardware safety)
    EMERGENCY_TEMP      = 90.0
    EMERGENCY_RAM       = 93.0
    CRITICAL_VRAM       = 95.0
    ALERT_VRAM          = 88.0
    ALERT_VRAM_TREND    = 3.0    # pp por ciclo de tendência
    TARGET_VRAM         = 80.0
    TARGET_GPU          = 82.0
    TARGET_TEMP         = 72.0

    def __init__(
        self,
        cooldown_s:  float = 45.0,
        min_delta:   float = 4.0,
        pid_kp:      float = 0.7,
        pid_ki:      float = 0.03,
        pid_kd:      float = 0.25,
    ):
        self._hysteresis = HysteresisGuard(cooldown_s=cooldown_s, delta_min=min_delta)

        # PID por dimensão monitorada
        self._pid_vram = PIDController(
            target=self.TARGET_VRAM, kp=pid_kp, ki=pid_ki, kd=pid_kd,
            max_out=2.0, min_out=-1.5,
        )
        self._pid_gpu = PIDController(
            target=self.TARGET_GPU, kp=0.5, ki=0.02, kd=0.15,
            max_out=1.0, min_out=-1.0,
        )
        self._pid_temp = PIDController(
            target=self.TARGET_TEMP, kp=0.9, ki=0.04, kd=0.3,
            max_out=2.0, min_out=-1.0,
        )

        self._cycle = 0

    # ── Interface pública ─────────────────────────────────────

    def evaluate(self, state: dict) -> HotPathResult:
        """
        Avalia o estado atual e retorna ação (ou nenhuma).
        Latência alvo: < 500µs.
        """
        t0 = time.perf_counter()
        self._cycle += 1

        vram  = state.get("vram_percent",  0.0)
        ram   = state.get("ram_percent",   0.0)
        gpu   = state.get("gpu_util",      0.0)
        temp  = state.get("temperature_c", 0.0) or 0.0
        bt    = state.get("batch_time",    1.0)

        # Atualiza PIDs
        pid_vram_out = self._pid_vram.update(vram)
        pid_gpu_out  = self._pid_gpu.update(gpu)
        pid_temp_out = self._pid_temp.update(temp) if temp > 0 else 0.0

        vram_trend = self._pid_vram.trend()

        # ── Nível 1: EMERGÊNCIA ───────────────────────────────
        if temp > self.EMERGENCY_TEMP:
            result = self._emergency_thermal(temp, vram)
            result.latency_us = (time.perf_counter() - t0) * 1e6
            return result

        if ram > self.EMERGENCY_RAM:
            result = self._emergency_ram(ram)
            result.latency_us = (time.perf_counter() - t0) * 1e6
            return result

        # ── Nível 2: CRÍTICO ──────────────────────────────────
        if vram > self.CRITICAL_VRAM:
            result = self._critical_vram(vram, pid_vram_out)
            result.latency_us = (time.perf_counter() - t0) * 1e6
            return result

        # ── Nível 3: ALERTA ───────────────────────────────────
        if vram > self.ALERT_VRAM and vram_trend > self.ALERT_VRAM_TREND:
            result = self._alert_vram_rising(vram, vram_trend)
            result.latency_us = (time.perf_counter() - t0) * 1e6
            return result

        if temp > 82.0:
            result = self._alert_temp(temp, pid_temp_out)
            result.latency_us = (time.perf_counter() - t0) * 1e6
            return result

        # ── Nível 4: PID NORMAL ───────────────────────────────
        result = self._normal_pid(vram, gpu, temp, pid_vram_out, pid_gpu_out, bt)
        result.latency_us = (time.perf_counter() - t0) * 1e6
        return result

    # ── Handlers por nível ────────────────────────────────────

    def _emergency_thermal(self, temp: float, vram: float) -> HotPathResult:
        actions = [HotPathAction(
            parameter="batch_size", change="decrease", value=2,
            confidence=0.99,
            reason=f"EMERGÊNCIA TÉRMICA: {temp:.0f}°C > {self.EMERGENCY_TEMP}°C — throttle iminente",
        )]
        if vram > 80:
            actions.append(HotPathAction(
                parameter="gradient_accumulation_steps", change="increase", value=2,
                confidence=0.95, reason="compensar throughput durante emergência térmica",
            ))
        self._record_actions(actions)
        return HotPathResult(
            actions=actions, strategy=f"EMERGÊNCIA TÉRMICA — {temp:.0f}°C",
            risk_level="critical", should_apply=True,
            triggered_by="emergency_thermal", bypass_llm=True, latency_us=0,
        )

    def _emergency_ram(self, ram: float) -> HotPathResult:
        actions = [
            HotPathAction("offload_device", "set", "disable", 0.98,
                f"EMERGÊNCIA RAM: {ram:.0f}% > {self.EMERGENCY_RAM}% — OOM iminente"),
            HotPathAction("batch_size", "decrease", 1, 0.95,
                "redução de batch para liberar RAM rapidamente"),
        ]
        self._record_actions(actions)
        return HotPathResult(
            actions=actions, strategy=f"EMERGÊNCIA RAM — {ram:.0f}%",
            risk_level="critical", should_apply=True,
            triggered_by="emergency_ram", bypass_llm=True, latency_us=0,
        )

    def _critical_vram(self, vram: float, pid_out: float) -> HotPathResult:
        # Magnitude da redução proporcional ao PID
        magnitude = max(1, min(3, round(abs(pid_out))))
        ok, reason = self._hysteresis.can_act("batch_size", vram)
        if not ok:
            # Hysteresis bloqueando — usa grad_accum como alternativa
            actions = [HotPathAction(
                "gradient_accumulation_steps", "increase", 1, 0.80,
                f"VRAM crítica ({vram:.0f}%) — batch_size em cooldown ({reason})",
            )]
        else:
            actions = [
                HotPathAction("batch_size", "decrease", magnitude, 0.93,
                    f"VRAM crítica: {vram:.0f}% > {self.CRITICAL_VRAM}% — PID output={pid_out:.2f}"),
                HotPathAction("gradient_accumulation_steps", "increase", magnitude, 0.85,
                    "manter effective batch size"),
            ]
            self._hysteresis.record("batch_size", vram)
        return HotPathResult(
            actions=actions, strategy=f"Redução crítica de VRAM ({vram:.0f}%)",
            risk_level="high", should_apply=True,
            triggered_by="critical_vram", bypass_llm=True, latency_us=0,
        )

    def _alert_vram_rising(self, vram: float, trend: float) -> HotPathResult:
        ok, reason = self._hysteresis.can_act("batch_size", vram)
        if not ok:
            return HotPathResult(
                actions=[], strategy=f"VRAM subindo ({vram:.0f}%, trend={trend:+.1f}pp) — hysteresis",
                risk_level="medium", should_apply=False,
                triggered_by="alert_vram_hysteresis", latency_us=0,
            )
        actions = [HotPathAction(
            "batch_size", "decrease", 1, 0.78,
            f"VRAM {vram:.0f}% com tendência +{trend:.1f}pp — ação preventiva",
        )]
        self._hysteresis.record("batch_size", vram)
        return HotPathResult(
            actions=actions, strategy=f"Prevenção: VRAM subindo ({trend:+.1f}pp/ciclo)",
            risk_level="medium", should_apply=True,
            triggered_by="alert_vram_trend", latency_us=0,
        )

    def _alert_temp(self, temp: float, pid_out: float) -> HotPathResult:
        ok, reason = self._hysteresis.can_act("batch_size_temp", temp)
        if not ok:
            return HotPathResult(
                actions=[], strategy=f"Temperatura ({temp:.0f}°C) — hysteresis ativo",
                risk_level="low", should_apply=False,
                triggered_by="temp_hysteresis", latency_us=0,
            )
        actions = [HotPathAction(
            "batch_size", "decrease", 1, 0.72,
            f"Temperatura {temp:.0f}°C > 82°C — redução preventiva (PID={pid_out:.2f})",
        )]
        self._hysteresis.record("batch_size_temp", temp)
        return HotPathResult(
            actions=actions, strategy=f"Prevenção térmica ({temp:.0f}°C)",
            risk_level="low", should_apply=True,
            triggered_by="alert_temp", latency_us=0,
        )

    def _normal_pid(
        self, vram: float, gpu: float, temp: float,
        pid_vram: float, pid_gpu: float, batch_time: float,
    ) -> HotPathResult:
        """Zona normal — PID sugere ajuste gradual ou mantém equilíbrio."""
        actions = []

        # VRAM com espaço → GPU ocioso → pode aumentar carga
        if vram < 68 and gpu < 58 and pid_gpu < -0.3:
            ok, _ = self._hysteresis.can_act("batch_size_up", vram)
            if ok:
                actions.append(HotPathAction(
                    "batch_size", "increase", 1, max(0.5, min(0.85, abs(pid_gpu) * 0.8)),
                    f"GPU={gpu:.0f}% ocioso, VRAM={vram:.0f}% disponível — PID GPU={pid_gpu:.2f}",
                ))
                self._hysteresis.record("batch_size_up", vram)

        # VRAM levemente alta → redução conservadora
        elif vram > 85 and pid_vram > 0.5:
            ok, _ = self._hysteresis.can_act("batch_size", vram)
            if ok:
                actions.append(HotPathAction(
                    "batch_size", "decrease", 1, max(0.5, min(0.75, pid_vram * 0.5)),
                    f"VRAM={vram:.0f}% com pressão moderada — PID={pid_vram:.2f}",
                ))
                self._hysteresis.record("batch_size", vram)

        if not actions:
            return HotPathResult(
                actions=[], strategy="Sistema em equilíbrio — aguardando LLM estratégico",
                risk_level="low", should_apply=False,
                triggered_by="normal_idle", bypass_llm=False, latency_us=0,
            )

        return HotPathResult(
            actions=actions, strategy="Ajuste PID gradual",
            risk_level="low", should_apply=True,
            triggered_by="normal_pid", bypass_llm=False, latency_us=0,
        )

    def _record_actions(self, actions) -> None:
        for a in actions:
            self._hysteresis.record(a.parameter, 0)

    # ── Utilidades ────────────────────────────────────────────

    def get_pid_state(self) -> dict:
        return {
            "vram": {"error": self._pid_vram._last_error, "trend": self._pid_vram.trend()},
            "gpu":  {"error": self._pid_gpu._last_error,  "trend": self._pid_gpu.trend()},
            "temp": {"error": self._pid_temp._last_error, "trend": self._pid_temp.trend()},
        }

    def reset_cooldowns(self) -> None:
        """Força reset de todos os cooldowns (ex: após mudança de workload)."""
        self._hysteresis._last_action.clear()
        for pid in (self._pid_vram, self._pid_gpu, self._pid_temp):
            pid.reset()


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    import time as _time
    logging.basicConfig(level=logging.INFO)
    ctrl = HotPathController(cooldown_s=0.1, min_delta=0)  # cooldown baixo para teste

    tests = [
        ("EMERGÊNCIA TÉRMICA",  {"vram_percent":87,"ram_percent":62,"gpu_util":88,"batch_time":0.9,"temperature_c":91}),
        ("CRÍTICO VRAM",        {"vram_percent":96,"ram_percent":65,"gpu_util":58,"batch_time":1.2,"temperature_c":74}),
        ("ALERTA VRAM SUBINDO", {"vram_percent":89,"ram_percent":60,"gpu_util":72,"batch_time":0.9,"temperature_c":76}),
        ("NORMAL OCIOSO",       {"vram_percent":62,"ram_percent":48,"gpu_util":45,"batch_time":0.8,"temperature_c":65}),
        ("EQUILÍBRIO",          {"vram_percent":78,"ram_percent":55,"gpu_util":80,"batch_time":0.85,"temperature_c":72}),
    ]

    for label, state in tests:
        result = ctrl.evaluate(state)
        bypass = "🔴 BYPASS LLM" if result.bypass_llm else "🟢 consulta LLM"
        print(f"\n[{label}]")
        print(f"  trigger={result.triggered_by}  risk={result.risk_level}  {bypass}")
        print(f"  strategy: {result.strategy}")
        print(f"  latency: {result.latency_us:.1f}µs")
        for a in result.actions:
            print(f"  → {a.change} {a.parameter} by {a.value}  (conf={a.confidence:.2f})")
        _time.sleep(0.15)  # simula cooldown
