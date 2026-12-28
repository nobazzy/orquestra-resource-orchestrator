"""
executor/safety_guard.py
─────────────────────────
Última camada de proteção antes de qualquer mudança ser aplicada.
Opera de forma independente do parser — mesmo que o parser deixe
passar algo, o guard bloqueia.

Princípio: falhar de forma segura.
Em caso de dúvida, bloqueia e loga — nunca aplica.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)


# ── Resultado da validação ────────────────────────────────────

@dataclass
class GuardResult:
    allowed:  bool
    blocked:  List[str] = field(default_factory=list)   # ações bloqueadas
    warnings: List[str] = field(default_factory=list)   # avisos não-fatais
    reason:   str = ""

    def is_clear(self) -> bool:
        return self.allowed and not self.blocked


# ── Safety Guard ──────────────────────────────────────────────

class SafetyGuard:
    """
    Valida um conjunto de ações contra o estado atual do sistema
    antes de repassar ao Applier.

    Regras implementadas
    ────────────────────
    HARD (bloqueiam a ação individualmente):
      R1  Não aumentar batch com VRAM > 90%
      R2  Não aumentar batch com RAM > 85%
      R3  Não aplicar nenhuma ação com RAM > 92% (risco OOM iminente)
      R4  Não aplicar múltiplas ações de alto impacto no mesmo ciclo
      R5  Não repetir ação que piorou no ciclo anterior
      R6  Valor numérico deve ser positivo

    SOFT (geram aviso mas não bloqueiam):
      W1  Confiança < 0.5
      W2  GPU > 90% + aumento de batch (risco de saturação)
      W3  Mais de 2 ações no mesmo ciclo (pode causar instabilidade)
    """

    def __init__(
        self,
        vram_hard_limit:  float = 90.0,
        ram_hard_limit:   float = 85.0,
        ram_critical:     float = 92.0,
        min_confidence:   float = 0.5,
        oscillation_window: int = 3,
    ):
        self.vram_hard_limit   = vram_hard_limit
        self.ram_hard_limit    = ram_hard_limit
        self.ram_critical      = ram_critical
        self.min_confidence    = min_confidence
        self.oscillation_window = oscillation_window

        # Rastreia mudanças recentes para detectar oscilação
        # formato: { "batch_size": [("increase", t), ("decrease", t), ...] }
        self._recent_changes: dict[str, list] = {}

    # ── Interface pública ─────────────────────────────────────

    def validate(
        self,
        actions:       list,          # List[ParsedAction]
        current_state: dict,
        history:       list,          # List[dict] do DecisionLog
    ) -> GuardResult:
        """
        Valida todas as ações de uma decisão.

        Args:
            actions:       lista de ParsedAction
            current_state: dict do SystemState.to_llm_payload()
            history:       histórico recente de decisões

        Returns:
            GuardResult com allowed=True se todas as ações passaram.
        """
        blocked  = []
        warnings = []

        vram_pct = current_state.get("vram_percent", 0)
        ram_pct  = current_state.get("ram_percent",  0)
        gpu_util = current_state.get("gpu_util",     0)

        # R3: RAM crítica bloqueia tudo
        if ram_pct > self.ram_critical:
            return GuardResult(
                allowed=False,
                blocked=["TODAS AS AÇÕES"],
                reason=f"RAM={ram_pct}% acima do limite crítico {self.ram_critical}% — nenhuma ação permitida",
            )

        # W3: muitas ações simultâneas
        high_impact = [a for a in actions if a.parameter in
                       ("batch_size", "gradient_accumulation_steps", "precision", "offload_device")]
        if len(high_impact) > 2:
            warnings.append(
                f"Mais de 2 ações de alto impacto no mesmo ciclo ({len(high_impact)}) — risco de instabilidade"
            )

        for action in actions:
            param  = action.parameter
            change = action.change
            value  = action.value
            conf   = action.confidence

            # R1
            if param == "batch_size" and change == "increase" and vram_pct > self.vram_hard_limit:
                blocked.append(f"R1: aumento de batch_size bloqueado — VRAM={vram_pct}% > {self.vram_hard_limit}%")
                continue

            # R2
            if param == "batch_size" and change == "increase" and ram_pct > self.ram_hard_limit:
                blocked.append(f"R2: aumento de batch_size bloqueado — RAM={ram_pct}% > {self.ram_hard_limit}%")
                continue

            # R4: detecta oscilação (increase seguido de decrease no mesmo param)
            oscillating, osc_msg = self._check_oscillation(param, change)
            if oscillating:
                blocked.append(f"R4: {osc_msg}")
                continue

            # R5: ação que piorou recentemente
            if self._was_harmful(param, change, history):
                blocked.append(
                    f"R5: '{change} {param}' bloqueado — piorou o resultado em ciclo recente"
                )
                continue

            # R6: valor positivo
            if isinstance(value, (int, float)) and value <= 0 and \
               param in ("batch_size", "gradient_accumulation_steps", "prefetch_size"):
                blocked.append(f"R6: {param} com value={value} inválido (deve ser > 0)")
                continue

            # W1: confiança baixa
            if conf < self.min_confidence:
                warnings.append(f"W1: {param} com confiança={conf:.2f} < {self.min_confidence}")

            # W2: GPU alta + aumento de batch
            if param == "batch_size" and change == "increase" and gpu_util > 90:
                warnings.append(f"W2: aumento de batch com GPU={gpu_util}% — risco de saturação")

        allowed = len(blocked) == 0
        result = GuardResult(allowed=allowed, blocked=blocked, warnings=warnings)

        if not allowed:
            logger.warning(f"SafetyGuard BLOQUEOU {len(blocked)} ação(ões): {blocked}")
        if warnings:
            logger.warning(f"SafetyGuard AVISOS: {warnings}")
        if allowed and not warnings:
            logger.info("SafetyGuard: todas as ações aprovadas.")

        return result

    def eval_fast_path(self, current_state: dict) -> Optional[list]:
        """
        Avalia o estado atual em 0ms para respostas de emergência imediatas (Fast-Path).

        Retorna uma lista de ações de emergência recomendadas se houver risco iminente
        (ex: VRAM > 95%, Temp > 85°C ou RAM > 90%), evitando esperar a latência de rede do LLM.
        """
        vram_pct = current_state.get("vram_percent", 0.0)
        ram_pct  = current_state.get("ram_percent", 0.0)
        temp_c   = current_state.get("temperature_c")

        fast_actions = []
        if vram_pct >= 95.0:
            fast_actions.append({"parameter": "batch_size", "change": "decrease", "reason": "EMERGENCY: VRAM >= 95%"})
            fast_actions.append({"parameter": "offload_device", "change": "set", "value": "cpu", "reason": "EMERGENCY: VRAM >= 95%"})
        elif ram_pct >= 90.0:
            fast_actions.append({"parameter": "batch_size", "change": "decrease", "reason": "EMERGENCY: RAM >= 90%"})

        if temp_c is not None and temp_c >= 85.0:
            fast_actions.append({"parameter": "batch_size", "change": "decrease", "reason": f"EMERGENCY: Temperatura GPU={temp_c}°C >= 85°C"})

        return fast_actions if fast_actions else None

    def record_applied(self, parameter: str, change: str) -> None:
        """
        Registra uma ação aplicada com sucesso.
        Usado para detecção de oscilação nos próximos ciclos.
        """
        if parameter not in self._recent_changes:
            self._recent_changes[parameter] = []
        self._recent_changes[parameter].append((change, time.time()))
        # Mantém apenas os últimos N
        self._recent_changes[parameter] = \
            self._recent_changes[parameter][-self.oscillation_window:]

    # ── Helpers ───────────────────────────────────────────────

    def _check_oscillation(self, parameter: str, change: str) -> tuple[bool, str]:
        """
        Detecta alternância rápida: increase → decrease → increase (ou vice-versa).
        """
        history = self._recent_changes.get(parameter, [])
        if len(history) < 2:
            return False, ""

        directions = [h[0] for h in history[-self.oscillation_window:]]

        # Última ação foi oposta à atual?
        if directions and directions[-1] != change and change in ("increase", "decrease"):
            # Verifica se há padrão de alternância nos últimos N
            alternating = all(
                directions[i] != directions[i+1]
                for i in range(len(directions)-1)
            )
            if alternating and len(directions) >= 2:
                return True, (
                    f"oscilação detectada em '{parameter}': "
                    f"histórico={directions} → bloqueando '{change}'"
                )
        return False, ""

    def _was_harmful(self, parameter: str, change: str, history: list) -> bool:
        """
        Retorna True se a mesma combinação (parameter, change) resultou
        em 'worse' nos ciclos recentes.
        """
        for entry in history[-self.oscillation_window:]:
            if entry.get("result") != "worse":
                continue
            for action_str in entry.get("actions", []):
                # Formato: "decrease batch_size → 1"
                if change in action_str and parameter in action_str:
                    return True
        return False


# ── Execução direta (teste) ───────────────────────────────────

if __name__ == "__main__":
    from dataclasses import dataclass as dc

    logging.basicConfig(level=logging.INFO)

    @dc
    class FakeAction:
        parameter: str
        change: str
        value: float
        confidence: float
        reason: str = ""

    guard = SafetyGuard()

    state_ok   = {"vram_percent": 75, "ram_percent": 55, "gpu_util": 70}
    state_bad  = {"vram_percent": 95, "ram_percent": 88, "gpu_util": 55}
    state_crit = {"vram_percent": 85, "ram_percent": 94, "gpu_util": 60}

    # Caso 1: tudo ok
    r1 = guard.validate(
        [FakeAction("batch_size", "increase", 1, 0.9)],
        state_ok, []
    )
    print(f"[{'OK' if r1.is_clear() else 'FAIL'}] Caso 1 (normal):    allowed={r1.allowed}  blocked={r1.blocked}")

    # Caso 2: VRAM alta + aumento de batch → deve bloquear
    r2 = guard.validate(
        [FakeAction("batch_size", "increase", 1, 0.9)],
        state_bad, []
    )
    print(f"[{'OK' if not r2.allowed else 'FAIL'}] Caso 2 (VRAM alta): allowed={r2.allowed}  blocked={r2.blocked}")

    # Caso 3: RAM crítica → bloqueia tudo
    r3 = guard.validate(
        [FakeAction("gradient_accumulation_steps", "increase", 1, 0.8)],
        state_crit, []
    )
    print(f"[{'OK' if not r3.allowed else 'FAIL'}] Caso 3 (RAM crit):  allowed={r3.allowed}  reason='{r3.reason}'")

    # Caso 4: oscilação
    guard.record_applied("batch_size", "increase")
    guard.record_applied("batch_size", "decrease")
    r4 = guard.validate(
        [FakeAction("batch_size", "increase", 1, 0.85)],
        state_ok, []
    )
    print(f"[{'OK' if not r4.allowed else 'FAIL'}] Caso 4 (oscilação): allowed={r4.allowed}  blocked={r4.blocked}")

    # Caso 5: histórico de ação prejudicial
    history_bad = [{"actions": ["increase batch_size → 1"], "result": "worse"}]
    guard2 = SafetyGuard()
    r5 = guard2.validate(
        [FakeAction("batch_size", "increase", 1, 0.9)],
        state_ok, history_bad
    )
    print(f"[{'OK' if not r5.allowed else 'FAIL'}] Caso 5 (histórico): allowed={r5.allowed}  blocked={r5.blocked}")
