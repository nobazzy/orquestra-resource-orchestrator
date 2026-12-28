"""
brain/decision_parser.py
────────────────────────
Valida e parseia o JSON retornado pelo LLM.
Garante que o restante do sistema nunca recebe uma decisão malformada.
Aplica uma segunda camada de validação das regras de negócio
(complementar ao safety_guard.py do executor).
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)

# ── Constantes de validação ───────────────────────────────────

VALID_CHANGES  = {"increase", "decrease", "set"}
VALID_RISKS    = {"low", "medium", "high"}
VALID_IMPACTS  = {"performance", "stability", "memory", "balanced"}
VALID_PARAMS   = {
    "batch_size",
    "gradient_accumulation_steps",
    "precision",
    "offload",
    "offload_device",
    "prefetch_size",
    "cache_size",
    "scheduling_strategy",
}

ACTION_STEP_CLAMPS = {
    "batch_size": (1, 4),
    "gradient_accumulation_steps": (1, 4),
    "prefetch_size": (1, 8),
    "cache_size": (1, 128),
}

ACTION_SET_CLAMPS = {
    "batch_size": (1, 256),
    "gradient_accumulation_steps": (1, 128),
    "prefetch_size": (0, 32),
    "cache_size": (0, 512),
}

VALID_STRING_VALUES = {
    "precision": {"fp16", "bf16", "fp32"},
    "offload_device": {"cpu", "nvme", "disable"},
    "scheduling_strategy": {"constant", "cosine", "linear", "warmup_cosine"},
}


# ── Estruturas de dados ───────────────────────────────────────

@dataclass
class ParsedAction:
    parameter:  str
    change:     str           # increase | decrease | set
    value:      float
    confidence: float         # 0.0 – 1.0
    reason:     str


@dataclass
class ParsedDecision:
    actions:         List[ParsedAction]
    strategy:        str
    risk_level:      str
    expected_impact: str
    should_apply:    bool
    warnings:        List[str] = field(default_factory=list)  # avisos não-fatais

    def is_safe(self) -> bool:
        """True se pode ser enviada ao executor sem risco de crash."""
        return self.should_apply and self.risk_level != "high"

    def summary(self) -> str:
        acts = ", ".join(f"{a.change} {a.parameter}={a.value}" for a in self.actions)
        return (
            f"strategy='{self.strategy}' | "
            f"risk={self.risk_level} | "
            f"impact={self.expected_impact} | "
            f"apply={self.should_apply} | "
            f"actions=[{acts}]"
        )


# ── Parser ────────────────────────────────────────────────────

class DecisionParser:
    """
    Transforma o texto bruto do LLM em um ParsedDecision validado.

    Fluxo:
        1. Extrai JSON do texto (mesmo que haja markdown ao redor)
        2. Valida estrutura obrigatória
        3. Valida cada action individualmente
        4. Aplica regras de negócio (sanity checks)
        5. Retorna ParsedDecision ou levanta ParseError
    """

    class ParseError(Exception):
        """Levantado quando o JSON é irrecuperável ou viola regras críticas."""

    # ── Pública ───────────────────────────────────────────────

    def parse(self, raw_text: str, current_state: Optional[dict] = None) -> ParsedDecision:
        """
        Args:
            raw_text:      texto bruto retornado pelo LLM
            current_state: estado do sistema para sanity checks (opcional)

        Returns:
            ParsedDecision validado.

        Raises:
            ParseError se o JSON for irrecuperável.
        """
        data = self._extract_json(raw_text)
        self._validate_structure(data)
        actions  = self._parse_actions(data.get("actions", []))
        warnings = []

        if current_state:
            warnings = self._sanity_checks(actions, current_state)

        decision = ParsedDecision(
            actions=actions,
            strategy=str(data.get("strategy", "")).strip(),
            risk_level=data.get("risk_level", "medium"),
            expected_impact=data.get("expected_impact", "balanced"),
            should_apply=bool(data.get("should_apply", False)),
            warnings=warnings,
        )

        if warnings:
            logger.warning(f"Decisão com avisos: {warnings}")
            # Se algum sanity check detectou risco, bloqueia aplicação
            if any("BLOQUEADO" in w for w in warnings):
                decision.should_apply = False
                logger.error("Aplicação bloqueada pelo parser devido a violação de regra.")

        logger.info(f"Decisão parseada: {decision.summary()}")
        return decision

    # ── Extração de JSON ──────────────────────────────────────

    def _extract_json(self, raw: str) -> dict:
        """
        Tenta extrair JSON do texto bruto.
        Suporta: JSON puro, JSON dentro de ```json ... ```, texto ao redor.
        """
        # 1. Tenta direto
        try:
            return json.loads(raw.strip())
        except json.JSONDecodeError:
            pass

        # 2. Remove fences markdown
        cleaned = re.sub(r"```(?:json)?", "", raw, flags=re.IGNORECASE).strip()
        cleaned = cleaned.replace("```", "").strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # 3. Extrai primeiro bloco { ... } do texto
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        raise self.ParseError(
            f"Não foi possível extrair JSON válido do texto:\n{raw[:300]}"
        )

    # ── Validação de estrutura ────────────────────────────────

    def _validate_structure(self, data: dict) -> None:
        required = {"actions", "strategy", "risk_level", "expected_impact", "should_apply"}
        missing = required - set(data.keys())
        if missing:
            raise self.ParseError(f"Campos obrigatórios ausentes: {missing}")

        if data["risk_level"] not in VALID_RISKS:
            raise self.ParseError(
                f"risk_level inválido: '{data['risk_level']}'. "
                f"Esperado: {VALID_RISKS}"
            )

        if data["expected_impact"] not in VALID_IMPACTS:
            logger.warning(f"expected_impact desconhecido: '{data['expected_impact']}' — usando 'balanced'")
            data["expected_impact"] = "balanced"

        if not isinstance(data["actions"], list):
            raise self.ParseError("'actions' deve ser uma lista.")

    # ── Parse de actions ──────────────────────────────────────

    def _parse_actions(self, raw_actions: list) -> List[ParsedAction]:
        parsed = []
        for i, a in enumerate(raw_actions):
            try:
                action = self._parse_single_action(a, index=i)
                parsed.append(action)
            except self.ParseError as e:
                logger.warning(f"Action {i} ignorada: {e}")
        return parsed

    def _parse_single_action(self, a: dict, index: int) -> ParsedAction:
        # Campos obrigatórios
        for field_name in ("parameter", "change", "value", "confidence", "reason"):
            if field_name not in a:
                raise self.ParseError(f"Action[{index}] sem campo '{field_name}'")

        # Valida change
        change = str(a["change"]).lower().strip()
        if change not in VALID_CHANGES:
            raise self.ParseError(
                f"Action[{index}] change inválido: '{change}'. Esperado: {VALID_CHANGES}"
            )

        # Valida parameter
        param = str(a["parameter"]).lower().strip()
        if param not in VALID_PARAMS:
            logger.warning(f"Action[{index}] parâmetro desconhecido: '{param}' — aceito mesmo assim")

        # Valida value — parâmetros string aceitam valor textual diretamente
        string_params = {"precision", "offload_device", "scheduling_strategy"}
        raw_value = a["value"]
        if param in string_params:
            value = str(raw_value)
        else:
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                raise self.ParseError(f"Action[{index}] value inválido: '{raw_value}'")

        # Valida confidence
        try:
            conf = float(a["confidence"])
            conf = max(0.0, min(1.0, conf))      # clamp 0–1
        except (TypeError, ValueError):
            conf = 0.5
            logger.warning(f"Action[{index}] confidence inválida — usando 0.5")

        return ParsedAction(
            parameter=param,
            change=change,
            value=value,
            confidence=conf,
            reason=str(a.get("reason", "")).strip(),
        )

    # ── Sanity checks de negócio ──────────────────────────────

    def _sanity_checks(self, actions: List[ParsedAction], state: dict) -> List[str]:
        """
        Verifica regras de negócio críticas que o LLM pode ter violado.
        Retorna lista de avisos. Avisos com 'BLOQUEADO' travam a aplicação.
        """
        warnings = []
        vram_pct = state.get("vram_percent", 0)
        ram_pct  = state.get("ram_percent",  0)

        for a in actions:
            # Regra 1: não aumentar batch com VRAM > 90%
            if a.parameter == "batch_size" and a.change == "increase" and vram_pct > 90:
                warnings.append(
                    f"BLOQUEADO: aumento de batch_size com VRAM={vram_pct}% > 90%"
                )

            # Regra 2: não aumentar batch com RAM crítica
            if a.parameter == "batch_size" and a.change == "increase" and ram_pct > 85:
                warnings.append(
                    f"BLOQUEADO: aumento de batch_size com RAM={ram_pct}% > 85%"
                )

            # Regra 3: value negativo não faz sentido para batch/grad_accum
            if a.parameter in ("batch_size", "gradient_accumulation_steps") and a.value < 1:
                warnings.append(
                    f"BLOQUEADO: {a.parameter} com value={a.value} < 1 (inválido)"
                )

            # Regra 4: confiança muito baixa
            if a.confidence < 0.4:
                warnings.append(
                    f"AVISO: {a.parameter} com confiança baixa ({a.confidence:.2f})"
                )

        return warnings


def clamp_actions(actions: List[ParsedAction], max_actions: int = 2) -> tuple[List[ParsedAction], List[str]]:
    """
    Impõe limites determinísticos (clamps) sobre ações sugeridas por LLM ou policy.
    Descarta parâmetros desconhecidos ou valores inválidos e limita deltas por ciclo.
    """
    clamped: List[ParsedAction] = []
    warnings: List[str] = []

    for action in actions[:max_actions]:
        param = "offload_device" if action.parameter == "offload" else action.parameter
        change = action.change
        conf = max(0.0, min(1.0, float(action.confidence)))

        if param in VALID_STRING_VALUES:
            if change != "set":
                warnings.append(f"CLAMP: '{param}' só aceita change='set', ignorado ({change})")
                continue
            val_str = str(action.value).strip().lower()
            if val_str not in VALID_STRING_VALUES[param]:
                warnings.append(f"CLAMP: valor inválido '{action.value}' para '{param}', ignorado")
                continue
            clamped.append(ParsedAction(param, "set", val_str, conf, action.reason))
            continue

        if param not in ACTION_SET_CLAMPS:
            warnings.append(f"CLAMP: parâmetro '{param}' não permitido, ignorado")
            continue

        try:
            num = float(action.value)
        except (TypeError, ValueError):
            warnings.append(f"CLAMP: valor não numérico '{action.value}' para '{param}', ignorado")
            continue

        if change in ("increase", "decrease"):
            lo, hi = ACTION_STEP_CLAMPS[param]
            new_val = float(max(lo, min(hi, round(num))))
        elif change == "set":
            lo, hi = ACTION_SET_CLAMPS[param]
            new_val = float(max(lo, min(hi, round(num))))
        else:
            warnings.append(f"CLAMP: change inválido '{change}' para '{param}', ignorado")
            continue

        if new_val != num:
            warnings.append(f"CLAMP: {param} {change} {num} -> {new_val}")
        clamped.append(ParsedAction(param, change, new_val, conf, action.reason))

    if len(actions) > max_actions:
        warnings.append(f"CLAMP: limitado de {len(actions)} para {max_actions} ações por ciclo")

    return clamped, warnings


# ── Execução direta (teste) ───────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    parser = DecisionParser()

    # Caso 1: resposta válida
    valid_json = """
    {
      "actions": [
        {
          "parameter": "batch_size",
          "change": "decrease",
          "value": 1,
          "confidence": 0.9,
          "reason": "VRAM acima de 90%"
        },
        {
          "parameter": "gradient_accumulation_steps",
          "change": "increase",
          "value": 1,
          "confidence": 0.8,
          "reason": "compensar perda de throughput"
        }
      ],
      "strategy": "reduzir pressão de VRAM mantendo eficiência",
      "risk_level": "low",
      "expected_impact": "balanced",
      "should_apply": true
    }
    """
    state = {"vram_percent": 95, "ram_percent": 60}
    decision = parser.parse(valid_json, current_state=state)
    print("\n── Caso 1: válido ──────────────────────────────")
    print(decision.summary())
    print(f"Warnings: {decision.warnings}")

    # Caso 2: JSON dentro de markdown
    md_json = '```json\n{"actions":[],"strategy":"ok","risk_level":"low","expected_impact":"balanced","should_apply":false}\n```'
    d2 = parser.parse(md_json)
    print("\n── Caso 2: markdown fence ──────────────────────")
    print(d2.summary())

    # Caso 3: violação de regra (aumento de batch com VRAM alta)
    bad_json = '{"actions":[{"parameter":"batch_size","change":"increase","value":1,"confidence":0.7,"reason":"teste"}],"strategy":"bad","risk_level":"low","expected_impact":"performance","should_apply":true}'
    d3 = parser.parse(bad_json, current_state={"vram_percent": 95, "ram_percent": 50})
    print("\n── Caso 3: violação de regra ───────────────────")
    print(d3.summary())
    print(f"should_apply após bloqueio: {d3.should_apply}")
