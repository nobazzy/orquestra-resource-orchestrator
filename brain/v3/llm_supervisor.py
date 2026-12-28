"""
brain/v3/llm_supervisor.py
───────────────────────────
O LLM como SUPERVISOR ESTRATÉGICO — não como controlador de tempo real.

Diferença crítica vs v2:
  v2: LLM chamado a cada ciclo (30s) para toda decisão
  v3: LLM chamado apenas quando:
      - PolicyEngine não tem política confiável
      - Padrão anômalo detectado pela PredictionEngine
      - Revisão periódica estratégica (a cada N ciclos)
      - Estado persistentemente fora dos targets por > K ciclos

O LLM recebe contexto MUITO mais rico:
  - Histórico de N ciclos
  - Feature vector da PredictionEngine (tendências, ETAs)
  - Stats da PolicyEngine (o que funcionou no passado)
  - Assinatura estatística do workload
  - Decisões recentes do hot_path
"""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from brain.decision_parser import DecisionParser, clamp_actions

logger = logging.getLogger(__name__)

SUPERVISOR_SYSTEM_PROMPT = """Você é um SUPERVISOR ESTRATÉGICO de recursos GPU/RAM.

Você NÃO controla tempo real. Você é consultado apenas quando:
  1. Nenhuma política local conhecida funciona para a situação atual
  2. Há padrões anômalos que requerem raciocínio de alto nível
  3. O sistema precisa recalibrar sua estratégia global

Você recebe:
  - Estado atual completo com tendências (prediction_features)
  - Histórico de decisões recentes e seus resultados
  - Políticas que já foram tentadas e seus scores
  - Assinatura estatística do workload detectado

Sua resposta orienta a POLÍTICA, não a ação imediata.

CONTEXTO DO HARDWARE:
  GPU: 8GB VRAM | RAM: 16GB | PyTorch + DeepSpeed ZeRO

WORKLOADS POSSÍVEIS E SUAS CARACTERÍSTICAS:
  gaming:     frame time <35ms, GPU >70%, sem offload, VRAM pode atingir picos
  render_3d:  batch_time >0.5s, VRAM alta é normal (>85%), GPU >80%
  scientific: offload ativo, ciclos longos (>0.5s), estabilidade > velocidade
  mining:     GPU >90% constante, RAM baixa (<50%), batch_time <10ms
  inference:  batch_time <0.3s, offload ativo, latência crítica

REGRAS ABSOLUTAS (não podem ser relaxadas):
  1. NUNCA sugerir múltiplas mudanças agressivas ao mesmo tempo
  2. NUNCA aumentar batch_size se VRAM > vram_tolerance do workload
  3. NUNCA ignorar temperatura acima de 85°C
  4. SEMPRE justificar tecnicamente cada ação sugerida

RESPONDA APENAS JSON PURO:
{
  "strategic_assessment": "análise da situação em 2-3 frases",
  "root_cause": "qual é o gargalo principal detectado",
  "actions": [
    {
      "parameter": "batch_size",
      "change": "increase | decrease | set",
      "value": <number ou string>,
      "confidence": <0.0-1.0>,
      "reason": "justificativa técnica"
    }
  ],
  "policy_recommendation": "como o sistema deveria se comportar nas próximas N iterações",
  "strategy": "resumo da estratégia",
  "risk_level": "low | medium | high",
  "expected_impact": "performance | stability | memory | thermal | balanced",
  "review_in_cycles": <número de ciclos antes de revisão estratégica>,
  "should_apply": true | false
}"""


@dataclass
class SupervisorContext:
    """Contexto rico enviado ao LLM supervisor."""
    current_state:       dict
    prediction_features: dict    # da PredictionEngine
    recent_decisions:    list    # últimas N decisões + resultados
    policy_stats:        dict    # da PolicyEngine
    hot_path_actions:    list    # ações do hot_path no último ciclo
    cycles_out_of_target: int    # quantos ciclos fora dos targets
    workload_signature:  dict    # classificação atual


@dataclass
class SupervisorResponse:
    raw:                  str
    strategic_assessment: str
    root_cause:           str
    actions:              list
    policy_recommendation: str
    strategy:             str
    risk_level:           str
    expected_impact:      str
    review_in_cycles:     int
    should_apply:         bool
    latency_ms:           float
    warnings:             list = field(default_factory=list)


class LLMSupervisor:
    """
    Wrapper do LLM client que implementa a lógica de quando chamar o LLM.

    O supervisor só é consultado quando vale a pena — quando o custo
    de latência (800ms-2s) é justificado pela complexidade do estado.
    """

    def __init__(
        self,
        llm_client,
        min_cycles_between_calls: int   = 3,    # mínimo 3 ciclos (~90s) entre calls
        max_cycles_between_calls: int   = 20,   # máximo 20 ciclos (~10min) sem consultar
        anomaly_confidence_threshold: float = 0.7,
    ):
        self._llm                = llm_client
        self._min_cycles         = min_cycles_between_calls
        self._max_cycles         = max_cycles_between_calls
        self._anomaly_threshold  = anomaly_confidence_threshold
        self._last_call_cycle    = 0
        self._calls_total        = 0
        self._cycles_saved       = 0

    # ── Decisão de quando chamar ──────────────────────────────

    def should_consult(
        self,
        current_cycle:     int,
        prediction_report,           # PredictionReport
        policy_hit:        bool,     # PolicyEngine encontrou algo
        cycles_out_target: int,
    ) -> tuple[bool, str]:
        """
        Decide se o LLM deve ser consultado neste ciclo.
        Retorna (should_call, reason).
        """
        cycles_since = current_cycle - self._last_call_cycle

        # Mínimo respeitado?
        if cycles_since < self._min_cycles:
            self._cycles_saved += 1
            return False, f"cooldown ({cycles_since}/{self._min_cycles} ciclos)"

        # Máximo atingido — revisão periódica obrigatória
        if cycles_since >= self._max_cycles:
            return True, f"revisão periódica ({cycles_since} ciclos sem consulta)"

        # Breach iminente detectado pela PredictionEngine
        if prediction_report and prediction_report.imminent_breach:
            return True, f"breach iminente detectado: {prediction_report.recommended_action}"

        # Estado crítico persistente
        if cycles_out_target >= 4:
            return True, f"fora dos targets por {cycles_out_target} ciclos — revisão necessária"

        # PolicyEngine não tem política confiável
        if not policy_hit:
            return True, "nenhuma política local confiável — LLM necessário"

        # Tudo normal — PolicyEngine + hot_path resolvem
        self._cycles_saved += 1
        return False, "política local suficiente"

    # ── Chamada ao LLM ────────────────────────────────────────

    def consult(self, context: SupervisorContext, current_cycle: int) -> Optional[SupervisorResponse]:
        """
        Consulta o LLM com contexto rico.
        Retorna None se a chamada falhar.
        """
        t0 = time.time()
        try:
            user_message = self._build_message(context)
            response     = self._llm.call(SUPERVISOR_SYSTEM_PROMPT, user_message)
            latency      = (time.time() - t0) * 1000

            self._last_call_cycle = current_cycle
            self._calls_total    += 1

            parsed = self._parse_response(
                response.raw_text,
                latency,
                current_state=context.current_state,
            )
            logger.info(
                f"LLM Supervisor consultado: ciclo={current_cycle} "
                f"latency={latency:.0f}ms tokens={response.input_tokens}+{response.output_tokens} "
                f"(total calls={self._calls_total}, ciclos poupados={self._cycles_saved})"
            )
            return parsed

        except Exception as e:
            logger.error(f"LLM Supervisor falhou: {e}")
            return None

    # ── Builder de mensagem ───────────────────────────────────

    def _build_message(self, ctx: SupervisorContext) -> str:
        """
        Constrói mensagem rica para o LLM — muito mais contexto do que v2.
        Inclui tendências, ETAs, histórico de políticas, análise preditiva.
        """
        msg = {
            "current_state": ctx.current_state,
            "prediction_analysis": {
                "features": ctx.prediction_features,
                "note": "trend_per_s = variação por segundo; eta_breach_s = segundos até threshold",
            },
            "recent_history": ctx.recent_decisions[-5:] if ctx.recent_decisions else [],
            "policy_memory": {
                "stats": ctx.policy_stats,
                "note": "avg_score positivo = política funcionou bem no passado",
            },
            "hot_path_recent": ctx.hot_path_actions[-3:] if ctx.hot_path_actions else [],
            "context": {
                "cycles_out_of_target": ctx.cycles_out_of_target,
                "workload": ctx.workload_signature,
            },
        }
        return json.dumps(msg, indent=2, ensure_ascii=False)

    def _parse_response(
        self,
        raw: str,
        latency_ms: float,
        current_state: Optional[dict] = None,
    ) -> SupervisorResponse:
        parser = DecisionParser()
        data = parser._extract_json(raw)
        decision = parser.parse(raw, current_state=current_state)
        clamped_actions, clamp_warnings = clamp_actions(decision.actions, max_actions=2)
        all_warnings = list(decision.warnings) + clamp_warnings
        should_apply = decision.should_apply and bool(clamped_actions)

        return SupervisorResponse(
            raw=raw,
            strategic_assessment=str(data.get("strategic_assessment", "")),
            root_cause=str(data.get("root_cause", "")),
            actions=[
                {
                    "parameter": a.parameter,
                    "change": a.change,
                    "value": a.value,
                    "confidence": a.confidence,
                    "reason": a.reason,
                }
                for a in clamped_actions
            ],
            policy_recommendation=str(data.get("policy_recommendation", "")),
            strategy=decision.strategy,
            risk_level=decision.risk_level,
            expected_impact=decision.expected_impact,
            review_in_cycles=int(data.get("review_in_cycles", 5)),
            should_apply=should_apply,
            latency_ms=round(latency_ms, 1),
            warnings=all_warnings,
        )

    def get_stats(self) -> dict:
        return {
            "total_calls":    self._calls_total,
            "cycles_saved":   self._cycles_saved,
            "last_call_cycle": self._last_call_cycle,
            "efficiency":     round(
                self._cycles_saved / max(1, self._calls_total + self._cycles_saved), 3
            ),
        }
