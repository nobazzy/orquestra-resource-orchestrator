"""
brain/v3/policy_engine.py
──────────────────────────
Motor de política com memória histórica rankeada.

O sistema aprende com o histórico:
  - Mantém um banco de (workload, state_signature) → melhor política conhecida
  - Rankeia decisões passadas pelo score do FeedbackTracker
  - Sugere a política mais bem-sucedida para estados similares
  - Penaliza ações que historicamente resultaram em "worse"

É a camada entre o hot_path (reativo) e o LLM (estratégico).
Responde em < 5ms consultando memória local.

Conceito:
  "Em vez de perguntar ao LLM o que fazer,
   primeiro verifica o que funcionou antes em situações similares."
"""

import json
import logging
import os
import time
from dataclasses import dataclass, asdict, field
from typing import Optional
from collections import defaultdict

logger = logging.getLogger(__name__)


# ── Assinatura de estado ──────────────────────────────────────

@dataclass
class StateSignature:
    """
    Representação compacta e discretizada de um estado.
    Agrupa estados similares em buckets para lookup eficiente.
    """
    vram_bucket:  int    # 0-9 (0-10%, 10-20%, ...)
    gpu_bucket:   int    # 0-9
    ram_bucket:   int    # 0-9
    temp_bucket:  int    # 0 (<65), 1 (65-75), 2 (75-85), 3 (>85)
    workload:     str
    offload:      bool

    @classmethod
    def from_state(cls, state: dict) -> "StateSignature":
        def bucket10(v): return min(9, int(v / 10))
        def temp_b(t):
            if t is None or t == 0: return 0
            if t < 65: return 0
            if t < 75: return 1
            if t < 85: return 2
            return 3

        wl = state.get("workload", {})
        if isinstance(wl, dict):
            wl_name = wl.get("name", "unknown")
        else:
            wl_name = str(wl)

        return cls(
            vram_bucket=bucket10(state.get("vram_percent", 0)),
            gpu_bucket= bucket10(state.get("gpu_util",     0)),
            ram_bucket= bucket10(state.get("ram_percent",  0)),
            temp_bucket=temp_b(state.get("temperature_c")),
            workload=wl_name,
            offload=bool(state.get("offload_active", False)),
        )

    def key(self) -> str:
        return f"{self.workload}|v{self.vram_bucket}|g{self.gpu_bucket}|r{self.ram_bucket}|t{self.temp_bucket}|o{int(self.offload)}"


# ── Registro de política ──────────────────────────────────────

@dataclass
class PolicyRecord:
    signature_key: str
    actions:       list     # lista de dicts {parameter, change, value}
    strategy:      str
    score_sum:     float = 0.0
    score_count:   int   = 0
    last_used:     float = field(default_factory=time.time)
    times_applied: int   = 0

    @property
    def avg_score(self) -> float:
        return self.score_sum / self.score_count if self.score_count > 0 else 0.0

    @property
    def confidence(self) -> float:
        """Confiança cresce com mais usos e score consistente."""
        base = min(0.9, self.times_applied / 10)
        score_bonus = max(0, self.avg_score) * 0.3
        return min(0.95, base + score_bonus)

    def update_score(self, score: float) -> None:
        self.score_sum   += score
        self.score_count += 1

    def to_dict(self) -> dict:
        return asdict(self)


# ── Policy Engine ─────────────────────────────────────────────

class PolicyEngine:
    """
    Banco de políticas aprendidas com lookup por similaridade de estado.

    Fluxo:
      1. Recebe estado atual
      2. Gera StateSignature (discretização)
      3. Busca política mais bem-sucedida para essa signature
      4. Se encontrar com confiança > threshold → retorna sem LLM
      5. Se não encontrar → sinaliza que LLM deve ser consultado
      6. Após feedback → atualiza score da política usada
    """

    MIN_CONFIDENCE_TO_SKIP_LLM = 0.65
    MAX_POLICIES_PER_SIGNATURE = 5     # mantém as top 5 por signature
    PENALTY_FOR_WORSE = -0.8           # penalidade por resultado ruim

    def __init__(
        self,
        memory_file:   str = "logs/policy_memory.json",
        max_policies:  int = 500,
    ):
        self._memory_file = memory_file
        self._max_policies = max_policies
        self._policies: dict[str, list[PolicyRecord]] = defaultdict(list)
        self._pending: dict[str, str] = {}   # request_id → signature_key
        self._load()

    # ── Interface pública ─────────────────────────────────────

    def query(self, state: dict) -> Optional[dict]:
        """
        Busca a melhor política para o estado atual.

        Retorna:
          dict com actions, strategy, confidence se encontrar política boa o suficiente.
          None se nenhuma política conhecida for confiável → consulta o LLM.
        """
        sig = StateSignature.from_state(state)
        key = sig.key()

        candidates = self._policies.get(key, [])
        if not candidates:
            logger.debug(f"PolicyEngine: sem política para {key} → LLM")
            return None

        # Ordena por score médio e confiança combinados
        best = max(candidates, key=lambda p: p.avg_score * 0.6 + p.confidence * 0.4)

        if best.confidence < self.MIN_CONFIDENCE_TO_SKIP_LLM or best.avg_score < 0:
            logger.debug(f"PolicyEngine: política existente mas confiança baixa ({best.confidence:.2f}) → LLM")
            return None

        best.times_applied += 1
        best.last_used = time.time()
        self._save_debounced()

        logger.info(
            f"PolicyEngine: política encontrada para {key} "
            f"(score={best.avg_score:+.3f}, conf={best.confidence:.2f}, "
            f"usada {best.times_applied}x)"
        )
        return {
            "actions":    best.actions,
            "strategy":   f"[POLICY] {best.strategy}",
            "confidence": best.confidence,
            "source":     "policy_engine",
            "key":        key,
        }

    def record_decision(self, state: dict, actions: list, strategy: str, request_id: str) -> None:
        """
        Registra uma decisão (do LLM ou do hot_path) para aprendizado futuro.
        O score será atribuído quando o FeedbackTracker avaliar o resultado.
        """
        sig = StateSignature.from_state(state)
        key = sig.key()
        self._pending[request_id] = key

        # Verifica se já existe política similar
        existing = self._policies.get(key, [])
        for p in existing:
            if p.actions == actions:
                # Política já existe — apenas marca como candidata
                return

        # Cria nova entrada (score zero até feedback chegar)
        record = PolicyRecord(
            signature_key=key,
            actions=actions,
            strategy=strategy,
            score_sum=0.0,
            score_count=0,
        )
        self._policies[key].append(record)

        # Mantém limite por signature
        if len(self._policies[key]) > self.MAX_POLICIES_PER_SIGNATURE:
            # Remove a pior política
            self._policies[key].sort(key=lambda p: p.avg_score)
            self._policies[key] = self._policies[key][1:]

        self._enforce_global_limit()

    def update_feedback(self, request_id: str, score: float, classification: str) -> None:
        """
        Atualiza o score de uma política após o FeedbackTracker avaliar.

        score: -1.0 a +1.0 do FeedbackTracker
        classification: improved | worse | neutral
        """
        key = self._pending.pop(request_id, None)
        if not key:
            return

        candidates = self._policies.get(key, [])
        if not candidates:
            return

        # Atualiza a política mais recentemente usada
        target = max(candidates, key=lambda p: p.last_used)

        if classification == "worse":
            # Penalidade extra — essa política causou dano
            target.update_score(score * 1.5)
            logger.warning(
                f"PolicyEngine: política penalizada para {key} "
                f"(score={score:+.3f}, novo avg={target.avg_score:+.3f})"
            )
        else:
            target.update_score(score)
            logger.info(
                f"PolicyEngine: feedback recebido para {key} "
                f"({classification}, score={score:+.3f}, avg={target.avg_score:+.3f})"
            )

        self._save_debounced()

    def get_stats(self) -> dict:
        total_policies = sum(len(v) for v in self._policies.values())
        signatures     = len(self._policies)
        if total_policies == 0:
            return {"total": 0, "signatures": 0, "avg_score": 0, "top_policies": []}

        all_records = [p for plist in self._policies.values() for p in plist if p.score_count > 0]
        avg_score   = sum(p.avg_score for p in all_records) / max(1, len(all_records))
        top = sorted(all_records, key=lambda p: p.avg_score, reverse=True)[:5]

        return {
            "total":       total_policies,
            "signatures":  signatures,
            "avg_score":   round(avg_score, 4),
            "top_policies": [
                {"key": p.signature_key, "score": round(p.avg_score, 3),
                 "conf": round(p.confidence, 3), "uses": p.times_applied}
                for p in top
            ],
        }

    # ── Persistência ──────────────────────────────────────────

    _save_counter = 0

    def _save_debounced(self) -> None:
        self._save_counter += 1
        if self._save_counter % 5 == 0:  # salva a cada 5 updates
            self._save()

    def _save(self) -> None:
        mem_dir = os.path.dirname(self._memory_file)
        if mem_dir:
            os.makedirs(mem_dir, exist_ok=True)
        data = {}
        for key, records in self._policies.items():
            data[key] = [r.to_dict() for r in records]
        try:
            with open(self._memory_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"PolicyEngine: erro ao salvar: {e}")

    def _load(self) -> None:
        if not os.path.exists(self._memory_file):
            return
        try:
            with open(self._memory_file) as f:
                data = json.load(f)
            for key, records in data.items():
                self._policies[key] = [PolicyRecord(**r) for r in records]
            total = sum(len(v) for v in self._policies.values())
            logger.info(f"PolicyEngine: {total} políticas carregadas de {len(self._policies)} signatures")
        except Exception as e:
            logger.warning(f"PolicyEngine: erro ao carregar: {e}")

    def _enforce_global_limit(self) -> None:
        total = sum(len(v) for v in self._policies.values())
        if total <= self._max_policies:
            return
        # Remove signatures com menor score médio
        scores = {
            k: sum(p.avg_score for p in v) / max(1, len(v))
            for k, v in self._policies.items()
        }
        worst_key = min(scores, key=scores.get)
        del self._policies[worst_key]


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engine = PolicyEngine(memory_file="logs/test_policy.json")

    state = {"vram_percent":91,"ram_percent":62,"gpu_util":58,
             "temperature_c":74,"offload_active":True,"workload":{"name":"scientific"}}

    # Simula decisão do LLM
    actions = [{"parameter":"batch_size","change":"decrease","value":1},
               {"parameter":"gradient_accumulation_steps","change":"increase","value":1}]
    engine.record_decision(state, actions, "reduzir VRAM", request_id="req_001")

    # Simula feedback positivo
    engine.update_feedback("req_001", score=0.45, classification="improved")

    # Busca política para estado similar
    result = engine.query(state)
    print(f"\nQuery result: {result}")
    print(f"Stats: {engine.get_stats()}")
