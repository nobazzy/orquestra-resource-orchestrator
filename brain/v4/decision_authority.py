"""
brain/v4/decision_authority.py
────────────────────────────────
A1 — Global Decision Authority

Resolve a disputa de decisões entre camadas:
  hot_path → policy → prediction → LLM

Sem autoridade centralizada, múltiplas camadas podem:
  - Contradizer decisões de ciclos anteriores
  - Sobreescrever emergências com sugestões do LLM
  - Aplicar ações em rafaga sem coordenação

Modelo de autoridade:
  Cada camada tem um nível de autoridade fixo.
  Em emergência, hot_path assume lock exclusivo (LLM BLOQUEADO).
  Fora de emergência, o lock é por epoch (ciclo do orquestrador).
  Uma decisão de prioridade maior cancela a de prioridade menor no mesmo epoch.

Priority levels:
  EMERGENCY  (1.0): thermal/OOM — preempção total
  CRITICAL   (0.85): VRAM > 95% — hot_path exclui LLM
  HIGH       (0.70): hot_path normal
  POLICY     (0.50): policy engine
  LLM        (0.35): LLM supervisor (só age quando política não cobre)
  RECOVERY   (0.25): parameter recovery (menor prioridade, mais conservador)
  IDLE       (0.0):  sem ação

Thread-safety: RLock protege o estado de autoridade
"""

import time
import uuid
import logging
import threading
from dataclasses import dataclass, field
from typing import Optional, List
from enum import Enum

logger = logging.getLogger(__name__)


class DecisionSource(str, Enum):
    EMERGENCY  = "emergency"
    HOT_PATH   = "hot_path"
    POLICY     = "policy_engine"
    PREDICTION = "prediction"
    LLM        = "llm_supervisor"
    RECOVERY   = "recovery"
    IDLE       = "idle"


SOURCE_PRIORITY = {
    DecisionSource.EMERGENCY:  1.00,
    DecisionSource.HOT_PATH:   0.85,
    DecisionSource.POLICY:     0.50,
    DecisionSource.PREDICTION: 0.45,
    DecisionSource.LLM:        0.35,
    DecisionSource.RECOVERY:   0.25,
    DecisionSource.IDLE:       0.00,
}

# Fontes que podem agir durante estado de emergência
EMERGENCY_ALLOWED_SOURCES = {DecisionSource.EMERGENCY, DecisionSource.HOT_PATH}


@dataclass
class DecisionToken:
    """
    Token de autoridade para uma decisão.
    Identifica unicamente quem tomou a decisão, quando e com qual contexto.
    """
    decision_id:    str
    source:         DecisionSource
    priority:       float
    epoch:          int              # ciclo do orquestrador
    risk_context:   float            # risk_score no momento da decisão
    actions:        List[dict]       # ações que esse token autoriza
    timestamp:      float = field(default_factory=time.time)
    consumed:       bool  = False    # True após executado
    superseded_by:  Optional[str] = None  # ID da decisão que substituiu esta

    def to_dict(self) -> dict:
        return {
            "decision_id":  self.decision_id,
            "source":       self.source.value,
            "priority":     self.priority,
            "epoch":        self.epoch,
            "risk_context": self.risk_context,
            "actions":      len(self.actions),
            "timestamp":    self.timestamp,
        }


class DecisionAuthority:
    """
    Autoridade central de decisões do orquestrador.

    Responsabilidades:
      1. Emitir tokens de decisão para cada camada
      2. Resolver conflitos por prioridade + epoch
      3. Bloquear LLM durante estado de emergência
      4. Rastrear histórico de autoridade para audit
      5. Detectar e prevenir decision storms (muitas decisões no mesmo epoch)

    Thread-safe: todas as operações protegidas por RLock
    """

    MAX_DECISIONS_PER_EPOCH = 3    # anti-storm: máximo de decisões por ciclo
    EMERGENCY_LOCK_TTL      = 5    # epochs de lock de emergência

    def __init__(self):
        self._lock = threading.RLock()
        self._epoch: int = 0
        self._emergency_lock_until: int = 0
        self._current_token: Optional[DecisionToken] = None
        self._history: List[DecisionToken] = []
        self._decisions_this_epoch: int = 0
        self._lock_contention: int = 0
        self._total_issued: int = 0
        self._total_blocked: int = 0
        self._superseded: int = 0

    # ── Interface pública ─────────────────────────────────────

    def new_epoch(self, cycle: int) -> None:
        """Inicia um novo epoch (ciclo do orquestrador). Thread-safe."""
        with self._lock:
            self._epoch = cycle
            self._decisions_this_epoch = 0
            # Limpa token do epoch anterior
            if self._current_token and self._current_token.epoch < cycle - 1:
                self._current_token = None

    def request_authority(
        self,
        source:       DecisionSource,
        actions:      List[dict],
        risk_context: float = 0.0,
        force:        bool = False,
    ) -> Optional[DecisionToken]:
        """
        Solicita autoridade para executar ações.

        Returns:
            DecisionToken se autorizado, None se bloqueado.
        """
        acquired = self._lock.acquire(timeout=0.01)
        if not acquired:
            self._lock_contention += 1
            logger.warning("DecisionAuthority: lock timeout — possível contention")
            return None

        try:
            # Anti-storm: muito decisões no mesmo epoch
            if self._decisions_this_epoch >= self.MAX_DECISIONS_PER_EPOCH and not force:
                logger.debug(f"DecisionAuthority: bloqueado (storm protection: {self._decisions_this_epoch} no epoch {self._epoch})")
                self._total_blocked += 1
                return None

            # Verifica emergency lock
            if self._is_emergency_locked() and source not in EMERGENCY_ALLOWED_SOURCES:
                logger.warning(f"DecisionAuthority: {source.value} bloqueado por emergency lock (até epoch {self._emergency_lock_until})")
                self._total_blocked += 1
                return None

            # Resolve conflito com decisão corrente no mesmo epoch
            priority = SOURCE_PRIORITY.get(source, 0.0)
            if self._current_token and self._current_token.epoch == self._epoch:
                existing_priority = self._current_token.priority
                if priority <= existing_priority and not force:
                    logger.debug(
                        f"DecisionAuthority: {source.value} ({priority:.2f}) "
                        f"bloqueado por {self._current_token.source.value} ({existing_priority:.2f})"
                    )
                    self._total_blocked += 1
                    return None
                else:
                    # Supersede a decisão anterior
                    self._current_token.superseded_by = str(self._total_issued + 1)
                    self._superseded += 1

            # Emite token
            token = DecisionToken(
                decision_id=f"d{self._total_issued + 1:06d}",
                source=source,
                priority=priority,
                epoch=self._epoch,
                risk_context=risk_context,
                actions=actions,
            )

            # Emergency sources ativam o lock
            if source == DecisionSource.EMERGENCY:
                self._emergency_lock_until = self._epoch + self.EMERGENCY_LOCK_TTL
                logger.warning(f"DecisionAuthority: EMERGENCY LOCK ativado até epoch {self._emergency_lock_until}")

            self._current_token = token
            self._decisions_this_epoch += 1
            self._total_issued += 1

            # Mantém histórico (últimas 100)
            self._history.append(token)
            if len(self._history) > 100:
                self._history = self._history[-50:]

            logger.debug(
                f"DecisionAuthority: autorizado {token.decision_id} "
                f"source={source.value} priority={priority:.2f} epoch={self._epoch}"
            )
            return token

        finally:
            self._lock.release()

    def consume_token(self, token: DecisionToken) -> bool:
        """Marca um token como executado. Thread-safe."""
        with self._lock:
            if token.consumed:
                return False
            if token.superseded_by:
                logger.warning(f"DecisionAuthority: token {token.decision_id} foi superseded, não executando")
                return False
            token.consumed = True
            return True

    def is_emergency_locked(self) -> bool:
        with self._lock:
            return self._is_emergency_locked()

    def release_emergency_lock(self) -> None:
        """Libera o lock de emergência manualmente (quando sistema estabilizou)."""
        with self._lock:
            self._emergency_lock_until = 0
            logger.info("DecisionAuthority: emergency lock liberado manualmente")

    def can_source_act(self, source: DecisionSource) -> bool:
        """Verifica rapidamente se uma fonte pode agir no estado atual."""
        with self._lock:
            if self._is_emergency_locked() and source not in EMERGENCY_ALLOWED_SOURCES:
                return False
            if self._decisions_this_epoch >= self.MAX_DECISIONS_PER_EPOCH:
                return source in EMERGENCY_ALLOWED_SOURCES
            return True

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "epoch":                self._epoch,
                "total_issued":         self._total_issued,
                "total_blocked":        self._total_blocked,
                "superseded":           self._superseded,
                "lock_contention":      self._lock_contention,
                "emergency_lock_active": self._is_emergency_locked(),
                "block_rate":           round(
                    self._total_blocked / max(1, self._total_issued + self._total_blocked), 3
                ),
                "decisions_this_epoch": self._decisions_this_epoch,
            }

    def get_last_token(self) -> Optional[DecisionToken]:
        with self._lock:
            return self._current_token

    # ── Internal ──────────────────────────────────────────────

    def _is_emergency_locked(self) -> bool:
        return self._emergency_lock_until > self._epoch


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    authority = DecisionAuthority()

    print("── Teste de prioridade e conflito ──────────────────────")
    authority.new_epoch(cycle=1)

    # Policy pede autoridade
    t1 = authority.request_authority(DecisionSource.POLICY, [{"param":"batch","change":"decrease"}], 0.4)
    print(f"Policy: {'autorizado' if t1 else 'bloqueado'}  id={t1.decision_id if t1 else None}")

    # HotPath tenta sobrescrever (maior prioridade)
    t2 = authority.request_authority(DecisionSource.HOT_PATH, [{"param":"batch","change":"decrease"}], 0.7)
    print(f"HotPath: {'autorizado' if t2 else 'bloqueado'}  superseded={t1.superseded_by if t1 else None}")

    # LLM tenta (menor prioridade que HotPath) → deve ser bloqueado
    t3 = authority.request_authority(DecisionSource.LLM, [{"param":"batch","change":"decrease"}], 0.3)
    print(f"LLM: {'autorizado' if t3 else 'bloqueado'}")

    print("\n── Teste de emergency lock ─────────────────────────────")
    authority.new_epoch(cycle=2)
    t_emrg = authority.request_authority(DecisionSource.EMERGENCY, [{"param":"batch","change":"decrease","value":2}], 0.95)
    print(f"Emergency: {'autorizado' if t_emrg else 'bloqueado'}")

    # LLM tenta durante emergency → deve ser bloqueado
    authority.new_epoch(cycle=3)
    t_llm = authority.request_authority(DecisionSource.LLM, [{"param":"batch","change":"increase"}], 0.2)
    print(f"LLM durante emergency: {'autorizado' if t_llm else 'BLOQUEADO (correto)'}")

    # HotPath durante emergency → deve funcionar
    t_hp = authority.request_authority(DecisionSource.HOT_PATH, [{"param":"batch","change":"decrease"}], 0.8)
    print(f"HotPath durante emergency: {'autorizado (correto)' if t_hp else 'bloqueado'}")

    print(f"\nStats: {authority.get_stats()}")
