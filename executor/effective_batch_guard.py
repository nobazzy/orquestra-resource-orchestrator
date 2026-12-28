"""
executor/effective_batch_guard.py
────────────────────────────────────
G7 — Effective Batch Floor Guard

Garante que batch_size × gradient_accumulation_steps >= effective_batch_min.

Motivação:
  Em DL, o gradiente é calculado sobre o effective batch.
  Se effective batch cair abaixo do mínimo, a convergência pode ficar instável:
  gradientes com alta variância, learning rate efetivo muito alto,
  perda de estabilidade do otimizador (Adam momentum).

  O sistema pode inadvertidamente violar isso reduzindo batch sem aumentar
  grad_accum proporcionalmente.

Comportamento:
  - Antes de aplicar qualquer redução de batch_size, verifica se
    o effective batch resultante está acima do floor
  - Se violaria o floor: calcula aumento compensatório de grad_accum
  - Se não é possível compensar (grad_accum já no máximo): bloqueia a redução
  - Em rollback: restaura o effective batch anterior

Workload-aware floors:
  scientific: effective_batch_min = 8  (estabilidade de convergência)
  inference:  effective_batch_min = 4  (latência > batch size)
  gaming:     effective_batch_min = 1  (não aplicável, sem training)
  others:     effective_batch_min = 4  (default conservador)

Dynamic floor:
  Pode ser reduzido durante fine-tuning tardio quando o modelo está próximo
  da convergência (training_stage awareness).

TAMBÉM contém:
  ThreadSafeInjected — substituição thread-safe do _injected dict do StateCollector
"""

import threading
import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any

logger = logging.getLogger(__name__)

# ── Effective Batch Floors por workload ───────────────────────

EFFECTIVE_BATCH_FLOORS: Dict[str, int] = {
    "scientific": 8,
    "inference":  4,
    "gaming":     1,    # gaming não usa training — floor irrelevante
    "render_3d":  2,
    "mining":     1,
    "unknown":    4,
}

GRAD_ACCUM_MAX = 64     # limite superior de gradient_accumulation_steps


# ── G7: Effective Batch Guard ─────────────────────────────────

@dataclass
class BatchFloorViolation:
    would_violate:          bool
    current_effective:      int
    proposed_effective:     int
    floor:                  int
    compensation_needed:    int     # aumento necessário em grad_accum
    can_compensate:         bool    # é possível compensar?
    block_reason:           Optional[str]


class EffectiveBatchGuard:
    """
    Guarda o effective batch mínimo como última barreira antes de aplicar
    reduções de batch_size.

    Integração:
      Chamado pelo Applier ANTES de aplicar batch_size changes.
      Retorna ações compensatórias se necessário.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        training_stage: float = 0.0,     # 0.0 = início, 1.0 = final
    ):
        self._cfg = config or {}
        self._training_stage = training_stage
        self._lock = threading.RLock()
        self._violations: int = 0
        self._compensations: int = 0

    # ── Interface pública ─────────────────────────────────────

    def check_batch_reduction(
        self,
        current_batch:   int,
        current_grad:    int,
        reduction:       int,
        workload:        str = "unknown",
    ) -> BatchFloorViolation:
        """
        Verifica se uma redução de batch violaria o effective batch floor.

        Returns:
            BatchFloorViolation com compensação necessária se violação detectada.
        """
        with self._lock:
            floor = self._get_floor(workload)
            current_effective = current_batch * current_grad
            proposed_batch    = max(1, current_batch - reduction)
            proposed_effective = proposed_batch * current_grad

            if proposed_effective >= floor:
                # Sem violação
                return BatchFloorViolation(
                    would_violate=False,
                    current_effective=current_effective,
                    proposed_effective=proposed_effective,
                    floor=floor,
                    compensation_needed=0,
                    can_compensate=True,
                    block_reason=None,
                )

            # Violação — calcular compensação
            needed_grad = -(-floor // max(1, proposed_batch))  # ceil division
            compensation = needed_grad - current_grad

            can_compensate = needed_grad <= GRAD_ACCUM_MAX

            if not can_compensate:
                block_reason = (
                    f"effective batch {proposed_effective} < floor {floor}; "
                    f"grad_accum necessário={needed_grad} > máx={GRAD_ACCUM_MAX}"
                )
                self._violations += 1
                logger.warning(f"EffectiveBatchGuard: violação bloqueada — {block_reason}")
            else:
                self._compensations += 1
                block_reason = None

            self._violations += 1
            return BatchFloorViolation(
                would_violate=True,
                current_effective=current_effective,
                proposed_effective=proposed_effective,
                floor=floor,
                compensation_needed=compensation,
                can_compensate=can_compensate,
                block_reason=block_reason,
            )

    def get_compensation_actions(
        self,
        violation: BatchFloorViolation,
    ) -> list:
        """
        Retorna ações compensatórias para uma violação resolvível.
        """
        if not violation.would_violate or not violation.can_compensate:
            return []
        return [{
            "parameter": "gradient_accumulation_steps",
            "change":    "increase",
            "value":     violation.compensation_needed,
            "confidence": 0.90,
            "reason":    (
                f"compensar effective batch (floor={violation.floor}): "
                f"grad_accum +{violation.compensation_needed}"
            ),
        }]

    def set_training_stage(self, stage: float) -> None:
        """
        Atualiza o estágio do treino (0.0 = início, 1.0 = final).
        No final do treino, o floor pode ser reduzido pois
        o gradiente já está convergido.
        """
        with self._lock:
            self._training_stage = max(0.0, min(1.0, stage))

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "violations_detected":  self._violations,
                "compensations_applied": self._compensations,
                "training_stage":       self._training_stage,
            }

    def _get_floor(self, workload: str) -> int:
        base = self._get_config_floor(workload)
        # Reduz o floor no final do treino (convergência já alcançada)
        stage_reduction = int(base * self._training_stage * 0.4)
        return max(1, base - stage_reduction)

    def _get_config_floor(self, workload: str) -> int:
        # Config override > workload default
        config_floor = self._cfg.get("training", {}).get("effective_batch_min")
        if config_floor:
            return int(config_floor)
        return EFFECTIVE_BATCH_FLOORS.get(workload, 4)


# ── G5: Thread-Safe Injected State ───────────────────────────

class ThreadSafeInjectedState:
    """
    Substituição thread-safe do _injected dict no StateCollector.

    Usa RLock com timeout para prevenir deadlocks.
    Rastreia contention para observabilidade.

    Replace em StateCollector:
      self._injected = {}
      → self._injected = ThreadSafeInjectedState()
    """

    LOCK_TIMEOUT = 0.05  # 50ms timeout para acquire

    def __init__(self):
        self._lock  = threading.RLock()
        self._state: Dict[str, Any] = {}
        self._contention_count: int = 0
        self._last_update: float = 0.0
        self._update_count: int = 0

    def update(self, data: dict) -> bool:
        """Thread-safe update. Returns False se lock não foi adquirido."""
        acquired = self._lock.acquire(timeout=self.LOCK_TIMEOUT)
        if not acquired:
            self._contention_count += 1
            logger.debug("ThreadSafeInjected: lock contention na escrita")
            return False
        try:
            self._state.update(data)
            self._last_update = time.time()
            self._update_count += 1
            return True
        finally:
            self._lock.release()

    def get(self, key: str, default=None):
        acquired = self._lock.acquire(timeout=self.LOCK_TIMEOUT)
        if not acquired:
            self._contention_count += 1
            return default
        try:
            return self._state.get(key, default)
        finally:
            self._lock.release()

    def snapshot(self) -> dict:
        """Retorna cópia thread-safe do estado atual."""
        acquired = self._lock.acquire(timeout=self.LOCK_TIMEOUT)
        if not acquired:
            self._contention_count += 1
            return {}
        try:
            return dict(self._state)
        finally:
            self._lock.release()

    def clear(self) -> None:
        with self._lock:
            self._state.clear()

    @property
    def contention_count(self) -> int:
        return self._contention_count

    @property
    def age_ms(self) -> float:
        """Idade do estado em ms (tempo desde último update)."""
        if self._last_update == 0:
            return float("inf")
        return (time.time() - self._last_update) * 1000


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    guard = EffectiveBatchGuard()

    print("── Effective Batch Floor Guard ─────────────────────────")
    cases = [
        ("scientific, batch 4→3, grad=2", 4, 2, 1, "scientific"),
        ("scientific, batch 2→1, grad=4", 2, 4, 1, "scientific"),
        ("scientific, batch 1→0, grad=8", 1, 8, 1, "scientific"),  # bloqueado
        ("gaming, batch 2→1, grad=1",     2, 1, 1, "gaming"),       # gaming floor=1, ok
        ("inference, batch 4→3, grad=1",  4, 1, 1, "inference"),    # violação, compensa
    ]

    for label, batch, grad, reduction, wl in cases:
        v = guard.check_batch_reduction(batch, grad, reduction, wl)
        effective_before = batch * grad
        effective_after  = max(1, batch-reduction) * grad
        comp = guard.get_compensation_actions(v) if v.would_violate else []
        print(f"  {label}")
        print(f"    effective: {effective_before} → {effective_after}  floor={v.floor}  "
              f"violação={v.would_violate}  pode_compensar={v.can_compensate}")
        if comp:
            print(f"    compensação: {comp[0]['reason']}")
        if v.block_reason:
            print(f"    BLOQUEADO: {v.block_reason}")
        print()

    print("── Thread-Safe Injected State ──────────────────────────")
    state = ThreadSafeInjectedState()
    import concurrent.futures
    def write(i): return state.update({"vram_percent": 80+i, "gpu_util": 70+i})
    def read(i):  return state.get("vram_percent", 0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(write, i) for i in range(50)] + [ex.submit(read, i) for i in range(50)]
        results = [f.result() for f in futs]

    print(f"  state={state.snapshot()}  contention={state.contention_count}  age={state.age_ms:.1f}ms")
    print("  Thread-safety: OK" if state.contention_count == 0 else f"  Contentions: {state.contention_count}")
