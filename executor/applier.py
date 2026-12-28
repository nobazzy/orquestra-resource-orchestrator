"""
executor/applier.py
────────────────────
Aplica os parâmetros validados no runtime PyTorch/DeepSpeed.
Orquestra: ParameterStore → SafetyGuard → aplicação real.

Em ambientes sem DeepSpeed (dev/teste), opera em modo DRY-RUN:
loga as mudanças que seriam feitas sem alterar nada.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

from executor.parameter_store import ParameterStore, TrainingParameters
from executor.safety_guard import SafetyGuard, GuardResult

if TYPE_CHECKING:
    from brain.decision_parser import ParsedDecision, ParsedAction

logger = logging.getLogger(__name__)


# ── Resultado de aplicação ────────────────────────────────────

@dataclass
class ApplyResult:
    success:        bool = False
    applied:        List[str] = field(default_factory=list)   # mudanças aplicadas
    skipped:        List[str] = field(default_factory=list)   # bloqueadas pelo guard
    errors:         List[str] = field(default_factory=list)   # falhas técnicas
    dry_run:        bool = False
    duration_ms:    float = 0.0
    rolled_back:    int = 0

    def summary(self) -> str:
        status = "DRY-RUN" if self.dry_run else ("OK" if self.success else "PARCIAL/FALHA")
        return (
            f"[{status}] aplicadas={len(self.applied)}  "
            f"ignoradas={len(self.skipped)}  "
            f"erros={len(self.errors)}  "
            f"tempo={self.duration_ms:.1f}ms"
        )


# ── Applier ───────────────────────────────────────────────────

class Applier:
    """
    Ponto de entrada do Executor.

    Fluxo por ação:
        1. SafetyGuard.validate() — bloqueia se não for seguro
        2. ParameterStore.apply_change() — atualiza o estado interno
        3. _apply_to_runtime() — aplica no DeepSpeed/PyTorch real
        4. SafetyGuard.record_applied() — registra para detecção de oscilação
    """

    def __init__(
        self,
        store:      ParameterStore,
        guard:      SafetyGuard,
        dry_run:    bool = False,
        engine=None,        # deepspeed.DeepSpeedEngine (opcional)
        audit_log=None,     # DecisionLog opcional para trilha persistente
    ):
        self._store     = store
        self._guard     = guard
        self._dry_run   = dry_run
        self._engine    = engine
        self._audit_log = audit_log
        self.audit_trail: List[dict] = []

        if dry_run:
            logger.info("Applier em modo DRY-RUN — nenhuma mudança real será feita.")
        if engine is None and not dry_run:
            logger.warning(
                "Nenhum engine DeepSpeed fornecido. "
                "Mudanças serão salvas no ParameterStore mas não aplicadas no runtime. "
                "Passe dry_run=True para suprimir este aviso em testes."
            )

    # ── Interface pública ─────────────────────────────────────

    def apply(
        self,
        decision,           # ParsedDecision
        current_state: dict,
        history:       list,
        iteration:     int = 0,
        source:        str = "orchestrator",
    ) -> ApplyResult:
        """
        Aplica uma decisão do orquestrador.

        Args:
            decision:      ParsedDecision do decision_parser
            current_state: SystemState.to_llm_payload()
            history:       DecisionLog.get_llm_history()
            iteration:     número da iteração atual
            source:        camada/origem da decisão para auditoria

        Returns:
            ApplyResult com resumo do que foi feito.
        """
        t0 = time.time()
        result = ApplyResult(dry_run=self._dry_run)
        before_snapshot = self._store.snapshot()
        guard_allowed = True

        try:
            # Decisão bloqueada pelo orquestrador
            if not decision.should_apply:
                logger.info("Decisão marcada como should_apply=False — nada a aplicar.")
                result.success = True
                result.skipped.append("Decisão bloqueada pelo orquestrador (should_apply=False)")
                return result

            # Sem ações
            if not decision.actions:
                logger.info("Decisão sem ações — sistema em equilíbrio.")
                result.success = True
                return result

            # Safety Guard — valida o conjunto de ações
            guard_result: GuardResult = self._guard.validate(
                decision.actions, current_state, history
            )
            guard_allowed = guard_result.allowed

            if not guard_result.allowed:
                result.success = False
                result.skipped.extend(guard_result.blocked)
                logger.error(f"SafetyGuard bloqueou todas as ações: {guard_result.reason}")
                return result

            # Registra avisos do guard (não-fatais)
            for w in guard_result.warnings:
                logger.warning(f"Guard aviso: {w}")

            # Aplica cada ação individualmente
            for action in decision.actions:
                action_blocked = any(action.parameter in b for b in guard_result.blocked)
                if action_blocked:
                    result.skipped.append(f"{action.change} {action.parameter}")
                    continue

                ok, msg, did_rollback = self._apply_single(action, iteration)
                if did_rollback:
                    result.rolled_back += 1
                if ok:
                    result.applied.append(msg)
                    self._guard.record_applied(action.parameter, action.change)
                else:
                    result.errors.append(msg)

            result.success = len(result.errors) == 0
            return result
        finally:
            result.duration_ms = (time.time() - t0) * 1000
            audit_entry = {
                "iteration": iteration,
                "timestamp": time.time(),
                "source": source,
                "strategy": getattr(decision, "strategy", ""),
                "dry_run": self._dry_run,
                "guard_allowed": guard_allowed,
                "applied": list(result.applied),
                "skipped": list(result.skipped),
                "errors": list(result.errors),
                "rolled_back": result.rolled_back,
                "before": before_snapshot,
                "after": self._store.snapshot(),
            }
            self.audit_trail.append(audit_entry)
            if self._audit_log is not None:
                self._audit_log.record_audit_event(audit_entry)
            logger.info(f"Apply concluído: {result.summary()}")

    # ── Aplicação individual ──────────────────────────────────

    def _apply_single(self, action, iteration: int) -> tuple[bool, str, bool]:
        param  = action.parameter
        change = action.change
        value  = action.value

        if self._dry_run:
            ok, store_msg = self._store.apply_change(param, change, value, iteration)
            if not ok:
                return False, f"ParameterStore rejeitou {param}: {store_msg}", False
            msg = f"[DRY-RUN] {change} {param} → {value} (conf={action.confidence:.2f})"
            logger.info(msg)
            return True, msg, False

        # 1. Atualiza o ParameterStore
        ok, store_msg = self._store.apply_change(param, change, value, iteration)
        if not ok:
            return False, f"ParameterStore rejeitou {param}: {store_msg}", False

        # 2. Aplica no runtime DeepSpeed/PyTorch
        rt_ok, rt_msg = self._apply_to_runtime(param, self._store.current)
        if not rt_ok:
            # Rollback do store
            rolled = self._store.rollback()
            return False, f"Runtime falhou em {param}: {rt_msg} (rollback executado)", rolled

        return True, f"{param}: {store_msg}", False

    def _apply_to_runtime(
        self,
        parameter:  str,
        params:     TrainingParameters,
    ) -> tuple[bool, str]:
        """
        Aplica um parâmetro específico no engine DeepSpeed/PyTorch.
        Cada parâmetro tem seu método de aplicação adequado.
        """
        try:
            if parameter == "batch_size":
                return self._set_batch_size(params.batch_size)

            elif parameter == "gradient_accumulation_steps":
                return self._set_grad_accum(params.gradient_accumulation_steps)

            elif parameter == "precision":
                return self._set_precision(params.precision)

            elif parameter == "offload_device":
                return self._set_offload(params.offload_device)

            elif parameter in ("prefetch_size", "cache_size"):
                # Sem API direta — requer reinicialização do dataloader
                logger.info(f"{parameter}={getattr(params, parameter)} — aplica no próximo dataloader init")
                return True, f"{parameter} agendado para próximo ciclo"

            elif parameter == "scheduling_strategy":
                return self._set_scheduling(params.scheduling_strategy)

            else:
                return False, f"Parâmetro '{parameter}' sem implementação de runtime"

        except Exception as e:
            logger.exception(f"Exceção ao aplicar {parameter}: {e}")
            return False, str(e)

    # ── Runtime handlers ──────────────────────────────────────

    def _set_batch_size(self, value: int) -> tuple[bool, str]:
        """
        batch_size é controlado pelo DataLoader.
        Na integração real, o trainer lê do ParameterStore a cada epoch.
        """
        logger.info(f"batch_size → {value} (será lido pelo trainer no próximo step)")
        return True, f"batch_size={value}"

    def _set_grad_accum(self, value: int) -> tuple[bool, str]:
        """
        DeepSpeed expõe gradient_accumulation_steps via engine.
        """
        if self._engine is not None:
            try:
                self._engine.gradient_accumulation_steps = value
                return True, f"gradient_accumulation_steps={value}"
            except AttributeError:
                logger.warning("Engine não suporta alteração direta de grad_accum.")
        logger.info(f"gradient_accumulation_steps → {value} (trainer lerá do store)")
        return True, f"gradient_accumulation_steps={value}"

    def _set_precision(self, value: str) -> tuple[bool, str]:
        """
        Mudança de precisão requer reinicialização do engine.
        Agenda para o próximo checkpoint em vez de aplicar live.
        """
        logger.info(f"precision → {value} (agendado para próximo checkpoint)")
        return True, f"precision={value} agendado"

    def _set_offload(self, value: str) -> tuple[bool, str]:
        """
        Offload também requer reinicialização do DeepSpeed engine.
        """
        logger.info(f"offload_device → {value} (agendado para próximo checkpoint)")
        return True, f"offload_device={value} agendado"

    def _set_scheduling(self, value: str) -> tuple[bool, str]:
        logger.info(f"scheduling_strategy → {value} (agendado para próximo epoch)")
        return True, f"scheduling_strategy={value} agendado"


# ── Execução direta (teste) ───────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    logging.basicConfig(level=logging.INFO)

    from dataclasses import dataclass as dc

    @dc
    class FakeAction:
        parameter: str
        change: str
        value: float
        confidence: float
        reason: str = ""

    @dc
    class FakeDecision:
        actions: list
        strategy: str
        risk_level: str
        expected_impact: str
        should_apply: bool
        warnings: list

    store = ParameterStore(config_path="config.yaml", state_file="logs/test_apply.json")
    guard = SafetyGuard()
    applier = Applier(store=store, guard=guard, dry_run=True)

    state = {"vram_percent": 80, "ram_percent": 55, "gpu_util": 65}

    # Caso 1: decisão válida
    decision = FakeDecision(
        actions=[
            FakeAction("batch_size", "increase", 1, 0.85),
            FakeAction("gradient_accumulation_steps", "decrease", 1, 0.75),
        ],
        strategy="GPU subutilizado, aumentar carga",
        risk_level="low",
        expected_impact="performance",
        should_apply=True,
        warnings=[],
    )
    r = applier.apply(decision, state, [], iteration=1)
    print(f"\nCaso 1: {r.summary()}")
    print(f"  Aplicadas: {r.applied}")
    print(f"  Estado atual: batch={store.current.batch_size}  grad_accum={store.current.gradient_accumulation_steps}")

    # Caso 2: should_apply=False
    decision2 = FakeDecision([], "bloqueado", "high", "stability", False, [])
    r2 = applier.apply(decision2, state, [], iteration=2)
    print(f"\nCaso 2: {r2.summary()}")

    # Caso 3: VRAM alta bloqueia aumento de batch
    state_hot = {"vram_percent": 93, "ram_percent": 60, "gpu_util": 55}
    decision3 = FakeDecision(
        actions=[FakeAction("batch_size", "increase", 1, 0.9)],
        strategy="tentar aumentar",
        risk_level="medium",
        expected_impact="performance",
        should_apply=True,
        warnings=[],
    )
    r3 = applier.apply(decision3, state_hot, [], iteration=3)
    print(f"\nCaso 3: {r3.summary()}")
    print(f"  Ignoradas: {r3.skipped}")
