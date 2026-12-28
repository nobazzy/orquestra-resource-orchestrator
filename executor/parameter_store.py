"""
executor/parameter_store.py
────────────────────────────
Mantém o estado atual de todos os parâmetros de treinamento.
É a fonte de verdade para o executor — nenhum módulo aplica
mudanças sem passar pelo store primeiro.
"""

import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, asdict, field
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


# ── Estado dos parâmetros ─────────────────────────────────────

@dataclass
class TrainingParameters:
    batch_size:                  int
    gradient_accumulation_steps: int
    precision:                   str   # fp16 | bf16
    offload_device:              str   # cpu | nvme | disable
    prefetch_size:               int
    cache_size:                  int
    scheduling_strategy:         str   # constant | cosine | linear

    # Metadados
    last_modified:    float = field(default_factory=time.time)
    iteration_origin: int   = 0       # qual iteração do orquestrador gerou esse estado

    def to_dict(self) -> dict:
        return asdict(self)

    def copy(self) -> "TrainingParameters":
        return TrainingParameters(**asdict(self))


# ── Store ─────────────────────────────────────────────────────

class ParameterStore:
    """
    Fonte de verdade para os parâmetros de treinamento atuais.

    Responsabilidades:
    - Guardar os parâmetros ativos
    - Validar limites antes de aceitar mudanças
    - Manter histórico compacto para rollback
    - Persistir em disco para sobreviver a reinicializações
    """

    # Limites absolutos — o safety_guard reforça, mas o store
    # é a última barreira antes de gravar um estado inválido.
    LIMITS = {
        "batch_size":                  (1,   256),
        "gradient_accumulation_steps": (1,   128),
        "prefetch_size":               (0,   32),
        "cache_size":                  (0,   512),
    }
    VALID_PRECISION   = {"fp16", "bf16", "fp32"}
    VALID_OFFLOAD     = {"cpu", "nvme", "disable"}
    VALID_SCHEDULING  = {"constant", "cosine", "linear", "warmup_cosine"}

    def __init__(
        self,
        config_path:  str = "config.yaml",
        state_file:   str = "logs/parameter_state.json",
        rollback_depth: int = 5,
    ):
        self._state_file    = state_file
        self._rollback_depth = rollback_depth
        self._history: list[TrainingParameters] = []

        cfg = self._load_config(config_path)
        training = cfg.get("training", {})

        # Tenta carregar estado salvo; se não existir, usa config como base
        saved = self._load_from_disk()
        if saved:
            self._current = saved
            logger.info("Estado de parâmetros restaurado do disco.")
        else:
            self._current = TrainingParameters(
                batch_size=training.get("initial_batch_size", 4),
                gradient_accumulation_steps=training.get("initial_grad_accum", 2),
                precision=training.get("precision", "bf16"),
                offload_device=training.get("offload_device", "cpu"),
                prefetch_size=training.get("prefetch_size", 4),
                cache_size=training.get("cache_size", 64),
                scheduling_strategy=training.get("scheduling_strategy", "cosine"),
            )
            logger.info("Estado de parâmetros inicializado a partir do config.")

        self._persist()

    # ── Leitura ───────────────────────────────────────────────

    @property
    def current(self) -> TrainingParameters:
        return self._current

    def snapshot(self) -> dict:
        return self._current.to_dict()

    # ── Escrita ───────────────────────────────────────────────

    def apply_change(
        self,
        parameter: str,
        change:    str,    # increase | decrease | set
        value:     float,
        iteration: int = 0,
    ) -> tuple[bool, str]:
        """
        Aplica uma mudança a um parâmetro.

        Returns:
            (success, message)
        """
        old_value = getattr(self._current, parameter, None)
        if old_value is None:
            return False, f"Parâmetro desconhecido: '{parameter}'"

        # Calcula novo valor
        new_value = self._compute_new_value(parameter, change, value, old_value)
        if new_value is None:
            return False, f"Não foi possível calcular novo valor para '{parameter}'"

        # Valida limites
        ok, msg = self._validate(parameter, new_value)
        if not ok:
            return False, msg

        # Salva histórico e aplica
        self._push_history()
        setattr(self._current, parameter, new_value)
        self._current.last_modified   = time.time()
        self._current.iteration_origin = iteration
        self._persist()

        logger.info(
            f"Parâmetro atualizado: {parameter}  "
            f"{old_value} → {new_value}  (change={change}, value={value})"
        )
        return True, f"{parameter}: {old_value} → {new_value}"

    def rollback(self) -> bool:
        """Desfaz a última mudança. Retorna True se rollback foi possível."""
        if not self._history:
            logger.warning("Rollback solicitado mas histórico está vazio.")
            return False
        self._current = self._history.pop()
        self._persist()
        logger.info(f"Rollback executado. Estado restaurado: {self._current.to_dict()}")
        return True

    # ── Helpers internos ──────────────────────────────────────

    def _compute_new_value(self, parameter, change, value, old_value):
        try:
            if change == "set":
                new = value
            elif change == "increase":
                new = old_value + value
            elif change == "decrease":
                new = old_value - value
            else:
                return None

            # Parâmetros inteiros
            if parameter in ("batch_size", "gradient_accumulation_steps",
                             "prefetch_size", "cache_size"):
                return int(round(new))
            # Parâmetros string — usa o value diretamente (ex: "bf16")
            if parameter in ("precision", "offload_device", "scheduling_strategy"):
                return str(value)
            return new
        except Exception as e:
            logger.error(f"Erro ao calcular novo valor: {e}")
            return None

    def _validate(self, parameter: str, value) -> tuple[bool, str]:
        if parameter in self.LIMITS:
            lo, hi = self.LIMITS[parameter]
            if not (lo <= value <= hi):
                return False, f"{parameter}={value} fora do intervalo [{lo}, {hi}]"

        if parameter == "precision" and value not in self.VALID_PRECISION:
            return False, f"precision inválida: '{value}'. Válidas: {self.VALID_PRECISION}"

        if parameter == "offload_device" and value not in self.VALID_OFFLOAD:
            return False, f"offload_device inválido: '{value}'. Válidos: {self.VALID_OFFLOAD}"

        if parameter == "scheduling_strategy" and value not in self.VALID_SCHEDULING:
            return False, f"scheduling_strategy inválido: '{value}'"

        return True, "ok"

    def _push_history(self) -> None:
        self._history.append(self._current.copy())
        if len(self._history) > self._rollback_depth:
            self._history.pop(0)

    # ── Persistência ──────────────────────────────────────────

    @staticmethod
    def _load_config(path: str) -> dict:
        with open(path) as f:
            return yaml.safe_load(f)

    def _persist(self) -> None:
        state_dir = os.path.dirname(self._state_file)
        if state_dir:
            os.makedirs(state_dir, exist_ok=True)
        try:
            fd, tmp_path = tempfile.mkstemp(
                prefix=".param_state_",
                suffix=".tmp",
                dir=state_dir or ".",
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(self._current.to_dict(), f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                for attempt in range(5):
                    try:
                        os.replace(tmp_path, self._state_file)
                        break
                    except PermissionError:
                        if attempt == 4:
                            raise
                        time.sleep(0.005)
            except Exception:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                raise
        except Exception as e:
            logger.error(f"Erro ao persistir estado: {e}")

    def _load_from_disk(self) -> Optional[TrainingParameters]:
        if not os.path.exists(self._state_file):
            return None
        try:
            with open(self._state_file) as f:
                data = json.load(f)
            return TrainingParameters(**data)
        except Exception as e:
            logger.warning(f"Não foi possível carregar estado do disco: {e}")
            return None


# ── Execução direta (teste) ───────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    store = ParameterStore(config_path="config.yaml", state_file="logs/test_params.json")
    print(f"Estado inicial: {store.snapshot()}")

    ok, msg = store.apply_change("batch_size", "increase", 1, iteration=1)
    print(f"Aumento batch: {ok} — {msg}")

    ok, msg = store.apply_change("batch_size", "set", 999, iteration=2)
    print(f"Set inválido:  {ok} — {msg}")

    store.rollback()
    print(f"Após rollback: batch_size={store.current.batch_size}")
