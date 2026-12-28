"""
history/decision_log.py
───────────────────────
Persiste o histórico de decisões do orquestrador em JSON.
Mantém os últimos N registros em memória para envio ao LLM
e grava tudo em disco para auditoria.
"""

import json
import logging
import os
import time
from dataclasses import dataclass, asdict, field
from typing import List, Optional
from enum import Enum

logger = logging.getLogger(__name__)


class DecisionResult(str, Enum):
    IMPROVED = "improved"
    WORSE    = "worse"
    NEUTRAL  = "neutral"
    PENDING  = "pending"    # decisão tomada, feedback ainda não chegou


@dataclass
class ActionRecord:
    parameter: str
    change: str              # increase | decrease | set
    value: float
    confidence: float
    reason: str


@dataclass
class DecisionRecord:
    # Identificação
    iteration: int
    timestamp: float

    # Estado que gerou a decisão
    state_snapshot: dict

    # O que o LLM decidiu
    actions: List[ActionRecord]
    strategy: str
    risk_level: str
    expected_impact: str
    should_apply: bool

    # Feedback posterior (atualizado pelo executor)
    result: DecisionResult = DecisionResult.PENDING
    result_notes: Optional[str] = None
    result_timestamp: Optional[float] = None

    def to_llm_history_entry(self) -> dict:
        """
        Formato compacto enviado ao LLM no próximo ciclo.
        Não inclui snapshot completo para economizar tokens.
        """
        return {
            "actions": [
                f"{a.change} {a.parameter} → {a.value}"
                for a in self.actions
            ],
            "result": self.result.value,
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d["result"] = self.result.value
        return d


class DecisionLog:
    """
    Gerencia o histórico de decisões do orquestrador.

    - Mantém os últimos `history_depth` registros em memória
    - Persiste tudo em arquivo JSON para auditoria
    - Fornece histórico formatado para o LLM
    """

    def __init__(
        self,
        history_file: str = "logs/decision_history.json",
        history_depth: int = 5,
        db_file: Optional[str] = "logs/decision_history.db",
    ):
        self._history_file  = history_file
        self._history_depth = history_depth
        self._db_file       = db_file
        self._records: List[DecisionRecord] = []
        self._iteration = 0
        self._ensure_log_dir()
        self._init_sqlite()
        self._load_existing()

    # ── Setup ────────────────────────────────────────────────────

    def _ensure_log_dir(self) -> None:
        os.makedirs(os.path.dirname(self._history_file), exist_ok=True)
        if self._db_file:
            os.makedirs(os.path.dirname(self._db_file), exist_ok=True)

    def _init_sqlite(self) -> None:
        if not self._db_file:
            return
        try:
            import sqlite3
            conn = sqlite3.connect(self._db_file)
            try:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS decisions (
                        iteration INTEGER PRIMARY KEY,
                        timestamp REAL,
                        strategy TEXT,
                        risk_level TEXT,
                        should_apply INTEGER,
                        result TEXT,
                        payload_json TEXT
                    )
                """)
                conn.commit()
            finally:
                conn.close()
            logger.info(f"SQLite iniciado: {self._db_file}")
        except Exception as e:
            logger.warning(f"Não foi possível inicializar SQLite: {e}")

    def _load_existing(self) -> None:
        """Carrega histórico existente ao reiniciar o orquestrador."""
        if not os.path.exists(self._history_file):
            return
        try:
            with open(self._history_file, "r") as f:
                data = json.load(f)
            # Restaura apenas os últimos N registros em memória
            recent = data[-self._history_depth:] if len(data) > self._history_depth else data
            for entry in recent:
                actions = [ActionRecord(**a) for a in entry.get("actions_raw", [])]
                record = DecisionRecord(
                    iteration=entry["iteration"],
                    timestamp=entry["timestamp"],
                    state_snapshot=entry["state_snapshot"],
                    actions=actions,
                    strategy=entry["strategy"],
                    risk_level=entry["risk_level"],
                    expected_impact=entry["expected_impact"],
                    should_apply=entry["should_apply"],
                    result=DecisionResult(entry["result"]),
                    result_notes=entry.get("result_notes"),
                    result_timestamp=entry.get("result_timestamp"),
                )
                self._records.append(record)
            if self._records:
                self._iteration = max(r.iteration for r in self._records)
            logger.info(f"Histórico carregado: {len(self._records)} registros (iter máx: {self._iteration})")
        except Exception as e:
            logger.warning(f"Não foi possível carregar histórico: {e}")

    # ── Escrita ──────────────────────────────────────────────────

    def record(
        self,
        state_snapshot: dict,
        llm_response: dict,
    ) -> DecisionRecord:
        """
        Registra uma nova decisão do LLM.
        Retorna o DecisionRecord criado.
        """
        self._iteration += 1

        actions = [
            ActionRecord(
                parameter=a["parameter"],
                change=a["change"],
                value=a["value"],
                confidence=a["confidence"],
                reason=a["reason"],
            )
            for a in llm_response.get("actions", [])
        ]

        record = DecisionRecord(
            iteration=self._iteration,
            timestamp=time.time(),
            state_snapshot=state_snapshot,
            actions=actions,
            strategy=llm_response.get("strategy", ""),
            risk_level=llm_response.get("risk_level", "unknown"),
            expected_impact=llm_response.get("expected_impact", "unknown"),
            should_apply=llm_response.get("should_apply", False),
            result=DecisionResult.PENDING,
        )

        self._records.append(record)
        # Mantém apenas os últimos N em memória
        if len(self._records) > self._history_depth * 2:
            self._records = self._records[-self._history_depth * 2:]

        self._persist(record)
        logger.info(
            f"[iter {self._iteration}] Decisão registrada: "
            f"{len(actions)} ações | risk={record.risk_level} | apply={record.should_apply}"
        )
        return record

    def update_result(
        self,
        record: DecisionRecord,
        result: DecisionResult,
        notes: Optional[str] = None,
    ) -> None:
        """
        Atualiza o resultado de uma decisão após observar o impacto.
        Chamado pelo loop principal após N iterações de observação.
        """
        record.result = result
        record.result_notes = notes
        record.result_timestamp = time.time()
        self._persist_all()
        logger.info(f"[iter {record.iteration}] Resultado atualizado: {result.value}")

    # ── Leitura ──────────────────────────────────────────────────

    def get_llm_history(self, n: Optional[int] = None) -> list:
        """
        Retorna histórico formatado para enviar ao LLM.
        Exclui registros PENDING sem feedback.
        """
        depth = n or self._history_depth
        recent = self._records[-depth:]
        return [r.to_llm_history_entry() for r in recent]

    def last(self) -> Optional[DecisionRecord]:
        """Retorna a decisão mais recente."""
        return self._records[-1] if self._records else None

    def count(self) -> int:
        return self._iteration

    # ── Persistência ─────────────────────────────────────────────

    def _persist(self, record: DecisionRecord) -> None:
        """Appenda um registro ao arquivo JSON e SQLite."""
        all_records = self._load_all_from_disk()
        entry = record.to_dict()
        # Salva actions também no formato raw para reconstrução
        entry["actions_raw"] = [asdict(a) for a in record.actions]
        all_records.append(entry)
        self._write_disk(all_records)
        self._persist_sqlite(record)

    def _persist_sqlite(self, record: DecisionRecord) -> None:
        if not self._db_file:
            return
        try:
            import sqlite3
            conn = sqlite3.connect(self._db_file)
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO decisions
                    (iteration, timestamp, strategy, risk_level, should_apply, result, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.iteration,
                        record.timestamp,
                        record.strategy,
                        record.risk_level,
                        1 if record.should_apply else 0,
                        record.result.value,
                        json.dumps(record.to_dict(), default=str),
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception as e:
            logger.error(f"Erro ao salvar no SQLite: {e}")

    def _persist_all(self) -> None:
        """Reescreve o arquivo completo (usado ao atualizar resultados)."""
        all_records = self._load_all_from_disk()
        # Atualiza os registros modificados
        for record in self._records:
            for i, entry in enumerate(all_records):
                if entry["iteration"] == record.iteration:
                    updated = record.to_dict()
                    updated["actions_raw"] = [asdict(a) for a in record.actions]
                    all_records[i] = updated
                    break
            self._persist_sqlite(record)
        self._write_disk(all_records)

    def _load_all_from_disk(self) -> list:
        if not os.path.exists(self._history_file):
            return []
        try:
            with open(self._history_file, "r") as f:
                return json.load(f)
        except Exception:
            return []

    def _write_disk(self, records: list) -> None:
        try:
            with open(self._history_file, "w") as f:
                json.dump(records, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Erro ao salvar histórico: {e}")


# ── Execução direta (teste) ───────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    log = DecisionLog(history_file="logs/test_history.json", history_depth=5)

    # Simula uma decisão do LLM
    fake_state = {"vram_percent": 92, "ram_percent": 65, "gpu_util": 55}
    fake_response = {
        "actions": [
            {"parameter": "batch_size", "change": "decrease", "value": 1,
             "confidence": 0.9, "reason": "VRAM acima de 90%"},
            {"parameter": "gradient_accumulation_steps", "change": "increase",
             "value": 1, "confidence": 0.8, "reason": "compensar throughput"},
        ],
        "strategy": "reduzir pressão de VRAM mantendo eficiência",
        "risk_level": "low",
        "expected_impact": "balanced",
        "should_apply": True,
    }

    record = log.record(fake_state, fake_response)
    print(f"\nRegistrado: iter {record.iteration}")

    # Simula feedback após observação
    log.update_result(record, DecisionResult.IMPROVED, notes="VRAM caiu para 82%")

    print("\n── Histórico para LLM ───────────────────────")
    import json as _json
    print(_json.dumps(log.get_llm_history(), indent=2))
    print(f"\nTotal de iterações: {log.count()}")
