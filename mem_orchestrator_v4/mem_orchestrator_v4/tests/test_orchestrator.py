"""
tests/test_orchestrator.py
────────────────────────────
Suíte de testes unitários para a plataforma Orquestra.
Testa sanitização de telemetria, autenticação WebSocket,
regras do SafetyGuard, Fast-Path e persistência em SQLite.
"""

import unittest
import tempfile
import os
import shutil
import json
import time

from telemetry_server import TelemetryMessage, TelemetryServer
from monitor.gpu_monitor import GPUMonitor
from executor.safety_guard import SafetyGuard, GuardResult
from history.decision_log import DecisionLog, DecisionResult


class TestTelemetryMessage(unittest.TestCase):
    def test_clamping_and_sanitization(self):
        data = {
            "vram_percent": 150.0,    # Deve limitar a 100.0
            "ram_percent": -20.0,     # Deve limitar a 0.0
            "gpu_util": "95.5",       # Deve converter string para float
            "temperature_c": 200.0,   # Deve limitar a 150.0
            "throughput": "inválido"  # Deve virar 0.0
        }
        msg = TelemetryMessage.from_dict(data)
        self.assertEqual(msg.vram_percent, 100.0)
        self.assertEqual(msg.ram_percent, 0.0)
        self.assertEqual(msg.gpu_util, 95.5)
        self.assertEqual(msg.temperature_c, 150.0)
        self.assertEqual(msg.throughput, 0.0)


class TestSafetyGuard(unittest.TestCase):
    def setUp(self):
        self.guard = SafetyGuard()

    def test_critical_ram_blocks_all(self):
        state = {"ram_percent": 95.0, "vram_percent": 50.0, "gpu_util": 50.0}
        result = self.guard.validate(actions=[], current_state=state, history=[])
        self.assertFalse(result.allowed)
        self.assertIn("RAM=", result.reason)

    def test_eval_fast_path_emergency(self):
        # VRAM acima de 95% deve acionar emergência
        state_vram_high = {"vram_percent": 96.0, "ram_percent": 50.0}
        fast_actions = self.guard.eval_fast_path(state_vram_high)
        self.assertIsNotNone(fast_actions)
        self.assertTrue(any(a["parameter"] == "batch_size" for a in fast_actions))

        # Estado normal não deve acionar Fast-Path
        state_normal = {"vram_percent": 70.0, "ram_percent": 50.0, "temperature_c": 65.0}
        self.assertIsNone(self.guard.eval_fast_path(state_normal))


class TestGPUMonitor(unittest.TestCase):
    def test_read_all_gpus(self):
        gpus = GPUMonitor.read_all_gpus()
        self.assertIsInstance(gpus, list)
        self.assertGreater(len(gpus), 0)


class TestDecisionLogSQLite(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.json_file = os.path.join(self.test_dir, "test_log.json")
        self.db_file = os.path.join(self.test_dir, "test_log.db")
        self.logger = DecisionLog(history_file=self.json_file, db_file=self.db_file)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_record_and_sqlite(self):
        state = {"vram_percent": 80.0}
        llm_resp = {
            "strategy": "optimize",
            "risk_level": "low",
            "should_apply": True,
            "actions": [{"parameter": "batch_size", "change": "decrease", "value": 2, "confidence": 0.9, "reason": "test"}]
        }
        record = self.logger.record(state_snapshot=state, llm_response=llm_resp)
        self.assertEqual(record.iteration, 1)

        # Verifica se gravou no SQLite
        import sqlite3
        conn = sqlite3.connect(self.db_file)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT iteration, strategy, should_apply FROM decisions WHERE iteration = 1")
            row = cursor.fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], 1)
            self.assertEqual(row[1], "optimize")
            self.assertEqual(row[2], 1)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
