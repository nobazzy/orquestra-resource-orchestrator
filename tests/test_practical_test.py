"""Testes do teste prático real Fase 5 (scripts/practical_test.py)."""

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from executor.parameter_store import ParameterStore  # noqa: E402
from scripts import practical_test as pt  # noqa: E402


def test_read_cooperative_params_and_fallbacks(tmp_path):
    state_file = tmp_path / "parameter_state.json"
    assert pt.read_cooperative_params(state_file, (8, 1, "disable"), retries=1) == (8, 1, "disable")

    state_file.write_text("{corrupt", encoding="utf-8")
    assert pt.read_cooperative_params(state_file, (8, 1, "disable"), retries=1) == (8, 1, "disable")

    state_file.write_text(
        json.dumps({"batch_size": 4, "gradient_accumulation_steps": 3, "offload_device": "cpu"}),
        encoding="utf-8",
    )
    assert pt.read_cooperative_params(state_file, (8, 1, "disable"), retries=1) == (4, 3, "cpu")


def test_has_runtime_error_checks_status():
    assert not pt.has_runtime_error({"without_orquestra": {"status": "oom_error"}, "with_orquestra_v4": {"status": "ok"}})
    assert pt.has_runtime_error({"without_orquestra": {"status": "error"}, "with_orquestra_v4": {"status": "ok"}})
    assert pt.has_runtime_error({"without_orquestra": {"status": "ok"}, "with_orquestra_v4": {"status": "error"}})


def test_parameter_store_atomic_persist_concurrent_reads(tmp_path):
    state_file = tmp_path / "parameter_state.json"
    store = ParameterStore(config_path=str(REPO_ROOT / "config.yaml"), state_file=str(state_file))

    errors = []
    stop = threading.Event()

    def reader() -> None:
        while not stop.is_set():
            try:
                batch, ga, off = pt.read_cooperative_params(state_file, (4, 2, "cpu"), retries=2)
                assert batch >= 1 and ga >= 1 and off in {"cpu", "nvme", "disable"}
            except Exception as exc:
                errors.append(exc)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        for i in range(40):
            store.apply_change("batch_size", "increase" if i % 2 == 0 else "decrease", 1, iteration=i + 1)
    finally:
        stop.set()
        t.join(timeout=2)

    assert not errors


def test_practical_mock_live_cooperation_and_audit(tmp_path):
    json_out = tmp_path / "practical_mock.json"
    rc = pt.main(
        [
            "--mock",
            "--steps",
            "14",
            "--orch-interval",
            "0.05",
            "--hot-path-cooldown",
            "0.03",
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    base = report["without_orquestra"]
    orch = report["with_orquestra_v4"]

    assert base["status"] == "ok"
    assert orch["status"] == "ok"
    assert orch["steps_completed"] == 14
    assert orch["orch_errors"] == []
    assert len(orch["audit_events"]) >= 1
    assert orch["final_batch_size"] < 12 or orch["orch_stats"]["applied"] > 0


def test_desktop_snapshot_read_only_observation(monkeypatch):
    class FakeCollector:
        def __init__(self, config_path, collect_processes=True):
            self.calls = 0

        def collect(self):
            self.calls += 1
            return SimpleNamespace(
                vram_used_gb=3.2,
                vram_total_gb=7.96,
                vram_percent=40.2,
                gpu_util=64.0,
                ram_percent=58.0,
                temperature_c=61.0,
                workload_name="gaming",
                workload_confidence=0.75,
                dominant_process={"pid": 1234, "name": "game.exe", "vram_mb": 2100.0},
                processes=[{"pid": 1234, "name": "game.exe", "vram_mb": 2100.0}],
                collector_overhead_ms=9.5,
            )

        def shutdown(self):
            pass

    import monitor.state_collector as sc_mod

    monkeypatch.setattr(sc_mod, "StateCollector", FakeCollector)
    snap = pt.capture_desktop_snapshot(samples=2, interval_s=0.01)
    assert snap["read_only_observation"] is True
    assert snap["external_process_control"] is False
    assert snap["latest"]["workload"] == "gaming"
    assert snap["latest"]["dominant_process"]["name"] == "game.exe"
