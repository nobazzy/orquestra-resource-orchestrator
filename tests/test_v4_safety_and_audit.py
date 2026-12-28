import ast
import json
import sqlite3
from pathlib import Path

from brain.decision_parser import ParsedAction, clamp_actions
from brain.llm_client import BaseLLMClient, LLMResponse
from brain.v3.llm_supervisor import LLMSupervisor, SupervisorContext
from history.decision_log import DecisionResult
from loop_v4 import OrchestratorV4


class StubLLMClient(BaseLLMClient):
    def __init__(self, responses):
        super().__init__(model="stub", max_tokens=200, temperature=0.0)
        self.responses = list(responses)
        self.calls = 0

    def call(self, system_prompt: str, user_message: str) -> LLMResponse:
        self.calls += 1
        raw = self.responses.pop(0) if self.responses else "{}"
        return LLMResponse(
            raw_text=raw,
            provider="stub",
            model="stub",
            input_tokens=10,
            output_tokens=10,
            latency_ms=1.0,
        )


def make_v4(tmp_path: Path, dry_run: bool = False, llm_client=None, monkeypatch=None) -> OrchestratorV4:
    cfg = Path(__file__).resolve().parent.parent / "config.yaml"
    if monkeypatch is not None:
        monkeypatch.chdir(tmp_path)
    return OrchestratorV4(
        config_path=str(cfg),
        dry_run=dry_run,
        session_file=str(tmp_path / "session.json"),
        metrics_file=str(tmp_path / "metrics.prom"),
        traces_dir=str(tmp_path / "traces"),
        history_file=str(tmp_path / "decision_history.json"),
        db_file=str(tmp_path / "decision_history.db"),
        state_file=str(tmp_path / "parameter_state.json"),
        policy_file=str(tmp_path / "policy_memory.json"),
        timeline_file=str(tmp_path / "timeline.json"),
        llm_client=llm_client,
    )


def test_loop_v4_has_zero_direct_parameter_store_apply_calls():
    src = Path(__file__).resolve().parent.parent / "loop_v4.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    direct_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "apply_change"
    ]
    assert direct_calls == [], f"loop_v4 bypass encontrado nas linhas: {direct_calls}"


def test_v4_routes_every_mutation_through_safety_guard_and_audit(tmp_path: Path, monkeypatch):
    orch = make_v4(tmp_path, dry_run=True, monkeypatch=monkeypatch)

    guard_calls = 0
    store_calls = 0
    orig_validate = orch._guard.validate
    orig_apply_change = orch._store.apply_change

    def spy_validate(*args, **kwargs):
        nonlocal guard_calls
        guard_calls += 1
        return orig_validate(*args, **kwargs)

    def spy_apply_change(*args, **kwargs):
        nonlocal store_calls
        store_calls += 1
        return orig_apply_change(*args, **kwargs)

    monkeypatch.setattr(orch._guard, "validate", spy_validate)
    monkeypatch.setattr(orch._store, "apply_change", spy_apply_change)

    states = [
        {"vram_percent": 96.0, "ram_percent": 50.0, "gpu_util": 80.0, "temperature_c": 70.0},
        {"vram_percent": 75.0, "ram_percent": 50.0, "gpu_util": 60.0, "temperature_c": 88.0},
    ]
    orch.run_simulated(states, print_output=False)

    assert guard_calls >= 2
    assert store_calls > 0
    assert store_calls <= guard_calls * 3  # emergency pode ter batch+grad_accum no mesmo lote validado

    audit = orch._log.get_audit_events()
    assert len(audit) == guard_calls
    assert all(e["dry_run"] is True for e in audit)
    assert any(e["source"] == "emergency" for e in audit)
    orch._collector.shutdown()


def test_v4_blocks_dangerous_actions_and_records_audit(tmp_path: Path, monkeypatch):
    orch = make_v4(tmp_path, dry_run=False, monkeypatch=monkeypatch)
    initial_batch = orch._store.current.batch_size

    # 1) R1: VRAM > 90% bloqueia aumento de batch_size
    res_vram = orch._apply_guarded_actions(
        raw_actions=[{"parameter": "batch_size", "change": "increase", "value": 2, "confidence": 0.9, "reason": "unsafe"}],
        payload={"vram_percent": 94.0, "ram_percent": 50.0, "gpu_util": 70.0},
        workload="inference",
        iteration=1,
        source="llm_supervisor",
        strategy="unsafe increase",
        risk_level="high",
    )
    assert res_vram.success is False
    assert res_vram.applied == []
    assert orch._store.current.batch_size == initial_batch

    # 2) R3: RAM crítica > 92% bloqueia qualquer ação
    res_ram = orch._apply_guarded_actions(
        raw_actions=[{"parameter": "batch_size", "change": "decrease", "value": 1, "confidence": 0.95, "reason": "ram"}],
        payload={"vram_percent": 60.0, "ram_percent": 95.0, "gpu_util": 70.0},
        workload="inference",
        iteration=2,
        source="emergency",
        strategy="ram critical",
        risk_level="high",
    )
    assert res_ram.success is False
    assert orch._store.current.batch_size == initial_batch

    audit = orch._log.get_audit_events()
    assert len(audit) == 2
    assert all(a["guard_allowed"] is False for a in audit)
    orch._collector.shutdown()


def test_v4_anti_oscillation_blocks_ping_pong(tmp_path: Path, monkeypatch):
    orch = make_v4(tmp_path, dry_run=False, monkeypatch=monkeypatch)
    safe_state = {"vram_percent": 70.0, "ram_percent": 50.0, "gpu_util": 70.0}

    r1 = orch._apply_guarded_actions(
        [{"parameter": "batch_size", "change": "increase", "value": 2, "confidence": 0.9, "reason": "step1"}],
        payload=safe_state, workload="gaming", iteration=1, source="hot_path", strategy="up",
    )
    r2 = orch._apply_guarded_actions(
        [{"parameter": "batch_size", "change": "decrease", "value": 1, "confidence": 0.9, "reason": "step2"}],
        payload=safe_state, workload="gaming", iteration=2, source="hot_path", strategy="down",
    )
    batch_before_third = orch._store.current.batch_size
    r3 = orch._apply_guarded_actions(
        [{"parameter": "batch_size", "change": "increase", "value": 1, "confidence": 0.9, "reason": "pingpong"}],
        payload=safe_state, workload="gaming", iteration=3, source="hot_path", strategy="up_again",
    )

    assert len(r1.applied) == 1
    assert len(r2.applied) >= 1
    assert r3.success is False
    assert any("R4:" in s for s in r3.skipped)
    assert orch._store.current.batch_size == batch_before_third
    orch._collector.shutdown()


def test_llm_clamps_and_deterministic_first_precedence(tmp_path: Path, monkeypatch):
    # 1) Teste direto de clamp_actions
    raw_actions = [
        ParsedAction("batch_size", "increase", 500.0, 4.2, "too big"),
        ParsedAction("hack_param", "set", 1.0, 0.9, "unknown"),
        ParsedAction("gradient_accumulation_steps", "increase", 20.0, -1.0, "also big"),
        ParsedAction("cache_size", "increase", 32.0, 0.8, "extra action"),
    ]
    clamped, warnings = clamp_actions(raw_actions, max_actions=2)
    assert len(clamped) == 1  # max_actions=2 corta após índice 1 (hack_param descartado)
    assert clamped[0].parameter == "batch_size"
    assert clamped[0].value == 4.0
    assert clamped[0].confidence == 1.0
    assert any("CLAMP:" in w for w in warnings)

    # 2) LLMSupervisor aplica DecisionParser + clamps no JSON do LLM
    extreme_json = json.dumps(
        {
            "strategic_assessment": "test",
            "root_cause": "test",
            "actions": [
                {"parameter": "batch_size", "change": "increase", "value": 100, "confidence": 2.0, "reason": "extreme"},
                {"parameter": "offload_device", "change": "set", "value": "invalid_dev", "confidence": 0.9, "reason": "bad"},
            ],
            "policy_recommendation": "none",
            "strategy": "extreme boost",
            "risk_level": "low",
            "expected_impact": "performance",
            "review_in_cycles": 5,
            "should_apply": True,
        }
    )
    stub = StubLLMClient([extreme_json])
    supervisor = LLMSupervisor(stub, min_cycles_between_calls=1)
    ctx = SupervisorContext(
        current_state={"vram_percent": 65.0, "ram_percent": 50.0, "gpu_util": 55.0},
        prediction_features={},
        recent_decisions=[],
        policy_stats={},
        hot_path_actions=[],
        cycles_out_of_target=0,
        workload_signature={"name": "inference"},
    )
    resp = supervisor.consult(ctx, current_cycle=1)
    assert resp is not None
    assert len(resp.actions) == 1
    assert resp.actions[0]["value"] == 4.0
    assert resp.actions[0]["confidence"] == 1.0

    # 3) No v4 _run_cycle, se camada determinística (HotPath) já agiu, LLM NÃO é consultado
    stub2 = StubLLMClient([extreme_json])
    orch = make_v4(tmp_path, dry_run=True, llm_client=stub2, monkeypatch=monkeypatch)
    orch._supervisor._min_cycles = 1
    orch._collector.inject_telemetry(
        {"vram_percent": 96.0, "ram_percent": 50.0, "gpu_util": 80.0, "temperature_c": 70.0}
    )
    orch._run_cycle()
    assert stub2.calls == 0
    assert orch.stats.emergencies == 1
    orch._collector.shutdown()


def test_v4_forced_runtime_failure_triggers_rollback_and_audit(tmp_path: Path, monkeypatch):
    orch = make_v4(tmp_path, dry_run=False, monkeypatch=monkeypatch)
    initial_batch = orch._store.current.batch_size

    monkeypatch.setattr(
        orch._applier,
        "_apply_to_runtime",
        lambda param, params: (False, "falha forçada de runtime"),
    )

    res = orch._apply_guarded_actions(
        raw_actions=[{"parameter": "batch_size", "change": "increase", "value": 2, "confidence": 0.9, "reason": "test"}],
        payload={"vram_percent": 70.0, "ram_percent": 50.0, "gpu_util": 60.0},
        workload="inference",
        iteration=1,
        source="policy_engine",
        strategy="forced failure test",
    )

    assert res.success is False
    assert res.rolled_back == 1
    assert any("rollback executado" in e for e in res.errors)
    assert orch._store.current.batch_size == initial_batch
    assert orch.stats.total_errors == 1
    assert orch._log.last().result == DecisionResult.WORSE

    conn = sqlite3.connect(tmp_path / "decision_history.db")
    try:
        row = conn.execute("SELECT source, dry_run, guard_allowed, rolled_back FROM audit_events").fetchone()
        assert row == ("policy_engine", 0, 1, 1)
    finally:
        conn.close()
    orch._collector.shutdown()


def test_v4_dry_run_never_touches_runtime_and_writes_audit_trail(tmp_path: Path, monkeypatch):
    orch = make_v4(tmp_path, dry_run=True, monkeypatch=monkeypatch)

    runtime_calls = 0

    def spy_runtime(*args, **kwargs):
        nonlocal runtime_calls
        runtime_calls += 1
        return True, "ok"

    monkeypatch.setattr(orch._applier, "_apply_to_runtime", spy_runtime)

    res = orch._apply_guarded_actions(
        raw_actions=[{"parameter": "batch_size", "change": "increase", "value": 1, "confidence": 0.9, "reason": "dry"}],
        payload={"vram_percent": 70.0, "ram_percent": 50.0, "gpu_util": 60.0},
        workload="inference",
        iteration=1,
        source="policy_engine",
        strategy="dry run audit",
    )

    assert res.success is True
    assert runtime_calls == 0
    assert any("[DRY-RUN]" in a for a in res.applied)

    conn = sqlite3.connect(tmp_path / "decision_history.db")
    try:
        events = conn.execute("SELECT source, dry_run, guard_allowed, applied_json FROM audit_events").fetchall()
        assert len(events) == 1
        assert events[0][0] == "policy_engine"
        assert events[0][1] == 1
        assert events[0][2] == 1
        assert "[DRY-RUN]" in events[0][3]
    finally:
        conn.close()
    orch._collector.shutdown()
