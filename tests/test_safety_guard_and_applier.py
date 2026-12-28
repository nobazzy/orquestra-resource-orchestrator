from dataclasses import dataclass, field
from pathlib import Path

from executor.applier import Applier
from executor.parameter_store import ParameterStore
from executor.safety_guard import SafetyGuard


@dataclass
class FakeAction:
    parameter: str
    change: str
    value: float
    confidence: float = 0.9
    reason: str = "test"


@dataclass
class FakeDecision:
    actions: list
    strategy: str = "test"
    risk_level: str = "low"
    expected_impact: str = "balanced"
    should_apply: bool = True
    warnings: list = field(default_factory=list)


def make_store(tmp_path: Path) -> ParameterStore:
    cfg = Path(__file__).resolve().parent.parent / "config.yaml"
    return ParameterStore(config_path=str(cfg), state_file=str(tmp_path / "parameter_state.json"))


def test_safety_guard_hard_rules_and_warnings():
    guard = SafetyGuard()
    safe_state = {"vram_percent": 70.0, "ram_percent": 50.0, "gpu_util": 75.0}

    assert guard.validate([FakeAction("batch_size", "increase", 1)], {"vram_percent": 93.0, "ram_percent": 50.0, "gpu_util": 70.0}, []).allowed is False
    assert guard.validate([FakeAction("batch_size", "increase", 1)], {"vram_percent": 60.0, "ram_percent": 88.0, "gpu_util": 70.0}, []).allowed is False
    assert guard.validate([FakeAction("batch_size", "decrease", 1)], {"vram_percent": 60.0, "ram_percent": 95.0, "gpu_util": 70.0}, []).allowed is False
    assert guard.validate([FakeAction("batch_size", "decrease", 0)], safe_state, []).allowed is False

    harmful_history = [{"result": "worse", "actions": ["decrease batch_size → 1"]}]
    assert guard.validate([FakeAction("batch_size", "decrease", 1)], safe_state, harmful_history).allowed is False

    warn_res = guard.validate(
        [FakeAction("batch_size", "increase", 1, confidence=0.3)],
        {"vram_percent": 70.0, "ram_percent": 50.0, "gpu_util": 94.0},
        [],
    )
    assert warn_res.allowed is True
    assert len(warn_res.warnings) == 2


def test_safety_guard_detects_oscillation():
    guard = SafetyGuard(oscillation_window=3)
    state = {"vram_percent": 70.0, "ram_percent": 50.0, "gpu_util": 70.0}
    guard.record_applied("batch_size", "increase")
    guard.record_applied("batch_size", "decrease")
    res = guard.validate([FakeAction("batch_size", "increase", 1)], state, [])
    assert res.allowed is False
    assert any("R4:" in b for b in res.blocked)


def test_safety_guard_eval_fast_path():
    guard = SafetyGuard()
    assert guard.eval_fast_path({"vram_percent": 70.0, "ram_percent": 50.0, "temperature_c": 65.0}) is None
    vram_emerg = guard.eval_fast_path({"vram_percent": 96.0, "ram_percent": 50.0})
    assert vram_emerg is not None and len(vram_emerg) == 2
    temp_emerg = guard.eval_fast_path({"vram_percent": 70.0, "ram_percent": 50.0, "temperature_c": 87.0})
    assert temp_emerg is not None and "Temperatura" in temp_emerg[0]["reason"]


def test_applier_dry_run_skip_and_apply(tmp_path: Path):
    store = make_store(tmp_path)
    initial_batch = store.current.batch_size
    applier = Applier(store=store, guard=SafetyGuard(), dry_run=True)

    skipped = applier.apply(FakeDecision(actions=[], should_apply=False), {"vram_percent": 70, "ram_percent": 50, "gpu_util": 60}, [], 1)
    assert skipped.success is True
    assert skipped.skipped
    assert store.current.batch_size == initial_batch

    blocked = applier.apply(
        FakeDecision(actions=[FakeAction("batch_size", "increase", 2)], should_apply=True),
        {"vram_percent": 95, "ram_percent": 50, "gpu_util": 60},
        [],
        2,
    )
    assert blocked.success is False
    assert blocked.skipped
    assert store.current.batch_size == initial_batch

    applied = applier.apply(
        FakeDecision(actions=[FakeAction("batch_size", "increase", 2)], should_apply=True),
        {"vram_percent": 70, "ram_percent": 50, "gpu_util": 60},
        [],
        3,
    )
    assert applied.success is True
    assert store.current.batch_size == initial_batch + 2
    assert any("[DRY-RUN]" in item for item in applied.applied)


def test_applier_rolls_back_store_on_runtime_failure(tmp_path: Path, monkeypatch):
    store = make_store(tmp_path)
    initial_batch = store.current.batch_size
    applier = Applier(store=store, guard=SafetyGuard(), dry_run=False)

    monkeypatch.setattr(applier, "_apply_to_runtime", lambda param, params: (False, "forced runtime failure"))

    result = applier.apply(
        FakeDecision(actions=[FakeAction("batch_size", "increase", 4)], should_apply=True),
        {"vram_percent": 70, "ram_percent": 50, "gpu_util": 60},
        [],
        1,
    )
    assert result.success is False
    assert any("rollback executado" in err for err in result.errors)
    assert store.current.batch_size == initial_batch


def test_parameter_store_validates_bounds(tmp_path: Path):
    store = make_store(tmp_path)
    ok, _ = store.apply_change("batch_size", "set", 999, iteration=1)
    assert ok is False
    ok_prec, _ = store.apply_change("precision", "set", "int4", iteration=2)
    assert ok_prec is False


def test_effective_batch_guard_caps_grad_accum_and_clamps_batch_min():
    from brain.decision_parser import ParsedAction
    from executor.effective_batch_guard import EffectiveBatchGuard

    guard = EffectiveBatchGuard(
        config={
            "training": {
                "initial_batch_size": 12,
                "initial_grad_accum": 1,
                "effective_batch_max": 12,
                "grad_accum_max": 6,
            }
        }
    )

    # 1) Não infla grad_accum além do teto efetivo (12) nem duplica no mesmo ciclo
    acts, skips = guard.normalize_actions(
        current_batch=12,
        current_grad=1,
        actions=[
            ParsedAction("batch_size", "decrease", 2, 0.9, "vram"),
            ParsedAction("gradient_accumulation_steps", "increase", 2, 0.85, "compensate"),
        ],
        workload="unknown",
    )
    assert any("no teto" in s for s in skips)
    # batch projeta para 10 → max_allowed_ga = 12 // 10 = 1 (grad_accum 1 já está no teto)
    assert [(a.parameter, a.change, a.value) for a in acts] == [("batch_size", "decrease", 2)]

    # 2) Quando batch vai para 6, permite subir grad_accum para 2 (6*2 = 12 <= 12)
    acts2, skips2 = guard.normalize_actions(
        current_batch=10,
        current_grad=1,
        actions=[
            ParsedAction("batch_size", "decrease", 4, 0.9, "vram"),
            ParsedAction("gradient_accumulation_steps", "increase", 4, 0.85, "compensate"),
        ],
        workload="unknown",
    )
    assert [(a.parameter, a.change, a.value) for a in acts2] == [
        ("batch_size", "decrease", 4),
        ("gradient_accumulation_steps", "increase", 1),
    ]
    assert not skips2

    # 3) Clampa redução de batch para nunca gerar batch_size=0 e ignora quando já em 1
    acts3, skips3 = guard.normalize_actions(
        current_batch=2,
        current_grad=6,
        actions=[ParsedAction("batch_size", "decrease", 3, 0.9, "vram")],
        workload="unknown",
    )
    assert [(a.parameter, a.change, a.value) for a in acts3] == [("batch_size", "decrease", 1)]
    assert not skips3

    acts4, skips4 = guard.normalize_actions(
        current_batch=1,
        current_grad=6,
        actions=[ParsedAction("batch_size", "decrease", 1, 0.9, "vram")],
        workload="unknown",
    )
    assert acts4 == []
    assert any("mínimo" in s for s in skips4)
