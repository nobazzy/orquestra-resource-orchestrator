"""Testes da prova extrema simultânea Fase 6 (scripts/extreme_proof.py)."""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import extreme_proof as ep  # noqa: E402


def test_evaluate_convincing_criterion_strict_checks():
    base_fail = {
        "all_completed": False,
        "oom_or_stall_runs": 2,
        "error_runs": 0,
        "mean_p95_step_ms": 5000.0,
        "mean_ms_per_sample": 800.0,
        "mean_final_worker_vram_mb": 1680.0,
    }
    orch_good = {
        "all_completed": True,
        "oom_or_stall_runs": 0,
        "error_runs": 0,
        "mean_effective_batch": 5.5,
        "mean_p95_step_ms": 400.0,
        "mean_ms_per_sample": 75.0,
        "mean_final_worker_vram_mb": 560.0,
    }
    verdict_ok = ep.evaluate_convincing_criterion(base_fail, orch_good, initial_effective_batch=6)
    assert verdict_ok["convinced"] is True
    assert all(verdict_ok["checks"].values())

    # Trabalho inflado (> initial_effective_batch=6) não convence
    orch_inflated = {**orch_good, "mean_effective_batch": 8.0}
    verdict_inf = ep.evaluate_convincing_criterion(base_fail, orch_inflated, initial_effective_batch=6)
    assert verdict_inf["convinced"] is False
    assert verdict_inf["checks"]["no_work_inflation"] is False

    # Baseline completo e ganho < 2x não convence
    base_ok = {
        "all_completed": True,
        "oom_or_stall_runs": 0,
        "error_runs": 0,
        "mean_p95_step_ms": 500.0,
        "mean_ms_per_sample": 90.0,
        "mean_final_worker_vram_mb": 1680.0,
    }
    verdict_marginal = ep.evaluate_convincing_criterion(base_ok, orch_good, initial_effective_batch=6)
    assert verdict_marginal["convinced"] is False
    assert verdict_marginal["checks"]["baseline_failed_or_degraded_2x"] is False


def test_extreme_proof_mock_alternating_runs_and_no_inflation(tmp_path):
    out = tmp_path / "extreme_mock.json"
    rc = ep.main(
        [
            "--mock",
            "--repetitions",
            "3",
            "--steps",
            "6",
            "--orch-interval",
            "0.04",
            "--hot-path-cooldown",
            "0.02",
            "--cooldown",
            "0.0",
            "--json-out",
            str(out),
        ]
    )
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["environment"]["schedule"] == [
        "without_orquestra",
        "with_orquestra_v4",
        "with_orquestra_v4",
        "without_orquestra",
        "without_orquestra",
        "with_orquestra_v4",
    ]
    agg_o = report["aggregate"]["with_orquestra_v4"]
    assert agg_o["runs"] == 3
    assert agg_o["all_completed"] is True
    assert agg_o["mean_effective_batch"] <= 6.0
    assert agg_o["total_orch_errors"] == 0
    assert agg_o["mean_audit_events"] >= 1.0


def test_extreme_proof_fails_when_required_game_absent():
    rc = ep.main(["--game-process", "nonexistent_game_process_999.exe"])
    assert rc == 1
