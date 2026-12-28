"""Testes do benchmark reproduzível Fase 4 (scripts/benchmark_vram.py)."""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import benchmark_vram as bv  # noqa: E402


def test_percentile_linear_and_edges():
    assert bv.percentile([], 95) == 0.0
    assert bv.percentile([42.0], 95) == 42.0
    assert bv.percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    assert pytest.approx(bv.percentile([10.0, 20.0, 30.0, 40.0], 95), rel=1e-4) == 38.5


def test_summarize_run_and_comparison_deltas():
    spec = bv.ScenarioSpec(name="unit_spec", description="test", steps=4, initial_batch=8)
    base_steps = [
        bv.StepRecord(1, 8, 1, 8, 8, 100.0, 0.0, True, False, 1000, 1100, 1000, 4000, 50.0, 60.0),
        bv.StepRecord(2, 8, 1, 8, 0, 20.0, 0.0, False, True, 1000, 1100, 1200, 7900, 97.0, 62.0),
    ]
    orch_steps = [
        bv.StepRecord(1, 8, 1, 8, 8, 105.0, 4.0, True, False, 1000, 1100, 1000, 4000, 50.0, 60.0),
        bv.StepRecord(2, 4, 2, 8, 8, 95.0, 5.0, True, False, 600, 700, 800, 5200, 63.0, 61.0),
    ]

    baseline = bv.summarize_run(
        spec, "without_orquestra", base_steps, 0.12, 7900.0, 97.0, 62.0, 0, 0, 0.0, 0, "OOM"
    )
    orchestrated = bv.summarize_run(
        spec, "with_orquestra_v4", orch_steps, 0.21, 5200.0, 63.0, 61.0, 2, 0, 3.5, 2, None
    )

    assert baseline.status == "oom_error"
    assert baseline.steps_completed == 1
    assert baseline.oom_events == 1
    assert orchestrated.status == "ok"
    assert orchestrated.steps_completed == 2
    assert orchestrated.oom_events == 0
    assert orchestrated.final_batch_size == 4
    assert orchestrated.final_grad_accum == 2

    comp = bv.build_comparison_row(baseline, orchestrated)
    assert comp["deltas"]["oom_avoided"] is True
    assert comp["deltas"]["steps_delta"] == 1
    assert comp["deltas"]["peak_worker_vram_delta_mb"] == -200.0


def test_parse_args_defaults():
    ns = bv.parse_args([])
    assert ns.scenario == "all"
    assert ns.steps is None
    assert ns.mock is False

    custom = bv.parse_args(["--scenario", "steady_state", "--steps", "5", "--mock"])
    assert custom.scenario == "steady_state"
    assert custom.steps == 5
    assert custom.mock is True


def test_benchmark_mock_pressure_oom_avoids_oom(tmp_path):
    json_out = tmp_path / "bench_pressure.json"
    rc = bv.main(
        [
            "--mock",
            "--scenario",
            "pressure_oom",
            "--steps",
            "12",
            "--hot-path-min-delta",
            "0.0",
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(data["comparisons"]) == 1
    row = data["comparisons"][0]
    assert row["scenario"] == "pressure_oom"
    assert row["without_orquestra"]["status"] == "oom_error"
    assert row["without_orquestra"]["oom_events"] == 1
    assert row["with_orquestra_v4"]["status"] == "ok"
    assert row["with_orquestra_v4"]["oom_events"] == 0
    assert row["with_orquestra_v4"]["steps_completed"] == 12
    assert row["with_orquestra_v4"]["guard_actions_applied"] > 0
    assert row["with_orquestra_v4"]["audit_events_count"] > 0
    assert row["deltas"]["oom_avoided"] is True


def test_benchmark_mock_steady_state_reports_overhead(tmp_path):
    json_out = tmp_path / "bench_steady.json"
    rc = bv.main(
        [
            "--mock",
            "--scenario",
            "steady_state",
            "--steps",
            "6",
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    data = json.loads(json_out.read_text(encoding="utf-8"))
    row = data["comparisons"][0]
    assert row["without_orquestra"]["status"] == "ok"
    assert row["with_orquestra_v4"]["status"] == "ok"
    assert row["with_orquestra_v4"]["steps_completed"] == 6
    assert row["with_orquestra_v4"]["collector_avg_ms"] > 0.0


def test_main_returns_nonzero_when_scenario_fails_without_cuda(monkeypatch, tmp_path):
    def fake_run(spec, mode, worker_python, mock=False, hot_path_cooldown_s=0.0, hot_path_min_delta=0.0):
        return bv.RunSummary(
            scenario=spec.name,
            mode=mode,
            status="error",
            steps_target=spec.steps,
            steps_completed=0,
            oom_events=0,
            total_samples=0,
            total_time_s=0.0,
            gpu_time_s=0.0,
            mean_step_ms=0.0,
            p95_step_ms=0.0,
            throughput_samples_s=0.0,
            peak_device_vram_mb=0.0,
            peak_device_vram_percent=0.0,
            peak_worker_alloc_mb=0.0,
            peak_temp_c=0.0,
            final_batch_size=spec.initial_batch,
            final_grad_accum=spec.initial_grad_accum,
            guard_actions_applied=0,
            guard_actions_skipped=0,
            collector_avg_ms=0.0,
            orch_overhead_total_ms=0.0,
            audit_events_count=0,
            error_message="CUDA não disponível no worker Python",
        )

    monkeypatch.setattr(bv, "run_single_mode", fake_run)
    out = tmp_path / "err.json"
    rc = bv.main(["--scenario", "steady_state", "--steps", "1", "--json-out", str(out)])
    assert rc == 1
    assert out.exists()


def test_report_has_runtime_error_distinguishes_expected_oom():
    assert not bv.report_has_runtime_error(
        {
            "comparisons": [
                {
                    "without_orquestra": {"status": "oom_error"},
                    "with_orquestra_v4": {"status": "ok"},
                }
            ]
        }
    )
    assert bv.report_has_runtime_error(
        {
            "comparisons": [
                {
                    "without_orquestra": {"status": "error"},
                    "with_orquestra_v4": {"status": "error"},
                }
            ]
        }
    )
