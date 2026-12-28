from pathlib import Path
import pytest

import main as cli_main


def test_cli_defaults_to_safe_v2_engine_and_accepts_v4():
    args_default = cli_main.parse_args([])
    assert args_default.engine == "v2"

    args_v4 = cli_main.parse_args(["--engine", "v4", "--simulate"])
    assert args_v4.engine == "v4"
    assert args_v4.simulate is True

    with pytest.raises(SystemExit):
        cli_main.parse_args(["--engine", "v3"])


def test_repo_layout_flattened_and_v3_loop_removed():
    root = Path(__file__).resolve().parent.parent
    assert not (root / "mem_orchestrator_v4").exists()
    assert not (root / "loop_v3.py").exists()
    assert (root / "loop.py").exists()
    assert (root / "loop_v4.py").exists()
    assert (root / "brain" / "v3" / "hot_path.py").exists()
    assert (root / "LICENSE").exists()


def test_simulated_v2_and_v4_engines_run_cleanly(tmp_path: Path, monkeypatch):
    root = Path(__file__).resolve().parent.parent
    cfg = root / "config.yaml"
    monkeypatch.chdir(tmp_path)

    v2 = cli_main.build_engine("v2", config_path=str(cfg), dry_run=True)
    v2.run_simulated(cli_main.SIMULATED_STATES, print_output=False)
    assert v2.stats.total_applied > 0

    v4 = cli_main.build_engine("v4", config_path=str(cfg), dry_run=True)
    results = v4.run_simulated(cli_main.SIMULATED_STATES, print_output=False)
    assert len(results) == len(cli_main.SIMULATED_STATES)
    assert v4.stats.iteration == len(cli_main.SIMULATED_STATES)


def test_cli_snapshot_prints_local_telemetry_without_applying(capsys):
    import json
    from pathlib import Path

    args = cli_main.parse_args(["--snapshot"])
    assert args.snapshot is True

    cfg = Path(__file__).resolve().parent.parent / "config.yaml"
    cli_main.run_local_snapshot(str(cfg))
    out = json.loads(capsys.readouterr().out)
    assert "gpu" in out and "ram" in out and "processes" in out
    assert out["collector_overhead"]["samples"] == 2
