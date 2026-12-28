"""
main.py
Entrypoint com CLI (--engine v4|v2, padrão v4 protegido por SafetyGuard), smoke test e simulação.
"""
import argparse
import logging
import os
import sys
import yaml

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def resolve_config_path(config_path: str) -> str:
    if os.path.exists(config_path):
        return config_path
    bundled = os.path.join(os.path.dirname(os.path.abspath(__file__)), config_path)
    return bundled if os.path.exists(bundled) else config_path


def setup_logging(config_path="config.yaml"):
    try:
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        level = cfg.get("logging", {}).get("level", "INFO")
        log_file = cfg.get("logging", {}).get("log_file", "logs/orchestrator.log")
    except Exception:
        level, log_file = "INFO", "logs/orchestrator.log"
    parent = os.path.dirname(log_file)
    if parent:
        os.makedirs(parent, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")],
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Orquestra — Autonomous GPU & RAM Resource Orchestrator")
    p.add_argument("--engine",    choices=["v2", "v4"], default="v4",
                   help="Motor de execução: v4 (padrão com SafetyGuard e auditoria) ou v2 (legado)")
    p.add_argument("--config",    default="config.yaml")
    p.add_argument("--dry-run",   action="store_true")
    p.add_argument("--simulate",  action="store_true")
    p.add_argument("--snapshot",  action="store_true", help="coleta telemetria local (GPU/RAM/processos/workload) sem aplicar ações")
    p.add_argument("--test",      action="store_true")
    p.add_argument("--websocket", action="store_true", help="inicia servidor WebSocket de telemetria")
    p.add_argument("--ws-port",   type=int, default=8765)
    p.add_argument("--iter",      type=int, default=None)
    return p.parse_args(argv)


def run_smoke_test(config_path):
    print("\n── SMOKE TEST ──────────────────────────────────────────────")
    ok = True
    tests = [
        ("config.yaml",        _t_config),
        ("WorkloadDetector",   _t_workload),
        ("FeedbackTracker",    _t_feedback),
        ("StateCollector",     _t_collector),
        ("DecisionLog",        _t_log),
        ("ParameterStore",     _t_store),
        ("SafetyGuard",        _t_guard),
        ("PromptBuilder",      _t_prompt),
        ("DecisionParser",     _t_parser),
        ("Applier (dry-run)",  _t_applier),
        ("TelemetryServer",    _t_telemetry),
    ]
    for name, fn in tests:
        try:
            fn(config_path)
            print(f"  [OK]  {name}")
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            ok = False
    print("────────────────────────────────────────────────────────────")
    print(f"  Resultado: {'PASS' if ok else 'FAIL'}")
    return ok


def _t_config(cfg):
    with open(cfg, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    for k in ("system", "targets", "orchestrator", "llm", "training"):
        assert k in data


def _t_workload(_):
    from monitor.workload_detector import WorkloadDetector
    d = WorkloadDetector(window_size=2)
    for _ in range(2):
        d.update({"gpu_util": 97, "vram_percent": 86, "ram_percent": 34, "batch_time": 0.001, "throughput": 120, "offload_active": False})
    assert d.profile.name == "mining", f"esperado mining, got {d.profile.name}"


def _t_feedback(_):
    from history.feedback_tracker import FeedbackTracker
    t = FeedbackTracker(observation_cycles=1)
    t.record_before({"vram_percent": 93, "gpu_util": 58, "ram_percent": 62, "throughput": 20, "batch_time": 1.2}, 1, 1)
    r = t.evaluate({"vram_percent": 81, "gpu_util": 70, "ram_percent": 60, "throughput": 24, "batch_time": 1.0}, 1, 2)
    assert r is not None and r.classification == "improved"


def _t_collector(cfg):
    from monitor.state_collector import StateCollector
    c = StateCollector(config_path=cfg)
    c.collect()
    s = c.collect()
    assert hasattr(s, "temperature_c") and hasattr(s, "workload_name")
    assert hasattr(s, "processes") and s.collector_overhead_ms >= 0.0
    c.shutdown()


def _t_log(cfg):
    from history.decision_log import DecisionLog, DecisionResult
    log = DecisionLog(history_file="logs/smoke_hist.json", history_depth=3)
    rec = log.record(
        {"vram_percent": 80},
        {"actions": [{"parameter": "batch_size", "change": "decrease", "value": 1, "confidence": 0.9, "reason": "t"}],
         "strategy": "t", "risk_level": "low", "expected_impact": "memory", "should_apply": True},
    )
    log.update_result(rec, DecisionResult.NEUTRAL)
    assert log.count() >= 1


def _t_store(cfg):
    from executor.parameter_store import ParameterStore
    s = ParameterStore(config_path=cfg, state_file="logs/smoke_ps.json")
    ok, _ = s.apply_change("batch_size", "increase", 1)
    assert ok
    s.rollback()


def _t_guard(_):
    from executor.safety_guard import SafetyGuard
    from dataclasses import dataclass

    @dataclass
    class A:
        parameter: str
        change: str
        value: float
        confidence: float
        reason: str = ""

    r = SafetyGuard().validate([A("batch_size", "increase", 1, 0.9)], {"vram_percent": 75, "ram_percent": 55, "gpu_util": 70}, [])
    assert r.allowed


def _t_prompt(_):
    from brain.prompt_builder import PromptBuilder
    b = PromptBuilder()
    msg = b.build_user_message({"vram_percent": 80}, [])
    assert "vram_percent" in msg


def _t_parser(_):
    from brain.decision_parser import DecisionParser
    d = DecisionParser().parse('{"actions":[],"strategy":"ok","risk_level":"low","expected_impact":"balanced","should_apply":false}')
    assert not d.should_apply


def _t_applier(cfg):
    from executor.parameter_store import ParameterStore
    from executor.safety_guard import SafetyGuard
    from executor.applier import Applier
    from dataclasses import dataclass

    @dataclass
    class FA:
        parameter: str
        change: str
        value: float
        confidence: float
        reason: str = ""

    @dataclass
    class FD:
        actions: list
        strategy: str
        risk_level: str
        expected_impact: str
        should_apply: bool
        warnings: list

    store = ParameterStore(config_path=cfg, state_file="logs/smoke_ap.json")
    r = Applier(store=store, guard=SafetyGuard(), dry_run=True).apply(
        FD([FA("batch_size", "increase", 1, 0.85)], "t", "low", "performance", True, []),
        {"vram_percent": 80, "ram_percent": 55, "gpu_util": 65}, [], 0,
    )
    assert r.success


def _t_telemetry(_):
    from telemetry_server import CLIENT_PYTHON_EXAMPLE
    assert "websockets.connect" in CLIENT_PYTHON_EXAMPLE


SIMULATED_STATES = [
    {"vram_used_gb": 5.2, "vram_percent": 65, "ram_percent": 50, "gpu_util": 72, "batch_time": 0.85, "throughput": 32, "offload_active": True, "temperature_c": 68},
    {"vram_used_gb": 4.8, "vram_percent": 60, "ram_percent": 48, "gpu_util": 45, "batch_time": 0.90, "throughput": 28, "offload_active": True, "temperature_c": 65},
    {"vram_used_gb": 7.4, "vram_percent": 92, "ram_percent": 62, "gpu_util": 58, "batch_time": 1.30, "throughput": 20, "offload_active": True, "temperature_c": 79},
    {"vram_used_gb": 6.5, "vram_percent": 81, "ram_percent": 60, "gpu_util": 74, "batch_time": 0.95, "throughput": 30, "offload_active": True, "temperature_c": 73},
    {"vram_used_gb": 6.0, "vram_percent": 75, "ram_percent": 83, "gpu_util": 70, "batch_time": 1.10, "throughput": 25, "offload_active": True, "temperature_c": 71},
    {"vram_used_gb": 7.0, "vram_percent": 87, "ram_percent": 58, "gpu_util": 80, "batch_time": 0.88, "throughput": 33, "offload_active": True, "temperature_c": 86},
    {"vram_used_gb": 6.2, "vram_percent": 78, "ram_percent": 58, "gpu_util": 80, "batch_time": 0.88, "throughput": 33, "offload_active": True, "temperature_c": 70},
]


def run_local_snapshot(config_path: str) -> None:
    import json
    import time
    from monitor.state_collector import StateCollector

    collector = StateCollector(config_path=config_path)
    try:
        collector.collect()  # warmup: CPU delta + janela >= 2 amostras
        time.sleep(0.05)
        state = collector.collect()
        report = {
            "summary": state.summary(),
            "gpu": {
                "available": state.gpu_available,
                "vram_used_gb": state.vram_used_gb,
                "vram_total_gb": state.vram_total_gb,
                "vram_percent": state.vram_percent,
                "gpu_util": state.gpu_util,
                "temperature_c": state.temperature_c,
            },
            "ram": {
                "used_gb": state.ram_used_gb,
                "total_gb": state.ram_total_gb,
                "percent": state.ram_percent,
            },
            "workload": {
                "name": state.workload_name,
                "confidence": round(state.workload_confidence, 2),
            },
            "dominant_process": state.dominant_process,
            "processes": state.processes,
            "collector_overhead": collector.overhead_stats(),
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        collector.shutdown()


def build_engine(engine: str, config_path: str, dry_run: bool):
    if engine == "v4":
        from loop_v4 import OrchestratorV4
        return OrchestratorV4(config_path=config_path, dry_run=dry_run)
    from loop import OrchestratorLoop
    return OrchestratorLoop(config_path=config_path, dry_run=dry_run)


def main(argv=None):
    args = parse_args(argv)
    config_path = resolve_config_path(args.config)
    setup_logging(config_path)
    print("\n╔══════════════════════════════════════════════╗")
    print("║      ORQUESTRA — Resource Orchestrator      ║")
    print(f"║      Engine: {args.engine:<30} ║")
    print("╚══════════════════════════════════════════════╝\n")

    if args.test:
        sys.exit(0 if run_smoke_test(config_path) else 1)

    if args.snapshot:
        run_local_snapshot(config_path)
        return

    if args.simulate:
        print(f"Modo: SIMULADO (engine={args.engine})\n")
        orch = build_engine(args.engine, config_path=config_path, dry_run=True)
        orch.run_simulated(SIMULATED_STATES, print_output=True)
        print(f"\nStats: {orch.stats.summary()}")
        return

    mode = "DRY-RUN" if args.dry_run else "PRODUCAO"
    print(f"Modo: {mode} (engine={args.engine})\n")

    api_map = {"openai": "OPENAI_API_KEY", "claude": "ANTHROPIC_API_KEY", "groq": "GROQ_API_KEY"}
    try:
        with open(config_path, encoding="utf-8") as f:
            provider = yaml.safe_load(f)["orchestrator"]["llm_provider"]
        env = api_map.get(provider, "API_KEY")
        if not os.environ.get(env):
            print(f"Variavel {env} nao encontrada. Configure: export {env}=sua-chave")
            print("Ou use --simulate para testar sem API.")
            sys.exit(1)
    except Exception:
        pass

    orch = build_engine(args.engine, config_path=config_path, dry_run=args.dry_run)
    if args.websocket:
        orch.start_websocket_server(port=args.ws_port)
    orch.run(max_iterations=args.iter)


if __name__ == "__main__":
    main()
