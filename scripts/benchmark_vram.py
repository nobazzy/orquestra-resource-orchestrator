#!/usr/bin/env python3
"""
scripts/benchmark_vram.py
─────────────────────────
Benchmark reproduzível com vs. sem Orquestra (v4) sob carga CUDA real.

Compara baseline (sem orquestrador) contra OrchestratorV4 utilizando o mesmo
workload PyTorch CUDA em subprocesso dedicado (--worker-python) nos cenários:
  - pressure_oom:   buffer crescente + cota estrita de VRAM dedicada
                    (set_per_process_memory_fraction), reproduzindo
                    torch.cuda.OutOfMemoryError real no baseline.
  - wddm_thrashing: Windows WDDM nativo (sem memory_fraction) + processo CUDA
                    concorrente ocupando VRAM; mede queda de throughput/latência
                    por spill PCIe vs. redução preventiva pelo Orquestra.
  - steady_state:   carga estável sem pressão de VRAM; mede o overhead real
                    do loop v4 (StateCollector + Risk/HotPath + Guards + SQLite).

Também oferece --mock para validação determinística em ambientes sem GPU/PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class ScenarioSpec:
    """Especificação reproduzível de um cenário de benchmark."""

    name: str
    description: str
    steps: int
    initial_batch: int
    initial_grad_accum: int = 1
    kv_step_mb: int = 0
    competitor_mb: int = 0
    competitor_start_step: int = 4
    vram_fraction: Optional[float] = None
    workload_name: str = "scientific"
    mock_device_vram_mb: float = 8151.0


DEFAULT_SCENARIOS: Dict[str, ScenarioSpec] = {
    "pressure_oom": ScenarioSpec(
        name="pressure_oom",
        description=(
            "Carga CUDA Conv2d com buffer crescente (+220 MB/step), processo concorrente "
            "de 1800 MB desde o início e cota estrita de VRAM dedicada (vram_fraction=0.62), "
            "reproduzindo torch.cuda.OutOfMemoryError real no baseline."
        ),
        steps=12,
        initial_batch=12,
        initial_grad_accum=1,
        kv_step_mb=220,
        competitor_mb=1800,
        competitor_start_step=1,
        vram_fraction=0.62,
    ),
    "wddm_thrashing": ScenarioSpec(
        name="wddm_thrashing",
        description=(
            "Windows WDDM nativo (sem memory_fraction) com alocador CUDA concorrente "
            "reservando 3400 MB a partir do step 4."
        ),
        steps=12,
        initial_batch=12,
        initial_grad_accum=1,
        kv_step_mb=0,
        competitor_mb=3400,
        competitor_start_step=4,
        vram_fraction=None,
    ),
    "steady_state": ScenarioSpec(
        name="steady_state",
        description=(
            "Carga CUDA Conv2d estável sem pressão de VRAM; mede overhead puro do v4."
        ),
        steps=14,
        initial_batch=8,
        initial_grad_accum=1,
        kv_step_mb=0,
        competitor_mb=0,
        vram_fraction=None,
    ),
}


@dataclass
class StepRecord:
    """Telemetria por step capturada no worker e no coletor."""

    step: int
    batch_size: int
    grad_accum: int
    effective_batch: int
    samples: int
    step_ms: float
    orch_cycle_ms: float
    ok: bool
    oom: bool
    torch_alloc_mb: float
    torch_reserved_mb: float
    torch_peak_mb: float
    nvml_used_mb: float
    nvml_percent: float
    temp_c: float
    applied_actions: List[str] = field(default_factory=list)
    skipped_actions: List[str] = field(default_factory=list)
    triggered_by: str = "baseline"


@dataclass
class RunSummary:
    """Resumo comparável de uma execução (baseline ou orquestrada)."""

    scenario: str
    mode: str  # "without_orquestra" | "with_orquestra_v4"
    status: str  # "ok" | "oom_error" | "error"
    steps_target: int
    steps_completed: int
    oom_events: int
    total_samples: int
    total_time_s: float
    gpu_time_s: float
    mean_step_ms: float
    p95_step_ms: float
    throughput_samples_s: float
    peak_device_vram_mb: float
    peak_device_vram_percent: float
    peak_worker_alloc_mb: float
    peak_temp_c: float
    final_batch_size: int
    final_grad_accum: int
    guard_actions_applied: int
    guard_actions_skipped: int
    collector_avg_ms: float
    orch_overhead_total_ms: float
    audit_events_count: int
    error_message: Optional[str] = None
    step_history: List[StepRecord] = field(default_factory=list)


def percentile(values: List[float], pct: float) -> float:
    """Calcula percentil linear (0-100) sem dependências externas."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(ordered[lo])
    frac = rank - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def summarize_run(
    spec: ScenarioSpec,
    mode: str,
    step_records: List[StepRecord],
    total_time_s: float,
    peak_device_vram_mb: float,
    peak_device_vram_percent: float,
    peak_temp_c: float,
    guard_actions_applied: int,
    guard_actions_skipped: int,
    collector_avg_ms: float,
    audit_events_count: int,
    error_message: Optional[str] = None,
) -> RunSummary:
    """Agrega métricas por step num resumo padronizado e comparável."""
    ok_steps = [r for r in step_records if r.ok]
    oom_events = sum(1 for r in step_records if r.oom)
    latencies = [r.step_ms for r in ok_steps]
    total_samples = sum(r.samples for r in ok_steps)
    gpu_time_s = sum(latencies) / 1000.0
    mean_step_ms = (sum(latencies) / len(latencies)) if latencies else 0.0
    p95_step_ms = percentile(latencies, 95.0)
    throughput = (total_samples / total_time_s) if total_time_s > 0 else 0.0

    last_ok = ok_steps[-1] if ok_steps else None
    final_batch = last_ok.batch_size if last_ok else spec.initial_batch
    final_ga = last_ok.grad_accum if last_ok else spec.initial_grad_accum

    peak_worker_alloc = max((r.torch_peak_mb for r in step_records), default=0.0)
    orch_overhead_total = sum(r.orch_cycle_ms for r in step_records)

    if oom_events > 0:
        status = "oom_error"
    elif error_message:
        status = "error"
    else:
        status = "ok"

    return RunSummary(
        scenario=spec.name,
        mode=mode,
        status=status,
        steps_target=spec.steps,
        steps_completed=len(ok_steps),
        oom_events=oom_events,
        total_samples=total_samples,
        total_time_s=round(total_time_s, 4),
        gpu_time_s=round(gpu_time_s, 4),
        mean_step_ms=round(mean_step_ms, 2),
        p95_step_ms=round(p95_step_ms, 2),
        throughput_samples_s=round(throughput, 2),
        peak_device_vram_mb=round(peak_device_vram_mb, 1),
        peak_device_vram_percent=round(peak_device_vram_percent, 2),
        peak_worker_alloc_mb=round(peak_worker_alloc, 1),
        peak_temp_c=round(peak_temp_c, 1),
        final_batch_size=final_batch,
        final_grad_accum=final_ga,
        guard_actions_applied=guard_actions_applied,
        guard_actions_skipped=guard_actions_skipped,
        collector_avg_ms=round(collector_avg_ms, 2),
        orch_overhead_total_ms=round(orch_overhead_total, 2),
        audit_events_count=audit_events_count,
        error_message=error_message,
        step_history=step_records,
    )


def build_comparison_row(baseline: RunSummary, orchestrated: RunSummary) -> Dict[str, Any]:
    """Calcula deltas comparativos objetivos entre baseline e Orquestra v4."""
    time_delta_pct = (
        round(((orchestrated.total_time_s - baseline.total_time_s) / baseline.total_time_s) * 100.0, 2)
        if baseline.total_time_s > 0
        else 0.0
    )
    thr_delta_pct = (
        round(
            ((orchestrated.throughput_samples_s - baseline.throughput_samples_s) / baseline.throughput_samples_s)
            * 100.0,
            2,
        )
        if baseline.throughput_samples_s > 0
        else 0.0
    )
    vram_delta_mb = round(orchestrated.peak_worker_alloc_mb - baseline.peak_worker_alloc_mb, 1)
    return {
        "scenario": baseline.scenario,
        "without_orquestra": {k: v for k, v in asdict(baseline).items() if k != "step_history"},
        "with_orquestra_v4": {k: v for k, v in asdict(orchestrated).items() if k != "step_history"},
        "deltas": {
            "oom_avoided": baseline.oom_events > 0 and orchestrated.oom_events == 0,
            "steps_delta": orchestrated.steps_completed - baseline.steps_completed,
            "total_time_delta_pct": time_delta_pct,
            "throughput_delta_pct": thr_delta_pct,
            "peak_worker_vram_delta_mb": vram_delta_mb,
        },
    }


def _collect_hardware_metadata(worker_python: str, mock: bool) -> Dict[str, Any]:
    """Coleta hardware, driver, SO e versão do PyTorch usados no benchmark."""
    meta: Dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "processor": platform.processor(),
        "orchestrator_python": sys.version.split()[0],
        "worker_python": worker_python,
        "mock": mock,
        "gpu_name": "Mock GPU" if mock else "unknown",
        "vram_total_mb": 8151.0 if mock else 0.0,
        "nvidia_driver": "mock" if mock else "unknown",
        "torch_version": "mock" if mock else "unknown",
    }
    if mock:
        return meta

    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        meta["gpu_name"] = name.decode() if isinstance(name, bytes) else str(name)
        drv = pynvml.nvmlSystemGetDriverVersion()
        meta["nvidia_driver"] = drv.decode() if isinstance(drv, bytes) else str(drv)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        meta["vram_total_mb"] = round(mem.total / (1024**2), 1)
        pynvml.nvmlShutdown()
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            [
                worker_python,
                "-c",
                "import torch; print(torch.__version__, torch.cuda.is_available())",
            ],
            text=True,
            timeout=15,
        ).strip()
        meta["torch_version"] = out
    except Exception as exc:
        meta["torch_version"] = f"error: {exc}"

    return meta


def _probe_nvml_sample() -> Dict[str, float]:
    """Leitura leve direta via NVML sem overhead de coletores pesados."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            temp = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            return {
                "used_mb": mem.used / (1024**2),
                "total_mb": mem.total / (1024**2),
                "percent": (mem.used / mem.total) * 100.0 if mem.total else 0.0,
                "gpu_util": float(util.gpu),
                "temp_c": temp,
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return {"used_mb": 0.0, "total_mb": 0.0, "percent": 0.0, "gpu_util": 0.0, "temp_c": 0.0}


def _build_temp_config(
    temp_dir: str,
    spec: ScenarioSpec,
    hot_path_cooldown_s: float,
    hot_path_min_delta: float,
) -> str:
    """Cria config.yaml temporário isolando logs e parâmetros do cenário."""
    cfg_path = REPO_ROOT / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["training"]["initial_batch_size"] = spec.initial_batch
    cfg["training"]["initial_grad_accum"] = spec.initial_grad_accum
    cfg["orchestrator"]["hot_path_cooldown_s"] = hot_path_cooldown_s
    cfg["orchestrator"]["hot_path_min_delta"] = hot_path_min_delta
    cfg["logging"]["log_file"] = os.path.join(temp_dir, "orchestrator.log")
    cfg["logging"]["history_file"] = os.path.join(temp_dir, "decision_history.json")

    out_path = os.path.join(temp_dir, "config.yaml")
    Path(out_path).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_path


def _start_competitor(worker_python: str, mb: int, mock: bool) -> Optional[subprocess.Popen]:
    """Inicia processo CUDA concorrente que ocupa VRAM enquanto stdin ficar aberto."""
    if mock or mb <= 0:
        return None
    proc = subprocess.Popen(
        [worker_python, str(Path(__file__).resolve()), "--internal-competitor", "--competitor-mb", str(mb)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    line = proc.stdout.readline() if proc.stdout else ""
    if "READY" not in line:
        err = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        raise RuntimeError(f"Competitor CUDA failed to start: {line!r} {err!r}")
    return proc


def _stop_process(proc: Optional[subprocess.Popen]) -> None:
    """Encerra subprocesso auxiliar com timeout seguro."""
    if proc is None:
        return
    try:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
            proc.stdin.flush()
            proc.stdin.close()
    except Exception:
        pass
    try:
        proc.wait(timeout=8)
    except Exception:
        proc.kill()
        proc.wait(timeout=5)


def run_single_mode(
    spec: ScenarioSpec,
    mode: str,
    worker_python: str,
    mock: bool = False,
    hot_path_cooldown_s: float = 0.0,
    hot_path_min_delta: float = 1.0,
) -> RunSummary:
    """Executa uma corrida (with ou without Orquestra v4) com isolamento completo."""
    from loop_v4 import OrchestratorV4

    use_orchestrator = mode == "with_orquestra_v4"

    with tempfile.TemporaryDirectory() as tmp:
        orch: Optional[OrchestratorV4] = None
        db_file = os.path.join(tmp, "decision_history.db")
        if use_orchestrator:
            cfg_path = _build_temp_config(tmp, spec, hot_path_cooldown_s, hot_path_min_delta)
            orch = OrchestratorV4(
                config_path=cfg_path,
                dry_run=False,
                session_file=os.path.join(tmp, "session.json"),
                metrics_file=os.path.join(tmp, "metrics.prom"),
                traces_dir=os.path.join(tmp, "traces"),
                history_file=os.path.join(tmp, "decision_history.json"),
                db_file=db_file,
                state_file=os.path.join(tmp, "parameter_state.json"),
                policy_file=os.path.join(tmp, "policy_memory.json"),
                timeline_file=os.path.join(tmp, "timeline.json"),
            )

        worker_cmd = [
            worker_python,
            str(Path(__file__).resolve()),
            "--internal-worker",
            "--initial-batch",
            str(spec.initial_batch),
            "--kv-step-mb",
            str(spec.kv_step_mb),
        ]
        if spec.vram_fraction is not None:
            worker_cmd.extend(["--vram-fraction", str(spec.vram_fraction)])
        if mock:
            worker_cmd.append("--mock")

        worker = subprocess.Popen(
            worker_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        competitor: Optional[subprocess.Popen] = None
        competitor_active = False
        nvml_peak_mb = 0.0
        nvml_peak_pct = 0.0
        nvml_peak_temp = 0.0
        stop_sampler = threading.Event()

        def _nvml_sampler() -> None:
            nonlocal nvml_peak_mb, nvml_peak_pct, nvml_peak_temp
            while not stop_sampler.is_set():
                if not mock:
                    s = _probe_nvml_sample()
                    nvml_peak_mb = max(nvml_peak_mb, s["used_mb"])
                    nvml_peak_pct = max(nvml_peak_pct, s["percent"])
                    nvml_peak_temp = max(nvml_peak_temp, s["temp_c"])
                stop_sampler.wait(0.05)

        sampler_thread = threading.Thread(target=_nvml_sampler, daemon=True)
        sampler_thread.start()

        step_records: List[StepRecord] = []
        guard_applied = 0
        guard_skipped = 0
        error_msg: Optional[str] = None
        t_start: Optional[float] = None

        try:
            ready = worker.stdout.readline() if worker.stdout else ""
            if "READY" not in ready:
                err = worker.stderr.read() if worker.stderr else ""
                raise RuntimeError(f"Worker failed to initialize: {ready!r} {err!r}")

            t_start = time.perf_counter()
            current_batch = spec.initial_batch
            current_ga = spec.initial_grad_accum

            for step in range(1, spec.steps + 1):
                if (
                    spec.competitor_mb > 0
                    and not competitor_active
                    and step >= spec.competitor_start_step
                ):
                    if mock:
                        competitor_active = True
                    else:
                        competitor = _start_competitor(worker_python, spec.competitor_mb, mock=False)
                        competitor_active = True

                req = {
                    "cmd": "step",
                    "step": step,
                    "batch_size": current_batch,
                    "grad_accum": current_ga,
                    "competitor_mb": spec.competitor_mb if competitor_active else 0,
                }
                assert worker.stdin is not None and worker.stdout is not None
                worker.stdin.write(json.dumps(req) + "\n")
                worker.stdin.flush()

                resp_line = worker.stdout.readline()
                if not resp_line:
                    err = worker.stderr.read() if worker.stderr else ""
                    raise RuntimeError(f"Worker terminated unexpectedly at step {step}: {err}")
                resp = json.loads(resp_line)

                if mock:
                    # Telemetria simulada reproduzindo física 8GB quando --mock está ativo
                    comp_mb = spec.competitor_mb if competitor_active else 0.0
                    desktop_mb = 2250.0
                    est_used = min(
                        spec.mock_device_vram_mb,
                        desktop_mb + comp_mb + float(resp["torch_reserved_mb"]),
                    )
                    nvml_used_mb = est_used
                    nvml_pct = (est_used / spec.mock_device_vram_mb) * 100.0
                    temp_c = 61.0 + (step * 0.4)
                    nvml_peak_mb = max(nvml_peak_mb, nvml_used_mb)
                    nvml_peak_pct = max(nvml_peak_pct, nvml_pct)
                    nvml_peak_temp = max(nvml_peak_temp, temp_c)
                else:
                    snap = _probe_nvml_sample()
                    nvml_used_mb = snap["used_mb"]
                    nvml_pct = snap["percent"]
                    temp_c = snap["temp_c"]
                    nvml_peak_mb = max(nvml_peak_mb, nvml_used_mb)
                    nvml_peak_pct = max(nvml_peak_pct, nvml_pct)
                    nvml_peak_temp = max(nvml_peak_temp, temp_c)

                orch_cycle_ms = 0.0
                applied_actions: List[str] = []
                skipped_actions: List[str] = []
                triggered_by = "baseline"

                if use_orchestrator and orch is not None and resp["ok"]:
                    t_orch0 = time.perf_counter()
                    samples = max(1, int(resp["samples"]))
                    step_s = max(0.001, float(resp["step_ms"]) / 1000.0)
                    orch._collector.update_training_metrics(
                        batch_time=step_s,
                        throughput=samples / step_s,
                        offload_active=True,
                    )
                    sys_state = orch._collector.collect()
                    payload = sys_state.to_llm_payload()
                    if mock:
                        payload["vram_used_gb"] = round(nvml_used_mb / 1024.0, 2)
                        payload["vram_percent"] = round(nvml_pct, 1)
                        payload["gpu_util"] = 92.0
                        payload["temperature_c"] = temp_c
                        payload["ram_percent"] = 52.0
                    payload["workload"] = {"name": spec.workload_name}
                    payload["training"] = {
                        "batch_size": current_batch,
                        "gradient_accumulation_steps": current_ga,
                    }

                    cycle_res = orch._run_cycle_simulated(payload, step)
                    orch_cycle_ms = (time.perf_counter() - t_orch0) * 1000.0

                    applied_actions = list(cycle_res.get("applied", []))
                    skipped_actions = list(cycle_res.get("skipped", []))
                    triggered_by = str(cycle_res.get("triggered_by", "idle"))
                    guard_applied += len(applied_actions)
                    guard_skipped += len(skipped_actions)

                    current_batch = int(cycle_res["batch_size"])
                    current_ga = int(cycle_res["grad_accum"])

                step_records.append(
                    StepRecord(
                        step=step,
                        batch_size=int(resp["batch_size"]),
                        grad_accum=int(resp["grad_accum"]),
                        effective_batch=int(resp["batch_size"]) * int(resp["grad_accum"]),
                        samples=int(resp["samples"]),
                        step_ms=round(float(resp["step_ms"]), 2),
                        orch_cycle_ms=round(orch_cycle_ms, 2),
                        ok=bool(resp["ok"]),
                        oom=bool(resp["oom"]),
                        torch_alloc_mb=round(float(resp["torch_alloc_mb"]), 1),
                        torch_reserved_mb=round(float(resp["torch_reserved_mb"]), 1),
                        torch_peak_mb=round(float(resp["torch_peak_mb"]), 1),
                        nvml_used_mb=round(nvml_used_mb, 1),
                        nvml_percent=round(nvml_pct, 2),
                        temp_c=round(temp_c, 1),
                        applied_actions=applied_actions,
                        skipped_actions=skipped_actions,
                        triggered_by=triggered_by,
                    )
                )

                if resp["oom"]:
                    error_msg = str(resp.get("error", "torch.cuda.OutOfMemoryError"))
                    break
        except Exception as exc:
            error_msg = str(exc)
        finally:
            total_time_s = (time.perf_counter() - t_start) if t_start is not None else 0.0
            stop_sampler.set()
            sampler_thread.join(timeout=2)
            _stop_process(worker)
            _stop_process(competitor)

            collector_avg_ms = 0.0
            audit_events_count = 0
            if orch is not None:
                stats = orch._collector.overhead_stats()
                collector_avg_ms = float(stats.get("avg_ms", 0.0))
                orch._collector.shutdown()
                if os.path.exists(db_file):
                    try:
                        conn = sqlite3.connect(db_file)
                        audit_events_count = int(
                            conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0]
                        )
                        conn.close()
                    except Exception:
                        audit_events_count = 0

        # Garante que a placa resfrie/libere o allocator entre cenários
        if not mock:
            time.sleep(1.0)

        return summarize_run(
            spec=spec,
            mode=mode,
            step_records=step_records,
            total_time_s=total_time_s,
            peak_device_vram_mb=nvml_peak_mb,
            peak_device_vram_percent=nvml_peak_pct,
            peak_temp_c=nvml_peak_temp,
            guard_actions_applied=guard_applied,
            guard_actions_skipped=guard_skipped,
            collector_avg_ms=collector_avg_ms,
            audit_events_count=audit_events_count,
            error_message=error_msg,
        )


def _run_competitor_worker(competitor_mb: int) -> None:
    """Subprocesso CUDA dedicado que mantém N MB residentes na VRAM física."""
    import torch

    blocks = []
    chunk_mb = 128
    remaining = competitor_mb
    while remaining > 0:
        sz = min(chunk_mb, remaining)
        # 1 MB float32 = 262144 floats
        blocks.append(torch.ones((sz, 512, 512), dtype=torch.float32, device="cuda"))
        remaining -= sz
    torch.cuda.synchronize()
    print("READY", flush=True)

    # Mantém tensores ativos tocando periodicamente um elemento até EOF no stdin
    stop_event = threading.Event()

    def _watch_stdin() -> None:
        for _ in sys.stdin:
            break
        stop_event.set()

    threading.Thread(target=_watch_stdin, daemon=True).start()
    idx = 0
    while not stop_event.is_set():
        if blocks:
            b = blocks[idx % len(blocks)]
            b[0, 0, 0] += 0.0001
            idx += 1
        stop_event.wait(0.25)

    del blocks
    torch.cuda.empty_cache()


def _run_cuda_worker(
    initial_batch: int,
    kv_step_mb: int,
    vram_fraction: Optional[float],
    mock: bool,
) -> None:
    """Subprocesso executor do workload CUDA (ou simulador --mock para CI)."""
    if mock:
        kv_tensors_mb = 0
        print("READY", flush=True)
        for line in sys.stdin:
            msg = json.loads(line)
            if msg.get("cmd") == "stop":
                break
            step = int(msg["step"])
            batch_size = int(msg["batch_size"])
            grad_accum = int(msg["grad_accum"])
            comp_mb = float(msg.get("competitor_mb", 0.0))

            if kv_step_mb > 0:
                kv_tensors_mb = step * kv_step_mb

            # Modelo simples proporcional ao perfil medido na RTX 5060 Ti (290 MB / sample de ativação)
            act_mb = 285.0 * batch_size
            reserved_mb = act_mb + kv_tensors_mb + 220.0
            total_process_budget = 8151.0 * vram_fraction if vram_fraction else 8151.0

            if vram_fraction and reserved_mb > total_process_budget:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "oom": True,
                            "step": step,
                            "batch_size": batch_size,
                            "grad_accum": grad_accum,
                            "samples": 0,
                            "step_ms": 15.0,
                            "torch_alloc_mb": act_mb + kv_tensors_mb,
                            "torch_reserved_mb": reserved_mb,
                            "torch_peak_mb": reserved_mb,
                            "error": f"Mock OutOfMemoryError: {reserved_mb:.0f}MB > {total_process_budget:.0f}MB",
                        }
                    ),
                    flush=True,
                )
                break

            wddm_thrash = (2250.0 + comp_mb + reserved_mb) > 8151.0 and vram_fraction is None
            per_micro_ms = (15.5 * batch_size) * (10.5 if wddm_thrash else 1.0)
            step_ms = per_micro_ms * grad_accum
            time.sleep(min(0.01, step_ms / 10000.0))

            print(
                json.dumps(
                    {
                        "ok": True,
                        "oom": False,
                        "step": step,
                        "batch_size": batch_size,
                        "grad_accum": grad_accum,
                        "samples": batch_size * grad_accum,
                        "step_ms": round(step_ms, 2),
                        "torch_alloc_mb": round(act_mb + kv_tensors_mb, 1),
                        "torch_reserved_mb": round(reserved_mb, 1),
                        "torch_peak_mb": round(reserved_mb, 1),
                    }
                ),
                flush=True,
            )
        return

    import torch
    import torch.nn as nn

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA não disponível no worker Python")

    if vram_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(vram_fraction, device=0)

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    model = nn.Sequential(
        nn.Conv2d(32, 128, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(128, 128, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(128, 128, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(128, 32, 3, padding=1),
    ).cuda()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)

    # Warmup para compilar planos cuDNN fora da medição
    warm = torch.randn(1, 32, 256, 256, device="cuda")
    model(warm).pow(2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    del warm
    torch.cuda.empty_cache()

    kv_buffers: List[torch.Tensor] = []
    prev_batch = initial_batch
    print("READY", flush=True)

    for line in sys.stdin:
        msg = json.loads(line)
        if msg.get("cmd") == "stop":
            break

        step = int(msg["step"])
        batch_size = max(1, int(msg["batch_size"]))
        grad_accum = max(1, int(msg["grad_accum"]))

        if batch_size != prev_batch:
            prev_batch = batch_size
            torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            if kv_step_mb > 0:
                kv_buffers.append(
                    torch.empty((kv_step_mb, 512, 512), dtype=torch.float32, device="cuda")
                )

            opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                x = torch.randn(batch_size, 32, 256, 256, device="cuda")
                y = model(x)
                loss = y.pow(2).mean() / grad_accum
                loss.backward()
                del x, y, loss
            opt.step()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0

            print(
                json.dumps(
                    {
                        "ok": True,
                        "oom": False,
                        "step": step,
                        "batch_size": batch_size,
                        "grad_accum": grad_accum,
                        "samples": batch_size * grad_accum,
                        "step_ms": round(dt_ms, 2),
                        "torch_alloc_mb": round(torch.cuda.memory_allocated() / (1024**2), 1),
                        "torch_reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 1),
                        "torch_peak_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
                    }
                ),
                flush=True,
            )
        except torch.cuda.OutOfMemoryError as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            torch.cuda.empty_cache()
            print(
                json.dumps(
                    {
                        "ok": False,
                        "oom": True,
                        "step": step,
                        "batch_size": batch_size,
                        "grad_accum": grad_accum,
                        "samples": 0,
                        "step_ms": round(dt_ms, 2),
                        "torch_alloc_mb": round(torch.cuda.memory_allocated() / (1024**2), 1),
                        "torch_reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 1),
                        "torch_peak_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
                        "error": str(exc).splitlines()[0],
                    }
                ),
                flush=True,
            )
            break

    del kv_buffers
    torch.cuda.empty_cache()


def run_benchmark_suite(
    scenario_names: List[str],
    worker_python: str,
    steps_override: Optional[int] = None,
    hot_path_cooldown_s: float = 0.0,
    hot_path_min_delta: float = 1.0,
    mock: bool = False,
) -> Dict[str, Any]:
    """Executa a suíte completa de cenários e retorna relatório estruturado."""
    results = []
    for name in scenario_names:
        base_spec = DEFAULT_SCENARIOS[name]
        spec = (
            ScenarioSpec(**{**asdict(base_spec), "steps": steps_override})
            if steps_override is not None
            else base_spec
        )
        baseline = run_single_mode(
            spec,
            mode="without_orquestra",
            worker_python=worker_python,
            mock=mock,
            hot_path_cooldown_s=hot_path_cooldown_s,
            hot_path_min_delta=hot_path_min_delta,
        )
        orchestrated = run_single_mode(
            spec,
            mode="with_orquestra_v4",
            worker_python=worker_python,
            mock=mock,
            hot_path_cooldown_s=hot_path_cooldown_s,
            hot_path_min_delta=hot_path_min_delta,
        )
        comp = build_comparison_row(baseline, orchestrated)
        comp["step_history"] = {
            "without_orquestra": [asdict(s) for s in baseline.step_history],
            "with_orquestra_v4": [asdict(s) for s in orchestrated.step_history],
        }
        results.append(comp)

    return {
        "environment": _collect_hardware_metadata(worker_python, mock=mock),
        "config": {
            "hot_path_cooldown_s": hot_path_cooldown_s,
            "hot_path_min_delta": hot_path_min_delta,
            "steps_override": steps_override,
        },
        "comparisons": results,
    }


def _print_report_table(report: Dict[str, Any]) -> None:
    """Imprime tabela comparativa enxuta no stdout."""
    env = report["environment"]
    print(f"GPU: {env['gpu_name']} | VRAM: {env['vram_total_mb']} MB | Driver: {env['nvidia_driver']} | PyTorch: {env['torch_version']}")
    for row in report["comparisons"]:
        b = row["without_orquestra"]
        o = row["with_orquestra_v4"]
        d = row["deltas"]
        print(f"\n=== {row['scenario']} ===")
        print(f"  baseline : status={b['status']} steps={b['steps_completed']}/{b['steps_target']} oom={b['oom_events']} time={b['total_time_s']}s mean={b['mean_step_ms']}ms p95={b['p95_step_ms']}ms thr={b['throughput_samples_s']}/s peak_worker={b['peak_worker_alloc_mb']}MB peak_dev={b['peak_device_vram_mb']}MB")
        if b.get("status") == "error" and b.get("error_message"):
            print(f"    error  : {b['error_message']}")
        print(f"  orquestra: status={o['status']} steps={o['steps_completed']}/{o['steps_target']} oom={o['oom_events']} time={o['total_time_s']}s mean={o['mean_step_ms']}ms p95={o['p95_step_ms']}ms thr={o['throughput_samples_s']}/s peak_worker={o['peak_worker_alloc_mb']}MB peak_dev={o['peak_device_vram_mb']}MB actions={o['guard_actions_applied']} collector_avg={o['collector_avg_ms']}ms audit={o['audit_events_count']}")
        if o.get("status") == "error" and o.get("error_message"):
            print(f"    error  : {o['error_message']}")
        print(f"  deltas   : oom_avoided={d['oom_avoided']} time_delta={d['total_time_delta_pct']}% thr_delta={d['throughput_delta_pct']}% worker_vram_delta={d['peak_worker_vram_delta_mb']}MB")


def report_has_runtime_error(report: Dict[str, Any]) -> bool:
    """Retorna True se algum modo falhou por erro de infraestrutura/CUDA (status == 'error')."""
    for row in report.get("comparisons", []):
        for mode in ("without_orquestra", "with_orquestra_v4"):
            if row.get(mode, {}).get("status") == "error":
                return True
    return False


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark reproduzível de VRAM com vs. sem Orquestra v4")
    parser.add_argument(
        "--scenario",
        choices=["all", *DEFAULT_SCENARIOS.keys()],
        default="all",
        help="Cenário a executar (padrão: all)",
    )
    parser.add_argument("--steps", type=int, default=None, help="Sobrescreve quantidade de steps")
    parser.add_argument(
        "--worker-python",
        default=sys.executable,
        help="Interpretador Python com PyTorch/CUDA para o worker (padrão: sys.executable)",
    )
    parser.add_argument("--hot-path-cooldown", type=float, default=0.0, help="Cooldown HotPath em segundos no benchmark")
    parser.add_argument("--hot-path-min-delta", type=float, default=0.0, help="Delta mínimo de VRAM %% no HotPath")
    parser.add_argument("--json-out", default=None, help="Caminho opcional para salvar JSON completo")
    parser.add_argument("--mock", action="store_true", help="Usa worker simulado (sem exigir GPU/PyTorch)")

    # Subprocess internal flags
    parser.add_argument("--internal-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--internal-competitor", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--initial-batch", type=int, default=8, help=argparse.SUPPRESS)
    parser.add_argument("--kv-step-mb", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--vram-fraction", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--competitor-mb", type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if args.internal_competitor:
        _run_competitor_worker(args.competitor_mb)
        return 0

    if args.internal_worker:
        _run_cuda_worker(
            initial_batch=args.initial_batch,
            kv_step_mb=args.kv_step_mb,
            vram_fraction=args.vram_fraction,
            mock=args.mock,
        )
        return 0

    names = list(DEFAULT_SCENARIOS.keys()) if args.scenario == "all" else [args.scenario]
    report = run_benchmark_suite(
        scenario_names=names,
        worker_python=args.worker_python,
        steps_override=args.steps,
        hot_path_cooldown_s=args.hot_path_cooldown,
        hot_path_min_delta=args.hot_path_min_delta,
        mock=args.mock,
    )
    _print_report_table(report)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 1 if report_has_runtime_error(report) else 0


if __name__ == "__main__":
    raise SystemExit(main())
