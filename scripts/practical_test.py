#!/usr/bin/env python3
"""
scripts/practical_test.py
─────────────────────────
Teste prático real (Fase 5 / Task #8) do Orquestra v4 em duas frentes:

1. Cenário principal (workload cooperativo ao vivo + pressão concorrente):
   - Subprocesso PyTorch CUDA lê `batch_size`, `gradient_accumulation_steps` e
     `offload_device` diretamente do arquivo persistido do `ParameterStore`
     (`parameter_state.json`) antes de cada step.
   - `OrchestratorV4._run_cycle()` roda ao vivo em thread paralela, alimentado pelo
     `StateCollector` local (NVML + PDH + psutil) + `set_metric_callback` do treino,
     persistindo ações aprovadas pelo `SafetyGuard`/`EffectiveBatchGuard` em disco e
     registrando auditoria no SQLite (`audit_events`).
   - Um segundo subprocesso CUDA aloca VRAM progressivamente em tempo real,
     simulando jogo/render pesado abrindo durante o treino.
   - Compara `without_orquestra` vs. `with_orquestra_v4`: OOM, steps, amostras,
     latência/throughput, pico de VRAM, parâmetros aplicados e trilha de auditoria.

2. Cenário secundário (`--desktop-snapshot`):
   - Observa passivamente o desktop atual via `StateCollector` + `WorkloadDetector`
     (jogo ou render aberto pelo usuário). Apenas leitura — não altera nem aplica
     nenhum parâmetro em processos de terceiros.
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
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class LocalNoOpLLMClient:
    """Cliente LLM local no-op para executar OrchestratorV4._run_cycle() sem API externa."""

    def call(self, system_prompt: str, user_message: str):
        from brain.llm_client import LLMResponse

        payload = {
            "strategy": "modo local sem API externa — apenas camadas determinísticas",
            "risk_level": "low",
            "impact": "none",
            "apply": False,
            "actions": [],
        }
        return LLMResponse(
            raw_text=json.dumps(payload),
            provider="local-noop",
            model="deterministic-only",
            input_tokens=0,
            output_tokens=0,
            latency_ms=0.1,
        )


@dataclass(frozen=True)
class PracticalConfig:
    """Parâmetros reproduzíveis do teste prático cooperativo."""

    steps: int = 18
    initial_batch: int = 12
    initial_grad_accum: int = 1
    initial_offload: str = "disable"
    vram_fraction: Optional[float] = None
    competitor_start_delay_s: float = 1.5
    competitor_step_mb: int = 512
    competitor_interval_s: float = 0.65
    competitor_max_mb: int = 4096
    orch_interval_s: float = 0.45
    hot_path_cooldown_s: float = 0.8
    hot_path_min_delta: float = 0.0


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo, hi = int(math.floor(rank)), int(math.ceil(rank))
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo]))


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    """Grava JSON atomicamente para leitura concorrente segura no Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
        for attempt in range(6):
            try:
                os.replace(tmp_name, str(path))
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.005)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def read_cooperative_params(
    state_file: Path,
    fallback: Tuple[int, int, str],
    retries: int = 5,
) -> Tuple[int, int, str]:
    """Lê (batch_size, grad_accum, offload_device) persistidos pelo ParameterStore."""
    for _ in range(retries):
        try:
            if not state_file.exists():
                return fallback
            raw = state_file.read_text(encoding="utf-8")
            if not raw.strip():
                time.sleep(0.005)
                continue
            data = json.loads(raw)
            batch = max(1, int(data.get("batch_size", fallback[0])))
            ga = max(1, int(data.get("gradient_accumulation_steps", fallback[1])))
            offload = str(data.get("offload_device", fallback[2]))
            return batch, ga, offload
        except (OSError, json.JSONDecodeError, ValueError):
            time.sleep(0.005)
    return fallback


def _probe_nvml_mb() -> Tuple[float, float, float, float]:
    """Retorna (used_mb, total_mb, vram_percent, temp_c) via NVML ou zeros."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            temp = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            used = mem.used / (1024**2)
            total = mem.total / (1024**2)
            pct = (used / total) * 100.0 if total else 0.0
            return used, total, pct, temp
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return 0.0, 0.0, 0.0, 0.0


def _read_audit_events(db_file: Path) -> List[Dict[str, Any]]:
    """Lê eventos reais da tabela `audit_events` do SQLite."""
    if not db_file.exists():
        return []
    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT id, iteration, timestamp, source, strategy, dry_run, guard_allowed,
                   applied_json, skipped_json, errors_json, rolled_back, before_json, after_json
            FROM audit_events
            ORDER BY id ASC
            """
        ).fetchall()
        events: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            for jcol in ("applied_json", "skipped_json", "errors_json", "before_json", "after_json"):
                key = jcol.replace("_json", "")
                raw = item.pop(jcol, None)
                try:
                    item[key] = json.loads(raw) if raw else None
                except json.JSONDecodeError:
                    item[key] = raw
            events.append(item)
        return events
    finally:
        conn.close()


def _build_temp_config(tmp_dir: Path, cfg: PracticalConfig) -> Path:
    base_cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    base_cfg["training"]["initial_batch_size"] = cfg.initial_batch
    base_cfg["training"]["initial_grad_accum"] = cfg.initial_grad_accum
    base_cfg["training"]["offload_device"] = cfg.initial_offload
    base_cfg["orchestrator"]["hot_path_cooldown_s"] = cfg.hot_path_cooldown_s
    base_cfg["orchestrator"]["hot_path_min_delta"] = cfg.hot_path_min_delta
    base_cfg["orchestrator"]["llm_min_cycles"] = 999
    base_cfg["orchestrator"]["llm_max_cycles"] = 999
    base_cfg["logging"]["log_file"] = str(tmp_dir / "orchestrator.log")
    base_cfg["logging"]["history_file"] = str(tmp_dir / "decision_history.json")
    out = tmp_dir / "config.yaml"
    out.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")
    return out


def _run_progressive_competitor(
    start_delay_s: float,
    step_mb: int,
    interval_s: float,
    max_mb: int,
) -> None:
    """Alocador CUDA concorrente que cresce progressivamente e mantém blocos ativos."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA não disponível no alocador concorrente")

    blocks: List[torch.Tensor] = []
    allocated_mb = 0
    stop_event = threading.Event()

    def _watch_stdin() -> None:
        for _ in sys.stdin:
            break
        stop_event.set()

    threading.Thread(target=_watch_stdin, daemon=True).start()
    print("COMP_READY", flush=True)

    if start_delay_s > 0:
        stop_event.wait(start_delay_s)

    while not stop_event.is_set() and allocated_mb < max_mb:
        chunk = min(step_mb, max_mb - allocated_mb)
        try:
            blocks.append(torch.ones((chunk, 512, 512), dtype=torch.float32, device="cuda"))
            allocated_mb += chunk
        except torch.cuda.OutOfMemoryError:
            break

        for b in blocks:
            b[0, 0, 0] += 0.0001
        torch.cuda.synchronize()
        print(json.dumps({"event": "alloc", "competitor_mb": allocated_mb}), flush=True)
        stop_event.wait(interval_s)

    idx = 0
    while not stop_event.is_set():
        if blocks:
            blocks[idx % len(blocks)][0, 0, 0] += 0.0001
            torch.cuda.synchronize()
            idx += 1
        stop_event.wait(0.25)

    del blocks
    torch.cuda.empty_cache()


def _run_cooperative_trainer(
    state_file: Path,
    telemetry_file: Path,
    steps: int,
    initial_batch: int,
    initial_grad_accum: int,
    initial_offload: str,
    vram_fraction: Optional[float],
    mock: bool,
) -> None:
    """Treino PyTorch real cooperando com ParameterStore via arquivo a cada step."""
    current_params = (initial_batch, initial_grad_accum, initial_offload)

    if mock:
        print("TRAINER_READY", flush=True)
        for step in range(1, steps + 1):
            batch_size, grad_accum, offload = read_cooperative_params(state_file, current_params)
            current_params = (batch_size, grad_accum, offload)
            offload_active = offload != "disable"

            act_mb = (175.0 if offload_active else 285.0) * batch_size
            peak_mb = act_mb + 210.0
            # Simula latência realista + penalidade se offload CPU estiver ativo
            base_ms = 22.0 if offload_active else 14.5
            step_ms = base_ms * batch_size * grad_accum
            time.sleep(0.03)

            if vram_fraction is not None and peak_mb > (8151.0 * vram_fraction):
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "oom": True,
                            "step": step,
                            "batch_size": batch_size,
                            "grad_accum": grad_accum,
                            "offload_device": offload,
                            "samples": 0,
                            "step_ms": round(step_ms, 2),
                            "torch_alloc_mb": round(peak_mb, 1),
                            "torch_peak_mb": round(peak_mb, 1),
                            "error": f"Mock OOM: {peak_mb:.0f}MB > {8151.0 * vram_fraction:.0f}MB",
                        }
                    ),
                    flush=True,
                )
                return

            _atomic_write_json(
                telemetry_file,
                {
                    "step": step,
                    "batch_time": step_ms / 1000.0,
                    "throughput": (batch_size * grad_accum) / (step_ms / 1000.0),
                    "offload_active": offload_active,
                    "batch_size": batch_size,
                    "grad_accum": grad_accum,
                    "offload_device": offload,
                },
            )
            print(
                json.dumps(
                    {
                        "ok": True,
                        "oom": False,
                        "step": step,
                        "batch_size": batch_size,
                        "grad_accum": grad_accum,
                        "offload_device": offload,
                        "samples": batch_size * grad_accum,
                        "step_ms": round(step_ms, 2),
                        "torch_alloc_mb": round(peak_mb, 1),
                        "torch_peak_mb": round(peak_mb, 1),
                    }
                ),
                flush=True,
            )
        return

    import torch
    import torch.nn as nn

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA não disponível no trainer cooperativo")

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

    # Warmup cuDNN antes do step 1
    warm = torch.randn(1, 32, 256, 256, device="cuda")
    model(warm).pow(2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    del warm
    torch.cuda.empty_cache()

    print("TRAINER_READY", flush=True)
    prev_batch = initial_batch

    for step in range(1, steps + 1):
        batch_size, grad_accum, offload = read_cooperative_params(state_file, current_params)
        current_params = (batch_size, grad_accum, offload)
        offload_active = offload == "cpu"

        if batch_size != prev_batch:
            prev_batch = batch_size
            torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                x = torch.randn(batch_size, 32, 256, 256, device="cuda")
                if offload_active:
                    with torch.autograd.graph.save_on_cpu(pin_memory=True):
                        y = model(x)
                        loss = y.pow(2).mean() / grad_accum
                        loss.backward()
                else:
                    y = model(x)
                    loss = y.pow(2).mean() / grad_accum
                    loss.backward()
                del x, y, loss
            opt.step()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            samples = batch_size * grad_accum
            step_s = max(0.001, dt_ms / 1000.0)

            _atomic_write_json(
                telemetry_file,
                {
                    "step": step,
                    "batch_time": step_s,
                    "throughput": samples / step_s,
                    "offload_active": offload_active,
                    "batch_size": batch_size,
                    "grad_accum": grad_accum,
                    "offload_device": offload,
                },
            )
            print(
                json.dumps(
                    {
                        "ok": True,
                        "oom": False,
                        "step": step,
                        "batch_size": batch_size,
                        "grad_accum": grad_accum,
                        "offload_device": offload,
                        "samples": samples,
                        "step_ms": round(dt_ms, 2),
                        "torch_alloc_mb": round(torch.cuda.memory_allocated() / (1024**2), 1),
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
                        "offload_device": offload,
                        "samples": 0,
                        "step_ms": round(dt_ms, 2),
                        "torch_alloc_mb": round(torch.cuda.memory_allocated() / (1024**2), 1),
                        "torch_peak_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
                        "error": str(exc).splitlines()[0],
                    }
                ),
                flush=True,
            )
            return

    torch.cuda.empty_cache()


def run_practical_mode(
    mode: str,
    worker_python: str,
    cfg: PracticalConfig,
    mock: bool = False,
) -> Dict[str, Any]:
    """Executa uma corrida ao vivo (`without_orquestra` ou `with_orquestra_v4`)."""
    from loop_v4 import OrchestratorV4

    use_orchestrator = mode == "with_orquestra_v4"
    script_path = Path(__file__).resolve()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        state_file = tmp_dir / "parameter_state.json"
        telemetry_file = tmp_dir / "trainer_telemetry.json"
        db_file = tmp_dir / "decision_history.db"

        # Estado inicial compartilhado pelo ParameterStore antes do step 1
        _atomic_write_json(
            state_file,
            {
                "batch_size": cfg.initial_batch,
                "gradient_accumulation_steps": cfg.initial_grad_accum,
                "precision": "bf16",
                "offload_device": cfg.initial_offload,
                "prefetch_size": 4,
                "cache_size": 64,
                "scheduling_strategy": "cosine",
                "last_modified": time.time(),
                "iteration_origin": 0,
            },
        )
        _atomic_write_json(
            telemetry_file,
            {
                "step": 0,
                "batch_time": 0.18,
                "throughput": float(cfg.initial_batch) / 0.18,
                "offload_active": cfg.initial_offload != "disable",
            },
        )

        orch: Optional[OrchestratorV4] = None
        orch_stop = threading.Event()
        orch_thread: Optional[threading.Thread] = None
        orch_errors: List[str] = []

        if use_orchestrator:
            cfg_path = _build_temp_config(tmp_dir, cfg)
            orch = OrchestratorV4(
                config_path=str(cfg_path),
                dry_run=False,
                session_file=str(tmp_dir / "session.json"),
                metrics_file=str(tmp_dir / "metrics.prom"),
                traces_dir=str(tmp_dir / "traces"),
                history_file=str(tmp_dir / "decision_history.json"),
                db_file=str(db_file),
                state_file=str(state_file),
                policy_file=str(tmp_dir / "policy.json"),
                timeline_file=str(tmp_dir / "timeline.json"),
                llm_client=LocalNoOpLLMClient(),
            )

            def _read_trainer_metrics() -> Tuple[float, float, bool]:
                try:
                    tdata = json.loads(telemetry_file.read_text(encoding="utf-8"))
                    return (
                        float(tdata.get("batch_time", 0.2)),
                        float(tdata.get("throughput", 10.0)),
                        bool(tdata.get("offload_active", False)),
                    )
                except Exception:
                    return 0.2, 10.0, False

            orch.set_metric_callback(_read_trainer_metrics)

        trainer_cmd = [
            worker_python,
            str(script_path),
            "--internal-trainer",
            "--state-file",
            str(state_file),
            "--telemetry-file",
            str(telemetry_file),
            "--steps",
            str(cfg.steps),
            "--initial-batch",
            str(cfg.initial_batch),
            "--initial-grad-accum",
            str(cfg.initial_grad_accum),
            "--initial-offload",
            cfg.initial_offload,
        ]
        if cfg.vram_fraction is not None:
            trainer_cmd.extend(["--vram-fraction", str(cfg.vram_fraction)])
        if mock:
            trainer_cmd.append("--mock")

        trainer = subprocess.Popen(
            trainer_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        competitor: Optional[subprocess.Popen] = None
        if not mock and cfg.competitor_max_mb > 0:
            comp_cmd = [
                worker_python,
                str(script_path),
                "--internal-competitor",
                "--competitor-start-delay",
                str(cfg.competitor_start_delay_s),
                "--competitor-step-mb",
                str(cfg.competitor_step_mb),
                "--competitor-interval",
                str(cfg.competitor_interval_s),
                "--competitor-max-mb",
                str(cfg.competitor_max_mb),
            ]
            competitor = subprocess.Popen(
                comp_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )

        peak_dev_mb = 0.0
        peak_dev_pct = 0.0
        peak_temp_c = 0.0
        stop_sampler = threading.Event()
        competitor_events: List[Dict[str, Any]] = []

        def _nvml_watcher() -> None:
            nonlocal peak_dev_mb, peak_dev_pct, peak_temp_c
            while not stop_sampler.is_set():
                if not mock:
                    used, _, pct, temp = _probe_nvml_mb()
                    peak_dev_mb = max(peak_dev_mb, used)
                    peak_dev_pct = max(peak_dev_pct, pct)
                    peak_temp_c = max(peak_temp_c, temp)
                stop_sampler.wait(0.08)

        def _comp_reader() -> None:
            if competitor is None or competitor.stdout is None:
                return
            for line in competitor.stdout:
                txt = line.strip()
                if txt.startswith("{"):
                    try:
                        competitor_events.append(json.loads(txt))
                    except Exception:
                        pass

        watcher = threading.Thread(target=_nvml_watcher, daemon=True)
        watcher.start()

        error_message: Optional[str] = None
        step_records: List[Dict[str, Any]] = []
        t_start: Optional[float] = None

        try:
            ready_tr = trainer.stdout.readline() if trainer.stdout else ""
            if "TRAINER_READY" not in ready_tr:
                err = trainer.stderr.read() if trainer.stderr else ""
                raise RuntimeError(f"Trainer failed to start: {ready_tr!r} {err!r}")

            if competitor is not None:
                ready_comp = competitor.stdout.readline() if competitor.stdout else ""
                if "COMP_READY" not in ready_comp:
                    err = competitor.stderr.read() if competitor.stderr else ""
                    raise RuntimeError(f"Competitor failed to start: {ready_comp!r} {err!r}")
                threading.Thread(target=_comp_reader, daemon=True).start()

            if use_orchestrator and orch is not None:
                def _live_orch_loop() -> None:
                    while not orch_stop.is_set():
                        try:
                            if mock:
                                # Em modo --mock injeta pressão progressiva simulada no coletor
                                step_now = 0
                                try:
                                    step_now = int(
                                        json.loads(telemetry_file.read_text(encoding="utf-8")).get("step", 0)
                                    )
                                except Exception:
                                    step_now = 0
                                sim_vram = min(98.5, 62.0 + step_now * 4.2)
                                orch._collector._injected.update(
                                    {
                                        "vram_percent": sim_vram,
                                        "vram_used_gb": round(sim_vram * 0.08, 2),
                                        "gpu_util": 92.0,
                                        "ram_percent": 58.0,
                                    }
                                )
                            orch._run_cycle()
                        except Exception as exc:
                            orch_errors.append(str(exc))
                        orch_stop.wait(cfg.orch_interval_s)

                orch_thread = threading.Thread(target=_live_orch_loop, daemon=True)
                orch_thread.start()

            t_start = time.perf_counter()
            assert trainer.stdout is not None
            for line in trainer.stdout:
                txt = line.strip()
                if not txt.startswith("{"):
                    continue
                rec = json.loads(txt)
                if not mock:
                    used, _, pct, temp = _probe_nvml_mb()
                    rec["nvml_used_mb"] = round(used, 1)
                    rec["nvml_percent"] = round(pct, 2)
                    rec["temp_c"] = round(temp, 1)
                    peak_dev_mb = max(peak_dev_mb, used)
                    peak_dev_pct = max(peak_dev_pct, pct)
                    peak_temp_c = max(peak_temp_c, temp)
                step_records.append(rec)
                if rec.get("oom"):
                    error_message = str(rec.get("error", "CUDA OutOfMemoryError"))
                    break

            rc = trainer.wait(timeout=15)
            if rc != 0 and not error_message:
                err = trainer.stderr.read() if trainer.stderr else ""
                error_message = f"Trainer exited with code {rc}: {err.strip()}"
        except Exception as exc:
            error_message = str(exc)
        finally:
            total_time_s = (time.perf_counter() - t_start) if t_start is not None else 0.0
            orch_stop.set()
            if orch_thread is not None:
                orch_thread.join(timeout=5)
            stop_sampler.set()
            watcher.join(timeout=2)

            if trainer.poll() is None:
                trainer.kill()
                trainer.wait(timeout=5)
            if competitor is not None:
                try:
                    if competitor.stdin and not competitor.stdin.closed:
                        competitor.stdin.write("stop\n")
                        competitor.stdin.flush()
                        competitor.stdin.close()
                except Exception:
                    pass
                try:
                    competitor.wait(timeout=5)
                except Exception:
                    competitor.kill()
                    competitor.wait(timeout=5)

            audit_events = _read_audit_events(db_file)
            collector_avg_ms = 0.0
            orch_stats: Dict[str, Any] = {}
            if orch is not None:
                collector_avg_ms = float(orch._collector.overhead_stats().get("avg_ms", 0.0))
                orch_stats = {
                    "cycles": orch.stats.iteration,
                    "hot_path_actions": orch.stats.hot_path_actions,
                    "emergencies": orch.stats.emergencies,
                    "applied": orch.stats.total_applied,
                    "skipped": orch.stats.total_skipped,
                    "errors": orch.stats.total_errors,
                    "llm_calls": orch.stats.llm_calls,
                    "confidence_skips": orch.stats.confidence_skips,
                    "final_store_params": orch._store.current.to_dict(),
                }
                orch._collector.shutdown()

        if not mock:
            time.sleep(1.0)

        ok_steps = [r for r in step_records if r.get("ok")]
        oom_events = sum(1 for r in step_records if r.get("oom"))
        latencies = [float(r["step_ms"]) for r in ok_steps]
        total_samples = sum(int(r["samples"]) for r in ok_steps)
        status = "oom_error" if oom_events > 0 else ("error" if error_message else "ok")

        last_ok = ok_steps[-1] if ok_steps else {}
        return {
            "mode": mode,
            "status": status,
            "steps_target": cfg.steps,
            "steps_completed": len(ok_steps),
            "oom_events": oom_events,
            "total_samples": total_samples,
            "total_time_s": round(total_time_s, 4),
            "mean_step_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p95_step_ms": round(_percentile(latencies, 95.0), 2),
            "max_step_ms": round(max(latencies), 2) if latencies else 0.0,
            "throughput_samples_s": round(total_samples / total_time_s, 2) if total_time_s > 0 else 0.0,
            "peak_worker_alloc_mb": round(max((float(r.get("torch_peak_mb", 0.0)) for r in step_records), default=0.0), 1),
            "final_worker_alloc_mb": round(float(last_ok.get("torch_peak_mb", 0.0)), 1),
            "peak_device_vram_mb": round(peak_dev_mb, 1),
            "peak_device_vram_percent": round(peak_dev_pct, 2),
            "peak_temp_c": round(peak_temp_c, 1),
            "final_batch_size": int(last_ok.get("batch_size", cfg.initial_batch)),
            "final_grad_accum": int(last_ok.get("grad_accum", cfg.initial_grad_accum)),
            "final_offload": str(last_ok.get("offload_device", cfg.initial_offload)),
            "collector_avg_ms": round(collector_avg_ms, 2),
            "orch_stats": orch_stats,
            "orch_errors": orch_errors,
            "audit_events": audit_events,
            "competitor_max_reached_mb": max((int(e.get("competitor_mb", 0)) for e in competitor_events), default=0),
            "error_message": error_message,
            "step_history": step_records,
        }


def capture_desktop_snapshot(samples: int = 3, interval_s: float = 0.6) -> Dict[str, Any]:
    """
    Cenário secundário: observa passivamente o workload real do desktop.
    Nenhuma mudança é aplicada em processos de terceiros (somente leitura).
    """
    from monitor.state_collector import StateCollector

    collector = StateCollector(config_path=str(REPO_ROOT / "config.yaml"), collect_processes=True)
    readings = []
    try:
        for i in range(samples):
            st = collector.collect()
            readings.append(
                {
                    "sample": i + 1,
                    "vram_used_gb": st.vram_used_gb,
                    "vram_total_gb": st.vram_total_gb,
                    "vram_percent": st.vram_percent,
                    "gpu_util": st.gpu_util,
                    "ram_percent": st.ram_percent,
                    "temperature_c": st.temperature_c,
                    "workload": st.workload_name,
                    "workload_confidence": st.workload_confidence,
                    "dominant_process": st.dominant_process,
                    "top_processes": st.processes[:5],
                    "collector_overhead_ms": st.collector_overhead_ms,
                }
            )
            if i + 1 < samples:
                time.sleep(interval_s)
    finally:
        collector.shutdown()

    latest = readings[-1]
    return {
        "read_only_observation": True,
        "external_process_control": False,
        "note": (
            "Orquestra apenas observa e classifica processos de terceiros via NVML/PDH/psutil; "
            "parâmetros de treino só têm efeito em workloads cooperantes que leem ParameterStore."
        ),
        "latest": latest,
        "samples": readings,
    }


def _collect_env(worker_python: str, mock: bool) -> Dict[str, Any]:
    used, total, _, _ = _probe_nvml_mb() if not mock else (0.0, 8151.0, 0.0, 0.0)
    gpu_name = "Mock GPU" if mock else "unknown"
    driver = "mock" if mock else "unknown"
    torch_ver = "mock" if mock else "unknown"
    if not mock:
        try:
            import pynvml

            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(h)
            gpu_name = name.decode() if isinstance(name, bytes) else str(name)
            drv = pynvml.nvmlSystemGetDriverVersion()
            driver = drv.decode() if isinstance(drv, bytes) else str(drv)
            pynvml.nvmlShutdown()
        except Exception:
            pass
        try:
            torch_ver = subprocess.check_output(
                [worker_python, "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"],
                text=True,
                timeout=15,
            ).strip()
        except Exception as exc:
            torch_ver = f"error: {exc}"
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "gpu_name": gpu_name,
        "vram_total_mb": round(total, 1),
        "nvidia_driver": driver,
        "torch_version": torch_ver,
        "worker_python": worker_python,
        "mock": mock,
    }


def has_runtime_error(report: Dict[str, Any]) -> bool:
    for key in ("without_orquestra", "with_orquestra_v4"):
        if report.get(key, {}).get("status") == "error":
            return True
    return False


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Teste prático real com treino PyTorch cooperando com ParameterStore + OrchestratorV4")
    p.add_argument("--worker-python", default=sys.executable)
    p.add_argument("--steps", type=int, default=18)
    p.add_argument("--initial-batch", type=int, default=12)
    p.add_argument("--initial-grad-accum", type=int, default=1)
    p.add_argument("--initial-offload", choices=["disable", "cpu"], default="disable")
    p.add_argument("--vram-fraction", type=float, default=None)
    p.add_argument("--competitor-start-delay", type=float, default=1.5)
    p.add_argument("--competitor-step-mb", type=int, default=512)
    p.add_argument("--competitor-interval", type=float, default=0.65)
    p.add_argument("--competitor-max-mb", type=int, default=4096)
    p.add_argument("--orch-interval", type=float, default=0.45)
    p.add_argument("--hot-path-cooldown", type=float, default=0.8)
    p.add_argument("--desktop-snapshot", action="store_true", help="Executa apenas observação passiva de workload real no desktop")
    p.add_argument("--include-desktop-snapshot", action="store_true", help="Inclui observação do desktop junto ao relatório")
    p.add_argument("--json-out", default=None)
    p.add_argument("--mock", action="store_true")

    # Flags internas de subprocesso
    p.add_argument("--internal-trainer", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--internal-competitor", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--state-file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--telemetry-file", default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if args.internal_competitor:
        _run_progressive_competitor(
            start_delay_s=args.competitor_start_delay,
            step_mb=args.competitor_step_mb,
            interval_s=args.competitor_interval,
            max_mb=args.competitor_max_mb,
        )
        return 0

    if args.internal_trainer:
        assert args.state_file and args.telemetry_file
        _run_cooperative_trainer(
            state_file=Path(args.state_file),
            telemetry_file=Path(args.telemetry_file),
            steps=args.steps,
            initial_batch=args.initial_batch,
            initial_grad_accum=args.initial_grad_accum,
            initial_offload=args.initial_offload,
            vram_fraction=args.vram_fraction,
            mock=args.mock,
        )
        return 0

    if args.desktop_snapshot:
        snap = capture_desktop_snapshot()
        print(json.dumps(snap, indent=2, ensure_ascii=False))
        if args.json_out:
            out = Path(args.json_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0

    cfg = PracticalConfig(
        steps=args.steps,
        initial_batch=args.initial_batch,
        initial_grad_accum=args.initial_grad_accum,
        initial_offload=args.initial_offload,
        vram_fraction=args.vram_fraction,
        competitor_start_delay_s=args.competitor_start_delay,
        competitor_step_mb=args.competitor_step_mb,
        competitor_interval_s=args.competitor_interval,
        competitor_max_mb=args.competitor_max_mb,
        orch_interval_s=args.orch_interval,
        hot_path_cooldown_s=args.hot_path_cooldown,
    )

    baseline = run_practical_mode("without_orquestra", args.worker_python, cfg, mock=args.mock)
    orchestrated = run_practical_mode("with_orquestra_v4", args.worker_python, cfg, mock=args.mock)

    report: Dict[str, Any] = {
        "environment": _collect_env(args.worker_python, mock=args.mock),
        "config": asdict(cfg),
        "without_orquestra": baseline,
        "with_orquestra_v4": orchestrated,
    }
    if args.include_desktop_snapshot:
        report["desktop_snapshot"] = capture_desktop_snapshot()

    print(f"GPU: {report['environment']['gpu_name']} | Driver: {report['environment']['nvidia_driver']} | PyTorch: {report['environment']['torch_version']}")
    for k in ("without_orquestra", "with_orquestra_v4"):
        r = report[k]
        print(
            f"  {k:18s}: status={r['status']} steps={r['steps_completed']}/{r['steps_target']} "
            f"oom={r['oom_events']} time={r['total_time_s']}s mean={r['mean_step_ms']}ms "
            f"p95={r['p95_step_ms']}ms max={r['max_step_ms']}ms thr={r['throughput_samples_s']}/s "
            f"peak_worker={r['peak_worker_alloc_mb']}MB final_worker={r['final_worker_alloc_mb']}MB "
            f"final=({r['final_batch_size']},{r['final_grad_accum']},{r['final_offload']}) "
            f"audit={len(r['audit_events'])}"
        )
        if r.get("error_message"):
            print(f"    error: {r['error_message']}")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return 1 if has_runtime_error(report) else 0


if __name__ == "__main__":
    raise SystemExit(main())
