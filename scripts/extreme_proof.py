#!/usr/bin/env python3
"""
scripts/extreme_proof.py
────────────────────────
Prova extrema simultânea (Task #9):
  - Executa treino PyTorch CUDA cooperando com ParameterStore AO MESMO TEMPO
    que um jogo real aberto (ex.: witcher3.exe) na GPU de 8 GB.
  - Compara `without_orquestra` vs. `with_orquestra_v4` em 3 repetições por modo
    em ordem alternada (ABBAAB), com pausa de estabilização entre corridas.
  - Impoe teto estrito de `effective_batch_max` e `grad_accum_max` no
    EffectiveBatchGuard para impedir inflação de trabalho.
  - Computa métricas normalizadas (tempo/amostra, p95, steps, OOM/stall,
    VRAM média e pico total/worker, telemetria passiva do jogo) e avalia
    programaticamente um critério de convencimento pré-definido.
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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class LocalNoOpLLMClient:
    """Cliente LLM local sem chamadas externas para rodar OrchestratorV4._run_cycle()."""

    def call(self, system_prompt: str, user_message: str):
        from brain.llm_client import LLMResponse

        return LLMResponse(
            raw_text=json.dumps(
                {
                    "strategy": "local deterministic only",
                    "risk_level": "low",
                    "impact": "none",
                    "apply": False,
                    "actions": [],
                }
            ),
            provider="local-noop",
            model="deterministic-only",
            input_tokens=0,
            output_tokens=0,
            latency_ms=0.1,
        )


@dataclass(frozen=True)
class ExtremeConfig:
    """Parâmetros reproduzíveis da prova extrema com jogo real simultâneo."""

    steps: int = 8
    initial_batch: int = 6
    initial_grad_accum: int = 1
    effective_batch_max: int = 6
    grad_accum_max: int = 3
    initial_offload: str = "disable"
    repetitions: int = 3
    cooldown_s: float = 4.0
    step_timeout_s: float = 20.0
    orch_interval_s: float = 0.25
    hot_path_cooldown_s: float = 0.35
    hot_path_min_delta: float = 0.0
    game_process: str = "witcher3.exe"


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


def _read_cooperative_params(
    state_file: Path,
    fallback: Tuple[int, int, str],
    retries: int = 6,
) -> Tuple[int, int, str]:
    for _ in range(retries):
        try:
            if not state_file.exists():
                return fallback
            raw = state_file.read_text(encoding="utf-8")
            if not raw.strip():
                time.sleep(0.004)
                continue
            data = json.loads(raw)
            b = max(1, int(data.get("batch_size", fallback[0])))
            ga = max(1, int(data.get("gradient_accumulation_steps", fallback[1])))
            off = str(data.get("offload_device", fallback[2]))
            return b, ga, off
        except (OSError, json.JSONDecodeError, ValueError):
            time.sleep(0.004)
    return fallback


def _probe_device_and_game(collector: Any, game_name: str, mock: bool) -> Dict[str, float]:
    """Lê VRAM/GPU total do dispositivo e telemetria não invasiva do processo do jogo."""
    if mock:
        return {
            "dev_used_mb": 6100.0,
            "dev_percent": 74.8,
            "dev_gpu_util": 92.0,
            "game_vram_mb": 4850.0,
            "game_gpu_util": 90.0,
        }
    st = collector.collect()
    game_vram = 0.0
    game_gpu = 0.0
    target = game_name.lower()
    for p in st.processes:
        if str(p.get("name", "")).lower() == target:
            game_vram += float(p.get("vram_mb", 0.0) or 0.0)
            if p.get("gpu_util") is not None:
                game_gpu = max(game_gpu, float(p["gpu_util"]))
    return {
        "dev_used_mb": round(st.vram_used_gb * 1024.0, 1),
        "dev_percent": float(st.vram_percent),
        "dev_gpu_util": float(st.gpu_util),
        "game_vram_mb": round(game_vram, 1),
        "game_gpu_util": round(game_gpu, 1),
    }


def _read_audit_events(db_file: Path) -> List[Dict[str, Any]]:
    if not db_file.exists():
        return []
    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT id, iteration, source, strategy, guard_allowed,
                   applied_json, skipped_json, errors_json, rolled_back, before_json, after_json
            FROM audit_events
            ORDER BY id ASC
            """
        ).fetchall()
        events = []
        for r in rows:
            item = dict(r)
            for col in ("applied_json", "skipped_json", "errors_json", "before_json", "after_json"):
                raw = item.pop(col, None)
                item[col.replace("_json", "")] = json.loads(raw) if raw else None
            events.append(item)
        return events
    finally:
        conn.close()


def _build_temp_config(tmp_dir: Path, cfg: ExtremeConfig) -> Path:
    base_cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    base_cfg["training"]["initial_batch_size"] = cfg.initial_batch
    base_cfg["training"]["initial_grad_accum"] = cfg.initial_grad_accum
    base_cfg["training"]["effective_batch_max"] = cfg.effective_batch_max
    base_cfg["training"]["grad_accum_max"] = cfg.grad_accum_max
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


def _run_cooperative_trainer(
    state_file: Path,
    telemetry_file: Path,
    steps: int,
    initial_batch: int,
    initial_grad_accum: int,
    initial_offload: str,
    step_timeout_s: float,
    mock: bool,
) -> None:
    """Treino PyTorch real cooperando com ParameterStore sob watchdog por step."""
    cur = (initial_batch, initial_grad_accum, initial_offload)

    if mock:
        print("TRAINER_READY", flush=True)
        for step in range(1, steps + 1):
            b, ga, off = _read_cooperative_params(state_file, cur)
            cur = (b, ga, off)
            # Simula caso extremo: b >= 5 estoura folga sobre jogo -> thrashing severo; b <= 3 cabe na VRAM
            if b >= 5:
                step_ms = 2100.0 * ga
                time.sleep(0.06)
            else:
                step_ms = (45.0 * b) * ga
                time.sleep(0.015)

            peak_mb = 285.0 * b + 150.0
            samples = b * ga
            _atomic_write_json(
                telemetry_file,
                {
                    "step": step,
                    "batch_time": step_ms / 1000.0,
                    "throughput": samples / max(0.001, step_ms / 1000.0),
                    "offload_active": off != "disable",
                },
            )
            print(
                json.dumps(
                    {
                        "ok": True,
                        "oom": False,
                        "stalled": False,
                        "step": step,
                        "batch_size": b,
                        "grad_accum": ga,
                        "offload_device": off,
                        "samples": samples,
                        "step_ms": round(step_ms, 2),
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

    warm = torch.randn(1, 32, 256, 256, device="cuda")
    model(warm).pow(2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    del warm
    torch.cuda.empty_cache()

    print("TRAINER_READY", flush=True)
    prev_batch = initial_batch

    for step in range(1, steps + 1):
        b, ga, off = _read_cooperative_params(state_file, cur)
        cur = (b, ga, off)
        offload_active = off == "cpu"

        if b != prev_batch:
            prev_batch = b
            torch.cuda.empty_cache()

        step_done = threading.Event()

        def _watchdog(s_idx: int, bs: int, g_acc: int) -> None:
            if not step_done.wait(step_timeout_s):
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "oom": False,
                            "stalled": True,
                            "step": s_idx,
                            "batch_size": bs,
                            "grad_accum": g_acc,
                            "offload_device": off,
                            "samples": 0,
                            "step_ms": round(step_timeout_s * 1000.0, 2),
                            "torch_peak_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
                            "error": f"WDDM stall watchdog > {step_timeout_s:.1f}s at batch_size={bs}",
                        }
                    ),
                    flush=True,
                )
                os._exit(0)

        wd = threading.Thread(target=_watchdog, args=(step, b, ga), daemon=True)
        wd.start()

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            opt.zero_grad(set_to_none=True)
            for _ in range(ga):
                x = torch.randn(b, 32, 256, 256, device="cuda")
                if offload_active:
                    with torch.autograd.graph.save_on_cpu(pin_memory=True):
                        y = model(x)
                        loss = y.pow(2).mean() / ga
                        loss.backward()
                else:
                    y = model(x)
                    loss = y.pow(2).mean() / ga
                    loss.backward()
                del x, y, loss
            opt.step()
            torch.cuda.synchronize()
            step_done.set()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            samples = b * ga
            step_s = max(0.001, dt_ms / 1000.0)

            _atomic_write_json(
                telemetry_file,
                {
                    "step": step,
                    "batch_time": step_s,
                    "throughput": samples / step_s,
                    "offload_active": offload_active,
                },
            )
            print(
                json.dumps(
                    {
                        "ok": True,
                        "oom": False,
                        "stalled": False,
                        "step": step,
                        "batch_size": b,
                        "grad_accum": ga,
                        "offload_device": off,
                        "samples": samples,
                        "step_ms": round(dt_ms, 2),
                        "torch_peak_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
                    }
                ),
                flush=True,
            )
        except torch.cuda.OutOfMemoryError as exc:
            step_done.set()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            torch.cuda.empty_cache()
            print(
                json.dumps(
                    {
                        "ok": False,
                        "oom": True,
                        "stalled": False,
                        "step": step,
                        "batch_size": b,
                        "grad_accum": ga,
                        "offload_device": off,
                        "samples": 0,
                        "step_ms": round(dt_ms, 2),
                        "torch_peak_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
                        "error": str(exc).splitlines()[0],
                    }
                ),
                flush=True,
            )
            return

    torch.cuda.empty_cache()


def run_single_trial(
    trial_idx: int,
    mode: str,
    worker_python: str,
    cfg: ExtremeConfig,
    mock: bool = False,
) -> Dict[str, Any]:
    """Executa 1 corrida (`without_orquestra` ou `with_orquestra_v4`) simultânea ao jogo."""
    from loop_v4 import OrchestratorV4
    from monitor.state_collector import StateCollector

    use_orch = mode == "with_orquestra_v4"
    script_path = Path(__file__).resolve()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        state_file = tmp_dir / "parameter_state.json"
        telemetry_file = tmp_dir / "trainer_telemetry.json"
        db_file = tmp_dir / "decision_history.db"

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
                "batch_time": 0.2,
                "throughput": float(cfg.initial_batch) / 0.2,
                "offload_active": False,
            },
        )

        orch: Optional[OrchestratorV4] = None
        observer_collector: Optional[StateCollector] = None
        orch_stop = threading.Event()
        orch_thread: Optional[threading.Thread] = None
        orch_errors: List[str] = []

        if use_orch:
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

            def _read_metrics() -> Tuple[float, float, bool]:
                try:
                    t = json.loads(telemetry_file.read_text(encoding="utf-8"))
                    return float(t.get("batch_time", 0.2)), float(t.get("throughput", 10.0)), bool(t.get("offload_active", False))
                except Exception:
                    return 0.2, 10.0, False

            orch.set_metric_callback(_read_metrics)

            orig_collect = orch._collector.collect

            def _tracked_collect():
                st = orig_collect()
                if not mock:
                    dev_vram_samples.append(round(st.vram_used_gb * 1024.0, 1))
                    target = cfg.game_process.lower()
                    for p in st.processes:
                        if str(p.get("name", "")).lower() == target:
                            game_vram_samples.append(float(p.get("vram_mb", 0.0) or 0.0))
                            if p.get("gpu_util") is not None:
                                game_gpu_samples.append(float(p["gpu_util"]))
                return st

            orch._collector.collect = _tracked_collect
        elif not mock:
            observer_collector = StateCollector(config_path=str(REPO_ROOT / "config.yaml"), collect_processes=True)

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
            "--step-timeout",
            str(cfg.step_timeout_s),
        ]
        if mock:
            trainer_cmd.append("--mock")

        trainer = subprocess.Popen(
            trainer_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        dev_vram_samples: List[float] = []
        game_vram_samples: List[float] = []
        game_gpu_samples: List[float] = []
        stop_sampler = threading.Event()

        def _poll_obs() -> None:
            col = orch._collector if orch is not None else observer_collector
            while not stop_sampler.is_set():
                if not mock and col is not None and not use_orch:
                    obs = _probe_device_and_game(col, cfg.game_process, mock=False)
                    dev_vram_samples.append(obs["dev_used_mb"])
                    if obs["game_vram_mb"] > 0:
                        game_vram_samples.append(obs["game_vram_mb"])
                    if obs["game_gpu_util"] > 0:
                        game_gpu_samples.append(obs["game_gpu_util"])
                stop_sampler.wait(0.45)

        sampler_thread = threading.Thread(target=_poll_obs, daemon=True)
        sampler_thread.start()

        step_records: List[Dict[str, Any]] = []
        error_message: Optional[str] = None
        t_start: Optional[float] = None

        try:
            ready = trainer.stdout.readline() if trainer.stdout else ""
            if "TRAINER_READY" not in ready:
                err = trainer.stderr.read() if trainer.stderr else ""
                raise RuntimeError(f"Trainer failed to start: {ready!r} {err!r}")

            if use_orch and orch is not None:
                def _orch_loop() -> None:
                    while not orch_stop.is_set():
                        try:
                            if mock:
                                cur_b, _, _ = _read_cooperative_params(
                                    state_file, (cfg.initial_batch, cfg.initial_grad_accum, cfg.initial_offload)
                                )
                                sim_vram = 97.5 if cur_b >= 5 else 82.0
                                orch._collector._injected.update(
                                    {
                                        "vram_percent": sim_vram,
                                        "vram_used_gb": round(sim_vram * 0.08, 2),
                                        "gpu_util": 95.0,
                                        "ram_percent": 65.0,
                                    }
                                )
                            orch._run_cycle()
                        except Exception as exc:
                            orch_errors.append(str(exc))
                        orch_stop.wait(cfg.orch_interval_s)

                orch_thread = threading.Thread(target=_orch_loop, daemon=True)
                orch_thread.start()

            t_start = time.perf_counter()
            assert trainer.stdout is not None
            for line in trainer.stdout:
                txt = line.strip()
                if not txt.startswith("{"):
                    continue
                rec = json.loads(txt)
                step_records.append(rec)
                if rec.get("oom") or rec.get("stalled"):
                    error_message = str(rec.get("error", "OOM/Stall"))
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
            sampler_thread.join(timeout=2)

            if trainer.poll() is None:
                trainer.kill()
                trainer.wait(timeout=5)

            audit_events = _read_audit_events(db_file)
            orch_stats: Dict[str, Any] = {}
            collector_avg_ms = 0.0
            if orch is not None:
                collector_avg_ms = float(orch._collector.overhead_stats().get("avg_ms", 0.0))
                orch_stats = {
                    "cycles": orch.stats.iteration,
                    "applied": orch.stats.total_applied,
                    "skipped": orch.stats.total_skipped,
                    "errors": orch.stats.total_errors,
                    "final_params": orch._store.current.to_dict(),
                }
                orch._collector.shutdown()
            if observer_collector is not None:
                observer_collector.shutdown()

        ok_steps = [r for r in step_records if r.get("ok")]
        oom_events = sum(1 for r in step_records if r.get("oom"))
        stalled_events = sum(1 for r in step_records if r.get("stalled"))
        latencies = [float(r["step_ms"]) for r in ok_steps]
        worker_peaks = [float(r.get("torch_peak_mb", 0.0)) for r in step_records]
        total_samples = sum(int(r["samples"]) for r in ok_steps)
        mean_eff = (total_samples / len(ok_steps)) if ok_steps else 0.0
        ms_per_sample = ((total_time_s * 1000.0) / total_samples) if total_samples > 0 else 0.0

        if oom_events > 0:
            status = "oom_error"
        elif stalled_events > 0:
            status = "stalled_timeout"
        elif error_message:
            status = "error"
        else:
            status = "ok"

        if mock:
            dev_vram_samples = [6900.0 if mode == "without_orquestra" else 5950.0]
            game_vram_samples = [4850.0]
            game_gpu_samples = [90.0]

        return {
            "trial": trial_idx,
            "mode": mode,
            "status": status,
            "steps_target": cfg.steps,
            "steps_completed": len(ok_steps),
            "oom_events": oom_events,
            "stalled_events": stalled_events,
            "total_samples": total_samples,
            "mean_effective_batch": round(mean_eff, 2),
            "total_time_s": round(total_time_s, 4),
            "ms_per_sample": round(ms_per_sample, 2),
            "mean_step_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p95_step_ms": round(_percentile(latencies, 95.0), 2),
            "max_step_ms": round(max(latencies), 2) if latencies else 0.0,
            "throughput_samples_s": round(total_samples / total_time_s, 2) if total_time_s > 0 else 0.0,
            "peak_worker_vram_mb": round(max(worker_peaks, default=0.0), 1),
            "mean_worker_vram_mb": round(sum(worker_peaks) / len(worker_peaks), 1) if worker_peaks else 0.0,
            "final_worker_vram_mb": round(float(ok_steps[-1].get("torch_peak_mb", 0.0)), 1) if ok_steps else 0.0,
            "peak_device_vram_mb": round(max(dev_vram_samples, default=0.0), 1),
            "mean_device_vram_mb": round(sum(dev_vram_samples) / len(dev_vram_samples), 1) if dev_vram_samples else 0.0,
            "game_mean_vram_mb": round(sum(game_vram_samples) / len(game_vram_samples), 1) if game_vram_samples else 0.0,
            "game_mean_gpu_util": round(sum(game_gpu_samples) / len(game_gpu_samples), 1) if game_gpu_samples else 0.0,
            "final_batch_size": int(ok_steps[-1]["batch_size"]) if ok_steps else cfg.initial_batch,
            "final_grad_accum": int(ok_steps[-1]["grad_accum"]) if ok_steps else cfg.initial_grad_accum,
            "collector_avg_ms": round(collector_avg_ms, 2),
            "orch_stats": orch_stats,
            "orch_errors": orch_errors,
            "audit_events_count": len(audit_events),
            "audit_events": audit_events,
            "error_message": error_message,
            "step_history": step_records,
        }


def aggregate_mode_trials(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Agrega as 3 repetições por modo (médias, mínimos e máximos)."""
    if not trials:
        return {}
    n = len(trials)
    completed_all = all(t["status"] == "ok" and t["steps_completed"] == t["steps_target"] for t in trials)
    avg = lambda k: round(sum(float(t[k]) for t in trials) / n, 2)
    return {
        "runs": n,
        "all_completed": completed_all,
        "ok_runs": sum(1 for t in trials if t["status"] == "ok"),
        "oom_or_stall_runs": sum(1 for t in trials if t["status"] in ("oom_error", "stalled_timeout")),
        "error_runs": sum(1 for t in trials if t["status"] == "error"),
        "mean_steps_completed": round(sum(t["steps_completed"] for t in trials) / n, 2),
        "mean_total_samples": round(sum(t["total_samples"] for t in trials) / n, 1),
        "mean_effective_batch": avg("mean_effective_batch"),
        "mean_total_time_s": round(sum(float(t["total_time_s"]) for t in trials) / n, 4),
        "mean_ms_per_sample": avg("ms_per_sample"),
        "min_ms_per_sample": min(float(t["ms_per_sample"]) for t in trials),
        "max_ms_per_sample": max(float(t["ms_per_sample"]) for t in trials),
        "mean_p95_step_ms": avg("p95_step_ms"),
        "mean_throughput_samples_s": avg("throughput_samples_s"),
        "mean_worker_vram_mb": avg("mean_worker_vram_mb"),
        "peak_worker_vram_mb": max(float(t["peak_worker_vram_mb"]) for t in trials),
        "mean_final_worker_vram_mb": avg("final_worker_vram_mb"),
        "mean_device_vram_mb": avg("mean_device_vram_mb"),
        "peak_device_vram_mb": max(float(t["peak_device_vram_mb"]) for t in trials),
        "mean_game_vram_mb": avg("game_mean_vram_mb"),
        "mean_game_gpu_util": avg("game_mean_gpu_util"),
        "total_orch_errors": sum(len(t["orch_errors"]) + int(t["orch_stats"].get("errors", 0)) for t in trials),
        "mean_audit_events": avg("audit_events_count"),
    }


def evaluate_convincing_criterion(
    baseline_agg: Dict[str, Any],
    orch_agg: Dict[str, Any],
    initial_effective_batch: int,
) -> Dict[str, Any]:
    """
    Avalia critério pré-definido de convencimento:
      1) Zero inflação de trabalho: mean_effective_batch <= initial_effective_batch.
      2) v4 completa 100% das corridas onde baseline crasha/trava OU ganha >= 2x em p95 ou ms/amostra.
      3) Worker reduz VRAM média ou final sem erros de runtime do orquestrador.
    """
    no_inflation = orch_agg["mean_effective_batch"] <= float(initial_effective_batch) + 1e-6
    orch_clean = orch_agg["all_completed"] and orch_agg["error_runs"] == 0

    base_failed = baseline_agg["oom_or_stall_runs"] > 0 or not baseline_agg["all_completed"]
    p95_speedup = (
        (baseline_agg["mean_p95_step_ms"] / orch_agg["mean_p95_step_ms"])
        if orch_agg["mean_p95_step_ms"] > 0
        else 0.0
    )
    sample_speedup = (
        (baseline_agg["mean_ms_per_sample"] / orch_agg["mean_ms_per_sample"])
        if orch_agg["mean_ms_per_sample"] > 0
        else 0.0
    )
    material_rescue = base_failed or p95_speedup >= 2.0 or sample_speedup >= 2.0
    vram_reduced = orch_agg["mean_final_worker_vram_mb"] < baseline_agg["mean_final_worker_vram_mb"]

    convinced = bool(no_inflation and orch_clean and material_rescue and vram_reduced)
    return {
        "convinced": convinced,
        "checks": {
            "no_work_inflation": no_inflation,
            "orch_all_completed": orch_clean,
            "baseline_failed_or_degraded_2x": material_rescue,
            "worker_vram_reduced": vram_reduced,
        },
        "ratios": {
            "p95_speedup_x": round(p95_speedup, 2),
            "ms_per_sample_speedup_x": round(sample_speedup, 2),
            "effective_batch_v4_vs_initial": f"{orch_agg['mean_effective_batch']} / {initial_effective_batch}",
        },
    }


def _check_game_running(game_process: str) -> Dict[str, Any]:
    """Verifica se o processo alvo do jogo está ativo no sistema antes de rodar."""
    import psutil

    target = game_process.lower()
    matches = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name == target:
                matches.append({"pid": proc.info["pid"], "name": proc.info["name"]})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return {"running": bool(matches), "processes": matches}


def _collect_env(worker_python: str, mock: bool) -> Dict[str, Any]:
    env: Dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "gpu_name": "Mock GPU" if mock else "unknown",
        "vram_total_mb": 8151.0 if mock else 0.0,
        "nvidia_driver": "mock" if mock else "unknown",
        "torch_version": "mock" if mock else "unknown",
        "worker_python": worker_python,
        "mock": mock,
    }
    if mock:
        return env
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        env["gpu_name"] = name.decode() if isinstance(name, bytes) else str(name)
        drv = pynvml.nvmlSystemGetDriverVersion()
        env["nvidia_driver"] = drv.decode() if isinstance(drv, bytes) else str(drv)
        env["vram_total_mb"] = round(pynvml.nvmlDeviceGetMemoryInfo(h).total / (1024**2), 1)
        pynvml.nvmlShutdown()
    except Exception:
        pass
    try:
        env["torch_version"] = subprocess.check_output(
            [worker_python, "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"],
            text=True,
            timeout=15,
        ).strip()
    except Exception as exc:
        env["torch_version"] = f"error: {exc}"
    return env


def run_suite(
    worker_python: str,
    cfg: ExtremeConfig,
    mock: bool = False,
    allow_no_game: bool = False,
) -> Dict[str, Any]:
    """Executa 3 repetições por modo em ordem alternada (ABBAAB)."""
    if not mock and not allow_no_game:
        game_info = _check_game_running(cfg.game_process)
        if not game_info["running"]:
            raise RuntimeError(
                f"Processo do jogo '{cfg.game_process}' não está em execução; abra o jogo ou use --allow-no-game/--mock."
            )

    # Ordem alternada balanceada para 3 repetições por modo: A B B A A B
    schedule: List[str] = []
    for rep in range(cfg.repetitions):
        if rep % 2 == 0:
            schedule.extend(["without_orquestra", "with_orquestra_v4"])
        else:
            schedule.extend(["with_orquestra_v4", "without_orquestra"])

    trials: List[Dict[str, Any]] = []
    for idx, mode in enumerate(schedule, 1):
        trial = run_single_trial(idx, mode, worker_python, cfg, mock=mock)
        trials.append(trial)
        if not mock and idx < len(schedule) and cfg.cooldown_s > 0:
            time.sleep(cfg.cooldown_s)

    base_trials = [t for t in trials if t["mode"] == "without_orquestra"]
    orch_trials = [t for t in trials if t["mode"] == "with_orquestra_v4"]
    base_agg = aggregate_mode_trials(base_trials)
    orch_agg = aggregate_mode_trials(orch_trials)
    verdict = evaluate_convincing_criterion(base_agg, orch_agg, cfg.initial_batch * cfg.initial_grad_accum)

    return {
        "environment": {
            **_collect_env(worker_python, mock=mock),
            "schedule": schedule,
        },
        "config": asdict(cfg),
        "aggregate": {
            "without_orquestra": base_agg,
            "with_orquestra_v4": orch_agg,
        },
        "verdict": verdict,
        "trials": trials,
    }


def has_infra_error(report: Dict[str, Any]) -> bool:
    for t in report.get("trials", []):
        if t.get("status") == "error":
            return True
    return False


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prova extrema simultânea (treino cooperando + jogo real aberto, 3 repetições)")
    p.add_argument("--worker-python", default=sys.executable)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--initial-batch", type=int, default=6)
    p.add_argument("--initial-grad-accum", type=int, default=1)
    p.add_argument("--effective-batch-max", type=int, default=6)
    p.add_argument("--grad-accum-max", type=int, default=3)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--cooldown", type=float, default=4.0)
    p.add_argument("--step-timeout", type=float, default=20.0)
    p.add_argument("--orch-interval", type=float, default=0.25)
    p.add_argument("--hot-path-cooldown", type=float, default=0.35)
    p.add_argument("--game-process", default="witcher3.exe")
    p.add_argument("--allow-no-game", action="store_true")
    p.add_argument("--json-out", default=None)
    p.add_argument("--mock", action="store_true")

    # Internal subprocess args
    p.add_argument("--internal-trainer", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--state-file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--telemetry-file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--initial-offload", default="disable", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.internal_trainer:
        assert args.state_file and args.telemetry_file
        _run_cooperative_trainer(
            state_file=Path(args.state_file),
            telemetry_file=Path(args.telemetry_file),
            steps=args.steps,
            initial_batch=args.initial_batch,
            initial_grad_accum=args.initial_grad_accum,
            initial_offload=args.initial_offload,
            step_timeout_s=args.step_timeout,
            mock=args.mock,
        )
        return 0

    cfg = ExtremeConfig(
        steps=args.steps,
        initial_batch=args.initial_batch,
        initial_grad_accum=args.initial_grad_accum,
        effective_batch_max=args.effective_batch_max,
        grad_accum_max=args.grad_accum_max,
        repetitions=args.repetitions,
        cooldown_s=args.cooldown,
        step_timeout_s=args.step_timeout,
        orch_interval_s=args.orch_interval,
        hot_path_cooldown_s=args.hot_path_cooldown,
        game_process=args.game_process,
    )

    try:
        report = run_suite(
            worker_python=args.worker_python,
            cfg=cfg,
            mock=args.mock,
            allow_no_game=args.allow_no_game,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for t in report["trials"]:
        print(
            f"[T{t['trial']} {t['mode']:18s}] status={t['status']} steps={t['steps_completed']}/{t['steps_target']} "
            f"samp={t['total_samples']}(eff={t['mean_effective_batch']}) time={t['total_time_s']}s "
            f"ms/samp={t['ms_per_sample']} p95={t['p95_step_ms']}ms "
            f"worker={t['peak_worker_vram_mb']}->{t['final_worker_vram_mb']}MB dev_mean={t['mean_device_vram_mb']}MB "
            f"game_vram={t['game_mean_vram_mb']}MB game_gpu={t['game_mean_gpu_util']}% audit={t['audit_events_count']}"
        )
    print("\nAGGREGATE:", json.dumps(report["aggregate"], indent=2))
    print("VERDICT:", json.dumps(report["verdict"], indent=2))

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return 1 if has_infra_error(report) else 0


if __name__ == "__main__":
    raise SystemExit(main())
