import os
from pathlib import Path
from types import SimpleNamespace

import psutil

from monitor.process_collector import (
    ProcessCollector,
    ProcessTelemetry,
    parse_pdh_gpu_instance,
    select_dominant_process,
)
from monitor.state_collector import StateCollector


def test_parse_pdh_gpu_instance():
    assert parse_pdh_gpu_instance("pid_18656_luid_0x00000000_0x0000AEF4_phys_0") == 18656
    assert parse_pdh_gpu_instance("PID_42_phys_0") == 42
    assert parse_pdh_gpu_instance("invalid_instance") is None
    assert parse_pdh_gpu_instance("") is None


def test_select_dominant_process_ignores_desktop_shell_when_workload_active():
    procs = [
        ProcessTelemetry(1616, "dwm.exe", "compute+graphics", 310.0, 3.8, 90.0, 0.5, 1.0),
        ProcessTelemetry(9628, "chrome.exe", "compute+graphics", 175.0, 2.1, 180.0, 1.1, 0.5),
        ProcessTelemetry(18656, "python.exe", "compute", 2180.0, 26.7, 900.0, 5.5, 12.0),
    ]
    dom = select_dominant_process(procs)
    assert dom is not None
    assert dom.pid == 18656
    assert dom.name == "python.exe"

    shell_only = [procs[0]]
    assert select_dominant_process(shell_only).pid == 1616
    assert select_dominant_process([]) is None


def test_process_collector_merges_nvml_wddm_none_with_pdh_vram(monkeypatch):
    my_pid = os.getpid()
    fake_nvml = SimpleNamespace(
        nvmlDeviceGetComputeRunningProcesses=lambda h: [
            SimpleNamespace(pid=my_pid, usedGpuMemory=None),
            SimpleNamespace(pid=999999, usedGpuMemory=512 * 1024 * 1024),
        ],
        nvmlDeviceGetGraphicsRunningProcesses=lambda h: [
            SimpleNamespace(pid=999999, usedGpuMemory=None),
        ],
        nvmlDeviceGetProcessUtilization=lambda h, ts: [
            SimpleNamespace(pid=my_pid, smUtil=42, timeStamp=ts + 1000),
        ],
    )
    fake_gpu = SimpleNamespace(nvml_available=True, handle="H0", _nvml=fake_nvml)

    real_proc = psutil.Process(my_pid)

    def fake_process_factory(pid):
        if pid == my_pid:
            return real_proc
        raise psutil.NoSuchProcess(pid)

    monkeypatch.setattr("monitor.process_collector.psutil.Process", fake_process_factory)

    collector = ProcessCollector(
        gpu_monitor=fake_gpu,
        pdh_reader=lambda: {my_pid: 1536.0},
        max_processes=5,
    )
    try:
        procs, dom = collector.collect(vram_total_gb=8.0, temperature_c=52.0)
        assert len(procs) == 1
        assert procs[0].pid == my_pid
        assert procs[0].kind == "compute"
        assert procs[0].vram_mb == 1536.0
        assert procs[0].vram_percent == 18.75
        assert procs[0].gpu_util == 42.0
        assert procs[0].temperature_c == 52.0
        assert dom is not None and dom.pid == my_pid
    finally:
        collector.shutdown()


def test_process_collector_prefers_nvml_vram_when_available_and_handles_access_denied(monkeypatch):
    fake_nvml = SimpleNamespace(
        nvmlDeviceGetComputeRunningProcesses=lambda h: [
            SimpleNamespace(pid=4321, usedGpuMemory=1024 * 1024 * 1024),
        ],
        nvmlDeviceGetGraphicsRunningProcesses=lambda h: [],
        nvmlDeviceGetProcessUtilization=lambda h, ts: [],
    )
    fake_gpu = SimpleNamespace(nvml_available=True, handle="H0", _nvml=fake_nvml)

    def deny(pid):
        raise psutil.AccessDenied(pid)

    monkeypatch.setattr("monitor.process_collector.psutil.Process", deny)
    collector = ProcessCollector(gpu_monitor=fake_gpu, pdh_reader=lambda: {4321: 200.0})
    try:
        procs, dom = collector.collect(vram_total_gb=8.0, temperature_c=60.0)
        assert len(procs) == 1
        assert procs[0].name == "pid:4321"
        assert procs[0].vram_mb == 1024.0
        assert dom is not None and dom.pid == 4321
    finally:
        collector.shutdown()


def test_state_collector_feeds_workload_detector_without_external_client(tmp_path: Path, monkeypatch):
    cfg = Path(__file__).resolve().parent.parent / "config.yaml"
    fake_proc = ProcessTelemetry(
        pid=4242,
        name="python.exe",
        kind="compute",
        vram_mb=2048.0,
        vram_percent=25.0,
        ram_mb=950.0,
        ram_percent=6.0,
        cpu_percent=18.0,
        gpu_util=55.0,
        temperature_c=58.0,
    )

    class StubProcessCollector:
        def collect(self, vram_total_gb=8.0, temperature_c=None):
            return [fake_proc], fake_proc

        def shutdown(self):
            pass

    collector = StateCollector(
        config_path=str(cfg),
        collect_processes=True,
        process_collector=StubProcessCollector(),
    )
    # Isola leitura de RAM do host para o teste determinístico independente da carga atual do desktop
    monkeypatch.setattr(
        collector._ram,
        "read",
        lambda: SimpleNamespace(
            total_gb=16.0,
            used_gb=8.0,
            available_gb=8.0,
            percent=50.0,
            swap_used_gb=0.0,
            swap_percent=0.0,
        ),
    )
    try:
        collector.collect()
        state = collector.collect()
        assert state.process_count == 1
        assert state.dominant_process is not None
        assert state.dominant_process["name"] == "python.exe"
        assert state.workload_name == "inference"
        assert state.workload_confidence >= 0.7
        assert state.collector_overhead_ms >= 0.0

        stats = collector.overhead_stats()
        assert stats["samples"] == 2
        assert stats["max_ms"] >= stats["avg_ms"] >= 0.0

        payload = state.to_llm_payload()
        assert payload["process_count"] == 1
        assert payload["dominant_process"]["pid"] == 4242
    finally:
        collector.shutdown()
