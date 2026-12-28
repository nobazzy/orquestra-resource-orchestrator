from monitor.workload_detector import PROFILES, WorkloadDetector


def test_requires_two_samples_before_leaving_unknown():
    detector = WorkloadDetector(window_size=3)
    profile = detector.update(
        {
            "gpu_util": 97,
            "vram_percent": 86,
            "ram_percent": 34,
            "batch_time": 0.001,
            "throughput": 120,
            "offload_active": False,
        }
    )
    assert profile.name == "unknown"


def test_detects_all_workload_profiles():
    scenarios = [
        ("idle", {"gpu_util": 8, "vram_percent": 18, "ram_percent": 30, "batch_time": 0.0, "throughput": 0, "offload_active": False}),
        ("mining", {"gpu_util": 97, "vram_percent": 86, "ram_percent": 34, "batch_time": 0.001, "throughput": 120, "offload_active": False}),
        ("gaming", {"gpu_util": 88, "vram_percent": 85, "ram_percent": 65, "batch_time": 0.018, "throughput": 55, "offload_active": False}),
        ("render_3d", {"gpu_util": 92, "vram_percent": 95, "ram_percent": 68, "batch_time": 2.8, "throughput": 2, "offload_active": False}),
        ("scientific", {"gpu_util": 72, "vram_percent": 82, "ram_percent": 65, "batch_time": 0.9, "throughput": 4, "offload_active": True}),
        ("inference", {"gpu_util": 78, "vram_percent": 76, "ram_percent": 55, "batch_time": 0.1, "throughput": 50, "offload_active": True}),
    ]

    for expected, sample in scenarios:
        detector = WorkloadDetector(window_size=3)
        for _ in range(3):
            profile = detector.update(sample)
        assert profile.name == expected
        assert detector.confidence >= 0.6
        summary = detector.to_dict()
        assert summary["name"] == expected
        assert summary["vram_tolerance"] == PROFILES[expected].vram_tolerance


def test_falls_back_to_unknown_when_no_signature_matches():
    detector = WorkloadDetector(window_size=3)
    ambiguous = {"gpu_util": 40, "vram_percent": 55, "ram_percent": 55, "batch_time": 0.4, "throughput": 5, "offload_active": False}
    for _ in range(3):
        profile = detector.update(ambiguous)
    assert profile.name == "unknown"
    assert detector.confidence < 0.4


def test_local_passive_classification_without_external_metrics():
    scenarios = [
        (
            "idle",
            {
                "local_passive": True,
                "gpu_util": 4.0,
                "vram_percent": 25.0,
                "ram_percent": 50.0,
                "offload_active": False,
                "dominant_process": {"name": "dwm.exe", "kind": "compute+graphics", "vram_mb": 300.0},
            },
        ),
        (
            "inference",
            {
                "local_passive": True,
                "gpu_util": 45.0,
                "vram_percent": 40.0,
                "ram_percent": 45.0,
                "offload_active": False,
                "dominant_process": {"name": "python.exe", "kind": "compute", "vram_mb": 2187.0},
            },
        ),
        (
            "scientific",
            {
                "local_passive": True,
                "gpu_util": 55.0,
                "vram_percent": 65.0,
                "ram_percent": 75.0,
                "offload_active": True,
                "dominant_process": {"name": "python.exe", "kind": "compute", "vram_mb": 3000.0},
            },
        ),
        (
            "render_3d",
            {
                "local_passive": True,
                "gpu_util": 88.0,
                "vram_percent": 70.0,
                "ram_percent": 55.0,
                "offload_active": False,
                "dominant_process": {"name": "blender.exe", "kind": "compute+graphics", "vram_mb": 3400.0},
            },
        ),
        (
            "gaming",
            {
                "local_passive": True,
                "gpu_util": 92.0,
                "vram_percent": 78.0,
                "ram_percent": 60.0,
                "offload_active": False,
                "dominant_process": {"name": "witcher3.exe", "kind": "graphics", "vram_mb": 4200.0},
            },
        ),
    ]

    for expected, sample in scenarios:
        detector = WorkloadDetector(window_size=3)
        for _ in range(3):
            profile = detector.update(sample)
        assert profile.name == expected
        assert detector.confidence >= 0.6
