"""
monitor/workload_detector.py
─────────────────────────────
Detecta automaticamente o tipo de workload a partir dos padrões
de telemetria, sem que o usuário precise configurar nada.

Cada perfil tem thresholds e tolerâncias diferentes — render 3D
tolera VRAM a 97% por frames curtos; mineração não pode deixar
GPU cair abaixo de 90%.

Perfis detectados:
  gaming        → frame time baixo, VRAM alta, GPU alta, sem offload
  render_3d     → batch_time alto, VRAM muito alta, picos frequentes
  scientific    → offload ativo, throughput baixo, ciclos longos
  mining        → GPU quasi-constante acima de 90%, RAM baixa
  inference     → batch_time baixo, throughput alto, VRAM média-alta
  idle          → GPU < 20%, VRAM < 40%
  unknown       → não encaixa em nenhum padrão
"""

import logging
from collections import deque
from dataclasses import dataclass
from typing import Deque

from monitor.process_collector import BROWSER_UI_PROCESSES, DESKTOP_SHELL_PROCESSES

logger = logging.getLogger(__name__)

# ── Perfil de workload ────────────────────────────────────────

@dataclass
class WorkloadProfile:
    name:               str
    display_name:       str
    vram_tolerance:     float   # % máx aceitável antes de agir
    gpu_target_min:     float   # % mín desejada
    gpu_target_max:     float   # % máx antes de throttle
    ram_tolerance:      float   # % máx aceitável
    batch_time_ref:     float   # referência de batch_time normal (s)
    offload_preferred:  bool    # se offload faz sentido neste workload
    description:        str

PROFILES = {
    "gaming": WorkloadProfile(
        name="gaming", display_name="Game / Tempo Real",
        vram_tolerance=92, gpu_target_min=70, gpu_target_max=97,
        ram_tolerance=75, batch_time_ref=0.020,
        offload_preferred=False,
        description="Frame time crítico. Latência > throughput. VRAM pode atingir picos curtos.",
    ),
    "render_3d": WorkloadProfile(
        name="render_3d", display_name="Render 3D / Ray Tracing",
        vram_tolerance=95, gpu_target_min=80, gpu_target_max=99,
        ram_tolerance=80, batch_time_ref=2.0,
        offload_preferred=False,
        description="Batch_time alto é normal. VRAM quase cheia é esperado. Prioriza qualidade.",
    ),
    "scientific": WorkloadProfile(
        name="scientific", display_name="Simulação Científica",
        vram_tolerance=88, gpu_target_min=60, gpu_target_max=90,
        ram_tolerance=78, batch_time_ref=0.8,
        offload_preferred=True,
        description="Ciclos longos. Offload ativo. Estabilidade > velocidade.",
    ),
    "mining": WorkloadProfile(
        name="mining", display_name="Mineração / Hash",
        vram_tolerance=90, gpu_target_min=92, gpu_target_max=99,
        ram_tolerance=50, batch_time_ref=0.001,
        offload_preferred=False,
        description="GPU deve ficar > 92% constante. RAM irrelevante. Throughput é a métrica.",
    ),
    "inference": WorkloadProfile(
        name="inference", display_name="Inferência de Modelo",
        vram_tolerance=88, gpu_target_min=65, gpu_target_max=92,
        ram_tolerance=70, batch_time_ref=0.1,
        offload_preferred=True,
        description="Latência de resposta é crítica. Offload pode ajudar com modelos grandes.",
    ),
    "idle": WorkloadProfile(
        name="idle", display_name="Sistema Ocioso",
        vram_tolerance=50, gpu_target_min=0, gpu_target_max=30,
        ram_tolerance=60, batch_time_ref=0.0,
        offload_preferred=False,
        description="Sem workload ativo. Nenhuma ação necessária.",
    ),
    "unknown": WorkloadProfile(
        name="unknown", display_name="Desconhecido",
        vram_tolerance=88, gpu_target_min=60, gpu_target_max=92,
        ram_tolerance=78, batch_time_ref=1.0,
        offload_preferred=False,
        description="Perfil não identificado. Usando thresholds padrão conservadores.",
    ),
}


# ── Detector ──────────────────────────────────────────────────

class WorkloadDetector:
    """
    Detecta o tipo de workload analisando uma janela deslizante
    de amostras de telemetria.

    Não depende de configuração manual — aprende do padrão.
    """

    def __init__(self, window_size: int = 5):
        self._window: Deque[dict] = deque(maxlen=window_size)
        self._current_profile: WorkloadProfile = PROFILES["unknown"]
        self._confidence: float = 0.0
        self._detection_count: int = 0

    # ── Interface pública ─────────────────────────────────────

    def update(self, state: dict) -> WorkloadProfile:
        """
        Alimenta uma nova amostra e retorna o perfil detectado.
        O perfil só muda quando há confiança suficiente (>= 0.6).
        """
        self._window.append(state)

        if len(self._window) < 2:
            return self._current_profile

        name, confidence = self._classify()
        self._confidence = confidence

        if confidence >= 0.6 and name != self._current_profile.name:
            old = self._current_profile.name
            self._current_profile = PROFILES[name]
            self._detection_count += 1
            logger.info(
                f"Workload detectado: {old} → {name} "
                f"(confiança={confidence:.2f}, detecção #{self._detection_count})"
            )

        return self._current_profile

    @property
    def profile(self) -> WorkloadProfile:
        return self._current_profile

    @property
    def confidence(self) -> float:
        return self._confidence

    def to_dict(self) -> dict:
        return {
            "name":        self._current_profile.name,
            "display":     self._current_profile.display_name,
            "confidence":  round(self._confidence, 2),
            "description": self._current_profile.description,
            "vram_tolerance":   self._current_profile.vram_tolerance,
            "gpu_target_min":   self._current_profile.gpu_target_min,
            "gpu_target_max":   self._current_profile.gpu_target_max,
        }

    # ── Classificação ─────────────────────────────────────────

    def _classify(self) -> tuple[str, float]:
        samples = list(self._window)
        if any(s.get("local_passive") for s in samples) and "batch_time" not in samples[-1]:
            return self._classify_local_process(samples)

        n = len(samples)

        avg_gpu    = sum(s.get("gpu_util", 0)       for s in samples) / n
        avg_vram   = sum(s.get("vram_percent", 0)   for s in samples) / n
        avg_ram    = sum(s.get("ram_percent", 0)    for s in samples) / n
        avg_btime  = sum(s.get("batch_time", 1)     for s in samples) / n
        avg_thru   = sum(s.get("throughput", 0)     for s in samples) / n
        offload    = any(s.get("offload_active", False) for s in samples)

        gpu_var    = self._variance([s.get("gpu_util", 0) for s in samples])
        vram_var   = self._variance([s.get("vram_percent", 0) for s in samples])
        btime_var  = self._variance([s.get("batch_time", 1) for s in samples])

        scores = {}

        # ── idle
        if avg_gpu < 20 and avg_vram < 40:
            scores["idle"] = 0.95
        else:
            scores["idle"] = 0.0

        # ── mining: GPU muito alta e constante, RAM baixa, batch_time mínimo
        if avg_gpu > 85 and gpu_var < 150 and avg_ram < 50 and avg_btime < 0.01:
            scores["mining"] = 0.85 + (0.1 if avg_gpu > 92 else 0)
        else:
            scores["mining"] = max(0, (avg_gpu - 80) / 100) * 0.3

        # ── gaming: batch_time muito baixo (fps), GPU alta, sem offload
        if avg_btime < 0.035 and avg_gpu > 50 and not offload:
            scores["gaming"] = 0.75 + (0.15 if avg_btime < 0.020 else 0)
        else:
            scores["gaming"] = max(0, (0.035 - avg_btime) / 0.035) * 0.4

        # ── render_3d: batch_time alto, VRAM muito alta, GPU alta
        if avg_btime > 0.5 and avg_vram > 70 and avg_gpu > 70 and not offload:
            scores["render_3d"] = 0.70 + (0.2 if avg_btime > 1.5 else 0)
        else:
            scores["render_3d"] = 0.0

        # ── scientific: offload ativo, batch_time médio, throughput baixo
        if offload and avg_btime > 0.3 and avg_thru < 20:
            scores["scientific"] = 0.70 + (0.15 if avg_btime > 0.7 else 0)
        else:
            scores["scientific"] = 0.1 if offload else 0.0

        # ── inference: batch_time baixo, throughput médio-alto, offload ativo
        if avg_btime < 0.3 and avg_thru > 15 and offload:
            scores["inference"] = 0.65 + (0.15 if avg_thru > 40 else 0)
        elif avg_btime < 0.2 and avg_thru > 20 and not offload:
            scores["inference"] = 0.55
        else:
            scores["inference"] = 0.0

        # Escolhe o maior score
        best = max(scores, key=scores.get)
        confidence = scores[best]

        if confidence < 0.4:
            return "unknown", confidence

        return best, min(confidence, 1.0)

    @staticmethod
    def _classify_local_process(samples: list) -> tuple[str, float]:
        """Classifica workload a partir de telemetria local de GPU/processos sem cliente externo."""
        n = len(samples)
        avg_gpu = sum(s.get("gpu_util", 0) for s in samples) / n
        avg_vram = sum(s.get("vram_percent", 0) for s in samples) / n
        avg_ram = sum(s.get("ram_percent", 0) for s in samples) / n
        offload = any(s.get("offload_active", False) for s in samples)
        dom = samples[-1].get("dominant_process")

        if not dom:
            return ("idle", 0.90) if avg_gpu < 20 else ("unknown", 0.35)

        name = str(dom.get("name", "")).lower()
        kind = str(dom.get("kind", ""))
        proc_vram = float(dom.get("vram_mb", 0.0))

        if (name in DESKTOP_SHELL_PROCESSES or name in BROWSER_UI_PROCESSES) and avg_gpu < 25:
            return ("idle", 0.85)

        if any(k in name for k in ("blender", "maya", "cinema", "houdini", "unreal", "unity", "octane", "cycles", "resolve", "premiere")):
            return ("render_3d", 0.85 if (avg_gpu >= 25 or proc_vram >= 300) else 0.70)

        if any(k in name for k in ("xmrig", "t-rex", "lolminer", "nbminer", "gminer", "phoenixminer")):
            return ("mining", 0.90)

        is_ai_compute = (
            kind == "compute"
            or any(k in name for k in ("ollama", "llama", "vllm", "comfyui", "kobold"))
            or ("python" in name and "compute" in kind and (proc_vram >= 128 or avg_gpu >= 15))
        )
        if is_ai_compute:
            if offload and avg_ram > 65:
                return ("scientific", 0.78)
            return ("inference", 0.85 if (proc_vram >= 256 or avg_gpu >= 20) else 0.72)

        if name not in DESKTOP_SHELL_PROCESSES and name not in BROWSER_UI_PROCESSES:
            if avg_gpu >= 30 or proc_vram >= 400:
                return ("gaming", 0.75 if avg_gpu >= 35 else 0.65)

        if avg_gpu < 20 and avg_vram < 50:
            return ("idle", 0.80)

        return ("unknown", 0.35)

    @staticmethod
    def _variance(values: list) -> float:
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        return sum((v - mean) ** 2 for v in values) / len(values)


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    det = WorkloadDetector(window_size=3)

    scenarios = [
        ("Gaming",     [{"gpu_util":88,"vram_percent":89,"ram_percent":65,"batch_time":0.018,"throughput":55,"offload_active":False}]*3),
        ("Render",     [{"gpu_util":92,"vram_percent":95,"ram_percent":68,"batch_time":2.8,"throughput":2,"offload_active":False}]*3),
        ("Scientific", [{"gpu_util":72,"vram_percent":82,"ram_percent":65,"batch_time":0.9,"throughput":4,"offload_active":True}]*3),
        ("Mining",     [{"gpu_util":97,"vram_percent":86,"ram_percent":34,"batch_time":0.001,"throughput":120,"offload_active":False}]*3),
        ("Idle",       [{"gpu_util":8,"vram_percent":18,"ram_percent":30,"batch_time":0.0,"throughput":0,"offload_active":False}]*3),
    ]

    for label, samples in scenarios:
        det2 = WorkloadDetector(window_size=3)
        for s in samples:
            profile = det2.update(s)
        print(f"{label:12} → detectado: {profile.name:12} confiança={det2.confidence:.2f}")
