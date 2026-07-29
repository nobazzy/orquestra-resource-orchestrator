"""
monitor/gpu_monitor.py
──────────────────────
Lê métricas da GPU em tempo real via pynvml.
Suporta fallback para modo simulado quando não há GPU disponível.
"""

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class GPUMetrics:
    vram_used_gb: float
    vram_total_gb: float
    vram_percent: float
    gpu_util: float          # 0–100
    temperature_c: Optional[float]
    available: bool          # False = GPU não encontrada / fallback ativo


class GPUMonitor:
    """
    Coleta métricas da GPU via pynvml.
    Em ambientes sem GPU (ex: desenvolvimento), opera em modo simulado.
    """

    def __init__(self, device_index: int = 0):
        self.device_index = device_index
        self._handle = None
        self._nvml_available = False
        self._init_nvml()

    # ── Inicialização ────────────────────────────────────────────

    def _init_nvml(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml_available = True
            name = pynvml.nvmlDeviceGetName(self._handle)
            # nvmlDeviceGetName pode retornar bytes em versões antigas
            if isinstance(name, bytes):
                name = name.decode()
            logger.info(f"GPU detectada: {name} (device {self.device_index})")
        except Exception as e:
            logger.warning(f"pynvml não disponível ({e}). Usando modo simulado.")
            self._nvml_available = False

    # ── Leitura real ─────────────────────────────────────────────

    def _read_real(self) -> GPUMetrics:
        import pynvml

        mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)

        vram_used_gb  = mem.used  / (1024 ** 3)
        vram_total_gb = mem.total / (1024 ** 3)
        vram_percent  = (mem.used / mem.total) * 100

        try:
            temp = pynvml.nvmlDeviceGetTemperature(
                self._handle, pynvml.NVML_TEMPERATURE_GPU
            )
        except Exception:
            temp = None

        return GPUMetrics(
            vram_used_gb=round(vram_used_gb, 2),
            vram_total_gb=round(vram_total_gb, 2),
            vram_percent=round(vram_percent, 1),
            gpu_util=float(util.gpu),
            temperature_c=temp,
            available=True,
        )

    # ── Fallback simulado ─────────────────────────────────────────

    def _read_simulated(self) -> GPUMetrics:
        """
        Retorna métricas neutras para desenvolvimento sem GPU.
        Útil para testar o pipeline do orquestrador.
        """
        return GPUMetrics(
            vram_used_gb=0.0,
            vram_total_gb=8.0,
            vram_percent=0.0,
            gpu_util=0.0,
            temperature_c=None,
            available=False,
        )

    # ── Interface pública ────────────────────────────────────────

    def get_all_gpus_count() -> int:
        """Retorna a quantidade de GPUs detectadas no sistema."""
        try:
            import pynvml
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            pynvml.nvmlShutdown()
            return count
        except Exception:
            return 0

    @classmethod
    def read_all_gpus(cls) -> list:
        """Lê métricas de todas as GPUs disponíveis no sistema."""
        count = cls.get_all_gpus_count()
        if count == 0:
            return [cls(0).read()]
        results = []
        for i in range(count):
            mon = cls(device_index=i)
            results.append(mon.read())
        return results

    def read(self) -> GPUMetrics:
        """Retorna as métricas atuais da GPU."""
        if self._nvml_available:
            try:
                return self._read_real()
            except Exception as e:
                logger.error(f"Erro ao ler GPU: {e}")
                return self._read_simulated()
        return self._read_simulated()

    def shutdown(self) -> None:
        """Libera recursos do nvml."""
        if self._nvml_available:
            try:
                import pynvml
                pynvml.nvmlShutdown()
                logger.info("nvml encerrado.")
            except Exception:
                pass


# ── Execução direta (teste) ───────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    monitor = GPUMonitor()
    metrics = monitor.read()
    print(f"VRAM:        {metrics.vram_used_gb:.2f} GB / {metrics.vram_total_gb:.1f} GB  ({metrics.vram_percent:.1f}%)")
    print(f"GPU Util:    {metrics.gpu_util:.1f}%")
    print(f"Temperatura: {metrics.temperature_c}°C")
    print(f"Disponível:  {metrics.available}")
    monitor.shutdown()
