"""
monitor/gpu_monitor.py
──────────────────────
Lê métricas da GPU em tempo real via NVML (nvidia-ml-py).
Suporta fallback para modo simulado quando não há GPU disponível.
"""

import logging
from dataclasses import dataclass
from typing import Any, Optional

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
    Coleta métricas da GPU via NVML (nvidia-ml-py).
    Em ambientes sem GPU (ex: desenvolvimento/CI), opera em modo simulado.
    """

    def __init__(self, device_index: int = 0):
        self.device_index = device_index
        self._handle: Any = None
        self._nvml: Any = None
        self._nvml_available = False
        self._init_nvml()

    @property
    def nvml_available(self) -> bool:
        return self._nvml_available

    @property
    def handle(self) -> Any:
        return self._handle

    def _init_nvml(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml_available = True
            name = pynvml.nvmlDeviceGetName(self._handle)
            if isinstance(name, bytes):
                name = name.decode()
            logger.info(f"GPU detectada: {name} (device {self.device_index})")
        except Exception as e:
            logger.warning(f"NVML não disponível ({e}). Usando modo simulado.")
            self._nvml = None
            self._handle = None
            self._nvml_available = False

    def _read_real(self) -> GPUMetrics:
        pynvml = self._nvml
        mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)

        vram_used_gb = mem.used / (1024 ** 3)
        vram_total_gb = mem.total / (1024 ** 3)
        vram_percent = (mem.used / mem.total) * 100 if mem.total else 0.0

        try:
            temp = float(
                pynvml.nvmlDeviceGetTemperature(
                    self._handle, pynvml.NVML_TEMPERATURE_GPU
                )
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

    def _read_simulated(self) -> GPUMetrics:
        """Retorna métricas neutras para ambientes sem GPU."""
        return GPUMetrics(
            vram_used_gb=0.0,
            vram_total_gb=8.0,
            vram_percent=0.0,
            gpu_util=0.0,
            temperature_c=None,
            available=False,
        )

    @staticmethod
    def get_all_gpus_count() -> int:
        """Retorna a quantidade de GPUs detectadas no sistema."""
        initialized = False
        try:
            import pynvml
            pynvml.nvmlInit()
            initialized = True
            return int(pynvml.nvmlDeviceGetCount())
        except Exception:
            return 0
        finally:
            if initialized:
                try:
                    import pynvml
                    pynvml.nvmlShutdown()
                except Exception:
                    pass

    @classmethod
    def read_all_gpus(cls) -> list:
        """Lê métricas de todas as GPUs disponíveis no sistema."""
        count = cls.get_all_gpus_count()
        if count == 0:
            return [cls(0).read()]
        results = []
        for i in range(count):
            mon = cls(device_index=i)
            try:
                results.append(mon.read())
            finally:
                mon.shutdown()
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
        """Libera recursos do NVML."""
        if self._nvml_available and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
                logger.info("NVML encerrado.")
            except Exception:
                pass
            finally:
                self._nvml_available = False
                self._handle = None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    monitor = GPUMonitor()
    metrics = monitor.read()
    print(f"VRAM:        {metrics.vram_used_gb:.2f} GB / {metrics.vram_total_gb:.1f} GB  ({metrics.vram_percent:.1f}%)")
    print(f"GPU Util:    {metrics.gpu_util:.1f}%")
    print(f"Temperatura: {metrics.temperature_c}°C")
    print(f"Disponível:  {metrics.available}")
    monitor.shutdown()
