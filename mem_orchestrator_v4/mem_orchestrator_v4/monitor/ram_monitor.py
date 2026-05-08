"""
monitor/ram_monitor.py
──────────────────────
Lê métricas de RAM (e swap) via psutil.
Sempre disponível — não tem fallback pois psutil funciona em qualquer ambiente.
"""

import logging
from dataclasses import dataclass

import psutil

logger = logging.getLogger(__name__)


@dataclass
class RAMMetrics:
    total_gb: float
    used_gb: float
    available_gb: float
    percent: float           # 0–100
    swap_used_gb: float
    swap_percent: float


class RAMMonitor:
    """
    Coleta métricas de RAM do sistema via psutil.
    Inclui swap para detectar pressão extrema de memória.
    """

    def __init__(self, total_gb_override: float = None):
        """
        Args:
            total_gb_override: se definido, sobrescreve o total de RAM
                               detectado (útil quando o sistema tem mais RAM
                               do que o que o processo pode usar).
        """
        self._total_override = total_gb_override
        detected = psutil.virtual_memory().total / (1024 ** 3)
        logger.info(
            f"RAM detectada: {detected:.1f} GB"
            + (f" (usando override: {total_gb_override} GB)" if total_gb_override else "")
        )

    # ── Leitura ──────────────────────────────────────────────────

    def read(self) -> RAMMetrics:
        """Retorna as métricas atuais de RAM."""
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()

        total_gb     = self._total_override if self._total_override else vm.total / (1024 ** 3)
        used_gb      = vm.used      / (1024 ** 3)
        available_gb = vm.available / (1024 ** 3)

        # Se há override de total, recalcula o percentual
        percent = (used_gb / total_gb * 100) if self._total_override else vm.percent

        return RAMMetrics(
            total_gb=round(total_gb, 2),
            used_gb=round(used_gb, 2),
            available_gb=round(available_gb, 2),
            percent=round(percent, 1),
            swap_used_gb=round(sw.used / (1024 ** 3), 2),
            swap_percent=round(sw.percent, 1),
        )

    # ── Helpers ──────────────────────────────────────────────────

    def is_under_pressure(self, threshold_percent: float = 80.0) -> bool:
        """True se RAM estiver acima do threshold."""
        return self.read().percent >= threshold_percent

    def is_critical(self, threshold_percent: float = 90.0) -> bool:
        """True se RAM estiver em zona crítica."""
        return self.read().percent >= threshold_percent


# ── Execução direta (teste) ───────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    monitor = RAMMonitor()
    m = monitor.read()
    print(f"RAM Total:      {m.total_gb:.2f} GB")
    print(f"RAM Usada:      {m.used_gb:.2f} GB  ({m.percent:.1f}%)")
    print(f"RAM Disponível: {m.available_gb:.2f} GB")
    print(f"Swap Usado:     {m.swap_used_gb:.2f} GB  ({m.swap_percent:.1f}%)")
    print(f"Sob pressão:    {monitor.is_under_pressure()}")
    print(f"Crítico:        {monitor.is_critical()}")
