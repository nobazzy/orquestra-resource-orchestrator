"""
brain/v3/prediction_engine.py
──────────────────────────────
Motor de predição pró-ativa.

Muda o sistema de REATIVO para PREDITIVO:
  - Prevê OOM antes que aconteça
  - Prevê thermal throttle antes que aconteça
  - Prevê saturação de GPU
  - Gera alertas antecipados para o hot path

Técnicas usadas:
  - Regressão linear sobre janela deslizante (trend)
  - Extrapolação temporal (ETA até threshold)
  - Detecção de aceleração (segunda derivada)
  - Anomaly score via desvio padrão rolante

Latência alvo: < 1ms para predição completa.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional
import statistics

logger = logging.getLogger(__name__)


# ── Predição ──────────────────────────────────────────────────

@dataclass
class Prediction:
    metric:        str
    current:       float
    trend_per_s:   float          # variação por segundo
    eta_breach_s:  Optional[float]  # segundos até threshold (None = não previsto)
    confidence:    float
    severity:      str            # ok | watch | warn | critical
    message:       str


@dataclass
class PredictionReport:
    predictions:     list         # List[Prediction]
    highest_severity: str
    imminent_breach: bool         # algum breach em < 30s?
    recommended_action: str


# ── Série temporal simples ────────────────────────────────────

class TimeSeries:
    """Janela deslizante com estatísticas."""

    def __init__(self, maxlen: int = 20):
        self._values: deque = deque(maxlen=maxlen)
        self._times:  deque = deque(maxlen=maxlen)

    def push(self, value: float) -> None:
        self._values.append(value)
        self._times.append(time.time())

    def last(self) -> Optional[float]:
        return self._values[-1] if self._values else None

    def trend_per_second(self) -> float:
        """Regressão linear simples sobre a janela."""
        if len(self._values) < 3:
            return 0.0
        xs = list(self._times)
        ys = list(self._values)
        n  = len(xs)
        x0 = xs[0]
        xs = [x - x0 for x in xs]
        mx, my = sum(xs)/n, sum(ys)/n
        denom = sum((x-mx)**2 for x in xs)
        if denom < 1e-9:
            return 0.0
        slope = sum((xs[i]-mx)*(ys[i]-my) for i in range(n)) / denom
        return slope

    def acceleration(self) -> float:
        """Segunda derivada — taxa de mudança da tendência."""
        if len(self._values) < 5:
            return 0.0
        half  = len(self._values) // 2
        first = list(self._values)[:half]
        second= list(self._values)[half:]
        t1    = sum(first[-3:])  / min(3, len(first))
        t2    = sum(second[-3:]) / min(3, len(second))
        return t2 - t1

    def std(self) -> float:
        if len(self._values) < 2:
            return 0.0
        return statistics.stdev(self._values)

    def mean(self) -> float:
        if not self._values:
            return 0.0
        return statistics.mean(self._values)

    def eta_to_threshold(self, threshold: float) -> Optional[float]:
        """
        Estima segundos até a métrica cruzar o threshold.
        Retorna None se não está convergindo para o threshold.
        """
        current = self.last()
        if current is None:
            return None
        trend = self.trend_per_second()
        if threshold > current and trend <= 0:
            return None  # não está subindo em direção ao threshold
        if threshold < current and trend >= 0:
            return None  # não está caindo em direção ao threshold
        delta = threshold - current
        if abs(trend) < 1e-6:
            return None
        eta = delta / trend
        return eta if eta > 0 else None


# ── Engine principal ──────────────────────────────────────────

class PredictionEngine:
    """
    Analisa séries temporais de métricas e gera predições.

    Thresholds de breach:
      VRAM:  95% (OOM iminente)
      RAM:   90% (swap iminente)
      Temp:  87°C (throttle iminente)
      GPU:   97% (saturação)

    Severidades:
      ok       → dentro dos targets
      watch    → trend negativo, mas longe do breach
      warn     → ETA para breach < 120s
      critical → ETA para breach < 30s
    """

    BREACH_THRESHOLDS = {
        "vram":  95.0,
        "ram":   90.0,
        "temp":  87.0,
        "gpu":   97.0,
    }

    def __init__(self, window_size: int = 15):
        self._series = {
            "vram": TimeSeries(window_size),
            "ram":  TimeSeries(window_size),
            "temp": TimeSeries(window_size),
            "gpu":  TimeSeries(window_size),
        }
        self._sample_count = 0

    # ── Interface pública ─────────────────────────────────────

    def ingest(self, state: dict) -> PredictionReport:
        """
        Ingere um novo estado e retorna o relatório de predições.
        Deve ser chamado a cada ciclo do loop.
        """
        self._sample_count += 1
        self._series["vram"].push(state.get("vram_percent",  0.0))
        self._series["ram"].push( state.get("ram_percent",   0.0))
        self._series["gpu"].push( state.get("gpu_util",      0.0))
        temp = state.get("temperature_c", None)
        if temp is not None:
            self._series["temp"].push(float(temp))

        predictions = []
        for metric, series in self._series.items():
            if series.last() is None:
                continue
            pred = self._predict_metric(metric, series)
            predictions.append(pred)

        return self._build_report(predictions)

    def get_feature_vector(self) -> dict:
        """
        Retorna vetor de features para o LLM supervisor.
        Inclui tendências e ETAs — contexto que o LLM não teria só com o estado instantâneo.
        """
        features = {}
        for metric, series in self._series.items():
            features[f"{metric}_trend_per_s"] = round(series.trend_per_second(), 4)
            features[f"{metric}_acceleration"] = round(series.acceleration(), 4)
            features[f"{metric}_std"]           = round(series.std(), 2)
            eta = series.eta_to_threshold(self.BREACH_THRESHOLDS.get(metric, 100))
            features[f"{metric}_eta_breach_s"]  = round(eta, 1) if eta is not None else None
        features["sample_count"] = self._sample_count
        return features

    # ── Predição individual ───────────────────────────────────

    def _predict_metric(self, metric: str, series: TimeSeries) -> Prediction:
        current   = series.last()
        threshold = self.BREACH_THRESHOLDS.get(metric, 100.0)
        trend     = series.trend_per_second()
        eta       = series.eta_to_threshold(threshold)
        accel     = series.acceleration()
        std       = series.std()

        # Confiança maior com mais amostras e menor variância
        confidence = min(0.95, 0.5 + (self._sample_count / 30) * 0.4) * max(0.3, 1 - std/20)

        # Classifica severidade
        if current >= threshold:
            severity = "critical"
            msg = f"{metric.upper()} já ultrapassou threshold ({current:.0f}% > {threshold:.0f}%)"
        elif eta is not None and eta < 30:
            severity = "critical"
            msg = f"{metric.upper()} atingirá {threshold:.0f}% em ~{eta:.0f}s (trend={trend:+.2f}/s)"
        elif eta is not None and eta < 120:
            severity = "warn"
            msg = f"{metric.upper()} atingirá {threshold:.0f}% em ~{eta:.0f}s — atenção"
        elif trend > 0.5 or (accel > 2.0 and current > threshold * 0.8):
            severity = "watch"
            msg = f"{metric.upper()} subindo (trend={trend:+.2f}/s, accel={accel:+.2f})"
        else:
            severity = "ok"
            msg = f"{metric.upper()} estável ({current:.0f}%)"

        return Prediction(
            metric=metric, current=current, trend_per_s=round(trend, 4),
            eta_breach_s=round(eta, 1) if eta is not None else None,
            confidence=round(confidence, 3), severity=severity, message=msg,
        )

    def _build_report(self, predictions: list) -> PredictionReport:
        severity_order = {"ok": 0, "watch": 1, "warn": 2, "critical": 3}
        highest = max(predictions, key=lambda p: severity_order.get(p.severity, 0)) if predictions else None
        highest_sev = highest.severity if highest else "ok"
        imminent = any(p.eta_breach_s is not None and p.eta_breach_s < 30 for p in predictions)

        # Recomendação automática baseada nas predições
        critical_preds = [p for p in predictions if p.severity == "critical"]
        warn_preds     = [p for p in predictions if p.severity == "warn"]

        if any(p.metric == "temp" for p in critical_preds):
            rec = "EMERGÊNCIA TÉRMICA: reduzir carga imediatamente"
        elif any(p.metric == "vram" for p in critical_preds):
            rec = "OOM IMINENTE: reduzir batch_size agora"
        elif any(p.metric == "ram" for p in critical_preds):
            rec = "RAM CRÍTICA: desabilitar offload imediatamente"
        elif warn_preds:
            metrics = ", ".join(p.metric for p in warn_preds)
            rec = f"Monitorar {metrics} — breach em ~2 minutos"
        else:
            rec = "Sistema estável — sem ação necessária"

        return PredictionReport(
            predictions=predictions, highest_severity=highest_sev,
            imminent_breach=imminent, recommended_action=rec,
        )


# ── Teste direto ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engine = PredictionEngine(window_size=10)

    print("Simulando subida gradual de VRAM (OOM em ~20 ciclos)...")
    for i in range(15):
        state = {
            "vram_percent":  60 + i * 2.5,
            "ram_percent":   55 + i * 0.5,
            "gpu_util":      70,
            "temperature_c": 72 + i * 0.3,
        }
        report = engine.ingest(state)
        p_vram = next((p for p in report.predictions if p.metric == "vram"), None)
        if p_vram:
            eta_str = f"ETA={p_vram.eta_breach_s:.0f}s" if p_vram.eta_breach_s else "ETA=None"
            print(f"  ciclo {i+1:2d}: VRAM={state['vram_percent']:.0f}%  "
                  f"trend={p_vram.trend_per_s:+.3f}/s  "
                  f"severity={p_vram.severity:8s}  {eta_str}")

    print(f"\nRecomendação final: {report.recommended_action}")
    print(f"\nFeature vector para LLM:")
    import json
    print(json.dumps(engine.get_feature_vector(), indent=2))
