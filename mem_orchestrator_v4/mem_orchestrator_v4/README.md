# MEM ORCHESTRATOR v2.0
**GPU / RAM Extension System — Orquestrador Autônomo de Recursos**

Sistema que recebe telemetria JSON de qualquer workload e usa um LLM como
cérebro de decisão para ajustar parâmetros em tempo real.

Funciona com: jogos, render 3D, simulações científicas, mineração, inferência de modelos.

---

## Novidades v2.0
- **WorkloadDetector** — detecta tipo de workload automaticamente pelo padrão de telemetria
- **FeedbackTracker** — mede impacto real de cada decisão e atualiza o histórico
- **TelemetryServer** — WebSocket para receber push de métricas de qualquer processo
- **Temperatura da GPU** — nova métrica com regras de redução térmica
- **Thresholds dinâmicos** — cada workload tem seus próprios limites de VRAM/GPU

---

## Estrutura

```
orchestrator/
├── monitor/
│   ├── gpu_monitor.py          VRAM + GPU util + temperatura via pynvml
│   ├── ram_monitor.py          RAM + swap via psutil
│   ├── state_collector.py      agrega tudo em SystemState
│   └── workload_detector.py    detecta gaming/render/scientific/mining/inference
├── brain/
│   ├── llm_client.py           interface agnóstica (OpenAI / Claude / Groq)
│   ├── prompt_builder.py       payload com temperatura e workload
│   └── decision_parser.py      valida JSON + sanity checks
├── executor/
│   ├── parameter_store.py      estado atual + rollback
│   ├── safety_guard.py         5 regras hard + detecção de oscilação
│   └── applier.py              orquestra store → guard → runtime
├── history/
│   ├── decision_log.py         persiste histórico em JSON
│   └── feedback_tracker.py     mede impacto real das decisões
├── telemetry_server.py         WebSocket server (porta 8765)
├── loop.py                     ciclo principal v2.0
├── main.py                     entrypoint + CLI
├── config.yaml
└── requirements.txt
```

---

## Instalação e uso

```bash
pip install -r requirements.txt

# Testar todos os 11 componentes
python main.py --test

# Pipeline completo com estados simulados
python main.py --simulate

# Iniciar com WebSocket server
export OPENAI_API_KEY=sk-...
python main.py --websocket --ws-port 8765

# Produção
python main.py
```

---

## Workloads suportados

| Workload    | VRAM tol | GPU target | Característica           |
|-------------|----------|------------|--------------------------|
| gaming      | 92%      | 70–97%     | Frame time crítico        |
| render_3d   | 95%      | 80–99%     | Batch time alto normal    |
| scientific  | 88%      | 60–90%     | Estabilidade > velocidade |
| mining      | 90%      | 92–99%     | GPU constante > 92%       |
| inference   | 88%      | 65–92%     | Latência de resposta      |

---

## Integração via WebSocket (qualquer processo)

```python
import asyncio, json, websockets

async def send():
    async with websockets.connect("ws://localhost:8765") as ws:
        await ws.send(json.dumps({
            "source": "meu_jogo",
            "vram_percent": 85.0,
            "gpu_util": 92.0,
            "ram_percent": 55.0,
            "batch_time": 0.018,
            "throughput": 55.0,
            "temperature_c": 76.0,
            "offload_active": False,
        }))
        print(await ws.recv())

asyncio.run(send())
```

---

## Migrar para Claude

```yaml
# config.yaml
llm_provider: "claude"
model: "claude-sonnet-4-6"
```
```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## Integração com trainer PyTorch

```python
from loop import OrchestratorLoop
import threading

orch = OrchestratorLoop(config_path="config.yaml", dry_run=False)
orch.set_metric_callback(lambda: (trainer.batch_time, trainer.throughput, True))

t = threading.Thread(target=orch.run, daemon=True)
t.start()

for batch in dataloader:
    bs = orch._store.current.batch_size
    ...
```
