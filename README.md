# 🎛️ Orquestra — Autonomous GPU & RAM Resource Orchestrator

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?logo=windows&logoColor=white)](#)
[![Status](https://img.shields.io/badge/Status-Stable%20%2F%20POC%20Frozen-blue)](#)
[![WebSocket](https://img.shields.io/badge/Telemetry-WebSocket%208765-orange)](#)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#)

> **Autonomous resource management system that dynamically balances VRAM, system RAM, and GPU workloads in real time using AI-driven telemetry analysis and safety guards.**

---

### 🟢 Status do Projeto
* **Ambiente Alvo:** Windows
* **Estado:** Estável / Desenvolvimento congelado (Proof of Concept 100% validado).
* **Propósito:** Gerenciamento autônomo de hardware para múltiplos tipos de workload (jogos, render 3D, inferência e simulações).

---

## 📌 Visão Geral da Arquitetura

O **Orquestra** recebe fluxos de telemetria em tempo real (via WebSocket ou sensores locais), identifica o padrão do workload ativo, consulta um cérebro de decisão baseado em LLM e aplica mudanças seguras de parâmetros por meio de um **Safety Guard** com rollback automático.

```
            Workload Telemetry (VRAM, RAM, Temp, Batch Time)
                                │
                                ▼
                       WorkloadDetector
           (Gaming / Render 3D / Inference / Mining / Sim)
                                │
                                ▼
                         LLM Brain Agent
                                │
                                ▼
                        DecisionParser
                                │
                                ▼
                        SafetyGuard Engine
                     (5 Hard Rules + Anti-Oscillation)
                                │
                                ▼
                         ParameterStore
                     (Application & Rollback)
                                │
                                ▼
                 FeedbackTracker & Telemetry Log
```

---

## 🎯 Workloads Suportados & Limites

| Workload | Tolerância VRAM | GPU Target | Foco Operacional |
| :--- | :--- | :--- | :--- |
| **Gaming** | 92% | 70–97% | Estabilidade de Frame Time |
| **Render 3D** | 95% | 80–99% | Throughput sustentado de render |
| **Inference** | 88% | 65–92% | Minimização de latência de resposta |
| **Scientific** | 88% | 60–90% | Integridade de memória e precisão |
| **Mining** | 90% | 92–99% | Eficiência de carga contínua |

---

## 🛠️ Guia de Execução

### 1. Instalação
```bash
# Clone o repositório
git clone https://github.com/nobazzy/orquestra-resource-orchestrator.git
cd orquestra-resource-orchestrator/mem_orchestrator_v4/mem_orchestrator_v4

# Instale as dependências
pip install -r requirements.txt
```

### 2. Testes de Componentes
```bash
# Valida todos os 11 componentes do sistema
python main.py --test
```

### 3. Modo de Simulação
```bash
# Roda pipeline completo simulando estados de pressão de hardware
python main.py --simulate
```

### 4. Servidor de Telemetria (WebSocket)
Para permitir que processos externos enviem métricas:
```bash
export OPENAI_API_KEY="sk-..."
python main.py --websocket --ws-port 8765
```

### 5. Exemplo de Cliente para Envio de Métricas (Python)
```python
import asyncio
import json
import websockets

async def send_telemetry():
    uri = "ws://localhost:8765"
    async with websockets.connect(uri) as ws:
        payload = {
            "source": "render_process",
            "vram_percent": 87.5,
            "gpu_util": 94.0,
            "ram_percent": 60.0,
            "batch_time": 0.024,
            "throughput": 42.0,
            "temperature_c": 74.0,
            "offload_active": False,
        }
        await ws.send(json.dumps(payload))
        response = await ws.recv()
        print("Resposta do Orquestrador:", response)

asyncio.run(send_telemetry())
```

---

## 📂 Estrutura do Código

```
mem_orchestrator_v4/
├── monitor/          # Monitoramento de VRAM, RAM, temperatura e tipo de workload
├── brain/            # Integração LLM agnóstica (OpenAI, Claude, Groq) e prompts
├── executor/         # Safety Guard, parameter store e aplicação de políticas
├── history/          # Logs de decisão e tracker de feedback
└── telemetry_server  # Servidor WebSocket para ingestão em tempo real
```

---

## 📜 Licença
Distribuído sob a licença MIT.
