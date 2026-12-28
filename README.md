# 🎛️ Orquestra — Autonomous GPU & RAM Resource Orchestrator

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-0078D6)](#)
[![WebSocket](https://img.shields.io/badge/Telemetry-WebSocket%208765-orange)](#)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Autonomous GPU & RAM resource orchestrator with deterministic safety guards and telemetry.**

---

### 🟢 Status do Projeto (Fase 1 — Fundação)
* **Motor alvo:** `v4` (`OrchestratorV4`, arquitetura de 4 camadas).
* **Padrão seguro atual:** `main.py` usa `--engine v2` por padrão até que a Fase 3 conecte o `SafetyGuard` ao caminho de aplicação do `v4` (quando o `v4` passará a ser o padrão).
* **Ambiente alvo:** Windows nativo (suportando testes e CI multiplataforma Linux/Windows).

---

## 📌 Visão Geral da Arquitetura

O **Orquestra** coleta ou recebe telemetria de hardware (VRAM, RAM, temperatura, tempo de batch), classifica o workload ativo (`WorkloadDetector`), avalia decisões estratégicas e aplica alterações com proteção determinística do **Safety Guard** e rollback no `ParameterStore`.

```
            Workload Telemetry (VRAM, RAM, Temp, Batch Time)
                                │
                                ▼
                       WorkloadDetector
           (Gaming / Render 3D / Inference / Mining / Sim)
                                │
                                ▼
                   Brain (Heurísticas / Policy / LLM)
                                │
                                ▼
                         DecisionParser
                                │
                                ▼
                         SafetyGuard Engine
                      (Hard Rules + Anti-Oscillation)
                                │
                                ▼
                     ParameterStore & Applier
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

## 🛠️ Instalação e Execução

```bash
git clone https://github.com/nobazzy/orquestra-resource-orchestrator.git
cd orquestra-resource-orchestrator

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install -e ".[dev]"
```

### 1. Suíte de Testes (`pytest`), Smoke Test e Snapshot Local
```bash
pytest -v
python main.py --test
python main.py --snapshot   # leitura local GPU/RAM/processos/workload sem alterar parâmetros
```

### 2. Modo de Simulação (sem GPU real / sem chave de LLM)
```bash
# Engine v2 (padrão seguro com SafetyGuard)
python main.py --simulate --engine v2

# Engine v4 (arquitetura alvo de 4 camadas em integração)
python main.py --simulate --engine v4
```

### 3. Servidor de Telemetria (WebSocket)
```bash
export OPENAI_API_KEY="sk-..."
python main.py --websocket --ws-port 8765
```

---

## 📂 Estrutura do Código

```
orquestra-resource-orchestrator/
├── main.py                # CLI com --engine v2|v4 (padrão v2)
├── loop.py                # Engine v2 (padrão atual com SafetyGuard)
├── loop_v4.py             # Engine v4 alvo (4 camadas)
├── telemetry_server.py    # Servidor WebSocket para ingestão em tempo real
├── config.yaml            # Configuração padrão
├── pyproject.toml         # Empacotamento e configuração pytest
├── monitor/               # GPU (NVML), RAM, processos Windows (NVML+PDH) e WorkloadDetector
├── brain/                 # Parser, LLM client, módulos v3 (usados pelo v4) e v4
├── executor/              # SafetyGuard, ParameterStore, Applier, EffectiveBatchGuard
├── history/               # DecisionLog (JSON/SQLite) e FeedbackTracker
├── observability/         # Métricas Prometheus e tracing v2
├── replay/                # Gravação de sessões e benchmark runner
├── runtime/               # AdaptiveLoopScheduler e OverheadMonitor
└── tests/                 # Suíte pytest
```

---

## 📜 Licença
Distribuído sob a licença MIT — veja [LICENSE](LICENSE) (`Alexsandro Vasconcelos`).
