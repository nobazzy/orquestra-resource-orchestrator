# 🎛️ Orquestra — Autonomous GPU & RAM Resource Orchestrator

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-0078D6)](#)
[![WebSocket](https://img.shields.io/badge/Telemetry-WebSocket%208765-orange)](#)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Autonomous GPU & RAM resource orchestrator with deterministic safety guards and telemetry.**

---

### 🟢 Status do Projeto (Fase 3 — Policy Determinística e Safety Guard)
* **Motor padrão:** `v4` (`OrchestratorV4`, arquitetura de 4 camadas), com todas as mutações passando obrigatoriamente por `SafetyGuard` + `Applier` + trilha de auditoria (`--engine v2` preservado como fallback).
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
# Engine v4 (padrão: 4 camadas com SafetyGuard e auditoria)
python main.py --simulate

# Engine v2 (fallback legado)
python main.py --simulate --engine v2
```

### 3. Servidor de Telemetria (WebSocket)
```bash
export OPENAI_API_KEY="sk-..."
python main.py --websocket --ws-port 8765
```

### 4. Benchmark Reproduzível CUDA (`v4` vs. Baseline)
```bash
# Reproduz benchmark real com PyTorch CUDA (requer torch instalado)
python scripts/benchmark_vram.py --scenario all --json-out bench_results.json

# Validação determinística sem GPU/PyTorch
python scripts/benchmark_vram.py --mock --scenario all
```
Veja condições completas e resultados medidos na RTX 5060 Ti em [docs/BENCHMARK_FASE4.md](docs/BENCHMARK_FASE4.md).

### 5. Teste Prático Real (Treino Cooperativo + Desktop Snapshot)
```bash
# Treino PyTorch cooperando ao vivo com ParameterStore + OrchestratorV4 + pressão CUDA concorrente
python scripts/practical_test.py --steps 18 --competitor-max-mb 4608 --json-out practical_real.json

# Observação passiva de jogo/render aberto no desktop (somente leitura)
python scripts/practical_test.py --desktop-snapshot
```
Veja resultados completos ao vivo na RTX 5060 Ti (incluindo observação passiva com The Witcher 3) em [docs/TESTE_PRATICO_FASE5.md](docs/TESTE_PRATICO_FASE5.md).

### 6. Prova Extrema Simultânea (Treino + Jogo Real Aberto, 3 Repetições)
```bash
# Treino cooperando com ParameterStore + EffectiveBatchGuard limitado enquanto witcher3.exe roda na GPU
python scripts/extreme_proof.py --steps 8 --initial-batch 6 --effective-batch-max 6 --grad-accum-max 3 --repetitions 3 --json-out extreme_results.json

# Validação determinística sem GPU/jogo (CI)
python scripts/extreme_proof.py --mock --orch-interval 0.04 --hot-path-cooldown 0.02 --cooldown 0.0
```
Veja os dados das 6 corridas alternadas (`ABBAAB`) com The Witcher 3 aberto em [docs/PROVA_EXTREMA_FASE6.md](docs/PROVA_EXTREMA_FASE6.md).

---

## 📂 Estrutura do Código

```
orquestra-resource-orchestrator/
├── main.py                # CLI com --engine v4|v2 (padrão v4)
├── loop.py                # Engine v2 (fallback legado com SafetyGuard)
├── loop_v4.py             # Engine v4 padrão (4 camadas + SafetyGuard + auditoria)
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
├── scripts/               # benchmark_vram.py, practical_test.py e extreme_proof.py
├── docs/                  # Relatórios (BENCHMARK_FASE4.md, TESTE_PRATICO_FASE5.md, PROVA_EXTREMA_FASE6.md)
└── tests/                 # Suíte pytest
```

---

## 📜 Licença
Distribuído sob a licença MIT — veja [LICENSE](LICENSE) (`Alexsandro Vasconcelos`).
