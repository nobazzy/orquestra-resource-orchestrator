# Benchmark Fase 4 — Com vs. Sem Orquestra (v4) em Carga CUDA Real

Comparação reproduzível entre execução **sem orquestrador (`without_orquestra`)** e **com `OrchestratorV4` (`with_orquestra_v4`)** executando o mesmo workload PyTorch CUDA (`Conv2d(32→128→128→128→32)` + `GELU` + `SGD`, entradas `(batch, 32, 256, 256)`) sob pressão real de VRAM e em estado estacionário.

## 1. Condições Exatas de Execução

| Parâmetro | Valor medido |
|---|---|
| SO | Windows 11 (`10.0.26300`, AMD64) |
| CPU | Intel64 Family 6 Model 151 Stepping 2 (i5-12400F, 16 GB RAM) |
| GPU | NVIDIA GeForce RTX 5060 Ti (`8151.0 MB` / `7.96 GiB` VRAM via NVML) |
| Driver NVIDIA | `610.88` |
| PyTorch / CUDA | `2.11.0+cu128` (`torch.cuda.is_available() == True`) |
| Python (orquestrador / worker) | `3.12.10` / worker `mem_v3/.venv` com `torch 2.11.0+cu128` |
| Config de ciclo `v4` no benchmark | `hot_path_cooldown_s = 0.0`, `hot_path_min_delta = 0.0`, caminho completo `StateCollector` + `RiskEngine` + `HotPathController` + `SafetyGuard` + `EffectiveBatchGuard` + `DecisionLog` (SQLite) |

> **Nota de transparência (Windows WDDM):** no Windows 11 com driver `610.88`, exceder os 8 GB físicos de VRAM faz o gerenciador de memória WDDM migrar páginas para a RAM do sistema (Shared GPU Memory) antes de lançar `OutOfMemoryError`, trocando o crash imediato por degradação severa de latência sobre PCIe. Por isso o benchmark separa explicitamente o cenário `pressure_oom` (cota estrita por processo `vram_fraction=0.62`, reproduzindo OOM CUDA determinístico) do cenário `wddm_thrashing` (WDDM nativo sem cota artificial) e de `steady_state` (sem pressão).

## 2. Como Reproduzir

No mesmo ambiente Python com `orquestra` e `torch` instalados:

```bash
python scripts/benchmark_vram.py --scenario all --json-out bench_results.json
```

Se `torch` estiver em outro `.venv` (como neste ambiente Windows):

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_vram.py `
  --worker-python D:\Backup_SSD\Projetos\mem-llm-orchestrator\mem_v3\.venv\Scripts\python.exe `
  --scenario all
```

Para validar o pipeline de benchmark e métricas sem GPU/PyTorch (modo usado no CI):

```bash
python scripts/benchmark_vram.py --mock --scenario all
```

## 3. Resultados Comparáveis (RTX 5060 Ti)

### Cenário A — `pressure_oom` (cota dedicada `vram_fraction=0.62`, concorrente `1800 MB`, buffer `+220 MB/step`, alvo 12 steps)

| Métrica | Sem Orquestra | Com Orquestra (`v4`) | Delta |
|---|---:|---:|---|
| Status | `oom_error` (crash step 6) | `ok` | **OOM evitado (`True`)** |
| Steps concluídos | `5 / 12` | `12 / 12` | `+7 steps` |
| Eventos OOM reais | `1` | `0` | `-1 OOM` |
| Amostras totais processadas | `60` | `128` | `+68` |
| Tempo do loop de treino (`s`) | `2.9296` | `4.1745` | `+42.49%` *(completou 12/12 vs. abortar no 6)* |
| Latência média / p95 por step (`ms`) | `201.10 / 271.28` | `170.39 / 236.78` | `-15.27%` média / `-12.72%` p95 |
| Throughput (`samples/s`) | `20.48` | `30.66` | **`+49.71%`** |
| Pico de alocação no worker (`MB`) | `4201.4` | `4071.5` | **`-129.9 MB`** |
| Pico de VRAM do dispositivo (`MB` / `%`) | `7883.2` (`96.71%`) | `7905.2` (`96.98%`) | `+22.0 MB` *(antes da redução `12→3`)* |
| Ações aprovadas / eventos SQLite | `0 / 0` | `11 / 8` | — |
| Overhead médio do coletor (`ms/ciclo`) | `0.0` | `12.06` (`263.39 ms` total) | — |

Erro real observado sem Orquestra no step 6:
`CUDA out of memory. Tried to allocate 384.00 MiB ... 4.93 GiB allowed; Of the allocated memory 3.82 GiB is allocated by PyTorch, and 996.59 MiB is reserved by PyTorch but unallocated.`

### Cenário B — `wddm_thrashing` (WDDM nativo sem `memory_fraction`, concorrente `3400 MB` no step 4, alvo 12 steps)

| Métrica | Sem Orquestra | Com Orquestra (`v4`) | Delta |
|---|---:|---:|---|
| Status | `ok` | `ok` | Ambos concluíram `12 / 12` |
| Amostras totais processadas | `144` (`b=12, ga=1`) | `309` (`b: 12→4, ga: 1→7`) | `+165` amostras (`+114.6%` trabalho) |
| Tempo do loop de treino (`s`) | `8.2335` | `16.6651` | **`+102.41%`** *(pior em tempo total)* |
| Latência média / p95 por step (`ms`) | `476.50 / 1949.81` | `1127.47 / 4383.20` | pior durante transição `steps 6–7` |
| Throughput (`samples/s`) | `17.49` | `18.54` | **`+6.00%`** |
| Pico máximo worker no run (`MB`) | `3463.5` | `3463.5` | `0.0 MB` *(atingido antes do step 4)* |
| Memória ativa do worker após estabilizar (`steps 10–12`) | `3463.5 MB` | **`1161.0 MB`** | **`-66.5%` no regime final** |
| VRAM do dispositivo ao final (`step 12`) | `7942.6 MB` (`97.4%`) | **`6505.2 MB` (`79.8%`)** | **`-1437.4 MB` (`-17.6 pp`)** |
| Ações aprovadas / eventos SQLite | `0 / 0` | `8 / 5` | — |
| Overhead médio do coletor (`ms/ciclo`) | `0.0` | `11.75` (`221.72 ms` total) | — |

**Achado técnico importante neste cenário:** o `HotPathController._critical_vram` adiciona `gradient_accumulation_steps += magnitude` a cada redução de `batch_size` sem limitar o produto `batch_size * grad_accum` ao `effective_batch` inicial (`12`). Com sucessivas reduções críticas (`12→10→8→6`), `grad_accum` saltou para `7`, elevando o lote efetivo para `28–42` amostras por step (`309` amostras totais vs. `144` do baseline). Isso ampliou a duração das iterações de transição (`3321.5 ms` no step 6 e `5680.8 ms` no step 7) e dobrou o tempo total de parede, apesar de recuperar a folga de VRAM para `79.8%` e entregar ganho líquido de `+6.00%` em `samples/s`.

### Cenário C — `steady_state` (sem pressão de VRAM, `initial_batch=8`, 14 steps)

| Métrica | Sem Orquestra | Com Orquestra (`v4`) | Delta |
|---|---:|---:|---|
| Status | `ok` (`14 / 14`) | `ok` (`14 / 14`) | — |
| Amostras totais processadas | `112` (`b=8`) | `125` (`b: 8→9` no step 1) | `+13` amostras |
| Tempo do loop de treino (`s`) | `1.6602` | `1.8212` | **`+9.70%`** *(overhead real)* |
| Latência média / p95 por step (`ms`) | `103.12 / 113.67` | `114.42 / 130.13` | `+10.96%` / `+14.48%` |
| Throughput (`samples/s`) | `67.46` | `68.64` | `+1.75%` |
| Pico de alocação no worker (`MB`) | `2311.5` | `2599.5` | `+288.0 MB` |
| Pico de VRAM do dispositivo (`MB` / `%`) | `5025.9` (`61.66%`) | `5512.9` (`67.63%`) | `+487.0 MB` (`+5.97 pp`) |
| Overhead médio do coletor (`ms/ciclo`) | `0.0` | `11.52` (`186.23 ms` total) | — |

**Conclusão honesta:** em carga estável sem pressão (`61.66%` de VRAM), o ganho de throughput é mínimo (`+1.75%`, impulsionado pelo ajuste oportunista `batch_size: 8 → 9` via `_normal_pid` no step 1) e custa **`+9.70%` no tempo total** e **`+288.0 MB` de VRAM**, com custo fixo de telemetria/decisão de **`~11.5–12.1 ms/ciclo`** (NVML + PDH + `RiskEngine`/`HotPath`/SQLite). O ganho material do `OrchestratorV4` aparece sob pressão real próxima do limite físico (`pressure_oom`), onde evitou OOM fatal e manteve `30.66 samples/s` (`+49.71%`).
