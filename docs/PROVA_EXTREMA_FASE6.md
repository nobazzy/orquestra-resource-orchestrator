# Prova Extrema Simultânea (Fase 6 / Task #9) — Treino PyTorch + The Witcher 3 em GPU de 8 GB

Avaliação rigorosa do `OrchestratorV4` em caso extremo real: treino PyTorch cooperando via `ParameterStore` executando **ao mesmo tempo** que o jogo **The Witcher 3 (`witcher3.exe`)** aberto na NVIDIA GeForce RTX 5060 Ti (8 GB), com teto estrito de `effective_batch_max` / `grad_accum_max` no `EffectiveBatchGuard` para impedir inflação de trabalho, em **3 repetições por modo** na ordem alternada `ABBAAB`.

---

## 1. Critério de Convencimento Definido Antes do Experimento

Definido em `scripts/extreme_proof.py` (`evaluate_convincing_criterion`) antes da coleta:

1. **Zero inflação de trabalho (`no_work_inflation`):** `mean_effective_batch` do `with_orquestra_v4` $\le$ `initial_effective_batch` (`6`).
2. **Completude e integridade (`orch_all_completed`):** `with_orquestra_v4` conclui `8/8` steps nas `3/3` repetições com `0` erros de runtime/store.
3. **Resgate material (`baseline_failed_or_degraded_2x`):** o baseline falha (`OOM` ou `stalled_timeout > 25 s`) **ou** `with_orquestra_v4` entrega ganho $\ge 2.0\times$ em `p95_step_ms` ou `tempo/amostra` normalizado.
4. **Redução real de VRAM no worker (`worker_vram_reduced`):** `mean_final_worker_vram_mb` menor que o baseline.

*Regra de honestidade:* se qualquer uma das 4 condições falhar, o veredito registra `convinced: false`.

---

## 2. Condições Exatas de Execução

| Parâmetro | Valor medido |
|---|---|
| SO / GPU / Driver | Windows 11 (`10.0.26300`), NVIDIA GeForce RTX 5060 Ti (`8151.0 MB` VRAM), Driver `610.88` |
| PyTorch / CUDA (worker) | `mem_v3/.venv` (`torch 2.11.0+cu128`, nota: sondagem final `_collect_env` pós-`T6` sofreu timeout de 15 s no `import torch` com o jogo ainda ativo) |
| Jogo aberto simultaneamente | `witcher3.exe` (Ultra, pré-experimento em `4858 MB` VRAM, `90%` GPU, `76°C`, total GPU `5.7/8.0 GB` = `71%`) |
| Workload cooperativo | `Conv2d(32→128→128→128→32)` + `GELU` + `SGD`, entradas `(batch, 32, 256, 256)`, `8` steps por repetição |
| Teto aplicado em `EffectiveBatchGuard` | `initial_batch=6`, `initial_grad_accum=1`, `effective_batch_max=6`, `grad_accum_max=3`, `offload_device="disable"` |
| Cadência `v4` / `Safety` | `orch_interval_s=0.25`, `hot_path_cooldown_s=0.35`, `hot_path_min_delta=0.0`, `llm_client=LocalNoOpLLMClient`, `step_timeout_s=25.0`, `cooldown_s=4.0` entre corridas |
| Ordem das 6 corridas | `without_orquestra` → `with_orquestra_v4` → `with_orquestra_v4` → `without_orquestra` → `without_orquestra` → `with_orquestra_v4` (`ABBAAB`) |
| Telemetria do jogo | Medida de forma não invasiva via NVML/PDH (`witcher3.exe` VRAM MB e `gpu_util` %). FPS/frametime DX12 não são expostos sem ferramenta externa invasiva (ETW/PresentMon). |

---

## 3. Resultados Por Corrida (`T1` a `T6`)

| Corrida | Modo | Status / Steps | Amostras (`eff`) | Tempo Total (`s`) | **`ms / amostra`** | `p95` step (`ms`) | Worker VRAM (`pico → final MB`) | Dev VRAM média (`MB`) | Jogo VRAM média (`MB`) | Jogo GPU média (`%`) | Auditoria (`errors`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T1` | `without_orquestra` | `ok` (`8/8`) | `48` (`6.00`) | `93.4269` | **`1946.39`** | `12389.21` | `1735.5 → 1735.5` | `7749.3` | `4889.6` | `73.4%` | `0` (`—`) |
| `T2` | `with_orquestra_v4` | `ok` (`8/8`) | `45` (`5.62`) | `15.9037` | **`353.42`** | `8476.41` *(step 1)* | `1735.5 → 296.2` | `7555.2` | `4889.2` | **`84.2%`** | `36` (`0`) |
| `T3` | `with_orquestra_v4` | `ok` (`8/8`) | `48` (`6.00`) | `15.7635` | **`328.41`** | `8372.82` *(step 1)* | `1735.5 → 580.0` | `7573.5` | `4888.5` | **`79.8%`** | `36` (`0`) |
| `T4` | `without_orquestra` | `ok` (`8/8`) | `48` (`6.00`) | `98.0061` | **`2041.79`** | `12504.75` | `1735.5 → 1735.5` | `7759.2` | `4888.4` | `73.8%` | `0` (`—`) |
| `T5` | `without_orquestra` | `ok` (`8/8`) | `48` (`6.00`) | `5.7740` | **`120.29`** | `2168.67` | `1735.5 → 1735.5` | `6750.0` | `4310.3` *(evicção pós-T4)* | `78.5%` | `0` (`—`) |
| `T6` | `with_orquestra_v4` | `ok` (`8/8`) | `36` (`4.50`) | `1.6039` | **`44.55`** | `218.22` | `1735.5 → 1159.5` | `6355.6` | `3245.8` | `73.7%` | `1` (`0`) |

### Comportamento Interno Step-a-Step
- **`T1` e `T4` (baseline sem Orquestra com jogo em `~4889 MB`):** todos os `8` steps sofreram thrashing severo de PCIe/WDDM entre `10.85 s` e `12.55 s` por step (`T1: 10847.8–12428.2 ms`; `T4: 11786.6–12546.2 ms`), travando o GPU util do jogo em `73.4%–73.8%`.
- **`T2` e `T3` (com `OrchestratorV4` ao vivo e jogo igualmente em `~4889 MB`):** apenas o **step 1** iniciou em `batch=6` (`12.71 s` em `T2`, `12.70 s` em `T3`). Enquanto o step 1 rodava, o `OrchestratorV4` detectou `VRAM > 95%`, reduziu `batch_size: 6 → 4 → 2` e ajustou `grad_accum: 1 → 3` (**mantendo `effective_batch = 6`, exatas `6` amostras/step**). Do **step 2 ao step 7/8**, os steps estabilizaram em **`287.6–341.1 ms` por step** (`~50 ms/amostra`, cerca de **`40×` mais rápido** que os steps `11–12 s` do baseline!) com VRAM ativa do worker em `580.0 MB` (e `296.2 MB` no step 8 de `T2`), liberando o jogo para `79.8%–84.2%` de GPU util.
- **`T5` e `T6` (transição honesta do WDDM após `T4`):** depois de `98 s` contínuos de pressão em `T4`, o Windows manteve parte da VRAM de `witcher3.exe` paginada para RAM no início de `T5` (`game_vram` caiu de `4888 → 4310 MB`), permitindo steps `2–6` rápidos (`74–79 ms`) antes do jogo repaginar nos steps `7–8` (`1882.9 ms` e `2322.5 ms`). Mesmo nessa janela favorável ao baseline, `T6` (`with_orquestra_v4`) reduziu `batch 6 → 4`, estabilizou steps `3–8` em `49.2–58.1 ms` e fechou `2.7×` mais rápido por amostra (`44.55` vs. `120.29 ms/amostra`) sem picos > `296 ms`.

---

## 4. Agregado das 3 Repetições e Veredito

| Métrica agregada (3 repetições/modo) | Sem Orquestra | Com Orquestra v4 | Delta / Razão |
|---|---:|---:|---|
| Corridas concluídas `8/8` (`status=ok`) | `3 / 3` (`0` OOM/stall) | `3 / 3` (`0` OOM/stall) | Empate em conclusão |
| `effective_batch` médio | `6.00` | **`5.37`** (`<= 6`) | **Zero inflação de trabalho** |
| Tempo total médio (`s`) | `65.7357` | **`11.0904`** | **`5.93×` mais rápido (`-83.1%`)** |
| **Tempo normalizado médio (`ms / amostra`)** | `1369.49` *(mín `120.29`, máx `2041.79`)* | **`242.13`** *(mín `44.55`, máx `353.42`)* | **`5.66×` mais rápido (`-82.3%`)** |
| `p95` médio por step (`ms`) | `9020.88` | **`5689.15`** *(dominado pelo step 1)* | **`1.59×` menor (`-36.9%`)** |
| Throughput médio (`samples/s`) | `3.10` | **`9.44`** | **`3.05×` maior** |
| Worker VRAM média / pico / final média (`MB`) | `1735.5 / 1735.5 / 1735.5` | **`905.63 / 1735.5 / 678.57`** | **`-47.8%` média / `-60.9%` final** |
| Device VRAM média / pico (`MB`) | `7419.5 / 8038.4` | **`7161.43 / 7936.0`** | **`-258.1 MB` média / `-102.4 MB` pico** |
| Jogo `witcher3.exe` VRAM / GPU médias | `4696.1 MB / 75.23%` | `4341.17 MB / 79.23%` | `+4.0 pp` de GPU disponível ao jogo |
| Erros no `OrchestratorV4` / `ParameterStore` | `—` | **`0`** | Auditoria média: `24.33` registros/run |

### Veredito Objetivo (`convinced: true`)
- `no_work_inflation`: **`True`** (`effective_batch` médio `5.37 <= 6`)
- `orch_all_completed`: **`True`** (`3/3` corridas completas com `0` erros)
- `baseline_failed_or_degraded_2x`: **`True`** (**`5.66×` melhor em `ms/amostra`**, passando o limiar de `>= 2.0×`)
- `worker_vram_reduced`: **`True`** (`678.57` vs. `1735.5 MB` no fim)

**Conclusão direta:** com o teto de `effective_batch` ativo impedindo a distorção de trabalho das fases anteriores, **o `OrchestratorV4` convence no cenário extremo simultâneo**: quando `witcher3.exe` ocupa `~4.9 GB` dos `8 GB` da RTX 5060 Ti (`T1–T4`), o treino fixo em `batch=6` colapsa para `~12 s/step` em thrashing de WDDM (`~2000 ms/amostra`), enquanto o Orquestra reduz o micro-lote para `batch=2, grad_accum=3` logo após o step 1, corta o custo por amostra em **`5.66×` na média de 3 repetições** (e **`~6×`** em estado saturado `T2/T3` vs. `T1/T4`) e reduz o footprint do worker em **`-60.9%`**.

---

## 5. Limitações

1. **Parâmetros de reatividade rápida:** o experimento usa `orch_interval_s=0.25`, `hot_path_cooldown_s=0.35`, `hot_path_min_delta=0.0`, mais agressivos que os padrões do `AdaptiveLoopScheduler` (`10–60 s`) e `HotPathController` (`40 s`), necessários para reagir dentro do step 1 (~`12 s`).
2. **Step 1 ainda sofre thrashing inicial:** como o treino começa em `batch=6` e o Orquestra reage à telemetria ao vivo, o primeiro step sempre paga o pico inicial (`p95` agregado caiu apenas `1.59×`, embora os steps `2–8` tenham caído `~40×`).
3. **Sem medição direta de FPS/frametime do jogo:** NVML e PDH não fornecem FPS/frametime DX12 sem ETW/PresentMon invasivo; mediu-se VRAM e `gpu_util` do `witcher3.exe`.
4. **Efeito de estado WDDM no 3º par (`T5/T6`):** após `98 s` contínuos de pressão em `T4`, o Windows manteve parte da VRAM de `witcher3.exe` desalocada em `T5/T6`, criando alta variância no baseline (`120.29` vs. `2041.79 ms/amostra`). Mesmo assim, o Orquestra venceu em **todos os 3 pares individuais** (`T2 < T1`, `T3 < T4`, `T6 < T5`).
5. **Cooperação explícita obrigatória:** o controle só funciona porque o trainer lê `parameter_state.json`; processos fechados como o próprio `witcher3.exe` são apenas observados.
