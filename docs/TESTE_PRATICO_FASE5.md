# Teste Prático Real (Fase 5) — Treino Cooperativo ao Vivo + Observação de Desktop

Validação prática de ponta a ponta do `OrchestratorV4` fora de cenário puramente sintético:
1. **Cenário Principal:** treino PyTorch real lendo `parameter_state.json` (`batch_size`, `gradient_accumulation_steps`, `offload_device`) do `ParameterStore` antes de cada step, controlado ao vivo por `OrchestratorV4._run_cycle()` em paralelo a um segundo processo CUDA alocando VRAM progressivamente.
2. **Cenário Secundário:** `--desktop-snapshot` observando passivamente **The Witcher 3 (`witcher3.exe`)** rodando na GPU real do usuário.

---

## 1. Condições Exatas de Execução

| Parâmetro | Valor medido |
|---|---|
| SO / CPU / RAM | Windows 11 (`10.0.26300`), Intel64 Family 6 Model 151 (i5-12400F), 16 GB RAM (`15.8 GB` úteis) |
| GPU / VRAM / Driver | NVIDIA GeForce RTX 5060 Ti (`8151.0 MB` / `7.96 GiB` via NVML), Driver `610.88` |
| PyTorch / CUDA | `2.11.0+cu128` (`torch.cuda.is_available() == True`) |
| Workload PyTorch cooperativo | `Conv2d(32→128→128→128→32)` + `GELU` + `SGD`, entradas `(batch, 32, 256, 256)`, `18` steps |
| Estado inicial `ParameterStore` | `batch_size=12`, `gradient_accumulation_steps=1`, `offload_device="disable"` |
| Alocador CUDA concorrente | Subprocesso PyTorch iniciando após `1.5 s`, alocando `+512 MB` a cada `0.65 s` até `4608 MB` e mantendo todos os blocos ativos |
| Configuração `OrchestratorV4` ao vivo | `orch_interval_s=0.45`, `hot_path_cooldown_s=0.8`, `hot_path_min_delta=0.0`, `llm_client=LocalNoOpLLMClient`, `llm_min_cycles=999` |
| Cota `vram_fraction` | `None` (Windows WDDM 100% nativo, sem limite sintético por processo) |

---

## 2. Como Reproduzir

```powershell
# Cenário principal ao vivo (com vs. sem Orquestra v4)
.\.venv\Scripts\python.exe scripts\practical_test.py `
  --worker-python D:\Backup_SSD\Projetos\mem-llm-orchestrator\mem_v3\.venv\Scripts\python.exe `
  --steps 18 --competitor-max-mb 4608 --json-out practical_real.json

# Cenário secundário (somente observação passiva do desktop atual)
.\.venv\Scripts\python.exe scripts\practical_test.py --desktop-snapshot
.\.venv\Scripts\python.exe main.py --snapshot

# Validação determinística sem GPU/PyTorch (CI)
.\.venv\Scripts\python.exe scripts\practical_test.py --mock --steps 14 --orch-interval 0.05 --hot-path-cooldown 0.03
```

---

## 3. Resultados — Cenário Principal (Treino Cooperativo ao Vivo)

| Métrica | Sem Orquestra (`without_orquestra`) | Com Orquestra v4 ao vivo (`with_orquestra_v4`) | Observação objetiva |
|---|---:|---:|---|
| Status / Steps | `ok` (`18 / 18`) | `ok` (`18 / 18`) | Ambos concluíram sem crash |
| Eventos OOM (`torch.cuda.OutOfMemoryError`) | `0` | `0` | Windows WDDM paginou excesso para RAM compartilhada |
| Amostras totais processadas | `216` (`batch=12, ga=1`) | `843` (`batch: 12→9→2, ga: 1→24`) | **`3.90x` mais amostras** por expansão de `grad_accum` |
| Tempo total do treino (`s`) | `14.1633` | `24.1565` | `+70.56%` devido ao `effective_batch` final `48` |
| Latência média / p95 / máx (`ms`) | `575.78 / 2504.31 / 3156.15` | `1288.87 / 5096.27 / 8784.09` | Pico nos steps 1–2 (`4445.5` e `8784.1 ms`) durante transição WDDM; steps 3–18 estáveis em `602.8–693.2 ms` |
| Throughput (`samples/s`) | `15.25` | `34.90` | **`+128.85%`** |
| Pico / VRAM final do worker (`MB`) | `3463.5 / 3463.5` | `3463.5 / 580.0` | **`-83.25%` de VRAM ativa** nos steps 3–18 |
| Pico / VRAM final do dispositivo (`MB` / `%`) | `8078.2 (99.11%)` / `7679.4 (94.2%)` | `7954.9 (97.59%)` / `5763.3 (70.7%)` | GPU voltou para **`68.8%–71.1%`** nos steps 3–18 mesmo com concorrente de `4608 MB` ativo |
| Parâmetros finais `(batch, grad_accum, offload)` | `(12, 1, disable)` | `(2, 24, disable)` | `batch` e `grad_accum` adaptados em tempo real via `parameter_state.json` |
| Ciclos `v4` / Coletor médio (`ms`) | `0 / 0.0` | `48 / 13.28` | `0` erros no thread do orquestrador (`orch_errors=[]`) |
| Auditoria SQLite (`audit_events`) | `0` registros | **`26` registros** | `24` emergências, `2` `hot_path`, `23` ações aplicadas, `13` bloqueadas (`SafetyGuard`), `2` limites no `ParameterStore` |

### Trilha Real de Auditoria (`audit_events` em SQLite)
- **Ciclo 1 (`hot_path`, `id=1`):** antes do concorrente saturar a GPU, reduziu o excesso de folga elevando `batch_size: 12 → 13`.
- **Ciclos 2–19 (`emergency`, `id=2..19`):** com o concorrente elevando a VRAM total a `95.9%–97.6%`, o `HotPathController` + `EffectiveBatchGuard` reduziram `batch_size: 13 → 11 → 9 → 10 → 8 → 6 → 4 → 2` e elevaram `gradient_accumulation_steps: 1 → 3 → 4 → ... → 18` (persistidos atomicamente via `ParameterStore._persist`).
- **Regra `SafetyGuard` R5 ao vivo (`id=3, 4, 7, 8, 12, 13, 22, 23, 26`):** bloqueou `9` tentativas repetidas com `guard_allowed=0` (`"R5: '...' bloqueado — piorou o resultado em ciclo recente"`).
- **Proteção de limites no `ParameterStore` (`id=21, 25`):** rejeitou `decrease batch_size` que zeraria o lote (`ParameterStore rejeitou batch_size: batch_size=0 fora do intervalo [1, 256]`), totalizando `orch_stats.errors = 2` tratados com segurança.
- **Estado cooperativo `offload_device`:** o trainer leu e honrou `offload_device` a cada step (pronto para ativar `torch.autograd.graph.save_on_cpu(pin_memory=True)` em `"cpu"`), mas permaneceu `"disable"` porque nenhuma regra determinística atual do `HotPathController` liga offload para CPU em pressão apenas de VRAM (apenas `_emergency_ram` altera `offload_device` quando RAM > 92%).

---

## 4. Resultados — Cenário Secundário (Observação Passiva de Jogo Real no Desktop)

Com **The Witcher 3 (`witcher3.exe`)** rodando ao vivo no desktop do usuário, o comando `scripts/practical_test.py --desktop-snapshot` (`3` amostras a `0.6 s`) e `main.py --snapshot` registraram apenas telemetria passiva (`read_only_observation=True`, `external_process_control=False`):

| Medição | Amostra 1 (`--desktop-snapshot`) | Amostra 2 / 3 (`--desktop-snapshot`) | `main.py --snapshot` |
|---|---:|---:|---:|
| Workload classificado | `unknown` (`conf=0.0`) | **`gaming` (`conf=0.65`)** | **`gaming` (`conf=0.65`)** |
| Processo dominante | `witcher3.exe` (`PID 18556`, `compute+graphics`) | `witcher3.exe` (`PID 18556`, `compute+graphics`) | `witcher3.exe` (`PID 18556`) |
| VRAM do processo dominante | `4612.04 MB` (`56.58%`) | `4580.04 MB` (`56.19%`) | `4580.04 MB` (`56.19%`) |
| RAM / CPU / GPU do processo | `1622.31 MB / 0.0% / 13.0%` | `1622.31 MB / 258.7–260.0% / 16.0%` | `1622.32 MB / 158.2% / 16.0%` |
| VRAM / GPU / RAM / Temp totais | `5.76 GB (72.4%) / 17% / 67.7% / 55°C` | `5.73 GB (72.0%) / 17% / 67.7% / 55°C` | `5.73 GB (72.0%) / 17% / 67.7% / 54°C` |
| Outros processos no top | `dwm.exe` (`362.11 MB`), `DualSenseX.exe` (`59.63 MB`), `chrome.exe` (`35.7 MB`) | `dwm.exe` (`362.11 MB`), `DualSenseX.exe` (`65.13–66.26 MB`), `chrome.exe` (`35.7 MB`) | `dwm.exe` (`362.11 MB`), `DualSenseX.exe` (`65.13 MB`), `chrome.exe` (`35.7 MB`) |
| Overhead do coletor | `35.101 ms` *(1ª amostra c/ PDH)* | `11.748 ms` *(amostra 3)* | `11.618 ms` (`avg 21.704 ms`) |

### O que o Orquestra controla vs. o que só observa (sem maquiagem)
- **Controla:** apenas processos/workloads cooperantes que consomem parâmetros do `ParameterStore` (como `scripts/practical_test.py` via `parameter_state.json`, ou um engine DeepSpeed ligado ao `Applier`).
- **Apenas observa:** jogos e aplicativos gráficos/renderizadores de terceiros (`witcher3.exe`, `dwm.exe`, Blender/Unreal/jogos fechados). O Orquestra mede VRAM/GPU via NVML + PDH e classifica o perfil (`gaming`), mas **não altera resolução, FPS, qualidade nem memória dentro de processos externos**.

---

## 5. Limitações

1. **Frequência de polling ajustada (`orch_interval_s=0.45`, `hot_path_cooldown_s=0.8`, `hot_path_min_delta=0.0`):** no `AdaptiveLoopScheduler` padrão de produção (`runtime/adaptive_scheduler.py`), o perfil `unknown` dorme `10–30 s` (`3 s` em emergência) e `scientific` dorme `20–60 s` (`5 s` em emergência), o que seria lento demais para reagir a picos de 15–25 segundos quando um processo concorrente abre subitamente.
2. **Inflação cumulativa de `gradient_accumulation_steps`:** sucessivas reduções críticas somam `grad_accum += magnitude` sem teto sobre o `effective_batch` original (`12 → 48`), aumentando o trabalho total (`843` vs. `216` amostras) e o tempo total de parede (`24.16 s` vs. `14.16 s`), apesar da redução de `-83.25%` na VRAM do worker e do ganho de `+128.85%` em `samples/s`.
3. **Sem acionamento automático de `offload_device="cpu"` por pressão de VRAM:** o trainer cooperativo implementa offload real de ativações via `torch.autograd.graph.save_on_cpu`, mas a política determinística atual do `HotPathController` não alterna `offload_device` para `"cpu"` quando apenas a VRAM sobe.
4. **Windows WDDM mascara OOM nativo:** sem `vram_fraction` artificial, a RTX 5060 Ti paginou o excesso para RAM compartilhada nos dois modos (`0` OOM); portanto o cenário principal mede mitigação real de thrashing/saturação de VRAM e redução drástica de memória alocada, não prevenção de crash `OutOfMemoryError` (coberto no cenário `pressure_oom` de `docs/BENCHMARK_FASE4.md`).
5. **Corrida única e `OverheadMonitor` em alta frequência:** execução única sem repetições/variância; além disso, rodando `_run_cycle()` a cada `0.45 s`, o próprio `OverheadMonitor` emitiu alertas reais de baixa eficiência (`0.29–0.50`) recomendando aumentar `loop_interval`.
