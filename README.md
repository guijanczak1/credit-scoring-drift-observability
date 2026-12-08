# Credit Scoring — Drift, Qualidade de Dados e Governança em Produção

Camada de **sustentação e confiabilidade** para um modelo de credit scoring que
degrada em silêncio depois de uma mudança econômica (inflação, crédito mais caro,
desemprego e um novo perfil de cliente).

O projeto treina um classificador de inadimplência e o cerca de quatro proteções:

1. **Data contracts (Pandera)** barram dados ruins antes que cheguem ao modelo.
2. **Detecção de drift (Evidently AI + PSI + Kolmogorov-Smirnov)** compara a
   produção, mês a mês, com o dataset de referência usado no treino.
3. **Observabilidade (logs JSON centralizados + MLflow + painel HTML)** mostra a
   saúde do pipeline, a estabilidade da infraestrutura (CPU, memória, disco), a
   latência, o volume, o drift e os alertas.
4. **Governança (LGPD)**: pseudonimização, minimização, base legal, retenção,
   auditoria de viés e uma **análise causal** da degradação.

```bash
python -m credit_monitor all     # baixa os dados, treina, simula 6 meses e monitora
```

---

## Sumário

- [Arquitetura](#arquitetura)
- [Como executar](#como-executar)
- [Dataset e separação Referência × Produção](#dataset-e-separação-referência--produção)
- [Etapa 1 — Validação de dados e contratos](#etapa-1--validação-de-dados-e-contratos)
- [Etapa 2 — Simulação e detecção de drift](#etapa-2--simulação-e-detecção-de-drift)
- [Etapa 3 — Observabilidade de pipelines e modelos](#etapa-3--observabilidade-de-pipelines-e-modelos)
- [Etapa 4 — Governança, LGPD e causalidade](#etapa-4--governança-lgpd-e-causalidade)
- [Lições aprendidas e plano de ação](#lições-aprendidas-e-plano-de-ação)
- [Qualidade de código](#qualidade-de-código)
- [Estrutura do repositório](#estrutura-do-repositório)

---

## Arquitetura

```mermaid
flowchart LR
    subgraph Origem["Sistema de origem"]
        RAW["Lote mensal<br/>CPF + atributos + alvo"]
    end
    subgraph Pipeline["Pipeline de monitoramento (credit_monitor)"]
        ING[ingest] --> PRIV["privacy<br/>HMAC do CPF + minimização"]
        PRIV --> VAL{"validate<br/>contrato Pandera"}
        VAL -- reprovado --> Q[("quarentena<br/>+ alerta DATA_QUALITY")]
        VAL -- aprovado --> SC["score<br/>modelo campeão"]
        SC --> DR["drift<br/>Evidently + PSI + KS"]
        DR --> PERF["performance<br/>AUC, recall, KS"]
        PERF --> AL["alerts<br/>regras e severidade"]
    end
    subgraph Observabilidade
        LOG[("logs JSONL<br/>reports/logs")]
        ML[("MLflow<br/>treino, registry, monitoramento")]
        DASH["dashboard.html<br/>+ relatórios Evidently"]
        CAUSAL["análise causal<br/>+ viés por idade"]
    end
    RAW --> ING
    Pipeline -. cada etapa .-> LOG
    AL --> ML
    AL --> DASH
    SC --> CAUSAL
```

| Peça | Biblioteca | Onde |
|---|---|---|
| Modelo baseline | scikit-learn (`HistGradientBoostingClassifier` × `LogisticRegression`) | `src/credit_monitor/model/` |
| Data contract | Pandera | `src/credit_monitor/contracts/` |
| Drift e relatórios | Evidently AI 0.7, SciPy (KS), PSI próprio | `src/credit_monitor/monitoring/` |
| Rastreamento | MLflow 3 (SQLite local, model registry) | `src/credit_monitor/monitoring/tracking.py` |
| Logs | `logging` com formatador JSON Lines | `src/credit_monitor/logging_conf.py` |
| Painel | Plotly (HTML) + Matplotlib (PNG do README) | `reports/dashboard.html`, `reports/figures/` |

---

## Como executar

Requer Python 3.12 e [uv](https://docs.astral.sh/uv/) (ou `pip install -e .`).

```bash
uv sync                                   # instala dependências (inclui dev)
cp .env.example .env                      # opcional: defina PSEUDONYM_SALT

uv run python -m credit_monitor all       # pipeline completo (~1 min)
```

Ou passo a passo, na ordem do enunciado:

| Comando | Etapa | O que faz |
|---|---|---|
| `python -m credit_monitor download` | 1 | Baixa o *Give Me Some Credit* do OpenML (sem credencial) |
| `python -m credit_monitor prepare` | 1 | Aplica privacidade e contrato (modo `filter`) e separa Referência × pool de Produção |
| `python -m credit_monitor train` | 1 | Treina os candidatos, salva o campeão e registra no MLflow |
| `python -m credit_monitor validate data/samples/lote_corrompido.csv` | 1 | Demonstra o contrato **bloqueando** um lote (sai com código 1) |
| `python -m credit_monitor simulate` | 2 | Gera 6 lotes mensais com data drift e concept drift |
| `python -m credit_monitor monitor` | 2 e 3 | Pipeline de monitoramento: Evidently, alertas, MLflow, causa, viés e painel |
| `python -m credit_monitor dashboard` | 3 | Regera só o painel a partir dos artefatos |

Para ver o MLflow:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

Os relatórios ficam em `reports/`: abra `reports/dashboard.html` e
`reports/evidently/month_06.html` no navegador.

---

## Dataset e separação Referência × Produção

**Give Me Some Credit** (competição Kaggle de 2011, espelho público no
[OpenML, id 46929](https://www.openml.org/d/46929)): 150.000 tomadores, alvo
`SeriousDlqin2yrs` (atraso de 90+ dias em dois anos), 6,7% de inadimplência.

| Coluna original | Nome no projeto | Significado |
|---|---|---|
| `RevolvingUtilizationOfUnsecuredLines` | `revolving_utilization` | uso do limite rotativo |
| `age` | `age` | idade |
| `NumberOfTime30-59DaysPastDueNotWorse` | `late_30_59` | atrasos de 30–59 dias |
| `DebtRatio` | `debt_ratio` | comprometimento da renda com dívidas |
| `MonthlyIncome` | `monthly_income` | renda mensal |
| `NumberOfOpenCreditLinesAndLoans` | `open_credit_lines` | linhas de crédito abertas |
| `NumberOfTimes90DaysLate` | `late_90` | atrasos de 90+ dias |
| `NumberRealEstateLoansOrLines` | `real_estate_loans` | financiamentos imobiliários |
| `NumberOfTime60-89DaysPastDueNotWorse` | `late_60_89` | atrasos de 60–89 dias |
| `NumberOfDependents` | `dependents` | dependentes |
| `SeriousDlqin2yrs` | `default_2y` | **alvo**: inadimplência grave |

A separação é física e os conjuntos nunca se misturam:

| Conjunto | Linhas | Uso |
|---|---:|---|
| Bruto | 150.000 | entrada da curadoria |
| Quarentena (reprovado no contrato) | 32.478 | dados sujos do próprio dataset público |
| **Referência** (`data/reference/reference.parquet`) | 58.761 | treino (80%) e teste (20%) do modelo; o teste pontuado é a base de comparação do drift |
| **Pool de Produção** (`data/reference/production_pool.parquet`) | 58.761 | origem dos 6 lotes mensais de 8.000 clientes, sorteados sem reposição |

---

## Etapa 1 — Validação de dados e contratos

### O contrato

`src/credit_monitor/contracts/schema.py` define um `DataFrameSchema` Pandera
`strict`, com coerção de tipos e validação `lazy` (todas as falhas de uma vez).
São **dez regras rígidas**:

| # | Regra | Definição |
|---|---|---|
| 1 | Sem nulos | nenhuma coluna aceita valor ausente (renda incluída) |
| 2 | Idade | 18 ≤ `age` ≤ 100 |
| 3 | Renda | 100 ≤ `monthly_income` ≤ 250.000 |
| 4 | Rotativo | 0 ≤ `revolving_utilization` ≤ 10 |
| 5 | Endividamento | 0 ≤ `debt_ratio` ≤ 50 |
| 6 | Atrasos | 0 ≤ `late_*` ≤ 20 (os códigos 96/98 do sistema de origem são erro) |
| 7 | Pseudonimização | `client_id` = token hexadecimal de 16 caracteres, único: **nenhum CPF passa** |
| 8 | Duplicatas | a mesma combinação de atributos não pode repetir |
| 9 | Estrutura | nenhuma coluna fora do contrato e nenhuma faltando |
| 10 | Alvo | `default_2y` ∈ {0, 1} nos lotes rotulados |

As faixas usam uma checagem própria que também avalia colunas com texto
misturado: um `"nao_informado"` na idade não esconde os menores de idade do mesmo lote.

O contrato roda em dois modos:

- **`block` (produção):** qualquer violação reprova o **lote inteiro**. A ingestão
  para (`ContractViolation`), o lote vai para `data/quarantine/`, sai um alerta
  `DATA_QUALITY` crítico e o modelo não vê nenhuma linha.
- **`filter` (curadoria do histórico):** as linhas reprovadas vão para a
  quarentena e as demais seguem. Só é usado uma vez, para montar a referência.

Cada validação gera `reports/data_quality/contract_<lote>.html` e `.json`.

### O contrato no dado real

O próprio dataset público é sujo. A curadoria do histórico reprovou **32.478
linhas** (21,7%) com 79.813 violações. As principais:

| Coluna | Regra | Violações |
|---|---|---:|
| `monthly_income` | sem nulos | 29.731 |
| `debt_ratio` | faixa 0–50 (dívida em valor absoluto quando a renda falta) | 25.934 |
| `dependents` | sem nulos / tipo inteiro | 3.924 |
| `monthly_income` | faixa 100–250.000 (renda 0 ou de milhões) | 2.297 |
| todas | duplicatas | 1.000 linhas |
| `late_30_59`, `late_60_89`, `late_90` | códigos 96/98 | 269 cada |
| `revolving_utilization` | faixa 0–10 (até 50.708) | 241 |
| `age` | faixa 18–100 (idade 0, mais de 100) | 14 |

Relatório: [`reports/data_quality/contract_historico_bruto.html`](reports/data_quality/contract_historico_bruto.html).

### Lote corrompido sendo bloqueado

`data/samples/lote_corrompido.csv` simula uma falha de integração: 306 linhas com
renda nula e negativa, menores de idade, idade 150, texto (`"nao_informado"`) no
campo de idade, código 98 em atrasos, dependentes nulos e 6 linhas duplicadas.

```text
$ python -m credit_monitor validate data/samples/lote_corrompido.csv
REPROVADO — ingestão bloqueada (165 violações). Relatório reports/data_quality/contract_lote_corrompido.html
           column                      check  failures   examples
   monthly_income               not_nullable        12   nan
              age          in_range(18, 100)        10   16, 150, nao_informado
   monthly_income  in_range(100.0, 250000.0)         4   -2500.0
          late_90            in_range(0, 20)         4   98
              age      coerce_dtype('int64')         3   nao_informado
       dependents               not_nullable         3   nan
   (todas as colunas) multiple_fields_uniqueness    12   6 pares duplicados
$ echo $?
1
```

No pipeline de monitoramento, o mesmo lote chega entre os meses 3 e 4. Ele é
barrado na etapa `validate`, as etapas seguintes não rodam e o painel mostra a
tarefa em vermelho. O CI repete a demonstração no job `data-contract`: o build
falha se o contrato **aprovar** esse arquivo.

### Modelo baseline

Treinado só na Referência (split estratificado 80/20, `random_state=42`). O
limiar de decisão maximiza o F1 da classe inadimplente no treino.

| Modelo | ROC-AUC | PR-AUC | KS | Precisão | Recall | Aprovação |
|---|---:|---:|---:|---:|---:|---:|
| Regressão logística (log1p + padronização, `class_weight=balanced`) | 0,843 | 0,372 | 0,533 | 0,394 | 0,472 | 91,7% |
| **HistGradientBoosting (campeão)** | **0,850** | 0,371 | **0,556** | 0,428 | 0,409 | 93,4% |

O campeão é salvo em `models/credit_model.joblib` (com `model_metadata.json`:
limiar 0,264, métricas, hash do dataset de referência e versão do sklearn) e
registrado no MLflow como `credit-scoring`, alias `champion`. O treino falha se a
ROC-AUC ficar abaixo de 0,80.

---

## Etapa 2 — Simulação e detecção de drift

### Cenário simulado

`src/credit_monitor/simulation/drift.py` gera seis lotes mensais. A intensidade
`t` cresce linearmente de 0 (mês 1) a 1 (mês 6). **O mês 1 não tem drift**: é o
grupo de controle (o monitor não pode alertar à toa).

| Tipo | Variável | Mudança no mês 6 | Narrativa econômica |
|---|---|---|---|
| Data drift | `monthly_income` | renda **nominal** +40% | inflação acumulada |
| Data drift | `debt_ratio` | +60% | juros maiores, parcelas maiores |
| Data drift | `revolving_utilization` | +50% | uso do rotativo para fechar o mês |
| Data drift | `age` | idades 25% mais próximas de 18 | aquisição digital atrai clientes jovens |
| Concept drift | P(inadimplência \| X) | até 4% dos bons pagadores passam a inadimplir sem sinal nas features | **desemprego**, variável que o modelo não observa |
| Concept drift | P(inadimplência \| X) | até +4 p.p. para quem tem rotativo e endividamento altos | estresse financeiro acima do que o histórico ensinou |

A inadimplência real sobe de 6,9% (mês 1) para 12,6% (mês 6). Os valores
alterados são limitados às faixas do contrato, como faria o sistema de origem.

### Detecção

Para cada lote aprovado no contrato, o monitor compara a produção com o teste da
Referência:

- **Evidently AI** (`DataDriftPreset` com PSI + `ClassificationPreset`, com
  testes): um HTML por mês em `reports/evidently/`. Versionamos
  [`month_01`](reports/evidently/month_01.html),
  [`month_04`](reports/evidently/month_04.html) e
  [`month_06`](reports/evidently/month_06.html) (4,5 MB cada); os demais são
  regerados pelo comando `monitor`.
- **PSI** próprio (faixas pelos decis da referência; variáveis discretas com uma
  faixa por valor) e **Kolmogorov-Smirnov** de duas amostras (SciPy), em
  `reports/drift_statistics.csv`.

Critério de decisão: **PSI**, o padrão do mercado de crédito: < 0,10 estável,
0,10–0,25 atenção, ≥ 0,25 crítico. Com 8.000 linhas por lote, o p-valor do KS
acusa diferenças mínimas, então o KS entra como evidência complementar (a
estatística D sai junto do PSI em cada alerta).

### Resultado

![PSI por variável e mês](reports/figures/psi_heatmap.png)

| Mês | PSI `age` | PSI `debt_ratio` | PSI `monthly_income` | PSI `revolving_utilization` | KS `debt_ratio` | Features com drift | PSI do score | ROC-AUC | Inadimplência real |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,00 | 0,00 | 0,00 | 0,00 | 0,015 | 0% | 0,001 | 0,848 | 6,9% |
| 2 | 0,02 | 0,03 | 0,01 | 0,01 | 0,075 | 0% | 0,012 | 0,803 | 7,9% |
| 3 | 0,08 | 0,08 | 0,04 | 0,04 | 0,122 | 0% | 0,041 | 0,757 | 9,2% |
| 4 | **0,14** | **0,17** | 0,10 | 0,07 | 0,173 | 20% | 0,077 | 0,742 | 10,6% |
| 5 | **0,30** | **0,25** | **0,18** | 0,10 | 0,209 | 30% | **0,123** | 0,727 | 11,1% |
| 6 | **0,54** | **0,35** | **0,24** | **0,12** | 0,253 | 40% | **0,207** | 0,720 | 12,6% |

As variáveis degradadas são **idade, endividamento, renda e uso do rotativo**,
exatamente as que o cenário alterou. As seis variáveis intocadas (atrasos,
linhas de crédito, imóveis, dependentes) ficaram com PSI ≈ 0 em todos os meses:
nenhum falso positivo.

![Desempenho ao longo do tempo](reports/figures/performance.png)

O ponto central da **degradação silenciosa** aparece nos meses 2 e 3: nenhuma
feature passou de PSI 0,10 e o score mal se mexeu, mas a ROC-AUC já caiu de
0,850 para 0,757. Só o monitor de desempenho (com rótulos) enxerga esse
concept drift. Um time que olhasse apenas data drift só seria avisado no mês 4.
O gráfico da direita mostra o modelo prevendo menos risco do que a inadimplência
real a partir do mês 3.

---

## Etapa 3 — Observabilidade de pipelines e modelos

### Logs centralizados

Todas as etapas escrevem no mesmo arquivo **JSON Lines**,
[`reports/logs/pipeline.jsonl`](reports/logs/pipeline.jsonl): ingestão,
privacidade, contrato, treino, cada tarefa do pipeline e cada alerta.

```json
{"ts": "2026-12-08T13:36:49.800165+00:00", "level": "INFO", "logger": "credit_monitor.tasks",
 "event": "tarefa finalizada", "task_run": {"batch": "month_01", "task": "ingest",
 "status": "success", "duration_ms": 14.82, "rows_in": 0, "rows_out": 8000, "error": null}}
{"ts": "2026-12-08T13:36:51.676915+00:00", "level": "WARNING", "logger": "credit_monitor.alerts",
 "event": "alerta", "alert": {"batch": "month_02", "type": "PERFORMANCE_DEGRADATION",
 "severity": "warning", "message": "ROC-AUC caiu 0.047 (0.850 → 0.803)", "value": 0.803, "threshold": 0.820}}
```

Os logs nunca levam conteúdo pessoal: a camada de privacidade registra só o
**nome** das colunas descartadas. Além do log, o pipeline grava
`pipeline_runs.jsonl` (uma linha por tarefa e lote), `alerts.jsonl`,
`monitoring_summary.json` e `drift_statistics.csv`.

### MLflow

Backend SQLite local (`mlflow.db`), artefatos em `mlartifacts/`.

| Experimento | Conteúdo |
|---|---|
| `credit-scoring-training` | parâmetros, métricas de teste dos dois candidatos, `model_metadata.json`, modelo com *signature* e *input example*; versão registrada em `credit-scoring` com alias `champion` |
| `credit-scoring-monitoring` | uma execução por rodada do monitor, com **métricas de sistema** do MLflow (`system/cpu_utilization_percentage`, memória, disco e rede, amostradas a cada 1 s), parâmetros da máquina (`host_*`), **séries temporais** (`step` = ordem do lote) de AUC, recall, PSI por feature, PSI do score, share de drift, linhas, latência e alertas; **uma execução filha por lote**, com tag `status` (`processed`/`blocked`) e o relatório do contrato e o HTML do Evidently como artefatos |

### Infraestrutura

Cada tarefa do pipeline é medida por um amostrador de recursos
(`src/credit_monitor/monitoring/infra.py`, com `psutil`):

- **Memória do processo**: RSS no fim da tarefa e **pico** (um thread lê a cada 50 ms).
- **Tempo de CPU** consumido pela tarefa (ms). Percentual por tarefa seria ruído,
  porque as etapas duram milissegundos e o relógio de CPU do sistema tem
  resolução de ~15 ms; o percentual é calculado por lote (CPU somada ÷ duração somada).
- **Memória da máquina** (% em uso) durante o lote.
- **Retrato da máquina** no início da rodada: núcleos, memória total e livre,
  disco livre (`monitoring_summary.json` → `host` e parâmetros `host_*` no MLflow).
- **CPU, memória, disco e rede da máquina ao longo do tempo**: monitor de sistema
  do MLflow, ligado na execução do monitoramento.

![Infraestrutura](reports/figures/infrastructure.png)

Na execução versionada (8 núcleos, 31,8 GB), o pipeline ficou estável em
**~500–520 MB de pico de memória** em todos os lotes, longe do limite de alerta
(2.048 MB), e consumiu ~1,0–1,3 s de CPU por lote de 8.000 linhas, ~90% dele no
cálculo de drift (Evidently). O lote corrompido gastou 47 ms de CPU: foi barrado
na validação, antes das etapas caras.

### Painel

[`reports/dashboard.html`](reports/dashboard.html) é gerado a cada execução e
reúne: KPIs, status de cada tarefa por lote, volume aprovado × quarentena,
latência por etapa, infraestrutura (memória e CPU), mapa de calor de PSI, desempenho ao longo do tempo, tabela
de alertas, atribuição causal e viés por idade.

### Métricas de saúde

| Métrica | Mede | Fonte | Limiar / ação |
|---|---|---|---|
| `status` da tarefa | sucesso ou falha de `ingest`, `privacy`, `validate`, `score`, `drift`, `performance`, `alerts` | `pipeline_runs.jsonl`, painel | qualquer `failed` interrompe o lote e aparece no painel |
| `latency_<tarefa>_ms`, `total_latency_ms` | latência de cada etapa e do lote | `TaskTracker` → MLflow | referência atual: 0,6–0,8 s por lote de 8.000 linhas (o Evidently é ~95% do tempo) |
| `infra_peak_rss_mb` | pico de memória do pipeline no lote | `ResourceSampler` → MLflow | ≥ 2.048 MB → `INFRASTRUCTURE` (atenção) |
| `infra_cpu_time_ms`, `infra_cpu_percent` | CPU consumida no lote (tempo e % de um núcleo) | `ResourceSampler` → MLflow | acompanhamento de capacidade |
| `infra_system_memory_percent` | memória da máquina em uso | `psutil` → MLflow | ≥ 90% → `INFRASTRUCTURE` crítico |
| `system/*` (CPU, memória, disco, rede) | recursos da máquina a cada 1 s | monitor de sistema do MLflow | acompanhamento |
| `rows_received`, `rows_valid`, `rows_quarantined` | volume processado e descartado | contrato → MLflow | lote com qualquer linha reprovada é bloqueado |
| `contract_failures`, `contract_passed` | violações do contrato | contrato → MLflow | alerta `DATA_QUALITY` crítico |
| `psi_<feature>`, `ks_<feature>` | drift de cada variável | `stats.py` | PSI ≥ 0,10 atenção; ≥ 0,25 crítico → `FEATURE_DRIFT` |
| `drift_share`, `evidently_drift_share` | fração das variáveis com drift | `stats.py`, Evidently | ≥ 30% → `DATASET_DRIFT` crítico |
| `score_psi` | drift das predições | `stats.py` | ≥ 0,10 → `PREDICTION_DRIFT` (crítico se ≥ 0,25) |
| `roc_auc`, `ks`, `recall`, `precision` | qualidade do modelo (rótulos chegam com atraso) | `metrics.py` | queda de AUC ≥ 0,03 → `PERFORMANCE_DEGRADATION` (crítico se ≥ 0,06); queda de recall ≥ 0,10 → crítico |
| `approval_rate`, `default_rate`, `mean_score` | decisão do modelo × realidade | `metrics.py` | acompanhamento de negócio (calibração) |
| `alerts`, `alerts_total` | quantidade de alertas por lote e por rodada | `alerts.py` → MLflow | — |

Nenhum alerta de infraestrutura disparou na execução versionada: o
pipeline ficou dentro da capacidade em todos os lotes.

### Alertas gerados

| Lote | Alertas | Principais |
|---|---:|---|
| month_01 | 0 | — (controle) |
| month_02 | 1 | ⚠️ ROC-AUC caiu 0,047 |
| month_03 | 1 | 🔴 ROC-AUC caiu 0,093 |
| lote_corrompido | 1 | 🔴 lote bloqueado: 165 violações em 306 linhas |
| month_04 | 3 | ⚠️ drift em `debt_ratio` e `age`; 🔴 ROC-AUC −0,109 |
| month_05 | 6 | 🔴 drift em `age` e `debt_ratio`; ⚠️ `monthly_income`; 🔴 30% das features; ⚠️ PSI do score 0,123; 🔴 AUC −0,123 |
| month_06 | 7 | 🔴 drift em `age` e `debt_ratio`; ⚠️ `monthly_income` e `revolving_utilization`; 🔴 40% das features; ⚠️ PSI do score 0,207; 🔴 AUC −0,130 |

---

## Etapa 4 — Governança, LGPD e causalidade

### Inventário e classificação dos dados

| Dado | Classe (LGPD) | Tratamento neste projeto |
|---|---|---|
| CPF | dado pessoal, identificador direto | chega do sistema de origem e **não passa da ingestão**: vira token HMAC-SHA256 e é descartado |
| `client_id` | dado pseudonimizado (art. 13, §4º) | 16 hex derivados do CPF com segredo fora do código; o contrato rejeita qualquer valor que não seja token |
| Nome, e-mail, telefone, endereço | dados pessoais | descartados pela minimização (lista do que pode entrar); nunca chegam ao modelo nem aos logs |
| Renda, dívidas, atrasos, dependentes | dados pessoais financeiros | usados só para a finalidade de análise de crédito |
| Idade | dado pessoal; não é sensível pelo art. 11, mas é atributo protegido contra discriminação | usada pelo modelo e **auditada** por faixa etária |
| Raça, religião, saúde, biometria, gênero | sensíveis (art. 11) | **não coletados**; o contrato `strict` rejeita colunas fora da lista |
| Score, decisão, alertas, métricas | dados derivados | guardados sem identificação direta |

O dataset público não tem identificador. Para demonstrar o fluxo real, o projeto
gera **CPFs sintéticos com dígito verificador propositalmente inválido**: nenhum
corresponde a uma pessoa real (um teste garante isso).

### Privacy by Design e by Default

- **Pseudonimização na porta de entrada** (`privacy.py`): `HMAC-SHA256(segredo, CPF)`.
  O segredo vem de `PSEUDONYM_SALT` (cofre em produção), nunca do código. O mesmo
  cliente gera o mesmo token, o que permite juntar a predição com o rótulo que
  chega meses depois sem saber quem ele é. Destruir o segredo torna os tokens
  irreversíveis (anonimização efetiva no fim da retenção).
- **Minimização por padrão**: a ingestão usa uma lista do que **pode** entrar (o
  token, as 10 features e o alvo). Qualquer coluna nova do sistema de origem é
  descartada até alguém decidir, conscientemente, incluí-la no contrato.
- **Contrato como controle de privacidade**: a regra 7 reprova o lote se um CPF
  vazar para o campo de identificação; a regra 9 reprova colunas não previstas.
- **Quarentena só com pseudônimo**: os lotes barrados são guardados já
  minimizados, para a engenharia corrigir a origem sem expor identidade.
- **Logs sem conteúdo pessoal**: registram contagens, nomes de colunas e tokens.
- **Segredos fora do repositório**: `.env` ignorado; `.env.example` só com chaves vazias.

### Base legal da decisão de crédito

| Tratamento | Base legal | Observação |
|---|---|---|
| Análise de risco e concessão de crédito (score) | **LGPD art. 7º, X — proteção do crédito** | base específica para avaliar risco de inadimplência; dispensa consentimento, mas não dispensa transparência nem os direitos do titular |
| Uso de histórico de pagamentos (adimplência) | Lei 12.414/2011 (Cadastro Positivo) + art. 7º, X | consulta a bureaus conforme a lei do Cadastro Positivo |
| Execução do contrato de crédito | art. 7º, V | após a concessão |
| Guarda de registros para reguladores e prevenção à lavagem de dinheiro | art. 7º, II (obrigação legal) | Lei 9.613/1998 e normas do Banco Central |
| Defesa em processos | art. 7º, VI (exercício regular de direitos) | justifica a retenção das decisões |
| Monitoramento do modelo (este projeto) | art. 7º, IX (legítimo interesse), com teste de balanceamento | finalidade compatível: garantir que a decisão continue correta; usa só dados pseudonimizados |

**Decisão automatizada (art. 20).** A negativa de crédito é uma decisão tomada
unicamente com base em tratamento automatizado. O titular tem direito a pedir
**revisão** e a receber **informações claras sobre os critérios** usados,
respeitado o segredo comercial. Por isso o projeto mantém o modelo e o limiar
versionados no registry, as variáveis documentadas, a decisão e o score
guardados por cliente pseudonimizado e um fluxo de revisão humana para
contestação (um analista de crédito reavalia o caso).

**Direitos do titular (art. 18).** Acesso, correção, informação sobre
compartilhamento e revisão são atendidos pelo encarregado (DPO) a partir do CPF,
que o sistema de origem converte no mesmo token para localizar os registros.

### Plano de retenção

| Dado | Onde | Prazo | Fim do prazo |
|---|---|---|---|
| CPF e cadastro completo | sistema de origem (fora deste pipeline) | enquanto durar a relação + prazos legais | regra do sistema de origem |
| Lotes de produção pseudonimizados | `data/production/` | 24 meses (janela de monitoramento e retreino) | exclusão |
| Quarentena | `data/quarantine/` | 90 dias (correção na origem) | exclusão |
| Dataset de referência + modelo | `data/reference/`, `models/`, registry | enquanto a versão estiver em produção + 5 anos (auditoria de modelo) | exclusão do dado; o modelo vira registro histórico |
| Score e decisão por cliente | banco de decisões | 5 anos após o fim da relação (defesa em processos e obrigações regulatórias) | anonimização (destruição do segredo) |
| Logs, alertas, métricas e relatórios | `reports/`, MLflow | 5 anos | exclusão |
| Segredo de pseudonimização | cofre | rotação anual | destruir a versão antiga anonimiza os tokens dela |

### Mitigação de vieses

O modelo usa **idade**, que não é dado sensível pela LGPD, mas é atributo
protegido contra discriminação (Estatuto da Pessoa Idosa e princípio da não
discriminação, art. 6º, IX). O monitor audita aprovação e erro por faixa etária
(`reports/fairness_age.csv`), comparando a referência com o mês 6:

| Faixa | Aprovação (ref.) | Aprovação (mês 6) | Impacto desigual (mês 6) | Inadimplentes barrados (ref. → mês 6) | Bons pagadores negados (ref. → mês 6) |
|---|---:|---:|---:|---:|---:|
| 18–29 | 86,1% | 83,9% | 0,86 | 46,5% → 45,0% | 9,3% → 10,4% |
| 30–44 | 90,5% | 85,4% | 0,87 | 45,3% → 40,1% | 5,8% → 10,0% |
| 45–59 | 93,3% | 91,3% | 0,93 | 41,0% → 29,3% | 4,0% → 6,6% |
| 60+ | 97,6% | 97,8% | 1,00 | 24,3% → **7,9%** | 1,6% → 1,8% |

Leitura:

- O **impacto desigual** (aprovação da faixa ÷ maior aprovação) fica acima de 0,80
  (regra dos quatro quintos) em todas as faixas. Os jovens são aprovados menos,
  em parte porque de fato inadimplem mais (12,5% contra 3,3% dos 60+ na referência).
- O drift distribui o erro de forma desigual: no mês 6 o modelo barra só **7,9%**
  dos inadimplentes com 60+ anos (eram 24,3%) e nega quase o dobro de bons
  pagadores entre 30 e 44 anos. A degradação não é neutra entre grupos.

Medidas: auditoria por faixa em todo ciclo de monitoramento (já automatizada);
impacto desigual mínimo de 0,80 como critério para aprovar uma nova versão;
teste de um modelo sem idade (ou com restrição monotônica) no próximo retreino;
revisão humana obrigatória para negativas na faixa intermediária de score; e
nenhum atributo sensível do art. 11 nem *proxy* óbvio (como CEP) entra no
contrato sem avaliação de impacto.

### Relatório de impacto (RIPD) — resumo

| Risco | Probabilidade | Controle |
|---|---|---|
| Vazamento de identidade pelo pipeline de ML | baixa | pseudonimização na entrada, minimização, contrato que rejeita CPF, logs sem conteúdo |
| Decisão errada por degradação silenciosa | alta (demonstrada) | monitor de desempenho com rótulos, alertas, gatilho de retreino |
| Discriminação etária | média | auditoria por faixa, regra dos quatro quintos, revisão humana |
| Ingestão de dado corrompido | média | contrato em modo `block`, quarentena, alerta crítico |
| Reidentificação pelo token | baixa | segredo em cofre com rotação; sem o segredo os tokens são inúteis |
| Uso para outra finalidade | baixa | finalidade registrada; dados do monitor ficam só no pipeline |

### Análise causal

A pergunta da diretoria é *"por que o modelo está errando?"*. O drift diz **o que**
mudou; a análise causal separa **o que causa** o erro.

```mermaid
flowchart LR
    INF[Inflação] --> RN[renda nominal ↑]
    JUROS[Juros altos] --> DR[debt_ratio ↑]
    JUROS --> RU[revolving_utilization ↑]
    DIG[Aquisição digital] --> AGE[idade ↓]
    DES["Desemprego<br/>(não observado)"] --> Y[inadimplência ↑]
    DR --> Y
    RU --> Y
    RN -. não muda o risco real .-> Y
    RN --> S[score do modelo]
    DR --> S
    RU --> S
    AGE --> S
    S --> D[decisão de crédito]
    Y --> ERR[erro do modelo]
    D --> ERR
```

**Método (intervenção contrafactual).** Em `src/credit_monitor/monitoring/causal.py`,
para cada variável, o lote do mês 6 recebe `do(X = distribuição da referência)`:
a coluna é trocada por *quantile mapping* (cada cliente mantém sua posição
relativa) e o modelo repontua o lote. A diferença mede o efeito causal do drift
daquela variável **sobre as decisões do modelo**. Depois todas as variáveis são
revertidas juntas: o erro que sobra não vem de P(X).

![Atribuição causal](reports/figures/causal_attribution.png)

| Variável | PSI da variável | PSI do score explicado | Efeito na taxa de negação |
|---|---:|---:|---:|
| `revolving_utilization` | 0,119 | +0,111 | +3,40 p.p. |
| `age` | 0,537 | +0,104 | +1,31 p.p. |
| `debt_ratio` | 0,354 | +0,081 | +1,49 p.p. |
| `monthly_income` | 0,242 | +0,002 | −0,10 p.p. |

| Cenário (mês 6) | ROC-AUC | Recall | Taxa de negação | PSI do score |
|---|---:|---:|---:|---:|
| Referência | 0,850 | 0,409 | 6,6% | 0,000 |
| Lote observado | 0,720 | 0,368 | 11,8% | 0,207 |
| Todas as variáveis revertidas | 0,728 | 0,248 | 6,8% | 0,002 |

| Faixa de score | Risco previsto (mês 6) | Inadimplência real (ref.) | Inadimplência real (mês 6) |
|---|---:|---:|---:|
| Q1 (menor risco) | 0,8% | 0,7% | **4,4%** |
| Q2 | 1,3% | 1,4% | **5,6%** |
| Q3 | 2,5% | 2,3% | **7,3%** |
| Q4 | 5,4% | 5,7% | **9,4%** |
| Q5 (maior risco) | 24,0% | 24,5% | 22,6% |

Conclusões:

1. **O drift do score é causado por rotativo, idade e endividamento.** Revertendo
   as variáveis, o PSI do score volta a ≈ 0 e a taxa de negação volta a 6,8%.
2. **A inflação de renda não move o modelo.** Renda nominal +40% (PSI 0,24) quase
   não altera o score: o modelo aprendeu a usar pouco a renda. A suspeita de que
   "a inflação engana o modelo" não se confirma. É uma variável com drift alto e
   efeito causal nulo; tratar o alerta dela como causa levaria a uma correção errada.
3. **A perda de qualidade é concept drift.** Com todas as variáveis de volta à
   distribuição de referência, a AUC continua em 0,728: cerca de **94% da queda**
   (0,122 de 0,130) não é explicada por P(X). A tabela de calibração mostra o
   mecanismo: para o mesmo score, a inadimplência real nas faixas de baixo risco
   é **3 a 6 vezes** maior do que a prevista. A causa é um fator não observado
   (desemprego) que mudou P(Y | X).
4. **Consequência de negócio:** o modelo aprova clientes que hoje são arriscados
   (as faixas Q1–Q4 concentram 64% da carteira do mês 6) e, ao mesmo tempo, nega
   mais clientes jovens e endividados por causa do drift de P(X). Erra nas duas pontas.

---

## Lições aprendidas e plano de ação

1. **Data drift não basta.** Nos meses 2 e 3 nenhum alerta de drift disparou,
   mas a AUC já tinha caído 0,09. Monitorar desempenho com rótulos (mesmo
   atrasados) é obrigatório em crédito.
2. **Alerta não é causa.** A renda, a variável associada à suspeita da diretoria
   (inflação), tem drift alto e quase nenhum efeito no modelo. A análise
   contrafactual evita corrigir o problema errado.
3. **O contrato pega lixo que já estava no dataset público** (21,7% das linhas).
   Sem ele, o modelo treinaria com rendas nulas e leria os códigos de erro 96/98
   como 96 atrasos.

Prescrição:

| Gatilho | Ação |
|---|---|
| `PERFORMANCE_DEGRADATION` crítico por 2 meses seguidos | retreinar com os rótulos recentes como *challenger*; promover só se superar o campeão no mesmo período e passar na auditoria de viés |
| Concept drift sem causa observável (AUC baixa com as covariáveis revertidas) | incluir variáveis do ciclo econômico (desemprego, Selic, IPCA) ou situação de emprego, com avaliação de impacto na privacidade |
| `FEATURE_DRIFT` crítico sem queda de desempenho | registrar e acompanhar; não retreinar só por drift |
| `DATA_QUALITY` | bloquear, abrir incidente com o time da origem, reprocessar após a correção |
| Impacto desigual < 0,80 em qualquer faixa | bloquear a promoção da versão e revisar as features |

---

## Qualidade de código

```bash
uv run pytest            # 38 testes, cobertura mínima de 80% (atual: ~99%)
uv run ruff check .
uv run black --check .
uv run mypy              # disallow_untyped_defs
```

Os testes usam dados sintéticos e não acessam a rede (o download do OpenML é
simulado). O teste de ponta a ponta roda `prepare → train → simulate → validate →
monitor` num diretório temporário, com MLflow próprio. O CI (GitHub Actions) roda
lint, tipos e testes, e o job `data-contract` exige que o lote corrompido seja
reprovado.

---

## Estrutura do repositório

```
├── src/credit_monitor/
│   ├── cli.py                    # python -m credit_monitor <comando>
│   ├── config.py                 # caminhos, colunas, limiares de alerta
│   ├── logging_conf.py           # logs JSON Lines centralizados
│   ├── privacy.py                # pseudonimização HMAC + minimização
│   ├── contracts/                # contrato Pandera, modos block/filter, relatórios
│   ├── data/                     # download OpenML e curadoria Referência × Produção
│   ├── model/                    # treino, métricas, predição
│   ├── simulation/drift.py       # lotes mensais com data drift e concept drift
│   └── monitoring/               # PSI/KS, Evidently, alertas, MLflow, pipeline,
│                                 # causalidade, viés, painel e figuras
├── tests/                        # pytest (unidade + ponta a ponta)
├── data/samples/lote_corrompido.csv
├── models/                       # modelo campeão + metadados
├── reports/                      # evidências: painel, Evidently, contratos, logs, causa
└── .github/workflows/ci.yml
```

Dataset: *Give Me Some Credit* (Kaggle, 2011), distribuído pelo OpenML para uso
educacional e de pesquisa.
