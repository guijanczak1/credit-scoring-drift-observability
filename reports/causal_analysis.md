# Análise causal — lote `month_06`

| Feature | PSI da feature | PSI do score explicado | Efeito na taxa de negação (p.p.) |
|---|---:|---:|---:|
| revolving_utilization | 0.119 | +0.111 | +3.40 |
| age | 0.537 | +0.104 | +1.31 |
| debt_ratio | 0.354 | +0.081 | +1.49 |
| monthly_income | 0.242 | +0.002 | -0.10 |
| real_estate_loans | 0.000 | +0.000 | -0.04 |

| Cenário | ROC-AUC | Recall | Taxa de negação | PSI do score |
|---|---:|---:|---:|---:|
| Referência (teste) | 0.850 | 0.409 | 0.066 | 0.000 |
| Lote observado | 0.720 | 0.368 | 0.118 | 0.207 |
| Lote com todas as features revertidas | 0.728 | 0.248 | 0.068 | 0.002 |
