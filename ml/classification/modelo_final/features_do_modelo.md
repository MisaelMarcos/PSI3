# Features exigidas pelo modelo final (v1.0.0)

O modelo recebe **33 features, nesta ordem**, calculadas por `ml/features.py::construir_features` a partir das observações horárias da estação INMET A301 (Recife). Todas usam só dados até a hora *t* da previsão (verificado em `results/auditoria/`).

**Para prever a hora *t* são necessárias as observações horárias de *t*−24 h até *t*** (25 horas seguidas) com: chuva (mm), pressão (mB, com máx./mín. da hora), temperatura e ponto de orvalho (°C, com máx./mín.), umidade (%, com máx./mín.) e data/hora em UTC. `prever.prever_de_observacoes()` faz o cálculo e recusa a previsão se faltar histórico.

"Histórico" indica quantas horas até *t* cada feature precisa. O coeficiente é o peso padronizado da feature para a classe Forte: positivo aumenta a probabilidade de chuva forte, negativo diminui (com as demais features fixas).

| # | Feature | Significado | Unidade | Histórico | Coef. (Forte) |
|---:|---|---|---|---|---:|
| 0 | `chuva_1h` | Chuva na hora t | mm | 1 h | 0,186 |
| 1 | `chuva_3h` | Chuva acumulada nas últimas 3 h | mm | 3 h | 0,264 |
| 2 | `chuva_6h` | Chuva acumulada nas últimas 6 h | mm | 6 h | 0,028 |
| 3 | `chuva_12h` | Chuva acumulada nas últimas 12 h | mm | 12 h | 0,096 |
| 4 | `chuva_24h` | Chuva acumulada nas últimas 24 h | mm | 24 h | 0,038 |
| 5 | `chuva_max_3h` | Maior chuva horária nas últimas 3 h | mm | 3 h | -0,072 |
| 6 | `chuva_max_6h` | Maior chuva horária nas últimas 6 h | mm | 6 h | -0,031 |
| 7 | `chuva_lag_1h` | Chuva 1 h antes de t | mm | 2 h | 0,030 |
| 8 | `chuva_lag_3h` | Chuva 3 h antes de t | mm | 4 h | 0,026 |
| 9 | `chuva_lag_6h` | Chuva 6 h antes de t | mm | 7 h | -0,044 |
| 10 | `chuva_lag_12h` | Chuva 12 h antes de t | mm | 13 h | -0,021 |
| 11 | `chuva_lag_24h` | Chuva 24 h antes de t | mm | 25 h | 0,025 |
| 12 | `pressao_mb` | Pressão atmosférica na estação | mB | 1 h | -0,022 |
| 13 | `pressao_delta_1h` | Variação da pressão em 1 h | mB | 2 h | 0,157 |
| 14 | `pressao_delta_3h` | Variação da pressão em 3 h | mB | 4 h | 0,121 |
| 15 | `pressao_delta_6h` | Variação da pressão em 6 h | mB | 7 h | -0,096 |
| 16 | `amp_pressao_1h` | Pressão máx. − mín. na hora anterior | mB | 1 h | 0,049 |
| 17 | `temp_c` | Temperatura do ar | °C | 1 h | 0,049 |
| 18 | `temp_orvalho_c` | Temperatura do ponto de orvalho | °C | 1 h | 0,588 |
| 19 | `orvalho_depressao` | Temperatura − ponto de orvalho (quanto menor, mais saturado) | °C | 1 h | -0,247 |
| 20 | `temp_delta_1h` | Variação da temperatura em 1 h | °C | 2 h | -0,275 |
| 21 | `temp_delta_3h` | Variação da temperatura em 3 h | °C | 4 h | 0,285 |
| 22 | `orvalho_delta_3h` | Variação do ponto de orvalho em 3 h | °C | 4 h | -0,131 |
| 23 | `amp_temp_1h` | Temperatura máx. − mín. na hora anterior | °C | 1 h | -0,135 |
| 24 | `umid_pct` | Umidade relativa do ar | % | 1 h | 0,359 |
| 25 | `umid_delta_1h` | Variação da umidade em 1 h | p.p. | 2 h | 0,098 |
| 26 | `umid_delta_3h` | Variação da umidade em 3 h | p.p. | 4 h | -0,159 |
| 27 | `amp_umid_1h` | Umidade máx. − mín. na hora anterior | p.p. | 1 h | 0,078 |
| 28 | `hora_sin` | Seno da hora local (ciclo diário) | — | — | -0,105 |
| 29 | `hora_cos` | Cosseno da hora local (ciclo diário) | — | — | 0,178 |
| 30 | `mes_sin` | Seno do mês (ciclo anual) | — | — | -0,032 |
| 31 | `mes_cos` | Cosseno do mês (ciclo anual) | — | — | -0,135 |
| 32 | `estacao_chuvosa` | 1 se o mês é de abril a julho (quadra chuvosa de Recife) | 0/1 | — | 0,163 |

Não entram no modelo: vento (muitos valores ausentes), dados do Open-Meteo, rótulos de cluster, identificadores de tempo (ano, dia, hora crua) e qualquer coluna de chuva futura.
