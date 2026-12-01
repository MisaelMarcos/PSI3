# Ajuste do limiar de decisão para a chuva forte

## Por que

Com a regra padrão ("a classe mais provável ganha"), quase nenhum modelo prevê chuva Forte: ela é ~1,5% dos registros, então a probabilidade dela raramente é a maior. Pesos, SMOTE e SMOTENC foram comparados pelo Grupo 3 (`metrics/balanceamento_boosting.csv`); a regra de decisão também importa, por isso testamos **disparar o alerta quando a probabilidade passa de um limiar**, aceitando mais alarmes falsos para perder menos eventos, como a equipe decidiu.

## Como foi feito

- Cada modelo usa os hiperparâmetros já escolhidos pelo seu grupo e é ajustado só no treino (2018–2019).
- O limiar é escolhido **só na validação (2020)**: o maior limiar que ainda detecta pelo menos 70% dos eventos, ou seja, o que gera menos alarmes falsos com essa cobertura.
- O teste (2021) é usado uma vez, para conferir se o limiar funciona num ano novo.
- Custo do alerta em duas medidas: **horas de alarme falso por semana** (cada hora conta) e **avisos falsos por semana**\*, em que horas seguidas de alerta contam como um único aviso, e o aviso é falso se nenhuma dessas horas tinha evento. A segunda é o que o usuário do app realmente sentiria.
- PR-AUC resume a curva precisão × recall (1 = perfeito; o chute aleatório vale a proporção de eventos).
- KNN e SVM ficaram de fora porque não fornecem probabilidades confiáveis/baratas.

## Alerta de chuva Forte (≥ 10 mm em 3h)

| Modelo | Limiar | Recall validação | Recall teste (horas com evento) | Precisão teste | Horas de alarme falso/semana | Avisos falsos/semana* | PR-AUC teste |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0,28 | 72% | 82% (115 de 141) | 6% | 37,4 | 7,2 | 0,25 |
| Decision Tree | 0,21 | 76% | 74% (105 de 141) | 6% | 40,3 | 7,7 | 0,13 |
| Random Forest | 0,13 | 70% | 82% (116 de 141) | 6% | 41,8 | 9,2 | 0,22 |
| Extra Trees | 0,16 | 70% | 84% (118 de 141) | 7% | 35,6 | 6,2 | 0,23 |
| XGBoost | 0,02 | 72% | 80% (113 de 141) | 6% | 40,3 | 11,6 | 0,10 |
| LightGBM | 0,01 | 71% | 75% (106 de 141) | 6% | 34,9 | 12,3 | 0,12 |
| CatBoost | 0,08 | 72% | 75% (106 de 141) | 6% | 35,2 | 9,5 | 0,08 |
| Persistência (regra simples) | — | 27% | 30% (42 de 141) | 30% | 2,2 | 0,5 | — |

**Recomendado: Logistic Regression** com limiar 0,28. No teste detectou 82% das chuvas fortes (115 de 141), com precisão de 6% e 7,2 avisos falsos por semana.

Quanto custa cada nível de cobertura (Logistic Regression, limiar escolhido na validação, resultado no teste):

| Meta de recall (validação) | Limiar | Recall teste | Precisão teste | Avisos falsos/semana |
|---:|---:|---:|---:|---:|
| 50% | 0,37 | 70% | 9% | 5,7 |
| 60% | 0,33 | 74% | 8% | 6,7 |
| 70% | 0,28 | 82% | 6% | 7,2 |
| 80% | 0,20 | 92% | 5% | 8,9 |

Efeito do limiar na regra multiclasse (teste 2021):

| Modelo | Recall Forte (regra padrão) | Recall Forte (com limiar) | F1 macro (padrão) | F1 macro (com limiar) |
|---|---:|---:|---:|---:|
| Logistic Regression | 77% | 82% | 0,307 | 0,280 |
| Decision Tree | 63% | 74% | 0,345 | 0,308 |
| Random Forest | 47% | 82% | 0,422 | 0,311 |
| Extra Trees | 49% | 84% | 0,407 | 0,335 |
| XGBoost | 11% | 80% | 0,398 | 0,321 |
| LightGBM | 9% | 75% | 0,399 | 0,335 |
| CatBoost | 14% | 75% | 0,392 | 0,340 |

![Curva precisão × recall](curva_precisao_recall_forte.png)

## Alerta de chuva Moderada ou Forte (≥ 2,5 mm em 3h)

| Modelo | Limiar | Recall validação | Recall teste (horas com evento) | Precisão teste | Horas de alarme falso/semana | Avisos falsos/semana* | PR-AUC teste |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0,49 | 71% | 87% (556 de 640) | 18% | 57,4 | 5,6 | 0,42 |
| Decision Tree | 0,43 | 81% | 88% (565 de 640) | 17% | 63,4 | 6,9 | 0,32 |
| Random Forest | 0,34 | 71% | 83% (529 de 640) | 21% | 44,5 | 7,7 | 0,42 |
| Extra Trees | 0,36 | 71% | 84% (538 de 640) | 22% | 43,0 | 5,8 | 0,42 |
| XGBoost | 0,20 | 71% | 75% (477 de 640) | 22% | 39,0 | 10,8 | 0,35 |
| LightGBM | 0,15 | 71% | 80% (509 de 640) | 21% | 43,8 | 12,2 | 0,35 |
| CatBoost | 0,31 | 71% | 77% (493 de 640) | 22% | 39,4 | 9,0 | 0,36 |
| Persistência (regra simples) | — | 29% | 42% (267 de 640) | 42% | 8,4 | 1,8 | — |

**Recomendado: Logistic Regression** com limiar 0,49: 87% dos eventos detectados no teste, precisão de 18% e 5,6 avisos falsos por semana.

| Meta de recall (validação) | Limiar | Recall teste | Precisão teste | Avisos falsos/semana |
|---:|---:|---:|---:|---:|
| 50% | 0,62 | 79% | 25% | 5,1 |
| 60% | 0,56 | 83% | 21% | 5,6 |
| 70% | 0,49 | 87% | 18% | 5,6 |
| 80% | 0,39 | 94% | 16% | 6,3 |

![Alertas no teste](alertas_teste.png)

## Leitura dos resultados

- **A precisão do alerta é limitada pelos dados.** Com 141 horas de chuva Forte em 2021 (~1,9% das horas), nenhum modelo passa de 7% de precisão com recall de 70%. A estação mede pressão, temperatura, umidade e chuva num ponto; ela não "vê" a nuvem chegando, então prever 3 horas à frente tem limite físico.
- **O limiar resolve o problema de "não prever chuva forte".** Com a regra padrão o recall da Forte no teste ia de 9% a 77%; com o limiar, todos passam de 74%. O preço é o F1 macro, que cai em todos os modelos (ver tabela de efeito do limiar), porque o modelo passa a priorizar a chuva forte em vez do equilíbrio entre as 4 classes.
- **Logistic Regression, Random Forest e Extra Trees ordenam melhor o risco de chuva forte** (PR-AUC 0,22–0,25). Os de boosting ficam bem abaixo nessa classe (0,08–0,12; o chute aleatório vale 0,02), coerente com o overfitting forte que eles mostram na comparação dos classificadores.
- **O custo é real:** mesmo contando por aviso, a meta de 70% gera 7,2 avisos falsos de chuva Forte por semana. A tabela de metas mostra quanto cai se a equipe aceitar cobrir menos eventos.
- **Referência simples:** a persistência ("choveu forte nas últimas 3h") detecta 30% das chuvas fortes do teste com 30% de precisão e 0,5 avisos falsos por semana. Os modelos com limiar detectam muito mais eventos, ao custo de mais avisos.
- **Para o app:** faz sentido mostrar dois níveis de aviso — "risco de chuva moderada/forte" (mais confiável) e "risco de chuva forte" (mais sensível) — em vez de prometer acerto alto em uma classe só.
- O limiar recomendado deve ser exportado junto com o modelo final, e o app deve aplicar a regra `P(Forte) >= limiar`.

## Arquivos

- `resultados_limiar.csv`: todos os modelos, limiares e métricas (validação e teste).
- `escolha_meta_recall.csv`: modelo recomendado com metas de recall de 50% a 80%.
- `curva_precisao_recall_forte.png/.pdf` e `alertas_teste.png/.pdf`: figuras para o artigo.
