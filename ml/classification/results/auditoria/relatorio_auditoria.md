# Auditoria de vazamento de dados e revisão da pipeline

Todas as verificações abaixo são executadas por `ml/classification/auditoria_pipeline.py`; se alguma falhar, a execução é interrompida com erro.

## Verificações de leakage

| Verificação | Resultado | Como foi verificado |
|---|---|---|
| Alvo usa so t+1..t+3 e nao cruza particoes | **OK** | carregar_dados() recalcula acum_fut_3h a partir de precip_mm e confere todas as janelas (assert). |
| Nenhuma coluna proibida em X | **OK** | 33 features; 38 colunas proibidas (alvos, agregados futuros, identificadores, chuva crua) e rotulos de cluster fora de X. |
| Features causais (so passado ate t) | **OK** | 40 horas sorteadas entre 2018-04-20 e 2021-10-08; as 33 features recalculadas so com dados ate t sao identicas. |
| Divisao temporal sem sobreposicao | **OK** | treino (2018-01-03 a 2019-12-31) < validacao (2020-01-01 a 2020-12-31) < teste (2021-01-01 a 2021-11-12) |
| Nenhuma feature 'contem' o alvo | **OK** | maior |Spearman| com classe_chuva_3h no treino: chuva_3h = 0.465 (limite 0.9). |
| Nenhuma hora repetida entre treino e teste | **OK** | 0 horas em comum. |
| Escalonamento e balanceamento so no treino | **OK** | StandardScaler e class_weight ficam dentro do Pipeline de cada modelo (train_*.py) e sao ajustados apenas em X['treino']; SMOTE e SMOTENC ficam em imblearn.Pipeline e so reamostram no fit de treino. |
| Escolhas feitas sem olhar o teste | **OK** | hiperparametros (evaluation.avaliar_modelo) e limiares (limiar_forte.py) escolhidos so na validacao 2020. |

## Revisão da pipeline (do CSV bruto até a previsão)

1. **Leitura** (`ml/data.py::ler_csv`): ordena por hora, remove duplicatas, converte números com vírgula. Lacunas de pressão, temperatura, orvalho e umidade são preenchidas com o **último valor anterior** (forward-fill, causal). A chuva ausente vira 0 nas features (`precip_mm_limpa`), mas o alvo usa a chuva **bruta**: janelas com chuva ausente ficam sem alvo e saem do treino.
2. **Features** (`ml/features.py::construir_features`): 33 features, todas calculadas com dados até *t*: estado atual, variações de 1–6 h, amplitudes da hora anterior, chuva acumulada/defasada até 24 h e ciclos de hora e mês. O teste de causalidade acima confirma isso na prática.
3. **Alvo** (`ml/experimento_target.py`): chuva acumulada em *t*+1..*t*+3 em 4 classes (< 0,2 / < 2,5 / < 10 / ≥ 10 mm).
4. **Divisão** (`ml/classification/preprocessing.py`): treino 2018–2019, validação 2020, teste 2021, por ano civil.
5. **Modelos** (`train_baselines.py`, `train_ensembles.py`, `train_boosting.py`): hiperparâmetros escolhidos pelo F1 macro na validação; escalonamento e pesos de classe dentro do Pipeline.
6. **Decisão** (`limiar_forte.py`): limiar de probabilidade para os alertas, escolhido na validação.
7. **Modelo final e previsão** (`modelo_final.py`, `prever.py`): ver `modelo_final/`.

## Pontos de atenção (não são leakage, mas limitam o modelo)

- **Ventos excluídos** por excesso de valores ausentes, e **Open-Meteo fora** até confirmar que estaria disponível no instante da previsão.
- **Lacunas longas na série:** variações (`*_delta_*`) sobre uma lacuna viram 0 e o forward-fill pode repetir um valor por várias horas. Isso é causal, mas reduz a informação nesses trechos.
- **2021 tem mais chuva que 2018–2020** (1,9% de horas Forte no teste contra 1,3% no treino), por isso algumas métricas sobem no teste.
