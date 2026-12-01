# Investigação de erros e classes minoritárias — Checkpoint 2

## Protocolo e cobertura

Este relatório agrega os artefatos dos nove classificadores avaliados. A comparação mantém as mesmas features e alvo, com divisão temporal: treino 2018–2019, validação 2020 e teste 2021. Hiperparâmetros e limiares são escolhidos na validação; o teste é reservado à estimativa final. As matrizes de confusão são normalizadas por linha nas figuras e preservadas em contagens nos CSVs.

Foram verificadas 9 matrizes de teste e validação (18 CSVs), além das métricas por classe nas três partições. Os suportes das linhas das matrizes coincidem com a distribuição observada de cada partição. Matrizes: `results/confusion_matrices/`; métricas: `results/metrics/*_metricas.csv`.

Base: `dados/df_recife_datetime.csv` (SHA-256 `c5eb0aa028e8ff569159a5ee83455834cebc81f51e051a165784063a8d83a2b0`). Reprodução registrada com Python 3.12.7, pandas 3.1.1, NumPy 2.5.5 e scikit-learn 1.9.1; versões fixadas em `requirements.txt`.

## Distribuição e desbalanceamento

| Classe | Total | % total | Treino | Validação | Teste |
|---|---:|---:|---:|---:|---:|
| Sem chuva | 24.806 | 74,80% | 12.829 (75,58%) | 6.739 (77,01%) | 5.238 (70,44%) |
| Fraca | 6.084 | 18,35% | 3.024 (17,82%) | 1.502 (17,16%) | 1.558 (20,95%) |
| Moderada | 1.799 | 5,43% | 894 (5,27%) | 406 (4,64%) | 499 (6,71%) |
| Forte | 472 | 1,42% | 227 (1,34%) | 104 (1,19%) | 141 (1,90%) |

A classe `Forte` representa 1,42% do conjunto (472 casos), contra 74,80% de `Sem chuva`: a classe majoritária tem aproximadamente 52,6 vezes mais registros. No teste há apenas 141 casos `Forte`; acurácia isolada esconderia falhas importantes nas classes raras.

## Métricas por classe e erros no teste de 2021

Precisão mede a confiabilidade das previsões de uma classe; recall, a fração dos casos reais recuperados; F1 combina as duas. “Erro mais frequente” mostra para qual classe foram enviados mais exemplos daquela classe real.

| Modelo | Classe real | Suporte | Precisão | Recall | F1 | Erro mais frequente |
|---|---|---:|---:|---:|---:|---|
| LightGBM | Sem chuva | 5238 | 0,883 | 0,688 | 0,774 | Fraca (1438) |
| LightGBM | Fraca | 1558 | 0,330 | 0,558 | 0,415 | Sem chuva (406) |
| LightGBM | Moderada | 499 | 0,255 | 0,335 | 0,289 | Fraca (259) |
| LightGBM | Forte | 141 | 0,188 | 0,085 | 0,117 | Fraca (67) |
| XGBoost | Sem chuva | 5238 | 0,875 | 0,704 | 0,780 | Fraca (1350) |
| XGBoost | Fraca | 1558 | 0,337 | 0,542 | 0,415 | Sem chuva (447) |
| XGBoost | Moderada | 499 | 0,255 | 0,301 | 0,276 | Fraca (248) |
| XGBoost | Forte | 141 | 0,126 | 0,113 | 0,119 | Fraca (63) |
| Extra Trees | Sem chuva | 5238 | 0,895 | 0,697 | 0,784 | Fraca (1185) |
| Extra Trees | Fraca | 1558 | 0,328 | 0,433 | 0,373 | Sem chuva (377) |
| Extra Trees | Moderada | 499 | 0,205 | 0,333 | 0,254 | Fraca (165) |
| Extra Trees | Forte | 141 | 0,139 | 0,489 | 0,217 | Moderada (39) |
| Random Forest | Sem chuva | 5238 | 0,901 | 0,674 | 0,771 | Fraca (1350) |
| Random Forest | Fraca | 1558 | 0,321 | 0,472 | 0,382 | Moderada (357) |
| Random Forest | Moderada | 499 | 0,227 | 0,385 | 0,285 | Fraca (178) |
| Random Forest | Forte | 141 | 0,171 | 0,468 | 0,251 | Moderada (46) |
| CatBoost | Sem chuva | 5238 | 0,901 | 0,670 | 0,768 | Fraca (1390) |
| CatBoost | Fraca | 1558 | 0,333 | 0,529 | 0,408 | Sem chuva (339) |
| CatBoost | Moderada | 499 | 0,233 | 0,383 | 0,289 | Fraca (213) |
| CatBoost | Forte | 141 | 0,082 | 0,142 | 0,104 | Moderada (65) |
| SVM | Sem chuva | 5238 | 0,909 | 0,591 | 0,716 | Fraca (1557) |
| SVM | Fraca | 1558 | 0,277 | 0,427 | 0,336 | Moderada (435) |
| SVM | Moderada | 499 | 0,188 | 0,419 | 0,259 | Fraca (147) |
| SVM | Forte | 141 | 0,048 | 0,177 | 0,076 | Moderada (81) |
| KNN | Sem chuva | 5238 | 0,789 | 0,902 | 0,842 | Fraca (425) |
| KNN | Fraca | 1558 | 0,396 | 0,272 | 0,322 | Sem chuva (1000) |
| KNN | Moderada | 499 | 0,282 | 0,176 | 0,217 | Sem chuva (217) |
| KNN | Forte | 141 | 0,231 | 0,106 | 0,146 | Fraca (52) |
| Logistic Regression | Sem chuva | 5238 | 0,904 | 0,574 | 0,702 | Fraca (882) |
| Logistic Regression | Fraca | 1558 | 0,196 | 0,147 | 0,168 | Moderada (652) |
| Logistic Regression | Moderada | 499 | 0,127 | 0,439 | 0,197 | Forte (205) |
| Logistic Regression | Forte | 141 | 0,089 | 0,766 | 0,159 | Moderada (18) |
| Decision Tree | Sem chuva | 5238 | 0,881 | 0,629 | 0,734 | Fraca (1222) |
| Decision Tree | Fraca | 1558 | 0,278 | 0,344 | 0,308 | Forte (407) |
| Decision Tree | Moderada | 499 | 0,186 | 0,220 | 0,202 | Forte (196) |
| Decision Tree | Forte | 141 | 0,076 | 0,631 | 0,135 | Fraca (31) |

A classe com menor F1 médio entre os nove modelos no teste é `Forte` (F1 médio 0,147). Para `Forte`, a classe prevista mais comum entre os erros é `Moderada` em 5 modelos e `Fraca` em 4; os erros restantes aparecem na coluna acima para cada modelo. `KNN` tem recall `Forte` particularmente baixo sob a decisão multiclasse padrão, enquanto modelos que recuperam mais `Forte` pagam com mais falsos positivos e menor precisão. Por isso os resultados devem ser lidos junto com a matriz completa e não por acurácia.

## Estratégias de balanceamento

O balanceamento foi comparado em Random Forest, Extra Trees, XGBoost, CatBoost e LightGBM. As variantes usam a mesma partição e hiperparâmetros por modelo; a comparação usa a validação. `SMOTE` e `SMOTENC` ficam em pipelines ajustados apenas no treino. Embora as features sejam numéricas, `estacao_chuvosa` é binária: SMOTE pode criar valores fracionários sem significado para essa variável; SMOTENC a trata como categórica e preserva 0/1. Validação e teste permanecem intactos. Os outros quatro modelos usam pesos quando suportados; KNN não oferece `class_weight` nativo.

| Modelo | Estratégia | F1 macro val. | Recall Moderada | Recall Forte | Precisão Forte | Gap treino–val.¹ |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | sem balanceamento | 0,331 | 0,047 | 0,010 | 0,200 | 0,175 |
| Random Forest | pesos de classe | 0,395 | 0,362 | 0,308 | 0,118 | 0,275 |
| Random Forest | SMOTE (so treino) | 0,401 | 0,273 | 0,163 | 0,126 | 0,417 |
| Random Forest | SMOTENC (so treino) | 0,402 | 0,278 | 0,173 | 0,137 | 0,412 |
| Extra Trees | sem balanceamento | 0,297 | 0,005 | 0,000 | 0,000 | 0,127 |
| Extra Trees | pesos de classe | 0,400 | 0,372 | 0,394 | 0,108 | 0,225 |
| Extra Trees | SMOTE (so treino) | 0,406 | 0,337 | 0,250 | 0,127 | 0,384 |
| Extra Trees | SMOTENC (so treino) | 0,408 | 0,347 | 0,250 | 0,125 | 0,366 |
| XGBoost | sem balanceamento | 0,363 | 0,101 | 0,067 | 0,333 | — |
| XGBoost | pesos de classe | 0,402 | 0,303 | 0,154 | 0,178 | — |
| XGBoost | SMOTE (so treino) | 0,368 | 0,155 | 0,135 | 0,194 | — |
| XGBoost | SMOTENC (so treino) | 0,361 | 0,172 | 0,106 | 0,162 | — |
| CatBoost | sem balanceamento | 0,366 | 0,091 | 0,058 | 0,545 | — |
| CatBoost | pesos de classe | 0,394 | 0,372 | 0,260 | 0,117 | — |
| CatBoost | SMOTE (so treino) | 0,402 | 0,236 | 0,202 | 0,144 | — |
| CatBoost | SMOTENC (so treino) | 0,392 | 0,232 | 0,183 | 0,135 | — |
| LightGBM | sem balanceamento | 0,362 | 0,111 | 0,048 | 0,294 | — |
| LightGBM | pesos de classe | 0,408 | 0,313 | 0,144 | 0,179 | — |
| LightGBM | SMOTE (so treino) | 0,377 | 0,177 | 0,125 | 0,188 | — |
| LightGBM | SMOTENC (so treino) | 0,360 | 0,165 | 0,096 | 0,167 | — |

As diferenças de F1 macro e recall Forte em relação à estratégia sem balanceamento foram: Random Forest/pesos de classe: ΔF1 macro 0,065, Δ recall Forte 0,298; Random Forest/SMOTE (so treino): ΔF1 macro 0,070, Δ recall Forte 0,154; Random Forest/SMOTENC (so treino): ΔF1 macro 0,071, Δ recall Forte 0,163; Extra Trees/pesos de classe: ΔF1 macro 0,103, Δ recall Forte 0,394; Extra Trees/SMOTE (so treino): ΔF1 macro 0,109, Δ recall Forte 0,250; Extra Trees/SMOTENC (so treino): ΔF1 macro 0,111, Δ recall Forte 0,250; XGBoost/pesos de classe: ΔF1 macro 0,039, Δ recall Forte 0,087; XGBoost/SMOTE (so treino): ΔF1 macro 0,005, Δ recall Forte 0,067; XGBoost/SMOTENC (so treino): ΔF1 macro -0,002, Δ recall Forte 0,038; CatBoost/pesos de classe: ΔF1 macro 0,028, Δ recall Forte 0,202; CatBoost/SMOTE (so treino): ΔF1 macro 0,036, Δ recall Forte 0,144; CatBoost/SMOTENC (so treino): ΔF1 macro 0,027, Δ recall Forte 0,125; LightGBM/pesos de classe: ΔF1 macro 0,046, Δ recall Forte 0,096; LightGBM/SMOTE (so treino): ΔF1 macro 0,015, Δ recall Forte 0,077; LightGBM/SMOTENC (so treino): ΔF1 macro -0,002, Δ recall Forte 0,048. Nos cinco modelos, pesos de classe tiveram o maior recall Forte em 5/5. A estratégia com maior F1 macro variou: 2 pesos, 1 SMOTE e 2 SMOTENC. Para o alerta sensível a chuva forte, os pesos são a escolha mais consistente; SMOTENC é a alternativa categorialmente coerente quando se prioriza F1 macro, e precisa ser retunado antes de substituir os modelos finais. Os valores sintéticos de `estacao_chuvosa` limitam a interpretação do SMOTE padrão. As métricas apresentadas são somente de validação, e nenhuma reamostragem foi aplicada à validação ou ao teste.

¹ Gap disponível nos CSVs dos ensembles; para boosting, os arquivos atuais não registram F1 de treino nesta comparação.

## Modelo mais adequado ao alerta

O critério operacional prioriza detectar chuva forte com recall mínimo de 70% na validação e, entre modelos elegíveis, minimizar avisos falsos. Logistic Regression foi selecionada na validação: entre sete modelos com probabilidade considerados (KNN e SVM foram excluídos por não fornecer probabilidades adequadas), 7 atingiram recall ≥70%; teve o menor número de avisos falsos por semana (5,07). O teste não participa da escolha. No teste 2021, com limiar 0,28, obteve recall 81,6%, precisão 6,5% e 7,2 avisos falsos/semana. Na classificação de quatro classes sem limiar, Logistic Regression teve F1 macro de 0,341 na validação; o modelo final usa o limiar escolhido na validação para expressar a prioridade de alerta. Essa decisão é coerente com o custo assimétrico de deixar passar chuva forte, embora a precisão baixa implique muitos avisos sem confirmação.

## Reprodução

Siga a sequência completa em `ml/classification/README-class.md`: ela gera os resumos dos nove modelos, matrizes, comparação, limiares e as variantes de balanceamento. Em seguida, execute `python ml/classification/analisar_erros.py`. Este script valida a cobertura e a coerência dos artefatos; não ajusta modelos nem usa o teste para selecionar modelo.
