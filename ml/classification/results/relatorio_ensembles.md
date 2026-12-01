# Análise dos Ensembles de Árvores — Random Forest e Extra Trees

Este relatório documenta a avaliação complementar dos modelos do **Grupo 2** (`train_ensembles.py`): comparação sem balanceamento, com pesos, SMOTE e SMOTENC; investigação de overfitting, análise de erros nas classes minoritárias e candidato do grupo.

## 1. SMOTE / SMOTENC e Balanceamento Aplicado Apenas ao Treino

- **SMOTE e SMOTENC:** as 33 features são numéricas no DataFrame, mas `estacao_chuvosa` representa uma categoria binária 0/1. O SMOTE padrão pode interpolá-la e criar valores fracionários; o SMOTENC recebe essa coluna como categórica e preserva seus valores.
- **Prevenção de vazamento:** SMOTE e SMOTENC ficam em `imblearn.pipeline.Pipeline`; amostras sintéticas são criadas apenas no treino (2018–2019). Validação (2020) e teste (2021) permanecem originais.

| Modelo | Estratégia | F1 macro treino | F1 macro val (2020) | Gap (Tr–Val) | Recall Moderada (val) | Recall Forte (val) | Precisão Forte (val) |
|---|---|---:|---:|---:|---:|---:|---:|
| Random Forest | sem balanceamento | 0,506 | 0,331 | 0,175 | 0,047 | 0,010 | 0,200 |
| Random Forest | pesos de classe | 0,671 | 0,395 | 0,275 | 0,362 | 0,308 | 0,118 |
| Random Forest | SMOTE (so treino) | 0,818 | 0,401 | 0,417 | 0,273 | 0,163 | 0,126 |
| Random Forest | SMOTENC (so treino) | 0,814 | 0,402 | 0,412 | 0,278 | 0,173 | 0,137 |
| Extra Trees | sem balanceamento | 0,424 | 0,297 | 0,127 | 0,005 | 0,000 | 0,000 |
| Extra Trees | pesos de classe | 0,625 | 0,400 | 0,225 | 0,372 | 0,394 | 0,108 |
| Extra Trees | SMOTE (so treino) | 0,790 | 0,406 | 0,384 | 0,337 | 0,250 | 0,127 |
| Extra Trees | SMOTENC (so treino) | 0,774 | 0,408 | 0,366 | 0,347 | 0,250 | 0,125 |

**Leitura do balanceamento:**
- **Sem balanceamento**, ambos os ensembles praticamente ignoram a classe minoritária `Forte` na validação.
- F1 macro / recall Forte na validação por estratégia:
- **Random Forest:** pesos de classe F1 0,395 / recall Forte 0,308; SMOTE 0,401 / 0,163; SMOTENC 0,402 / 0,173 (F1 / recall Forte).
- **Extra Trees:** pesos de classe F1 0,400 / recall Forte 0,394; SMOTE 0,406 / 0,250; SMOTENC 0,408 / 0,250 (F1 / recall Forte).
- SMOTE padrão pode alterar a interpretação da feature binária; compare-o com SMOTENC, que mantém `estacao_chuvosa` em 0/1. A configuração principal dos ensembles continua com pesos de classe; o experimento usa hiperparâmetros fixados por modelo e serve como comparação de estratégia, não como nova busca de hiperparâmetros.

## 2. Overfitting e Diferença entre Treino (2018–2019), Validação (2020) e Teste (2021)

| Modelo | Hiperparâmetros (val) | F1 macro treino | F1 macro val | F1 macro teste | Gap Tr–Val (overfit) | Recall Forte val | Recall Forte teste | Precisão Forte teste | Tempo treino |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| Extra Trees | `{"max_depth": null, "min_samples_leaf": 10}` | 0,625 | 0,400 | 0,407 | 0,225 (sim) | 0,394 | 0,489 | 0,139 | 0,43 s |
| Random Forest | `{"max_depth": 16, "min_samples_leaf": 10}` | 0,671 | 0,395 | 0,422 | 0,275 (sim) | 0,308 | 0,468 | 0,171 | 0,58 s |

**Discussão treino × validação × teste e overfitting:**
- **Indício de overfitting no treino:** ambos os ensembles exibem `gap` treino–validação elevado (`0,225` no Extra Trees e `0,275` no Random Forest) porque árvores profundas (`max_depth=None/16` com `min_samples_leaf=10`) conseguem memorizar padrões locais de 2018–2019. Na grade testada (`random_forest_grade.csv` e `extra_trees_grade.csv`), limitar `max_depth=8` e `min_samples_leaf=20` aumenta o recall da classe `Forte` na validação (até `0,567` no Extra Trees), mas reduz o `F1 macro` global (`0,369`).
- **Generalização out-of-time (validação 2020 × teste 2021):** apesar do gap em relação ao treino, **nenhum dos dois ensembles degradou no ano inédito de 2021**. Pelo contrário, ambos mantiveram ou elevaram o desempenho fora da amostra: `Extra Trees` foi de `0,400` (val) para `0,407` (teste), e `Random Forest` subiu de `0,395` (val) para `0,422` (teste), acompanhando também a maior incidência relativa de chuva forte em 2021 (`1,90%` vs. `1,19%` em 2020).

## 3. Análise de Erros nas Classes Minoritárias (Teste 2021)

- **Extra Trees (`141` horas reais de chuva Forte em 2021):** **69** acertos (`Forte`), **39** previstos como `Moderada` (somando `Moderada + Forte`, sinaliza chuva relevante em **76,6%** dos eventos), **28** como `Fraca` e **5** como `Sem chuva`.
- **Random Forest (`141` horas reais de chuva Forte em 2021):** **66** acertos (`Forte`), **46** previstos como `Moderada` (somando `Moderada + Forte`, sinaliza chuva relevante em **79,4%** dos eventos), **24** como `Fraca` e **5** como `Sem chuva`.

Os falsos negativos críticos (chuva forte prevista como `Sem chuva`) são baixos em ambos os modelos; a maior parcela dos erros da classe `Forte` cai na classe vizinha `Moderada` (erro de fronteira próximo ao corte de 10 mm).

## 4. Modelo Candidato Final dos Ensembles

- **Candidato final do Grupo 2 (escolhido exclusivamente na validação 2020):** **`Extra Trees`** (`max_depth=None, min_samples_leaf=10, n_estimators=300, class_weight="balanced"`).
- **Justificativa:** superou o `Random Forest` na validação tanto em `F1 macro` (`0,400` vs. `0,395`) quanto em `Recall Forte` (`0,394` vs. `0,308`), com menor gap de overfitting (`0,225` vs. `0,275`) e treino mais rápido (`0,43 s`).
- **Papel do `Random Forest`:** ficou como excelente alternativa (maior `F1 macro` no teste: `0,422`, e maior `Precisão Forte`: `0,171`), sendo uma opção válida caso se priorize reduzir falsos alarmes.

## Arquivos
- `metrics/balanceamento_ensembles.csv`
- `metrics/resumo_grupo2_ensembles.csv`
- `metrics/random_forest_metricas.csv`, `metrics/extra_trees_metricas.csv`
- `confusion_matrices/random_forest.png`, `confusion_matrices/extra_trees.png`
