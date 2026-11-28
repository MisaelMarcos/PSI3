# Classification — Organização futura

Este arquivo documenta temporariamente a organização planejada para a pasta `classification/`.
A estrutura poderá ser ajustada conforme os experimentos e decisões metodológicas do projeto evoluírem.

## Objetivo

Desenvolver e comparar modelos de **classificação supervisionada** para categorizar a intensidade da chuva, usando dados meteorológicos do Recife.

> **Atenção metodológica:** a definição das classes, do horizonte de previsão e das variáveis de entrada deve ser formalizada antes do treinamento. Evitar Data Leakage, especialmente se o objetivo for prever chuva futura. Se a precipitação observada for usada para construir o target, ela não deve ser incluída como feature do mesmo instante.

## Modelos planejados

Os experimentos serão organizados e desenvolvidos por três grupos distintos. Cuidado ao dividir as tarefas entre a equipe.

### 1. Modelos tradicionais

- Logistic Regression — baseline linear.
- Decision Tree — modelo interpretável baseado em regras.
- K-Nearest Neighbors (KNN) — classificação por proximidade.
- Support Vector Machine (SVM) — modelo baseado em fronteiras de separação.

### 2. Ensembles de árvores

- Random Forest.
- Extra Trees.

### 3. Gradient Boosting

- XGBoost.
- LightGBM.
- CatBoost.

A proposta inicial é comparar os nove algoritmos, sem assumir previamente qual será o melhor.

## Status atual dos grupos

| Grupo | Modelos | Status | Arquivo / Saída |
|---|---|---|---|
| **Grupo 1 — Modelos tradicionais** | Logistic Regression, Decision Tree, KNN, SVM | Concluído | `train_baselines.py` → `results/metrics/resumo_grupo1_tradicionais.csv` |
| **Grupo 2 — Ensembles de árvores** | Random Forest, Extra Trees | Concluído | `train_ensembles.py` → `results/metrics/resumo_grupo2_ensembles.csv` |
| **Grupo 3 — Gradient Boosting** | XGBoost, LightGBM, CatBoost | Em andamento | `Notebooks/LightGBM.ipynb` já existe; falta criar `train_boosting.py` e gerar `results/metrics/resumo_grupo3_boosting.csv` |

### Como integrar o Grupo 3 à comparação final

1. Reutilizar `preprocessing.carregar_dados()` e `evaluation.avaliar_modelo()` dentro de `ml/classification/train_boosting.py` (seguindo o mesmo padrão de `train_baselines.py` e `train_ensembles.py`).
2. Salvar o resumo com `salvar_resumo(linhas, "grupo3_boosting")`.
3. Rodar `python ml/classification/comparison.py` na raiz do repositório para atualizar automaticamente `results/metrics/comparativo_modelos.csv`, `results/figures/comparativo_modelos.png` e `results/relatorio_comparacao.md` com todos os grupos.

## Estrutura proposta

```text
classification/
├── README.md                  # Este documento: planejamento temporário
├── preprocessing.py           # Preparação, seleção de features e divisão temporal
├── train_baselines.py         # Logistic Regression, Decision Tree, KNN e SVM
├── train_ensembles.py         # Random Forest e Extra Trees
├── train_boosting.py          # XGBoost, LightGBM e CatBoost
├── evaluation.py              # Métricas, matrizes de confusão e avaliação
├── comparison.py              # Consolidação e comparação dos resultados
└── results/
    ├── metrics/                # Tabelas/arquivos de métricas
    ├── confusion_matrices/     # Matrizes de confusão
    └── figures/                # Gráficos comparativos
```

A estrutura acima é uma **proposta** inicial. Arquivos e diretórios poderão ser adicionados quando necessário.
