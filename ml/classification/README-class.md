# Classificação — previsão da chuva nas próximas 3 horas

Treino, avaliação e comparação dos classificadores (DIA 5) e escolha, exportação e integração do modelo final (DIA 6).

## O problema

- **Alvo:** `classe_chuva_3h`, a chuva acumulada nas próximas 3 horas (*t*+1 a *t*+3) em 4 classes: Sem chuva (< 0,2 mm), Fraca (< 2,5), Moderada (< 10) e Forte (≥ 10). Definição e justificativa em `reports/target_classificacao/`.
- **Entradas:** as 33 features de `ml/features.py::FEATURES_CLASSIFICACAO`, todas com dados até a hora *t* (sem vazamento, verificado em `results/auditoria/`).
- **Divisão por ano:** treino 2018–2019, validação 2020 (escolha de hiperparâmetros e limiares) e teste 2021 (usado só para conferir).

## Status

| Etapa | Modelos / conteúdo | Status | Arquivo → saída |
|---|---|---|---|
| Grupo 1 — Modelos tradicionais | Logistic Regression, Decision Tree, KNN, SVM | Concluído | `train_baselines.py` → `results/metrics/resumo_grupo1_tradicionais.csv` |
| Grupo 2 — Ensembles de árvores | Random Forest, Extra Trees | Concluído | `train_ensembles.py` → `results/metrics/resumo_grupo2_ensembles.csv` |
| Grupo 3 — Gradient Boosting | XGBoost, LightGBM, CatBoost | Concluído | `train_boosting.py` → `results/metrics/resumo_grupo3_boosting.csv` |
| Comparação dos 9 modelos | Tabela, gráfico e candidatos | Concluído | `comparison.py` → `results/relatorio_comparacao.md` |
| Investigação de erros | Matrizes, métricas por classe, desbalanceamento e balanceamento | Concluído | `analisar_erros.py` → `results/relatorio_investigacao_erros.md` |
| Limiar para chuva forte | Regra de decisão dos alertas | Concluído | `limiar_forte.py` → `results/limiar_forte/` |
| Auditoria de leakage | 8 verificações executadas | Concluído | `auditoria_pipeline.py` → `results/auditoria/` |
| Modelo final | Logistic Regression com 2 alertas, congelada | Concluído | `modelo_final.py` → `modelo_final/` |
| Integração | Previsão para API e dashboard | Concluído | `prever.py` |

## Arquivos

```text
classification/
├── preprocessing.py        # carregar_dados(): alvo, 33 features e divisão por ano (comum a todos)
├── evaluation.py           # avaliar_modelo(): hiperparâmetros na validação, métricas, matrizes de confusão
├── train_baselines.py      # Grupo 1
├── train_ensembles.py      # Grupo 2
├── train_boosting.py       # Grupo 3 (--balanceamento compara pesos, SMOTE e SMOTENC)
├── comparison.py           # junta results/metrics/resumo_*.csv e compara os 9 modelos
├── analisar_erros.py       # confere matrizes e consolida erros, classes e balanceamento
├── limiar_forte.py         # limiar de probabilidade para os alertas
├── auditoria_pipeline.py   # verificações de leakage (termina com erro se alguma falhar)
├── modelo_final.py         # reajusta, consolida métricas, exporta e congela o modelo final
├── prever.py               # carregar_modelo(), prever(X), prever_de_observacoes(df_horario)
├── modelo_final/           # modelo_chuva.json, métricas, features exigidas e exemplo de saída
└── results/
    ├── metrics/            # resumos, métricas por modelo, grades de hiperparâmetros, comparativo
    ├── confusion_matrices/ # matrizes de confusão (validação e teste) de cada modelo
    ├── figures/            # gráfico comparativo
    ├── limiar_forte/       # análise do limiar e figuras para o artigo
    ├── relatorio_investigacao_erros.md # análise consolidada do Checkpoint 2
    └── auditoria/          # verificações de leakage
```

## Como executar

Na raiz do repositório, com as versões do `requirements.txt` (elas reproduzem os números publicados):

```bash
python ml/classification/train_baselines.py
python ml/classification/train_ensembles.py --balanceamento
python ml/classification/train_boosting.py --balanceamento
python ml/classification/comparison.py
python ml/classification/limiar_forte.py
python ml/classification/analisar_erros.py
python ml/classification/auditoria_pipeline.py
python ml/classification/modelo_final.py
```

## Para incluir um novo modelo

1. Criar o script reutilizando `preprocessing.carregar_dados()` e `evaluation.avaliar_modelo()`, como em `train_baselines.py`.
2. Salvar o resumo com `salvar_resumo(linhas, "<nome_do_grupo>")`.
3. Rodar `comparison.py` de novo: a tabela, o gráfico e o relatório são atualizados com todos os modelos.
