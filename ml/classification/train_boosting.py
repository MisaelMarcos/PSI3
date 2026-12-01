"""Gradient Boosting (XGBoost, CatBoost e LightGBM).

Usa `preprocessing.carregar_dados()` e
`evaluation.avaliar_modelo()`.

Decisoes:
- Arvores de boosting nao dependem de escala: sem StandardScaler.
- Desbalanceamento (52:1): pesos de classe balanceados, calculados so com y do treino.
    * XGBoost: `XGBClassifierBalanceado` aplica `compute_sample_weight("balanced")` dentro do fit.
    * CatBoost: `auto_class_weights="Balanced"` (nativo).
    * LightGBM: `class_weight="balanced"` (nativo).
- Hiperparametros: grade pequena, ajustada no treino e escolhida pelo F1 macro na validacao.
- `testar_balanceamento()` compara sem balanceamento, pesos, SMOTE e SMOTENC (reamostragem
  somente no treino, via Pipeline do imblearn) usando a validacao. Rode com `--balanceamento`.
"""

from __future__ import annotations

import sys

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from evaluation import avaliar_modelo, metricas, salvar_resumo, METRICS_DIR
from preprocessing import carregar_dados

from config import RANDOM_STATE

GRUPO = "Grupo 3 — Gradient Boosting"


class XGBClassifierBalanceado(XGBClassifier):
    """XGBClassifier com pesos de amostra balanceados calculados a partir de y do treino."""

    def fit(self, X, y, **kwargs):
        kwargs.setdefault("sample_weight", compute_sample_weight("balanced", y))
        return super().fit(X, y, **kwargs)


class CatBoostClassifierFlat(CatBoostClassifier):
    """CatBoost cujo `predict` devolve vetor 1-D (a versao padrao devolve (n, 1) no multiclasse)."""

    def predict(self, data, *args, **kwargs):
        return super().predict(data, *args, **kwargs).ravel().astype(int)


# Grades pequenas: variam capacidade (profundidade) e taxa de aprendizado, que controlam overfitting.
GRADE_XGB = [
    {"max_depth": d, "learning_rate": lr, "min_child_weight": mcw}
    for d in (3, 5)
    for lr in (0.05, 0.1)
    for mcw in (1, 10)
]
GRADE_CATBOOST = [{"depth": d, "learning_rate": lr} for d in (4, 6) for lr in (0.05, 0.1)]
GRADE_LGBM = [
    {"num_leaves": nl, "learning_rate": lr, "min_child_samples": mcs}
    for nl in (15, 31)
    for lr in (0.05, 0.1)
    for mcs in (20, 50)
]

MODELOS = [
    (
        "XGBoost",
        XGBClassifierBalanceado(
            objective="multi:softprob",
            n_estimators=300,
            tree_method="hist",
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        GRADE_XGB,
        "Sem escalonamento; "
        "subsample=0.8, colsample_bytree=0.8.",
    ),
    (
        "CatBoost",
        CatBoostClassifierFlat(
            loss_function="MultiClass",
            iterations=300,
            auto_class_weights="Balanced",
            random_seed=RANDOM_STATE,
            thread_count=-1,
            verbose=0,
            allow_writing_files=False,
        ),
        GRADE_CATBOOST,
        "Sem escalonamento; auto_class_weights='Balanced'; iterations=300.",
    ),
    (
        "LightGBM",
        LGBMClassifier(
            objective="multiclass",
            n_estimators=300,
            class_weight="balanced",
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1,
        ),
        GRADE_LGBM,
        "Sem escalonamento; class_weight='balanced'; n_estimators=300, subsample=0.8, "
        "colsample_bytree=0.8. Reavaliado com o mesmo protocolo dos demais; Notebooks/LightGBM.ipynb reproduz este resultado.",
    ),
]


def testar_balanceamento(dados, melhores: dict[str, dict]) -> None:
    """Compara sem balanceamento, pesos, SMOTE e SMOTENC; so o treino e reamostrado;
    Salva em results/metrics/balanceamento_boosting.csv."""
    import pandas as pd
    from imblearn.over_sampling import SMOTE, SMOTENC
    from imblearn.pipeline import Pipeline as ImbPipeline

    coluna_estacao = dados.X["treino"].columns.get_loc("estacao_chuvosa")
    assert set(dados.X["treino"]["estacao_chuvosa"].unique()) <= {0, 1}

    def base(nome: str, **extra):
        if nome == "XGBoost":
            return XGBClassifier(objective="multi:softprob", n_estimators=300, tree_method="hist",
                                 subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE,
                                 n_jobs=-1, verbosity=0, **extra)
        if nome == "CatBoost":
            return CatBoostClassifierFlat(loss_function="MultiClass", iterations=300,
                                          random_seed=RANDOM_STATE, thread_count=-1, verbose=0,
                                          allow_writing_files=False, **extra)
        return LGBMClassifier(objective="multiclass", n_estimators=300, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1,
                              verbosity=-1, **extra)

    linhas = []
    for nome, params in melhores.items():
        estrategias = {
            "sem balanceamento": base(nome),
            "pesos de classe": clone(next(est for n, est, *_ in MODELOS if n == nome)),
            "SMOTE (so treino)": ImbPipeline([("smote", SMOTE(random_state=RANDOM_STATE)),
                                              ("clf", base(nome))]),
            "SMOTENC (so treino)": ImbPipeline([
                ("smote", SMOTENC(categorical_features=[coluna_estacao], random_state=RANDOM_STATE)),
                ("clf", base(nome)),
            ]),
        }
        for estrategia, modelo in estrategias.items():
            prefixo = "clf__" if estrategia.startswith(("SMOTE", "SMOTENC")) else ""
            modelo.set_params(**{f"{prefixo}{k}": v for k, v in params.items()})
            modelo.fit(dados.X["treino"], dados.y["treino"])
            m = metricas(dados.y["validacao"], modelo.predict(dados.X["validacao"]))
            linhas.append({"modelo": nome, "estrategia": estrategia, "f1_macro_validacao": m["f1_macro"],
                           "recall_moderada_validacao": m["recall_moderada"],
                           "recall_forte_validacao": m["recall_forte"],
                           "precision_forte_validacao": m["precision_forte"]})
            print(f"   {nome:<9} {estrategia:<20} F1 macro val={m['f1_macro']:.3f} "
                  f"recall Forte={m['recall_forte']:.3f} precision Forte={m['precision_forte']:.3f}")
    pd.DataFrame(linhas).to_csv(METRICS_DIR / "balanceamento_boosting.csv", index=False, float_format="%.6f")


def main() -> None:
    import json

    dados = carregar_dados()
    print(dados.resumo()[["particao", "registros", "Forte"]].to_string(index=False))
    linhas = []
    for nome, estimador, grade, obs in MODELOS:
        print(f"\n>> {nome}")
        linhas.append(avaliar_modelo(nome, GRUPO, estimador, grade, dados, observacao=obs))
    resumo = salvar_resumo(linhas, "grupo3_boosting")
    colunas = ["modelo", "parametros", "f1_macro_treino", "f1_macro_validacao", "f1_macro_teste",
               "recall_forte_teste", "tempo_fit_s", "overfitting"]
    print("\n" + resumo[colunas].round(3).to_string(index=False))

    if "--balanceamento" in sys.argv:
        print("\n>> Estrategias de balanceamento (somente validacao)")
        testar_balanceamento(dados, {r["modelo"]: json.loads(r["parametros"]) for r in linhas})


if __name__ == "__main__":
    main()
