"""DIA 5 — Grupo 2: ensembles de arvores (Random Forest e Extra Trees).

Usa `preprocessing.carregar_dados()` (mesmos dados dos Grupos 1 e 3) e
`evaluation.avaliar_modelo()` (mesmas metricas). Rodar na raiz do repositorio:

    python ml/classification/train_ensembles.py
"""

from __future__ import annotations

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from evaluation import avaliar_modelo, salvar_resumo
from preprocessing import carregar_dados

from config import RANDOM_STATE  # noqa: E402  (ml/ entra no path via preprocessing)

GRUPO = "Grupo 2 — Ensembles de árvores"

# Arvores nao dependem de escalonamento; class_weight="balanced" compensa o desbalanceamento (52:1)
# sem gerar dados sinteticos. Grade varia profundidade e folhas minimas para controlar overfitting.
GRADE_ENSEMBLE = [
    {"max_depth": d, "min_samples_leaf": leaf}
    for d in (8, 12, 16, None)
    for leaf in (10, 20)
]

MODELOS = [
    (
        "Random Forest",
        RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        GRADE_ENSEMBLE,
        "Sem escalonamento (ensemble de arvores); n_estimators=300, class_weight='balanced'.",
    ),
    (
        "Extra Trees",
        ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        GRADE_ENSEMBLE,
        "Sem escalonamento (cortes aleatorios); n_estimators=300, class_weight='balanced'.",
    ),
]


def main() -> None:
    dados = carregar_dados()
    print(dados.resumo()[["particao", "registros", "Forte"]].to_string(index=False))
    linhas = []
    for nome, estimador, grade, obs in MODELOS:
        print(f"\n>> {nome}")
        linhas.append(avaliar_modelo(nome, GRUPO, estimador, grade, dados, observacao=obs))
    resumo = salvar_resumo(linhas, "grupo2_ensembles")
    colunas = [
        "modelo",
        "parametros",
        "f1_macro_treino",
        "f1_macro_validacao",
        "f1_macro_teste",
        "recall_forte_teste",
        "tempo_fit_s",
        "overfitting",
    ]
    print("\n" + resumo[colunas].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
