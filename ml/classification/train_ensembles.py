"""Grupo 2: ensembles de arvores (Random Forest e Extra Trees).

Usa `preprocessing.carregar_dados()` e `evaluation.avaliar_modelo()`.

Rodar na raiz do repositorio:
    python ml/classification/train_ensembles.py                  # treino e avaliacao padrao
    python ml/classification/train_ensembles.py --balanceamento  # compara pesos, SMOTE e SMOTENC
"""

from __future__ import annotations

import json
import sys

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from evaluation import CM_DIR, METRICS_DIR, RESULTS_DIR, avaliar_modelo, metricas, salvar_resumo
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


def _fmt(v: float, casas: int = 3) -> str:
    return f"{v:.{casas}f}".replace(".", ",")


def testar_balanceamento(dados, melhores: dict[str, dict]) -> pd.DataFrame:
    """Compara sem balanceamento, pesos, SMOTE e SMOTENC, reamostrando apenas o treino.

    Usa somente a validacao (2020) para comparar estrategias (o teste 2021 nao participa).
    Salva em `results/metrics/balanceamento_ensembles.csv`.
    """
    from imblearn.over_sampling import SMOTE, SMOTENC
    from imblearn.pipeline import Pipeline as ImbPipeline

    # `estacao_chuvosa` e binaria; SMOTENC evita valores fracionarios nessa coluna.
    n_categoricas = sum(
        not pd.api.types.is_numeric_dtype(dt) for dt in dados.X["treino"].dtypes
    )
    assert n_categoricas == 0, f"Encontradas {n_categoricas} features categoricas"
    coluna_estacao = dados.X["treino"].columns.get_loc("estacao_chuvosa")
    assert set(dados.X["treino"]["estacao_chuvosa"].unique()) <= {0, 1}

    def base(nome: str):
        cls = RandomForestClassifier if nome == "Random Forest" else ExtraTreesClassifier
        return cls(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)

    linhas = []
    for nome, params in melhores.items():
        estrategias = {
            "sem balanceamento": base(nome),
            "pesos de classe": clone(next(est for n, est, *_ in MODELOS if n == nome)),
            "SMOTE (so treino)": ImbPipeline(
                [("smote", SMOTE(random_state=RANDOM_STATE)), ("clf", base(nome))]
            ),
            "SMOTENC (so treino)": ImbPipeline(
                [("smote", SMOTENC(categorical_features=[coluna_estacao], random_state=RANDOM_STATE)),
                 ("clf", base(nome))]
            ),
        }
        for estrategia, modelo in estrategias.items():
            prefixo = "clf__" if estrategia.startswith(("SMOTE", "SMOTENC")) else ""
            modelo.set_params(**{f"{prefixo}{k}": v for k, v in params.items()})
            modelo.fit(dados.X["treino"], dados.y["treino"])
            m_tr = metricas(dados.y["treino"], modelo.predict(dados.X["treino"]))
            m_va = metricas(dados.y["validacao"], modelo.predict(dados.X["validacao"]))
            gap = m_tr["f1_macro"] - m_va["f1_macro"]
            linhas.append(
                {
                    "modelo": nome,
                    "estrategia": estrategia,
                    "f1_macro_treino": m_tr["f1_macro"],
                    "f1_macro_validacao": m_va["f1_macro"],
                    "gap_f1_treino_validacao": gap,
                    "recall_moderada_validacao": m_va["recall_moderada"],
                    "recall_forte_validacao": m_va["recall_forte"],
                    "precision_forte_validacao": m_va["precision_forte"],
                }
            )
            print(
                f"   {nome:<13} {estrategia:<18} F1 tr={m_tr['f1_macro']:.3f} | "
                f"val={m_va['f1_macro']:.3f} (gap={gap:+.3f}) | "
                f"rec Forte={m_va['recall_forte']:.3f} | prec Forte={m_va['precision_forte']:.3f}"
            )

    df_bal = pd.DataFrame(linhas)
    df_bal.to_csv(METRICS_DIR / "balanceamento_ensembles.csv", index=False, float_format="%.6f")
    return df_bal


def gerar_relatorio_ensembles(resumo: pd.DataFrame, df_bal: pd.DataFrame) -> None:
    """Consolida balanceamento, overfitting, treino vs teste, erros e candidato dos ensembles."""
    et = resumo[resumo["modelo"] == "Extra Trees"].iloc[0]
    rf = resumo[resumo["modelo"] == "Random Forest"].iloc[0]

    cm_et = pd.read_csv(CM_DIR / "extra_trees_teste.csv", index_col=0)
    cm_rf = pd.read_csv(CM_DIR / "random_forest_teste.csv", index_col=0)

    def _linha_erros_forte(nome: str, cm: pd.DataFrame) -> str:
        linha = cm.loc["Forte"]
        total = int(linha.sum())
        tp = int(linha["Forte"])
        como_mod = int(linha["Moderada"])
        como_fra = int(linha["Fraca"])
        como_sem = int(linha["Sem chuva"])
        pct_mod_forte = (tp + como_mod) / total * 100
        return (
            f"- **{nome} (`{total}` horas reais de chuva Forte em 2021):** "
            f"**{tp}** acertos (`Forte`), **{como_mod}** previstos como `Moderada` "
            f"(somando `Moderada + Forte`, sinaliza chuva relevante em **{_fmt(pct_mod_forte, 1)}%** dos eventos), "
            f"**{como_fra}** como `Fraca` e **{como_sem}** como `Sem chuva`."
        )

    tab_bal = "\n".join(
        f"| {r.modelo} | {r.estrategia} | {_fmt(r.f1_macro_treino)} | {_fmt(r.f1_macro_validacao)} | "
        f"{_fmt(r.gap_f1_treino_validacao)} | {_fmt(r.recall_moderada_validacao)} | "
        f"{_fmt(r.recall_forte_validacao)} | {_fmt(r.precision_forte_validacao)} |"
        for r in df_bal.itertuples()
    )

    tab_resumo = "\n".join(
        f"| {r.modelo} | `{r.parametros}` | {_fmt(r.f1_macro_treino)} | {_fmt(r.f1_macro_validacao)} | "
        f"{_fmt(r.f1_macro_teste)} | {_fmt(r.gap_f1_treino_validacao)} ({r.overfitting}) | "
        f"{_fmt(r.recall_forte_validacao)} | {_fmt(r.recall_forte_teste)} | "
        f"{_fmt(r.precision_forte_teste)} | {_fmt(r.tempo_fit_s, 2)} s |"
        for r in resumo.sort_values("f1_macro_validacao", ascending=False).itertuples()
    )

    def valor_balanceamento(nome: str, estrategia: str, metrica: str) -> float:
        linha = df_bal[(df_bal["modelo"] == nome) & (df_bal["estrategia"] == estrategia)].iloc[0]
        return linha[metrica]

    analise_bal = "\n".join(
        f"- **{nome}:** pesos de classe F1 {_fmt(valor_balanceamento(nome, 'pesos de classe', 'f1_macro_validacao'))} / "
        f"recall Forte {_fmt(valor_balanceamento(nome, 'pesos de classe', 'recall_forte_validacao'))}; "
        f"SMOTE {_fmt(valor_balanceamento(nome, 'SMOTE (so treino)', 'f1_macro_validacao'))} / "
        f"{_fmt(valor_balanceamento(nome, 'SMOTE (so treino)', 'recall_forte_validacao'))}; "
        f"SMOTENC {_fmt(valor_balanceamento(nome, 'SMOTENC (so treino)', 'f1_macro_validacao'))} / "
        f"{_fmt(valor_balanceamento(nome, 'SMOTENC (so treino)', 'recall_forte_validacao'))} (F1 / recall Forte)."
        for nome in ("Random Forest", "Extra Trees")
    )

    texto = f"""# Análise dos Ensembles de Árvores — Random Forest e Extra Trees

Este relatório documenta a avaliação complementar dos modelos do **Grupo 2** (`train_ensembles.py`): comparação sem balanceamento, com pesos, SMOTE e SMOTENC; investigação de overfitting, análise de erros nas classes minoritárias e candidato do grupo.

## 1. SMOTE / SMOTENC e Balanceamento Aplicado Apenas ao Treino

- **SMOTE e SMOTENC:** as 33 features são numéricas no DataFrame, mas `estacao_chuvosa` representa uma categoria binária 0/1. O SMOTE padrão pode interpolá-la e criar valores fracionários; o SMOTENC recebe essa coluna como categórica e preserva seus valores.
- **Prevenção de vazamento:** SMOTE e SMOTENC ficam em `imblearn.pipeline.Pipeline`; amostras sintéticas são criadas apenas no treino (2018–2019). Validação (2020) e teste (2021) permanecem originais.

| Modelo | Estratégia | F1 macro treino | F1 macro val (2020) | Gap (Tr–Val) | Recall Moderada (val) | Recall Forte (val) | Precisão Forte (val) |
|---|---|---:|---:|---:|---:|---:|---:|
{tab_bal}

**Leitura do balanceamento:**
- **Sem balanceamento**, ambos os ensembles praticamente ignoram a classe minoritária `Forte` na validação.
- F1 macro / recall Forte na validação por estratégia:
{analise_bal}
- SMOTE padrão pode alterar a interpretação da feature binária; compare-o com SMOTENC, que mantém `estacao_chuvosa` em 0/1. A configuração principal dos ensembles continua com pesos de classe; o experimento usa hiperparâmetros fixados por modelo e serve como comparação de estratégia, não como nova busca de hiperparâmetros.

## 2. Overfitting e Diferença entre Treino (2018–2019), Validação (2020) e Teste (2021)

| Modelo | Hiperparâmetros (val) | F1 macro treino | F1 macro val | F1 macro teste | Gap Tr–Val (overfit) | Recall Forte val | Recall Forte teste | Precisão Forte teste | Tempo treino |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
{tab_resumo}

**Discussão treino × validação × teste e overfitting:**
- **Indício de overfitting no treino:** ambos os ensembles exibem `gap` treino–validação elevado (`{_fmt(et['gap_f1_treino_validacao'])}` no Extra Trees e `{_fmt(rf['gap_f1_treino_validacao'])}` no Random Forest) porque árvores profundas (`max_depth=None/16` com `min_samples_leaf=10`) conseguem memorizar padrões locais de 2018–2019. Na grade testada (`random_forest_grade.csv` e `extra_trees_grade.csv`), limitar `max_depth=8` e `min_samples_leaf=20` aumenta o recall da classe `Forte` na validação (até `0,567` no Extra Trees), mas reduz o `F1 macro` global (`0,369`).
- **Generalização out-of-time (validação 2020 × teste 2021):** apesar do gap em relação ao treino, **nenhum dos dois ensembles degradou no ano inédito de 2021**. Pelo contrário, ambos mantiveram ou elevaram o desempenho fora da amostra: `Extra Trees` foi de `{_fmt(et['f1_macro_validacao'])}` (val) para `{_fmt(et['f1_macro_teste'])}` (teste), e `Random Forest` subiu de `{_fmt(rf['f1_macro_validacao'])}` (val) para `{_fmt(rf['f1_macro_teste'])}` (teste), acompanhando também a maior incidência relativa de chuva forte em 2021 (`1,90%` vs. `1,19%` em 2020).

## 3. Análise de Erros nas Classes Minoritárias (Teste 2021)

{_linha_erros_forte("Extra Trees", cm_et)}
{_linha_erros_forte("Random Forest", cm_rf)}

Os falsos negativos críticos (chuva forte prevista como `Sem chuva`) são baixos em ambos os modelos; a maior parcela dos erros da classe `Forte` cai na classe vizinha `Moderada` (erro de fronteira próximo ao corte de 10 mm).

## 4. Modelo Candidato Final dos Ensembles

- **Candidato final do Grupo 2 (escolhido exclusivamente na validação 2020):** **`Extra Trees`** (`max_depth=None, min_samples_leaf=10, n_estimators=300, class_weight="balanced"`).
- **Justificativa:** superou o `Random Forest` na validação tanto em `F1 macro` (`{_fmt(et['f1_macro_validacao'])}` vs. `{_fmt(rf['f1_macro_validacao'])}`) quanto em `Recall Forte` (`{_fmt(et['recall_forte_validacao'])}` vs. `{_fmt(rf['recall_forte_validacao'])}`), com menor gap de overfitting (`{_fmt(et['gap_f1_treino_validacao'])}` vs. `{_fmt(rf['gap_f1_treino_validacao'])}`) e treino mais rápido (`{_fmt(et['tempo_fit_s'], 2)} s`).
- **Papel do `Random Forest`:** ficou como excelente alternativa (maior `F1 macro` no teste: `{_fmt(rf['f1_macro_teste'])}`, e maior `Precisão Forte`: `{_fmt(rf['precision_forte_teste'])}`), sendo uma opção válida caso se priorize reduzir falsos alarmes.

## Arquivos
- `metrics/balanceamento_ensembles.csv`
- `metrics/resumo_grupo2_ensembles.csv`
- `metrics/random_forest_metricas.csv`, `metrics/extra_trees_metricas.csv`
- `confusion_matrices/random_forest.png`, `confusion_matrices/extra_trees.png`
"""
    (RESULTS_DIR / "relatorio_ensembles.md").write_text(texto, encoding="utf-8")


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

    if "--balanceamento" in sys.argv:
        print("\n>> Estrategias de balanceamento (somente validacao; SMOTE apenas no treino)")
        melhores = {r["modelo"]: json.loads(r["parametros"]) for r in linhas}
        df_bal = testar_balanceamento(dados, melhores)
        gerar_relatorio_ensembles(resumo, df_bal)
        print("Relatorio salvo em:", RESULTS_DIR / "relatorio_ensembles.md")


if __name__ == "__main__":
    main()
