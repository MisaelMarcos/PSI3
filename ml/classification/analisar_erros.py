"""Consolida erros, desbalanceamento e estratégias de balanceamento do Checkpoint 2.

Execute na raiz do repositório depois dos scripts de treino e de balanceamento:

    python ml/classification/analisar_erros.py

O script não treina modelos nem consulta o conjunto de teste para escolher o modelo.
Ele valida e reúne os artefatos produzidos pelo protocolo de classificação existente.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

from evaluation import CM_DIR, METRICS_DIR, RESULTS_DIR
from limiar_forte import INCLUIDOS as MODELOS_LIMIAR

ROOT = Path(__file__).resolve().parents[2]
TARGET_DIR = ROOT / "reports" / "target_classificacao"
CLASSES = ["Sem chuva", "Fraca", "Moderada", "Forte"]
PARTICOES = ["treino", "validacao", "teste"]
MODELOS_ESPERADOS = {
    "Logistic Regression", "Decision Tree", "KNN", "SVM", "Random Forest",
    "Extra Trees", "XGBoost", "CatBoost", "LightGBM",
}
ESTRATEGIAS = ["sem balanceamento", "pesos de classe", "SMOTE (so treino)", "SMOTENC (so treino)"]
MODELOS_BALANCEAMENTO = {"Random Forest", "Extra Trees", "XGBoost", "CatBoost", "LightGBM"}


def _slug(nome: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", nome.lower()).strip("_")


def _n(valor: float, casas: int = 3) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _ler_artefatos() -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]], pd.DataFrame]:
    comparativo = pd.read_csv(METRICS_DIR / "comparativo_modelos.csv")
    distribuicao = pd.read_csv(TARGET_DIR / "distribuicao_classes.csv")
    particoes = pd.read_csv(TARGET_DIR / "distribuicao_particoes.csv").set_index("particao")
    if particoes.index.has_duplicates or set(particoes.index) != set(PARTICOES):
        raise ValueError(f"Partições esperadas: {PARTICOES}; encontradas: {list(particoes.index)}")
    modelos = comparativo["modelo"].tolist()
    if comparativo["modelo"].isna().any() or len(modelos) != len(MODELOS_ESPERADOS) or set(modelos) != MODELOS_ESPERADOS:
        raise ValueError(f"Comparativo deve conter exatamente os nove modelos: {sorted(MODELOS_ESPERADOS)}")
    for coluna in comparativo.select_dtypes(include="number"):
        if not all(math.isfinite(float(valor)) for valor in comparativo[coluna]):
            raise ValueError(f"Comparativo tem valores ausentes ou não finitos em {coluna}")
    metricas: dict[str, dict[str, pd.DataFrame]] = {}

    for modelo in comparativo["modelo"]:
        slug = _slug(modelo)
        caminho_metricas = METRICS_DIR / f"{slug}_metricas.csv"
        metricas[modelo] = {p: pd.read_csv(CM_DIR / f"{slug}_{p}.csv", index_col=0) for p in PARTICOES[1:]}
        tabela = pd.read_csv(caminho_metricas, index_col="particao")
        metricas[modelo]["metricas"] = tabela

        for particao in PARTICOES[1:]:
            cm = metricas[modelo][particao]
            if list(cm.index) != CLASSES or list(cm.columns) != CLASSES:
                raise ValueError(f"Classes/ordem inesperadas em {slug}_{particao}.csv")
            esperados = particoes.loc[particao, CLASSES].astype(int)
            if not cm.sum(axis=1).astype(int).equals(esperados):
                raise ValueError(f"Suportes da matriz de {modelo} ({particao}) divergem dos dados")
        if tabela.index.has_duplicates or set(tabela.index) != set(PARTICOES):
            raise ValueError(f"Métricas por classe incompletas para {modelo}")
        for particao in PARTICOES:
            if not all(math.isfinite(float(valor)) for valor in tabela.loc[particao]):
                raise ValueError(f"{modelo}: métricas ausentes ou não finitas em {particao}")
        linha_comp = comparativo.set_index("modelo").loc[modelo]
        for particao in ("validacao", "teste"):
            linha = tabela.loc[particao]
            comparacoes = [
                (f"f1_macro_{particao}", "f1_macro"),
                ("recall_forte_validacao" if particao == "validacao" else "recall_forte_teste", "recall_forte"),
            ]
            if particao == "teste":
                comparacoes.append(("precision_forte_teste", "precision_forte"))
            for coluna_comp, coluna_metricas in comparacoes:
                if abs(linha_comp[coluna_comp] - linha[coluna_metricas]) > 1e-5:
                    raise ValueError(f"{modelo}: {coluna_comp} diverge das métricas por classe")
            cm = metricas[modelo][particao]
            for classe in CLASSES:
                slug_classe = _slug(classe)
                suporte = int(cm.loc[classe].sum())
                tp = int(cm.loc[classe, classe])
                precisao = tp / max(int(cm[classe].sum()), 1)
                recall = tp / max(suporte, 1)
                f1 = 2 * precisao * recall / max(precisao + recall, 1e-15)
                esperadas = {
                    f"suporte_{slug_classe}": suporte,
                    f"precision_{slug_classe}": precisao,
                    f"recall_{slug_classe}": recall,
                    f"f1_{slug_classe}": f1,
                }
                for coluna, valor in esperadas.items():
                    if abs(linha[coluna] - valor) > 1e-5:
                        raise ValueError(f"{modelo}/{particao}/{classe}: {coluna} diverge da matriz")

    return comparativo, metricas, distribuicao


def _tabela_distribuicao(distribuicao: pd.DataFrame, particoes: pd.DataFrame) -> str:
    linhas = []
    totais = particoes[CLASSES].sum(axis=1)
    for classe in CLASSES:
        reg = distribuicao.loc[distribuicao["classe_nome"] == classe].iloc[0]
        contagens = [int(particoes.loc[p, classe]) for p in PARTICOES]
        percentuais = [contagens[i] / int(totais.loc[p]) * 100 for i, p in enumerate(PARTICOES)]
        linhas.append(
            f"| {classe} | {_milhar(int(reg.registros))} | {_n(reg.participacao_pct, 2)}% | "
            f"{_milhar(contagens[0])} ({_n(percentuais[0], 2)}%) | "
            f"{_milhar(contagens[1])} ({_n(percentuais[1], 2)}%) | "
            f"{_milhar(contagens[2])} ({_n(percentuais[2], 2)}%) |"
        )
    return "\n".join(linhas)


def _milhar(valor: int) -> str:
    return f"{valor:,}".replace(",", ".")


def _tabela_metricas(metricas: dict[str, dict[str, pd.DataFrame]]) -> str:
    linhas = []
    for modelo, tabelas in metricas.items():
        teste = tabelas["metricas"].loc["teste"]
        cm = tabelas["teste"]
        for classe in CLASSES:
            slug_classe = _slug(classe)
            erros = cm.loc[classe].drop(index=classe)
            erro_principal = erros.idxmax()
            linhas.append(
                f"| {modelo} | {classe} | {int(teste[f'suporte_{slug_classe}'])} | "
                f"{_n(teste[f'precision_{slug_classe}'])} | {_n(teste[f'recall_{slug_classe}'])} | "
                f"{_n(teste[f'f1_{slug_classe}'])} | {erro_principal} ({int(erros[erro_principal])}) |"
            )
    return "\n".join(linhas)


def _tabela_balanceamento() -> tuple[str, str, str]:
    caminhos = [METRICS_DIR / "balanceamento_ensembles.csv", METRICS_DIR / "balanceamento_boosting.csv"]
    tabelas = [pd.read_csv(caminho) for caminho in caminhos if caminho.exists()]
    if len(tabelas) != len(caminhos):
        raise FileNotFoundError("Rode train_ensembles.py --balanceamento e train_boosting.py --balanceamento")
    bal = pd.concat(tabelas, ignore_index=True)
    if bal.duplicated(["modelo", "estrategia"]).any() or set(bal["modelo"]) != MODELOS_BALANCEAMENTO:
        raise ValueError("Balanceamento deve conter exatamente os cinco modelos dos grupos 2 e 3")
    linhas = []
    resumos = []
    for modelo, grupo in bal.groupby("modelo", sort=False):
        por_estrategia = grupo.set_index("estrategia")
        if por_estrategia.index.has_duplicates or set(por_estrategia.index) != set(ESTRATEGIAS):
            raise ValueError(f"Estratégias de balanceamento incompletas para {modelo}")
        for estrategia in ESTRATEGIAS:
            r = por_estrategia.loc[estrategia]
            gap = "—" if pd.isna(r.get("gap_f1_treino_validacao", float("nan"))) else _n(r.gap_f1_treino_validacao)
            linhas.append(
                f"| {modelo} | {estrategia} | {_n(r.f1_macro_validacao)} | "
                f"{_n(r.recall_moderada_validacao)} | {_n(r.recall_forte_validacao)} | "
                f"{_n(r.precision_forte_validacao)} | {gap} |"
            )
        base = por_estrategia.loc["sem balanceamento"]
        for estrategia in ESTRATEGIAS[1:]:
            r = por_estrategia.loc[estrategia]
            resumos.append(
                f"{modelo}/{estrategia}: ΔF1 macro {_n(r.f1_macro_validacao - base.f1_macro_validacao, 3)}, "
                f"Δ recall Forte {_n(r.recall_forte_validacao - base.recall_forte_validacao, 3)}"
            )
    vencedores_f1 = bal.loc[bal.groupby("modelo")["f1_macro_validacao"].idxmax()]
    vencedores_recall = bal.loc[bal.groupby("modelo")["recall_forte_validacao"].idxmax()]
    contagem_f1 = vencedores_f1["estrategia"].value_counts().to_dict()
    n_recall_pesos = int((vencedores_recall["estrategia"] == "pesos de classe").sum())
    conclusao = (
        f"Nos cinco modelos, pesos de classe tiveram o maior recall Forte em {n_recall_pesos}/5. "
        f"A estratégia com maior F1 macro variou: {contagem_f1.get('pesos de classe', 0)} pesos, "
        f"{contagem_f1.get('SMOTE (so treino)', 0)} SMOTE e "
        f"{contagem_f1.get('SMOTENC (so treino)', 0)} SMOTENC. "
        "Para o alerta sensível a chuva forte, os pesos são a escolha mais consistente; SMOTENC é a alternativa "
        "categorialmente coerente quando se prioriza F1 macro, e precisa ser retunado antes de substituir os modelos finais."
    )
    return "\n".join(linhas), "; ".join(resumos), conclusao


def _escolha_operacional() -> tuple[str, str]:
    limiares = pd.read_csv(RESULTS_DIR / "limiar_forte" / "resultados_limiar.csv")
    fortes = limiares[(limiares["alerta"] == "Forte (>= 10 mm em 3h)") & limiares["limiar"].notna()]
    fortes = fortes[fortes["modelo"].isin(MODELOS_LIMIAR)]
    if fortes["modelo"].duplicated().any() or set(fortes["modelo"]) != set(MODELOS_LIMIAR):
        raise ValueError(f"Resultados de limiar Forte devem conter exatamente: {MODELOS_LIMIAR}")
    colunas_requeridas = [
        "limiar", "recall_validacao", "avisos_falsos_por_semana_validacao", "recall_teste",
        "precision_teste", "avisos_falsos_por_semana_teste",
    ]
    for coluna in colunas_requeridas:
        if not all(math.isfinite(float(valor)) for valor in fortes[coluna]):
            raise ValueError(f"Resultados de limiar Forte têm valores ausentes ou não finitos em {coluna}")
    elegiveis = fortes[fortes["recall_validacao"] >= 0.70]
    if elegiveis.empty:
        raise ValueError("Nenhum modelo de limiar Forte atingiu recall mínimo de 70% na validação")
    escolhido = elegiveis.sort_values("avisos_falsos_por_semana_validacao").iloc[0]
    teste = (
        f"No teste 2021, com limiar { _n(escolhido.limiar, 2) }, obteve recall "
        f"{_n(escolhido.recall_teste * 100, 1)}%, precisão { _n(escolhido.precision_teste * 100, 1) }% "
        f"e { _n(escolhido.avisos_falsos_por_semana_teste, 1) } avisos falsos/semana."
    )
    criterio = (
        f"{escolhido.modelo} foi selecionada na validação: entre sete modelos com probabilidade considerados "
        f"(KNN e SVM foram excluídos por não fornecer probabilidades adequadas), {len(elegiveis)} atingiram recall ≥70%; "
        f"teve o menor número de avisos falsos por semana ({_n(escolhido.avisos_falsos_por_semana_validacao, 2)}). "
        "O teste não participa da escolha. " + teste
    )
    return escolhido.modelo, criterio


def gerar_relatorio() -> Path:
    comparativo, metricas, distribuicao = _ler_artefatos()
    particoes = pd.read_csv(TARGET_DIR / "distribuicao_particoes.csv").set_index("particao")
    tabela_bal, deltas, conclusao_bal = _tabela_balanceamento()
    modelo, escolha = _escolha_operacional()

    f1_sem = comparativo.set_index("modelo").loc[modelo, "f1_macro_validacao"]
    forte = distribuicao.loc[distribuicao["classe_nome"] == "Forte"].iloc[0]
    majoritaria = distribuicao.loc[distribuicao["classe_nome"] == "Sem chuva"].iloc[0]
    f1_medio = {
        classe: pd.Series(
            [tab["metricas"].loc["teste", f"f1_{_slug(classe)}"] for tab in metricas.values()]
        ).mean()
        for classe in CLASSES
    }
    pior_classe = min(f1_medio, key=f1_medio.get)
    confusoes_forte = {
        nome: tab["teste"].loc["Forte"].drop(index="Forte").idxmax()
        for nome, tab in metricas.items()
    }
    contagem_erro_principal = pd.Series(confusoes_forte).value_counts()
    reproducibilidade = json.loads((TARGET_DIR / "reproducibilidade.json").read_text(encoding="utf-8"))
    linhas_confusao = len(metricas) * 2
    texto = f"""# Investigação de erros e classes minoritárias — Checkpoint 2

## Protocolo e cobertura

Este relatório agrega os artefatos dos nove classificadores avaliados. A comparação mantém as mesmas features e alvo, com divisão temporal: treino 2018–2019, validação 2020 e teste 2021. Hiperparâmetros e limiares são escolhidos na validação; o teste é reservado à estimativa final. As matrizes de confusão são normalizadas por linha nas figuras e preservadas em contagens nos CSVs.

Foram verificadas {len(metricas)} matrizes de teste e validação ({linhas_confusao} CSVs), além das métricas por classe nas três partições. Os suportes das linhas das matrizes coincidem com a distribuição observada de cada partição. Matrizes: `results/confusion_matrices/`; métricas: `results/metrics/*_metricas.csv`.

Base: `{reproducibilidade['dataset']}` (SHA-256 `{reproducibilidade['sha256_csv']}`). Reprodução registrada com Python {reproducibilidade['python']}, pandas {reproducibilidade['pandas']}, NumPy {reproducibilidade['numpy']} e scikit-learn {reproducibilidade['scikit_learn']}; versões fixadas em `requirements.txt`.

## Distribuição e desbalanceamento

| Classe | Total | % total | Treino | Validação | Teste |
|---|---:|---:|---:|---:|---:|
{_tabela_distribuicao(distribuicao, particoes)}

A classe `Forte` representa {_n(forte.participacao_pct, 2)}% do conjunto ({_milhar(int(forte.registros))} casos), contra {_n(majoritaria.participacao_pct, 2)}% de `Sem chuva`: a classe majoritária tem aproximadamente {_n(majoritaria.registros / forte.registros, 1)} vezes mais registros. No teste há apenas 141 casos `Forte`; acurácia isolada esconderia falhas importantes nas classes raras.

## Métricas por classe e erros no teste de 2021

Precisão mede a confiabilidade das previsões de uma classe; recall, a fração dos casos reais recuperados; F1 combina as duas. “Erro mais frequente” mostra para qual classe foram enviados mais exemplos daquela classe real.

| Modelo | Classe real | Suporte | Precisão | Recall | F1 | Erro mais frequente |
|---|---|---:|---:|---:|---:|---|
{_tabela_metricas(metricas)}

A classe com menor F1 médio entre os nove modelos no teste é `{pior_classe}` (F1 médio {_n(f1_medio[pior_classe])}). Para `Forte`, a classe prevista mais comum entre os erros é `Moderada` em {int(contagem_erro_principal.get('Moderada', 0))} modelos e `Fraca` em {int(contagem_erro_principal.get('Fraca', 0))}; os erros restantes aparecem na coluna acima para cada modelo. `KNN` tem recall `Forte` particularmente baixo sob a decisão multiclasse padrão, enquanto modelos que recuperam mais `Forte` pagam com mais falsos positivos e menor precisão. Por isso os resultados devem ser lidos junto com a matriz completa e não por acurácia.

## Estratégias de balanceamento

O balanceamento foi comparado em Random Forest, Extra Trees, XGBoost, CatBoost e LightGBM. As variantes usam a mesma partição e hiperparâmetros por modelo; a comparação usa a validação. `SMOTE` e `SMOTENC` ficam em pipelines ajustados apenas no treino. Embora as features sejam numéricas, `estacao_chuvosa` é binária: SMOTE pode criar valores fracionários sem significado para essa variável; SMOTENC a trata como categórica e preserva 0/1. Validação e teste permanecem intactos. Os outros quatro modelos usam pesos quando suportados; KNN não oferece `class_weight` nativo.

| Modelo | Estratégia | F1 macro val. | Recall Moderada | Recall Forte | Precisão Forte | Gap treino–val.¹ |
|---|---|---:|---:|---:|---:|---:|
{tabela_bal}

As diferenças de F1 macro e recall Forte em relação à estratégia sem balanceamento foram: {deltas}. {conclusao_bal} Os valores sintéticos de `estacao_chuvosa` limitam a interpretação do SMOTE padrão. As métricas apresentadas são somente de validação, e nenhuma reamostragem foi aplicada à validação ou ao teste.

¹ Gap disponível nos CSVs dos ensembles; para boosting, os arquivos atuais não registram F1 de treino nesta comparação.

## Modelo mais adequado ao alerta

O critério operacional prioriza detectar chuva forte com recall mínimo de 70% na validação e, entre modelos elegíveis, minimizar avisos falsos. {escolha} Na classificação de quatro classes sem limiar, {modelo} teve F1 macro de {_n(f1_sem)} na validação; o modelo final usa o limiar escolhido na validação para expressar a prioridade de alerta. Essa decisão é coerente com o custo assimétrico de deixar passar chuva forte, embora a precisão baixa implique muitos avisos sem confirmação.

## Reprodução

Siga a sequência completa em `ml/classification/README-class.md`: ela gera os resumos dos nove modelos, matrizes, comparação, limiares e as variantes de balanceamento. Em seguida, execute `python ml/classification/analisar_erros.py`. Este script valida a cobertura e a coerência dos artefatos; não ajusta modelos nem usa o teste para selecionar modelo.
"""
    destino = RESULTS_DIR / "relatorio_investigacao_erros.md"
    destino.write_text(texto, encoding="utf-8")
    return destino


if __name__ == "__main__":
    print(f"Relatório salvo em: {gerar_relatorio()}")
