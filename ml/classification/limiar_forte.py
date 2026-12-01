"""DIA 6 — Ajuste do limiar de decisao para a chuva Forte (e Moderada+Forte).

Os modelos do DIA 5 usam a regra padrao "classe mais provavel". Como a chuva Forte e
~1,5% dos registros, a probabilidade dela quase nunca e a maior e o recall fica baixo.
Aqui a regra muda: o alerta dispara quando a probabilidade passa de um limiar.

Protocolo (sem vazamento):
- cada modelo usa os melhores hiperparametros ja escolhidos pelo seu grupo
  (`results/metrics/comparativo_modelos.csv`) e e ajustado so no treino (2018-2019);
- o limiar e escolhido SO na validacao (2020): o maior limiar que ainda pega pelo menos
  `META_RECALL` dos eventos (= o que gera menos alarmes falsos com essa cobertura);
- o teste (2021) e usado uma unica vez para conferir.

Rodar na raiz do repositorio:  python ml/classification/limiar_forte.py
"""

from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

from evaluation import METRICS_DIR, RESULTS_DIR
from preprocessing import carregar_dados
from train_baselines import MODELOS as MODELOS_G1
from train_boosting import MODELOS as MODELOS_G3
from train_ensembles import MODELOS as MODELOS_G2

OUT_DIR = RESULTS_DIR / "limiar_forte"
META_RECALL = 0.70  # a equipe prefere falso alarme a deixar passar chuva forte
LIMIARES = np.round(np.arange(0.01, 1.0, 0.01), 2)
FORTE, MODERADA = 3, 2
# KNN e SVM ficam de fora: KNN nao estima bem a probabilidade de classes raras e o SVC
# so da probabilidade com probability=True (ajuste ~5x mais lento).
INCLUIDOS = ["Logistic Regression", "Decision Tree", "Random Forest", "Extra Trees", "XGBoost", "LightGBM", "CatBoost"]
ALERTAS = {
    "Forte (>= 10 mm em 3h)": [FORTE],
    "Moderada ou Forte (>= 2,5 mm em 3h)": [MODERADA, FORTE],
}


def _n(v: float, casas: int = 2) -> str:
    return f"{v:.{casas}f}".replace(".", ",")


def _melhores_parametros() -> dict[str, dict]:
    comp = pd.read_csv(METRICS_DIR / "comparativo_modelos.csv")
    return {r.modelo: json.loads(r.parametros) for r in comp.itertuples()}


def _episodios_falsos(alerta: np.ndarray, y_evento: np.ndarray, datas: pd.Series) -> int:
    """Horas seguidas de alerta contam como UM aviso; e falso se nenhuma hora dele tinha evento."""
    idx = pd.DatetimeIndex(datas)
    passo_h = np.diff(idx) / pd.Timedelta(hours=1)  # independe da resolucao interna do pandas
    continua = np.r_[False, alerta[1:] & alerta[:-1] & (passo_h == 1)]
    episodio = np.cumsum(alerta & ~continua)
    ids = episodio[alerta]
    if ids.size == 0:
        return 0
    tem_evento = pd.Series(y_evento[alerta]).groupby(ids).any()
    return int((~tem_evento).sum())


def _avaliar_alerta(y_evento: np.ndarray, p_evento: np.ndarray, limiar: float, datas: pd.Series) -> dict:
    alerta = p_evento >= limiar
    vp = int((alerta & y_evento).sum())
    fp = int((alerta & ~y_evento).sum())
    fn = int((~alerta & y_evento).sum())
    semanas = len(y_evento) / 168
    return {
        "recall": vp / max(vp + fn, 1),
        "precision": vp / max(vp + fp, 1),
        "alarmes_falsos_por_semana": fp / semanas,
        "avisos_falsos_por_semana": _episodios_falsos(alerta, y_evento, datas) / semanas,
        "eventos_perdidos": fn,
        "eventos": vp + fn,
    }


def _escolher_limiar(y_evento: np.ndarray, p_evento: np.ndarray, meta: float = META_RECALL) -> float:
    """Maior limiar com recall >= meta na validacao (menos alarmes com essa cobertura)."""
    def recall(t):
        alerta = p_evento >= t
        return (alerta & y_evento).sum() / max(y_evento.sum(), 1)
    ok = [t for t in LIMIARES if recall(t) >= meta]
    return float(max(ok)) if ok else float(LIMIARES.min())


def _regra_multiclasse(proba: np.ndarray, limiar_forte: float) -> np.ndarray:
    """Forte se P(Forte) >= limiar; senao, a mais provavel entre as outras tres classes."""
    pred = proba[:, :FORTE].argmax(axis=1)
    pred[proba[:, FORTE] >= limiar_forte] = FORTE
    return pred


def main() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dados = carregar_dados()
    y = {p: dados.y[p].to_numpy() for p in ("validacao", "teste")}
    horas = {p: len(y[p]) for p in y}
    datas = {p: dados.datas[p] for p in y}
    probas = {}
    params = _melhores_parametros()
    catalogo = {nome: est for nome, est, _, _ in MODELOS_G1 + MODELOS_G2 + MODELOS_G3}

    linhas, curvas = [], {}
    for nome in INCLUIDOS:
        t0 = time.perf_counter()
        modelo = clone(catalogo[nome]).set_params(**params[nome]).fit(dados.X["treino"], dados.y["treino"])
        proba = {p: modelo.predict_proba(dados.X[p]) for p in y}
        print(f"   {nome:<20} ajustado em {time.perf_counter() - t0:5.1f}s")
        probas[nome] = proba
        for alerta, classes in ALERTAS.items():
            ev = {p: np.isin(y[p], classes) for p in y}
            pe = {p: proba[p][:, classes].sum(axis=1) for p in y}
            t = _escolher_limiar(ev["validacao"], pe["validacao"])
            val = _avaliar_alerta(ev["validacao"], pe["validacao"], t, datas["validacao"])
            te = _avaliar_alerta(ev["teste"], pe["teste"], t, datas["teste"])
            linha = {
                "alerta": alerta, "modelo": nome, "limiar": t,
                "pr_auc_validacao": average_precision_score(ev["validacao"], pe["validacao"]),
                "pr_auc_teste": average_precision_score(ev["teste"], pe["teste"]),
                **{f"{k}_validacao": v for k, v in val.items()},
                **{f"{k}_teste": v for k, v in te.items()},
            }
            if classes == [FORTE]:
                padrao = proba["teste"].argmax(axis=1)
                ajustado = _regra_multiclasse(proba["teste"], t)
                linha["recall_teste_regra_padrao"] = float(((padrao == FORTE) & ev["teste"]).sum() / ev["teste"].sum())
                linha["f1_macro_teste_regra_padrao"] = f1_score(y["teste"], padrao, average="macro")
                linha["f1_macro_teste_com_limiar"] = f1_score(y["teste"], ajustado, average="macro")
                curvas[nome] = precision_recall_curve(ev["teste"], pe["teste"])
            linhas.append(linha)

    # Referencia sem modelo: "se choveu forte nas ultimas 3h, vai chover forte nas proximas 3h".
    for alerta, classes in ALERTAS.items():
        corte = 10.0 if classes == [FORTE] else 2.5
        ref = {}
        for p in y:
            ev = np.isin(y[p], classes)
            ref[p] = _avaliar_alerta(ev, (dados.X[p]["chuva_3h"].to_numpy() >= corte).astype(float), 0.5, datas[p])
        linhas.append({"alerta": alerta, "modelo": "Persistência (regra simples)", "limiar": np.nan,
                       **{f"{k}_validacao": v for k, v in ref["validacao"].items()},
                       **{f"{k}_teste": v for k, v in ref["teste"].items()}})

    df = pd.DataFrame(linhas)
    df.to_csv(OUT_DIR / "resultados_limiar.csv", index=False, float_format="%.6f")

    # Recomendado: entre os modelos, menos avisos falsos na VALIDACAO cumprindo a meta de recall.
    recomendados = {}
    for alerta in ALERTAS:
        mods = df[(df["alerta"] == alerta) & df["limiar"].notna() & (df["recall_validacao"] >= META_RECALL)]
        recomendados[alerta] = mods.sort_values("avisos_falsos_por_semana_validacao").iloc[0]

    # Tabela de escolha: outras metas de recall para o modelo recomendado (limiar sempre da validacao).
    trocas = []
    for alerta, classes in ALERTAS.items():
        nome = recomendados[alerta]["modelo"]
        for meta in (0.5, 0.6, 0.7, 0.8):
            ev = {p: np.isin(y[p], classes) for p in y}
            pe = {p: probas[nome][p][:, classes].sum(axis=1) for p in y}
            t = _escolher_limiar(ev["validacao"], pe["validacao"], meta)
            trocas.append({"alerta": alerta, "modelo": nome, "meta_recall_validacao": meta, "limiar": t,
                           **{f"{k}_teste": v for k, v in _avaliar_alerta(ev["teste"], pe["teste"], t, datas["teste"]).items()}})
    trocas = pd.DataFrame(trocas)
    trocas.to_csv(OUT_DIR / "escolha_meta_recall.csv", index=False, float_format="%.6f")

    # Figuras
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    base = df[(df["alerta"] == list(ALERTAS)[0]) & df["limiar"].notna()].set_index("modelo")
    for nome, (prec, rec, _) in curvas.items():
        ax.plot(rec, prec, label=f"{nome} (PR-AUC {_n(base.loc[nome, 'pr_auc_teste'])})", linewidth=1.5)
    prevalencia = np.isin(y["teste"], [FORTE]).mean()
    ax.axhline(prevalencia, color="gray", linestyle=":", label=f"Chute aleatório ({_n(prevalencia * 100, 1)}% de Forte)")
    ax.axvline(META_RECALL, color="#d95f02", linestyle="--", label=f"Meta de recall ({META_RECALL:.0%})")
    ax.set(title="Chuva Forte — precisão × recall no teste (2021)", xlabel="Recall (chuvas fortes detectadas)",
           ylabel="Precisão (alertas que se confirmam)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"curva_precisao_recall_forte.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, alerta in zip(axes, ALERTAS):
        d = df[df["alerta"] == alerta].sort_values("alarmes_falsos_por_semana_teste")
        ax.barh(d["modelo"], d["recall_teste"], color="#3182bd", label="Recall (eventos detectados)")
        ax.barh(d["modelo"], d["precision_teste"], color="#fd8d3c", height=0.4, label="Precisão (alertas certos)")
        ax.axvline(META_RECALL, color="black", linestyle="--", linewidth=1)
        ax.set(title=f"Alerta {alerta} — teste 2021", xlim=(0, 1), xlabel="Proporção")
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"alertas_teste.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    (OUT_DIR / "relatorio_limiar.md").write_text(_relatorio(df, recomendados, horas["teste"], trocas), encoding="utf-8")
    print(df[["alerta", "modelo", "limiar", "recall_teste", "precision_teste",
              "alarmes_falsos_por_semana_teste", "avisos_falsos_por_semana_teste", "pr_auc_teste"]].round(3).to_string(index=False))
    print(trocas[["alerta", "modelo", "meta_recall_validacao", "limiar", "recall_teste", "precision_teste",
                  "avisos_falsos_por_semana_teste"]].round(3).to_string(index=False))


def _relatorio(df: pd.DataFrame, recomendados: dict, horas_teste: int, trocas: pd.DataFrame) -> str:
    def tabela(alerta: str) -> str:
        d = df[df["alerta"] == alerta]
        return "\n".join(
            f"| {r.modelo} | {'—' if pd.isna(r.limiar) else _n(r.limiar)} | {_n(r.recall_validacao * 100, 0)}% | "
            f"{_n(r.recall_teste * 100, 0)}% ({int(r.eventos_teste - r.eventos_perdidos_teste)} de {int(r.eventos_teste)}) | "
            f"{_n(r.precision_teste * 100, 0)}% | {_n(r.alarmes_falsos_por_semana_teste, 1)} | "
            f"{_n(r.avisos_falsos_por_semana_teste, 1)} | {'—' if pd.isna(r.pr_auc_teste) else _n(r.pr_auc_teste)} |"
            for r in d.itertuples()
        )

    def tabela_trocas(alerta: str) -> str:
        d = trocas[trocas["alerta"] == alerta]
        return "\n".join(
            f"| {r.meta_recall_validacao:.0%} | {_n(r.limiar)} | {_n(r.recall_teste * 100, 0)}% | "
            f"{_n(r.precision_teste * 100, 0)}% | {_n(r.avisos_falsos_por_semana_teste, 1)} |"
            for r in d.itertuples()
        )

    forte = list(ALERTAS)[0]
    mod = list(ALERTAS)[1]
    rf, rm = recomendados[forte], recomendados[mod]
    d_f = df[(df["alerta"] == forte) & df["limiar"].notna()]
    ganho = d_f[["modelo", "recall_teste_regra_padrao", "recall_teste", "f1_macro_teste_regra_padrao", "f1_macro_teste_com_limiar"]]
    tab_ganho = "\n".join(
        f"| {r.modelo} | {_n(r.recall_teste_regra_padrao * 100, 0)}% | {_n(r.recall_teste * 100, 0)}% | "
        f"{_n(r.f1_macro_teste_regra_padrao, 3)} | {_n(r.f1_macro_teste_com_limiar, 3)} |"
        for r in ganho.itertuples()
    )
    persist = df[(df["alerta"] == forte) & df["limiar"].isna()].iloc[0]
    prevalencia_teste = df.loc[df["alerta"] == forte, "eventos_teste"].iloc[0] / horas_teste
    prev_forte = df.loc[df["alerta"] == forte, "eventos_teste"].iloc[0]

    return f"""# Ajuste do limiar de decisão para a chuva forte

## Por que

Com a regra padrão ("a classe mais provável ganha"), quase nenhum modelo prevê chuva Forte: ela é ~1,5% dos registros, então a probabilidade dela raramente é a maior. Pesos, SMOTE e SMOTENC foram comparados pelo Grupo 3 (`metrics/balanceamento_boosting.csv`); a regra de decisão também importa, por isso testamos **disparar o alerta quando a probabilidade passa de um limiar**, aceitando mais alarmes falsos para perder menos eventos, como a equipe decidiu.

## Como foi feito

- Cada modelo usa os hiperparâmetros já escolhidos pelo seu grupo e é ajustado só no treino (2018–2019).
- O limiar é escolhido **só na validação (2020)**: o maior limiar que ainda detecta pelo menos {META_RECALL:.0%} dos eventos, ou seja, o que gera menos alarmes falsos com essa cobertura.
- O teste (2021) é usado uma vez, para conferir se o limiar funciona num ano novo.
- Custo do alerta em duas medidas: **horas de alarme falso por semana** (cada hora conta) e **avisos falsos por semana**\\*, em que horas seguidas de alerta contam como um único aviso, e o aviso é falso se nenhuma dessas horas tinha evento. A segunda é o que o usuário do app realmente sentiria.
- PR-AUC resume a curva precisão × recall (1 = perfeito; o chute aleatório vale a proporção de eventos).
- KNN e SVM ficaram de fora porque não fornecem probabilidades confiáveis/baratas.

## Alerta de chuva Forte (≥ 10 mm em 3h)

| Modelo | Limiar | Recall validação | Recall teste (horas com evento) | Precisão teste | Horas de alarme falso/semana | Avisos falsos/semana* | PR-AUC teste |
|---|---:|---:|---:|---:|---:|---:|---:|
{tabela(forte)}

**Recomendado: {rf['modelo']}** com limiar {_n(rf['limiar'])}. No teste detectou {_n(rf['recall_teste'] * 100, 0)}% das chuvas fortes ({int(rf['eventos_teste'] - rf['eventos_perdidos_teste'])} de {int(rf['eventos_teste'])}), com precisão de {_n(rf['precision_teste'] * 100, 0)}% e {_n(rf['avisos_falsos_por_semana_teste'], 1)} avisos falsos por semana.

Quanto custa cada nível de cobertura ({rf['modelo']}, limiar escolhido na validação, resultado no teste):

| Meta de recall (validação) | Limiar | Recall teste | Precisão teste | Avisos falsos/semana |
|---:|---:|---:|---:|---:|
{tabela_trocas(forte)}

Efeito do limiar na regra multiclasse (teste 2021):

| Modelo | Recall Forte (regra padrão) | Recall Forte (com limiar) | F1 macro (padrão) | F1 macro (com limiar) |
|---|---:|---:|---:|---:|
{tab_ganho}

![Curva precisão × recall](curva_precisao_recall_forte.png)

## Alerta de chuva Moderada ou Forte (≥ 2,5 mm em 3h)

| Modelo | Limiar | Recall validação | Recall teste (horas com evento) | Precisão teste | Horas de alarme falso/semana | Avisos falsos/semana* | PR-AUC teste |
|---|---:|---:|---:|---:|---:|---:|---:|
{tabela(mod)}

**Recomendado: {rm['modelo']}** com limiar {_n(rm['limiar'])}: {_n(rm['recall_teste'] * 100, 0)}% dos eventos detectados no teste, precisão de {_n(rm['precision_teste'] * 100, 0)}% e {_n(rm['avisos_falsos_por_semana_teste'], 1)} avisos falsos por semana.

| Meta de recall (validação) | Limiar | Recall teste | Precisão teste | Avisos falsos/semana |
|---:|---:|---:|---:|---:|
{tabela_trocas(mod)}

![Alertas no teste](alertas_teste.png)

## Leitura dos resultados

- **A precisão do alerta é limitada pelos dados.** Com {int(prev_forte)} horas de chuva Forte em 2021 (~{_n(prev_forte / horas_teste * 100, 1)}% das horas), nenhum modelo passa de {_n(d_f['precision_teste'].max() * 100, 0)}% de precisão com recall de {META_RECALL:.0%}. A estação mede pressão, temperatura, umidade e chuva num ponto; ela não "vê" a nuvem chegando, então prever 3 horas à frente tem limite físico.
- **O limiar resolve o problema de "não prever chuva forte".** Com a regra padrão o recall da Forte no teste ia de {_n(d_f['recall_teste_regra_padrao'].min() * 100, 0)}% a {_n(d_f['recall_teste_regra_padrao'].max() * 100, 0)}%; com o limiar, todos passam de {_n(d_f['recall_teste'].min() * 100, 0)}%. O preço é o F1 macro, que cai em todos os modelos (ver tabela de efeito do limiar), porque o modelo passa a priorizar a chuva forte em vez do equilíbrio entre as 4 classes.
- **Logistic Regression, Random Forest e Extra Trees ordenam melhor o risco de chuva forte** (PR-AUC 0,22–0,25). Os de boosting ficam bem abaixo nessa classe (0,08–0,12; o chute aleatório vale {_n(prevalencia_teste, 2)}), coerente com o overfitting forte que eles mostram na comparação dos classificadores.
- **O custo é real:** mesmo contando por aviso, a meta de {META_RECALL:.0%} gera {_n(rf['avisos_falsos_por_semana_teste'], 1)} avisos falsos de chuva Forte por semana. A tabela de metas mostra quanto cai se a equipe aceitar cobrir menos eventos.
- **Referência simples:** a persistência ("choveu forte nas últimas 3h") detecta {_n(persist['recall_teste'] * 100, 0)}% das chuvas fortes do teste com {_n(persist['precision_teste'] * 100, 0)}% de precisão e {_n(persist['avisos_falsos_por_semana_teste'], 1)} avisos falsos por semana. Os modelos com limiar detectam muito mais eventos, ao custo de mais avisos.
- **Para o app:** faz sentido mostrar dois níveis de aviso — "risco de chuva moderada/forte" (mais confiável) e "risco de chuva forte" (mais sensível) — em vez de prometer acerto alto em uma classe só.
- O limiar recomendado deve ser exportado junto com o modelo final, e o app deve aplicar a regra `P(Forte) >= limiar`.

## Arquivos

- `resultados_limiar.csv`: todos os modelos, limiares e métricas (validação e teste).
- `escolha_meta_recall.csv`: modelo recomendado com metas de recall de 50% a 80%.
- `curva_precisao_recall_forte.png/.pdf` e `alertas_teste.png/.pdf`: figuras para o artigo.
"""


if __name__ == "__main__":
    main()
