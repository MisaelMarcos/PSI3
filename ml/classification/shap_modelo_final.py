"""SHAP do modelo final (Logistic Regression congelada em modelo_final/modelo_chuva.json).

- Modelo explicado: exatamente o usado pelo app (coeficientes, escalonamento e limiares do JSON).
- Saida explicada: o escore (log-odds) de cada classe no softmax, para Forte e Moderada.
- Referencia (background): as horas de treino (2018-2019). Explicacoes: as horas de 2021 (teste).
- Para modelos lineares o SHAP e exato: phi_j = coef_j * (z_j - media_treino(z_j)), com z padronizado.
  O script confere a soma dos valores (aditividade) e a formula fechada.

Saidas em results/shap/: valores, top 10, importancia por grupo, figuras e relatorio.
Rodar na raiz do repositorio:  python ml/classification/shap_modelo_final.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from evaluation import RESULTS_DIR
from modelo_final import DESCRICOES
from preprocessing import NOMES_CLASSES, carregar_dados
from prever import carregar_modelo, prever_proba

OUT_DIR = RESULTS_DIR / "shap"
FIG_DIR = OUT_DIR / "figuras"
FORTE, MODERADA = 3, 2
TOP = 10

GRUPOS = {
    "Chuva recente": lambda f: f.startswith("chuva_"),
    "Umidade e saturação": lambda f: f in {"umid_pct", "umid_delta_1h", "umid_delta_3h", "amp_umid_1h", "orvalho_depressao",
                                            "temp_orvalho_c", "orvalho_delta_3h"},
    "Pressão": lambda f: f.startswith(("pressao", "amp_pressao")),
    "Temperatura": lambda f: f in {"temp_c", "temp_delta_1h", "temp_delta_3h", "amp_temp_1h"},
    "Hora do dia e época do ano": lambda f: f.startswith(("hora_", "mes_")) or f == "estacao_chuvosa",
}


def _grupo(f: str) -> str:
    return next(g for g, regra in GRUPOS.items() if regra(f))


def _salvar(fig, nome: str) -> None:
    fig.savefig(FIG_DIR / f"{nome}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{nome}.pdf", bbox_inches="tight")
    plt.close(fig)


def calcular() -> dict:
    modelo = carregar_modelo()
    dados = carregar_dados()
    feats = modelo["features"]
    media, escala = np.array(modelo["scaler"]["media"]), np.array(modelo["scaler"]["escala"])
    coef, inter = np.array(modelo["coeficientes"]), np.array(modelo["intercepto"])
    z_treino = (dados.X["treino"][feats].to_numpy(float) - media) / escala
    z_teste = (dados.X["teste"][feats].to_numpy(float) - media) / escala

    valores, base = {}, {}
    for k in (FORTE, MODERADA):
        explainer = shap.LinearExplainer((coef[k], inter[k]), shap.maskers.Independent(z_treino, max_samples=len(z_treino)))
        sv = explainer(z_teste)
        fechado = coef[k] * (z_teste - z_treino.mean(axis=0))
        assert np.allclose(sv.values, fechado, atol=1e-8), "SHAP diverge da formula fechada do modelo linear"
        assert np.allclose(sv.values.sum(axis=1) + sv.base_values, z_teste @ coef[k] + inter[k], atol=1e-8), "aditividade"
        valores[k], base[k] = sv.values, float(np.ravel(sv.base_values)[0])

    proba = prever_proba(modelo, dados.X["teste"])
    return {"modelo": modelo, "dados": dados, "feats": feats, "valores": valores, "base": base, "proba": proba,
            "X": dados.X["teste"][feats].reset_index(drop=True), "y": dados.y["teste"].to_numpy(),
            "datas": dados.datas["teste"].reset_index(drop=True)}


def tabelas(r: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    feats, X = r["feats"], r["X"]
    linhas = []
    for j, f in enumerate(feats):
        sf, sm = r["valores"][FORTE][:, j], r["valores"][MODERADA][:, j]
        # direcao: correlacao entre o valor da feature e sua contribuicao para o escore de Forte
        corr = np.corrcoef(X[f].to_numpy(float), sf)[0, 1] if np.std(sf) > 0 and X[f].std() > 0 else 0.0
        linhas.append({"feature": f, "descricao": DESCRICOES[f][0], "unidade": DESCRICOES[f][1], "grupo": _grupo(f),
                       "shap_medio_abs_forte": np.abs(sf).mean(), "shap_medio_abs_moderada": np.abs(sm).mean(),
                       "direcao_forte": "valores altos aumentam o risco" if corr > 0 else "valores altos reduzem o risco",
                       "coeficiente_forte": r["modelo"]["coeficientes"][FORTE][j]})
    imp = pd.DataFrame(linhas).sort_values("shap_medio_abs_forte", ascending=False).reset_index(drop=True)
    imp.insert(0, "posicao", range(1, len(imp) + 1))
    grupos = []
    for g in GRUPOS:
        idx = [j for j, f in enumerate(feats) if _grupo(f) == g]
        grupos.append({"grupo": g, "n_features": len(idx),
                       "forte": np.abs(r["valores"][FORTE][:, idx].sum(axis=1)).mean(),
                       "moderada": np.abs(r["valores"][MODERADA][:, idx].sum(axis=1)).mean()})
    grp = pd.DataFrame(grupos)
    for c in ("forte", "moderada"):
        grp[f"{c}_pct"] = grp[c] / grp[c].sum() * 100
    return imp, grp.sort_values("forte", ascending=False).reset_index(drop=True)


def casos(r: dict) -> dict:
    """Tres horas reais de 2021: alerta correto, alarme falso e chuva forte perdida."""
    limiar = r["modelo"]["alertas"]["forte"]["limiar"]
    p, y = r["proba"][:, FORTE], r["y"]
    forte, alerta = y == FORTE, p >= limiar
    # Alarme falso tipico: a maioria dos alarmes falsos teve chuva, so que abaixo de 10 mm.
    falso_com_chuva = np.where(~forte & alerta & (y > 0))[0]
    escolha = {
        "alerta_correto": np.where(forte & alerta)[0][np.argmax(p[forte & alerta])],
        "alarme_falso": falso_com_chuva[np.argsort(p[falso_com_chuva])[len(falso_com_chuva) // 2]],
        "chuva_perdida": np.where(forte & ~alerta)[0][np.argmin(p[forte & ~alerta])],
    }
    return {k: {"i": int(i), "hora": r["datas"][i], "p_forte": float(p[i]), "classe_real": NOMES_CLASSES[int(y[i])],
                "limiar": limiar} for k, i in escolha.items()}


def figuras(r: dict, imp: pd.DataFrame, grp: pd.DataFrame, cs: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    nomes = [DESCRICOES[f][0] for f in r["feats"]]
    sv = r["valores"][FORTE]

    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    cores = ["#d6604d" if d.startswith("valores altos aumentam") else "#4393c3" for d in top["direcao_forte"]]
    ax.barh(top["descricao"], top["shap_medio_abs_forte"], color=cores)
    ax.set(title="Importância global para o risco de chuva forte (2021)", xlabel="Impacto médio no escore de chuva forte (|SHAP|)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#d6604d"), plt.Rectangle((0, 0), 1, 1, color="#4393c3")],
              labels=["valores altos aumentam o risco", "valores altos reduzem o risco"], loc="lower right", fontsize=8)
    fig.tight_layout()
    _salvar(fig, "importancia_global_forte")

    plt.figure()
    shap.summary_plot(sv, r["X"].to_numpy(float), feature_names=nomes, max_display=15, show=False, plot_size=(9, 6.5))
    fig = plt.gcf()
    fig.axes[0].set_xlabel("Contribuição para o escore de chuva forte (SHAP)")
    fig.axes[0].set_title("Efeito de cada variável no risco de chuva forte (2021)", fontsize=11)
    if len(fig.axes) > 1:
        fig.axes[1].set_ylabel("Valor da variável")
        fig.axes[1].set_yticklabels(["Baixo", "Alto"])
    _salvar(fig, "beeswarm_forte")

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(grp))
    ax.bar(x - 0.2, grp["forte_pct"], 0.4, label="Chuva forte", color="#b2182b")
    ax.bar(x + 0.2, grp["moderada_pct"], 0.4, label="Chuva moderada", color="#ef8a62")
    ax.set_xticks(x, grp["grupo"], rotation=15, ha="right")
    ax.set(title="Peso de cada grupo de variáveis na previsão (2021)", ylabel="% do impacto total")
    ax.legend()
    fig.tight_layout()
    _salvar(fig, "importancia_por_grupo")

    top4 = imp["feature"].head(4).tolist()
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    j_feats = {f: j for j, f in enumerate(r["feats"])}
    for ax, f in zip(axes, top4):
        j = j_feats[f]
        ax.scatter(r["X"][f], sv[:, j], s=3, alpha=0.3, color="#2166ac")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(xlabel=f"{DESCRICOES[f][0]} ({DESCRICOES[f][1]})", title=DESCRICOES[f][0])
    axes[0].set_ylabel("SHAP (escore de chuva forte)")
    fig.suptitle("Dependência: como o valor de cada variável muda sua contribuição", y=1.03)
    fig.tight_layout()
    _salvar(fig, "dependencia_top4")

    titulos = {"alerta_correto": "Chuva forte prevista corretamente", "alarme_falso": "Alarme falso",
               "chuva_perdida": "Chuva forte sem alerta"}
    for nome, c in cs.items():
        exp = shap.Explanation(values=sv[c["i"]], base_values=r["base"][FORTE], data=r["X"].iloc[c["i"]].to_numpy(float),
                               feature_names=nomes)
        plt.figure()
        shap.plots.waterfall(exp, max_display=10, show=False)
        fig = plt.gcf()
        fig.set_size_inches(9, 5.5)
        fig.axes[0].set_title(f"{titulos[nome]} — {c['hora']:%d/%m/%Y %Hh} (chance de chuva forte {c['p_forte'] * 100:.0f}%; "
                              f"limiar {c['limiar'] * 100:.0f}%; real: {c['classe_real']})", fontsize=9)
        traduz = lambda t: t.replace("other features", "outras variáveis").replace("other feature", "outra variável")  # noqa: E731
        fig.canvas.draw()
        for ax in fig.axes:
            ax.set_yticks(ax.get_yticks(), [traduz(t.get_text()) for t in ax.get_yticklabels()])
            for t in ax.texts:
                t.set_text(traduz(t.get_text()))
        _salvar(fig, f"local_{nome}")


def estatisticas(r: dict) -> dict:
    """Numeros usados nas interpretacoes (todos calculados em 2021)."""
    sv, X, y, p = r["valores"][FORTE], r["X"], r["y"], r["proba"][:, FORTE]
    forte, alerta = y == FORTE, p >= r["modelo"]["alertas"]["forte"]["limiar"]
    g = np.array([_grupo(f) for f in r["feats"]])

    def pesos(m):
        d = {G: np.abs(sv[m][:, g == G].sum(axis=1)).mean() for G in GRUPOS}
        t = sum(d.values())
        return {k: v / t * 100 for k, v in d.items()}

    falsos, perdidas = ~forte & alerta, forte & ~alerta
    hora = r["datas"].dt.hour
    return {
        "pesos_todas": pesos(np.ones(len(y), bool)), "pesos_forte": pesos(forte),
        "acertos_com_chuva_previa": (X.loc[forte & alerta, "chuva_3h"] > 0).mean() * 100,
        "falsos": int(falsos.sum()), "falsos_com_chuva": (y[falsos] > 0).mean() * 100,
        "falsos_fraca": int((y[falsos] == 1).sum()), "falsos_moderada": int((y[falsos] == 2).sum()),
        "perdidas": int(perdidas.sum()), "perdidas_sem_chuva_previa": (X.loc[perdidas, "chuva_3h"] == 0).mean() * 100,
        "forte_noite": forte[(hora >= 18) | (hora <= 5)].mean() * 100, "forte_tarde": forte[(hora >= 12) & (hora <= 17)].mean() * 100,
        "forte_chuvosa": forte[X["estacao_chuvosa"] == 1].mean() * 100, "forte_seca": forte[X["estacao_chuvosa"] == 0].mean() * 100,
    }


def relatorio(r: dict, imp: pd.DataFrame, grp: pd.DataFrame, cs: dict, st: dict) -> str:
    n = lambda v, c=1: f"{v:.{c}f}".replace(".", ",")  # noqa: E731
    top = "\n".join(f"| {l.posicao} | {l.descricao} (`{l.feature}`) | {l.grupo} | {n(l.shap_medio_abs_forte, 3)} | {l.direcao_forte} |"
                    for l in imp.head(TOP).itertuples())
    gt = "\n".join(f"| {l.grupo} | {l.n_features} | {n(l.forte_pct)}% | {n(st['pesos_forte'][l.grupo])}% | {n(l.moderada_pct)}% |"
                   for l in grp.itertuples())

    def caso(nome: str) -> str:
        c = cs[nome]
        j = np.argsort(-np.abs(r["valores"][FORTE][c["i"]]))[:4]
        itens = ", ".join(f"{DESCRICOES[r['feats'][t]][0].lower()} = {n(float(r['X'].iloc[c['i'], t]))}{'' if DESCRICOES[r['feats'][t]][1] == '—' else ' ' + DESCRICOES[r['feats'][t]][1]} "
                          f"({'+' if r['valores'][FORTE][c['i'], t] > 0 else '−'}{n(abs(r['valores'][FORTE][c['i'], t]), 2)})" for t in j)
        return (f"**{c['hora']:%d/%m/%Y, %Hh}** — probabilidade de chuva forte {n(c['p_forte'] * 100, 1)}% (limiar {n(c['limiar'] * 100, 0)}%); "
                f"chuva real nas 3 horas seguintes: {c['classe_real']}. Maiores contribuições: {itens}.")

    return f"""# Explicabilidade do modelo final (SHAP)

O modelo final é uma Logistic Regression que estima a chance de chuva moderada e de chuva forte nas próximas 3 horas (`../../modelo_final/`). Aqui usamos **SHAP** para mostrar **por que** ele chega a cada previsão: para cada hora, o SHAP divide o escore do modelo entre as variáveis, indicando quanto cada uma empurrou o risco para cima (+) ou para baixo (−) em relação a uma hora típica.

## Como foi feito

- Explicamos o **modelo congelado** usado pelo aplicativo (`modelo_chuva.json`), sem retreinar.
- Saída explicada: o escore do modelo para **chuva forte** (e, na comparação, para chuva moderada), em log-odds. Quanto maior o escore, maior a probabilidade.
- Referência: as horas de treino (2018–2019). Horas explicadas: as {len(r['y']):,} horas de 2021, o ano de teste.
- Para modelos lineares o SHAP é **exato** (`shap.LinearExplainer`): a contribuição de cada variável é o seu peso vezes a distância do seu valor até a média. O script confere essa conta e confere que a soma das contribuições reproduz o escore do modelo.
- Variáveis parecidas entre si (por exemplo, chuva nas últimas 1, 3 e 6 horas) dividem o crédito. Por isso também analisamos a importância por **grupo de variáveis**.

## Explicabilidade global

### Top 10 variáveis para o risco de chuva forte

| # | Variável | Grupo | Impacto médio (\\|SHAP\\|) | Efeito |
|---:|---|---|---:|---|
{top}

![Importância global](figuras/importancia_global_forte.png)

![Beeswarm](figuras/beeswarm_forte.png)

*Como ler o gráfico acima: cada ponto é uma hora de 2021. A posição horizontal mostra quanto a variável aumentou (direita) ou reduziu (esquerda) o risco de chuva forte naquela hora; a cor mostra se o valor da variável era alto (vermelho) ou baixo (azul).*

### Por grupo de variáveis

| Grupo | Variáveis | Chuva forte: todas as horas | Chuva forte: só horas com chuva forte | Chuva moderada: todas as horas |
|---|---:|---:|---:|---:|
{gt}

![Por grupo](figuras/importancia_por_grupo.png)

![Dependência](figuras/dependencia_top4.png)

*Como ler: cada ponto é uma hora; o eixo horizontal é o valor da variável e o vertical, a sua contribuição para o risco de chuva forte.*

## Explicabilidade local: três horas reais de 2021

1. **Chuva forte prevista corretamente.** {caso('alerta_correto')}

   ![Alerta correto](figuras/local_alerta_correto.png)

2. **Alarme falso típico.** {caso('alarme_falso')}

   ![Alarme falso](figuras/local_alarme_falso.png)

3. **Chuva forte sem alerta.** {caso('chuva_perdida')}

   ![Chuva perdida](figuras/local_chuva_perdida.png)

*Como ler (gráfico em cascata): começa no escore de uma hora típica (embaixo) e cada barra soma a contribuição de uma variável até chegar ao escore daquela hora (em cima). Vermelho aumenta o risco; azul diminui.*

## Interpretações

1. **Ar saturado de vapor é a condição de base.** Ponto de orvalho alto, umidade alta e pouca diferença entre temperatura e ponto de orvalho são as variáveis de maior impacto médio; juntas, as variáveis de umidade respondem por {n(st['pesos_todas']['Umidade e saturação'], 0)}% do impacto. Quanto mais seco o ar, menor o risco estimado, mesmo nas outras condições iguais.
2. **Durante um temporal, a chuva recente é o que decide.** Na média de todas as horas a chuva recente pesa só {n(st['pesos_todas']['Chuva recente'], 0)}%, porque na maior parte do tempo não está chovendo. Nas horas que antecedem chuva forte, ela passa a ser o grupo mais importante ({n(st['pesos_forte']['Chuva recente'], 0)}%). {n(st['acertos_com_chuva_previa'], 0)}% das chuvas fortes detectadas já tinham chuva nas 3 horas anteriores.
3. **A época do ano e a hora do dia modulam o risco.** Na quadra chuvosa (abril a julho), {n(st['forte_chuvosa'], 1)}% das horas são seguidas de chuva forte, contra {n(st['forte_seca'], 1)}% no resto do ano, e o modelo aprendeu esse efeito. À noite e de madrugada a proporção é {n(st['forte_noite'], 1)}%, contra {n(st['forte_tarde'], 1)}% à tarde, o que aparece no peso da hora do dia.
4. **Mudanças recentes de temperatura e pressão trazem sinal.** Esfriamento na última hora, típico quando a chuva começa, aumenta o risco. As variações de pressão também têm peso, mas a pressão oscila naturalmente ao longo do dia e esse ciclo se mistura ao sinal de tempo instável. Como essas variáveis andam juntas, o efeito deve ser lido em conjunto, pelo grupo, e não variável por variável.
5. **Boa parte dos alarmes falsos são \"quase acertos\".** Dos {st['falsos']:,} alarmes falsos de 2021 (contados hora a hora), {n(st['falsos_com_chuva'], 0)}% foram horas em que choveu, mas menos de 10 mm em 3 horas ({st['falsos_fraca']} com chuva fraca e {st['falsos_moderada']} com chuva moderada). O alarme reflete uma situação realmente chuvosa.
6. **O ponto fraco são as chuvas que começam de repente.** Das {st['perdidas']} horas de chuva forte que passaram sem alerta, {n(st['perdidas_sem_chuva_previa'], 0)}% não tinham chuva nas 3 horas anteriores. Sem chuva em andamento, a estação só vê ar úmido, sinal fraco demais para disparar o alerta. Antecipar o início de um temporal exigiria dados de radar ou satélite.

## Arquivos

- `importancia_features.csv`: as 33 variáveis com impacto médio (chuva forte e moderada), direção e coeficiente.
- `importancia_grupos.csv`: impacto por grupo de variáveis.
- `shap_forte_teste.csv`: valores SHAP de cada hora de 2021 para chuva forte.
- `figuras/`: PNG (300 dpi) e PDF.

Para reproduzir, na raiz do repositório: `python ml/classification/shap_modelo_final.py`.
""".replace(f"{len(r['y']):,}", f"{len(r['y']):,}".replace(",", ".")).replace(f"{st['falsos']:,}", f"{st['falsos']:,}".replace(",", "."))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r = calcular()
    imp, grp = tabelas(r)
    cs = casos(r)
    st = estatisticas(r)
    (OUT_DIR / "relatorio_shap.md").write_text(relatorio(r, imp, grp, cs, st), encoding="utf-8")
    imp.to_csv(OUT_DIR / "importancia_features.csv", index=False, float_format="%.6f")
    grp.to_csv(OUT_DIR / "importancia_grupos.csv", index=False, float_format="%.4f")
    pd.DataFrame(r["valores"][FORTE], columns=r["feats"]).assign(datetime_local=r["datas"].astype(str)).to_csv(
        OUT_DIR / "shap_forte_teste.csv", index=False, float_format="%.5f")
    figuras(r, imp, grp, cs)
    print(imp[["posicao", "feature", "shap_medio_abs_forte", "shap_medio_abs_moderada", "direcao_forte", "coeficiente_forte"]]
          .head(15).round(4).to_string(index=False))
    print(grp.round(2).to_string(index=False))
    for k, c in cs.items():
        j = np.argsort(-np.abs(r["valores"][FORTE][c["i"]]))[:5]
        print(k, c["hora"], round(c["p_forte"], 3), c["classe_real"],
              [(r["feats"][t], round(float(r["X"].iloc[c["i"], t]), 2), round(float(r["valores"][FORTE][c["i"], t]), 2)) for t in j])


if __name__ == "__main__":
    main()
