"""Tabelas e figuras do artigo, geradas a partir dos dados e resultados versionados.

Lê a base do INMET e os CSVs produzidos pelos experimentos (clusterização,
classificação, limiar, modelo final e SHAP) e grava em `docs/artigo/`:

- `tabelas/*.csv`: cada tabela exatamente como aparece no artigo;
- `figuras/*.png`: figuras novas da análise exploratória, da comparação dos
  modelos e da análise estratificada do alerta.

Nenhum modelo é treinado aqui. Uso, na raiz do repositório:

    python ml/artigo_figuras_tabelas.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ML_DIR = Path(__file__).resolve().parent
RAIZ = ML_DIR.parent
for p in (ML_DIR, ML_DIR / "classification"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from preprocessing import carregar_dados  # noqa: E402
from prever import carregar_modelo, prever_proba  # noqa: E402

SAIDA = RAIZ / "docs" / "artigo"
FIG, TAB = SAIDA / "figuras", SAIDA / "tabelas"
CLS = ML_DIR / "classification" / "results"
REP = RAIZ / "reports"

CLASSES = ["Sem chuva", "Fraca", "Moderada", "Forte"]
MESES = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
PERIODOS = [("Madrugada (0h–5h)", range(0, 6)), ("Manhã (6h–11h)", range(6, 12)),
            ("Tarde (12h–17h)", range(12, 18)), ("Noite (18h–23h)", range(18, 24))]
AZUL, LARANJA, CINZA = "#2b6cb0", "#dd6b20", "#718096"

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def br(v: float, casas: int = 2) -> str:
    """Número no formato brasileiro (1.234,56)."""
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(v: float, casas: int = 1) -> str:
    return br(100 * v, casas) + "%"


def virgula(*eixos, eixo: str = "y") -> None:
    """Marcas numéricas com vírgula decimal."""
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    for ax in eixos:
        getattr(ax, f"{eixo}axis").set_major_formatter(fmt)


def salvar_tabela(df: pd.DataFrame, nome: str) -> None:
    df.to_csv(TAB / f"{nome}.csv", index=False, encoding="utf-8")


def salvar_figura(fig: plt.Figure, nome: str) -> None:
    fig.savefig(FIG / f"{nome}.png", facecolor="white")
    plt.close(fig)


def nomes_features() -> dict[str, str]:
    imp = pd.read_csv(CLS / "shap" / "importancia_features.csv")
    curtos = {"orvalho_depressao": "Temperatura − ponto de orvalho"}
    return {f: curtos.get(f, d) for f, d in zip(imp["feature"], imp["descricao"])}


# --------------------------------------------------------------------------- EDA

def base_eda() -> pd.DataFrame:
    dados = carregar_dados()
    partes = []
    for nome in dados.X:
        df = dados.X[nome].copy()
        df["classe"] = dados.y[nome].to_numpy()
        df["data"] = pd.to_datetime(dados.datas[nome]).to_numpy()
        df["particao"] = nome
        partes.append(df)
    base = pd.concat(partes, ignore_index=True)
    alvos = pd.read_csv(RAIZ / "dados" / "df_recife_alvos.csv", usecols=["datetime_local", "acum_fut_3h", "precip_mm"])
    alvos["data"] = pd.to_datetime(alvos["datetime_local"])
    base = base.merge(alvos[["data", "acum_fut_3h", "precip_mm"]], on="data", how="left")
    assert base["acum_fut_3h"].notna().all()
    base["mes"] = base["data"].dt.month
    base["hora"] = base["data"].dt.hour
    base["ano"] = base["data"].dt.year
    return base


def tabela_estatisticas() -> pd.DataFrame:
    bruto = pd.read_csv(RAIZ / "dados" / "df_recife_datetime.csv")
    colunas = {
        "PRECIPITAÇÃO TOTAL, HORÁRIO (mm)": "Precipitação horária (mm)",
        "TEMPERATURA DO AR - BULBO SECO, HORARIA (°C)": "Temperatura do ar (°C)",
        "TEMPERATURA DO PONTO DE ORVALHO (°C)": "Ponto de orvalho (°C)",
        "UMIDADE RELATIVA DO AR, HORARIA (%)": "Umidade relativa (%)",
        "PRESSAO ATMOSFERICA AO NIVEL DA ESTACAO, HORARIA (mB)": "Pressão atmosférica (mB)",
        "VENTO, VELOCIDADE HORARIA (m/s)": "Velocidade do vento (m/s)",
        "VENTO, RAJADA MAXIMA (m/s)": "Rajada máxima (m/s)",
    }
    linhas = []
    for col, rotulo in colunas.items():
        s = pd.to_numeric(bruto[col], errors="coerce")
        linhas.append({"Variável": rotulo, "Média": br(s.mean()), "Desvio-padrão": br(s.std()),
                       "Mediana": br(s.median()), "Mínimo": br(s.min()), "Máximo": br(s.max()),
                       "Ausentes": pct(s.isna().mean())})
    return pd.DataFrame(linhas)


def tabela_particoes(base: pd.DataFrame) -> pd.DataFrame:
    rotulos = {"treino": "Treino (2018–2019)", "validacao": "Validação (2020)", "teste": "Teste (2021)"}
    linhas = []
    for nome, rot in rotulos.items():
        parte = base[base["particao"] == nome]
        cont = parte["classe"].value_counts().reindex(range(4), fill_value=0)
        linha = {"Partição": rot, "Horas": br(len(parte), 0).replace(",00", "")}
        for c, n in cont.items():
            linha[CLASSES[c]] = f"{br(n, 0)} ({pct(n / len(parte))})"
        linhas.append(linha)
    total = base["classe"].value_counts().reindex(range(4), fill_value=0)
    linha = {"Partição": "Total", "Horas": br(len(base), 0)}
    for c, n in total.items():
        linha[CLASSES[c]] = f"{br(n, 0)} ({pct(n / len(base))})"
    linhas.append(linha)
    return pd.DataFrame(linhas)


def periodo(hora: pd.Series) -> pd.Series:
    out = pd.Series(index=hora.index, dtype=object)
    for nome, horas in PERIODOS:
        out[hora.isin(list(horas))] = nome
    return out


def tabela_estratificada_eda(base: pd.DataFrame) -> pd.DataFrame:
    b = base.assign(epoca=np.where(base["mes"].between(4, 7), "Abr–Jul", "Demais meses"), periodo=periodo(base["hora"]),
                    forte=base["classe"] == 3)
    linhas = []
    for nome, _ in PERIODOS:
        linha = {"Período do dia": nome}
        for epoca in ("Abr–Jul", "Demais meses"):
            parte = b[(b["periodo"] == nome) & (b["epoca"] == epoca)]
            linha[f"{epoca}: horas"] = br(len(parte), 0)
            linha[f"{epoca}: seguidas de chuva forte"] = pct(parte["forte"].mean(), 2)
        linhas.append(linha)
    linha = {"Período do dia": "Todos"}
    for epoca in ("Abr–Jul", "Demais meses"):
        parte = b[b["epoca"] == epoca]
        linha[f"{epoca}: horas"] = br(len(parte), 0)
        linha[f"{epoca}: seguidas de chuva forte"] = pct(parte["forte"].mean(), 2)
    linhas.append(linha)
    return pd.DataFrame(linhas)


def figura_sazonalidade(base: pd.DataFrame) -> None:
    mensal = base.groupby(["ano", "mes"])["precip_mm"].sum().reset_index()
    completos = base.groupby(["ano", "mes"]).size().reset_index(name="n")
    mensal = mensal.merge(completos, on=["ano", "mes"])
    mensal = mensal[mensal["n"] >= 0.8 * 24 * 28]  # meses com pelo menos ~80% das horas
    media = mensal.groupby("mes")["precip_mm"].mean().reindex(range(1, 13))
    forte = base.groupby("mes")["classe"].apply(lambda s: (s == 3).mean() * 100).reindex(range(1, 13))
    moderada = base.groupby("mes")["classe"].apply(lambda s: (s == 2).mean() * 100).reindex(range(1, 13))

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    cores = [LARANJA if 4 <= m <= 7 else AZUL for m in range(1, 13)]
    a.bar(MESES, media.to_numpy(), color=cores)
    a.set_title("(a) Chuva média por mês")
    a.set_ylabel("mm por mês")
    x = np.arange(12)
    b.bar(x - 0.2, moderada.to_numpy(), width=0.4, color=AZUL, label="Moderada (2,5 a 10 mm)")
    b.bar(x + 0.2, forte.to_numpy(), width=0.4, color=LARANJA, label="Forte (≥ 10 mm)")
    b.set_xticks(x, MESES)
    b.set_title("(b) Horas seguidas de chuva moderada ou forte", fontsize=10)
    b.set_ylim(0, moderada.max() * 1.3)
    b.set_ylabel("% das horas do mês")
    b.legend(frameon=False, ncols=2, loc="upper center")
    virgula(a, b)
    for ax in (a, b):
        ax.tick_params(axis="x", labelsize=9)
    salvar_figura(fig, "eda_sazonalidade")


def figura_ciclo_diario(base: pd.DataFrame) -> None:
    b = base.assign(chove=base["precip_mm"] >= 0.2, chuvosa=base["mes"].between(4, 7))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for chuvosa, cor, rot in ((True, LARANJA, "Abril a julho"), (False, AZUL, "Demais meses")):
        serie = b[b["chuvosa"] == chuvosa].groupby("hora")["chove"].mean() * 100
        ax.plot(serie.index, serie.to_numpy(), marker="o", ms=3, color=cor, label=rot)
    ax.set_xticks(range(0, 24, 2), [f"{h}h" for h in range(0, 24, 2)])
    ax.set_xlabel("Hora local")
    ax.set_ylabel("% das horas com chuva (≥ 0,2 mm)")
    virgula(ax)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    salvar_figura(fig, "eda_ciclo_diario")


def figura_correlacao(base: pd.DataFrame, nomes: dict[str, str]) -> pd.DataFrame:
    feats = [c for c in nomes if c in base.columns]
    corr = base[feats].corrwith(base["acum_fut_3h"], method="spearman").dropna()
    top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh([nomes[f] for f in top.index], top.to_numpy(), color=[LARANJA if v > 0 else AZUL for v in top])
    ax.axvline(0, color=CINZA, lw=0.8)
    ax.set_xlabel("Correlação de Spearman com a chuva das próximas 3 horas")
    for i, v in enumerate(top.to_numpy()):
        ax.text(v + (0.01 if v >= 0 else -0.01), i, br(v), va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.set_xlim(min(-0.1, top.min() - 0.12), top.max() + 0.12)
    virgula(ax, eixo="x")
    salvar_figura(fig, "eda_correlacao")
    return top[::-1].rename("spearman").reset_index().rename(columns={"index": "feature"})


def figura_antes_chuva_forte(base: pd.DataFrame) -> pd.DataFrame:
    paineis = [("umid_pct", "Umidade relativa (%)"), ("orvalho_depressao", "Temperatura − ponto de orvalho (°C)"),
               ("pressao_delta_3h", "Variação da pressão em 3 h (mB)"), ("chuva_3h", "Chuva nas últimas 3 h (mm)")]
    forte = base["classe"] == 3
    fig, eixos = plt.subplots(1, 4, figsize=(10, 3.4))
    linhas = []
    for ax, (col, rot) in zip(eixos, paineis):
        grupos = [base.loc[~forte, col], base.loc[forte, col]]
        bp = ax.boxplot(grupos, widths=0.55, showfliers=False, patch_artist=True, medianprops={"color": "black"})
        for patch, cor in zip(bp["boxes"], (AZUL, LARANJA)):
            patch.set_facecolor(cor)
            patch.set_alpha(0.75)
        ax.set_xticks([1, 2], ["Demais\nhoras", "Antes de\nchuva forte"])
        ax.set_title(rot, fontsize=9)
        virgula(ax)
        linhas.append({"Variável": rot, "Mediana nas demais horas": br(grupos[0].median()),
                       "Mediana antes de chuva forte": br(grupos[1].median())})
    fig.tight_layout()
    salvar_figura(fig, "eda_antes_chuva_forte")
    return pd.DataFrame(linhas)


# ----------------------------------------------------------------- clusterização

def tabela_comparacao_clustering() -> pd.DataFrame:
    t = pd.read_csv(REP / "comparacao_clustering" / "tabela_comparativa.csv")
    return pd.DataFrame({
        "Algoritmo": t["algoritmo"], "Parâmetros": t["parametros"], "Grupos": t["n_clusters"],
        "Horas sem grupo (ruído)": t["ruido_pct"].map(lambda v: br(v, 1) + "%"),
        "Silhouette": t["silhouette_nao_ruido"].map(lambda v: br(v, 3)),
        "Davies–Bouldin": t["davies_bouldin_nao_ruido"].map(lambda v: br(v, 2)),
        "Chuva nos 2 grupos mais chuvosos": t["chuva_2_grupos_mais_chuvosos_pct"].map(lambda v: br(v, 0) + "%"),
        "ARI com o K-Means": t["ari_vs_kmeans"].map(lambda v: br(v, 2)),
    })


def tabela_perfis_kmeans() -> pd.DataFrame:
    perf = pd.read_csv(REP / "kmeans_recife" / "perfis_clusters.csv")
    grupos = pd.read_csv(REP / "comparacao_clustering" / "perfis_grupos.csv")
    grupos = grupos[grupos["algoritmo"] == "K-Means"].reset_index(drop=True)
    linhas = []
    for c in sorted(perf["cluster"].unique()):
        p = perf[perf["cluster"] == c].set_index("coluna")
        g = grupos[grupos["cluster"] == f"C{c}"].iloc[0]
        ms = lambda col, casas=1: f"{br(p.loc[col, 'media'], casas)} ± {br(p.loc[col, 'desvio_padrao'], casas)}"  # noqa: E731
        linhas.append({"Grupo": f"{c} — {p['regime'].iloc[0]}", "Horas": f"{br(g['participacao_pct'], 1)}%",
                       "Temperatura (°C)": ms("temp_c"), "Ponto de orvalho (°C)": ms("temp_orvalho_c"),
                       "Umidade (%)": ms("umid_pct", 0), "Pressão (mB)": ms("pressao_mb"),
                       "Horas com chuva": f"{br(g['horas_com_chuva_pct'], 1)}%",
                       "Parte de toda a chuva": f"{br(g['parcela_da_chuva_total_pct'], 0)}%"})
    return pd.DataFrame(linhas)


# ------------------------------------------------------------------ classificação

def _metricas(modelo: str) -> pd.DataFrame:
    arq = modelo.lower().replace(" ", "_")
    return pd.read_csv(CLS / "metrics" / f"{arq}_metricas.csv").set_index("particao")


def tabela_overfitting(comp: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for _, r in comp.iterrows():
        m = _metricas(r["modelo"])
        linhas.append({"Modelo": r["modelo"],
                       "Acurácia treino": br(m.loc["treino", "accuracy"], 3), "F1 macro treino": br(m.loc["treino", "f1_macro"], 3),
                       "Acurácia validação": br(m.loc["validacao", "accuracy"], 3), "F1 macro validação": br(m.loc["validacao", "f1_macro"], 3),
                       "Acurácia teste": br(m.loc["teste", "accuracy"], 3), "F1 macro teste": br(m.loc["teste", "f1_macro"], 3),
                       "Diferença F1 treino − validação": br(m.loc["treino", "f1_macro"] - m.loc["validacao", "f1_macro"], 3)})
    return pd.DataFrame(linhas)


def tabela_teste_por_classe(comp: pd.DataFrame) -> pd.DataFrame:
    chaves = ["sem_chuva", "fraca", "moderada", "forte"]
    linhas = []
    for _, r in comp.iterrows():
        t = _metricas(r["modelo"]).loc["teste"]
        sup = np.array([t[f"suporte_{k}"] for k in chaves])
        for met, rot in (("precision", "Precisão"), ("recall", "Recall"), ("f1", "F1")):
            vals = np.array([t[f"{met}_{k}"] for k in chaves])
            linhas.append({"Modelo": r["modelo"] if met == "precision" else "", "Métrica": rot, **{c: br(v, 3) for c, v in zip(CLASSES, vals)},
                           "Média": br(vals.mean(), 3), "Média ponderada": br((vals * sup).sum() / sup.sum(), 3)})
        linhas.append({"Modelo": "", "Métrica": "Acurácia", **{c: "" for c in CLASSES},
                       "Média": br(t["accuracy"], 3), "Média ponderada": ""})
    sup = _metricas(comp["modelo"].iloc[0]).loc["teste"]
    linhas.append({"Modelo": "Suporte (horas)", "Métrica": "", **{c: br(sup[f"suporte_{k}"], 0) for c, k in zip(CLASSES, chaves)},
                   "Média": br(sum(sup[f"suporte_{k}"] for k in chaves), 0), "Média ponderada": ""})
    return pd.DataFrame(linhas)


def tabela_balanceamento() -> pd.DataFrame:
    b = pd.concat([pd.read_csv(CLS / "metrics" / f"balanceamento_{g}.csv") for g in ("ensembles", "boosting")], ignore_index=True)
    return pd.DataFrame({
        "Modelo": b["modelo"], "Estratégia": b["estrategia"].str.replace("(so treino)", "(só no treino)", regex=False),
        "F1 macro": b["f1_macro_validacao"].map(lambda v: br(v, 3)),
        "Recall Moderada": b["recall_moderada_validacao"].map(lambda v: br(v, 3)),
        "Recall Forte": b["recall_forte_validacao"].map(lambda v: br(v, 3)),
        "Precisão Forte": b["precision_forte_validacao"].map(lambda v: br(v, 3)),
        "Diferença F1 treino − validação": b.get("gap_f1_treino_validacao", pd.Series(np.nan, index=b.index))
        .map(lambda v: "—" if pd.isna(v) else br(v, 3)),
    })


def figura_comparativo(comp: pd.DataFrame) -> None:
    c = comp.iloc[::-1]
    y = np.arange(len(c))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (v, t), titulo in ((a, ("f1_macro_validacao", "f1_macro_teste"), "(a) F1 macro"),
                               (b, ("recall_forte_validacao", "recall_forte_teste"), "(b) Recall da classe Forte")):
        ax.barh(y + 0.2, c[v], height=0.4, color=AZUL, label="Validação (2020)")
        ax.barh(y - 0.2, c[t], height=0.4, color=LARANJA, label="Teste (2021)")
        ax.set_title(titulo)
        ax.set_xlim(0, 1)
        ax.grid(axis="x", alpha=0.3)
        virgula(ax, eixo="x")
    a.set_yticks(y, c["modelo"])
    fig.legend(*a.get_legend_handles_labels(), frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    salvar_figura(fig, "comparativo_modelos_artigo")


def tabela_limiar() -> pd.DataFrame:
    r = pd.read_csv(CLS / "limiar_forte" / "resultados_limiar.csv")
    r = r[r["alerta"].str.startswith("Forte")].copy()
    r = r.sort_values("avisos_falsos_por_semana_teste")
    out = pd.DataFrame({
        "Modelo": r["modelo"], "Limiar (validação)": r["limiar"].map(lambda v: "—" if pd.isna(v) else br(v, 2)),
        "PR-AUC teste": r["pr_auc_teste"].map(lambda v: "—" if pd.isna(v) else br(v, 3)),
        "Recall teste": r["recall_teste"].map(lambda v: pct(v, 0)),
        "Precisão teste": r["precision_teste"].map(lambda v: pct(v, 1)),
        "Avisos falsos por semana": r["avisos_falsos_por_semana_teste"].map(lambda v: br(v, 1)),
        "Chuvas fortes perdidas": r.apply(lambda x: f"{int(x['eventos_perdidos_teste'])} de {int(x['eventos_teste'])}", axis=1),
    })
    return out


def tabela_modelo_final() -> pd.DataFrame:
    m = pd.read_csv(ML_DIR / "classification" / "modelo_final" / "metricas_consolidadas.csv")
    rot = {"treino": "Treino", "validacao": "Validação", "teste": "Teste"}
    return pd.DataFrame({
        "Partição": m["particao"].map(rot) + " (" + m["anos"].astype(str) + ")",
        "Forte: recall": m["forte_recall"].map(lambda v: pct(v, 0)),
        "Forte: precisão": m["forte_precisao"].map(lambda v: pct(v, 1)),
        "Forte: PR-AUC": m["forte_pr_auc"].map(lambda v: br(v, 3)),
        "Forte: avisos falsos/semana": m["forte_avisos_falsos_semana"].map(lambda v: br(v, 1)),
        "Moderada ou forte: recall": m["moderada_ou_forte_recall"].map(lambda v: pct(v, 0)),
        "Moderada ou forte: precisão": m["moderada_ou_forte_precisao"].map(lambda v: pct(v, 1)),
        "Moderada ou forte: avisos falsos/semana": m["moderada_ou_forte_avisos_falsos_semana"].map(lambda v: br(v, 1)),
    })


def tabela_shap_top10() -> pd.DataFrame:
    imp = pd.read_csv(CLS / "shap" / "importancia_features.csv").head(10)
    return pd.DataFrame({"Posição": imp["posicao"].map(lambda v: f"{v}º"), "Variável": imp["descricao"],
                         "Grupo": imp["grupo"], "|SHAP| médio (Forte)": imp["shap_medio_abs_forte"].map(lambda v: br(v, 3)),
                         "Efeito": imp["direcao_forte"]})


def figura_shap_grupos(y_teste: np.ndarray) -> pd.DataFrame:
    """Peso de cada grupo de variáveis no escore de chuva forte: todas as horas de 2021 x horas seguidas de chuva forte."""
    sv = pd.read_csv(CLS / "shap" / "shap_forte_teste.csv")
    imp = pd.read_csv(CLS / "shap" / "importancia_features.csv")
    grupo = dict(zip(imp["feature"], imp["grupo"]))
    # mesma conta de shap_modelo_final.estatisticas: |soma do SHAP do grupo| por hora, na média
    por_grupo = sv[list(grupo)].T.groupby(grupo).sum().T.abs()
    assert len(por_grupo) == len(y_teste)
    linhas = {}
    for rot, mask in (("Todas as horas de 2021", np.ones(len(por_grupo), bool)), ("Horas seguidas de chuva forte", y_teste == 3)):
        g = por_grupo[mask].mean()
        linhas[rot] = 100 * g / g.sum()
    t = pd.DataFrame(linhas).sort_values("Todas as horas de 2021")
    assert abs(t.loc["Chuva recente", "Horas seguidas de chuva forte"] - 46.2) < 0.1
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(len(t))
    ax.barh(y + 0.2, t.iloc[:, 0], height=0.4, color=AZUL, label=t.columns[0])
    ax.barh(y - 0.2, t.iloc[:, 1], height=0.4, color=LARANJA, label=t.columns[1])
    for i, (a, b) in enumerate(t.to_numpy()):
        ax.text(a + 0.8, i + 0.2, br(a, 0) + "%", va="center", fontsize=8)
        ax.text(b + 0.8, i - 0.2, br(b, 0) + "%", va="center", fontsize=8)
    ax.set_yticks(y, t.index)
    ax.set_xlabel("% do impacto total no escore de chuva forte (|SHAP| médio)")
    ax.set_xlim(0, 60)
    ax.legend(frameon=False, loc="lower right")
    salvar_figura(fig, "shap_grupos_artigo")
    return t.iloc[::-1].reset_index().rename(columns={"index": "Grupo"}).round(1)


def tabela_estratificada_alerta() -> pd.DataFrame:
    """Desempenho do alerta de chuva forte do modelo final em 2021, por época do ano e período do dia."""
    modelo = carregar_modelo()
    dados = carregar_dados()
    X, y = dados.X["teste"], dados.y["teste"].to_numpy()
    datas = pd.to_datetime(dados.datas["teste"]).reset_index(drop=True)
    a = modelo["alertas"]["forte"]
    alerta = prever_proba(modelo, X)[:, a["classes"]].sum(axis=1) >= a["limiar"]
    forte = y == 3
    df = pd.DataFrame({"alerta": alerta, "forte": forte, "mes": datas.dt.month, "hora": datas.dt.hour})
    df["epoca"] = np.where(df["mes"].between(4, 7), "Abril a julho", "Demais meses")
    df["periodo"] = periodo(df["hora"])
    linhas = []
    grupos = [("Época do ano", "epoca", ["Abril a julho", "Demais meses"]),
              ("Período do dia", "periodo", [p for p, _ in PERIODOS])]
    for titulo, col, valores in grupos:
        for v in valores:
            parte = df[df[col] == v]
            tp = int((parte["alerta"] & parte["forte"]).sum())
            pos, al = int(parte["forte"].sum()), int(parte["alerta"].sum())
            linhas.append({"Recorte": titulo, "Grupo": v, "Horas": br(len(parte), 0), "Horas de chuva forte": pos,
                           "Recall": pct(tp / pos, 0) if pos else "—", "Precisão": pct(tp / al, 1) if al else "—",
                           "Horas em alerta": pct(al / len(parte), 0)})
    tp = int((df["alerta"] & df["forte"]).sum())
    linhas.append({"Recorte": "Total", "Grupo": "2021", "Horas": br(len(df), 0), "Horas de chuva forte": int(df["forte"].sum()),
                   "Recall": pct(tp / df["forte"].sum(), 0), "Precisão": pct(tp / df["alerta"].sum(), 1),
                   "Horas em alerta": pct(df["alerta"].mean(), 0)})
    total = pd.DataFrame(linhas)
    assert total.iloc[-1]["Recall"] == "82%", "o recall total deve bater com metricas_consolidadas.csv"
    return total


def figura_arquitetura() -> None:
    """Diagrama da arquitetura do sistema (Figura 5). Variáveis e limiares vêm do modelo congelado."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    modelo = carregar_modelo()
    n_vars = len(modelo["features"])
    lim_forte = br(modelo["alertas"]["forte"]["limiar"])
    lim_mod = br(modelo["alertas"]["moderada_ou_forte"]["limiar"])

    caixas = {  # nome: (x, y, largura, altura, cor da borda, fundo, título, linhas)
        "inmet": (0.005, 0.54, 0.205, 0.40, "#0369a1", "#f0f9ff", "Estação INMET A301",
                  ["Recife, dados horários", "2018–2019: treino", "2020: validação", "2021: teste",
                   "Leitura atual coletada a cada hora"]),
        "modelo": (0.245, 0.54, 0.235, 0.40, "#0369a1", "#f0f9ff", "Modelo de chuva (Python)",
                   [f"{n_vars} variáveis da estação", "Regressão Logística multinomial", "4 classes de chuva em 3 h",
                    f"Alerta forte: P ≥ {lim_forte}", f"Moderada ou forte: P ≥ {lim_mod}", "JSON congelado com hash"]),
        "api": (0.515, 0.54, 0.175, 0.40, "#0369a1", "#f0f9ff", "API (FastAPI)",
                ["/prever/atual", "/prever/simular", "Confere o hash do", "modelo ao iniciar"]),
        "fontes": (0.005, 0.04, 0.205, 0.42, "#0f766e", "#f0fdfa", "Fontes sobre bairros",
                   ["Notícias: Google News,", "GDELT e Bing", "Alertas do INMET", "Defesa Civil de Pernambuco",
                    "OpenStreetMap (Nominatim)", "Open-Meteo Elevation"]),
        "bairros": (0.245, 0.04, 0.235, 0.42, "#0f766e", "#f0fdfa", "Pipeline de bairros",
                    ["Acha os 94 bairros oficiais no texto", "Ocorrências e altitude por bairro", "Score de risco de 0 a 100",
                     "(60% ocorrências, 40% baixa altitude)", "Nível baixo, médio ou alto"]),
        "firebase": (0.515, 0.04, 0.175, 0.42, "#c2410c", "#fff7ed", "Firebase",
                     ["Authentication:", "cadastro e login", "Firestore:", "/previsoes/atual", "/scores (94 bairros)",
                      "/users (bairro e favoritos)"]),
        "app": (0.735, 0.04, 0.26, 0.90, "#1e3a8a", "#eff6ff", "App AlertaChuva Recife",
                ["React Native 0.88 · Expo SDK 58", "TypeScript · Zustand", "",
                 "Início: chance de chuva em 3 h", "e de alagamento no bairro", "",
                 "Seletor dos 94 bairros com GPS", "Até 3 bairros favoritos", "",
                 "Alertas: avisos de chuva forte", "e de risco de alagamento", "Simulador de cenários",
                 "Notificações locais"]),
    }
    fig = plt.figure(figsize=(12, 5.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for x, y, w, h, borda, fundo, titulo, linhas in caixas.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.015",
                                    linewidth=1.6, edgecolor=borda, facecolor=fundo))
        ax.text(x + w / 2, y + h - 0.045, titulo, ha="center", va="top", fontsize=11, fontweight="bold", color=borda)
        ax.plot([x + 0.02, x + w - 0.02], [y + h - 0.105] * 2, color=borda, linewidth=0.8, alpha=0.5)
        for i, linha in enumerate(linhas):
            ax.text(x + w / 2, y + h - 0.135 - i * 0.044, linha, ha="center", va="top", fontsize=9, color="#1e293b")

    def seta(a, b, rotulo="", tracejada=False, deslocar=(0, 0.025)):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, linewidth=1.4,
                                     color="#334155", linestyle="--" if tracejada else "-",
                                     connectionstyle="arc3,rad=0" if not tracejada else "arc3,rad=-0.12"))
        if rotulo:
            ax.text((a[0] + b[0]) / 2 + deslocar[0], (a[1] + b[1]) / 2 + deslocar[1], rotulo, ha="center",
                    fontsize=8.5, color="#334155", fontweight="bold")

    seta((0.212, 0.74), (0.243, 0.74))
    seta((0.482, 0.74), (0.513, 0.74))
    seta((0.212, 0.25), (0.243, 0.25))
    seta((0.482, 0.25), (0.513, 0.25), "sync")
    seta((0.6025, 0.535), (0.6025, 0.465), "sync", deslocar=(0.03, -0.01))
    seta((0.692, 0.25), (0.733, 0.25), "leitura")
    seta((0.692, 0.80), (0.733, 0.80), "web", tracejada=True)
    salvar_figura(fig, "arquitetura_sistema")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    figura_arquitetura()
    nomes = nomes_features()
    base = base_eda()

    salvar_tabela(tabela_estatisticas(), "t01_estatisticas_descritivas")
    salvar_tabela(tabela_particoes(base), "t02_classes_por_particao")
    salvar_tabela(tabela_estratificada_eda(base), "t03_chuva_forte_por_epoca_e_periodo")
    figura_sazonalidade(base)
    figura_ciclo_diario(base)
    salvar_tabela(figura_correlacao(base, nomes), "apoio_correlacao_spearman")
    salvar_tabela(figura_antes_chuva_forte(base), "apoio_medianas_antes_chuva_forte")

    salvar_tabela(tabela_comparacao_clustering(), "t04_comparacao_clustering")
    salvar_tabela(tabela_perfis_kmeans(), "t05_perfis_kmeans")

    comp = pd.read_csv(CLS / "metrics" / "comparativo_modelos.csv")
    salvar_tabela(tabela_overfitting(comp), "t06_treino_validacao_teste")
    salvar_tabela(tabela_teste_por_classe(comp), "t07_teste_por_classe")
    salvar_tabela(tabela_balanceamento(), "t08_balanceamento")
    figura_comparativo(comp)
    salvar_tabela(tabela_limiar(), "t09_limiar_chuva_forte")
    salvar_tabela(tabela_modelo_final(), "t10_modelo_final")
    salvar_tabela(tabela_shap_top10(), "t11_shap_top10")
    salvar_tabela(tabela_estratificada_alerta(), "t12_alerta_estratificado")
    salvar_tabela(figura_shap_grupos(base.loc[base["particao"] == "teste", "classe"].to_numpy()), "apoio_shap_grupos")
    print(f"Tabelas em {TAB.relative_to(RAIZ)} e figuras em {FIG.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
