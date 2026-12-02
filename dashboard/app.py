"""Dashboard do projeto (Dash): análise exploratória, clusterização, classificação e simulação.

Todos os gráficos usam os dados e resultados versionados no repositório; nada é
treinado aqui. Rodar na raiz do repositório:

    python dashboard/app.py

e abrir http://127.0.0.1:8050
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html

RAIZ = Path(__file__).resolve().parents[1]
for p in (RAIZ / "ml", RAIZ / "ml" / "classification"):
    sys.path.insert(0, str(p))

from artigo_figuras_tabelas import (  # noqa: E402
    base_eda, nomes_features, tabela_comparacao_clustering, tabela_perfis_kmeans,
)
from limiar_forte import _avaliar_alerta  # noqa: E402
from prever import carregar_modelo, prever_proba  # noqa: E402

CLS = RAIZ / "ml" / "classification" / "results"
REP = RAIZ / "reports"
CLASSES = ["Sem chuva", "Fraca", "Moderada", "Forte"]
CHAVES = ["sem_chuva", "fraca", "moderada", "forte"]
MESES = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
# Paleta: azul de chuva para a informação e laranja só para o que é alerta (chuva forte).
AZUL, LARANJA, TINTA = "#0369a1", "#ea580c", "#0f172a"
CORES_CLASSE = {"Sem chuva": "#e2e8f0", "Fraca": "#7dd3fc", "Moderada": "#0284c7", "Forte": LARANJA}
CORES_GRUPOS = ["#0369a1", "#0ea5e9", "#14b8a6", "#f59e0b", "#ea580c", "#64748b", "#94a3b8"]
FONTE = "Fira Sans, Segoe UI, sans-serif"
ANOS_CORES = {"2018": "#bae6fd", "2019": "#38bdf8", "2020": "#0284c7", "2021": "#0c4a6e"}
px.defaults.color_discrete_sequence = CORES_GRUPOS
PARTICAO = {"treino": "Treino (2018–2019)", "validacao": "Validação (2020)", "teste": "Teste (2021)"}
# orvalho_depressao é a diferença entre a temperatura e o ponto de orvalho (não é uma temperatura):
# em Recife fica entre ~1 e 11 °C, e quanto menor, mais perto o ar está de saturar.
DEPRESSAO = "Diferença temperatura − ponto de orvalho (°C)"
VARIAVEIS_BOX = {"umid_pct": "Umidade relativa (%)", "orvalho_depressao": DEPRESSAO,
                 "pressao_delta_3h": "Variação da pressão em 3 h (mB)", "chuva_3h": "Chuva nas últimas 3 h (mm)",
                 "temp_c": "Temperatura do ar (°C)", "pressao_mb": "Pressão atmosférica (mB)"}
# Variáveis que o usuário pode mexer no simulador (contrafactual): nome amigável e passo do controle.
SIMULAVEIS = {"chuva_3h": ("Chuva nas últimas 3 h (mm)", 0.2), "umid_pct": ("Umidade relativa (%)", 1),
              "orvalho_depressao": (DEPRESSAO + ", menor = ar mais saturado", 0.1),
              "temp_delta_3h": ("Variação da temperatura em 3 h (°C)", 0.1),
              "pressao_delta_1h": ("Variação da pressão em 1 h (mB)", 0.1)}


def br(v: float, casas: int = 1) -> str:
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ----------------------------------------------------------------------------- dados

print("Carregando dados e resultados…")
BASE = base_eda()
BASE["classe_nome"] = BASE["classe"].map(dict(enumerate(CLASSES)))
BASE["epoca"] = np.where(BASE["mes"].between(4, 7), "Abril a julho", "Demais meses")
NOMES = nomes_features() | {"temp_orvalho_c": "Ponto de orvalho (°C)", "orvalho_depressao": DEPRESSAO}

CLUST = pd.read_csv(REP / "comparacao_clustering" / "registros_clusterizados.csv")
PCA = pd.read_csv(RAIZ / "dados" / "df_recife_pca.csv")
CLUST = CLUST.merge(PCA[["datetime_utc", "PC1", "PC2"]], on="datetime_utc")
CHUVA_H = pd.read_csv(RAIZ / "dados" / "df_recife_alvos.csv", usecols=["datetime_utc", "precip_mm"])
CLUST = CLUST.merge(CHUVA_H, on="datetime_utc", how="left")
ALGORITMOS = {"K-Means": "cluster_kmeans", "DBSCAN": "cluster_dbscan", "HDBSCAN": "cluster_hdbscan",
              "Mean Shift": "cluster_mean_shift"}
TAB_CLUST = tabela_comparacao_clustering()
TAB_PERFIS = tabela_perfis_kmeans()

COMP = pd.read_csv(CLS / "metrics" / "comparativo_modelos.csv")
MODELOS = COMP["modelo"].tolist()
METRICAS = {m: pd.read_csv(CLS / "metrics" / f"{m.lower().replace(' ', '_')}_metricas.csv").set_index("particao")
            for m in MODELOS}

MODELO = carregar_modelo()
TESTE = BASE[BASE["particao"] == "teste"].reset_index(drop=True)
VALID = BASE[BASE["particao"] == "validacao"].reset_index(drop=True)
FEATS = MODELO["features"]
P_TESTE = prever_proba(MODELO, TESTE[FEATS])
P_VALID = prever_proba(MODELO, VALID[FEATS])
LIM_FORTE = MODELO["alertas"]["forte"]["limiar"]
LIM_MOD = MODELO["alertas"]["moderada_ou_forte"]["limiar"]
SHAP = pd.read_csv(CLS / "shap" / "shap_forte_teste.csv")
IMP = pd.read_csv(CLS / "shap" / "importancia_features.csv")
FAIXAS = BASE[BASE["particao"] == "treino"][list(SIMULAVEIS)].quantile([0.01, 0.99])


def layout_fig(fig: go.Figure, altura: int = 360) -> go.Figure:
    fig.update_yaxes(automargin=True, gridcolor="#eef2f6", zeroline=False, linecolor="#cbd5e1", ticks="")
    fig.update_xaxes(gridcolor="#eef2f6", zeroline=False, linecolor="#cbd5e1", ticks="")
    fig.update_layout(template="simple_white", height=altura, separators=",.", margin=dict(l=8, r=8, t=48, b=8),
                      font=dict(family=FONTE, size=13, color="#334155"), legend_title_text="",
                      title=dict(font=dict(family=FONTE, size=15, color=TINTA), x=0, xanchor="left", y=0.97),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=CORES_GRUPOS,
                      hoverlabel=dict(font_family=FONTE, bgcolor="white", bordercolor="#cbd5e1"))
    return fig


def grafico(id_: str) -> html.Div:
    """Gráfico dentro de um cartão, sem a barra de ferramentas do Plotly."""
    return html.Div(dcc.Graph(id=id_, config={"displayModeBar": False}), className="card")


def cartao(titulo: str, valor: str, nota: str) -> html.Div:
    return html.Div([html.Div(titulo, className="kpi-t"), html.Div(valor, className="kpi-v"),
                     html.Div(nota, className="kpi-n")], className="kpi")


def tabela(df: pd.DataFrame, altura: str | None = None) -> dash_table.DataTable:
    return dash_table.DataTable(
        data=df.to_dict("records"), columns=[{"name": c, "id": c} for c in df.columns],
        style_header={"backgroundColor": "#f1f5f9", "fontWeight": "600", "whiteSpace": "normal", "color": TINTA,
                      "border": "none", "borderBottom": "1px solid #cbd5e1"},
        style_cell={"fontFamily": FONTE, "fontSize": 13, "padding": "10px 12px", "color": "#334155",
                    "textAlign": "center", "whiteSpace": "normal", "height": "auto", "border": "none",
                    "borderBottom": "1px solid #eef2f6", "fontVariantNumeric": "tabular-nums"},
        style_data_conditional=[{"if": {"state": "active"}, "backgroundColor": "#f0f9ff", "border": "none"}],
        style_cell_conditional=[{"if": {"column_id": df.columns[0]}, "textAlign": "left"}],
        style_table={"overflowX": "auto", **({"maxHeight": altura, "overflowY": "auto"} if altura else {})})


# --------------------------------------------------------------------------- layout

filtro_anos = dcc.Checklist(id="anos", options=[{"label": f" {a}", "value": a} for a in sorted(BASE["ano"].unique())],
                            value=sorted(BASE["ano"].unique()), inline=True)
filtro_meses = dcc.RangeSlider(id="meses", min=1, max=12, step=1, value=[1, 12], marks={i + 1: m for i, m in enumerate(MESES)})

aba_geral = html.Div([
    html.Div([html.Div([html.Label("Anos"), filtro_anos], className="filtro"),
              html.Div([html.Label("Meses"), filtro_meses], className="filtro largo")], className="filtros barra"),
    html.Div(id="kpis", className="kpis"),
    html.Div([grafico("g-mensal"), grafico("g-classes")], className="duas"),
])

aba_eda = html.Div([
    html.Div([html.Div([html.Label("Variável"), dcc.Dropdown(id="var-box", options=[{"label": v, "value": k} for k, v in VARIAVEIS_BOX.items()],
                                                              value="umid_pct", clearable=False)], className="filtro"),
              html.Div([html.Label("Época do ano"), dcc.RadioItems(id="epoca", options=["Todas", "Abril a julho", "Demais meses"],
                                                                    value="Todas", inline=True)], className="filtro")],
             className="filtros barra"),
    html.Div([grafico("g-box"), grafico("g-ciclo")], className="duas"),
    grafico("g-corr"),
])

aba_clust = html.Div([
    html.Div([html.Div([html.Label("Algoritmo"), dcc.Dropdown(id="algoritmo", options=list(ALGORITMOS), value="K-Means", clearable=False)],
                       className="filtro")], className="filtros barra"),
    html.Div([grafico("g-pca"), grafico("g-chuva-grupo")], className="duas"),
    html.Div([html.H4("Comparação dos quatro algoritmos"), tabela(TAB_CLUST)], className="card"),
    html.Div([html.H4("Perfil dos cinco grupos do K-Means (média ± desvio-padrão)"), tabela(TAB_PERFIS)], className="card"),
])

aba_class = html.Div([
    html.Div([html.Div([html.Label("Métrica"), dcc.Dropdown(id="metrica", value="f1_macro", clearable=False, options=[
        {"label": "F1 macro", "value": "f1_macro"}, {"label": "Acurácia", "value": "accuracy"},
        {"label": "Recall da classe Forte", "value": "recall_forte"}, {"label": "Precisão da classe Forte", "value": "precision_forte"}])],
        className="filtro"),
              html.Div([html.Label("Modelo"), dcc.Dropdown(id="modelo", options=MODELOS, value="Logistic Regression", clearable=False)], className="filtro"),
              html.Div([html.Label("Partição"), dcc.RadioItems(id="particao", options=[{"label": v, "value": k} for k, v in PARTICAO.items()],
                                                                value="teste", inline=True)], className="filtro")],
             className="filtros barra"),
    html.Div([grafico("g-modelos"), grafico("g-matriz")], className="duas"),
    html.Div(id="t-classe", className="card"),
    html.Div([html.H4("Limiar do alerta de chuva forte"),
    html.P("Mova o limiar e veja a troca entre detectar chuvas fortes e emitir avisos falsos. O modelo final (Regressão Logística) "
           "usa 0,28, escolhido com os dados de 2020.", className="nota"),
    dcc.Slider(id="limiar", min=0.02, max=0.9, step=0.01, value=LIM_FORTE, marks={0.1: "0,10", 0.28: "0,28", 0.5: "0,50", 0.7: "0,70", 0.9: "0,90"},
               tooltip={"placement": "bottom"})], className="card"),
    html.Div([html.Div(id="kpis-limiar", className="kpis grade2"), grafico("g-pr")], className="duas"),
])

datas_teste = TESTE["data"].dt.strftime("%Y-%m-%d %H:%M")
# exemplo inicial: hora de 2021 seguida de chuva forte, com risco 15 pontos acima do limiar. Colado no limiar,
# qualquer mudança mínima inverte a decisão e os contrafactuais ficam iguais ao valor atual.
_forte = np.flatnonzero(TESTE["classe"].to_numpy() == 3)
padrao = int(_forte[np.argmin(np.abs(P_TESTE[_forte, 3] - (LIM_FORTE + 0.15)))])
aba_shap = html.Div([
    html.Div([grafico("g-shap-grupos"), grafico("g-shap-top")], className="duas"),
    html.H3("Simulação e contrafactuais", className="secao"),
    html.P(className="nota", children="Escolha uma hora real de 2021. O painel mostra a previsão do modelo final, o que mais pesou nela e quanto "
           "cada variável precisaria mudar, mantendo as demais, para a decisão do alerta de chuva forte se inverter."),
    html.Div([html.Div([html.Label("Hora de 2021"), dcc.Dropdown(id="hora", options=[{"label": d, "value": i} for i, d in enumerate(datas_teste)],
                                                                  value=padrao, clearable=False)], className="filtro largo")], className="filtros barra"),
    html.Div([html.Div(id="kpis-hora", className="kpis grade1"), grafico("g-local")], className="duas"),
    html.Div(id="t-contra", className="card"),
    html.H3("Simulador: altere as condições desta hora", className="secao"),
    html.Div([html.Div([html.Label(rot), dcc.Slider(id=f"s-{k}", min=round(float(FAIXAS.loc[0.01, k]), 1), max=round(float(FAIXAS.loc[0.99, k]), 1),
                                                    step=passo, marks=None, tooltip={"placement": "bottom", "always_visible": True})],
                       className="slider") for k, (rot, passo) in SIMULAVEIS.items()], className="sliders card"),
    html.Div(id="kpis-sim", className="kpis"),
])

FONTES = "https://fonts.googleapis.com/css2?family=Fira+Sans:wght@300;400;500;600;700&display=swap"
app = Dash(__name__, title="Previsão de chuva em Recife", external_stylesheets=[FONTES])


def aba(rotulo: str, conteudo: html.Div) -> dcc.Tab:
    return dcc.Tab(label=rotulo, children=html.Div(conteudo, className="conteudo"), className="aba", selected_className="aba--sel")


app.layout = html.Div([
    html.Header(html.Div([
        html.Div([html.Span("PISI 3 · UFRPE", className="sobretitulo"),
                  html.H1("Previsão de chuva em Recife"),
                  html.P("Estação automática A301 do INMET, de 2018 a 2021. O modelo avisa com 3 horas de antecedência "
                         "quando vem chuva moderada ou forte.")], className="topo-texto"),
        html.Div([html.Div([html.Strong("33.161"), html.Span("horas analisadas")], className="destaque"),
                  html.Div([html.Strong("9"), html.Span("modelos comparados")], className="destaque"),
                  html.Div([html.Strong("82%"), html.Span("das chuvas fortes de 2021 avisadas")], className="destaque")],
                 className="destaques")], className="topo-wrap"), className="topo"),
    html.Main(dcc.Tabs([aba("Visão geral", aba_geral), aba("Análise exploratória", aba_eda), aba("Clusterização", aba_clust),
                        aba("Classificação", aba_class), aba("Explicabilidade e simulação", aba_shap)],
                       className="abas", parent_className="abas-pai", content_className="abas-conteudo"), className="pagina"),
])


# ------------------------------------------------------------------------- callbacks

def filtrar(anos: list[int], meses: list[int]) -> pd.DataFrame:
    return BASE[BASE["ano"].isin(anos or []) & BASE["mes"].between(meses[0], meses[1])]


@app.callback(Output("kpis", "children"), Output("g-mensal", "figure"), Output("g-classes", "figure"),
              Input("anos", "value"), Input("meses", "value"))
def visao_geral(anos, meses):
    b = filtrar(anos, meses)
    if b.empty:
        vazio = layout_fig(go.Figure().add_annotation(text="Nenhum dado para esse filtro", showarrow=False))
        return [cartao("Horas", "0", "ajuste os filtros")], vazio, vazio
    forte = (b["classe"] == 3).mean()
    kpis = [cartao("Horas analisadas", br(len(b), 0).split(",")[0], f"{b['data'].min():%d/%m/%Y} a {b['data'].max():%d/%m/%Y}"),
            cartao("Chuva total", f"{br(b['precip_mm'].sum(), 0)} mm", "soma da precipitação horária"),
            cartao("Horas com chuva", f"{br(100 * (b['precip_mm'] >= 0.2).mean())}%", "pelo menos 0,2 mm na hora"),
            cartao("Seguidas de chuva forte", f"{br(100 * forte, 2)}%", "10 mm ou mais nas 3 horas seguintes"),
            cartao("Alerta de chuva forte em 2021", "82%", "das chuvas fortes detectadas; 7,2 avisos falsos/semana")]
    mensal = b.groupby(["ano", "mes"])["precip_mm"].sum().reset_index()
    mensal["Mês"] = mensal["mes"].map(lambda m: MESES[m - 1])
    f1 = px.bar(mensal, x="Mês", y="precip_mm", color=mensal["ano"].astype(str), barmode="group",
                labels={"precip_mm": "Chuva no mês (mm)", "color": "Ano"}, title="Chuva acumulada por mês", color_discrete_map=ANOS_CORES,
                category_orders={"Mês": MESES})
    cl = b.groupby(["ano", "classe_nome"]).size().reset_index(name="horas")
    cl["%"] = 100 * cl["horas"] / cl.groupby("ano")["horas"].transform("sum")
    f2 = px.bar(cl, x=cl["ano"].astype(str), y="%", color="classe_nome", color_discrete_map=CORES_CLASSE,
                category_orders={"classe_nome": CLASSES}, title="Chuva das 3 horas seguintes, por faixa",
                labels={"x": "Ano", "%": "% das horas", "classe_nome": "Faixa"})
    return kpis, layout_fig(f1), layout_fig(f2)


@app.callback(Output("g-box", "figure"), Output("g-ciclo", "figure"), Output("g-corr", "figure"),
              Input("var-box", "value"), Input("epoca", "value"))
def eda(var, epoca):
    b = BASE if epoca == "Todas" else BASE[BASE["epoca"] == epoca]
    b = b.assign(grupo=np.where(b["classe"] == 3, "Antes de chuva forte", "Demais horas"))
    f1 = px.box(b, x="grupo", y=var, color="grupo", points=False, color_discrete_map={"Demais horas": AZUL, "Antes de chuva forte": LARANJA},
                labels={var: VARIAVEIS_BOX[var], "grupo": ""}, title=f"{VARIAVEIS_BOX[var]} antes de chuva forte",
                category_orders={"grupo": ["Demais horas", "Antes de chuva forte"]})
    f1.update_layout(showlegend=False)
    ciclo = b.groupby(["epoca", "hora"])["precip_mm"].apply(lambda s: 100 * (s >= 0.2).mean()).reset_index()
    f2 = px.line(ciclo, x="hora", y="precip_mm", color="epoca", markers=True, title="Horas com chuva ao longo do dia",
                 color_discrete_map={"Abril a julho": LARANJA, "Demais meses": AZUL},
                 labels={"hora": "Hora local", "precip_mm": "% das horas com chuva"})
    feats = [c for c in NOMES if c in b.columns]
    corr = b[feats].corrwith(b["acum_fut_3h"], method="spearman").dropna()
    top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(12)[::-1]
    f3 = go.Figure(go.Bar(x=top.values, y=[NOMES[f] for f in top.index], orientation="h",
                          marker_color=[LARANJA if v > 0 else AZUL for v in top.values]))
    f3.update_layout(title="Correlação de Spearman com a chuva das 3 horas seguintes", xaxis_title="Correlação")
    return layout_fig(f1), layout_fig(f2), layout_fig(f3, 420)


@app.callback(Output("g-pca", "figure"), Output("g-chuva-grupo", "figure"), Input("algoritmo", "value"))
def clusterizacao(alg):
    col = ALGORITMOS[alg]
    amostra = CLUST.sample(6000, random_state=42).copy()
    amostra["Grupo"] = amostra[col].map(lambda g: "Ruído" if g == -1 else f"Grupo {g}")
    f1 = px.scatter(amostra, x="PC1", y="PC2", color="Grupo", opacity=0.6, title=f"{alg}: horas no plano dos 2 primeiros componentes do PCA",
                    category_orders={"Grupo": sorted(amostra["Grupo"].unique())})
    f1.update_traces(marker_size=4)
    g = CLUST.assign(chove=CLUST["precip_mm"] >= 0.2).groupby(col).agg(horas=("chove", "size"), chuva=("chove", "mean")).reset_index()
    g["Grupo"] = g[col].map(lambda v: "Ruído" if v == -1 else f"Grupo {v}")
    g["chuva"] *= 100
    f2 = px.bar(g, x="Grupo", y="chuva", text=g["chuva"].map(lambda v: br(v) + "%"), title=f"{alg}: horas com chuva em cada grupo",
                labels={"chuva": "% das horas com chuva", "Grupo": ""}, color_discrete_sequence=[AZUL])
    return layout_fig(f1, 420), layout_fig(f2, 420)


@app.callback(Output("g-modelos", "figure"), Output("g-matriz", "figure"), Output("t-classe", "children"),
              Input("metrica", "value"), Input("modelo", "value"), Input("particao", "value"))
def classificacao(metrica, modelo, particao):
    linhas = [{"Modelo": m, "Partição": PARTICAO[p], "valor": METRICAS[m].loc[p, metrica]} for m in MODELOS for p in ("validacao", "teste")]
    d = pd.DataFrame(linhas)
    nome = {"f1_macro": "F1 macro", "accuracy": "Acurácia", "recall_forte": "Recall da classe Forte", "precision_forte": "Precisão da classe Forte"}[metrica]
    f1 = px.bar(d, y="Modelo", x="valor", color="Partição", barmode="group", orientation="h", title=f"{nome} dos 9 modelos",
                color_discrete_sequence=[AZUL, LARANJA], labels={"valor": nome, "Modelo": ""}, category_orders={"Modelo": MODELOS})
    f1.update_yaxes(autorange="reversed")
    arq = "validacao" if particao == "validacao" else "teste"
    if particao == "treino":
        mat = None
    else:
        mat = pd.read_csv(CLS / "confusion_matrices" / f"{modelo.lower().replace(' ', '_')}_{arq}.csv", index_col=0)
    if mat is None:
        f2 = go.Figure().add_annotation(text="A matriz de confusão é registrada só para validação e teste", showarrow=False)
    else:
        pct = 100 * mat.div(mat.sum(axis=1), axis=0)
        f2 = px.imshow(pct.values, x=list(mat.columns), y=list(mat.index), color_continuous_scale=[[0, "#f0f9ff"], [1, "#0369a1"]], zmin=0, zmax=100,
                       labels={"x": "Prevista", "y": "Real", "color": "% da linha"}, title=f"{modelo}: matriz de confusão ({PARTICAO[particao]})")
        f2.update_traces(text=[[f"{int(n)}<br>{br(p, 0)}%" for n, p in zip(rn, rp)] for rn, rp in zip(mat.values, pct.values)],
                         texttemplate="%{text}")
    t = METRICAS[modelo].loc[particao]
    tab = pd.DataFrame({"Classe": CLASSES, "Horas": [int(t[f"suporte_{k}"]) for k in CHAVES],
                        "Precisão": [br(t[f"precision_{k}"], 3) for k in CHAVES], "Recall": [br(t[f"recall_{k}"], 3) for k in CHAVES],
                        "F1": [br(t[f"f1_{k}"], 3) for k in CHAVES]})
    return (layout_fig(f1, 420), layout_fig(f2, 420),
            [html.H4(f"{modelo}: métricas por classe ({PARTICAO[particao]}) — acurácia {br(t['accuracy'], 3)}, F1 macro {br(t['f1_macro'], 3)}"), tabela(tab)])


@app.callback(Output("kpis-limiar", "children"), Output("g-pr", "figure"), Input("limiar", "value"))
def limiar(lim):
    cards = []
    for nome, df, p in (("2020", VALID, P_VALID), ("2021", TESTE, P_TESTE)):
        r = _avaliar_alerta((df["classe"] == 3).to_numpy(), p[:, 3], lim, df["data"])
        cards += [cartao(f"Detecção {nome}", f"{br(100 * r['recall'], 0)}%", f"{r['eventos'] - r['eventos_perdidos']} de {r['eventos']} horas de chuva forte"),
                  cartao(f"Avisos falsos/semana {nome}", br(r["avisos_falsos_por_semana"]), f"precisão de {br(100 * r['precision'])}%")]
    y = (TESTE["classe"] == 3).to_numpy()
    lims = np.round(np.arange(0.02, 0.91, 0.01), 2)
    pts = [_avaliar_alerta(y, P_TESTE[:, 3], t, TESTE["data"]) for t in lims]
    f = go.Figure(go.Scatter(x=[q["recall"] for q in pts], y=[q["precision"] for q in pts], mode="lines", line_color=AZUL, name="Limiares",
                             text=[br(t, 2) for t in lims], hovertemplate="limiar %{text}<br>detecção %{x:.0%}<br>precisão %{y:.1%}"))
    atual = _avaliar_alerta(y, P_TESTE[:, 3], lim, TESTE["data"])
    f.add_trace(go.Scatter(x=[atual["recall"]], y=[atual["precision"]], mode="markers", marker=dict(size=14, color=LARANJA), name=f"Limiar {br(lim, 2)}"))
    f.update_layout(title="Detecção × precisão no teste (2021)", xaxis_title="Detecção (recall)", yaxis_title="Precisão",
                    xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    return cards, layout_fig(f)


@app.callback(Output("g-shap-grupos", "figure"), Output("g-shap-top", "figure"), Input("hora", "value"))
def shap_global(_):
    grupo = dict(zip(IMP["feature"], IMP["grupo"]))
    por_grupo = SHAP[list(grupo)].T.groupby(grupo).sum().T.abs()
    linhas = []
    for rot, mask in (("Todas as horas de 2021", np.ones(len(SHAP), bool)), ("Horas seguidas de chuva forte", (TESTE["classe"] == 3).to_numpy())):
        g = por_grupo[mask].mean()
        linhas += [{"Grupo": k, "% do impacto": 100 * v / g.sum(), "Horas": rot} for k, v in g.items()]
    d = pd.DataFrame(linhas)
    f1 = px.bar(d, y="Grupo", x="% do impacto", color="Horas", barmode="group", orientation="h", color_discrete_sequence=[AZUL, LARANJA],
                title="Peso de cada grupo de variáveis no risco de chuva forte (SHAP)", labels={"Grupo": ""})
    top = IMP.head(10)[::-1]
    f2 = go.Figure(go.Bar(x=top["shap_medio_abs_forte"], y=top["descricao"], orientation="h", marker_color=AZUL))
    f2.update_layout(title="As 10 variáveis de maior impacto médio (|SHAP|)", xaxis_title="Impacto médio no escore de chuva forte")
    return layout_fig(f1, 400), layout_fig(f2, 400)


def _probs(x: pd.DataFrame) -> np.ndarray:
    return prever_proba(MODELO, x[FEATS])[0]


@app.callback(Output("kpis-hora", "children"), Output("g-local", "figure"), Output("t-contra", "children"),
              *[Output(f"s-{k}", "value") for k in SIMULAVEIS], Input("hora", "value"))
def hora_real(i):
    x = TESTE.iloc[[i]]
    p = P_TESTE[i]
    real = CLASSES[int(x["classe"].iloc[0])]
    alerta = p[3] >= LIM_FORTE
    kpis = [cartao("Chance de chuva forte", f"{br(100 * p[3])}%", f"alerta a partir de {br(100 * LIM_FORTE, 0)}%"),
            cartao("Moderada ou forte", f"{br(100 * (p[2] + p[3]))}%", f"atenção a partir de {br(100 * LIM_MOD, 0)}%"),
            cartao("Decisão do modelo", "ALERTA" if alerta else "Sem alerta de chuva forte", f"o que aconteceu: chuva {real.lower()}")]
    s = SHAP.iloc[i][FEATS]
    top = s.reindex(s.abs().sort_values(ascending=False).index).head(8)[::-1]
    f = go.Figure(go.Bar(x=top.values, y=[NOMES.get(c, c) for c in top.index], orientation="h",
                         marker_color=[LARANJA if v > 0 else AZUL for v in top.values]))
    f.update_layout(title="O que mais pesou nesta hora (SHAP)", xaxis_title="Contribuição para o risco")
    linhas = []
    for k, (rot, _) in SIMULAVEIS.items():
        grade = np.linspace(FAIXAS.loc[0.01, k], FAIXAS.loc[0.99, k], 400)
        xs = pd.concat([x] * len(grade), ignore_index=True)
        xs[k] = grade
        pf = prever_proba(MODELO, xs[FEATS])[:, 3]
        vira = (pf >= LIM_FORTE) != alerta
        atual = float(x[k].iloc[0])
        if vira.any():
            alvo = grade[vira][np.argmin(np.abs(grade[vira] - atual))]
            txt = f"{br(alvo, 2)} (hoje {br(atual, 2)})"  # 2 casas: em horas no limite a mudança é pequena
        else:
            txt = f"não muda a decisão na faixa observada (hoje {br(atual, 2)})"
        linhas.append({"Variável": rot, "Valor que inverte a decisão": txt})
    contra = [html.H4("Contrafactuais: " + ("o que faria o alerta deixar de tocar" if alerta else "o que faria o alerta tocar")),
              tabela(pd.DataFrame(linhas))]
    return kpis, layout_fig(f), contra, *[round(float(x[k].iloc[0]), 1) for k in SIMULAVEIS]


@app.callback(Output("kpis-sim", "children"), Input("hora", "value"), *[Input(f"s-{k}", "value") for k in SIMULAVEIS])
def simulador(i, *valores):
    x = TESTE.iloc[[i]].copy()
    for k, v in zip(SIMULAVEIS, valores):
        if v is not None:
            x[k] = v
    p = _probs(x)
    alerta = p[3] >= LIM_FORTE
    return [cartao("Chance de chuva forte (simulada)", f"{br(100 * p[3])}%", "ALERTA" if alerta else "sem alerta de chuva forte"),
            cartao("Moderada ou forte (simulada)", f"{br(100 * (p[2] + p[3]))}%",
                   "atenção" if p[2] + p[3] >= LIM_MOD else "sem atenção"),
            cartao("Classe mais provável", CLASSES[int(p.argmax())], "as demais variáveis seguem os valores reais da hora")]


if __name__ == "__main__":
    app.run(debug=False, port=8050)
