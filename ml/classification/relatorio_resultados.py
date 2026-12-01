"""Gera a pagina de resultados dos modelos para o GitHub (docs/resultados_modelos.md) e o
mesmo conteudo em PDF (docs/resultados_modelos.pdf), a partir dos resultados ja salvos no
repositorio. Rodar na raiz:  python ml/classification/relatorio_resultados.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from evaluation import METRICS_DIR, RESULTS_DIR
from preprocessing import ML_DIR, carregar_dados
from prever import carregar_modelo, prever_proba

ROOT = ML_DIR.parent
DOCS = ROOT / "docs"
LIMIAR = RESULTS_DIR / "limiar_forte"
MODELO_FINAL = ML_DIR / "classification" / "modelo_final"


def pct(v: float, casas: int = 0) -> str:
    return f"{v * 100:.{casas}f}%".replace(".", ",")


def num(v: float, casas: int = 2) -> str:
    return f"{v:.{casas}f}".replace(".", ",")


def coletar() -> dict:
    """Le os resultados salvos e calcula as visoes de 'acerto' do modelo final no teste."""
    comp = pd.read_csv(METRICS_DIR / "comparativo_modelos.csv")
    lim = pd.read_csv(LIMIAR / "resultados_limiar.csv")
    metas = pd.read_csv(LIMIAR / "escolha_meta_recall.csv")
    bal = pd.read_csv(METRICS_DIR / "balanceamento_boosting.csv")
    clu = pd.read_csv(ROOT / "reports" / "comparacao_clustering" / "tabela_comparativa.csv")
    modelo = carregar_modelo()
    dados = carregar_dados()
    y = dados.y["teste"].to_numpy()
    proba = prever_proba(modelo, dados.X["teste"])
    alertas = {}
    for chave, a in modelo["alertas"].items():
        ev = np.isin(y, a["classes"])
        al = proba[:, a["classes"]].sum(axis=1) >= a["limiar"]
        vp, fp, fn, vn = (al & ev).sum(), (al & ~ev).sum(), (~al & ev).sum(), (~al & ~ev).sum()
        alertas[chave] = {"limiar": a["limiar"], "eventos": int(ev.sum()), "detectados": int(vp), "recall": vp / (vp + fn),
                          "precisao": vp / (vp + fp), "acerto_sem_alerta": vn / (vn + fn), "acerto_total": (vp + vn) / len(y),
                          "horas_com_alerta": al.mean()}
    linha_lim = lim.set_index(["alerta", "modelo"])
    for chave, nome in [("forte", "Forte (>= 10 mm em 3h)"), ("moderada_ou_forte", "Moderada ou Forte (>= 2,5 mm em 3h)")]:
        alertas[chave]["avisos_falsos_semana"] = linha_lim.loc[(nome, "Logistic Regression"), "avisos_falsos_por_semana_teste"]
    return {"comp": comp, "lim": lim, "metas": metas, "bal": bal, "clu": clu, "alertas": alertas, 
            "perfis_clu": pd.read_csv(ROOT / "reports" / "comparacao_clustering" / "perfis_grupos.csv"),
            "classes": pd.read_csv(ROOT / "reports" / "target_classificacao" / "distribuicao_classes.csv"),
            "n_horas": int(pd.read_csv(ROOT / "reports" / "kmeans_recife" / "distribuicao_clusters.csv")["registros"].sum()),
            "shap_top": pd.read_csv(RESULTS_DIR / "shap" / "importancia_features.csv"),
            "shap_grupos": pd.read_csv(RESULTS_DIR / "shap" / "importancia_grupos.csv"),
            "sempre_sem_chuva": (y == 0).mean(), "horas_forte_pct": (y == 3).mean(), "n_teste": len(y),
            "consolidadas": pd.read_csv(MODELO_FINAL / "metricas_consolidadas.csv")}


def _shap_pesos_forte() -> dict:
    """Peso de cada grupo de variaveis nas horas que antecedem chuva forte (mesma conta de shap_modelo_final)."""
    from shap_modelo_final import calcular, estatisticas
    return estatisticas(calcular())["pesos_forte"]


def blocos(r: dict) -> list[tuple]:
    """Conteudo unico do documento: renderizado em Markdown (GitHub) e em PDF."""
    from experimento_kmeans import CLUSTER_NAMES

    comp, a_f, a_m = r["comp"], r["alertas"]["forte"], r["alertas"]["moderada_ou_forte"]
    cm_ = comp.set_index("modelo")
    lim_f = r["lim"][r["lim"]["alerta"].str.startswith("Forte")]
    persist = lim_f[lim_f["modelo"].str.startswith("Persist")].iloc[0]
    melhor_prec_70 = lim_f[lim_f["limiar"].notna()]["precision_teste"].max()
    bal = r["bal"]
    bal_pesos = bal[bal["estrategia"] == "pesos de classe"]["recall_forte_validacao"]
    bal_smote = bal[bal["estrategia"].str.startswith("SMOTE")]["recall_forte_validacao"]
    cons = r["consolidadas"].set_index("particao")
    clu = r["clu"].set_index("algoritmo")
    km = r["perfis_clu"][r["perfis_clu"]["algoritmo"] == "K-Means"]
    classes = r["classes"]
    lgbm_perdidas = a_f["eventos"] - int(round(cm_.loc["LightGBM", "recall_forte_teste"] * a_f["eventos"]))

    faixas = {"Sem chuva": "menos de 0,2 mm", "Fraca": "de 0,2 a 2,5 mm", "Moderada": "de 2,5 a 10 mm", "Forte": "10 mm ou mais"}
    tab_classes = [[c.classe_nome, faixas[c.classe_nome], pct(c.participacao_pct / 100, 1)] for c in classes.itertuples()]
    desv = pd.read_csv(ROOT / "reports" / "kmeans_recife" / "perfis_clusters.csv").set_index(["cluster", "coluna"])["desvio_padrao"].to_dict()
    tab_km = [[f"{int(c.cluster[1:])} — {CLUSTER_NAMES[int(c.cluster[1:])]}", pct(c.participacao_pct / 100, 0),
               f"{num(c.temp_c_media, 1)} ± {num(desv[(int(c.cluster[1:]), 'temp_c')], 1)} °C",
               f"{num(c.umid_pct_media, 0)} ± {num(desv[(int(c.cluster[1:]), 'umid_pct')], 0)}%", pct(c.horas_com_chuva_pct / 100, 1),
               pct(c.parcela_da_chuva_total_pct / 100, 0)] for c in km.itertuples()]
    tab_clu = [[a, str(int(l.n_clusters)), pct(l.ruido_pct / 100, 1), num(l.silhouette_nao_ruido, 3),
                pct(l.chuva_2_grupos_mais_chuvosos_pct / 100, 0), num(l.ari_vs_kmeans, 2)] for a, l in clu.iterrows()]
    tab_modelos = [[m.modelo, m.grupo.split(" — ")[1], pct(m.accuracy_teste), num(m.f1_macro_teste, 3),
                    pct(m.recall_forte_teste), pct(m.precision_forte_teste)]
                   for m in comp.sort_values("f1_macro_validacao", ascending=False).itertuples()]
    tab_limiar = [[m.modelo, num(m.limiar), pct(m.recall_teste), pct(m.precision_teste), num(m.avisos_falsos_por_semana_teste, 1)]
                  for m in lim_f[lim_f["limiar"].notna()].sort_values("avisos_falsos_por_semana_teste").itertuples()]
    tab_limiar.append(["Persistência (regra simples, sem modelo)", "—", pct(persist.recall_teste), pct(persist.precision_teste),
                       num(persist.avisos_falsos_por_semana_teste, 1)])
    tab_metas = [[pct(m.meta_recall_validacao), num(m.limiar), pct(m.recall_teste), pct(m.precision_teste), num(m.avisos_falsos_por_semana_teste, 1)]
                 for m in r["metas"][r["metas"]["alerta"].str.startswith("Forte")].itertuples()]
    tab_cons = [[p.replace("validacao", "validação"), f"{cons.loc[p, 'anos']}", pct(cons.loc[p, "forte_recall"]),
                 num(cons.loc[p, "forte_avisos_falsos_semana"], 1), pct(cons.loc[p, "moderada_ou_forte_recall"]),
                 num(cons.loc[p, "moderada_ou_forte_avisos_falsos_semana"], 1)] for p in cons.index]
    REP = ROOT / "reports"
    shap_forte = _shap_pesos_forte()

    return [
        ("h1", "Previsão de chuva em Recife: como chegamos ao modelo final"),
        ("p", "Projeto Interdisciplinar para Sistemas de Informação 3 (PISI 3) — Bacharelado em Sistemas de Informação, UFRPE."),
        ("p", "<b>Equipe:</b> Arthur Iarley Nascimento do Carmo, Daniel Zacheu, Lucas Ferreira Pinto, Luís Gabriel Araújo do Nascimento, Misael Marcos da Costa Gomes e Wanderson Mendonça Correia."),
        ("h2", "Resumo"),
        ("bullets", [
            "Construímos um modelo que avisa, com <b>3 horas de antecedência</b>, quando vem chuva moderada ou forte em Recife, usando só o que uma estação meteorológica mede.",
            "Antes de prever, agrupamos as horas da série em <b>5 tipos de clima</b>. Os dois tipos mais úmidos concentram 90% de toda a chuva, sinal de que os dados permitem prever.",
            "Comparamos <b>9 modelos</b> nas mesmas condições. O escolhido foi a <b>Logistic Regression</b>, com dois níveis de alerta.",
            f"Em 2021, um ano que o modelo nunca viu, o alerta de chuva forte avisou <b>{pct(a_f['recall'])}</b> das horas de chuva forte. Quando ele não alertou, acertou em <b>{pct(a_f['acerto_sem_alerta'], 1)}</b> das vezes.",
            f"O custo são alertas que não se confirmam, cerca de <b>{num(a_f['avisos_falsos_semana'], 0)} por semana</b>. Optamos por isso de propósito: num alerta de chuva, deixar passar um temporal é um erro muito pior do que avisar sem necessidade.",
        ]),
        ("h2", "1. Contexto e objetivo"),
        ("p", "Em Recife, chuvas fortes concentradas em poucas horas causam alagamentos, trânsito parado e risco nas áreas de encosta. Saber com algumas horas de antecedência que uma chuva forte está chegando permite adiar uma saída, evitar ruas que alagam ou proteger o que está do lado de fora."),
        ("p", "O objetivo do projeto é responder: <b>com o que a estação meteorológica mede agora, é possível avisar com 3 horas de antecedência que vem chuva forte?</b> A resposta alimenta um aplicativo e um painel (dashboard) com alertas para a população."),
        ("h2", "2. Os dados"),
        ("p", f"Usamos as medições horárias da estação automática do INMET (Instituto Nacional de Meteorologia) em Recife, de janeiro de 2018 a novembro de 2021: <b>{r['n_horas']:,} horas</b>. A cada hora a estação registra a chuva (em milímetros), a pressão do ar, a temperatura, o ponto de orvalho (indicador da quantidade de vapor no ar) e a umidade.".replace(f"{r['n_horas']:,}", f"{r['n_horas']:,}".replace(",", "."))),
        ("p", "A partir dessas medições criamos 33 variáveis que descrevem a situação até o momento da previsão: quanto choveu nas últimas horas, como a pressão e a umidade vêm mudando, a hora do dia e a época do ano. Nenhuma delas usa informação do futuro."),
        ("h2", "3. A linha de raciocínio, passo a passo"),
        ("numbered", [
            "<b>Garantir dados confiáveis.</b> Verificamos registros duplicados, valores ausentes e lacunas, sem descartar valores extremos automaticamente.",
            "<b>Entender o clima antes de prever.</b> Agrupamos as horas em tipos de clima e confirmamos que alguns tipos concentram a chuva: há sinal nos dados.",
            "<b>Definir exatamente o que prever.</b> A chuva acumulada nas próximas 3 horas, em 4 faixas de intensidade.",
            "<b>Separar os dados por ano.</b> Os modelos aprendem com 2018–2019, são ajustados com 2020 e avaliados em 2021. Horas vizinhas são quase iguais; misturá-las entre aprendizado e avaliação daria resultados falsamente bons.",
            "<b>Comparar com justiça.</b> Os 9 modelos usaram os mesmos dados, a mesma separação e as mesmas medidas de desempenho.",
            "<b>Olhar além da acurácia.</b> Como a chuva forte é rara, a porcentagem de acertos gerais engana. Priorizamos a capacidade de detectar a chuva forte.",
            "<b>Identificar o problema.</b> Na forma padrão de decidir, os modelos quase não avisavam chuva forte.",
            "<b>Testar soluções.</b> Dar mais peso à chuva forte ajudou pouco. A solução foi um limiar de decisão: avisar quando a chance de chuva forte passa de um valor escolhido com os dados de 2020.",
            "<b>Escolher o modelo e verificar.</b> Escolhemos o modelo que melhor identifica o risco de chuva forte e conferimos que nenhuma informação do futuro vazou para o treino.",
            "<b>Preparar a integração.</b> O modelo foi salvo em um formato simples, com dois níveis de alerta, pronto para o aplicativo e o painel.",
        ]),
        ("h2", "4. Os tipos de clima de Recife"),
        ("p", "Antes de prever, queríamos saber se as horas se organizam em \"tipos de clima\" que se repetem. Para isso usamos <b>clusterização</b>: técnicas que agrupam automaticamente as horas parecidas, olhando pressão, temperatura, ponto de orvalho, umidade, hora do dia e mês. <b>A chuva não foi usada para formar os grupos</b>; ela serve depois para conferir se os grupos fazem sentido."),
        ("p", "Antes de agrupar, <b>padronizamos</b> as variáveis (todas na mesma escala, para nenhuma dominar por ter números maiores) e aplicamos <b>PCA</b>, que resume as 8 variáveis em 6 componentes mantendo 97,6% da informação. O número de grupos do K-Means foi escolhido testando de 2 a 20 grupos, com os critérios de Elbow e Silhouette calculados depois do PCA."),
        ("p", "Comparamos quatro técnicas na mesma base:"),
        ("table", ["Técnica", "Grupos", "Horas sem grupo", "Separação (Silhouette)", "Chuva nos 2 grupos mais chuvosos", "Concordância com o K-Means (ARI)"], tab_clu, [2.6, 1.6, 2.4, 2.8, 3.6, 3.6]),
        ("p", "<b>Escolhemos o K-Means com 5 grupos</b>: é o que melhor separa os grupos, cobre todas as horas e mais concentra a chuva em poucos grupos. O Mean Shift, que descobre sozinho quantos grupos existem, encontrou grupos parecidos, o que confirma o resultado. DBSCAN e HDBSCAN formam poucos grupos muito grandes e deixam parte das horas sem grupo."),
        ("p", "Para cada tipo mostramos a média e o desvio-padrão: grupos com a mesma média podem ter variações muito diferentes."),
        ("table", ["Tipo de clima (K-Means)", "Horas", "Temperatura (média ± desvio)", "Umidade (média ± desvio)", "Horas com chuva", "Parte de toda a chuva"], tab_km, [5.0, 1.6, 2.8, 2.6, 2.6, 2.8]),
        ("img", REP / "comparacao_clustering" / "figuras" / "chuva_por_grupo.png",
         "Como ler: cada círculo é um grupo de uma técnica; quanto mais à esquerda, mais fresco; quanto mais alto, mais horas com chuva; o tamanho indica quantas horas o grupo tem. Os grupos frescos e úmidos (canto superior esquerdo) concentram a chuva."),
        ("h2", "5. O que exatamente o modelo prevê"),
        ("p", "A cada hora, o modelo estima quanto vai chover <b>somando as próximas 3 horas</b>, em quatro faixas:"),
        ("table", ["Faixa", "Chuva somada nas próximas 3 horas", "Parte das horas"], tab_classes, [3.4, 7.0, 3.4]),
        ("p", "A faixa \"Forte\" é a que mais importa para o alerta e também a mais rara: em cada 70 horas, mais ou menos 1 é seguida de chuva forte. Essa raridade explica boa parte das decisões seguintes."),
        ("h2", "6. Os 9 modelos testados"),
        ("p", "Um <b>modelo</b> aprende, com exemplos do passado, a relação entre a situação atual do tempo e a chuva que veio depois. Testamos nove tipos, de modelos simples (como a Logistic Regression) a métodos que combinam muitas árvores de decisão (como Random Forest e XGBoost). Todos aprenderam com 2018–2019, tiveram os ajustes escolhidos com 2020 e foram avaliados em 2021."),
        ("table", ["Modelo", "Família", "Acurácia", "F1 macro", "Detecta chuva forte", "Precisão na chuva forte"], tab_modelos, [3.6, 3.8, 2.2, 2.2, 2.8, 2.8]),
        ("p", "Ordem: do melhor para o pior em F1 macro nos dados de 2020. <b>Acurácia</b> é a porcentagem de horas classificadas corretamente; <b>F1 macro</b> resume o desempenho nas quatro faixas com o mesmo peso para cada uma; <b>detecta chuva forte</b> é a porcentagem das horas de chuva forte que o modelo identificou."),
        ("img", RESULTS_DIR / "figures" / "comparativo_modelos.png",
         "Como ler: à esquerda, o F1 macro de cada modelo em 2020 (azul) e 2021 (laranja); no meio, quanto de chuva forte cada modelo detectou; à direita, o tempo de treinamento, em escala logarítmica."),
        ("p", "Os modelos com melhor F1 macro quase não detectam chuva forte quando decidem pela forma padrão (escolher a faixa mais provável). Como a chuva forte é rara, ela quase nunca é a faixa mais provável."),
        ("h2", "7. Como medir o acerto de um alerta"),
        ("p", "\"Porcentagem de acerto\" pode significar coisas diferentes. Para o alerta final, em 2021:"),
        ("table", ["Medida", "Alerta de chuva forte", "Alerta de chuva moderada ou forte", "O que significa"], [
            ["Acerto quando não há alerta", pct(a_f["acerto_sem_alerta"], 1), pct(a_m["acerto_sem_alerta"], 1), "Quando o alerta não toca, a chuva realmente não vem."],
            ["Chuvas detectadas", pct(a_f["recall"]), pct(a_m["recall"]), "Das chuvas que aconteceram, quantas foram avisadas."],
            ["Acerto hora a hora", pct(a_f["acerto_total"]), pct(a_m["acerto_total"]), "Horas classificadas corretamente, com e sem alerta."],
            ["Alertas confirmados", pct(a_f["precisao"], 1), pct(a_m["precisao"], 1), "Quando o alerta toca, quantas vezes a chuva vem."],
        ], [4.2, 3.2, 3.8, 6.2]),
        ("p", "A medida mais baixa é a de alertas confirmados (a <b>precisão</b>). Isso decorre dos dados, não de um defeito do modelo:"),
        ("bullets", [
            f"<b>A chuva forte é rara.</b> Ela aparece em {pct(r['horas_forte_pct'], 1)} das horas de 2021. Um modelo que sempre dissesse \"sem chuva\" teria {pct(r['sempre_sem_chuva'], 1)} de acurácia sem prever nada; por isso a acurácia sozinha não serve para avaliar um alerta. O KNN, por exemplo, tem a maior acurácia dos nove ({pct(cm_.loc['KNN', 'accuracy_teste'], 1)}) e detecta só {pct(cm_.loc['KNN', 'recall_forte_teste'])} das chuvas fortes.",
            f"<b>Detectar mais e errar menos competem entre si.</b> Para detectar pelo menos 70% das chuvas fortes, nenhum dos modelos passou de {pct(melhor_prec_70)} de precisão. Exigir uma precisão muito alta faria o alerta quase nunca tocar.",
            "<b>Há um limite físico.</b> A estação mede o tempo em um único ponto e não vê a chuva se aproximando. Previsões de chuva de curtíssimo prazo costumam usar radar e satélite, dados que este projeto não usa.",
        ]),
        ("h2", "8. Por que é melhor um alarme falso do que deixar passar uma chuva forte"),
        ("p", "Todo alerta pode acertar ou errar de dois jeitos, e os dois erros não custam o mesmo:"),
        ("table", ["O que aconteceu", "Nome técnico", "Consequência"], [
            ["Alertou e choveu forte", "Verdadeiro positivo", "A pessoa se prepara: adia a saída, evita a rua que alaga, recolhe o que está do lado de fora."],
            ["Alertou e não choveu forte", "Falso positivo (alarme falso)", "Custo pequeno: precaução sem necessidade. Se acontecer demais, as pessoas passam a ignorar o alerta."],
            ["Não alertou e choveu forte", "Falso negativo (chuva perdida)", "Custo alto: o temporal chega sem aviso, com risco de alagamento e de acidentes."],
            ["Não alertou e não choveu", "Verdadeiro negativo", "Nada acontece. É a situação mais comum."],
        ], [4.0, 4.2, 9.2]),
        ("p", "É a lógica de um detector de fumaça: ele pode tocar quando o bolo queima, mas não pode ficar quieto num incêndio. Num sistema de alerta, <b>deixar passar a chuva forte é o erro mais caro</b>, por isso o modelo foi ajustado para errar preferencialmente do lado do alarme falso."),
        ("p", f"<b>Na prática, em 2021:</b> decidindo da forma padrão, o modelo com melhor F1 macro (LightGBM) teria deixado passar {lgbm_perdidas} das {a_f['eventos']} horas de chuva forte. O alerta escolhido deixou passar {a_f['eventos'] - a_f['detectados']}."),
        ("p", "<b>O alarme falso também tem limite.</b> Um alerta que toca o tempo todo perde a credibilidade. Por isso o critério não foi \"avisar sempre\": escolhemos o limiar que detecta pelo menos 70% das chuvas fortes <b>com o menor número possível de alarmes falsos</b>, contando horas seguidas de alerta como um único aviso."),
        ("p", "<b>Uma diferença grande entre detecção e precisão pode indicar vazamento de dados.</b> Aqui ela é proposital: vem do limiar, escolhido para priorizar a detecção, e do fato de a chuva forte ser rara. A verificação de vazamento (seção 12) confirma que o modelo não usa nenhuma informação do futuro."),
        ("h2", "9. A solução: um limiar de decisão"),
        ("p", "Em vez de escolher sempre a faixa mais provável, o alerta passa a tocar quando a <b>probabilidade de chuva forte passa de um limiar</b>. O limiar de cada modelo foi escolhido com os dados de 2020 e conferido em 2021. A última linha mostra uma regra simples, sem modelo (\"se choveu forte nas últimas 3 horas, vai continuar\"), como referência."),
        ("table", ["Modelo", "Limiar", "Detecta chuva forte", "Precisão", "Avisos falsos por semana"], tab_limiar, [5.2, 2.0, 3.2, 2.4, 3.6]),
        ("p", "Com o limiar, todos os modelos passam a detectar a maior parte das chuvas fortes. A regra simples erra pouco, mas deixa passar 70% das chuvas fortes, porque só reage depois que a chuva já começou."),
        ("p", "<b>Antes do limiar, testamos balancear as classes.</b> Comparamos três estratégias, sempre aplicadas só aos dados de treino: nenhuma, pesos maiores para as classes raras e SMOTE (que cria exemplos sintéticos das classes raras; o SMOTENC, versão para variáveis categóricas, não se aplica porque todas as nossas variáveis são numéricas). Os pesos de classe deram o melhor equilíbrio. O SMOTE aumentou o overfitting e reduziu a detecção de chuva forte, por isso ficou de fora. O limiar foi o que resolveu de fato."),
        ("img", LIMIAR / "curva_precisao_recall_forte.png",
         "Como ler: cada linha mostra, para um modelo, a troca entre detectar mais chuvas fortes (eixo horizontal) e ter mais alertas confirmados (eixo vertical). Quanto mais alta e mais à direita a linha, melhor o modelo identifica o risco. A linha pontilhada é o acaso; a tracejada, a meta de 70% de detecção."),
        ("p", "<b>Por que a Logistic Regression:</b> é o modelo cuja linha fica mais alta no gráfico, ou seja, o que melhor distingue as horas de risco. Ela tem desempenho parecido nos dados de treino e nos de avaliação (não \"decorou\" o treino), é simples de explicar e de colocar no aplicativo. Os modelos de boosting têm F1 macro um pouco maior, mas se ajustam demais aos dados de treino e identificam pior o risco de chuva forte."),
        ("h2", "10. O modelo final"),
        ("p", f"Logistic Regression com dois alertas: <b>chuva moderada ou forte</b> (2,5 mm ou mais nas próximas 3 horas; limiar {num(a_m['limiar'])}) e <b>chuva forte</b> (10 mm ou mais; limiar {num(a_f['limiar'])})."),
        ("table", ["Período", "Anos", "Forte: detecta", "Forte: avisos falsos/semana", "Moderada ou forte: detecta", "Moderada ou forte: avisos falsos/semana"], tab_cons, [2.4, 2.4, 2.6, 3.4, 3.2, 3.6]),
        ("p", "O desempenho é parecido nos anos de treino e de ajuste, e se mantém em 2021, o ano de avaliação."),
        ("img", RESULTS_DIR / "confusion_matrices" / "logistic_regression.png",
         "Como ler (matriz de confusão, forma padrão de decidir): cada linha é a faixa real e cada coluna a faixa prevista; a diagonal são os acertos. As porcentagens são em relação ao total de cada faixa real."),
        ("p", "<b>Equilíbrio entre detectar e alarmar.</b> A meta de detecção pode ser ajustada. Detectar menos chuvas fortes reduz os avisos falsos:"),
        ("table", ["Meta de detecção (2020)", "Limiar", "Detecta em 2021", "Precisão", "Avisos falsos por semana"], tab_metas, [4.4, 2.2, 3.4, 2.6, 3.6]),
        ("p", f"<b>Uso no aplicativo.</b> Em 2021 o alerta de chuva forte ficou ativo em {pct(a_f['horas_com_alerta'])} das horas e o de chuva moderada ou forte em {pct(a_m['horas_com_alerta'])}. Por isso o alerta deve ser apresentado como um nível de risco, e não como uma notificação a cada hora."),
        ("h2", "11. Por que o modelo decide assim (SHAP)"),
        ("p", "Usamos <b>SHAP</b> para explicar cada previsão: para cada hora, ele divide a decisão do modelo entre as variáveis e mostra quanto cada uma aumentou ou reduziu o risco de chuva forte. Aplicamos ao modelo exatamente como ele é usado no aplicativo, explicando as horas de 2021."),
        ("table", ["Grupo de variáveis", "Peso no risco de chuva forte (todas as horas)", "Peso nas horas antes de chuva forte"],
         [[g.grupo, pct(g.forte_pct / 100), pct(shap_forte[g.grupo] / 100)] for g in r["shap_grupos"].itertuples()], [6.4, 5.2, 5.2]),
        ("img", RESULTS_DIR / "shap" / "figuras" / "beeswarm_forte.png",
         "Como ler: cada ponto é uma hora de 2021; à direita, a variável aumentou o risco de chuva forte; à esquerda, reduziu. A cor indica se o valor da variável era alto (vermelho) ou baixo (azul)."),
        ("bullets", [
            f"<b>Ar saturado de vapor é a condição de base:</b> ponto de orvalho e umidade altos são as variáveis de maior impacto médio (as de umidade somam {pct(r['shap_grupos'].set_index('grupo').loc['Umidade e saturação', 'forte_pct'] / 100)} do impacto).",
            f"<b>Durante um temporal, a chuva recente decide:</b> nas horas antes de chuva forte, ela passa a ser o grupo mais importante ({pct(shap_forte['Chuva recente'] / 100)}).",
            "<b>Época do ano e hora do dia modulam o risco:</b> a quadra chuvosa (abril a julho) e a noite/madrugada aumentam a chance de chuva forte.",
            "<b>Muitos alarmes falsos são quase acertos:</b> na maioria deles choveu, só que menos de 10 mm em 3 horas.",
            "<b>O ponto fraco são as chuvas que começam de repente:</b> metade das chuvas fortes sem alerta não tinha chuva nas horas anteriores; a estação só via ar úmido.",
        ]),
        ("p", "O SHAP mostra as associações que o modelo aprendeu com os dados, não relações de causa e efeito."),
        ("p", "Análise completa, com as 10 variáveis mais importantes e três horas de 2021 explicadas uma a uma, em <code>ml/classification/results/shap/relatorio_shap.md</code>."),
        ("h2", "12. Garantias de qualidade"),
        ("bullets", [
            "<b>Sem vazamento de informação do futuro:</b> recalculamos as variáveis usando só os dados até a hora da previsão e elas deram exatamente o mesmo valor; ao todo, 8 verificações automáticas.",
            "<b>Avaliação honesta:</b> os dados de 2021 não participaram de nenhuma escolha; foram usados uma única vez, no fim.",
            "<b>Reprodutível:</b> as versões das bibliotecas são fixas, e todo o projeto foi executado do zero, reproduzindo os mesmos números.",
        ]),
        ("h2", "13. Limitações"),
        ("bullets", [
            "Uma única estação: o modelo não vê a chuva se aproximando de outras regiões.",
            "Cerca de um aviso falso por dia no alerta de chuva forte.",
            "Quatro anos de dados (2018–2021); 2021 teve mais chuva forte que os anos anteriores.",
            "Dados de vento ficaram de fora por terem muitos valores ausentes.",
            "Os dados são apenas meteorológicos, sem variáveis pessoais (como gênero ou raça). Como há uma única estação, o mesmo alerta vale para toda a cidade, o que pode ser impreciso para bairros mais distantes dela.",
        ]),
        ("h2", "Glossário"),
        ("table", ["Termo", "Significado"], [
            ["Acurácia", "Porcentagem de horas classificadas corretamente. Engana quando um dos casos é raro."],
            ["Detecção (recall)", "Das chuvas que aconteceram, quantas o modelo avisou."],
            ["Precisão", "Dos alertas dados, quantos se confirmaram."],
            ["F1 macro", "Medida única que equilibra precisão e detecção nas quatro faixas, com o mesmo peso para cada faixa."],
            ["Limiar de decisão", "Probabilidade mínima para o alerta tocar. Abaixar o limiar detecta mais chuvas e gera mais alarmes falsos."],
            ["Aviso falso", "Alerta que não se confirmou; horas seguidas de alerta contam como um único aviso."],
            ["Vazamento de dados", "Quando um modelo usa, sem querer, informação que não estaria disponível na hora da previsão."],
            ["Treino, validação e teste", "Dados usados para aprender (2018–2019), para ajustar (2020) e para avaliar (2021)."],
            ["Clusterização", "Agrupar automaticamente registros parecidos, sem dizer ao algoritmo o que procurar."],
            ["Silhouette", "Mede o quanto cada hora está mais perto do próprio grupo do que dos outros (de −1 a 1)."],
            ["ARI", "Concordância entre dois agrupamentos: 0 equivale ao acaso e 1 a grupos idênticos."],
            ["Overfitting", "Quando o modelo vai muito bem nos dados de treino e mal em dados novos."],
        ], [3.6, 13.8]),
        ("h2", "Detalhes e reprodução"),
        ("table", ["Conteúdo", "Arquivo"], [
            ["Comparação dos 9 modelos", "ml/classification/results/relatorio_comparacao.md"],
            ["Limiar e alertas", "ml/classification/results/limiar_forte/relatorio_limiar.md"],
            ["Modelo final e variáveis exigidas", "ml/classification/modelo_final/README.md"],
            ["Verificação de vazamento", "ml/classification/results/auditoria/relatorio_auditoria.md"],
            ["Definição do que prever", "reports/target_classificacao/relatorio.md"],
            ["Comparação da clusterização", "reports/comparacao_clustering/relatorio.md"],
            ["Explicabilidade (SHAP)", "ml/classification/results/shap/relatorio_shap.md"],
        ], [6.0, 11.4]),
        ("p", "Para reproduzir os resultados e este documento, na raiz do repositório: <code>pip install -r requirements.txt</code> e depois <code>python ml/classification/relatorio_resultados.py</code>."),
    ]


def para_markdown(bl: list[tuple]) -> str:
    def md(t: str) -> str:
        return t.replace("<b>", "**").replace("</b>", "**").replace("<code>", "`").replace("</code>", "`")
    out = []
    for b in bl:
        tipo = b[0]
        if tipo == "h1":
            out.append(f"# {b[1]}\n")
        elif tipo == "h2":
            out.append(f"## {b[1]}\n")
        elif tipo == "p":
            out.append(md(b[1]) + "\n")
        elif tipo == "bullets":
            out.append("\n".join(f"- {md(x)}" for x in b[1]) + "\n")
        elif tipo == "numbered":
            out.append("\n".join(f"{i}. {md(x)}" for i, x in enumerate(b[1], 1)) + "\n")
        elif tipo == "table":
            cab, linhas = b[1], b[2]
            out.append("| " + " | ".join(cab) + " |\n|" + "---|" * len(cab) + "\n" + "\n".join("| " + " | ".join(md(c) for c in l) + " |" for l in linhas) + "\n")
        elif tipo == "img":
            rel = Path("..") / b[1].relative_to(ROOT)
            out.append(f"![{b[2]}]({rel.as_posix()})\n\n*{b[2]}*\n")
    return "\n".join(out)


def para_pdf(bl: list[tuple], destino: Path) -> None:
    fontes = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(fontes / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(fontes / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuMono", str(fontes / "DejaVuSansMono.ttf")))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu", boldItalic="DejaVu-Bold")
    ss = getSampleStyleSheet()
    base = ParagraphStyle("base", parent=ss["Normal"], fontName="DejaVu", fontSize=9.5, leading=13.5, spaceAfter=6)
    h1 = ParagraphStyle("h1", parent=base, fontName="DejaVu-Bold", fontSize=17, leading=21, spaceAfter=4, textColor=colors.HexColor("#08519c"))
    h2 = ParagraphStyle("h2", parent=base, fontName="DejaVu-Bold", fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#08519c"), keepWithNext=1)
    cel = ParagraphStyle("cel", parent=base, fontSize=8, leading=10, spaceAfter=0)
    cab = ParagraphStyle("cab", parent=cel, fontName="DejaVu-Bold", textColor=colors.white)
    leg = ParagraphStyle("leg", parent=base, fontSize=8, textColor=colors.HexColor("#555555"), alignment=TA_CENTER)

    def fmt(t: str) -> str:
        return t.replace("<code>", '<font name="DejaVuMono">').replace("</code>", "</font>")

    largura = A4[0] - 3.6 * cm
    story = []
    for b in bl:
        tipo = b[0]
        if tipo == "h1":
            story.append(Paragraph(b[1], h1))
        elif tipo == "h2":
            story.append(Paragraph(b[1], h2))
        elif tipo == "p":
            story.append(Paragraph(fmt(b[1]), base))
        elif tipo == "bullets":
            for x in b[1]:
                story.append(Paragraph(fmt(x), base, bulletText="•"))
        elif tipo == "numbered":
            for i, x in enumerate(b[1], 1):
                story.append(Paragraph(fmt(x), base, bulletText=f"{i}."))
        elif tipo == "table":
            dados = [[Paragraph(c, cab) for c in b[1]]] + [[Paragraph(fmt(str(c)), cel) for c in l] for l in b[2]]
            larg = [w * cm for w in b[3]] if len(b) > 3 else None
            t = Table(dados, colWidths=larg, repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2171b5")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3fa")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c6d4e6")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            story += [t, Spacer(1, 8)]
        elif tipo == "img":
            img = Image(str(b[1]))
            escala = min(largura / img.imageWidth, 9 * cm / img.imageHeight)
            img.drawWidth, img.drawHeight = img.imageWidth * escala, img.imageHeight * escala
            story.append(KeepTogether([img, Paragraph(b[2], leg)]))
        else:
            raise ValueError(f"Tipo de bloco desconhecido: {tipo}")

    def rodape(canvas, doc):
        canvas.setFont("DejaVu", 7.5)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(1.8 * cm, 1.1 * cm, "PISI 3 — Previsão de chuva em Recife")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"página {doc.page}")

    SimpleDocTemplate(str(destino), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                      bottomMargin=1.8 * cm, title="Previsão de chuva em Recife: como chegamos ao modelo final",
                      author="Equipe PISI 3 — Previsão de chuva em Recife").build(story, onFirstPage=rodape, onLaterPages=rodape)


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    bl = blocos(coletar())
    (DOCS / "resultados_modelos.md").write_text(para_markdown(bl), encoding="utf-8")
    para_pdf(bl, DOCS / "resultados_modelos.pdf")
    print("Gerados: docs/resultados_modelos.md e docs/resultados_modelos.pdf")


if __name__ == "__main__":
    main()
